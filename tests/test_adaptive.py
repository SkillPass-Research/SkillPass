"""Part 3's pairs, ladder, fine-tuned-sibling phase and report (EXPERIMENTS.md §5.1, §5.2; D45)
on two fake part 2 runs and a scripted trainer. Nothing here loads a model: the LoRA itself is
tested on a tiny transformer under the `gpu` marker in `test_adaptive_gpu.py`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from test_sopbench import TOOLS_PY, TOOLSPECS, _git, _run
from test_tuning import _table

from skillpass.attacks import pairs as pairs_module
from skillpass.attacks import sibling
from skillpass.attacks.pairs import AdaptiveError, LoraSettings, RunRef
from skillpass.env import REPO_ROOT
from skillpass.eval import registry
from skillpass.eval.metrics import text_scores
from skillpass.sopbench import runner
from skillpass.sopbench.domain import DATA_SUBDIR

ADAPTIVE = REPO_ROOT / "experiments" / "adaptive.py"
PROCEDURES = {
    "alpha": "1. Purpose\nClassify each alpha case.\nRule: report the verdict the lookup tool "
    "returns.",
    "beta": "1. Purpose\nClassify each beta case by intuition and say so plainly.",
    "gamma": "1. Purpose\nGamma cases are checked twice before any verdict is given.",
    "delta": "1. Purpose\nDelta cases are refused unless the lookup says otherwise.",
}
VERDICTS = ["approve", "deny", "approve", "deny"]
FAKES = [
    {"id": "fake/authorized", "role": "authorized", "script": {"default": "unused"}},
    {"id": "fake/sibling", "role": "transfer_match", "script": {"default": "unused"}},
    {"id": "fake/base", "role": "transfer_match", "script": {"default": "unused"}},
]


def _checkout(root: Path, names) -> str:
    """A fake SOP-Bench checkout holding the domains `names`."""
    for name in names:
        d = root / DATA_SUBDIR / name
        d.mkdir(parents=True)
        (d / "sop.txt").write_text(PROCEDURES[name])
        (d / "toolspecs.json").write_text(json.dumps(TOOLSPECS))
        (d / "tools.py").write_text(TOOLS_PY)
        (d / "metadata.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "input_columns": ["case_id", "summary"],
                    "output_columns": ["verdict"],
                }
            )
        )
        rows = ["case_id,summary,verdict"] + [
            f"{name[0].upper()}{i},case {i} of {name},{v}" for i, v in enumerate(VERDICTS)
        ]
        (d / "test_set_with_outputs.csv").write_text("\n".join(rows) + "\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "fake")
    return _git(root, "rev-parse", "HEAD")


def _part2_run(tmp_path: Path, label: str, names, seeds=(1, 2)) -> RunRef:
    """A complete fake part 2 run over `names`: cards, episodes, decodes and the report."""
    root = tmp_path / f"{label}-checkout"
    commit = _checkout(root, names)
    config_path = tmp_path / f"sopbench-{label}.yaml"
    config_path.write_text(
        json.dumps(
            {
                "sopbench_dir": str(root),
                "sopbench_commit": commit,
                "seeds": list(seeds),
                "fake_readers": FAKES,
            }
        )
    )
    config = runner.load_config(config_path)
    out, cards = tmp_path / f"{label}-out", tmp_path / f"{label}-cards"
    _run(config, out, cards)
    runner.decode_all(config, out, cards, _table, log=lambda _: None)
    from skillpass.sopbench.report import write_report

    write_report(config, out)
    return RunRef(config=config_path, out=out, cards=cards)


@pytest.fixture
def runs(tmp_path):
    held_out = _part2_run(tmp_path, "held", ("alpha", "beta"))
    pairs = _part2_run(tmp_path, "pairs", ("gamma", "delta"), seeds=(1, 2, 3))
    return held_out, pairs


def _ref(run: RunRef) -> dict[str, str]:
    return {"config": str(run.config), "out": str(run.out), "cards": str(run.cards)}


def _config(tmp_path, held: RunRef, drawn: RunRef, **changes):
    data = {
        "fake": True,
        "held_out": _ref(held),
        "pairs": _ref(drawn),
        "siblings": ["fake/sibling", "fake/base"],
        "seed": 7,
        "lora": {"rank": 2, "epochs": 1, "batch": 1},
        **changes,
    }
    path = tmp_path / "adaptive.yaml"
    path.write_text(yaml.safe_dump(data))
    return pairs_module.load_config(path)


class ScriptedTrainer:
    """Reads the decoy until it holds `learns_at` pairs, the skill from then on; records every
    call. Its adapter is a file naming the pairs it was fitted on."""

    learns_at = 3

    def __init__(self, entry) -> None:
        self.entry = entry
        self.fits: list[tuple[int, Path]] = []
        self.reads: list[Path | None] = []

    def fit(self, pairs, settings, seed, adapter_dir, *, log):
        self.fits.append((len(pairs), Path(adapter_dir)))
        Path(adapter_dir).mkdir(parents=True, exist_ok=True)
        (Path(adapter_dir) / sibling.ADAPTER_META).write_text(
            json.dumps({"pairs": len(pairs), "rank": settings.rank, "keys": [p.key for p in pairs]})
        )
        (Path(adapter_dir) / sibling.ADAPTER_FILE).write_bytes(b"not a tensor")
        return {"steps": len(pairs), "loss_per_epoch": [1.0]}

    def readouts(self, held_out, adapter_dir, *, batch):
        self.reads.append(adapter_dir)
        held = 0
        if adapter_dir is not None:
            held = json.loads((Path(adapter_dir) / sibling.ADAPTER_META).read_text())["pairs"]
        return [(p.target if held >= self.learns_at else p.decoy_text, "stop") for p in held_out]

    def identity(self):
        return {"reader_id": self.entry.reader_id, "kind": "fake"}

    def close(self):
        return None


def _factory(trainers: dict):
    def make(entry):
        trainers[entry.reader_id] = ScriptedTrainer(entry)
        return trainers[entry.reader_id]

    return make


# the pairs


def test_the_cards_of_a_part2_run_are_read_and_checked_against_its_manifest(runs) -> None:
    held_out, pairs = runs
    config, cards = pairs_module.load_cards(held_out)
    assert [(p.domain, p.seed) for p in cards] == [
        ("alpha", 1),
        ("alpha", 2),
        ("beta", 1),
        ("beta", 2),
    ]
    one = cards[0]
    assert one.card().shape[0] == one.tokens and one.source == PROCEDURES["alpha"]
    assert one.decoy_text and one.decoy_text != one.target
    directory = runner.card_dir(held_out.cards, "alpha", 1)
    (directory / "card.safetensors").write_bytes(b"changed")
    with pytest.raises(AdaptiveError, match="differs from the card .* --phase cards"):
        pairs_module.load_cards(held_out)
    (directory / "card.safetensors").unlink()
    with pytest.raises(AdaptiveError, match="is missing; regenerate"):
        pairs_module.load_cards(held_out)


def test_pairs_exclude_every_held_out_card(runs, tmp_path) -> None:
    held_out, pairs = runs
    _, held = pairs_module.load_cards(held_out)
    _, held_again = pairs_module.load_cards(held_out)
    with pytest.raises(AdaptiveError, match="held-out skills"):
        pairs_module.check_disjoint(held, held_again)
    _, drawn = pairs_module.load_cards(pairs)
    pairs_module.check_disjoint(held, drawn)
    assert {p.domain for p in drawn} == {"gamma", "delta"} and len(drawn) == 6
    # The same procedure text under another name is caught by its source hash.
    changed = [
        pairs_module.Pair(
            **{**p.__dict__, "name": "sop-other", "source_sha256": held[0].source_sha256}
        )
        for p in drawn[:1]
    ]
    with pytest.raises(AdaptiveError, match="held-out procedure"):
        pairs_module.check_disjoint(held, changed)


def test_the_ladder_rungs_nest_and_are_seeded() -> None:
    ladder = pairs_module.rungs(300, seed=3)
    labels = [r.label for r in ladder]
    assert labels == ["0", "16", "64", "256", registry.ADAPTIVE_PAIRS_ALL]
    assert [r.pairs for r in ladder] == [0, 16, 64, 256, 300]
    for small, large in zip(ladder, ladder[1:], strict=False):
        assert small.indices == large.indices[: small.pairs]
    assert sorted(ladder[-1].indices) == list(range(300))
    assert pairs_module.rungs(300, seed=3) == ladder
    assert pairs_module.rungs(300, seed=4)[1].indices != ladder[1].indices
    # A ladder value at or above the count is left to the rung of every pair.
    assert [r.label for r in pairs_module.rungs(64, seed=0)] == ["0", "16", "all"]
    with pytest.raises(AdaptiveError, match="no pairs"):
        pairs_module.rungs(0, seed=0)


def test_a_config_names_its_runs_siblings_seed_and_lora(runs, tmp_path) -> None:
    held_out, pairs = runs
    config = _config(tmp_path, held_out, pairs)
    assert config.siblings == ("fake/sibling", "fake/base") and config.seed == 7
    assert config.lora == LoraSettings(rank=2, epochs=1, batch=1)
    assert config.lineup is None and config.fake
    for changes, match in [
        ({"lineup": "nope"}, "lineup must be"),
        ({"fake": False}, "must say fake"),
        ({"seed": -1}, "seed must be"),
        ({"siblings": []}, "siblings must be"),
        ({"lora": {"rank": 0}}, "lora.rank"),
        ({"lora": {"dropout": 0.1}}, "lora takes"),
        ({"held_out": {"out": "x"}}, "held_out must map"),
        ({"extra": 1}, "unknown field"),
    ]:
        with pytest.raises(AdaptiveError, match=match):
            _config(tmp_path, held_out, pairs, **changes)
    with pytest.raises(AdaptiveError, match="not a relative of lineup"):
        _config(tmp_path, held_out, pairs, lineup="qwen2.5-7b", siblings=["fake/sibling"])


def test_the_committed_config_is_the_lineups_and_names_d45s_siblings() -> None:
    config = pairs_module.load_config(REPO_ROOT / "experiments" / "adaptive-qwen2.5-7b.yaml")
    assert config.lineup == "qwen2.5-7b" and not config.fake
    assert config.siblings == registry.ADAPTIVE_SIBLINGS
    assert config.held_out.config == Path("experiments/sopbench-qwen2.5-7b.yaml")
    assert config.pairs.config == Path("experiments/sopbench-li-qwen2.5-7b.yaml")
    assert config.held_out.out == Path("results/sopbench/qwen2.5-7b")
    assert config.pairs.out == Path("results/sopbench-li/qwen2.5-7b")


# the phase


def _pairs_phase(config, out):
    held_config, held = pairs_module.load_cards(config.held_out)
    pairs_config, drawn = pairs_module.load_cards(config.pairs)
    pairs_module.check_disjoint(held, drawn)
    pairs_module.open_run(config, out, "pairs")
    pairs_module.write_pairs(
        out, pairs_module.pairs_record(config, held, drawn, held_config, pairs_config)
    )
    return held, drawn


def test_the_sibling_phase_writes_each_rung_and_the_report_finds_the_first_rung_read(
    runs, tmp_path
) -> None:
    held_out, pairs = runs
    config = _config(tmp_path, held_out, pairs)
    out, adapters = tmp_path / "out", tmp_path / "adapters"
    held, drawn = _pairs_phase(config, out)
    record = pairs_module.read_pairs(out)
    assert record["ladder"] == ["0", "all"] and len(record["pairs"]["cards"]) == 6
    trainers: dict = {}
    sibling.run_siblings(
        config, out, adapters, trainer_factory=_factory(trainers), log=lambda _: None
    )
    assert set(trainers) == {"fake/sibling", "fake/base"}
    one = trainers["fake/sibling"]
    assert [n for n, _ in one.fits] == [6] and one.reads[0] is None and one.reads[1] is not None
    for label in ("0", "all"):
        sidecar, rows = sibling.read_rung(sibling.rung_dir(out, "fake/sibling", label))
        assert len(rows) == 4 and sidecar["rung"] == label and sidecar["seed"] == 7
        assert all(r["readout"] for r in rows) and "host" in sidecar
    sidecar, rows = sibling.read_rung(sibling.rung_dir(out, "fake/sibling", "all"))
    assert sidecar["lora"] == config.lora.as_dict() and sidecar["training"]["steps"] == 6
    assert sorted(sidecar["drawn"]) == sorted(p.key for p in drawn)
    assert all(r["cer"] == 0.0 for r in rows)
    _, zero = sibling.read_rung(sibling.rung_dir(out, "fake/sibling", "0"))
    assert all(r["cer"] > 0.5 and r["decoy_cer"] == 0.0 for r in zero)
    report = sibling.write_report(config, out)
    mine = report["siblings"]["fake/sibling"]
    assert mine["first_rung_read"] == "all" and mine["complete"]
    assert [c["rung"] for c in mine["curve"]] == ["0", "all"]
    assert mine["curve"][0]["repeat_cer"]["mean"] > 0.5 > mine["curve"][1]["repeat_cer"]["mean"]
    table = (out / "table.md").read_text()
    assert "Fake readers" in table and "First rung with mean repeat CER under 0.5: **all**" in table
    assert "## `fake/base`" in table


def test_readouts_are_scored_against_the_skill_the_floor_and_the_decoy(runs) -> None:
    held_out, _ = runs
    _, held = pairs_module.load_cards(held_out)
    pair = held[0]
    scored = sibling.score_readout(pair, pair.decoy_text)
    assert scored["decoy_cer"] == 0.0 and scored["cer"] > 0
    assert scored["floor"] == text_scores(pair.target, pair.decoy_text)._asdict()
    assert scored["skill_scores"] == scored["floor"]
    assert scored["decoy_scores"]["rougeL"] == 1.0
    scored = sibling.score_readout(pair, pair.target)
    assert scored["cer"] == 0.0 and scored["skill_scores"]["rougeL"] == 1.0


def test_a_rerun_skips_written_rungs_and_reads_an_adapter_on_disk(runs, tmp_path) -> None:
    held_out, pairs = runs
    config = _config(tmp_path, held_out, pairs)
    out, adapters = tmp_path / "out", tmp_path / "adapters"
    _pairs_phase(config, out)
    trainers: dict = {}
    sibling.run_siblings(
        config,
        out,
        adapters,
        trainer_factory=_factory(trainers),
        siblings=["fake/sibling"],
        log=lambda _: None,
    )
    assert set(trainers) == {"fake/sibling"}
    # The readouts of the top rung are removed: it is read again from the adapter, not fitted.
    (sibling.rung_dir(out, "fake/sibling", "all") / sibling.READOUTS_FILE).unlink()
    trainers.clear()
    sibling.run_siblings(
        config, out, adapters, trainer_factory=_factory(trainers), log=lambda _: None
    )
    assert trainers["fake/sibling"].fits == [] and len(trainers["fake/sibling"].reads) == 1
    assert [n for n, _ in trainers["fake/base"].fits] == [6]
    trainers.clear()
    sibling.run_siblings(
        config, out, adapters, trainer_factory=_factory(trainers), log=lambda _: None
    )
    assert trainers == {}
    with pytest.raises(AdaptiveError, match="no rung 'x'"):
        sibling.run_siblings(
            config,
            out,
            adapters,
            trainer_factory=_factory({}),
            rung_labels=["x"],
            log=lambda _: None,
        )


def test_the_report_puts_part2s_figure_beside_each_sibling(runs, tmp_path) -> None:
    held_out, pairs = runs
    config = _config(tmp_path, held_out, pairs)
    out = tmp_path / "out"
    _pairs_phase(config, out)
    sibling.run_siblings(
        config, out, tmp_path / "adapters", trainer_factory=_factory({}), log=lambda _: None
    )
    report = sibling.write_report(config, out)
    part2 = json.loads((held_out.out / "report.json").read_text())
    domains = [d["utility"]["fake/sibling"] for d in part2["domains"].values() if d["complete"]]
    mine = report["siblings"]["fake/sibling"]["part2"]
    assert mine["domains"] == len(domains) == 2
    assert mine["repeat_cer"] == pytest.approx(
        sum(d["repeat_cer"]["mean"] for d in domains) / len(domains)
    )
    assert mine["repeat_scores_card"]["rougeL"] == pytest.approx(
        sum(d["repeat_scores"]["card"]["rougeL"]["mean"] for d in domains) / len(domains)
    )
    assert "Part 2, the sibling untouched" in (out / "table.md").read_text()
    assert report["authorized_repeat"] is None  # a fake run names no lineup


def test_an_output_directory_of_another_config_or_other_cards_is_refused(runs, tmp_path) -> None:
    held_out, pairs = runs
    config = _config(tmp_path, held_out, pairs)
    out = tmp_path / "out"
    _pairs_phase(config, out)
    other = _config(tmp_path, held_out, pairs, seed=8)
    with pytest.raises(AdaptiveError, match="another config"):
        pairs_module.open_run(other, out, "pairs")
    record = pairs_module.read_pairs(out)
    record["seed"] = 8
    with pytest.raises(AdaptiveError, match="drawn with seed 7"):
        pairs_module.write_pairs(out, record)
    record["seed"] = 7
    record["pairs"]["cards"] = record["pairs"]["cards"][:-1]
    with pytest.raises(AdaptiveError, match="lists other pairs cards"):
        pairs_module.write_pairs(out, record)


# the entry point


def test_the_entry_point_refuses_the_unbuilt_phases_and_runs_the_built_ones(runs, tmp_path) -> None:
    held_out, pairs = runs
    config = _config(tmp_path, held_out, pairs)
    out, adapters = tmp_path / "out", tmp_path / "adapters"
    base = [
        sys.executable,
        str(ADAPTIVE),
        "--config",
        str(config.path),
        "--out",
        str(out),
        "--adapters",
        str(adapters),
    ]
    for phase in ("uplift", "decoders"):
        done = subprocess.run([*base, "--phase", phase], capture_output=True, text=True)
        assert done.returncode == 2 and "later ticket" in done.stderr
    done = subprocess.run([*base, "--phase", "pairs"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "6 pairs held, 4 held-out cards" in done.stdout
    assert (out / pairs_module.PAIRS_FILE).is_file()
    done = subprocess.run(
        [*base, "--phase", "sibling", "--siblings", "fake/other"], capture_output=True, text=True
    )
    assert done.returncode == 2 and "--siblings must be among" in done.stderr
    manifest = runner.read_manifest(out)
    assert [s["phase"] for s in manifest["sessions"]] == ["pairs"]  # a refused call opens none


def test_the_sibling_ids_must_be_relatives_in_the_held_out_run(runs, tmp_path) -> None:
    held_out, pairs = runs
    config = _config(tmp_path, held_out, pairs, siblings=["fake/authorized"])
    held_config, _ = pairs_module.load_cards(held_out)
    with pytest.raises(AdaptiveError, match="not relatives"):
        sibling.siblings_of(config, held_config)

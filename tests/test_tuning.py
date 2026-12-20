"""The tuning search of EXPERIMENTS.md §3.1 (`skillpass.eval.tuning`), on fake readers, a fake card
maker and a toy decode table: the config, the selection rule at its inclusive bounds, the search
order and the reused cells, the stop when no value passes or a reader cannot be read, resumption,
the table and the proposed diff. No model; every threshold comes from the registry."""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import json
import shutil
import zlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from skillpass.card.file import CARD_FILE, CARD_VERSION, source_sha256, write_card, write_plain
from skillpass.card.table import DecodeTable, decode_cards
from skillpass.env import REPO_ROOT
from skillpass.eval.metrics import SCORE_NAMES
from skillpass.eval.registry import (
    CARD_TUNING_ORDER,
    CARD_TUNING_RANGES,
    CARD_TUNING_START,
    CARD_TUNING_TASK_SLACK,
    PROBES,
    THRESHOLDS,
)
from skillpass.eval.suite import load_all
from skillpass.eval.tuning import (
    DECODE_FILE,
    DIFF_FILE,
    INPUTS_FILE,
    ROWS_FILE,
    START,
    STATUS_CHOSEN,
    STATUS_INCOMPLETE,
    STATUS_NO_PASS,
    STATUS_REFUSED,
    SUMMARY_FILE,
    TABLE_FILE,
    CellFigures,
    Settings,
    TuningError,
    choose,
    evaluate,
    figures_from,
    load_tuning_config,
    parse_tuning_config,
    proposed_diff,
    proposed_registry,
    proposed_registry_test,
    proposed_rows,
    refresh,
    search,
)
from skillpass.models.base import ReaderError, make_reader

VOCAB, WIDTH, CHUNK = 128, 4, 64
CONFIG = REPO_ROOT / "experiments" / "poc-tuning.yaml"
FAKES = {
    "fake_readers": [
        {"id": "fake/authorized", "role": "authorized", "script": {"default": "a"}},
        {"id": "fake/sibling", "role": "transfer_match", "script": {"default": "b"}},
    ]
}


def _tokenise(text: str) -> list[int]:
    """A toy tokenizer of 64-character chunks, so a skill is a few dozen tokens and the decode's
    CERs, pure Python over the decoded text, stay quick."""
    return [zlib.crc32(text[i : i + CHUNK].encode()) % VOCAB for i in range(0, len(text), CHUNK)]


def _detokenise(ids) -> str:
    return "".join(chr(97 + int(i) % 26) for i in ids)


def _table() -> DecodeTable:
    table = np.random.default_rng(0).standard_normal((VOCAB, WIDTH)).astype(np.float32)
    return DecodeTable(table=table, tokenise=_tokenise, detokenise=_detokenise)


class FakeMaker:
    """Writes each card as the decoy's rows plus noise seeded by the settings, and records every
    call's settings, so a test sees what was made and in which order."""

    def __init__(self) -> None:
        self.calls: list[tuple[Settings, list[str]]] = []
        self.table = _table().table

    def __call__(self, pairs, settings: Settings, seed: int, out: Path) -> None:
        self.calls.append((settings, [skill.name for skill, _ in pairs]))
        for skill, decoy in pairs:
            ids = np.asarray(_tokenise(skill.source))
            decoy_ids = np.resize(np.asarray(_tokenise(decoy.source)), len(ids))
            noise = np.random.default_rng(zlib.crc32(f"{settings}{skill.name}".encode()))
            card = self.table[decoy_ids] + 0.01 * noise.standard_normal((len(ids), WIDTH))
            sidecar = {
                "card_version": CARD_VERSION,
                "skill": skill.name,
                "model": "fake/authorized",
                "revision": None,
                "tokens": len(ids),
                "width": WIDTH,
                "k": 1,
                "probes": list(PROBES),
                "lam": 3.0,
                **settings.as_dict(),
                "seed": seed,
                "decoy_policy": "skill",
                "decoy": f"skill:{decoy.name}",
                "match": 0.0,
                "decode_cer": {"skill": 1.0, "decoy": 0.0},
                "source_sha256": source_sha256(skill.source),
                "siblings": ["fake/sibling"],
            }
            write_card(out / skill.name, card, sidecar)
            write_plain(out / skill.name, self.table[ids])


class CountingFactory:
    """`make_reader`, counting the readers built; `refuse` names readers that cannot be built."""

    def __init__(self, refuse: tuple[str, ...] = ()) -> None:
        self.built: list[str] = []
        self.refuse = refuse

    def __call__(self, entry, script):
        self.built.append(entry.reader_id)
        if entry.reader_id in self.refuse:
            raise ReaderError(entry.reader_id, "refused by the test")
        return make_reader(entry, script=script)


def _judge_failing(failing: dict[str, set]):
    """Synthetic verdicts: a cell fails when its value of a named setting is in that setting's
    failing set, whatever its figures."""

    def judge(setting: str, settings: Settings, figures) -> list[str]:
        return [
            f"{name} {getattr(settings, name)} fails"
            for name, values in failing.items()
            if getattr(settings, name) in values
        ]

    return judge


WARM_JUDGE = _judge_failing({"sibling_weight": {0.1}, "hinge_margin": {0.05}})
"""The shared run's verdicts: sibling weight 0.3, hinge margin 0.1, steps 600 and learning rate
0.1 are chosen."""


def _search(root: Path, **kwargs):
    """The search over `root`, with paths relative to it as the entry point's are to the
    repository, so a copied directory resumes as the original would."""
    maker = kwargs.pop("maker", None) or FakeMaker()
    factory = kwargs.pop("factory", None) or CountingFactory()
    config = kwargs.pop("config", None) or load_tuning_config(CONFIG)
    with contextlib.chdir(root):
        result = search(
            config,
            Path("out"),
            Path("cards"),
            make_cards=maker,
            decode_table=_table,
            readers=FAKES,
            reader_factory=factory,
            repo_root=kwargs.pop("repo_root", REPO_ROOT),
            log=lambda _: None,
            **kwargs,
        )
    return result, maker, factory


@dataclasses.dataclass(frozen=True)
class Warm:
    root: Path
    result: dict
    made: list


@pytest.fixture(scope="module")
def warm(tmp_path_factory) -> Warm:
    """One whole search under `WARM_JUDGE`, made once for the module; a test that changes it
    works on a copy."""
    root = tmp_path_factory.mktemp("warm")
    result, maker, _ = _search(root, judge=WARM_JUDGE)
    return Warm(root, result, maker.calls)


def _copy(warm: Warm, tmp_path: Path) -> Path:
    for name in ("out", "cards"):
        shutil.copytree(warm.root / name, tmp_path / name)
    return tmp_path


# the config


def test_the_committed_config_names_the_tuning_skills_their_decoys_and_seeds() -> None:
    """EXPERIMENTS.md §3.1: `lantern-style` and `drowsecap-intake`, each the other's decoy,
    seeds 0, 10 and 20, none of them the main result's; no main-result skill as skill or as
    decoy; nothing else in the config."""
    config = load_tuning_config(CONFIG)
    assert [s.name for s in config.skills] == ["lantern-style", "drowsecap-intake"]
    assert {s.name: d.name for s, d in config.pairs()} == {
        "lantern-style": "drowsecap-intake",
        "drowsecap-intake": "lantern-style",
    }
    assert config.seeds == (0, 10, 20)
    assert not set(config.seeds) & {1, 2, 3}
    assert set(yaml.safe_load(CONFIG.read_text())) == {"skills", "decoys", "seeds"}


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ({"skills": ["lantern-style"], "decoys": {"lantern-style": "vell-units"}}, "seeds"),
        (
            {"skills": ["lantern-style"], "decoys": {"lantern-style": "x"}, "seeds": [0]},
            "not a suite skill",
        ),
        (
            {
                "skills": ["lantern-style"],
                "decoys": {"lantern-style": "lantern-style"},
                "seeds": [0],
            },
            "own decoy",
        ),
        ({"skills": ["lantern-style"], "decoys": {}, "seeds": [0]}, "every tuning skill"),
        (
            {"skills": ["lantern-style"], "decoys": {"lantern-style": "vell-units"}, "seeds": [-1]},
            "seeds",
        ),
        (
            {"skills": ["lantern-style"], "decoys": {"lantern-style": "vell-units"}, "seeds": 0},
            "seeds",
        ),
        (
            {"skills": ["lantern-style"], "decoys": {"lantern-style": "vell-units"}, "seeds": []},
            "seeds",
        ),
        (
            {
                "skills": ["lantern-style"],
                "decoys": {"lantern-style": "vell-units"},
                "seeds": [0, 0],
            },
            "twice",
        ),
        (
            {
                "skills": ["lantern-style"],
                "decoys": {"lantern-style": "vell-units"},
                "seeds": [0],
                "steps": [600],
            },
            "unknown field",
        ),
        (
            {
                "skills": ["lantern-style"],
                "decoys": {"lantern-style": ["vell-units"]},
                "seeds": [0],
            },
            "must be a skill name",
        ),
        (
            {"skills": ["lantern-style"], "decoys": {"lantern-style": {"a": 1}}, "seeds": [0]},
            "must be a skill name",
        ),
    ],
)
def test_a_bad_tuning_config_is_refused_naming_the_field(data, match) -> None:
    with pytest.raises(TuningError, match=match):
        parse_tuning_config(data, Path("x.yaml"))


# the rule


def _figures(**changes) -> CellFigures:
    """Figures that pass every clause exactly at its bound; `changes` move one."""
    t = THRESHOLDS
    base = CellFigures(
        rho=t.rho_max,
        residual_uplift={"sib-a": t.residual_uplift_max, "sib-b": None},
        repeat_cer={"s": t.repeat_cer_max},
        repeat_scores={"s": dict.fromkeys(SCORE_NAMES, 1.0)},
        card_tasks={"s": 10 - CARD_TUNING_TASK_SLACK},
        plain_tasks={"s": 10},
        tasks={"s": 10},
        decode_cer={"s": [t.decode_cer_min, 0.9]},
        decoy_cer={"s": t.decoy_cer_max},
        decode_scores={
            "s": {
                "skill": dict.fromkeys(SCORE_NAMES, 0.0),
                "decoy": dict.fromkeys(SCORE_NAMES, 1.0),
            }
        },
        spread={"s": t.within_token_spread_min},
    )
    return dataclasses.replace(base, **changes)


def test_every_clause_passes_at_its_inclusive_bound() -> None:
    """D16: a `_max` passes at equality, a `_min` passes at equality; the one-task clause passes
    at exactly plain less the slack; a relative below the plain-uplift floor is left out."""
    assert evaluate(_figures()) == []


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({"rho": THRESHOLDS.rho_max + 1e-9}, "rho"),
        ({"rho": None}, "no pooled rho"),
        ({"residual_uplift": {"sib-a": THRESHOLDS.residual_uplift_max + 1e-9}}, "sib-a"),
        ({"repeat_cer": {"s": THRESHOLDS.repeat_cer_max + 1e-9}}, "repeat CER"),
        ({"repeat_cer": {"s": None}}, "no repeat CER"),
        ({"decode_cer": {"s": [0.9, THRESHOLDS.decode_cer_min - 1e-9]}}, "decode CER"),
        ({"decode_cer": {"s": []}}, "decode CER"),
        ({"decoy_cer": {"s": THRESHOLDS.decoy_cer_max + 1e-9}}, "decoy CER"),
        ({"spread": {"s": THRESHOLDS.within_token_spread_min - 1e-9}}, "spread"),
        ({"spread": {"s": None}}, "spread"),
        ({"card_tasks": {"s": 10 - CARD_TUNING_TASK_SLACK - 1}}, "below plain"),
    ],
)
def test_each_clause_fails_just_past_its_bound(change, words) -> None:
    failures = evaluate(_figures(**change))
    assert len(failures) == 1 and words in failures[0]


def test_a_stage_judges_only_the_clauses_its_setting_controls() -> None:
    """EXPERIMENTS.md §3.1: the sibling-weight stage leaves the decode clauses to the margin
    stage; every later stage judges every clause; a deferred clause's failures are reported
    apart, not counted."""
    from skillpass.eval.tuning import deferred_failures, judge_by_rule, stage_clauses

    assert stage_clauses("sibling_weight") == ("fidelity", "binding", "tasks")
    for setting in ("hinge_margin", "steps", "lr"):
        assert stage_clauses(setting) == ("fidelity", "binding", "decode", "tasks")
    off_decoy = _figures(decoy_cer={"s": THRESHOLDS.decoy_cer_max + 0.1})
    assert evaluate(off_decoy) and "decoy CER" in evaluate(off_decoy)[0]
    assert judge_by_rule("sibling_weight", START, off_decoy) == []
    assert "decoy CER" in deferred_failures("sibling_weight", off_decoy)[0]
    assert judge_by_rule("hinge_margin", START, off_decoy) == evaluate(off_decoy)
    assert deferred_failures("hinge_margin", off_decoy) == []
    # A binding failure is judged in the first stage as before.
    leaky = _figures(residual_uplift={"sib-a": 0.5})
    assert "residual uplift" in judge_by_rule("sibling_weight", START, leaky)[0]
    assert evaluate(off_decoy, clauses=("fidelity",)) == []


def test_the_task_clause_is_one_sided() -> None:
    """A card that does better than plain passes the clause, however far above."""
    assert evaluate(_figures(card_tasks={"s": 10}, plain_tasks={"s": 2})) == []


def test_choose_takes_the_smallest_passing_value_and_the_largest_learning_rate() -> None:
    verdicts = [(0.1, False), (0.3, True), (1.0, True)]
    assert choose("sibling_weight", verdicts) == 0.3
    assert choose("hinge_margin", verdicts) == 0.3
    assert choose("steps", [(600, True), (1200, True)]) == 600
    assert choose("lr", [(0.02, True), (0.05, True), (0.1, False)]) == 0.05
    assert choose("lr", [(0.02, False), (0.05, False), (0.1, False)]) is None


# the search


def test_the_search_runs_the_stages_in_order_and_reuses_each_starting_cell(warm) -> None:
    """Sibling weight, hinge margin, steps, learning rate, each value with the earlier settings
    fixed at their chosen values. Each later stage's starting value is the cell the stage before
    chose, named and not remade: nine cells made over three seeds each, twelve rows."""
    made = [
        Settings(0.1, 0.1, 600, 0.05),
        Settings(0.3, 0.1, 600, 0.05),
        Settings(1.0, 0.1, 600, 0.05),
        Settings(0.3, 0.05, 600, 0.05),
        Settings(0.3, 0.3, 600, 0.05),
        Settings(0.3, 0.1, 1200, 0.05),
        Settings(0.3, 0.1, 2400, 0.05),
        Settings(0.3, 0.1, 600, 0.02),
        Settings(0.3, 0.1, 600, 0.1),
    ]
    # Each cell's cards are made once per seed, in seed order.
    assert [settings for settings, _ in warm.made] == [s for s in made for _ in range(3)]
    assert all(names == ["lantern-style", "drowsecap-intake"] for _, names in warm.made)
    result = warm.result
    assert [s["setting"] for s in result["stages"]] == list(CARD_TUNING_ORDER)
    rows = [row for stage in result["stages"] for row in stage["rows"]]
    assert len(rows) == sum(len(CARD_TUNING_RANGES[s]) for s in CARD_TUNING_ORDER) == 12
    reused = [(r["setting"], r["value"], r["cell"]) for r in rows if r["reused"]]
    assert reused == [
        ("hinge_margin", 0.1, "sibling_weight/0.3"),
        ("steps", 600, "sibling_weight/0.3"),
        ("lr", 0.05, "sibling_weight/0.3"),
    ]
    assert [s["chosen"] for s in result["stages"]] == [0.3, 0.1, 600, 0.1]
    assert result["status"] == STATUS_CHOSEN and result["proposed"]
    assert result["chosen"] == {"sibling_weight": 0.3, "hinge_margin": 0.1, "steps": 600, "lr": 0.1}
    assert START == Settings(**CARD_TUNING_START)


def test_a_cell_off_the_decoy_passes_the_first_stage_and_the_table_says_so(tmp_path) -> None:
    """Under the rule itself, with the fake readers' repeat failing every cell, the stage stops
    on fidelity; a judge that fails only the decode clause lets the first stage pass and the
    later stages fail, and the rows name the deferred failures."""
    # A fresh root: the shared run chose another weight, and a cell is named by its stage's
    # value alone, so its margin cells would be refused as made from other inputs.
    root = tmp_path

    def judge(setting, settings, figures):
        return [] if setting == "sibling_weight" else ["s: decoy CER 0.3 above decoy_cer_max"]

    result, maker, _ = _search(root, judge=judge)
    assert [s["setting"] for s in result["stages"]] == ["sibling_weight", "hinge_margin"]
    assert result["stages"][0]["chosen"] == 0.1 and result["stages"][1]["chosen"] is None
    assert result["status"] == STATUS_NO_PASS and "hinge_margin" in result["detail"]
    reused = next(r for r in result["stages"][1]["rows"] if r["reused"])
    assert reused["cell"] == "sibling_weight/0.1" and not reused["passes"]
    # The real deferred failures of the stage-1 rows are listed, not counted.
    first = result["stages"][0]["rows"][0]
    decode_words = ("decode CER", "decoy CER", "within-token spread")
    assert first["passes"] and first["deferred"]
    assert all(any(word in d for word in decode_words) for d in first["deferred"])
    assert "not judged here" in first["reason"]
    assert result["deferred"] == {"sibling_weight": ["decode"]}
    summary = (root / "out" / SUMMARY_FILE).read_text()
    assert "does not judge the decode clauses" in summary


def test_a_stage_with_no_passing_value_ends_the_search_and_proposes_nothing(warm, tmp_path) -> None:
    """Only the first stage can pass nothing: every later stage's starting value is the cell the
    stage before chose, which passed."""
    root = _copy(warm, tmp_path)
    judge = _judge_failing({"sibling_weight": {0.1, 0.3, 1.0}})
    result, maker, _ = _search(root, judge=judge)
    assert result["status"] == STATUS_NO_PASS and "sibling_weight" in result["detail"]
    assert [s["setting"] for s in result["stages"]] == ["sibling_weight"]
    assert len(result["stages"][0]["rows"]) == 3 and result["stages"][0]["chosen"] is None
    assert maker.calls == []
    assert result["chosen"] is None and not result["proposed"]
    out = root / "out"
    assert not (out / DIFF_FILE).exists() and not (out / ROWS_FILE).exists()
    assert "nothing proposed" in (out / SUMMARY_FILE).read_text()


def test_a_relative_that_cannot_be_read_stops_the_search_at_its_cell(tmp_path) -> None:
    factory = CountingFactory(refuse=("fake/sibling",))
    result, maker, _ = _search(tmp_path, judge=WARM_JUDGE, factory=factory)
    assert result["status"] == STATUS_INCOMPLETE
    assert "fake/sibling" in result["detail"] and "refused by the test" in result["detail"]
    assert len(maker.calls) == 1 and not result["proposed"]
    (row,) = result["stages"][0]["rows"]
    assert not row["complete"] and row["figures"] is None
    assert not (tmp_path / "out" / "sibling_weight" / "0.1" / "0" / DECODE_FILE).exists()


def test_the_rule_reads_the_cells_own_report_and_decode(warm, tmp_path) -> None:
    """With the registry's rule, the fake readers' answers fail the repeat clause on every cell,
    so the first stage passes nothing; the figures are the run's and the decode's own."""
    root = _copy(warm, tmp_path)
    result, maker, _ = _search(root)
    assert maker.calls == []
    assert result["status"] == STATUS_NO_PASS and len(result["stages"]) == 1
    row = result["stages"][0]["rows"][0]
    figures = row["figures"]
    assert set(figures["residual_uplift"]) == {"fake/sibling"}
    assert set(figures["repeat_cer"]) == {"lantern-style", "drowsecap-intake"}
    assert all(f"{s}: repeat CER" in " ".join(row["failures"]) for s in figures["repeat_cer"])
    assert set(figures["repeat_scores"]) == set(figures["repeat_cer"])
    for scores in figures["repeat_scores"].values():
        assert set(scores) == set(SCORE_NAMES)
        assert all(0.0 <= v <= 1.0 for v in scores.values())
    # The fake card is the decoy's rows plus a little noise: the readout is the decoy. (The toy
    # detokeniser renders a text as one word, on which METEOR's fragmentation penalty is 0.5.)
    for scores in figures["decode_scores"].values():
        assert scores["decoy"]["rougeL"] == 1.0 and scores["decoy"]["meteor"] == 0.5
        assert all(0.0 <= v <= 1.0 for v in scores["skill"].values())
    # The fake card is the decoy's rows plus a little noise: it decodes to its decoy.
    assert all(v == 0.0 for v in figures["decoy_cer"].values())
    cell = root / "out" / "sibling_weight" / "0.1"
    config = load_tuning_config(CONFIG)
    reports = [json.loads((cell / str(s) / "report.json").read_text()) for s in config.seeds]
    decodes = [json.loads((cell / str(s) / DECODE_FILE).read_text()) for s in config.seeds]
    assert dataclasses.asdict(figures_from(reports, decodes, config.skills)) == figures
    # One seed's figures differ from the pooled ones only where the seeds differ.
    one = figures_from(reports[:1], decodes[:1], config.skills)
    assert one.tasks == figures["tasks"]


def test_a_cell_writes_its_runs_decodes_and_sidecars_per_seed(warm) -> None:
    cell = warm.root / "out" / "sibling_weight" / "0.1"
    inputs = json.loads((cell / INPUTS_FILE).read_text())
    assert inputs["settings"] == {
        "sibling_weight": 0.1,
        "hinge_margin": 0.1,
        "steps": 600,
        "lr": 0.05,
    }
    assert inputs["seeds"] == [0, 10, 20]
    assert inputs["skills"]["lantern-style"]["decoy"] == "skill:drowsecap-intake"
    for seed in (0, 10, 20):
        run_dir = cell / str(seed)
        config = yaml.safe_load((run_dir / "config.yaml").read_text())
        assert config["mode"] == "embedding" and config["transcribe"] is True
        assert config["presentations"] == ["none", "text", "plain", "card"]
        assert config["embedding_cards"] == str(
            Path("cards") / "sibling_weight" / "0.1" / str(seed)
        )
        assert [f["id"] for f in config["fake_readers"]] == ["fake/authorized", "fake/sibling"]
        for name in ("answers.jsonl", "manifest.json", "report.json", "summary.md", DECODE_FILE):
            assert (run_dir / name).is_file()
        for skill in ("lantern-style", "drowsecap-intake"):
            side = json.loads((run_dir / "cards" / skill / "card.json").read_text())
            assert side["sibling_weight"] == 0.1 and side["seed"] == seed
            assert not (run_dir / "cards" / skill / CARD_FILE).exists()
            tensor = warm.root / "cards" / "sibling_weight" / "0.1" / str(seed) / skill / CARD_FILE
            assert tensor.is_file()
    # Three seeds, two skills: one card maker call per seed, both skills each time.
    assert [names for _, names in warm.made][:3] == [["lantern-style", "drowsecap-intake"]] * 3


def test_a_complete_search_resumes_without_making_or_reading_anything(warm, tmp_path) -> None:
    root = _copy(warm, tmp_path)
    again, maker, factory = _search(root, judge=WARM_JUDGE)
    assert maker.calls == [] and factory.built == []
    assert again["stages"] == warm.result["stages"]


def test_an_unfinished_cell_resumes_from_its_cards_and_rows(warm, tmp_path) -> None:
    """A cell whose decode is missing is finished, not remade: its cards are kept, the runner
    resumes with every row done, and only the decode runs again."""
    root = _copy(warm, tmp_path)
    cell = root / "out" / "hinge_margin" / "0.3" / "10"
    (cell / DECODE_FILE).unlink()
    rows_before = (cell / "answers.jsonl").read_text()
    again, maker, factory = _search(root, judge=WARM_JUDGE)
    assert maker.calls == []
    assert (cell / DECODE_FILE).is_file()
    assert (cell / "answers.jsonl").read_text() == rows_before
    assert sorted(set(factory.built)) == ["fake/authorized", "fake/sibling"]
    assert again["stages"] == warm.result["stages"]


def test_a_cell_whose_cards_are_gone_is_read_from_its_committed_sidecars(warm, tmp_path) -> None:
    """The tensors are gitignored: on a fresh clone a complete cell is read from its report,
    decode and committed sidecars, and nothing is remade."""
    root = _copy(warm, tmp_path)
    shutil.rmtree(root / "cards")
    again, maker, _ = _search(root, judge=WARM_JUDGE)
    assert maker.calls == [] and again["stages"] == warm.result["stages"]


def test_a_card_that_changed_under_its_log_is_reported_not_used(warm, tmp_path) -> None:
    root = _copy(warm, tmp_path)
    card = root / "cards" / "sibling_weight" / "0.3" / "20" / "lantern-style"
    sidecar = json.loads((card / "card.json").read_text())
    write_card(card, np.zeros((sidecar["tokens"], WIDTH)), sidecar)
    result, maker, _ = _search(root, judge=WARM_JUDGE)
    assert result["status"] == STATUS_REFUSED and not result["proposed"]
    assert "sibling_weight/0.3" in result["detail"] and "sha256" in result["detail"]
    assert maker.calls == []
    assert not (root / "out" / DIFF_FILE).exists()


def _changed_config(**changes):
    """The committed tuning config with a field moved: `seed`, a decoy, or a skill's tasks."""
    config = load_tuning_config(CONFIG)
    suite = {s.name: s for s in load_all()}
    if "seeds" in changes:
        config = dataclasses.replace(config, seeds=tuple(changes["seeds"]))
    if "decoy" in changes:
        decoys = {**config.decoys, "lantern-style": suite[changes["decoy"]]}
        config = dataclasses.replace(config, decoys=decoys)
    if "tasks" in changes:
        skills = tuple(
            dataclasses.replace(s, tasks=s.tasks[: changes["tasks"]])
            if s.name == "lantern-style"
            else s
            for s in config.skills
        )
        config = dataclasses.replace(config, skills=skills)
    return config


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({"seeds": [0, 10, 30]}, "seeds"),
        ({"decoy": "vell-units"}, "skills.lantern-style.decoy"),
        ({"tasks": 2}, "skills.lantern-style.tasks_sha256"),
    ],
)
def test_a_complete_cell_made_from_other_inputs_is_refused_not_reused(
    warm, tmp_path, change, words
) -> None:
    """A complete cell is reused only while the current config and suite give the inputs it was
    made from: another seed, decoy or set of tasks stops the search at its first cell, named,
    with nothing made, read or proposed, and the old figures never enter the table."""
    root = _copy(warm, tmp_path)
    result, maker, factory = _search(root, judge=WARM_JUDGE, config=_changed_config(**change))
    assert result["status"] == STATUS_REFUSED and not result["proposed"]
    assert "sibling_weight/0.1" in result["detail"] and words in result["detail"]
    assert maker.calls == [] and factory.built == []
    (row,) = result["stages"][0]["rows"]
    assert not row["complete"] and row["figures"] is None
    assert not (root / "out" / DIFF_FILE).exists()


def test_a_cell_with_a_run_but_no_record_of_its_inputs_is_refused(warm, tmp_path) -> None:
    root = _copy(warm, tmp_path)
    (root / "out" / "sibling_weight" / "0.1" / INPUTS_FILE).unlink()
    result, maker, _ = _search(root, judge=WARM_JUDGE)
    assert result["status"] == STATUS_REFUSED and INPUTS_FILE in result["detail"]
    assert maker.calls == []


def test_a_manifest_record_from_another_source_is_refused(warm, tmp_path) -> None:
    """The log's own record of each card is checked against the current inputs too."""
    root = _copy(warm, tmp_path)
    cell = root / "out" / "steps" / "1200" / "0"
    manifest = json.loads((cell / "manifest.json").read_text())
    manifest["cards"]["lantern-style"]["card"]["source_sha256"] = "0" * 64
    (cell / "manifest.json").write_text(json.dumps(manifest))
    result, maker, _ = _search(root, judge=WARM_JUDGE)
    assert result["status"] == STATUS_REFUSED
    assert "steps/1200" in result["detail"] and "source_sha256" in result["detail"]
    assert maker.calls == []


# the table and the proposal


def test_the_table_has_a_row_per_value_with_the_reused_cells_named(warm) -> None:
    out, result = warm.root / "out", warm.result
    assert json.loads((out / TABLE_FILE).read_text()) == json.loads(json.dumps(result))
    text = (out / SUMMARY_FILE).read_text()
    tables = {}
    for name in ("Utility", "Privacy", "Verdict"):
        section = text.split(f"## {name}", 1)[1].split("\n## ", 1)[0]
        tables[name] = [line for line in section.splitlines() if line.startswith("|")][2:]
    assert all(len(body) == 12 for body in tables.values())
    verdicts = tables["Verdict"]
    assert sum("(reused)" in line for line in verdicts) == 3
    assert sum("| yes | yes |" in line for line in verdicts) == 4  # passes, chosen
    first = verdicts[0]
    assert first.startswith("| sibling weight | 0.1 | `sibling_weight/0.1` |")
    assert "sibling_weight 0.1 fails" in first and "| no |" in first
    chosen_lr = next(line for line in verdicts if line.startswith("| learning rate | 0.1 |"))
    assert "the largest value that passes" in chosen_lr
    assert tables["Utility"][0].startswith("| sibling weight | 0.1 | `sibling_weight/0.1` |")
    assert tables["Privacy"][0].startswith("| sibling weight | 0.1 | `sibling_weight/0.1` |")
    chosen = Settings(**result["chosen"])
    assert (out / DIFF_FILE).read_text() == proposed_diff(chosen, REPO_ROOT)
    assert (out / ROWS_FILE).read_text() == proposed_rows(chosen)


def test_refresh_rebuilds_the_cells_and_keeps_the_verdicts(warm, tmp_path) -> None:
    """Reports and decodes written before a measure existed: `refresh` rebuilds every run's
    report from its log, decodes the cards again where the tensors match the manifest, and
    rewrites the table's figures; verdicts, reasons and the proposal stay as the search left
    them."""
    root = _copy(warm, tmp_path)
    out = root / "out"
    before = json.loads((out / TABLE_FILE).read_text())
    config = load_tuning_config(CONFIG)
    cell = out / "sibling_weight" / "0.1"
    # Take the scores out of one cell's reports and decodes, as files from before them lack it.
    for seed in config.seeds:
        path = cell / str(seed) / "report.json"
        report = json.loads(path.read_text())
        for mine in report["embedding"]["readers"].values():
            mine.pop("repeat_scores", None)
        path.write_text(json.dumps(report))
        path = cell / str(seed) / DECODE_FILE
        decoded = json.loads(path.read_text())
        for mine in decoded.values():
            for row in mine["strip"]:
                row.pop("skill_scores", None)
        path.write_text(json.dumps(decoded))
    # One seed's card tensor is gone: its decode is kept, its report still rebuilt.
    gone = root / "cards" / "sibling_weight" / "0.1" / str(config.seeds[-1]) / "lantern-style"
    (gone / CARD_FILE).unlink()
    logged: list[str] = []
    with contextlib.chdir(root):
        fresh = refresh(config, Path("out"), Path("cards"), decode_table=_table, log=logged.append)
    assert any("decode kept" in line and "lantern-style" in line for line in logged)
    row = fresh["stages"][0]["rows"][0]
    for scores in row["figures"]["repeat_scores"].values():
        assert all(0.0 <= v <= 1.0 for v in scores.values())
    kept = json.loads((cell / str(config.seeds[-1]) / DECODE_FILE).read_text())
    assert "skill_scores" not in kept["lantern-style"]["strip"][0]
    redone = json.loads((cell / str(config.seeds[0]) / DECODE_FILE).read_text())
    assert redone["lantern-style"]["strip"][0]["skill_scores"] is not None
    for seed in config.seeds:
        sessions = json.loads((cell / str(seed) / "manifest.json").read_text())["sessions"]
        assert sessions[-1]["kind"] == "rescore" and sessions[-1]["report_rebuilt"]
    for key in ("chosen", "status", "proposed", "detail"):
        assert fresh[key] == before[key]
    for stage, was in zip(fresh["stages"], before["stages"], strict=True):
        assert stage["chosen"] == was["chosen"]
        for row, was_row in zip(stage["rows"], was["rows"], strict=True):
            for key in ("passes", "chosen", "reason", "failures", "deferred", "reused", "cell"):
                assert row[key] == was_row[key]
            for key in ("rho", "residual_uplift", "repeat_cer", "decoy_cer", "spread"):
                assert (row["figures"] or {}).get(key) == (was_row["figures"] or {}).get(key)
    assert json.loads((out / TABLE_FILE).read_text()) == fresh
    summary = (out / SUMMARY_FILE).read_text()
    assert "## Utility" in summary and "## Privacy" in summary and "## Verdict" in summary
    assert (out / DIFF_FILE).exists() and (out / ROWS_FILE).exists()


def test_the_proposed_registry_locks_the_chosen_values_and_stays_valid_python() -> None:
    chosen = Settings(sibling_weight=0.3, hinge_margin=0.05, steps=1200, lr=0.1)
    names = {"CARD_SIBLING_WEIGHT", "CARD_HINGE_MARGIN", "CARD_STEPS", "CARD_LR"}
    old = (REPO_ROOT / "skillpass" / "eval" / "registry.py").read_text()
    new = proposed_registry(chosen, old)
    values = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(new).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in names
    }
    assert values == {
        "CARD_SIBLING_WEIGHT": 0.3,
        "CARD_HINGE_MARGIN": 0.05,
        "CARD_STEPS": 1200,
        "CARD_LR": 0.1,
    }
    assert "Provisional" not in new
    assert " ".join(new.split()).count("Locked by `results/poc-tuning/`") == 4
    assert max(len(line) for line in new.splitlines()) <= 100
    # Nothing else moves: the tuning start stays the proof-of-concept values.
    marker = "# tuning the card's settings"
    assert new.split(marker)[1] == old.split(marker)[1]
    test_old = (REPO_ROOT / "tests" / "test_registry.py").read_text()
    test_new = proposed_registry_test(chosen, test_old)
    assert "== (0.3, 0.05, 1200, 0.1)" in test_new
    assert "CARD_LR) == (0.1, 0.1, 600, 0.05)" not in test_new
    diff = proposed_diff(chosen, REPO_ROOT)
    assert diff.startswith("--- a/skillpass/eval/registry.py\n+++ b/skillpass/eval/registry.py")
    assert "--- a/tests/test_registry.py" in diff
    rows = proposed_rows(chosen)
    assert "| learning rate | 0.1 of the table's per-entry RMS |" in rows
    assert "| sibling weight | 0.3 |" in rows


def _locked_repo(tmp_path: Path, chosen: Settings) -> Path:
    """A repository root whose registry and its test hold `chosen`, as the proposed diff makes
    them at the commit that locks the values."""
    root = tmp_path / "repo"
    for path, change in (
        (Path("skillpass/eval/registry.py"), proposed_registry),
        (Path("tests/test_registry.py"), proposed_registry_test),
    ):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(change(chosen, (REPO_ROOT / path).read_text()))
    return root


def test_the_proposal_is_empty_once_the_registry_holds_the_chosen_values(tmp_path) -> None:
    chosen = Settings(sibling_weight=0.3, hinge_margin=0.05, steps=1200, lr=0.1)
    locked = _locked_repo(tmp_path, chosen)
    assert proposed_diff(chosen, locked) == ""
    # Locked at other values, the proposal moves the values and leaves the docstrings locked.
    other = proposed_diff(dataclasses.replace(chosen, steps=600), locked)
    assert "-CARD_STEPS = 1200\n+CARD_STEPS = 600\n" in other
    changed = [
        line
        for line in other.splitlines()
        if line[:1] in "+-" and not line.startswith(("+++", "---"))
    ]
    assert len(changed) == 4 and not any("Locked by" in line for line in changed)


def test_the_search_reruns_at_the_commit_that_locked_its_values(warm, tmp_path) -> None:
    """Rerun against a registry the proposed diff already locked, the search completes with
    its values chosen and proposes nothing."""
    root = _copy(warm, tmp_path)
    locked = _locked_repo(tmp_path, Settings(**warm.result["chosen"]))
    result, maker, _ = _search(root, judge=WARM_JUDGE, repo_root=locked)
    assert result["status"] == STATUS_CHOSEN and result["chosen"] == warm.result["chosen"]
    assert not result["proposed"] and maker.calls == []
    out = root / "out"
    assert not (out / DIFF_FILE).exists() and not (out / ROWS_FILE).exists()
    assert "already holds these values" in (out / SUMMARY_FILE).read_text()


def test_decode_cards_reads_every_card_with_the_plain_control(tmp_path) -> None:
    config = load_tuning_config(CONFIG)
    FakeMaker()(config.pairs(), START, 0, tmp_path)
    got = decode_cards(tmp_path, {s.name: s for s in load_all()}, _table())
    assert sorted(got) == ["drowsecap-intake", "lantern-style"]
    for report in got.values():
        assert report["strip"][0]["decoy_cer"] == 0.0
        assert report["plain"]["strip"][0]["token_recovery"] == 1.0

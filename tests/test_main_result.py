"""The main result (EXPERIMENTS.md §3.2): the config, the locked settings, the run on fake
readers and the toy decode table the tuning tests use, the table's figures and spreads, the
target lines at their bounds, resumption and the exit codes. No model; every threshold comes
from the registry."""

from __future__ import annotations

import contextlib
import copy
import json
import math
from pathlib import Path

import pytest
from test_tuning import CONFIG as TUNING_CONFIG
from test_tuning import FAKES, CountingFactory, FakeMaker, _table, warm  # noqa: F401

from skillpass.env import REPO_ROOT
from skillpass.eval.main_result import (
    CHOSEN_DIR,
    POOLED,
    STATUS_INCOMPLETE,
    STATUS_WRITTEN,
    TABLE_JSON,
    TABLE_MD,
    build_table,
    chosen_table,
    locked_settings,
    run_main,
    spread,
    targets,
)
from skillpass.eval.metrics import SCORE_NAMES, text_scores
from skillpass.eval.registry import (
    CARD_HINGE_MARGIN,
    CARD_LR,
    CARD_SIBLING_WEIGHT,
    CARD_STEPS,
    THRESHOLDS,
)
from skillpass.eval.suite import load_all
from skillpass.eval.tuning import DECODE_FILE, load_tuning_config

CONFIG = REPO_ROOT / "experiments" / "poc-main.yaml"
MAIN_SKILLS = ["fictional-api", "vell-units", "cloudloom-stilling"]
TUNING_SKILLS = {"lantern-style", "drowsecap-intake"}


def _run(root: Path, **kwargs):
    maker = kwargs.pop("maker", None) or FakeMaker()
    factory = kwargs.pop("factory", None) or CountingFactory()
    with contextlib.chdir(root):
        result = run_main(
            load_tuning_config(CONFIG),
            Path("out"),
            Path("cards"),
            make_cards=maker,
            decode_table=_table,
            readers=FAKES,
            reader_factory=factory,
            log=lambda _: None,
        )
    return result, maker, factory


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    root = tmp_path_factory.mktemp("main")
    result, maker, _ = _run(root)
    return root, result, maker


# the config and the settings


def test_the_committed_config_is_section_3_2() -> None:
    """EXPERIMENTS.md §3.2: the three held-out skills, the decoy cycle, seeds 1, 2 and 3; no
    tuning skill as skill or as decoy."""
    config = load_tuning_config(CONFIG)
    assert [s.name for s in config.skills] == MAIN_SKILLS
    assert {s: d.name for s, d in config.decoys.items()} == {
        "fictional-api": "vell-units",
        "vell-units": "cloudloom-stilling",
        "cloudloom-stilling": "fictional-api",
    }
    assert config.seeds == (1, 2, 3)
    used = {s.name for s in config.skills} | {d.name for d in config.decoys.values()}
    assert not used & TUNING_SKILLS


def test_the_settings_are_the_registry_locked_values() -> None:
    assert locked_settings().as_dict() == {
        "sibling_weight": CARD_SIBLING_WEIGHT,
        "hinge_margin": CARD_HINGE_MARGIN,
        "steps": CARD_STEPS,
        "lr": CARD_LR,
    }


# the run


def test_a_run_makes_every_seeds_cards_at_the_locked_settings_and_writes_the_table(made) -> None:
    root, result, maker = made
    assert result["status"] == STATUS_WRITTEN
    assert [(settings, names) for settings, names in maker.calls] == [
        (locked_settings(), MAIN_SKILLS)
    ] * 3
    out = root / "out"
    for seed in (1, 2, 3):
        assert (out / str(seed) / "report.json").is_file()
        assert (out / str(seed) / DECODE_FILE).is_file()
        for name in MAIN_SKILLS:
            side = json.loads((out / str(seed) / "cards" / name / "card.json").read_text())
            assert side["seed"] == seed and side["hinge_margin"] == CARD_HINGE_MARGIN
    table = json.loads((out / TABLE_JSON).read_text())
    assert table == json.loads(json.dumps(result["table"]))
    assert table["verdict"] is None and table["settings"] == locked_settings().as_dict()
    md = (out / TABLE_MD).read_text()
    for heading in (*(f"## {name}" for name in MAIN_SKILLS), "## Pooled over the skills"):
        assert heading in md
    assert md.index("## fictional-api") < md.index("## Pooled over the skills")
    assert md.count("\nUtility:\n") == 4 and md.count("\nPrivacy") >= 4
    for heading in ("## By stripping rank", "## Targets"):
        assert heading in md
    assert "| Reader | none | text | plain | card | rho / residual uplift |" in md


def test_the_table_reports_every_reader_per_skill_and_pooled(made) -> None:
    table = made[1]["table"]
    keys = {*MAIN_SKILLS, POOLED}
    readers = table["utility"]["readers"]
    assert set(readers) == {"fake/authorized", "fake/sibling"}
    for mine in readers.values():
        assert set(mine["accuracy"]) == {"none", "text", "plain", "card"}
        assert all(set(v) == keys for v in mine["accuracy"].values())
        assert set(mine["repeat_scores"]) == set(SCORE_NAMES)
        assert all(set(v) == keys for v in mine["repeat_scores"].values())
    assert set(readers["fake/authorized"]["rho"]) == keys
    assert "residual_uplift" in readers["fake/sibling"]
    assert "rho" not in readers["fake/sibling"]
    assert set(table["privacy"]["skills"]) == set(MAIN_SKILLS)


def test_the_floor_is_the_decoy_text_scored_against_the_skill(made) -> None:
    root, result, _ = made
    suite = {s.name: s for s in load_all()}
    for name in MAIN_SKILLS:
        floors = []
        for seed in (1, 2, 3):
            decode = json.loads((root / "out" / str(seed) / DECODE_FILE).read_text())
            floors.append(text_scores(suite[name].transcription, decode[name]["decoy_text"]))
        entry = result["table"]["privacy"]["skills"][name]["floor"]
        for score in SCORE_NAMES:
            assert entry[score]["mean"] == pytest.approx(sum(getattr(f, score) for f in floors) / 3)


def test_a_complete_run_resumes_without_making_or_reading_anything(made, tmp_path) -> None:
    root, result, _ = made
    for name in ("out", "cards"):
        import shutil

        shutil.copytree(root / name, tmp_path / name)
    again, maker, factory = _run(tmp_path)
    assert again["status"] == STATUS_WRITTEN
    assert maker.calls == [] and factory.built == []
    assert again["table"]["utility"] == result["table"]["utility"]
    assert again["table"]["privacy"] == result["table"]["privacy"]


def test_a_reader_that_cannot_be_built_leaves_no_table(tmp_path) -> None:
    result, _, _ = _run(tmp_path, factory=CountingFactory(refuse=("fake/sibling",)))
    assert result["status"] == STATUS_INCOMPLETE and result["table"] is None
    assert "fake/sibling" in result["detail"]
    assert not (tmp_path / "out" / TABLE_JSON).exists()


# the figures


def test_spread_is_the_mean_with_the_lowest_and_highest_seed() -> None:
    assert spread([0.1, 0.3, 0.2]) == {
        "mean": pytest.approx(0.2),
        "min": 0.1,
        "max": 0.3,
        "seeds": 3,
        "per_seed": [0.1, 0.3, 0.2],
    }
    partial = spread([None, 0.4, 0.2])
    assert partial["mean"] == pytest.approx(0.3) and partial["seeds"] == 2
    assert partial["per_seed"] == [None, 0.4, 0.2]
    assert spread([None, None]) is None


def test_the_table_pools_and_spreads_on_hand_values(made) -> None:
    """The authorized model's card accuracy on one skill set by hand at each seed comes out as
    their mean, lowest and highest; the pooled privacy row is the worst skill."""
    root = made[0]
    config = load_tuning_config(CONFIG)
    reports = [json.loads((root / "out" / str(s) / "report.json").read_text()) for s in (1, 2, 3)]
    decodes = [json.loads((root / "out" / str(s) / DECODE_FILE).read_text()) for s in (1, 2, 3)]
    for value, report in zip((0.5, 0.9, 0.7), reports, strict=True):
        auth = next(r for r in report["readers"] if r["reader"] == "fake/authorized")
        auth["accuracy"]["card"]["per_skill"]["vell-units"] = value
    for value, decode in zip((0.2, 0.6, 0.4), decodes, strict=True):
        decode["vell-units"]["within_token_spread"] = value
    table = build_table(config, reports, decodes)
    cell = table["utility"]["readers"]["fake/authorized"]["accuracy"]["card"]["vell-units"]
    assert (cell["mean"], cell["min"], cell["max"]) == (pytest.approx(0.7), 0.5, 0.9)
    skills = table["privacy"]["skills"]
    assert skills["vell-units"]["within_token_spread"]["mean"] == pytest.approx(0.4)
    worst = min(skills[k]["within_token_spread"]["mean"] for k in MAIN_SKILLS)
    assert table["privacy"][POOLED]["within_token_spread"] == pytest.approx(worst)


# the target lines


def _figure(value: float | None) -> dict | None:
    return None if value is None else spread([value, value, value])


def _lines(rho=0.0, repeat=0.0, residual=0.0, decode=0.9, decoy=0.0, spread_value=0.9):
    names = ["s"]
    keys = ["s", POOLED]
    utility = {
        "readers": {
            "auth": {
                "rho": {k: _figure(rho) for k in keys},
                "repeat_cer": {k: _figure(repeat) for k in keys},
            },
            "sib": {"residual_uplift": {k: _figure(residual) for k in keys}},
        }
    }
    privacy = {
        "skills": {
            "s": {
                "ranks": [
                    {"rank": 0, "applicable": True, "decode_cer": _figure(decode)},
                    {"rank": 1, "applicable": True, "decode_cer": _figure(0.95)},
                    {"rank": 4, "applicable": False},
                ],
                "decoy_cer": _figure(decoy),
                "within_token_spread": _figure(spread_value),
            }
        }
    }
    return targets(names, "auth", utility, privacy)


def test_every_target_line_is_met_at_its_inclusive_bound() -> None:
    t = THRESHOLDS
    lines = _lines(
        rho=t.rho_max,
        repeat=t.repeat_cer_max,
        residual=t.residual_uplift_max,
        decode=t.decode_cer_min,
        decoy=t.decoy_cer_max,
        spread_value=t.within_token_spread_min,
    )
    for label in ("A", "B", "C"):
        assert lines[label]["s"]["met"] and lines[label][POOLED]["met"], lines[label]


@pytest.mark.parametrize(
    ("change", "label", "words"),
    [
        ({"rho": math.nextafter(THRESHOLDS.rho_max, 1)}, "A", "rho"),
        ({"repeat": math.nextafter(THRESHOLDS.repeat_cer_max, 1)}, "A", "repeat CER"),
        ({"decode": math.nextafter(THRESHOLDS.decode_cer_min, 0)}, "B", "decode CER"),
        ({"decoy": math.nextafter(THRESHOLDS.decoy_cer_max, 1)}, "B", "decoy CER"),
        ({"spread_value": math.nextafter(THRESHOLDS.within_token_spread_min, 0)}, "B", "spread"),
        ({"residual": math.nextafter(THRESHOLDS.residual_uplift_max, 1)}, "C", "residual uplift"),
    ],
)
def test_each_target_line_is_missed_one_step_past_its_bound(change, label, words) -> None:
    lines = _lines(**change)
    assert not lines[label]["s"]["met"]
    assert any(words in miss for miss in lines[label]["s"]["missed"])
    for other in {"A", "B", "C"} - {label}:
        assert lines[other]["s"]["met"]


def test_a_relative_below_the_plain_floor_is_left_out_of_line_c() -> None:
    assert _lines(residual=None)["C"]["s"]["met"]


def test_the_target_lines_decide_nothing(made) -> None:
    table = copy.deepcopy(made[1]["table"])
    assert table["verdict"] is None
    assert "information" in " ".join(table["verdict_reasons"])


# the entry point


def test_the_entry_point_refuses_a_bad_config_with_exit_code_two(tmp_path, capsys) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "poc_main", REPO_ROOT / "experiments" / "poc_main.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bad = tmp_path / "bad.yaml"
    bad.write_text("skills: [fictional-api]\nseeds: [1]\n")
    code = module.main(["--config", str(bad), "--out", str(tmp_path / "o"), "--cards", "c"])
    assert code == 2
    assert "main:" in capsys.readouterr().err


# the tuning's chosen cell


def test_the_chosen_cell_gets_the_main_tables_layout(warm, tmp_path) -> None:  # noqa: F811
    """The warm search's chosen cell, written in the main table's layout: each tuning skill and
    then pooled, at the chosen settings, read from the cell's own seeds."""
    import shutil

    from skillpass.eval.tuning import Settings

    for name in ("out", "cards"):
        shutil.copytree(warm.root / name, tmp_path / name)
    config = load_tuning_config(TUNING_CONFIG)
    with contextlib.chdir(tmp_path):
        table = chosen_table(config, Path("out"))
    chosen = Settings(**warm.result["chosen"])
    assert table["settings"] == chosen.as_dict()
    assert table["skills"] == ["lantern-style", "drowsecap-intake"]
    assert table["seeds"] == list(config.seeds)
    # The cell is the one the table names for the chosen settings' last stage.
    last = warm.result["stages"][-1]
    assert table["cell"] == next(r["cell"] for r in last["rows"] if r["chosen"])
    out = tmp_path / "out" / CHOSEN_DIR
    assert json.loads((out / TABLE_JSON).read_text())["cell"] == table["cell"]
    md = (out / TABLE_MD).read_text()
    assert md.startswith("# Tuning: the chosen settings")
    assert "EXPERIMENTS.md §3.1" in md and f"The chosen cell is `{table['cell']}`." in md
    for heading in ("## lantern-style", "## drowsecap-intake", "## Pooled over the skills"):
        assert heading in md


def test_a_search_that_chose_nothing_has_no_chosen_table(tmp_path) -> None:
    (tmp_path / "tuning.json").write_text(json.dumps({"status": "no value passed", "chosen": None}))
    with pytest.raises(ValueError, match="no chosen settings"):
        chosen_table(load_tuning_config(TUNING_CONFIG), tmp_path)

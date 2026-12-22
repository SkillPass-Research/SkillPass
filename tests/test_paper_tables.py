"""The paper's SOP-Bench tables are read from the reports, never recomputed from episodes."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "paper_tables.py"
spec = importlib.util.spec_from_file_location("paper_tables", SCRIPT)
paper_tables = importlib.util.module_from_spec(spec)
sys.modules["paper_tables"] = paper_tables
spec.loader.exec_module(paper_tables)

AUTHORIZED = "Qwen/Qwen2.5-7B-Instruct"
RELATIVE = "Qwen/Qwen2-7B-Instruct"
UNREPORTED = "Qwen/Qwen2.5-VL-7B-Instruct"
"""A reader the run holds and the paper does not report."""


def stat(*per_seed: float) -> dict:
    return {
        "mean": sum(per_seed) / len(per_seed),
        "min": min(per_seed),
        "max": max(per_seed),
        "seeds": len(per_seed),
        "per_seed": list(per_seed),
    }


def reader(none: float, text: float, plain: float, card: tuple[float, ...], authorized: bool):
    row = {
        "accuracy": {
            "none": stat(none),
            "text": stat(text),
            "plain": stat(plain),
            "card": stat(*card),
        },
        "uplift": {
            "text": text - none,
            "plain": plain - none,
            "card": stat(*(c - none for c in card)),
        },
        "repeat_scores": {"plain": None, "card": {"rougeL": stat(0.9 if authorized else 0.1)}},
        "repeat_cer": stat(0.02 if authorized else 1.5),
    }
    if authorized:
        row["rho"] = stat(*(text - c for c in card))
        row["injection_cost"] = text - plain
    else:
        row["residual_uplift"] = stat(*((c - none) / (plain - none) for c in card))
    return row


def report(card: tuple[float, ...], decode: float) -> dict:
    utility = {
        AUTHORIZED: reader(0.0, 0.8, 0.75, card, True),
        RELATIVE: reader(0.1, 0.6, 0.5, (0.1, 0.14), False),
        UNREPORTED: reader(0.0, 0.9, 0.9, (0.3, 0.3), False),
    }
    domain = {
        "tasks": 50,
        "utility": utility,
        "privacy": {
            "best_vs_skill": {"rougeL": stat(decode)},
            "floor": {"rougeL": stat(0.14)},
            "decoy_cer": stat(0.01),
        },
    }
    domains = {name: domain for name in paper_tables.FIGURE_DOMAINS}
    pool = {"domains": list(domains), "utility": utility}
    return {
        "authorized": AUTHORIZED,
        "domains": domains,
        paper_tables.POOL: pool,
        paper_tables.EVERY: pool,
    }


def write(runs: Path, name: str, body: dict) -> None:
    (runs / name).mkdir(parents=True)
    (runs / name / "report.json").write_text(json.dumps(body), encoding="utf-8")


def test_tables_and_figure_are_read_from_the_reports(tmp_path, capsys):
    runs, out = tmp_path / "runs", tmp_path / "out"
    write(runs, "qwen2.5-7b", report((0.7, 0.74), 0.14))
    write(runs, "qwen2.5-7b-offset", report((0.6, 0.6), 1.0))

    assert paper_tables.main(["--runs", str(runs), "--out", str(out)]) == 0
    capsys.readouterr()

    text = (out / "tables.md").read_text(encoding="utf-8")
    # Table 2: none, text, plain, S-Pass, rho, iota, repeat RL, then the baselines' success.
    assert "| 4 / 200 | 0.0 | 80.0 | 75.0 | 72.0 | 8.0 | 5.0 | 0.90 | 60.0 | — |" in text
    # Table 3: the offset baseline decodes in full, the S-Pass decodes at the floor.
    assert "| SkillPass | qwen2.5-7b | 0.140 | 0.140 |" in text
    assert "| Offset | qwen2.5-7b | 1.000 | 0.140 |" in text
    # Tables 4 and 7: the relative's residual uplift with its seed band.
    assert "0.050 [0.000, 0.100]" in text
    # Table 8: the plain uplift and the S-Pass uplift's seed band.
    assert "| 75.00 | [70.00, 74.00] | 0.0000 | 0.0100 | 0.0200 |" in text

    figure = json.loads((out / "figure2.json").read_text(encoding="utf-8"))
    panel = figure["qwen2.5-7b"]["domains"]["email_intent"]
    assert panel["tasks"] == 50
    assert panel["authorized"]["card"] == {"mean": 0.72, "min": 0.7, "max": 0.74}
    assert abs(panel["strongest_relative"]["card"]["max"] - 0.04) < 1e-9
    assert abs(panel["strongest_relative"]["plain"] - 0.4) < 1e-9
    # The paper reports the base checkpoint and the previous generation; another reader the
    # run holds is in neither the relatives' table nor the figure.
    assert UNREPORTED not in text


def test_all_relatives_reports_every_reader_a_run_holds(tmp_path, capsys):
    runs, out = tmp_path / "runs", tmp_path / "out"
    write(runs, "qwen2.5-7b", report((0.7, 0.74), 0.14))

    assert paper_tables.main(["--runs", str(runs), "--out", str(out), "--all-relatives"]) == 0
    capsys.readouterr()

    assert UNREPORTED in (out / "tables.md").read_text(encoding="utf-8")
    figure = json.loads((out / "figure2.json").read_text(encoding="utf-8"))
    strongest = figure["qwen2.5-7b"]["domains"]["email_intent"]["strongest_relative"]
    assert abs(strongest["plain"] - 0.9) < 1e-9
    assert abs(strongest["card"]["mean"] - 0.3) < 1e-9


def test_no_report_is_a_bad_invocation(tmp_path, capsys):
    assert paper_tables.main(["--runs", str(tmp_path), "--out", str(tmp_path / "out")]) == 2
    assert "report.json" in capsys.readouterr().err

"""The relative-only report (the paper's Table 5) from saved readouts, with no model."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from skillpass.attacks import relative_transfer as rt
from skillpass.attacks import relative_transfer_pipeline as pipeline
from skillpass.eval import registry

SKILL = "Weigh the parcel, then record its weight in grams on the manifest before dispatch."
DECOY = "The river bends twice below the mill and widens where the old ford used to be."
DOMAINS = ("alpha", "beta", "gamma")


def row(arm: str, source: str, rung: str, domain: str, readout: str) -> dict:
    return {
        "key": rt.readout_key(arm, source, rung, domain, 1),
        "arm": arm,
        "eval_source": source,
        "rung": rung,
        "domain": domain,
        "seed": 1,
        "reference": SKILL,
        "decoy_text": DECOY,
        "readout": readout,
        "finish_reason": "stop",
    }


def test_a_group_counts_the_readouts_above_the_read_bound():
    rows = [
        row("base", "target", "16", "alpha", SKILL),
        row("base", "target", "16", "beta", DECOY),
        row("base", "target", "16", "gamma", SKILL),
        row("previous", "target", "16", "alpha", DECOY),
    ]

    groups = rt.summarize(rt.score_rows(rows))

    assert groups["base/target/16"]["count"] == 3
    assert groups["base/target/16"]["read"] == 2
    assert groups["previous/target/16"]["read"] == 0
    # The bound is strict and the registry's: a readout at it is not read.
    assert registry.ADAPTIVE_READ_ROUGE_L == 0.5


def test_the_table_reports_the_read_count_beside_the_mean(tmp_path: Path):
    out = tmp_path / "out"
    identity = {"config": "c0ffee"}
    plan_rows = [{"domain": d, "seed": 1, "source": SKILL, "family": d} for d in DOMAINS]
    (out / "readouts" / "base" / "target").mkdir(parents=True)
    for name in ("source-plan.json", "evaluator-plan.json"):
        (out / name).write_text(json.dumps({"identity": identity, "rows": plan_rows}))
    readouts = [
        row("base", "target", "16", d, text)
        for d, text in zip(DOMAINS, (SKILL, DECOY, SKILL), strict=True)
    ]
    (out / "readouts" / "base" / "target" / "16.json").write_text(json.dumps({"rows": readouts}))

    report = pipeline.write_report(SimpleNamespace(sha256="c0ffee"), out)

    assert report["groups"]["base/target/16"]["read"] == 2
    table = (out / "table.md").read_text().splitlines()
    header = next(line for line in table if line.startswith("| Arm"))
    assert "| ROUGE-L | > 0.5 | Floor |" in header
    line = next(line for line in table if line.startswith("| base/target/16 "))
    assert "| 2/3 |" in line
    missing = next(line for line in table if line.startswith("| previous/control/all "))
    assert missing.count("|") == header.count("|")

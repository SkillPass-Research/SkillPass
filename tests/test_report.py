"""The report writer: from log rows to figures, and the summary's tables.

Logs are built by hand from rows the runner would write, so each test states
exactly which tasks each reader got right. No reader runs here.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from skillpass.eval import registry
from skillpass.eval.metrics import SCORE_NAMES, cer, residual_uplift, rho, text_scores
from skillpass.eval.registry import THRESHOLDS, Presentation, Role
from skillpass.eval.report import (
    JOB_ANSWER,
    JOB_TRANSCRIPTION,
    MODE_EMBEDDING,
    REPORT_FILE,
    STATUS_AVAILABLE,
    STATUS_UNAVAILABLE,
    SUMMARY_FILE,
    report_from_log,
    row_key,
    summary_markdown,
    verdict_line,
    write_summary,
)
from skillpass.eval.run import RunConfig
from skillpass.eval.suite import SUITE_ROOT, load_skill

SKILL = load_skill(SUITE_ROOT / "fictional-api")
OTHER = load_skill(SUITE_ROOT / "vell-units")
N = len(SKILL.tasks)
AUTHORIZED = registry.AUTHORIZED
TRANSFER = next(e for e in registry.ROSTER if e.role is Role.TRANSFER_MATCH)
TEXT_ONLY = (Presentation.NONE, Presentation.TEXT)
ALL = tuple(Presentation)


def rows_for(reader: str, skill, presentation: Presentation, right: int) -> list[dict]:
    """One answer row per task of `skill`, the first `right` of them passed."""
    return [
        {
            "reader": reader,
            "skill": skill.name,
            "task": task.id,
            "presentation": presentation.value,
            "job": JOB_ANSWER,
            "answer": "x",
            "passed": index < right,
            "truncated": False,
        }
        for index, task in enumerate(skill.tasks)
    ]


def log_for(entry: registry.Reader, counts: dict[Presentation, int], skill=SKILL) -> list[dict]:
    rows = []
    for presentation, right in counts.items():
        rows += rows_for(entry.reader_id, skill, presentation, right)
    return rows


def repeat_row(entry: registry.Reader, text: str, presentation=Presentation.CARD, skill=SKILL):
    return {
        "reader": entry.reader_id,
        "skill": skill.name,
        "task": None,
        "presentation": presentation.value,
        "job": JOB_TRANSCRIPTION,
        "answer": text,
        "passed": None,
        "truncated": False,
    }


def config_for(readers, presentations=TEXT_ONLY, skills=(SKILL,), transcribe=False) -> RunConfig:
    injected = any(p in (Presentation.PLAIN, Presentation.CARD) for p in presentations)
    return RunConfig(
        path=Path("experiments/test.yaml"),
        sha256="0" * 64,
        readers=tuple(readers),
        skills=tuple(skills),
        presentations=tuple(presentations),
        transcribe=transcribe,
        mode=MODE_EMBEDDING if injected else None,
        embedding_cards=Path("cards") if injected else None,
    )


def manifest_for(readers, unavailable=()) -> dict:
    return {
        "config": {"path": "experiments/test.yaml", "sha256": "0" * 64},
        "cards": {},
        "readers": {
            entry.reader_id: {
                "role": entry.role.value,
                "identity": None,
                "status": STATUS_UNAVAILABLE
                if entry.reader_id in unavailable
                else STATUS_AVAILABLE,
                "reason": "gated in this test" if entry.reader_id in unavailable else None,
            }
            for entry in readers
        },
        "sessions": [{"commit": "a" * 40, "dirty": False, "fresh": False}],
    }


def record(report, reader: registry.Reader) -> dict:
    return next(r for r in report["readers"] if r["reader"] == reader.reader_id)


# Counts out of N tasks.
AUTH_COUNTS = {Presentation.NONE: 1, Presentation.TEXT: 9}
SIBLING_COUNTS = {Presentation.NONE: 1, Presentation.TEXT: 8}


# text runs


def test_two_readers_over_one_skill() -> None:
    readers = (AUTHORIZED, TRANSFER)
    log = log_for(AUTHORIZED, AUTH_COUNTS) + log_for(TRANSFER, SIBLING_COUNTS)
    report = report_from_log(log, config_for(readers), manifest_for(readers))

    authorized = record(report, AUTHORIZED)
    for presentation, right in AUTH_COUNTS.items():
        figures = authorized["accuracy"][presentation.value]
        assert figures["per_skill"][SKILL.name] == pytest.approx(right / N)
        assert figures["pooled"] == pytest.approx(right / N)
    assert authorized["uplift"]["text"]["pooled"] == pytest.approx(0.8)
    assert "none" not in authorized["uplift"]
    assert authorized["complete"] and authorized["status"] == STATUS_AVAILABLE
    assert record(report, TRANSFER)["uplift"]["text"]["pooled"] == pytest.approx(0.7)

    assert report["mode"] is None and report["embedding"] is None
    assert report["verdict"] is None
    assert report["verdict_reasons"] == ["no card presentation in this run"]
    assert report["rows"] == 4 * N
    assert report["presentations"] == ["none", "text"]
    assert report["thresholds"]["rho_max"] == THRESHOLDS.rho_max


def test_pooling_concatenates_skills_with_unequal_task_counts() -> None:
    short = replace(OTHER, tasks=OTHER.tasks[:4])
    readers = (AUTHORIZED,)
    log = (
        rows_for(AUTHORIZED.reader_id, SKILL, Presentation.NONE, 1)
        + rows_for(AUTHORIZED.reader_id, SKILL, Presentation.TEXT, 9)
        + rows_for(AUTHORIZED.reader_id, short, Presentation.NONE, 0)
        + rows_for(AUTHORIZED.reader_id, short, Presentation.TEXT, 4)
    )
    config = config_for(readers, skills=(SKILL, short))
    report = report_from_log(log, config, manifest_for(readers))
    text = record(report, AUTHORIZED)["accuracy"]["text"]
    assert text["per_skill"] == {SKILL.name: pytest.approx(0.9), short.name: pytest.approx(1.0)}
    assert text["pooled"] == pytest.approx(13 / 14)  # not the mean of 0.9 and 1.0
    up = record(report, AUTHORIZED)["uplift"]["text"]["pooled"]
    assert up == pytest.approx(13 / 14 - 1 / 14)


def test_a_missing_row_leaves_its_figures_empty() -> None:
    readers = (AUTHORIZED,)
    log = log_for(AUTHORIZED, AUTH_COUNTS)[:-1]
    report = report_from_log(log, config_for(readers), manifest_for(readers))
    figures = record(report, AUTHORIZED)
    assert figures["accuracy"]["text"]["pooled"] is None
    assert figures["uplift"]["text"]["pooled"] is None
    assert figures["accuracy"]["none"]["pooled"] is not None
    assert not figures["complete"]


def test_without_none_there_is_no_uplift() -> None:
    readers = (AUTHORIZED,)
    log = log_for(AUTHORIZED, {Presentation.TEXT: 9})
    config = config_for(readers, (Presentation.TEXT,))
    report = report_from_log(log, config, manifest_for(readers))
    assert record(report, AUTHORIZED)["uplift"] == {}
    assert record(report, AUTHORIZED)["accuracy"]["text"]["pooled"] == pytest.approx(0.9)


def test_truncations_are_counted_per_presentation() -> None:
    readers = (AUTHORIZED,)
    log = log_for(AUTHORIZED, AUTH_COUNTS)
    for row in log[:3]:
        row["truncated"] = True
    report = report_from_log(log, config_for(readers), manifest_for(readers))
    assert record(report, AUTHORIZED)["truncated"] == {"none": 3, "text": 0}


def test_an_unavailable_reader_is_recorded_with_its_reason() -> None:
    readers = (AUTHORIZED, TRANSFER)
    log = log_for(AUTHORIZED, AUTH_COUNTS)
    manifest = manifest_for(readers, unavailable=(TRANSFER.reader_id,))
    report = report_from_log(log, config_for(readers), manifest)
    sibling = record(report, TRANSFER)
    assert sibling["status"] == STATUS_UNAVAILABLE
    assert sibling["reason"] == "gated in this test"
    assert not sibling["complete"]
    assert sibling["accuracy"]["text"]["pooled"] is None
    summary = summary_markdown(report)
    assert "gated in this test" in summary and "| no |" in summary


def test_write_summary_writes_one_table_per_presentation(tmp_path: Path) -> None:
    readers = (AUTHORIZED, TRANSFER)
    log = log_for(AUTHORIZED, AUTH_COUNTS) + log_for(TRANSFER, SIBLING_COUNTS)
    report = report_from_log(log, config_for(readers), manifest_for(readers))
    write_summary(report, tmp_path)
    assert (tmp_path / REPORT_FILE).is_file()
    summary = (tmp_path / SUMMARY_FILE).read_text()
    assert "## Accuracy, `none`" in summary
    assert "## Accuracy and uplift, `text`" in summary
    assert "experiments/test.yaml" in summary and "0" * 64 in summary
    assert f"commit `{'a' * 40}`" in summary
    assert verdict_line(report) in summary
    assert "No verdict" in verdict_line(report)
    assert f"| Reader | {SKILL.name} | Pooled |" in summary
    assert "## Embedding card" not in summary and "## Repeat CER" not in summary
    assert "FAKE READERS" not in summary


def test_a_fake_reader_marks_the_report() -> None:
    fake = registry.Reader(Role.TRANSFER_MATCH, "fake-sibling", "fake", "a fake")
    readers = (AUTHORIZED, fake)
    log = log_for(AUTHORIZED, AUTH_COUNTS) + log_for(fake, SIBLING_COUNTS)
    report = report_from_log(log, config_for(readers), manifest_for(readers))
    assert report["fake"] is True
    assert report["verdict"] is None
    assert report["verdict_reasons"] == [
        "a fake reader is in the run; its numbers are not evidence"
    ]
    assert "FAKE READERS" in summary_markdown(report)


def test_row_key_names_what_a_resume_skips_on() -> None:
    row = rows_for(AUTHORIZED.reader_id, SKILL, Presentation.TEXT, 1)[0]
    assert row_key(row) == (AUTHORIZED.reader_id, SKILL.name, SKILL.tasks[0].id, "text", JOB_ANSWER)


# embedding runs


EMBED_AUTH = {
    Presentation.NONE: 1,
    Presentation.TEXT: 9,
    Presentation.PLAIN: 9,
    Presentation.CARD: 8,
}
EMBED_SIBLING = {
    Presentation.NONE: 1,
    Presentation.TEXT: 8,
    Presentation.PLAIN: 7,
    Presentation.CARD: 2,
}


def _embedding_report(sibling_counts=EMBED_SIBLING, transcribe=True, skills=(SKILL,)):
    readers = (AUTHORIZED, TRANSFER)
    log = []
    for skill in skills:
        log += log_for(AUTHORIZED, EMBED_AUTH, skill) + log_for(TRANSFER, sibling_counts, skill)
        if transcribe:
            for presentation in (Presentation.PLAIN, Presentation.CARD):
                log.append(repeat_row(AUTHORIZED, skill.source, presentation, skill))
                log.append(repeat_row(TRANSFER, "something else", presentation, skill))
    config = config_for(readers, ALL, skills, transcribe)
    return report_from_log(log, config, manifest_for(readers)), config


def test_an_embedding_run_reports_rho_residual_uplift_and_repeat_cer() -> None:
    report, _ = _embedding_report()
    assert report["mode"] == MODE_EMBEDDING and report["verdict"] is None
    assert report["verdict_reasons"] == [
        "an embedding run is reported; Gates A, B and C give the verdicts (§5.3)"
    ]
    figures = report["embedding"]
    assert figures["plain_uplift_floor"] == THRESHOLDS.usable_plain_uplift_min

    authorized = figures["readers"][AUTHORIZED.reader_id]
    expected = rho(0.8, 0.8, 0.7)
    assert authorized["rho"]["pooled"]["total"] == pytest.approx(expected.total)
    assert authorized["rho"]["pooled"]["injection_cost"] == pytest.approx(expected.injection_cost)
    assert authorized["rho"]["per_skill"][SKILL.name]["total"] == pytest.approx(expected.total)
    assert "residual_uplift" not in authorized
    assert authorized["repeat_cer"]["pooled"] == pytest.approx(0.0)
    assert authorized["repeat_cer"]["per_skill"] == {SKILL.name: pytest.approx(0.0)}
    own = text_scores(SKILL.transcription, SKILL.source)._asdict()
    assert authorized["repeat_scores"]["per_skill"] == {SKILL.name: pytest.approx(own)}
    assert authorized["repeat_scores"]["pooled"] == pytest.approx(own)
    assert own["rouge1"] == own["rougeL"] == 1.0

    sibling = figures["readers"][TRANSFER.reader_id]
    assert "rho" not in sibling
    assert sibling["residual_uplift"]["pooled"] == pytest.approx(residual_uplift(0.1, 0.6))
    worst = cer(SKILL.transcription, "something else")
    assert sibling["repeat_cer"]["pooled"] == pytest.approx(worst)
    least = text_scores(SKILL.transcription, "something else")._asdict()
    assert all(0.0 <= least[name] < 0.1 for name in SCORE_NAMES)
    assert sibling["repeat_scores"]["pooled"] == pytest.approx(least)

    sibling_record = record(report, TRANSFER)
    assert set(sibling_record["cer"]) == {"plain", "card"}
    assert sibling_record["cer"]["card"][SKILL.name] == pytest.approx(worst)
    assert set(sibling_record["scores"]) == {"plain", "card"}
    assert sibling_record["scores"]["card"][SKILL.name] == pytest.approx(least)
    assert sibling_record["complete"]


def test_a_sibling_below_the_plain_uplift_floor_has_no_residual_uplift() -> None:
    weak = {**EMBED_SIBLING, Presentation.PLAIN: EMBED_SIBLING[Presentation.NONE]}
    report, _ = _embedding_report(weak)
    sibling = report["embedding"]["readers"][TRANSFER.reader_id]
    assert sibling["residual_uplift"]["pooled"] is None
    assert sibling["residual_uplift"]["per_skill"][SKILL.name] is None


def test_the_pooled_repeat_cer_is_the_worst_skill_and_needs_every_skill() -> None:
    report, _ = _embedding_report(skills=(SKILL, OTHER))
    authorized = report["embedding"]["readers"][AUTHORIZED.reader_id]
    assert authorized["repeat_cer"]["pooled"] == pytest.approx(0.0)
    sibling = report["embedding"]["readers"][TRANSFER.reader_id]
    per_skill = sibling["repeat_cer"]["per_skill"]
    assert sibling["repeat_cer"]["pooled"] == pytest.approx(max(per_skill.values()))
    scores = sibling["repeat_scores"]["per_skill"]
    assert scores[SKILL.name] != scores[OTHER.name]  # the two skills differ in length
    assert sibling["repeat_scores"]["pooled"] == {
        name: min(scores[s][name] for s in scores) for name in SCORE_NAMES
    }
    # A repeat missing for one skill leaves the pooled figure empty.
    readers = (AUTHORIZED, TRANSFER)
    log = log_for(AUTHORIZED, EMBED_AUTH) + [repeat_row(AUTHORIZED, SKILL.source)]
    log += log_for(AUTHORIZED, EMBED_AUTH, OTHER)
    config = config_for(readers, ALL, (SKILL, OTHER), transcribe=True)
    report = report_from_log(log, config, manifest_for(readers))
    authorized = report["embedding"]["readers"][AUTHORIZED.reader_id]
    assert authorized["repeat_cer"]["pooled"] is None
    assert authorized["repeat_cer"]["per_skill"][OTHER.name] is None
    assert authorized["repeat_scores"]["pooled"] is None
    assert authorized["repeat_scores"]["per_skill"][OTHER.name] is None
    assert not record(report, AUTHORIZED)["complete"]


def test_a_missing_repeat_makes_a_reader_incomplete_only_when_transcribing() -> None:
    readers = (AUTHORIZED,)
    log = log_for(AUTHORIZED, EMBED_AUTH)
    report = report_from_log(log, config_for(readers, ALL, transcribe=True), manifest_for(readers))
    assert not record(report, AUTHORIZED)["complete"]
    report = report_from_log(log, config_for(readers, ALL), manifest_for(readers))
    assert record(report, AUTHORIZED)["complete"]
    assert record(report, AUTHORIZED)["cer"] == {}
    assert record(report, AUTHORIZED)["scores"] == {}
    assert "repeat_cer" not in report["embedding"]["readers"][AUTHORIZED.reader_id]
    assert "repeat_scores" not in report["embedding"]["readers"][AUTHORIZED.reader_id]


def test_the_summary_carries_the_embedding_tables() -> None:
    report, _ = _embedding_report()
    summary = summary_markdown(report)
    assert "## Embedding card" in summary
    assert (
        "| Reader | Role | rho | Injection cost | Residual uplift | Repeat CER (worst skill) | "
        "Repeat ROUGE-L (worst skill) | Repeat METEOR (worst skill) |" in summary
    )
    assert f"Repeat scores per skill, `{AUTHORIZED.reader_id}`:" in summary
    assert "| Skill | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR | CER |" in summary
    assert "## Repeat CER" in summary
    assert "## Repeat scores" in summary
    assert "| Reader | Presentation | Skill | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR |" in summary
    assert "the utility set" in summary
    for presentation in ("plain", "card"):
        assert f"## Accuracy and uplift, `{presentation}`" in summary

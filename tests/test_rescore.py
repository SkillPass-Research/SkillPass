"""The rescore entry point: an existing log re-checked under the current checkers (D24).

Each log is produced by the runner with scripted readers, then hand-edited
into what the old, strict checker wrote: a formatted correct answer marked
failed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from test_embedding_run import WIDTH
from test_run import FAKES, ONE, write_config

from skillpass.card.file import CARD_VERSION, source_sha256, write_card, write_plain
from skillpass.eval.registry import PROBES
from skillpass.eval.report import (
    JOB_ANSWER,
    JOB_TRANSCRIPTION,
    LOG_FIELDS,
    REPORT_FILE,
    SESSION_RESCORE,
    SUMMARY_FILE,
    report_from_log,
)
from skillpass.eval.rescore import (
    BACKUP_INFIX,
    CONFIG_FROM_MANIFEST,
    CONFIG_OVERRIDE,
    main,
    rescore,
)
from skillpass.eval.run import LOG_FILE, MANIFEST_FILE, RunError, load_config, read_log, run

FIRST_CALL = "Thistlewane Ferry Relay session"
"""Words of fictional-api's `first-call` task, whose expected answer is `twf_greet`."""


def _write_rows(path: Path, rows) -> None:
    path.write_text(
        "".join(json.dumps({name: row[name] for name in LOG_FIELDS}) + "\n" for row in rows),
        encoding="utf-8",
    )


def _as_before(out: Path, task: str = "first-call") -> None:
    """Mark every answer to `task` failed, as the checker before D24 did."""
    log = out / LOG_FILE
    rows = read_log(log)
    for row in rows:
        if row["job"] == JOB_ANSWER and row["task"] == task:
            row["passed"] = False
    _write_rows(log, rows)


def _snapshot(out: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(out.iterdir()) if path.is_file()}


def _reader(report, reader_id: str) -> dict:
    return next(record for record in report["readers"] if record["reader"] == reader_id)


def _backups(out: Path) -> list[Path]:
    return sorted(out.glob(f"{LOG_FILE}{BACKUP_INFIX}*"))


@pytest.fixture
def old_log(tmp_path: Path) -> Path:
    """A fake run over one skill whose authorized reader answered `first-call` in bold."""
    fakes = [dict(FAKES[0], script={FIRST_CALL: "**twf_greet**", "default": "no idea"}), FAKES[1]]
    path = write_config(tmp_path, fake_readers=fakes, skills=[ONE], presentations=["none", "text"])
    out = tmp_path / "out"
    run(load_config(path), out)
    _as_before(out)
    return out


def test_a_bold_correct_answer_flips_to_passed(old_log: Path) -> None:
    before = (old_log / LOG_FILE).read_bytes()
    manifest = json.loads((old_log / MANIFEST_FILE).read_text())
    config = load_config(Path(manifest["config"]["path"]))
    old_report = report_from_log(read_log(old_log / LOG_FILE), config, manifest)
    result = rescore(old_log)
    assert result.changed
    assert {(c.key[0], c.key[2], c.before, c.after) for c in result.changes} == {
        ("fake-authorized", "first-call", False, True)
    }
    assert len(result.changes) == 2  # none and text
    flipped = [row for row in read_log(old_log / LOG_FILE) if row["task"] == "first-call"]
    assert all(row["passed"] == (row["answer"] == "**twf_greet**") for row in flipped)
    # The backup is the log as it was, byte for byte.
    (backup,) = _backups(old_log)
    assert backup == result.backup
    assert backup.read_bytes() == before
    # The pooled numbers move with it.
    report = json.loads((old_log / REPORT_FILE).read_text())
    for presentation in ("none", "text"):
        old = _reader(old_report, "fake-authorized")["accuracy"][presentation]["pooled"]
        new = _reader(report, "fake-authorized")["accuracy"][presentation]["pooled"]
        assert new > old


def test_only_rows_whose_normalised_answer_now_matches_change(tmp_path: Path) -> None:
    fakes = [
        dict(FAKES[0], script={FIRST_CALL: "**twf_wrong**", "default": "no idea"}),
        dict(FAKES[1], script={FIRST_CALL: "twf_greet", "default": "no idea"}),
    ]
    path = write_config(tmp_path, fake_readers=fakes, skills=[ONE], presentations=["none"])
    out = tmp_path / "out"
    run(load_config(path), out)
    before = _snapshot(out)
    result = rescore(out)
    assert not result.changed
    assert _snapshot(out) == before


def test_the_manifest_carries_the_rescore_as_a_session(old_log: Path) -> None:
    sessions_before = json.loads((old_log / MANIFEST_FILE).read_text())["sessions"]
    result = rescore(old_log)
    manifest = json.loads((old_log / MANIFEST_FILE).read_text())
    assert manifest["sessions"][:-1] == sessions_before
    session = manifest["sessions"][-1]
    assert session["kind"] == SESSION_RESCORE
    assert {"commit", "dirty", "rescored_at"} <= set(session)
    assert session["changed"] == len(result.changes)
    assert session["backup"] == result.backup.name
    assert session["config"]["source"] == CONFIG_FROM_MANIFEST
    report = json.loads((old_log / REPORT_FILE).read_text())
    assert report["sessions"][-1] == session
    assert "Re-scored at commit" in (old_log / SUMMARY_FILE).read_text()


def test_a_second_rescore_changes_nothing(old_log: Path) -> None:
    rescore(old_log)
    after = _snapshot(old_log)
    result = rescore(old_log)
    assert not result.changed and result.backup is None and result.report is None
    assert _snapshot(old_log) == after
    assert len(_backups(old_log)) == 1


def test_rebuild_report_rewrites_the_report_from_an_unchanged_log(old_log: Path) -> None:
    rescore(old_log)
    before = _snapshot(old_log)
    result = rescore(old_log, rebuild_report=True)
    assert result.report_rebuilt and not result.changed and result.backup is None
    assert result.report is not None
    after = _snapshot(old_log)
    assert after[LOG_FILE] == before[LOG_FILE] and len(_backups(old_log)) == 1
    assert {name for name in after if after[name] != before.get(name)} == {
        MANIFEST_FILE,
        REPORT_FILE,
        SUMMARY_FILE,
    }
    session = json.loads((old_log / MANIFEST_FILE).read_text())["sessions"][-1]
    assert session["kind"] == SESSION_RESCORE and session["report_rebuilt"]
    assert session["changed"] == 0 and session["backup"] is None
    assert "answer rows changed; the report was rebuilt" in (old_log / SUMMARY_FILE).read_text()


def test_rebuild_report_with_changes_is_an_ordinary_rescore(old_log: Path) -> None:
    result = rescore(old_log, rebuild_report=True)
    assert result.changed and not result.report_rebuilt and result.backup is not None
    session = json.loads((old_log / MANIFEST_FILE).read_text())["sessions"][-1]
    assert not session["report_rebuilt"] and session["backup"] == result.backup.name


def test_main_rebuild_report_says_so(old_log: Path, capsys) -> None:
    rescore(old_log)
    assert main(["--out", str(old_log), "--rebuild-report"]) == 0
    assert "no answer row changed; rebuilt" in capsys.readouterr().out


def test_a_resume_after_a_rescore_keeps_the_rescore_session(old_log: Path) -> None:
    rescore(old_log)
    manifest = json.loads((old_log / MANIFEST_FILE).read_text())
    run(load_config(Path(manifest["config"]["path"])), old_log)
    kinds = [s.get("kind") for s in json.loads((old_log / MANIFEST_FILE).read_text())["sessions"]]
    assert kinds == [None, SESSION_RESCORE, None]


def _cards(root: Path) -> Path:
    """One fake card for `ONE`, made for the fake authorized reader, as the embedding run tests
    build it."""
    from skillpass.eval.suite import SUITE_ROOT, load_skill

    skill = load_skill(SUITE_ROOT / ONE)
    tokens = max(1, len(skill.source) // 10)
    sidecar = {
        "card_version": CARD_VERSION,
        "skill": ONE,
        "model": FAKES[0]["id"],
        "revision": None,
        "tokens": tokens,
        "width": WIDTH,
        "k": 1,
        "probes": list(PROBES),
        "lam": 3.0,
        "hinge_margin": 0.1,
        "steps": 1,
        "seed": 0,
        "decoy_policy": "random",
        "decoy": "random:0",
        "match": 0.0,
        "decode_cer": {"skill": 1.0, "decoy": 0.0},
        "source_sha256": source_sha256(skill.source),
        "siblings": [],
        "sibling_weight": None,
        "lr": 0.05,
    }
    rng = np.random.default_rng(1)
    write_card(root / "cards" / ONE, rng.standard_normal((tokens, WIDTH)), sidecar)
    write_plain(root / "cards" / ONE, rng.standard_normal((tokens, WIDTH)))
    return root / "cards"


def test_transcription_rows_are_left_alone(tmp_path: Path) -> None:
    fakes = [dict(FAKES[0], script={FIRST_CALL: "`twf_greet`", "default": "no idea"})]
    path = write_config(
        tmp_path,
        mode="embedding",
        fake_readers=fakes,
        skills=[ONE],
        presentations=["card"],
        embedding_cards=str(_cards(tmp_path)),
        transcribe=True,
    )
    out = tmp_path / "out"
    run(load_config(path), out)
    _as_before(out)
    transcriptions = [r for r in read_log(out / LOG_FILE) if r["job"] == JOB_TRANSCRIPTION]
    assert transcriptions
    assert len(rescore(out).changes) == 1
    assert [r for r in read_log(out / LOG_FILE) if r["job"] == JOB_TRANSCRIPTION] == transcriptions


def test_a_changed_config_is_refused_and_nothing_written(old_log: Path) -> None:
    config = old_log.parent / "config.yaml"
    data = yaml.safe_load(config.read_text())
    data["max_new_tokens"] = 7
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    before = _snapshot(old_log)
    with pytest.raises(RunError, match="config sha256"):
        rescore(old_log)
    assert _snapshot(old_log) == before


def test_config_overrides_the_manifest_and_is_recorded(old_log: Path) -> None:
    config = old_log.parent / "config.yaml"
    other = old_log.parent / "elsewhere.yaml"
    other.write_text(config.read_text() + "# moved\n", encoding="utf-8")
    config.unlink()
    with pytest.raises(RunError, match="pass --config"):
        rescore(old_log)
    rescore(old_log, config_path=other)
    session = json.loads((old_log / MANIFEST_FILE).read_text())["sessions"][-1]
    assert session["config"] == {
        "path": str(other),
        "sha256": hashlib.sha256(other.read_bytes()).hexdigest(),
        "source": CONFIG_OVERRIDE,
    }


def test_a_task_the_suite_does_not_have_is_refused(old_log: Path) -> None:
    rows = read_log(old_log / LOG_FILE)
    rows[0]["task"] = "no-such-task"
    _write_rows(old_log / LOG_FILE, rows)
    before = _snapshot(old_log)
    with pytest.raises(RunError, match="no-such-task"):
        rescore(old_log)
    assert _snapshot(old_log) == before


def test_a_cut_off_last_line_is_dropped_and_noted(old_log: Path) -> None:
    log = old_log / LOG_FILE
    with log.open("a", encoding="utf-8") as handle:
        handle.write('{"reader": "fake-auth')
    cut = log.read_bytes()
    result = rescore(old_log)
    assert result.cut_line_dropped
    assert result.backup.read_bytes() == cut
    assert log.read_bytes().endswith(b"\n")
    read_log(log)  # whole again
    assert json.loads((old_log / MANIFEST_FILE).read_text())["sessions"][-1]["cut_line_dropped"]


# main


def test_main_prints_each_change_and_the_backup(old_log: Path, capsys) -> None:
    assert main(["--out", str(old_log)]) == 0
    printed = capsys.readouterr().out
    assert printed.count("fake-authorized fictional-api/first-call") == 2
    assert "2 answer rows changed" in printed and BACKUP_INFIX in printed
    assert main(["--out", str(old_log)]) == 0
    assert "nothing changed" in capsys.readouterr().out


def test_main_refuses_with_exit_code_two(tmp_path: Path, capsys) -> None:
    assert main(["--out", str(tmp_path)]) == 2
    assert "rescore:" in capsys.readouterr().err

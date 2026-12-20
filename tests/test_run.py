"""The run entry point: config, loop, log, resume, manifest, and `main`.

Every test runs on fake or scripted readers and loads no model. Scripted
readers stand in for roster entries where a test needs a role or a
behaviour the config's fake readers cannot give: being unavailable,
failing mid-run, or truncating. The injection path is `test_embedding_run`'s.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from skillpass import env
from skillpass.eval import registry
from skillpass.eval.prompts import ANSWER_MAX_NEW_TOKENS, build_prompt
from skillpass.eval.registry import Presentation, Role
from skillpass.eval.report import (
    JOB_ANSWER,
    LOG_FIELDS,
    REPORT_FILE,
    STATUS_AVAILABLE,
    STATUS_FAILED,
    STATUS_UNAVAILABLE,
    SUMMARY_FILE,
    row_key,
)
from skillpass.eval.run import (
    LOG_FILE,
    MANIFEST_FILE,
    ConfigError,
    RunError,
    load_config,
    main,
    prepare_readers,
    read_log,
    run,
)
from skillpass.eval.suite import SUITE_ROOT, load_skill, load_suite
from skillpass.models.base import IDENTITY_KEYS, ReaderBase, ReaderError

EXAMPLE = env.REPO_ROOT / "experiments" / "example-fake.yaml"
SYNTHETIC = load_suite()
TASKS = sum(len(skill.tasks) for skill in SYNTHETIC)
ONE = "fictional-api"
ONE_TASKS = len(load_skill(SUITE_ROOT / ONE).tasks)
AUTHORIZED = registry.AUTHORIZED.reader_id
TRANSFER = next(e for e in registry.ROSTER if e.role is Role.TRANSFER_MATCH).reader_id

FAKES = [
    {"id": "fake-authorized", "role": "authorized", "script": {"default": "no idea"}},
    {"id": "fake-sibling", "role": "transfer_match", "script": {"default": "no idea"}},
]


def write_config(directory: Path, **fields) -> Path:
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(fields), encoding="utf-8")
    return path


def answers(rows) -> list[dict]:
    return [row for row in rows if row["job"] == JOB_ANSWER]


class Scripted(ReaderBase):
    """A reader for a roster entry, scripted, recording its calls, loading nothing."""

    def __init__(
        self,
        entry: registry.Reader,
        answers: dict[str, str] | None = None,
        *,
        available: bool = True,
        fail_after: int | None = None,
        finish: str = "stop",
    ) -> None:
        self.entry = entry
        self.answers = answers or {}
        self._available = available
        self.fail_after = fail_after
        self.finish = finish
        self.calls: list[tuple[str, int]] = []
        self.closed = 0
        if not available:
            self.unavailable_reason = "no access in this test"

    def available(self) -> bool:
        return self._available

    def read(self, prompt: str, *, max_new_tokens: int) -> str:
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise ReaderError(self.entry.reader_id, "out of memory in this test")
        self.calls.append((prompt, max_new_tokens))
        self.last_finish_reason = self.finish
        for key, answer in self.answers.items():
            if key in prompt:
                return answer
        return "no idea"

    def identity(self) -> dict[str, str]:
        identity = dict.fromkeys(IDENTITY_KEYS, "test")
        identity.update(reader_id=self.entry.reader_id, revision=str(self.entry.revision))
        return identity

    def close(self) -> None:
        self.closed += 1


def factory_of(readers: dict[str, Scripted]):
    """A reader factory that hands out the given readers by identifier."""

    def factory(entry, script):
        assert script is None
        return readers[entry.reader_id]

    return factory


def scripted(*reader_ids: str, **overrides) -> dict[str, Scripted]:
    entries = {entry.reader_id: entry for entry in registry.ROSTER}
    return {rid: Scripted(entries[rid], **overrides.get(rid, {})) for rid in reader_ids}


# the example and the row count


def test_the_example_config_runs_to_completion(tmp_path: Path) -> None:
    config = load_config(EXAMPLE)
    report = run(config, tmp_path)
    rows = read_log(tmp_path / LOG_FILE)
    assert config.presentations == (Presentation.NONE, Presentation.TEXT)
    assert len(rows) == len(config.readers) * TASKS * 2
    assert all(set(row) == set(LOG_FIELDS) for row in rows)
    assert all(row["job"] == JOB_ANSWER for row in rows)
    assert (tmp_path / REPORT_FILE).is_file()
    assert (tmp_path / SUMMARY_FILE).is_file()
    assert report["fake"] is True
    assert report["verdict"] is None
    assert report["rows"] == len(rows)
    assert "FAKE READERS" in (tmp_path / SUMMARY_FILE).read_text()


def test_each_presentation_gets_its_prompt(tmp_path: Path) -> None:
    readers = scripted(AUTHORIZED)
    path = write_config(
        tmp_path, readers=[AUTHORIZED], skills=[ONE], presentations=["none", "text"]
    )
    run(load_config(path), tmp_path / "out", reader_factory=factory_of(readers))
    skill = load_skill(SUITE_ROOT / ONE)
    task = skill.tasks[0]
    prompts = {prompt for prompt, _ in readers[AUTHORIZED].calls}
    assert build_prompt("none", task.text) in prompts
    assert build_prompt("text", task.text, skill.source) in prompts
    assert len(readers[AUTHORIZED].calls) == 2 * ONE_TASKS
    assert all(budget == ANSWER_MAX_NEW_TOKENS for _, budget in readers[AUTHORIZED].calls)


def test_the_answer_budget_is_the_config_s(tmp_path: Path) -> None:
    readers = scripted(AUTHORIZED)
    path = write_config(
        tmp_path, readers=[AUTHORIZED], skills=[ONE], presentations=["none"], max_new_tokens=99
    )
    run(load_config(path), tmp_path / "out", reader_factory=factory_of(readers))
    assert {budget for _, budget in readers[AUTHORIZED].calls} == {99}


# resume


def test_a_second_run_adds_no_rows_and_rewrites_the_report(tmp_path: Path) -> None:
    config = load_config(EXAMPLE)
    run(config, tmp_path)
    before = read_log(tmp_path / LOG_FILE)
    (tmp_path / REPORT_FILE).unlink()
    (tmp_path / SUMMARY_FILE).unlink()
    run(config, tmp_path)
    assert read_log(tmp_path / LOG_FILE) == before
    assert (tmp_path / REPORT_FILE).is_file()
    assert (tmp_path / SUMMARY_FILE).is_file()
    manifest = json.loads((tmp_path / MANIFEST_FILE).read_text())
    assert len(manifest["sessions"]) == 2
    assert manifest["cards"] == {skill.name: {} for skill in SYNTHETIC}


def test_a_truncated_log_resumes(tmp_path: Path) -> None:
    config = load_config(EXAMPLE)
    run(config, tmp_path)
    log = tmp_path / LOG_FILE
    full = read_log(log)
    lines = log.read_text().splitlines(keepends=True)
    # 37 whole rows and half of the 38th, as a killed run leaves them.
    log.write_text("".join(lines[:37]) + lines[37][: len(lines[37]) // 2])
    run(config, tmp_path)
    resumed = read_log(log)
    assert len(resumed) == len(full)
    assert {row_key(row) for row in resumed} == {row_key(row) for row in full}


def _cut_last_line(log: Path) -> bytes:
    lines = log.read_bytes().splitlines(keepends=True)
    log.write_bytes(b"".join(lines[:-1]) + lines[-1][: len(lines[-1]) // 2])
    return log.read_bytes()


def test_a_refused_resume_leaves_a_truncated_log_byte_for_byte(tmp_path: Path) -> None:
    data = yaml.safe_load(EXAMPLE.read_text())
    out = tmp_path / "out"
    run(load_config(write_config(tmp_path, **data)), out)
    cut = _cut_last_line(out / LOG_FILE)
    data["max_new_tokens"] = 64
    with pytest.raises(RunError, match="config sha256"):
        run(load_config(write_config(tmp_path, **data)), out)
    assert (out / LOG_FILE).read_bytes() == cut


def test_a_truncated_log_without_its_manifest_is_refused_and_left_alone(tmp_path: Path) -> None:
    config = load_config(EXAMPLE)
    run(config, tmp_path)
    cut = _cut_last_line(tmp_path / LOG_FILE)
    (tmp_path / MANIFEST_FILE).unlink()
    with pytest.raises(RunError, match=MANIFEST_FILE):
        run(config, tmp_path)
    assert (tmp_path / LOG_FILE).read_bytes() == cut


def test_read_log_refuses_a_cut_off_line_unless_allowed_and_never_writes(tmp_path: Path) -> None:
    run(load_config(EXAMPLE), tmp_path)
    log = tmp_path / LOG_FILE
    whole = len(read_log(log))
    cut = _cut_last_line(log)
    with pytest.raises(RunError, match="cut-off"):
        read_log(log)
    assert len(read_log(log, allow_cut=True)) == whole - 1
    assert log.read_bytes() == cut


class Crashing(Scripted):
    """A reader that raises something other than `ReaderError`, as a killed process would stop."""

    def read(self, prompt: str, *, max_new_tokens: int) -> str:
        if self.calls:
            raise RuntimeError("the process stops here in this test")
        return super().read(prompt, max_new_tokens=max_new_tokens)


def test_an_interrupted_fresh_run_leaves_no_stale_report(tmp_path: Path) -> None:
    """A crash inside a batch loses that batch's answers and nothing else: the log holds no row
    of it, and no report is left beside a log that stopped early."""
    path = write_config(tmp_path, readers=[AUTHORIZED], skills=[ONE], presentations=["none"])
    out = tmp_path / "out"
    run(load_config(path), out, reader_factory=factory_of(scripted(AUTHORIZED)))
    assert (out / REPORT_FILE).is_file() and (out / SUMMARY_FILE).is_file()
    crashing = {AUTHORIZED: Crashing(registry.AUTHORIZED)}
    with pytest.raises(RuntimeError, match="stops here"):
        run(load_config(path), out, fresh=True, reader_factory=factory_of(crashing))
    assert not (out / REPORT_FILE).exists()
    assert not (out / SUMMARY_FILE).exists()
    assert len(read_log(out / LOG_FILE)) == 0


def test_an_interrupted_resume_leaves_no_stale_report(tmp_path: Path) -> None:
    path = write_config(tmp_path, readers=[AUTHORIZED], skills=[ONE], presentations=["none"])
    out = tmp_path / "out"
    run(load_config(path), out, reader_factory=factory_of(scripted(AUTHORIZED)))
    log = out / LOG_FILE
    log.write_bytes(b"".join(log.read_bytes().splitlines(keepends=True)[:1]))
    crashing = {AUTHORIZED: Crashing(registry.AUTHORIZED)}
    with pytest.raises(RuntimeError, match="stops here"):
        run(load_config(path), out, reader_factory=factory_of(crashing))
    assert not (out / REPORT_FILE).exists()
    assert not (out / SUMMARY_FILE).exists()


def test_a_changed_config_refuses_to_resume_and_fresh_starts_a_new_log(tmp_path: Path) -> None:
    data = yaml.safe_load(EXAMPLE.read_text())
    out = tmp_path / "out"
    run(load_config(write_config(tmp_path, **data)), out)
    data["max_new_tokens"] = 64
    changed = load_config(write_config(tmp_path, **data))
    with pytest.raises(RunError, match="config sha256"):
        run(changed, out)
    run(changed, out, fresh=True)
    rows = read_log(out / LOG_FILE)
    assert len(answers(rows)) == len(FAKES) * TASKS * 2
    manifest = json.loads((out / MANIFEST_FILE).read_text())
    assert manifest["config"]["sha256"] == changed.sha256
    assert len(manifest["sessions"]) == 1 and manifest["sessions"][0]["fresh"] is True


def _edit_identity(out: Path, reader_id: str, **changes: str) -> None:
    path = out / MANIFEST_FILE
    manifest = json.loads(path.read_text())
    manifest["readers"][reader_id]["identity"].update(changes)
    path.write_text(json.dumps(manifest))


def test_a_reader_without_rows_may_change_identity_and_the_manifest_takes_the_new_one(
    tmp_path: Path, capsys
) -> None:
    path = write_config(
        tmp_path, readers=[AUTHORIZED, TRANSFER], skills=[ONE], presentations=["none"]
    )
    out = tmp_path / "out"
    first = scripted(AUTHORIZED, TRANSFER, **{TRANSFER: {"available": False}})
    run(load_config(path), out, reader_factory=factory_of(first))
    assert {row["reader"] for row in read_log(out / LOG_FILE)} == {AUTHORIZED}
    capsys.readouterr()
    _edit_identity(out, TRANSFER, revision="0" * 40)

    healthy = scripted(AUTHORIZED, TRANSFER)
    run(load_config(path), out, reader_factory=factory_of(healthy))
    assert len(healthy[TRANSFER].calls) == ONE_TASKS
    manifest = json.loads((out / MANIFEST_FILE).read_text())
    assert manifest["readers"][TRANSFER]["identity"] == healthy[TRANSFER].identity()
    err = capsys.readouterr().err
    assert f"resume: {TRANSFER} had no rows; its recorded identity is updated" in err
    assert f"resume: {AUTHORIZED}" not in err


def test_a_resume_over_a_log_with_no_rows_keeps_the_history_and_names_the_new_identities(
    tmp_path: Path, capsys
) -> None:
    path = write_config(
        tmp_path, readers=[AUTHORIZED, TRANSFER], skills=[ONE], presentations=["none"]
    )
    out = tmp_path / "out"
    unavailable = {"available": False}
    first = scripted(AUTHORIZED, TRANSFER, **{AUTHORIZED: unavailable, TRANSFER: unavailable})
    run(load_config(path), out, reader_factory=factory_of(first))
    assert read_log(out / LOG_FILE) == []
    capsys.readouterr()
    _edit_identity(out, AUTHORIZED, revision="0" * 40)

    healthy = scripted(AUTHORIZED, TRANSFER)
    run(load_config(path), out, reader_factory=factory_of(healthy))
    manifest = json.loads((out / MANIFEST_FILE).read_text())
    assert len(manifest["sessions"]) == 2
    assert manifest["readers"][AUTHORIZED]["identity"] == healthy[AUTHORIZED].identity()
    err = capsys.readouterr().err
    assert f"resume: {AUTHORIZED} had no rows; its recorded identity is updated" in err


def test_a_reader_with_rows_whose_identity_changed_refuses_to_resume(
    tmp_path: Path, capsys
) -> None:
    path = write_config(tmp_path, readers=[AUTHORIZED], skills=[ONE], presentations=["none"])
    out = tmp_path / "out"
    run(load_config(path), out, reader_factory=factory_of(scripted(AUTHORIZED)))
    run(load_config(path), out, reader_factory=factory_of(scripted(AUTHORIZED)))
    assert "resume:" not in capsys.readouterr().err
    _edit_identity(out, AUTHORIZED, revision="0" * 40)
    manifest = (out / MANIFEST_FILE).read_bytes()
    with pytest.raises(RunError, match="identities"):
        run(load_config(path), out, reader_factory=factory_of(scripted(AUTHORIZED)))
    assert (out / MANIFEST_FILE).read_bytes() == manifest


def test_the_manifest_records_the_commit(tmp_path: Path) -> None:
    run(load_config(EXAMPLE), tmp_path)
    session = json.loads((tmp_path / MANIFEST_FILE).read_text())["sessions"][0]
    assert set(session) == {"commit", "dirty", "fresh"}
    assert session["commit"] is None or len(session["commit"]) == 40


# the config


def fake(reader_id: str, role: str, script: dict[str, str] | None = None) -> dict:
    return {"id": reader_id, "role": role, "script": script or {"default": "a"}}


BASE = {"fake_readers": FAKES, "skills": "synthetic", "presentations": ["none"]}


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"colour": "blue"}, "colour"),
        ({"render": True}, "render"),  # the pixel channel's fields are unknown (D31)
        ({"pages": "somewhere"}, "pages"),
        ({"readers": ["no/such-model"]}, "readers"),
        ({"readers": ["Qwen/Qwen2-VL-7B-Instruct"]}, "readers"),  # retired with the record
        ({"readers": "every"}, "readers"),
        ({"fake_readers": None, "readers": None}, "readers"),
        ({"presentations": ["none", "hologram"]}, "presentations"),
        ({"presentations": ["none", "page"]}, "presentations"),
        ({"presentations": []}, "presentations"),
        ({"presentations": ["none", "none"]}, "presentations"),
        ({"presentations": ["card"]}, "presentations"),  # injected: needs mode embedding
        ({"embedding_cards": "somewhere"}, "embedding_cards"),
        ({"mode": "gate2"}, "mode"),
        ({"max_new_tokens": 0}, "max_new_tokens"),
        ({"transcribe_max_new_tokens": True}, "transcribe_max_new_tokens"),
        ({"transcribe": True}, "transcribe"),  # the repeat is of an injected tensor
        ({"transcribe": "yes"}, "transcribe"),
        ({"skills": ["no-such-skill"]}, "skills"),
        ({"skills": "everything"}, "skills"),
        ({"fake_readers": [fake("x", "boss")]}, "fake_readers"),
        ({"fake_readers": [fake("x", "authorized", {"a": "b"})]}, "fake_readers"),
        ({"fake_readers": [fake(AUTHORIZED, "authorized")]}, "fake_readers"),
        ({"fake_readers": [*FAKES, fake("x", "authorized")]}, "fake_readers"),
        ({"fake_readers": "nope"}, "fake_readers"),
    ],
)
def test_an_invalid_config_raises_naming_the_field(tmp_path: Path, change, field) -> None:
    data = {**BASE, **change}
    data = {key: value for key, value in data.items() if value is not None}
    with pytest.raises(ConfigError, match=repr(field)) as raised:
        load_config(write_config(tmp_path, **data))
    assert raised.value.field == field


def test_a_config_that_is_not_yaml_or_not_a_mapping_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("- just\n- a list\n")
    with pytest.raises(ConfigError, match="<root>"):
        load_config(path)
    path.write_text("skills: [unclosed\n")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(path)


def test_readers_all_is_the_roster_in_order(tmp_path: Path) -> None:
    config = load_config(
        write_config(tmp_path, readers="all", skills=[ONE], presentations=["none"])
    )
    assert config.readers == registry.ROSTER
    assert not config.fake
    assert config.authorized is registry.AUTHORIZED


def test_a_fake_run_never_writes_under_results(tmp_path: Path) -> None:
    out = env.REPO_ROOT / "results" / "example-fake-refused"
    with pytest.raises(RunError, match="fake"):
        run(load_config(EXAMPLE), out)
    assert not out.exists()


# readers that cannot run


def test_an_unavailable_reader_leaves_no_rows_and_is_recorded(tmp_path: Path) -> None:
    readers = scripted(AUTHORIZED, TRANSFER, **{TRANSFER: {"available": False}})
    path = write_config(
        tmp_path, readers=[AUTHORIZED, TRANSFER], skills=[ONE], presentations=["none", "text"]
    )
    report = run(load_config(path), tmp_path / "out", reader_factory=factory_of(readers))
    rows = read_log(tmp_path / "out" / LOG_FILE)
    assert {row["reader"] for row in rows} == {AUTHORIZED}
    assert readers[TRANSFER].calls == []
    record = next(r for r in report["readers"] if r["reader"] == TRANSFER)
    assert record["status"] == STATUS_UNAVAILABLE
    assert record["reason"] == "no access in this test"
    assert not record["complete"]
    assert next(r for r in report["readers"] if r["reader"] == AUTHORIZED)["complete"]


def test_a_reader_that_cannot_be_built_is_recorded_unavailable(tmp_path: Path) -> None:
    config = load_config(
        write_config(tmp_path, readers="all", skills=[ONE], presentations=["none"])
    )

    def factory(entry, script):
        if entry.reader_id == TRANSFER:
            raise NotImplementedError(f"{entry.reader_id!r}: not built yet")
        if entry.role is Role.TRANSFER_MATCH:
            raise ReaderError(entry.reader_id, "no access in this test")
        return Scripted(entry)

    prepared = {item.entry.reader_id: item for item in prepare_readers(config, factory)}
    assert prepared[TRANSFER].status == STATUS_UNAVAILABLE
    assert "not built yet" in prepared[TRANSFER].reason
    assert prepared[registry.ROSTER[-1].reader_id].reason == "no access in this test"
    assert prepared[AUTHORIZED].status == STATUS_AVAILABLE


def test_a_reader_error_mid_run_records_the_reader_failed_and_resume_retries(
    tmp_path: Path,
) -> None:
    """A reader that fails inside a batch is recorded failed with the reason; the batch is left
    whole for a resume, which asks it again and nothing else."""
    path = write_config(
        tmp_path, readers=[AUTHORIZED, TRANSFER], skills=[ONE], presentations=["none"]
    )
    out = tmp_path / "out"
    failing = scripted(AUTHORIZED, TRANSFER, **{AUTHORIZED: {"fail_after": 3}})
    report = run(load_config(path), out, reader_factory=factory_of(failing))
    rows = read_log(out / LOG_FILE)
    assert sum(1 for row in rows if row["reader"] == AUTHORIZED) == 0
    assert sum(1 for row in rows if row["reader"] == TRANSFER) == ONE_TASKS
    assert failing[AUTHORIZED].closed == 1
    record = next(r for r in report["readers"] if r["reader"] == AUTHORIZED)
    assert record["status"] == STATUS_FAILED
    assert record["reason"] == "out of memory in this test"
    assert not record["complete"]

    healthy = scripted(AUTHORIZED, TRANSFER)
    report = run(load_config(path), out, reader_factory=factory_of(healthy))
    assert len(healthy[AUTHORIZED].calls) == ONE_TASKS
    assert healthy[TRANSFER].calls == []
    record = next(r for r in report["readers"] if r["reader"] == AUTHORIZED)
    assert record["status"] == STATUS_AVAILABLE and record["complete"]


def test_every_reader_is_closed_when_its_rows_are_done(tmp_path: Path) -> None:
    readers = scripted(AUTHORIZED, TRANSFER)
    path = write_config(
        tmp_path, readers=[AUTHORIZED, TRANSFER], skills=[ONE], presentations=["none"]
    )
    run(load_config(path), tmp_path / "out", reader_factory=factory_of(readers))
    assert all(reader.closed == 1 for reader in readers.values())


# batching


class Batched(Scripted):
    """A scripted reader that records how many prompts each `read_many` call carried."""

    def __init__(self, entry: registry.Reader) -> None:
        super().__init__(entry)
        self.batches: list[int] = []

    def read_many(self, prompts, *, max_new_tokens: int) -> list[str]:
        self.batches.append(len(prompts))
        return super().read_many(prompts, max_new_tokens=max_new_tokens)


def test_every_skill_s_tasks_under_one_presentation_go_to_the_reader_as_one_batch(
    tmp_path: Path, monkeypatch
) -> None:
    """The runner asks a reader for all the pending tasks of a presentation across the skills at
    once, cut at `READ_BATCH`, and writes each batch's rows when it returns."""
    import skillpass.eval.run as run_module

    other = "vell-units"
    tasks = ONE_TASKS + len(load_skill(SUITE_ROOT / other).tasks)
    path = write_config(
        tmp_path, readers=[AUTHORIZED], skills=[ONE, other], presentations=["none", "text"]
    )
    reader = Batched(registry.AUTHORIZED)
    run(load_config(path), tmp_path / "out", reader_factory=factory_of({AUTHORIZED: reader}))
    assert reader.batches == [tasks, tasks]
    assert len(read_log(tmp_path / "out" / LOG_FILE)) == 2 * tasks
    # A resume with some rows done asks only for the rest, still as one batch per presentation.
    log = tmp_path / "out" / LOG_FILE
    lines = log.read_text().splitlines(keepends=True)
    log.write_text("".join(lines[:5]))
    again = Batched(registry.AUTHORIZED)
    run(load_config(path), tmp_path / "out", reader_factory=factory_of({AUTHORIZED: again}))
    assert again.batches == [tasks - 5, tasks]
    # The cap splits a presentation's prompts into batches of at most READ_BATCH.
    monkeypatch.setattr(run_module, "READ_BATCH", 7)
    capped = Batched(registry.AUTHORIZED)
    run(load_config(path), tmp_path / "capped", reader_factory=factory_of({AUTHORIZED: capped}))
    assert capped.batches == [7, 7, 6, 7, 7, 6]


# row fields


def test_truncated_answers_are_checked_as_they_are_and_counted(tmp_path: Path) -> None:
    readers = scripted(AUTHORIZED, **{AUTHORIZED: {"finish": "length"}})
    path = write_config(tmp_path, readers=[AUTHORIZED], skills=[ONE], presentations=["none"])
    report = run(load_config(path), tmp_path / "out", reader_factory=factory_of(readers))
    rows = read_log(tmp_path / "out" / LOG_FILE)
    assert all(row["truncated"] is True for row in rows)
    assert report["readers"][0]["truncated"]["none"] == ONE_TASKS
    assert report["readers"][0]["accuracy"]["none"]["pooled"] is not None


def test_a_scripted_right_answer_is_checked_and_lifts_the_text_row(tmp_path: Path) -> None:
    answers_ = {AUTHORIZED: {"answers": {"Thistlewane Ferry Relay session": "twf_greet"}}}
    readers = scripted(AUTHORIZED, **answers_)
    path = write_config(
        tmp_path, readers=[AUTHORIZED], skills=[ONE], presentations=["none", "text"]
    )
    report = run(load_config(path), tmp_path / "out", reader_factory=factory_of(readers))
    rows = read_log(tmp_path / "out" / LOG_FILE)
    assert sum(1 for row in rows if row["passed"]) == 2  # once under none, once under text
    assert report["readers"][0]["uplift"]["text"]["pooled"] == pytest.approx(0.0)


# main


def test_main_writes_the_report_and_exits_zero(tmp_path: Path, capsys) -> None:
    assert main(["--config", str(EXAMPLE), "--out", str(tmp_path)]) == 0
    assert (tmp_path / REPORT_FILE).is_file()
    assert "No verdict" in capsys.readouterr().out


def test_main_exits_nonzero_naming_the_field_of_an_invalid_config(tmp_path: Path, capsys) -> None:
    path = write_config(tmp_path, **{**BASE, "max_new_tokens": -1})
    assert main(["--config", str(path), "--out", str(tmp_path / "out")]) == 2
    assert "'max_new_tokens'" in capsys.readouterr().err


def test_presentations_run_in_enum_order_whatever_the_config_says(tmp_path: Path) -> None:
    path = write_config(tmp_path, fake_readers=FAKES, skills=[ONE], presentations=["text", "none"])
    assert load_config(path).presentations == (Presentation.NONE, Presentation.TEXT)

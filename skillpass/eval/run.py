"""The run entry point: one config in, an answer log and a report out.

    python -m skillpass.eval.run --config experiments/<name>.yaml --out results/<name>

ARCHITECTURE.md §4.2 and §8. The runner shows every skill in the config to
every reader in every presentation it asks for, checks each answer, and
appends one row per check to `<out>/answers.jsonl` as it goes. Rerunning
over the same `--out` skips the rows already there, so a run that stopped
resumes; `manifest.json` beside the log records what the rows were produced
from, and a mismatch refuses to resume unless `--fresh` is passed. A
reader's identity is compared (`base.RESUME_KEYS`) only once it has rows; a
reader without rows may change identity, and the manifest records the new
one. When the loop is done, `report.py` computes `report.json` and
`summary.md` from the log alone.

The loop runs reader, skill, presentation, task, so each model loads once
and is released before the next. The runner loads nothing itself: readers
load lazily on their first call. A reader that is not available is
recorded with its reason and the run goes on; a reader that fails while
answering is recorded as failed, its remaining rows are left for a resume.
The exit code is zero whenever the report is written, whatever the verdict.

`none` and `text` go through the token path. `plain` and `card` need
`mode: embedding` and a directory of cards: the reader is given the `text`
prompt with the tensor spliced in where the skill's source stands (D19,
D26), and with `transcribe: true` the repeat prompt too, whose answer is
scored as repeat CER (§4.2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import numpy as np
import yaml

from skillpass import env
from skillpass.card.file import CARD_FILE, PLAIN_FILE, file_sha256, read_card, read_plain
from skillpass.eval import registry
from skillpass.eval.prompts import (
    ANSWER_MAX_NEW_TOKENS,
    REPEAT_MAX_NEW_TOKENS,
    REPEAT_PROMPT,
    build_prompt,
)
from skillpass.eval.registry import (
    EMBEDDING_PRESENTATIONS,
    TEXT_PRESENTATIONS,
    Presentation,
    Role,
)
from skillpass.eval.report import (
    JOB_ANSWER,
    JOB_TRANSCRIPTION,
    LOG_FIELDS,
    MODE_EMBEDDING,
    MODES,
    REPORT_FILE,
    STATUS_AVAILABLE,
    STATUS_FAILED,
    STATUS_UNAVAILABLE,
    SUMMARY_FILE,
    report_from_log,
    row_key,
    verdict_line,
    write_summary,
)
from skillpass.eval.suite import REAL_ROOT, Skill, check, load_all, load_suite
from skillpass.models.base import FAKE_FAMILY, RESUME_KEYS, ReaderError, make_reader

LOG_FILE = "answers.jsonl"
MANIFEST_FILE = "manifest.json"
RESULTS_DIR = "results"

CONFIG_FIELDS = frozenset(
    {
        "readers",
        "fake_readers",
        "skills",
        "presentations",
        "transcribe",
        "max_new_tokens",
        "transcribe_max_new_tokens",
        "mode",
        "embedding_cards",
    }
)
FAKE_FIELDS = frozenset({"id", "role", "script"})
ALL = "all"
SUITES = ("synthetic", "real", ALL)
EMBEDDING_GUARD_KEYS = (
    "card_version",
    "model",
    "revision",
    "k",
    "probes",
    "lam",
    "hinge_margin",
    "steps",
    "lr",
    "seed",
    "decoy",
    "decoy_policy",
    "siblings",
    "sibling_weight",
)
"""What the manifest records of a card's sidecar beside its bytes, and a resume compares."""
FAKE_NOTES = "a fake reader from the run config; never evidence"


class ConfigError(ValueError):
    """A run config that breaks the schema, naming the field."""

    def __init__(self, field: str, detail: str) -> None:
        self.field = field
        self.detail = detail
        super().__init__(f"config field {field!r}: {detail}")


class RunError(RuntimeError):
    """A run that cannot start or resume: a missing card, a stale log, a changed input."""


@dataclass(frozen=True)
class RunConfig:
    """A validated run config. Readers are in run order: roster order, then the fakes."""

    path: Path
    sha256: str
    readers: tuple[registry.Reader, ...]
    skills: tuple[Skill, ...]
    presentations: tuple[Presentation, ...]
    scripts: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    transcribe: bool = False
    max_new_tokens: int = ANSWER_MAX_NEW_TOKENS
    transcribe_max_new_tokens: int = REPEAT_MAX_NEW_TOKENS
    mode: str | None = None
    embedding_cards: Path | None = None
    """`mode: embedding`: the directory of `<skill>/card.safetensors` with `plain.safetensors`
    and the sidecar beside each (D26)."""

    @property
    def embedding(self) -> bool:
        return self.mode == MODE_EMBEDDING

    @property
    def fake(self) -> bool:
        """Whether any reader is a fake: such a run is never evidence."""
        return any(entry.family == FAKE_FAMILY for entry in self.readers)

    @property
    def authorized(self) -> registry.Reader | None:
        """The run's reader with the authorized role, if any."""
        return next((e for e in self.readers if e.role is Role.AUTHORIZED), None)


# the config


def _positive_int(data: Mapping, name: str, default: int) -> int:
    value = data.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(name, f"must be a positive integer, got {value!r}")
    return value


def _path(data: Mapping, name: str) -> Path | None:
    value = data.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ConfigError(name, f"must be a directory path, got {value!r}")
    return Path(value)


def _roster_readers(value: Any) -> tuple[registry.Reader, ...]:
    if value is None:
        return ()
    if value == ALL:
        return registry.ROSTER
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError("readers", f"must be {ALL!r} or a list of registry identifiers")
    if len(set(value)) != len(value):
        raise ConfigError("readers", "names a reader twice")
    known = {entry.reader_id for entry in registry.ROSTER}
    unknown = [v for v in value if v not in known]
    if unknown:
        raise ConfigError("readers", f"not in the registry roster: {unknown}")
    return tuple(entry for entry in registry.ROSTER if entry.reader_id in value)


def _fake_readers(value: Any) -> tuple[tuple[registry.Reader, ...], dict[str, dict[str, str]]]:
    if value is None:
        return (), {}
    if not isinstance(value, list):
        raise ConfigError("fake_readers", "must be a list of {id, role, script}")
    roster = {entry.reader_id for entry in registry.ROSTER}
    entries, scripts = [], {}
    for index, item in enumerate(value):
        where = f"entry {index}"
        if not isinstance(item, dict) or set(item) != FAKE_FIELDS:
            raise ConfigError("fake_readers", f"{where} must have exactly {sorted(FAKE_FIELDS)}")
        reader_id, role, script = item["id"], item["role"], item["script"]
        if not isinstance(reader_id, str) or not reader_id:
            raise ConfigError("fake_readers", f"{where}: id must be a non-empty string")
        if reader_id in roster or reader_id in scripts:
            raise ConfigError("fake_readers", f"{where}: id {reader_id!r} is already taken")
        if role not in {r.value for r in Role}:
            raise ConfigError(
                "fake_readers", f"{where}: role {role!r} is not one of {[r.value for r in Role]}"
            )
        if (
            not isinstance(script, dict)
            or "default" not in script
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in script.items())
        ):
            raise ConfigError(
                "fake_readers",
                f"{where}: script must map strings to strings and hold a 'default' answer",
            )
        entries.append(registry.Reader(Role(role), reader_id, FAKE_FAMILY, FAKE_NOTES))
        scripts[reader_id] = dict(script)
    return tuple(entries), scripts


def _skills(value: Any) -> tuple[Skill, ...]:
    if value == "synthetic":
        return load_suite()
    if value == "real":
        return load_suite(REAL_ROOT)
    if value == ALL:
        return load_all()
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        raise ConfigError("skills", f"must be one of {list(SUITES)} or a list of skill names")
    if len(set(value)) != len(value):
        raise ConfigError("skills", "names a skill twice")
    suite = load_all()
    unknown = sorted(set(value) - {skill.name for skill in suite})
    if unknown:
        raise ConfigError("skills", f"no such skill: {unknown}")
    return tuple(skill for skill in suite if skill.name in value)


def _presentations(value: Any) -> tuple[Presentation, ...]:
    names = [p.value for p in Presentation]
    if not isinstance(value, list) or not value:
        raise ConfigError("presentations", f"must be a non-empty list drawn from {names}")
    unknown = [v for v in value if v not in names]
    if unknown:
        raise ConfigError("presentations", f"{unknown} not in {names}")
    if len(set(value)) != len(value):
        raise ConfigError("presentations", "names a presentation twice")
    return tuple(p for p in Presentation if p.value in value)


def parse_config(data: Any, path: Path, sha256: str) -> RunConfig:
    """Validate a loaded config mapping, raising `ConfigError` naming the first bad field."""
    if not isinstance(data, dict):
        raise ConfigError("<root>", "the config must be a mapping")
    unknown = sorted(set(data) - CONFIG_FIELDS)
    if unknown:
        raise ConfigError(unknown[0], f"unknown field; the fields are {sorted(CONFIG_FIELDS)}")
    for required in ("skills", "presentations"):
        if required not in data:
            raise ConfigError(required, "is required")

    mode = data.get("mode")
    if mode is not None and mode not in MODES:
        raise ConfigError("mode", f"must be one of {list(MODES)}, got {mode!r}")
    embedding = mode == MODE_EMBEDDING

    roster = _roster_readers(data.get("readers"))
    fakes, scripts = _fake_readers(data.get("fake_readers"))
    readers = roster + fakes
    if not readers:
        raise ConfigError("readers", "the run names no reader")
    if sum(1 for entry in readers if entry.role is Role.AUTHORIZED) > 1:
        raise ConfigError("fake_readers", "more than one reader has the authorized role")

    presentations = _presentations(data["presentations"])
    skills = _skills(data["skills"])
    transcribe = data.get("transcribe", False)
    if not isinstance(transcribe, bool):
        raise ConfigError("transcribe", f"must be true or false, got {transcribe!r}")
    embedding_cards = _path(data, "embedding_cards")
    injected = any(p in EMBEDDING_PRESENTATIONS for p in presentations)
    if embedding:
        if not injected:
            raise ConfigError("presentations", "mode embedding needs plain or card")
        if embedding_cards is None:
            raise ConfigError("embedding_cards", "is required in mode embedding")
    else:
        if injected:
            raise ConfigError(
                "presentations", "plain and card are injected; they need mode embedding"
            )
        if embedding_cards is not None:
            raise ConfigError(
                "embedding_cards", "is an embedding field; this config is not mode embedding"
            )
    if transcribe and not injected:
        raise ConfigError("transcribe", "the repeat is of an injected tensor; list plain or card")

    return RunConfig(
        path=path,
        sha256=sha256,
        readers=readers,
        skills=skills,
        presentations=presentations,
        scripts=scripts,
        transcribe=transcribe,
        max_new_tokens=_positive_int(data, "max_new_tokens", ANSWER_MAX_NEW_TOKENS),
        transcribe_max_new_tokens=_positive_int(
            data, "transcribe_max_new_tokens", REPEAT_MAX_NEW_TOKENS
        ),
        mode=mode,
        embedding_cards=embedding_cards,
    )


def load_config(path: Path) -> RunConfig:
    """Read and validate the YAML config at `path`."""
    path = Path(path)
    raw = path.read_bytes()
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as error:
        raise ConfigError("<root>", f"{path} is not valid YAML: {error}") from error
    return parse_config(data, path, hashlib.sha256(raw).hexdigest())


# the log


def _parse_log(path: Path) -> tuple[list[dict[str, Any]], bytes, bool]:
    """The whole rows of the log, its unterminated last line, and whether that line is whole."""
    data = path.read_bytes()
    lines = data.split(b"\n")
    tail = lines.pop()
    rows = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise RunError(f"{path} line {number} is not JSON: {error}") from error
    if not tail.strip():
        return rows, tail, False
    try:
        rows.append(json.loads(tail))
    except json.JSONDecodeError:
        return rows, tail, False
    return rows, tail, True


def read_log(path: Path, *, allow_cut: bool = False) -> list[dict[str, Any]]:
    """The rows of the log at `path`, or none when it does not exist. Never writes.

    A last line cut off mid-write, by a run that was killed, is left out
    when `allow_cut` is true and refused otherwise; a bad line anywhere else
    is always refused. `repair_log` drops it from the file.
    """
    path = Path(path)
    if not path.exists():
        return []
    rows, tail, whole = _parse_log(path)
    if tail.strip() and not whole and not allow_cut:
        raise RunError(f"{path} ends in a cut-off line")
    return rows


def repair_log(path: Path) -> None:
    """Drop a cut-off last line from the log, or end a whole one with its newline."""
    path = Path(path)
    if not path.exists():
        return
    _, tail, whole = _parse_log(path)
    if whole:
        with path.open("ab") as handle:
            handle.write(b"\n")
    elif tail:
        with path.open("r+b") as handle:
            handle.truncate(path.stat().st_size - len(tail))


def _append(log: IO[str], row: Mapping[str, Any]) -> None:
    log.write(json.dumps({name: row[name] for name in LOG_FIELDS}) + "\n")
    log.flush()


def _row(entry, skill, task, presentation, job, answer, passed, truncated) -> dict:
    return {
        "reader": entry.reader_id,
        "skill": skill.name,
        "task": task,
        "presentation": presentation.value,
        "job": job,
        "answer": answer,
        "passed": passed,
        "truncated": truncated,
    }


# the cards


def _source_sha256(skill: Skill) -> str:
    return hashlib.sha256(skill.source.encode("utf-8")).hexdigest()


@dataclass
class EmbeddingCards:
    """Each skill's card and plain tensors, read before any reader is built."""

    cards: dict[str, np.ndarray] = field(default_factory=dict)
    plains: dict[str, np.ndarray] = field(default_factory=dict)
    records: dict[str, dict[str, Any]] = field(default_factory=dict)

    def record(self, skill: str) -> dict[str, dict[str, Any]]:
        """The manifest's records for `skill`'s tensors, which a resume guards."""
        return self.records.get(skill, {})


def prepare_embedding(config: RunConfig) -> EmbeddingCards:
    """Read every skill's card and plain tensors under `embedding_cards` (D26).

    The sidecar must name this skill and the run's authorized model and
    revision; a missing file raises naming the skill.
    """
    out = EmbeddingCards()
    if not config.embedding:
        return out
    authorized = config.authorized or registry.AUTHORIZED
    for skill in config.skills:
        directory = config.embedding_cards / skill.name
        try:
            card = read_card(directory)
            plain = read_plain(directory)
        except FileNotFoundError as error:
            raise RunError(f"{skill.name}: {error}") from error
        side = card.sidecar
        if side.get("skill") != skill.name:
            raise RunError(f"{directory}: the sidecar names skill {side.get('skill')!r}")
        if authorized.family != FAKE_FAMILY and (
            side.get("model") != authorized.reader_id or side.get("revision") != authorized.revision
        ):
            raise RunError(
                f"{directory}: the card was made for {side.get('model')} at "
                f"{side.get('revision')}, not {authorized.reader_id} at {authorized.revision}"
            )
        if side.get("source_sha256") != _source_sha256(skill):
            raise RunError(
                f"{directory}: the card was made from another version of {skill.name}; "
                "make it again from the current source"
            )
        if plain.shape != card.tensor.shape:
            raise RunError(f"{directory}: plain {plain.shape} and card {card.tensor.shape} differ")
        out.cards[skill.name] = card.tensor.astype(np.float32)
        out.plains[skill.name] = plain.astype(np.float32)
        guarded = {k: side.get(k) for k in EMBEDDING_GUARD_KEYS}
        out.records[skill.name] = {
            Presentation.CARD.value: {
                "path": str(directory / CARD_FILE),
                "sha256": file_sha256(directory / CARD_FILE),
                "source_sha256": _source_sha256(skill),
                **guarded,
            },
            Presentation.PLAIN.value: {
                "path": str(directory / PLAIN_FILE),
                "sha256": file_sha256(directory / PLAIN_FILE),
                "source_sha256": _source_sha256(skill),
            },
        }
    return out


# the manifest


def _commit() -> tuple[str | None, bool | None]:
    """The commit the code runs at, and whether tracked files differ from it."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=env.REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=env.REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return head, bool(status.strip())


def _guard_keys(key: str) -> tuple[str, ...]:
    """What a resume compares of one tensor's record: its bytes and its source, and for a card
    its sidecar's construction fields too."""
    if key == Presentation.CARD.value:
        return ("sha256", "source_sha256", *EMBEDDING_GUARD_KEYS)
    return ("sha256", "source_sha256")


def _guard(manifest: Mapping[str, Any], readers_with_rows: set[str]) -> dict[str, Any]:
    """The part of a manifest a resume must match."""
    cards = {
        skill: {key: {k: record.get(k) for k in _guard_keys(key)} for key, record in shown.items()}
        for skill, shown in manifest["cards"].items()
    }
    identities = {
        reader_id: {k: (record["identity"] or {}).get(k) for k in RESUME_KEYS}
        for reader_id, record in manifest["readers"].items()
        if reader_id in readers_with_rows and record.get("identity")
    }
    return {
        "config sha256": manifest["config"]["sha256"],
        "cards": cards,
        "identities": identities,
    }


def _check_resume(previous: Mapping[str, Any], current: Mapping[str, Any], rows) -> None:
    """Refuse a resume whose inputs changed; a reader without rows may change identity."""
    with_rows = {row["reader"] for row in rows}
    old, new = _guard(previous, with_rows), _guard(current, with_rows)
    shared = set(old["identities"]) & set(new["identities"])
    old["identities"] = {k: v for k, v in old["identities"].items() if k in shared}
    new["identities"] = {k: v for k, v in new["identities"].items() if k in shared}
    differ = [name for name in old if old[name] != new[name]]
    if differ:
        raise RunError(
            f"the log was produced from different inputs ({', '.join(differ)} changed"
            f"{_cards_differ(old['cards'], new['cards'])}); pass --fresh to start a new log"
        )


def _cards_differ(old: Mapping[str, Any], new: Mapping[str, Any]) -> str:
    """`: <skill> <key>, …` for every tensor whose guarded record changed, or nothing."""
    named = [
        f"{skill} {key}"
        for skill in sorted(set(old) | set(new))
        for key in sorted(set(old.get(skill, {})) | set(new.get(skill, {})))
        if old.get(skill, {}).get(key) != new.get(skill, {}).get(key)
    ]
    return f": {', '.join(named)}" if named else ""


def _changed_without_rows(
    previous: Mapping[str, Any], current: Mapping[str, Any], rows
) -> list[str]:
    """The readers with no rows whose recorded identity this session replaces."""
    with_rows = {row["reader"] for row in rows}
    old, new = previous.get("readers", {}), current["readers"]
    return [
        reader_id
        for reader_id in new
        if reader_id in old
        and reader_id not in with_rows
        and (old[reader_id] or {}).get("identity") != new[reader_id]["identity"]
    ]


def _write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


# readers

ReaderFactory = Callable[[registry.Reader, Mapping[str, str] | None], Any]


def default_factory(entry: registry.Reader, script: Mapping[str, str] | None) -> Any:
    """`make_reader`, which loads nothing."""
    return make_reader(entry, script=script)


@dataclass
class Prepared:
    """One reader, built and asked whether it can run, before anything loads."""

    entry: registry.Reader
    reader: Any
    status: str
    reason: str | None

    def record(self) -> dict[str, Any]:
        identity = None
        if self.reader is not None:
            identity = self.reader.identity()
        return {
            "role": self.entry.role.value,
            "identity": identity,
            "status": self.status,
            "reason": self.reason,
        }


def prepare_readers(config: RunConfig, factory: ReaderFactory) -> list[Prepared]:
    """Build every reader and call `available()`; one that cannot run is recorded, not raised."""
    prepared = []
    for entry in config.readers:
        try:
            reader = factory(entry, config.scripts.get(entry.reader_id))
        except (ReaderError, NotImplementedError) as error:
            reason = error.reason if isinstance(error, ReaderError) else str(error)
            prepared.append(Prepared(entry, None, STATUS_UNAVAILABLE, reason))
            continue
        if not reader.available():
            prepared.append(Prepared(entry, reader, STATUS_UNAVAILABLE, reader.unavailable_reason))
            continue
        prepared.append(Prepared(entry, reader, STATUS_AVAILABLE, None))
    return prepared


# the loop


READ_BATCH = 32
"""How many prompts a reader is asked at once. The tasks of every skill under one presentation
are batched together, and so are the repeats; a batch is cut here so its key-value cache fits."""


def _ask(reader, presentation: Presentation, tensors: EmbeddingCards, asks, budget: int):
    """Answer `asks`, `(skill, question)` pairs, under one presentation as one batch.

    `none` and `text` go through the token path. `plain` and `card` go
    through the injection path: the `text` prompt, with the tensor spliced
    in where the skill's source stands (D19, D26). Returns the answers and
    whether each was cut off at the budget.
    """
    if presentation in TEXT_PRESENTATIONS:
        prompts = [
            build_prompt(
                presentation, question, skill.source if presentation is Presentation.TEXT else None
            )
            for skill, question in asks
        ]
        answers = reader.read_many(prompts, max_new_tokens=budget)
    else:
        held = tensors.plains if presentation is Presentation.PLAIN else tensors.cards
        items = [
            (
                held[skill.name],
                build_prompt(Presentation.TEXT, question, skill.source),
                skill.source,
            )
            for skill, question in asks
        ]
        answers = reader.read_embeds_many(items, max_new_tokens=budget)
    truncated = [reason == "length" for reason in reader.last_finish_reasons]
    return answers, truncated


def _answer_rows(item: Prepared, config: RunConfig, tensors: EmbeddingCards, done, log) -> None:
    """Every row of one reader: each task of every skill under each presentation, batched by
    presentation, and after an injected tensor the repeat prompt when transcribing."""
    entry, reader = item.entry, item.reader
    for presentation in config.presentations:
        pending = [
            (skill, task)
            for skill in config.skills
            for task in skill.tasks
            if (entry.reader_id, skill.name, task.id, presentation.value, JOB_ANSWER) not in done
        ]
        for start in range(0, len(pending), READ_BATCH):
            batch = pending[start : start + READ_BATCH]
            asks = [(skill, task.text) for skill, task in batch]
            answers, truncated = _ask(reader, presentation, tensors, asks, config.max_new_tokens)
            for (skill, task), answer, cut in zip(batch, answers, truncated, strict=True):
                row = _row(
                    entry,
                    skill,
                    task.id,
                    presentation,
                    JOB_ANSWER,
                    answer,
                    check(task, answer),
                    cut,
                )
                _append(log, row)
                done.add((entry.reader_id, skill.name, task.id, presentation.value, JOB_ANSWER))
        if not (config.transcribe and presentation in EMBEDDING_PRESENTATIONS):
            continue
        repeats = [
            skill
            for skill in config.skills
            if (entry.reader_id, skill.name, None, presentation.value, JOB_TRANSCRIPTION)
            not in done
        ]
        for start in range(0, len(repeats), READ_BATCH):
            batch = repeats[start : start + READ_BATCH]
            asks = [(skill, REPEAT_PROMPT) for skill in batch]
            texts, truncated = _ask(
                reader, presentation, tensors, asks, config.transcribe_max_new_tokens
            )
            for skill, text, cut in zip(batch, texts, truncated, strict=True):
                row = _row(entry, skill, None, presentation, JOB_TRANSCRIPTION, text, None, cut)
                _append(log, row)
                done.add((entry.reader_id, skill.name, None, presentation.value, JOB_TRANSCRIPTION))


def run(
    config: RunConfig,
    out: Path,
    *,
    fresh: bool = False,
    reader_factory: ReaderFactory = default_factory,
) -> dict[str, Any]:
    """Run `config` into `out`, resuming any log there; write the report and return it."""
    out = Path(out)
    results = (env.REPO_ROOT / RESULTS_DIR).resolve()
    if config.fake and out.resolve().is_relative_to(results):
        raise RunError(
            f"a run with a fake reader never writes under {results}; choose another --out"
        )
    out.mkdir(parents=True, exist_ok=True)
    log_path, manifest_path = out / LOG_FILE, out / MANIFEST_FILE
    # Every check that can fail runs before anything in `out` changes, so a
    # refused run leaves the log and the manifest as they were.
    tensors = prepare_embedding(config)
    prepared = prepare_readers(config, reader_factory)
    if fresh:
        log_path.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)

    commit, dirty = _commit()
    manifest: dict[str, Any] = {
        "config": {"path": str(config.path), "sha256": config.sha256},
        "cards": {skill.name: tensors.record(skill.name) for skill in config.skills},
        "readers": {item.entry.reader_id: item.record() for item in prepared},
        "sessions": [],
    }
    rows = read_log(log_path, allow_cut=True)
    if rows and not manifest_path.is_file():
        raise RunError(f"{log_path} has no {MANIFEST_FILE} beside it; pass --fresh")
    # A manifest left by an earlier session makes this a resume, even when
    # that session wrote no rows: its history is kept and every replaced
    # identity is named. With no rows there is nothing to mix, so nothing
    # is refused.
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if rows:
            _check_resume(previous, manifest, rows)
        for reader_id in _changed_without_rows(previous, manifest, rows):
            print(
                f"resume: {reader_id} had no rows; its recorded identity is updated",
                file=sys.stderr,
            )
        manifest["sessions"] = list(previous.get("sessions", []))

    # The run goes ahead: from here on `out` changes. A report left from an
    # earlier session would describe a log that is about to grow, so it goes
    # until this session writes its own.
    repair_log(log_path)
    for name in (REPORT_FILE, SUMMARY_FILE):
        (out / name).unlink(missing_ok=True)
    manifest["sessions"].append({"commit": commit, "dirty": dirty, "fresh": fresh})
    _write_manifest(manifest_path, manifest)

    done = {row_key(row) for row in rows}
    with log_path.open("a", encoding="utf-8") as log:
        for item in prepared:
            if item.status != STATUS_AVAILABLE:
                continue
            try:
                _answer_rows(item, config, tensors, done, log)
            except ReaderError as error:
                item.status, item.reason = STATUS_FAILED, error.reason
            finally:
                item.reader.close()
            manifest["readers"][item.entry.reader_id] = item.record()
            _write_manifest(manifest_path, manifest)

    report = report_from_log(read_log(log_path), config, manifest)
    write_summary(report, out)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    # Before any reader asks for HF_TOKEN; the environment wins over the file.
    env.load_dotenv_from_repo_root()
    parser = argparse.ArgumentParser(prog="python -m skillpass.eval.run", description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="the experiment config")
    parser.add_argument("--out", type=Path, required=True, help="the results directory")
    parser.add_argument(
        "--fresh", action="store_true", help="discard any log in --out and start a new one"
    )
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        report = run(config, args.out, fresh=args.fresh)
    except (ConfigError, RunError) as error:
        print(f"run: {error}", file=sys.stderr)
        return 2
    print(verdict_line(report).replace("**", ""))
    print(f"run: wrote {args.out}/report.json and summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())

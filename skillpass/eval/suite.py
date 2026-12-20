"""The skill suites: the on-disk format, its loader, and the task checkers.

A skill lives in one directory under `skills/synthetic/<name>/`:

- `SKILL.md`, the skill document as an agent would receive it: plain Markdown,
  no front matter, between `MIN_WORDS` and `MAX_WORDS` whitespace-split tokens.
- `meta.yaml`, a mapping with `name` (equal to the directory name), `kind`
  (one of `KINDS`) and `identifiers` (at least `MIN_IDENTIFIERS` invented
  strings, each a raw case-sensitive substring of `SKILL.md`).
- `tasks.yaml`, a list of at least `MIN_TASKS` records `{id, text, checker,
  expected}`, where a `regex` task also carries `example`, a string its
  pattern fully matches. Between them the answers name at least
  `MIN_TASK_IDENTIFIERS` distinct identifiers, and every expected string and
  example is already in the form `normalise_answer` gives an answer.
- `transcription.txt`, the transcription target: `transcription_target` of
  `SKILL.md` and one trailing newline, written by `write_transcription` and
  never by hand.

A real skill lives under `skills/real/<name>/`, in the same format with three
differences. Its `SKILL.md` is a published document copied byte for byte, so
it may carry front matter and has a ceiling, `MAX_WORDS_REAL`, instead of a
word range. Its `meta.yaml` has kind `REAL_KIND`, and its identifiers are
distinctive strings lifted from the document. Its directory also holds
`LICENSE.txt`, the licence shipped beside the document, and `SOURCE.yaml`,
which says where both came from (`SOURCE_KEYS`).

The kind picks the rules, and each suite root accepts only its own family:
`load_suite` refuses a real skill in a synthetic suite and the reverse.

The loader refuses anything else with a `SuiteError` naming the skill and one
of the rule constants below. The identifier rules are the structural stand-in
for "unanswerable without the skill": every expected answer names something
invented, and everything invented is written in the document.

The floors, the word range and the identifier minimum are structural rules of
the suite's shape, not pass thresholds, so they live here and not in the
registry.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from skillpass.eval.text import normalise

MIN_SKILLS = 5
MIN_SKILLS_REAL = 3
MIN_TASKS = 10
MIN_WORDS = 300
MAX_WORDS = 600
# A real document is not ours to edit, so it has a ceiling and no floor.
MAX_WORDS_REAL = MAX_WORDS
MIN_IDENTIFIERS = 8
MIN_TASK_IDENTIFIERS = 5

KINDS = frozenset(
    {"fictional_api", "formatting_convention", "domain_checklist", "unit_system", "procedure"}
)
# The kind of every real skill. It sits beside KINDS, not in it: KINDS are the
# synthetic genres, and the kind picks which rules a skill is held to.
REAL_KIND = "real"
CHECKERS = frozenset({"exact", "regex", "contains_all"})
# What `normalise_answer` strips when a pair of it encloses the whole answer,
# longest first so that `**x**` loses both stars at once (D24).
EMPHASIS_DELIMITERS = ("**", "__", "`", "*", "_")
# A fenced code block, info string allowed, from the first line to the last.
_FENCED = re.compile(r"```[^\n`]*\n(.*?)\n?```", re.DOTALL)

SKILL_FILE = "SKILL.md"
META_FILE = "meta.yaml"
TASKS_FILE = "tasks.yaml"
TRANSCRIPTION_FILE = "transcription.txt"
LICENSE_FILE = "LICENSE.txt"
SOURCE_FILE = "SOURCE.yaml"

# How a person regenerates every transcription.txt under both roots;
# skills/README.md quotes it and a refusal names it.
REGENERATE_COMMAND = (
    'uv run python -c "from skillpass.eval.suite import REAL_ROOT, SUITE_ROOT, '
    "write_transcription; [write_transcription(d) for r in (SUITE_ROOT, REAL_ROOT) "
    "for d in sorted(r.iterdir()) if d.is_dir() and not d.name.startswith('.')]\""
)

META_KEYS = frozenset({"name", "kind", "identifiers"})
TASK_KEYS = frozenset({"id", "text", "checker", "expected"})
REGEX_TASK_KEYS = TASK_KEYS | {"example"}
# `license` is spelled as upstream spells it, and its value is an SPDX
# identifier. `commit` is the upstream commit the files were copied at, and
# the two blob SHA-1s are git's hashes of SKILL.md and LICENSE.txt there, so
# the copy can be checked without fetching anything.
SOURCE_KEYS = frozenset(
    {"repository", "commit", "path", "license", "skill_blob_sha1", "license_blob_sha1"}
)
SOURCE_HASH_KEYS = ("commit", "skill_blob_sha1", "license_blob_sha1")

# The rule names a SuiteError carries. Tests import these rather than restate them.
RULE_FILES_PRESENT = "files_present"
RULE_SCHEMA = "schema"
RULE_NO_UNKNOWN_KEYS = "no_unknown_keys"
RULE_NAME_MATCHES_DIRECTORY = "name_matches_directory"
RULE_KNOWN_KIND = "known_kind"
RULE_IDENTIFIER_COUNT = "identifier_count"
RULE_NO_FRONT_MATTER = "no_front_matter"
RULE_WORD_RANGE = "word_range"
RULE_IDENTIFIERS_IN_SKILL = "identifiers_in_skill"
RULE_TASK_COUNT = "task_count"
RULE_UNIQUE_TASK_IDS = "unique_task_ids"
RULE_KNOWN_CHECKER = "known_checker"
RULE_EXPECTED_NON_EMPTY = "expected_non_empty"
RULE_REGEX_EXAMPLE = "regex_example"
RULE_EXPECTED_NORMALISED = "expected_normalised"
RULE_EXPECTED_MENTIONS_IDENTIFIER = "expected_mentions_identifier"
RULE_IDENTIFIER_DIVERSITY = "identifier_diversity"
RULE_TRANSCRIPTION_MATCHES_SOURCE = "transcription_matches_source"
RULE_SKILL_COUNT = "skill_count"
RULE_KIND_MATCHES_ROOT = "kind_matches_root"
RULE_UNIQUE_SKILL_NAMES = "unique_skill_names"

RULES = frozenset(
    {
        RULE_FILES_PRESENT,
        RULE_SCHEMA,
        RULE_NO_UNKNOWN_KEYS,
        RULE_NAME_MATCHES_DIRECTORY,
        RULE_KNOWN_KIND,
        RULE_IDENTIFIER_COUNT,
        RULE_NO_FRONT_MATTER,
        RULE_WORD_RANGE,
        RULE_IDENTIFIERS_IN_SKILL,
        RULE_TASK_COUNT,
        RULE_UNIQUE_TASK_IDS,
        RULE_KNOWN_CHECKER,
        RULE_EXPECTED_NON_EMPTY,
        RULE_REGEX_EXAMPLE,
        RULE_EXPECTED_NORMALISED,
        RULE_EXPECTED_MENTIONS_IDENTIFIER,
        RULE_IDENTIFIER_DIVERSITY,
        RULE_TRANSCRIPTION_MATCHES_SOURCE,
        RULE_SKILL_COUNT,
        RULE_KIND_MATCHES_ROOT,
        RULE_UNIQUE_SKILL_NAMES,
    }
)

# Anchored to the repository from this file's location, never the working
# directory: skillpass/eval/suite.py -> the repository root is two levels up.
SUITE_ROOT = Path(__file__).resolve().parents[2] / "skills" / "synthetic"
REAL_ROOT = SUITE_ROOT.parent / "real"


class SuiteError(ValueError):
    """A skill, or the suite as a whole, breaks one named rule."""

    def __init__(self, skill: str, rule: str, detail: str = "") -> None:
        self.skill = skill
        self.rule = rule
        self.detail = detail
        message = f"skill {skill!r} breaks rule {rule!r}"
        super().__init__(f"{message}: {detail}" if detail else message)


@dataclass(frozen=True)
class Task:
    """One checkable job that needs the skill. `text` is what the reader is asked.

    `expected` is a string for `exact` and `regex`, and a tuple of strings for
    `contains_all`. `example` is set on `regex` tasks only.
    """

    id: str
    text: str
    checker: str
    expected: str | tuple[str, ...]
    example: str | None = None


@dataclass(frozen=True)
class Skill:
    """One skill document with its identifiers and its tasks.

    `transcription` is the transcription target CER is scored against: the
    source after `normalise`, Markdown syntax included.
    """

    name: str
    kind: str
    identifiers: tuple[str, ...]
    source: str
    transcription: str
    tasks: tuple[Task, ...]
    directory: Path


def _strip_emphasis(text: str) -> str:
    """Strip enclosing emphasis and backtick pairs, longest delimiter first, until none encloses."""
    stripped = True
    while stripped:
        stripped = False
        for delimiter in EMPHASIS_DELIMITERS:
            width = len(delimiter)
            if len(text) > 2 * width and text.startswith(delimiter) and text.endswith(delimiter):
                text = text[width:-width].strip()
                stripped = True
                break
    return text


def normalise_answer(text: str) -> str:
    """An answer with its formatting taken off, so a checker compares content (D24).

    In order: strip whitespace; if a fenced code block encloses the whole
    answer, drop its fence lines; strip enclosing pairs of `EMPHASIS_DELIMITERS`
    until none encloses the whole; strip one trailing full stop; then
    `normalise` (NFC and whitespace collapse). A full stop outside the
    emphasis, as in `**CL-S1**.`, is the one stripped, and the pairs it
    uncovers go after it. Nothing else: no case folding, no word removed.
    """
    text = text.strip()
    fenced = _FENCED.fullmatch(text)
    if fenced is not None and "```" not in fenced.group(1):
        text = fenced.group(1).strip()
    text = _strip_emphasis(text)
    if text.endswith("."):
        text = _strip_emphasis(text[:-1].strip())
    return normalise(text)


def check(task: Task, answer: str) -> bool:
    """Whether `answer` passes `task`'s checker, on `normalise_answer(answer)`.

    - `exact`: the normalised answer equals the expected string.
    - `regex`: the pattern fully matches the normalised answer.
    - `contains_all`: every listed string is a case-sensitive substring of the
      normalised answer.

    The loader holds every expected string and regex example to being a fixed
    point of `normalise_answer` (`RULE_EXPECTED_NORMALISED`), so normalising
    the expected side too would change nothing.
    """
    answer = normalise_answer(answer)
    if task.checker == "exact":
        return answer == task.expected
    if task.checker == "regex":
        return re.fullmatch(task.expected, answer) is not None
    if task.checker == "contains_all":
        return all(part in answer for part in task.expected)
    raise ValueError(f"unknown checker {task.checker!r}; expected one of {sorted(CHECKERS)}")


def count_words(source: str) -> int:
    """Whitespace-split tokens of the source, Markdown syntax included."""
    return len(source.split())


def transcription_target(source: str) -> str:
    """The transcription target of a skill document: `normalise` over its raw text.

    It takes the text, not a loaded `Skill`, so it runs on a skill the loader
    would refuse, which is exactly when a transcription needs regenerating.
    """
    return normalise(source)


def write_transcription(directory: Path) -> Path:
    """Write `transcription.txt` for the skill in `directory` and return its path.

    The file holds `transcription_target` of `SKILL.md` and one trailing
    newline, with Unix line endings on every platform.
    """
    directory = Path(directory)
    source = (directory / SKILL_FILE).read_text(encoding="utf-8")
    path = directory / TRANSCRIPTION_FILE
    path.write_text(transcription_target(source) + "\n", encoding="utf-8", newline="\n")
    return path


def load_skill(directory: Path, *, real: bool | None = None) -> Skill:
    """Load one skill directory, or raise `SuiteError` naming the rule it breaks.

    The kind in `meta.yaml` picks the rules. `real` is the family the caller
    expects: `True` refuses a synthetic kind, `False` refuses `REAL_KIND`, and
    `None` accepts either.
    """
    directory = Path(directory)
    label = directory.name

    for filename in (SKILL_FILE, META_FILE, TASKS_FILE, TRANSCRIPTION_FILE):
        if not (directory / filename).is_file():
            raise SuiteError(label, RULE_FILES_PRESENT, f"{filename} is missing")

    meta = _read_yaml(directory / META_FILE, label)
    name, kind, identifiers = _parse_meta(meta, label)
    if name != directory.name:
        raise SuiteError(
            label, RULE_NAME_MATCHES_DIRECTORY, f"directory is named {directory.name!r}"
        )
    known = KINDS | {REAL_KIND}
    if kind not in known:
        raise SuiteError(label, RULE_KNOWN_KIND, f"{kind!r} is not one of {sorted(known)}")
    is_real = kind == REAL_KIND
    if real is not None and is_real != real:
        holds = repr(REAL_KIND) if real else f"one of {sorted(KINDS)}"
        raise SuiteError(
            label, RULE_KIND_MATCHES_ROOT, f"kind {kind!r} in a suite that holds {holds}"
        )
    if is_real:
        for filename in (LICENSE_FILE, SOURCE_FILE):
            if not (directory / filename).is_file():
                raise SuiteError(label, RULE_FILES_PRESENT, f"{filename} is missing")
        _parse_source(_read_yaml(directory / SOURCE_FILE, label), label)
    if len(set(identifiers)) < MIN_IDENTIFIERS:
        raise SuiteError(
            label,
            RULE_IDENTIFIER_COUNT,
            f"{len(set(identifiers))} distinct identifiers, at least {MIN_IDENTIFIERS} needed",
        )

    source = (directory / SKILL_FILE).read_text(encoding="utf-8")
    words = count_words(source)
    if is_real:
        # A real document is drawn verbatim, front matter included (D17).
        if words > MAX_WORDS_REAL:
            raise SuiteError(
                label, RULE_WORD_RANGE, f"{words} words, at most {MAX_WORDS_REAL} allowed"
            )
    else:
        if source.split("\n", 1)[0].strip() == "---":
            raise SuiteError(label, RULE_NO_FRONT_MATTER, f"{SKILL_FILE} starts with '---'")
        if not MIN_WORDS <= words <= MAX_WORDS:
            raise SuiteError(
                label,
                RULE_WORD_RANGE,
                f"{words} words, between {MIN_WORDS} and {MAX_WORDS} needed",
            )
    missing = [identifier for identifier in identifiers if identifier not in source]
    if missing:
        raise SuiteError(label, RULE_IDENTIFIERS_IN_SKILL, f"not in {SKILL_FILE}: {missing}")

    # After the other SKILL.md rules, so a document that breaks one of them is
    # refused for that rule rather than for a stale transcription.
    transcription = transcription_target(source)
    written = (directory / TRANSCRIPTION_FILE).read_text(encoding="utf-8").removesuffix("\n")
    if written != transcription:
        offset = next(
            (i for i, (a, b) in enumerate(zip(written, transcription, strict=False)) if a != b),
            min(len(written), len(transcription)),
        )
        raise SuiteError(
            label,
            RULE_TRANSCRIPTION_MATCHES_SOURCE,
            f"{TRANSCRIPTION_FILE} differs from transcription_target({SKILL_FILE}) at "
            f"character {offset}; regenerate it with: {REGENERATE_COMMAND}",
        )

    records = _read_yaml(directory / TASKS_FILE, label)
    if not isinstance(records, list):
        raise SuiteError(label, RULE_SCHEMA, f"{TASKS_FILE} must be a list of tasks")
    if len(records) < MIN_TASKS:
        raise SuiteError(
            label, RULE_TASK_COUNT, f"{len(records)} tasks, at least {MIN_TASKS} needed"
        )
    tasks = tuple(
        _parse_task(record, index, label, identifiers) for index, record in enumerate(records)
    )
    seen: set[str] = set()
    for task in tasks:
        if task.id in seen:
            raise SuiteError(label, RULE_UNIQUE_TASK_IDS, f"task id {task.id!r} repeats")
        seen.add(task.id)
    named = {
        identifier
        for task in tasks
        for answer in _answers(task)
        for identifier in identifiers
        if identifier in answer
    }
    if len(named) < MIN_TASK_IDENTIFIERS:
        raise SuiteError(
            label,
            RULE_IDENTIFIER_DIVERSITY,
            f"the answers name {len(named)} distinct identifiers, "
            f"at least {MIN_TASK_IDENTIFIERS} needed: {sorted(named)}",
        )

    return Skill(
        name=name,
        kind=kind,
        identifiers=tuple(identifiers),
        source=source,
        transcription=transcription,
        tasks=tasks,
        directory=directory,
    )


def load_suite(root: Path = SUITE_ROOT, *, real: bool | None = None) -> tuple[Skill, ...]:
    """Load every skill directory under `root`, sorted by name.

    `real` says whether the root holds real skills or synthetic ones. When it
    is `None`, a root named `real`, as `REAL_ROOT` is, holds real skills and
    any other root holds synthetic ones. A skill of the other family is
    refused with `RULE_KIND_MATCHES_ROOT`.

    Raises `SuiteError` for the first skill that breaks a rule, or, with the
    root as the skill, when fewer than `MIN_SKILLS` synthetic skills, or
    `MIN_SKILLS_REAL` real ones, are present.
    """
    root = Path(root)
    if real is None:
        real = root.name == REAL_ROOT.name
    if not root.is_dir():
        raise SuiteError(str(root), RULE_FILES_PRESENT, "the suite root is not a directory")
    skills = [
        load_skill(entry, real=real)
        for entry in sorted(root.iterdir())
        if entry.is_dir() and not entry.name.startswith(".")
    ]
    floor = MIN_SKILLS_REAL if real else MIN_SKILLS
    if len(skills) < floor:
        raise SuiteError(
            str(root), RULE_SKILL_COUNT, f"{len(skills)} skills, at least {floor} needed"
        )
    return tuple(sorted(skills, key=lambda skill: skill.name))


def load_all(synthetic: Path = SUITE_ROOT, real: Path = REAL_ROOT) -> tuple[Skill, ...]:
    """The synthetic suite, then the real suite, each sorted by name.

    A skill name present under both roots is refused with
    `RULE_UNIQUE_SKILL_NAMES`, naming that skill.
    """
    synthetic_skills = load_suite(synthetic, real=False)
    real_skills = load_suite(real, real=True)
    shared = sorted({s.name for s in synthetic_skills} & {s.name for s in real_skills})
    if shared:
        raise SuiteError(
            shared[0], RULE_UNIQUE_SKILL_NAMES, f"present under both {synthetic} and {real}"
        )
    return synthetic_skills + real_skills


def _read_yaml(path: Path, label: str) -> object:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise SuiteError(label, RULE_SCHEMA, f"{path.name} is not safe YAML: {error}") from error


def _answers(task: Task) -> tuple[str, ...]:
    """The strings the identifier rules read: the example of a regex task,
    every listed string of a contains_all task, the expected string otherwise."""
    if task.checker == "regex":
        return (task.example,)
    if task.checker == "contains_all":
        return task.expected
    return (task.expected,)


def _is_text(value: object) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _parse_meta(meta: object, label: str) -> tuple[str, str, list[str]]:
    if not isinstance(meta, dict):
        raise SuiteError(label, RULE_SCHEMA, f"{META_FILE} must be a mapping")
    _check_keys(meta, META_KEYS, META_KEYS, label, META_FILE)
    name, kind, identifiers = meta["name"], meta["kind"], meta["identifiers"]
    if not _is_text(name) or not _is_text(kind):
        raise SuiteError(label, RULE_SCHEMA, "name and kind must be non-empty strings")
    if not isinstance(identifiers, list) or not all(_is_text(item) for item in identifiers):
        raise SuiteError(label, RULE_SCHEMA, "identifiers must be a list of non-empty strings")
    return name, kind, identifiers


def _parse_source(source: object, label: str) -> None:
    if not isinstance(source, dict):
        raise SuiteError(label, RULE_SCHEMA, f"{SOURCE_FILE} must be a mapping")
    _check_keys(source, SOURCE_KEYS, SOURCE_KEYS, label, SOURCE_FILE)
    if not all(_is_text(source[key]) for key in SOURCE_KEYS):
        raise SuiteError(label, RULE_SCHEMA, f"every value in {SOURCE_FILE} must be a string")
    for key in SOURCE_HASH_KEYS:
        if re.fullmatch(r"[0-9a-f]{40}", source[key]) is None:
            raise SuiteError(
                label, RULE_SCHEMA, f"{SOURCE_FILE}: {key} must be 40 lowercase hex digits"
            )


def _check_keys(
    record: dict, required: frozenset[str], allowed: frozenset[str], label: str, where: str
) -> None:
    absent = sorted(required - record.keys(), key=str)
    if absent:
        raise SuiteError(label, RULE_SCHEMA, f"{where} lacks {absent}")
    unknown = sorted(record.keys() - allowed, key=str)
    if unknown:
        raise SuiteError(label, RULE_NO_UNKNOWN_KEYS, f"{where} has unknown keys {unknown}")


def _parse_task(record: object, index: int, label: str, identifiers: list[str]) -> Task:
    where = f"task {index} of {TASKS_FILE}"
    if not isinstance(record, dict):
        raise SuiteError(label, RULE_SCHEMA, f"{where} must be a mapping")
    checker = record.get("checker")
    allowed = REGEX_TASK_KEYS if checker == "regex" else TASK_KEYS
    _check_keys(record, TASK_KEYS, allowed, label, where)
    if not isinstance(checker, str):
        raise SuiteError(label, RULE_SCHEMA, f"{where}: checker must be a string")
    if checker not in CHECKERS:
        raise SuiteError(label, RULE_KNOWN_CHECKER, f"{where}: {checker!r} is not a checker")

    task_id, text, expected = record["id"], record["text"], record["expected"]
    if not _is_text(task_id) or not _is_text(text):
        raise SuiteError(label, RULE_SCHEMA, f"{where}: id and text must be non-empty strings")
    where = f"task {task_id!r}"

    if checker == "contains_all":
        if not isinstance(expected, list) or not all(isinstance(part, str) for part in expected):
            raise SuiteError(label, RULE_SCHEMA, f"{where}: expected must be a list of strings")
        if not expected or not all(_is_text(part) for part in expected):
            raise SuiteError(
                label, RULE_EXPECTED_NON_EMPTY, f"{where}: an expected string is empty"
            )
        expected = tuple(expected)
    else:
        if not isinstance(expected, str):
            raise SuiteError(label, RULE_SCHEMA, f"{where}: expected must be a string")
        if not _is_text(expected):
            raise SuiteError(label, RULE_EXPECTED_NON_EMPTY, f"{where}: expected is empty")

    example = None
    if checker == "regex":
        example = record.get("example")
        if not isinstance(example, str):
            raise SuiteError(label, RULE_REGEX_EXAMPLE, f"{where}: a regex task needs an example")
        try:
            re.compile(expected)
        except re.error as error:
            raise SuiteError(
                label, RULE_REGEX_EXAMPLE, f"{where}: the pattern does not compile: {error}"
            ) from error

    task = Task(id=task_id, text=text, checker=checker, expected=expected, example=example)
    # A string normalisation would change is one no normalised answer can equal.
    unreachable = [answer for answer in _answers(task) if normalise_answer(answer) != answer]
    if unreachable:
        raise SuiteError(
            label,
            RULE_EXPECTED_NORMALISED,
            f"{where}: {unreachable} changes under normalise_answer; write it as "
            f"{[normalise_answer(answer) for answer in unreachable]}",
        )
    if example is not None and not check(task, example):
        raise SuiteError(
            label, RULE_REGEX_EXAMPLE, f"{where}: the pattern does not match its example"
        )
    answers = _answers(task)
    if not any(identifier in answer for answer in answers for identifier in identifiers):
        raise SuiteError(
            label, RULE_EXPECTED_MENTIONS_IDENTIFIER, f"{where}: no identifier in {list(answers)}"
        )
    return task

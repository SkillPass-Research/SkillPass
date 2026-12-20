"""The suite format, the loader's rules, the checkers, and the shipped skills.

Each rule test copies a shipped skill to a temporary directory, breaks one
rule, and asserts that the SuiteError names that rule. A test that rewrites
SKILL.md to break another rule regenerates transcription.txt afterwards, so
the transcription rule never masks the rule under test. The tests over the
shipped skills are parametrised over every directory under SUITE_ROOT, and
the real-suite tests over every directory under REAL_ROOT.
"""

from __future__ import annotations

import hashlib
import inspect
import shlex
import shutil
from pathlib import Path

import pytest
import yaml

from skillpass.eval import suite
from skillpass.eval.suite import (
    MAX_WORDS,
    MAX_WORDS_REAL,
    MIN_IDENTIFIERS,
    MIN_SKILLS,
    MIN_SKILLS_REAL,
    MIN_TASK_IDENTIFIERS,
    MIN_TASKS,
    MIN_WORDS,
    REAL_KIND,
    REAL_ROOT,
    REGENERATE_COMMAND,
    RULE_EXPECTED_MENTIONS_IDENTIFIER,
    RULE_EXPECTED_NON_EMPTY,
    RULE_EXPECTED_NORMALISED,
    RULE_FILES_PRESENT,
    RULE_IDENTIFIER_COUNT,
    RULE_IDENTIFIER_DIVERSITY,
    RULE_IDENTIFIERS_IN_SKILL,
    RULE_KIND_MATCHES_ROOT,
    RULE_KNOWN_CHECKER,
    RULE_KNOWN_KIND,
    RULE_NAME_MATCHES_DIRECTORY,
    RULE_NO_FRONT_MATTER,
    RULE_NO_UNKNOWN_KEYS,
    RULE_REGEX_EXAMPLE,
    RULE_SCHEMA,
    RULE_SKILL_COUNT,
    RULE_TASK_COUNT,
    RULE_TRANSCRIPTION_MATCHES_SOURCE,
    RULE_UNIQUE_SKILL_NAMES,
    RULE_UNIQUE_TASK_IDS,
    RULE_WORD_RANGE,
    RULES,
    SOURCE_KEYS,
    SUITE_ROOT,
    SuiteError,
    Task,
    check,
    load_all,
    load_skill,
    load_suite,
    normalise_answer,
    transcription_target,
    write_transcription,
)
from skillpass.eval.text import normalise

REPOSITORY = Path(__file__).resolve().parents[1]
SHIPPED = SUITE_ROOT / "fictional-api"
SHIPPED_NAMES = sorted(
    entry.name
    for entry in SUITE_ROOT.iterdir()
    if entry.is_dir() and not entry.name.startswith(".")
)
SHIPPED_REAL = REAL_ROOT / "brand-guidelines"
REAL_NAMES = sorted(
    entry.name for entry in REAL_ROOT.iterdir() if entry.is_dir() and not entry.name.startswith(".")
)


@pytest.fixture
def skill_dir(tmp_path: Path) -> Path:
    target = tmp_path / "fictional-api"
    shutil.copytree(SHIPPED, target)
    return target


@pytest.fixture
def real_dir(tmp_path: Path) -> Path:
    target = tmp_path / "brand-guidelines"
    shutil.copytree(SHIPPED_REAL, target)
    return target


def read_yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_yaml(path: Path, data) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def edit_task(directory: Path, task_id: str, **changes) -> None:
    tasks = read_yaml(directory / "tasks.yaml")
    for task in tasks:
        if task["id"] == task_id:
            task.update(changes)
    write_yaml(directory / "tasks.yaml", tasks)


def edit_meta(directory: Path, **changes) -> None:
    meta = read_yaml(directory / "meta.yaml")
    meta.update(changes)
    write_yaml(directory / "meta.yaml", meta)


def breaks(directory: Path, rule: str) -> SuiteError:
    assert rule in RULES
    with pytest.raises(SuiteError) as caught:
        load_skill(directory)
    assert caught.value.rule == rule, str(caught.value)
    assert rule in str(caught.value)
    return caught.value


def write_document(directory: Path, text: str) -> None:
    """Rewrite SKILL.md and regenerate its transcription, as a person would."""
    (directory / "SKILL.md").write_text(text, encoding="utf-8")
    write_transcription(directory)


def document_of(words: int, identifiers: list[str]) -> str:
    """A SKILL.md holding every identifier and exactly `words` tokens.

    A real skill's identifier may span several tokens, so they are counted.
    """
    held = " ".join(identifiers)
    return " ".join([held] + ["filler"] * (words - len(held.split()))) + "\n"


def answers_of(task: Task) -> list[str]:
    if task.checker == "regex":
        return [task.example]
    if task.checker == "contains_all":
        return list(task.expected)
    return [task.expected]


# The shipped skills.


def test_repository_suite_has_five_skills_of_five_distinct_kinds() -> None:
    # Pins repository content, not the loader: a sixth synthetic skill changes it.
    skills = load_suite()
    assert len(skills) == 5
    assert {skill.kind for skill in skills} == suite.KINDS
    assert [skill.name for skill in skills] == SHIPPED_NAMES


@pytest.mark.parametrize("name", SHIPPED_NAMES)
def test_shipped_skill_loads(name: str) -> None:
    skill = load_skill(SUITE_ROOT / name)
    assert skill.name == name
    assert skill.kind in suite.KINDS
    assert len(skill.tasks) >= MIN_TASKS
    assert len(set(skill.identifiers)) >= MIN_IDENTIFIERS
    assert MIN_WORDS <= len(skill.source.split()) <= MAX_WORDS


@pytest.mark.parametrize("name", SHIPPED_NAMES)
def test_shipped_skill_has_exactly_ten_tasks(name: str) -> None:
    # Repository content; the loader's floor is MIN_TASKS, tested below.
    assert len(load_skill(SUITE_ROOT / name).tasks) == 10


@pytest.mark.parametrize("name", SHIPPED_NAMES)
def test_every_shipped_expected_answer_mentions_an_identifier(name: str) -> None:
    skill = load_skill(SUITE_ROOT / name)
    for task in skill.tasks:
        assert any(i in a for a in answers_of(task) for i in skill.identifiers), task.id


@pytest.mark.parametrize("name", SHIPPED_NAMES)
def test_shipped_answers_name_enough_distinct_identifiers(name: str) -> None:
    skill = load_skill(SUITE_ROOT / name)
    named = {i for t in skill.tasks for a in answers_of(t) for i in skill.identifiers if i in a}
    assert len(named) >= MIN_TASK_IDENTIFIERS


@pytest.mark.parametrize("name", SHIPPED_NAMES)
def test_shipped_transcription_is_the_target_and_one_newline(name: str) -> None:
    skill = load_skill(SUITE_ROOT / name)
    written = (SUITE_ROOT / name / "transcription.txt").read_bytes()
    assert written == (transcription_target(skill.source) + "\n").encode("utf-8")
    assert skill.transcription == transcription_target(skill.source)


@pytest.mark.parametrize("name", SHIPPED_NAMES)
def test_every_shipped_task_passes_its_own_answer(name: str) -> None:
    for task in load_skill(SUITE_ROOT / name).tasks:
        if task.checker == "regex":
            answer = task.example
        elif task.checker == "contains_all":
            answer = ", ".join(task.expected)
        else:
            answer = task.expected
        assert check(task, answer), task.id


@pytest.mark.parametrize("name", SHIPPED_NAMES)
def test_shipped_skill_uses_every_checker_kind(name: str) -> None:
    assert {task.checker for task in load_skill(SUITE_ROOT / name).tasks} == suite.CHECKERS


def test_records_are_frozen() -> None:
    skill = load_skill(SHIPPED)
    with pytest.raises(AttributeError):
        skill.name = "other"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        skill.tasks[0].text = "other"  # type: ignore[misc]


def test_contains_all_expected_is_a_tuple() -> None:
    task = next(t for t in load_skill(SHIPPED).tasks if t.checker == "contains_all")
    assert isinstance(task.expected, tuple)


# Where the suite lives.


def test_suite_root_is_anchored_to_the_repository_not_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert SUITE_ROOT.is_absolute()
    assert SUITE_ROOT == Path(__file__).resolve().parents[1] / "skills" / "synthetic"
    assert load_skill(SUITE_ROOT / "fictional-api").name == "fictional-api"


def test_load_suite_defaults_to_the_anchored_root() -> None:
    default = inspect.signature(load_suite).parameters["root"].default
    assert default == SUITE_ROOT


# One test per rule.


def test_rule_files_present(skill_dir: Path) -> None:
    (skill_dir / "tasks.yaml").unlink()
    breaks(skill_dir, RULE_FILES_PRESENT)


def test_rule_files_present_transcription_missing(skill_dir: Path) -> None:
    (skill_dir / "transcription.txt").unlink()
    error = breaks(skill_dir, RULE_FILES_PRESENT)
    assert "transcription.txt" in error.detail


def test_rule_schema_missing_meta_key(skill_dir: Path) -> None:
    meta = read_yaml(skill_dir / "meta.yaml")
    del meta["kind"]
    write_yaml(skill_dir / "meta.yaml", meta)
    breaks(skill_dir, RULE_SCHEMA)


def test_rule_schema_tasks_not_a_list(skill_dir: Path) -> None:
    write_yaml(skill_dir / "tasks.yaml", {"id": "one"})
    breaks(skill_dir, RULE_SCHEMA)


def test_rule_schema_empty_identifier(skill_dir: Path) -> None:
    # An empty identifier is a substring of every answer and would void the rule.
    meta = read_yaml(skill_dir / "meta.yaml")
    edit_meta(skill_dir, identifiers=meta["identifiers"] + [""])
    breaks(skill_dir, RULE_SCHEMA)


def test_rule_schema_refuses_unsafe_yaml(skill_dir: Path) -> None:
    text = (skill_dir / "meta.yaml").read_text(encoding="utf-8")
    (skill_dir / "meta.yaml").write_text(
        text + "extra: !!python/object/apply:os.getcwd []\n", encoding="utf-8"
    )
    breaks(skill_dir, RULE_SCHEMA)


@pytest.mark.parametrize("checker", [[], {}, 3, None])
def test_rule_schema_checker_not_a_string(skill_dir: Path, checker) -> None:
    # An unhashable checker must not escape as a TypeError from the set lookup.
    edit_task(skill_dir, "first-call", checker=checker)
    breaks(skill_dir, RULE_SCHEMA)


def test_rule_no_unknown_keys_in_meta(skill_dir: Path) -> None:
    edit_meta(skill_dir, author="someone")
    breaks(skill_dir, RULE_NO_UNKNOWN_KEYS)


def test_rule_no_unknown_keys_in_a_task(skill_dir: Path) -> None:
    edit_task(skill_dir, "first-call", chekcer="exact")
    breaks(skill_dir, RULE_NO_UNKNOWN_KEYS)


def test_rule_no_unknown_keys_example_outside_a_regex_task(skill_dir: Path) -> None:
    edit_task(skill_dir, "first-call", example="twf_greet")
    breaks(skill_dir, RULE_NO_UNKNOWN_KEYS)


def test_rule_name_matches_directory(skill_dir: Path) -> None:
    edit_meta(skill_dir, name="some-other-name")
    error = breaks(skill_dir, RULE_NAME_MATCHES_DIRECTORY)
    # The error names the directory that failed, not the name it claims.
    assert error.skill == skill_dir.name


def test_rule_known_kind(skill_dir: Path) -> None:
    edit_meta(skill_dir, kind="recipe")
    breaks(skill_dir, RULE_KNOWN_KIND)


def test_rule_identifier_count(skill_dir: Path) -> None:
    meta = read_yaml(skill_dir / "meta.yaml")
    edit_meta(skill_dir, identifiers=meta["identifiers"][: MIN_IDENTIFIERS - 1])
    breaks(skill_dir, RULE_IDENTIFIER_COUNT)


def test_rule_identifier_count_counts_distinct_identifiers(skill_dir: Path) -> None:
    meta = read_yaml(skill_dir / "meta.yaml")
    edit_meta(skill_dir, identifiers=[meta["identifiers"][0]] * MIN_IDENTIFIERS)
    breaks(skill_dir, RULE_IDENTIFIER_COUNT)


def test_rule_no_front_matter(skill_dir: Path) -> None:
    path = skill_dir / "SKILL.md"
    write_document(skill_dir, "---\ntitle: x\n---\n" + path.read_text(encoding="utf-8"))
    breaks(skill_dir, RULE_NO_FRONT_MATTER)


@pytest.mark.parametrize("words", [MIN_WORDS - 1, MAX_WORDS + 1])
def test_rule_word_range(skill_dir: Path, words: int) -> None:
    identifiers = read_yaml(skill_dir / "meta.yaml")["identifiers"]
    write_document(skill_dir, document_of(words, identifiers))
    breaks(skill_dir, RULE_WORD_RANGE)


@pytest.mark.parametrize("words", [MIN_WORDS, MAX_WORDS])
def test_word_range_bounds_are_inclusive(skill_dir: Path, words: int) -> None:
    identifiers = read_yaml(skill_dir / "meta.yaml")["identifiers"]
    write_document(skill_dir, document_of(words, identifiers))
    assert suite.count_words((skill_dir / "SKILL.md").read_text(encoding="utf-8")) == words
    load_skill(skill_dir)


def test_word_count_counts_markdown_syntax() -> None:
    # "##", "Title", "-", "one", "`two`", "|", "a", "|", "b", "|"
    assert suite.count_words("## Title\n\n- one `two`\n| a | b |\n") == 10


def test_rule_identifiers_in_skill(skill_dir: Path) -> None:
    meta = read_yaml(skill_dir / "meta.yaml")
    edit_meta(skill_dir, identifiers=meta["identifiers"] + ["twf_phantom_call"])
    breaks(skill_dir, RULE_IDENTIFIERS_IN_SKILL)


def test_rule_identifiers_in_skill_is_a_raw_substring(skill_dir: Path) -> None:
    # Hyphenating an identifier in the prose breaks the match.
    path = skill_dir / "SKILL.md"
    write_document(skill_dir, path.read_text(encoding="utf-8").replace("tidemark", "tide-mark"))
    error = breaks(skill_dir, RULE_IDENTIFIERS_IN_SKILL)
    assert "tidemark" in error.detail


def test_rule_task_count(skill_dir: Path) -> None:
    tasks = read_yaml(skill_dir / "tasks.yaml")
    write_yaml(skill_dir / "tasks.yaml", tasks[: MIN_TASKS - 1])
    breaks(skill_dir, RULE_TASK_COUNT)


def test_task_count_is_a_floor(skill_dir: Path) -> None:
    tasks = read_yaml(skill_dir / "tasks.yaml")
    extra = dict(tasks[0], id="first-call-again")
    write_yaml(skill_dir / "tasks.yaml", tasks + [extra])
    assert len(load_skill(skill_dir).tasks) == len(tasks) + 1


def test_rule_unique_task_ids(skill_dir: Path) -> None:
    edit_task(skill_dir, "label-352", id="first-call")
    breaks(skill_dir, RULE_UNIQUE_TASK_IDS)


def test_rule_known_checker(skill_dir: Path) -> None:
    edit_task(skill_dir, "first-call", checker="fuzzy")
    breaks(skill_dir, RULE_KNOWN_CHECKER)


@pytest.mark.parametrize(
    ("task_id", "expected"),
    [
        ("first-call", ""),
        ("first-call", "   "),
        ("cast-off-input", []),
        ("cast-off-input", ["ferry_sigil", ""]),
    ],
)
def test_rule_expected_non_empty(skill_dir: Path, task_id: str, expected) -> None:
    edit_task(skill_dir, task_id, expected=expected)
    breaks(skill_dir, RULE_EXPECTED_NON_EMPTY)


def test_rule_regex_example_missing(skill_dir: Path) -> None:
    tasks = read_yaml(skill_dir / "tasks.yaml")
    for task in tasks:
        if task["id"] == "overweight-error":
            del task["example"]
    write_yaml(skill_dir / "tasks.yaml", tasks)
    breaks(skill_dir, RULE_REGEX_EXAMPLE)


def test_rule_regex_example_does_not_match(skill_dir: Path) -> None:
    edit_task(skill_dir, "overweight-error", example="TWF-352 SIGIL_MISMATCH")
    breaks(skill_dir, RULE_REGEX_EXAMPLE)


def test_rule_regex_example_pattern_does_not_compile(skill_dir: Path) -> None:
    edit_task(skill_dir, "overweight-error", expected="^(TWF-240")
    breaks(skill_dir, RULE_REGEX_EXAMPLE)


def test_rule_expected_mentions_identifier_exact(skill_dir: Path) -> None:
    edit_task(skill_dir, "first-call", expected="7200")
    breaks(skill_dir, RULE_EXPECTED_MENTIONS_IDENTIFIER)


def test_rule_expected_mentions_identifier_contains_all(skill_dir: Path) -> None:
    edit_task(skill_dir, "cast-off-input", expected=["90", "seconds"])
    breaks(skill_dir, RULE_EXPECTED_MENTIONS_IDENTIFIER)


def test_expected_mentions_identifier_contains_all_needs_only_one(skill_dir: Path) -> None:
    edit_task(skill_dir, "cast-off-input", expected=["ferry_sigil", "seconds"])
    load_skill(skill_dir)


def test_rule_expected_mentions_identifier_regex_runs_on_the_example(skill_dir: Path) -> None:
    # The pattern names no identifier, and neither does its example.
    edit_task(skill_dir, "overweight-error", expected=r"^\d+$", example="7200")
    breaks(skill_dir, RULE_EXPECTED_MENTIONS_IDENTIFIER)


def tasks_naming(identifiers: list[str], count: int) -> list[dict]:
    """MIN_TASKS exact tasks whose answers cycle through the first `count` identifiers."""
    return [
        {"id": f"t{index}", "text": "?", "checker": "exact", "expected": identifiers[index % count]}
        for index in range(MIN_TASKS)
    ]


def test_rule_identifier_diversity(skill_dir: Path) -> None:
    identifiers = read_yaml(skill_dir / "meta.yaml")["identifiers"]
    write_yaml(skill_dir / "tasks.yaml", tasks_naming(identifiers, MIN_TASK_IDENTIFIERS - 1))
    breaks(skill_dir, RULE_IDENTIFIER_DIVERSITY)


def test_identifier_diversity_bound_is_inclusive(skill_dir: Path) -> None:
    identifiers = read_yaml(skill_dir / "meta.yaml")["identifiers"]
    write_yaml(skill_dir / "tasks.yaml", tasks_naming(identifiers, MIN_TASK_IDENTIFIERS))
    load_skill(skill_dir)


def test_rule_identifier_diversity_reads_the_regex_example(skill_dir: Path) -> None:
    # The pattern names one more identifier, but only the example counts.
    identifiers = read_yaml(skill_dir / "meta.yaml")["identifiers"]
    tasks = tasks_naming(identifiers, MIN_TASK_IDENTIFIERS - 1)
    extra = identifiers[MIN_TASK_IDENTIFIERS - 1]
    tasks[0].update(checker="regex", expected=f"^(?:{identifiers[0]}|{extra})$")
    tasks[0]["example"] = identifiers[0]
    write_yaml(skill_dir / "tasks.yaml", tasks)
    breaks(skill_dir, RULE_IDENTIFIER_DIVERSITY)


def test_rule_transcription_matches_source_one_character_changed(skill_dir: Path) -> None:
    path = skill_dir / "transcription.txt"
    text = path.read_text(encoding="utf-8")
    offset = text.index("Thistlewane")
    path.write_text(text[:offset] + "t" + text[offset + 1 :], encoding="utf-8")
    error = breaks(skill_dir, RULE_TRANSCRIPTION_MATCHES_SOURCE)
    assert f"character {offset}" in error.detail
    assert REGENERATE_COMMAND in error.detail


def test_rule_transcription_matches_source_skill_changed(skill_dir: Path) -> None:
    path = skill_dir / "SKILL.md"
    path.write_text(
        path.read_text(encoding="utf-8").replace("Never skip", "Do not skip"), encoding="utf-8"
    )
    breaks(skill_dir, RULE_TRANSCRIPTION_MATCHES_SOURCE)


def test_rule_transcription_matches_source_two_trailing_newlines(skill_dir: Path) -> None:
    # Only one trailing newline is stripped, so a second one is a difference.
    path = skill_dir / "transcription.txt"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    error = breaks(skill_dir, RULE_TRANSCRIPTION_MATCHES_SOURCE)
    assert f"character {len(load_skill(SHIPPED).transcription)}" in error.detail


def test_transcription_without_a_trailing_newline_loads(skill_dir: Path) -> None:
    path = skill_dir / "transcription.txt"
    path.write_text(path.read_text(encoding="utf-8").removesuffix("\n"), encoding="utf-8")
    load_skill(skill_dir)


def test_transcription_with_a_crlf_ending_loads(skill_dir: Path) -> None:
    # A checkout that converts line endings still compares equal.
    path = skill_dir / "transcription.txt"
    path.write_bytes(path.read_bytes().removesuffix(b"\n") + b"\r\n")
    load_skill(skill_dir)


def test_transcription_target_is_normalise_over_the_raw_source() -> None:
    source = "## Title\n\n- one `two`\n| a | b |\n"
    assert transcription_target(source) == normalise(source) == "## Title - one `two` | a | b |"


def test_write_transcription_writes_the_target_and_one_newline(tmp_path: Path) -> None:
    (tmp_path / "SKILL.md").write_bytes(b"## Heading\r\n\r\nSome   text.\n\n\n")
    path = write_transcription(tmp_path)
    assert path == tmp_path / "transcription.txt"
    assert path.read_bytes() == b"## Heading Some text.\n"


def test_write_transcription_runs_on_a_skill_the_loader_refuses(skill_dir: Path) -> None:
    (skill_dir / "transcription.txt").unlink()
    write_transcription(skill_dir)
    load_skill(skill_dir)


def test_regenerate_command_is_documented() -> None:
    readme = (REPOSITORY / "skills" / "README.md").read_text(encoding="utf-8")
    assert REGENERATE_COMMAND in readme


def test_regenerate_command_rewrites_every_skill_under_both_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "synthetic"
    real_root = tmp_path / "real"
    shutil.copytree(SUITE_ROOT, root)
    shutil.copytree(REAL_ROOT, real_root)
    for name in SHIPPED_NAMES:
        (root / name / "transcription.txt").write_text("stale\n", encoding="utf-8")
    for name in REAL_NAMES:
        (real_root / name / "transcription.txt").write_text("stale\n", encoding="utf-8")
    monkeypatch.setattr(suite, "SUITE_ROOT", root)
    monkeypatch.setattr(suite, "REAL_ROOT", real_root)
    argv = shlex.split(REGENERATE_COMMAND)
    assert argv[:4] == ["uv", "run", "python", "-c"]
    exec(argv[4], {})
    assert [skill.name for skill in load_suite(root)] == SHIPPED_NAMES
    assert [skill.name for skill in load_suite(real_root)] == REAL_NAMES


def test_suite_error_names_skill_and_rule() -> None:
    error = SuiteError("fictional-api", RULE_TASK_COUNT, "9 tasks")
    assert error.skill == "fictional-api"
    assert error.rule == RULE_TASK_COUNT
    assert "fictional-api" in str(error) and RULE_TASK_COUNT in str(error)


def test_every_rule_has_a_test() -> None:
    names = {name for name in globals() if name.startswith("test_rule_")}
    for rule in RULES:
        assert any(name.startswith(f"test_rule_{rule}") for name in names), rule


# load_suite.


def make_suite(root: Path, count: int) -> None:
    for index in range(count):
        name = f"skill-{index}"
        shutil.copytree(SHIPPED, root / name)
        edit_meta(root / name, name=name)


def test_rule_skill_count(tmp_path: Path) -> None:
    make_suite(tmp_path, MIN_SKILLS - 1)
    with pytest.raises(SuiteError) as caught:
        load_suite(tmp_path)
    assert caught.value.rule == RULE_SKILL_COUNT
    assert caught.value.skill == str(tmp_path)


def test_load_suite_returns_skills_sorted_by_name(tmp_path: Path) -> None:
    make_suite(tmp_path, MIN_SKILLS)
    skills = load_suite(tmp_path)
    assert [skill.name for skill in skills] == sorted(f"skill-{i}" for i in range(MIN_SKILLS))


def test_load_suite_refuses_a_broken_skill(tmp_path: Path) -> None:
    make_suite(tmp_path, MIN_SKILLS)
    edit_meta(tmp_path / "skill-2", kind="recipe")
    with pytest.raises(SuiteError) as caught:
        load_suite(tmp_path)
    assert caught.value.skill == "skill-2"
    assert caught.value.rule == RULE_KNOWN_KIND


# The real suite: the shipped skills.


def git_blob_sha1(data: bytes) -> str:
    """The SHA-1 git gives a file's bytes as a blob, as `git hash-object` prints."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def test_git_blob_sha1_matches_git() -> None:
    # `printf 'hello\n' | git hash-object --stdin`
    assert git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_repository_real_suite_has_three_real_skills() -> None:
    # Pins repository content, not the loader: a fourth real skill changes it.
    skills = load_suite(REAL_ROOT)
    assert [skill.name for skill in skills] == REAL_NAMES
    assert REAL_NAMES == ["brand-guidelines", "internal-comms", "theme-factory"]
    assert {skill.kind for skill in skills} == {REAL_KIND}
    assert REAL_KIND not in suite.KINDS


def test_real_root_is_anchored_beside_the_synthetic_root() -> None:
    assert REAL_ROOT.is_absolute()
    assert REAL_ROOT == Path(__file__).resolve().parents[1] / "skills" / "real"


@pytest.mark.parametrize("name", REAL_NAMES)
def test_real_skill_loads_with_ten_tasks(name: str) -> None:
    skill = load_skill(REAL_ROOT / name, real=True)
    assert skill.name == name
    assert skill.kind == REAL_KIND
    assert len(skill.tasks) == 10
    assert len(set(skill.identifiers)) >= MIN_IDENTIFIERS
    assert len(skill.source.split()) <= MAX_WORDS_REAL


@pytest.mark.parametrize("name", REAL_NAMES)
def test_every_real_expected_answer_names_an_identifier(name: str) -> None:
    skill = load_skill(REAL_ROOT / name)
    for task in skill.tasks:
        assert any(i in a for a in answers_of(task) for i in skill.identifiers), task.id
    named = {i for t in skill.tasks for a in answers_of(t) for i in skill.identifiers if i in a}
    assert len(named) >= MIN_TASK_IDENTIFIERS
    assert all(identifier in skill.source for identifier in skill.identifiers)


@pytest.mark.parametrize("name", REAL_NAMES)
def test_real_skill_uses_every_checker_kind(name: str) -> None:
    assert {task.checker for task in load_skill(REAL_ROOT / name).tasks} == suite.CHECKERS


@pytest.mark.parametrize("name", REAL_NAMES)
def test_every_real_task_passes_its_own_answer(name: str) -> None:
    for task in load_skill(REAL_ROOT / name).tasks:
        if task.checker == "regex":
            answer = task.example
        elif task.checker == "contains_all":
            answer = ", ".join(task.expected)
        else:
            answer = task.expected
        assert check(task, answer), task.id


@pytest.mark.parametrize("name", REAL_NAMES)
def test_real_transcription_is_normalise_of_the_document(name: str) -> None:
    # The transcription target keeps the front matter: the page draws it (D17).
    skill = load_skill(REAL_ROOT / name)
    source = (REAL_ROOT / name / "SKILL.md").read_bytes().decode("utf-8")
    assert source.startswith("---\n")
    written = (REAL_ROOT / name / "transcription.txt").read_bytes()
    assert written == (normalise(source) + "\n").encode("utf-8")
    assert skill.transcription == normalise(source)


@pytest.mark.parametrize("name", REAL_NAMES)
def test_real_source_names_repository_commit_path_and_licence(name: str) -> None:
    source = read_yaml(REAL_ROOT / name / "SOURCE.yaml")
    assert set(source) == SOURCE_KEYS
    assert source["repository"] == "https://github.com/anthropics/skills"
    assert source["path"] == f"skills/{name}"
    assert source["license"] == "Apache-2.0"


def test_real_skills_were_copied_at_one_commit() -> None:
    commits = {read_yaml(REAL_ROOT / name / "SOURCE.yaml")["commit"] for name in REAL_NAMES}
    assert len(commits) == 1


@pytest.mark.parametrize("name", REAL_NAMES)
def test_real_files_are_byte_identical_to_upstream(name: str) -> None:
    # Fetches nothing: the blob SHA-1s in SOURCE.yaml are git's hashes of the
    # upstream files at the recorded commit, so equal hashes mean equal bytes.
    source = read_yaml(REAL_ROOT / name / "SOURCE.yaml")
    skill_bytes = (REAL_ROOT / name / "SKILL.md").read_bytes()
    license_bytes = (REAL_ROOT / name / "LICENSE.txt").read_bytes()
    assert git_blob_sha1(skill_bytes) == source["skill_blob_sha1"]
    assert git_blob_sha1(license_bytes) == source["license_blob_sha1"]


@pytest.mark.parametrize("name", REAL_NAMES)
def test_real_licence_is_the_apache_licence(name: str) -> None:
    text = (REAL_ROOT / name / "LICENSE.txt").read_text(encoding="utf-8")
    assert "Apache License" in text and "Version 2.0" in text


def test_gitattributes_keeps_real_skills_byte_for_byte() -> None:
    lines = (REPOSITORY / ".gitattributes").read_text(encoding="utf-8").splitlines()
    assert "skills/real/** -text" in lines


def test_load_all_is_synthetic_then_real() -> None:
    skills = load_all()
    assert [skill.name for skill in skills] == SHIPPED_NAMES + REAL_NAMES
    assert [skill.kind == REAL_KIND for skill in skills] == (
        [False] * len(SHIPPED_NAMES) + [True] * len(REAL_NAMES)
    )
    assert len({skill.name for skill in skills}) == len(skills)


# The real suite: its rules.


def test_real_word_ceiling_is_the_synthetic_upper_bound() -> None:
    assert MAX_WORDS_REAL == MAX_WORDS


def test_real_skill_below_the_synthetic_floor_loads() -> None:
    # internal-comms is shorter than MIN_WORDS; a synthetic skill that short
    # fails test_rule_word_range.
    skill = load_skill(REAL_ROOT / "internal-comms")
    assert suite.count_words(skill.source) < MIN_WORDS


def test_synthetic_skill_below_the_floor_still_fails(skill_dir: Path) -> None:
    identifiers = read_yaml(skill_dir / "meta.yaml")["identifiers"]
    write_document(skill_dir, document_of(MIN_WORDS - 1, identifiers))
    breaks(skill_dir, RULE_WORD_RANGE)


def test_rule_word_range_real_ceiling(real_dir: Path) -> None:
    identifiers = read_yaml(real_dir / "meta.yaml")["identifiers"]
    write_document(real_dir, document_of(MAX_WORDS_REAL + 1, identifiers))
    breaks(real_dir, RULE_WORD_RANGE)


def test_real_word_ceiling_is_inclusive(real_dir: Path) -> None:
    identifiers = read_yaml(real_dir / "meta.yaml")["identifiers"]
    write_document(real_dir, document_of(MAX_WORDS_REAL, identifiers))
    load_skill(real_dir)


def test_real_skill_may_carry_front_matter(real_dir: Path) -> None:
    assert (real_dir / "SKILL.md").read_text(encoding="utf-8").startswith("---\n")
    load_skill(real_dir)


@pytest.mark.parametrize("filename", ["LICENSE.txt", "SOURCE.yaml"])
def test_rule_files_present_real_needs_licence_and_source(real_dir: Path, filename: str) -> None:
    (real_dir / filename).unlink()
    error = breaks(real_dir, RULE_FILES_PRESENT)
    assert filename in error.detail


def test_synthetic_skill_needs_no_licence_or_source(skill_dir: Path) -> None:
    assert not (skill_dir / "LICENSE.txt").exists()
    assert not (skill_dir / "SOURCE.yaml").exists()
    load_skill(skill_dir)


def edit_source(directory: Path, **changes) -> None:
    source = read_yaml(directory / "SOURCE.yaml")
    source.update(changes)
    write_yaml(directory / "SOURCE.yaml", source)


@pytest.mark.parametrize("key", sorted(SOURCE_KEYS))
def test_rule_schema_source_key_missing(real_dir: Path, key: str) -> None:
    source = read_yaml(real_dir / "SOURCE.yaml")
    del source[key]
    write_yaml(real_dir / "SOURCE.yaml", source)
    breaks(real_dir, RULE_SCHEMA)


def test_rule_schema_source_not_a_mapping(real_dir: Path) -> None:
    write_yaml(real_dir / "SOURCE.yaml", ["Apache-2.0"])
    breaks(real_dir, RULE_SCHEMA)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("license", ""),
        ("repository", 3),
        ("commit", "8a1541c"),
        ("skill_blob_sha1", "47C72C607BDB5DD81BDEA5DE2B5E4F3992A5FD59"),
        ("license_blob_sha1", "not a hash"),
    ],
)
def test_rule_schema_source_value(real_dir: Path, key: str, value) -> None:
    edit_source(real_dir, **{key: value})
    breaks(real_dir, RULE_SCHEMA)


@pytest.mark.parametrize("key", ["licence", "author"])
def test_rule_no_unknown_keys_in_source(real_dir: Path, key: str) -> None:
    # `licence` is the repository's spelling; SOURCE.yaml uses upstream's.
    edit_source(real_dir, **{key: "Apache-2.0"})
    breaks(real_dir, RULE_NO_UNKNOWN_KEYS)


def test_rule_kind_matches_root_real_skill_in_a_synthetic_suite(real_dir: Path) -> None:
    with pytest.raises(SuiteError) as caught:
        load_skill(real_dir, real=False)
    assert caught.value.rule == RULE_KIND_MATCHES_ROOT


def test_rule_kind_matches_root_synthetic_skill_in_a_real_suite(skill_dir: Path) -> None:
    with pytest.raises(SuiteError) as caught:
        load_skill(skill_dir, real=True)
    assert caught.value.rule == RULE_KIND_MATCHES_ROOT


def test_load_skill_without_a_family_accepts_either(skill_dir: Path, real_dir: Path) -> None:
    assert load_skill(skill_dir).kind in suite.KINDS
    assert load_skill(real_dir).kind == REAL_KIND


def test_rule_kind_matches_root_through_load_suite(tmp_path: Path) -> None:
    synthetic_root = tmp_path / "synthetic"
    make_suite(synthetic_root, MIN_SKILLS)
    shutil.copytree(SHIPPED_REAL, synthetic_root / "brand-guidelines")
    with pytest.raises(SuiteError) as caught:
        load_suite(synthetic_root)
    assert caught.value.rule == RULE_KIND_MATCHES_ROOT
    assert caught.value.skill == "brand-guidelines"

    real_root = tmp_path / "real"
    shutil.copytree(REAL_ROOT, real_root)
    shutil.copytree(SHIPPED, real_root / "fictional-api")
    with pytest.raises(SuiteError) as caught:
        load_suite(real_root)
    assert caught.value.rule == RULE_KIND_MATCHES_ROOT
    assert caught.value.skill == "fictional-api"


def test_load_suite_takes_the_family_from_the_argument_over_the_root_name(
    tmp_path: Path,
) -> None:
    root = tmp_path / "elsewhere"
    shutil.copytree(REAL_ROOT, root)
    assert [skill.name for skill in load_suite(root, real=True)] == REAL_NAMES
    with pytest.raises(SuiteError) as caught:
        load_suite(root)
    assert caught.value.rule == RULE_KIND_MATCHES_ROOT


def make_real_suite(root: Path, count: int) -> None:
    for index in range(count):
        name = f"real-{index}"
        shutil.copytree(SHIPPED_REAL, root / name)
        edit_meta(root / name, name=name)


def test_rule_skill_count_real_floor(tmp_path: Path) -> None:
    root = tmp_path / "real"
    make_real_suite(root, MIN_SKILLS_REAL - 1)
    with pytest.raises(SuiteError) as caught:
        load_suite(root)
    assert caught.value.rule == RULE_SKILL_COUNT
    assert caught.value.skill == str(root)


def test_real_floor_is_its_own(tmp_path: Path) -> None:
    # MIN_SKILLS_REAL real skills load, though a synthetic suite needs MIN_SKILLS.
    assert MIN_SKILLS_REAL < MIN_SKILLS
    root = tmp_path / "real"
    make_real_suite(root, MIN_SKILLS_REAL)
    assert len(load_suite(root)) == MIN_SKILLS_REAL


def test_rule_unique_skill_names(tmp_path: Path) -> None:
    synthetic_root = tmp_path / "synthetic"
    real_root = tmp_path / "real"
    make_suite(synthetic_root, MIN_SKILLS)
    make_real_suite(real_root, MIN_SKILLS_REAL)
    shutil.move(real_root / "real-1", real_root / "skill-3")
    edit_meta(real_root / "skill-3", name="skill-3")
    with pytest.raises(SuiteError) as caught:
        load_all(synthetic_root, real_root)
    assert caught.value.rule == RULE_UNIQUE_SKILL_NAMES
    assert caught.value.skill == "skill-3"


def test_load_all_takes_both_roots(tmp_path: Path) -> None:
    synthetic_root = tmp_path / "synthetic"
    real_root = tmp_path / "real"
    make_suite(synthetic_root, MIN_SKILLS)
    make_real_suite(real_root, MIN_SKILLS_REAL)
    names = [skill.name for skill in load_all(synthetic_root, real_root)]
    assert names == [f"skill-{i}" for i in range(MIN_SKILLS)] + [
        f"real-{i}" for i in range(MIN_SKILLS_REAL)
    ]


# The checkers.


def test_exact_passes_after_stripping() -> None:
    task = Task(id="t", text="?", checker="exact", expected="twf_greet")
    assert check(task, "  twf_greet\n")


def test_exact_passes_on_interior_spacing() -> None:
    # D24: a whitespace run is layout, not content.
    task = Task(id="t", text="?", checker="exact", expected="TWF-117 SILTED_BERTH")
    assert check(task, "TWF-117  SILTED_BERTH")
    assert check(task, "TWF-117\nSILTED_BERTH")


# normalise_answer (D24), one case per step, each passing and failing.

CL_S1 = Task(id="t", text="?", checker="exact", expected="CL-S1")


@pytest.mark.parametrize(
    "answer", ["**CL-S1**", "`CL-S1`", "CL-S1.", "  CL-S1 ", "CL-S1", "\tCL-S1\n"]
)
def test_exact_accepts_the_formatting_the_ticket_names(answer: str) -> None:
    assert check(CL_S1, answer)


@pytest.mark.parametrize("answer", ["CL-S7", "CL-S1 and CL-S2", "cl-s1", "CL-S"])
def test_exact_still_rejects_other_content(answer: str) -> None:
    assert not check(CL_S1, answer)


@pytest.mark.parametrize(
    ("answer", "normalised"),
    [
        ("  CL-S1\n", "CL-S1"),
        ("```\nCL-S1\n```", "CL-S1"),
        ("```text\nCL-S1\n```", "CL-S1"),
        ("**CL-S1**", "CL-S1"),
        ("__CL-S1__", "CL-S1"),
        ("`CL-S1`", "CL-S1"),
        ("*CL-S1*", "CL-S1"),
        ("_CL-S1_", "CL-S1"),
        ("***CL-S1***", "CL-S1"),
        ("**`CL-S1`**", "CL-S1"),
        ("CL-S1.", "CL-S1"),
        ("**CL-S1**.", "CL-S1"),
        ("**CL-S1.**", "CL-S1"),
        ("TWF-117  SILTED_BERTH", "TWF-117 SILTED_BERTH"),
        ("Café", "Café"),
    ],
)
def test_normalise_answer_strips_each_step(answer: str, normalised: str) -> None:
    assert normalise_answer(answer) == normalised


@pytest.mark.parametrize(
    ("answer", "normalised"),
    [
        # Whitespace: only the ends and the runs.
        ("CL-S1 CL-S2", "CL-S1 CL-S2"),
        # A fence that does not enclose the whole answer stays.
        ("Use:\n```\nCL-S1\n```", "Use: ``` CL-S1 ```"),
        # Emphasis that does not enclose the whole answer stays.
        ("**CL-S1** and CL-S2", "**CL-S1** and CL-S2"),
        ("`CL-S1", "`CL-S1"),
        ("twf_greet", "twf_greet"),
        ("**", "**"),
        # One trailing full stop, not two, and not one inside the answer.
        ("CL-S1..", "CL-S1."),
        ("CL-S1.x", "CL-S1.x"),
        # No case folding.
        ("cl-s1", "cl-s1"),
    ],
)
def test_normalise_answer_does_nothing_else(answer: str, normalised: str) -> None:
    assert normalise_answer(answer) == normalised


def test_normalise_answer_ends_in_the_one_text_normaliser() -> None:
    for answer in ("  Á  b\n\tc ", "**x  y**", "plain"):
        assert normalise_answer(answer) == normalise(normalise_answer(answer))


def test_exact_rejects_a_fenced_wrong_answer() -> None:
    assert not check(CL_S1, "```\nCL-S7\n```")
    assert not check(CL_S1, "**CL-S1**..")


def test_regex_matches_the_normalised_answer() -> None:
    task = Task(id="t", text="?", checker="regex", expected=r"TWF-240\s+CRATE_OVERHEFT")
    assert check(task, "**TWF-240 CRATE_OVERHEFT**.")
    assert check(task, "`TWF-240 CRATE_OVERHEFT`")
    assert not check(task, "**TWF-240** CRATE_OVERHEFT")


def test_contains_all_searches_the_normalised_answer() -> None:
    task = Task(
        id="t", text="?", checker="contains_all", expected=("ferry_sigil from", "twf_greet")
    )
    assert check(task, "The ferry_sigil\n  from twf_greet")
    assert not check(task, "The ferry_sigil to twf_greet")


@pytest.mark.parametrize(
    ("task_id", "changes"),
    [
        ("first-call", {"expected": "twf_greet."}),
        ("first-call", {"expected": "`twf_greet`"}),
        ("first-call", {"expected": "twf_greet  call"}),
        ("first-call", {"expected": " twf_greet"}),
        ("cast-off-input", {"expected": ["ferry_sigil", "**twf_greet**"]}),
        ("cast-off-input", {"expected": ["ferry_sigil\nfrom", "twf_greet"]}),
        ("overweight-error", {"example": "TWF-240 CRATE_OVERHEFT."}),
    ],
)
def test_rule_expected_normalised(skill_dir: Path, task_id: str, changes: dict) -> None:
    edit_task(skill_dir, task_id, **changes)
    error = breaks(skill_dir, RULE_EXPECTED_NORMALISED)
    assert task_id in str(error)


def test_expected_normalised_reads_the_example_not_the_pattern(skill_dir: Path) -> None:
    # A pattern is not an answer: `\.?$` in it is fine.
    edit_task(skill_dir, "overweight-error", expected=r"^TWF-240\s+CRATE_OVERHEFT\.?$")
    load_skill(skill_dir)


@pytest.mark.parametrize("name", SHIPPED_NAMES)
def test_every_shipped_expected_answer_is_normalised(name: str) -> None:
    for task in load_skill(SUITE_ROOT / name).tasks:
        for answer in answers_of(task):
            assert normalise_answer(answer) == answer, (task.id, answer)


@pytest.mark.parametrize("name", REAL_NAMES)
def test_every_real_expected_answer_is_normalised(name: str) -> None:
    for task in load_skill(REAL_ROOT / name).tasks:
        for answer in answers_of(task):
            assert normalise_answer(answer) == answer, (task.id, answer)


def test_regex_passes_on_full_match() -> None:
    task = Task(id="t", text="?", checker="regex", expected=r"TWF-240\s+CRATE_OVERHEFT")
    assert check(task, "TWF-240   CRATE_OVERHEFT\n")


def test_regex_fails_on_partial_match() -> None:
    task = Task(id="t", text="?", checker="regex", expected=r"TWF-240\s+CRATE_OVERHEFT")
    assert not check(task, "The answer is TWF-240 CRATE_OVERHEFT.")


def test_contains_all_passes_when_every_string_is_present() -> None:
    task = Task(id="t", text="?", checker="contains_all", expected=("ferry_sigil", "twf_greet"))
    assert check(task, "Pass the ferry_sigil that twf_greet returned.")


def test_contains_all_fails_when_one_string_is_missing() -> None:
    task = Task(id="t", text="?", checker="contains_all", expected=("ferry_sigil", "twf_greet"))
    assert not check(task, "Pass the ferry_sigil.")


def test_contains_all_is_case_sensitive() -> None:
    task = Task(id="t", text="?", checker="contains_all", expected=("TWF-503",))
    assert not check(task, "twf-503")


def test_check_refuses_an_unknown_checker() -> None:
    with pytest.raises(ValueError, match="unknown checker"):
        check(Task(id="t", text="?", checker="fuzzy", expected="x"), "x")

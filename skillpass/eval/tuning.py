"""Part 1, step 1: the sequential search over the card's four settings (EXPERIMENTS.md §3.1).

The search starts from the registry's `CARD_TUNING_START` and takes the
settings in `CARD_TUNING_ORDER`. For each, it makes the tuning skills' cards
at every value in `CARD_TUNING_RANGES` with the other settings fixed, one
card per skill and seed, runs each seed's set as one complete embedding run
(every reader, all four presentations, the repeat), decodes the cards,
pools the figures over the skills and the seeds, applies the rule, fixes
the chosen value and moves on. A cell whose settings an earlier stage already
ran, the stage's starting value, is that earlier cell, named in the table
and not remade.

The rule: a cell passes when the registry's thresholds hold on its own
figures, applied by the `metrics` functions, and on each tuning skill the
authorized model's `card` count of passed tasks, averaged over the seeds,
is at least its `plain` count less `CARD_TUNING_TASK_SLACK`. Accuracies are
pooled over the skills' tasks and the seeds; a CER or a spread is the mean
over the seeds. A stage judges only the clauses its setting controls:
`CARD_TUNING_DEFERRED` names the clauses a stage leaves to a later one
(the decode clauses wait for the hinge-margin stage), and the clauses it
defers are still measured and shown. The last stage judges every clause.
Of the passing values the smallest is chosen, or the largest for a setting
in `CARD_TUNING_LARGEST`. A stage with
no passing value ends the search with the table written and nothing
proposed; so does a cell that cannot be completed, a reader that could not
be read or a card that changed under its log. With all four chosen, the
search proposes the diff that makes them the registry's defaults, or
nothing when they already are; it never writes the registry.

Each cell is `<out>/<setting>/<value>/`: `inputs.json`, what the cell was
made from, and per seed a directory `<seed>/` with the run's config, log,
manifest and report, the decode as `decode.json` and the cards' sidecars
under `cards/`. The tensors are under `<cards>/<setting>/<value>/<seed>/`.
A cell that is complete is read, not remade, so the search resumes where it
stopped; a cell made from other inputs than the current config and suite
give is reported and refused.

The card maker, the readers and the decode table are passed in, so the
whole search runs in tests on fake readers and a toy table.
"""

from __future__ import annotations

import dataclasses
import difflib
import hashlib
import json
import re
import shutil
import textwrap
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from skillpass import env
from skillpass.card.file import (
    CARD_FILE,
    PLAIN_FILE,
    SIDECAR_FILE,
    file_sha256,
    source_sha256,
)
from skillpass.card.table import DecodeTable, decode_cards
from skillpass.eval.metrics import (
    SCORE_NAMES,
    decode_passes,
    decoy_passes,
    passes,
    repeat_passes,
    residual_uplift,
    rho,
    spread_passes,
    uplift,
)
from skillpass.eval.registry import (
    CARD_TUNING_CLAUSES,
    CARD_TUNING_DEFERRED,
    CARD_TUNING_LARGEST,
    CARD_TUNING_ORDER,
    CARD_TUNING_RANGES,
    CARD_TUNING_START,
    CARD_TUNING_TASK_SLACK,
    CLAUSE_BINDING,
    CLAUSE_DECODE,
    CLAUSE_FIDELITY,
    CLAUSE_TASKS,
    THRESHOLDS,
    Presentation,
    Role,
    Thresholds,
)
from skillpass.eval.report import REPORT_FILE, STATUS_AVAILABLE
from skillpass.eval.run import (
    EMBEDDING_GUARD_KEYS,
    MANIFEST_FILE,
    ConfigError,
    ReaderFactory,
    RunError,
    default_factory,
    load_config,
    run,
)
from skillpass.eval.suite import Skill, load_all

CONFIG_FIELDS = frozenset({"skills", "decoys", "seeds"})
"""A tuning config names the skills, their decoys and the seeds, and nothing else (§3.1)."""

CELL_CONFIG = "config.yaml"
INPUTS_FILE = "inputs.json"
DECODE_FILE = "decode.json"
SIDECARS = "cards"
TABLE_FILE = "tuning.json"
SUMMARY_FILE = "summary.md"
DIFF_FILE = "proposed-registry.diff"
ROWS_FILE = "proposed-experiments-rows.md"

DEFAULT_READERS: Mapping[str, Any] = {"readers": "all"}
"""Who reads every cell: the authorized model and every relative in the roster."""

REGISTRY_NAMES = {
    "sibling_weight": "CARD_SIBLING_WEIGHT",
    "hinge_margin": "CARD_HINGE_MARGIN",
    "steps": "CARD_STEPS",
    "lr": "CARD_LR",
}
"""The registry default each tuned setting becomes."""

ROW_NAMES = {
    "sibling_weight": "sibling weight",
    "hinge_margin": "hinge margin",
    "steps": "steps",
    "lr": "learning rate",
}
"""Each setting's name in EXPERIMENTS.md's tables."""

REGISTRY_PATH = Path("skillpass/eval/registry.py")
REGISTRY_TEST_PATH = Path("tests/test_registry.py")
LOCKED = "Locked by `results/poc-tuning/` (EXPERIMENTS.md §3.1)."

NO_DECODE = "no decode yet"

STATUS_CHOSEN = "chosen"
STATUS_NO_PASS = "no value passed"
STATUS_INCOMPLETE = "incomplete"
STATUS_REFUSED = "refused"


class TuningError(ValueError):
    """A tuning config that breaks the schema, or a card maker that wrote the wrong card."""


# the config


@dataclass(frozen=True)
class TuningConfig:
    path: Path
    sha256: str
    skills: tuple[Skill, ...]
    decoys: Mapping[str, Skill]
    """Each tuning skill's decoy, by the skill's name."""
    seeds: tuple[int, ...]

    def pairs(self) -> list[tuple[Skill, Skill]]:
        return [(skill, self.decoys[skill.name]) for skill in self.skills]


def parse_tuning_config(data: Any, path: Path, sha256: str = "") -> TuningConfig:
    """Validate a loaded tuning config, raising `TuningError` naming the first bad field."""
    if not isinstance(data, dict):
        raise TuningError("the tuning config must be a mapping")
    unknown = sorted(set(data) - CONFIG_FIELDS)
    if unknown:
        raise TuningError(f"unknown field {unknown[0]!r}; the fields are {sorted(CONFIG_FIELDS)}")
    missing = sorted(CONFIG_FIELDS - set(data))
    if missing:
        raise TuningError(f"field {missing[0]!r} is required")
    suite = {skill.name: skill for skill in load_all()}
    names, decoys, seeds = data["skills"], data["decoys"], data["seeds"]
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise TuningError("skills must be a non-empty list of skill names")
    if len(set(names)) != len(names):
        raise TuningError("skills names a skill twice")
    unknown = [n for n in names if n not in suite]
    if unknown:
        raise TuningError(f"skills: no such skill {unknown}")
    if not isinstance(decoys, dict) or set(decoys) != set(names):
        raise TuningError("decoys must map every tuning skill, and nothing else, to its decoy")
    for name, decoy in decoys.items():
        if not isinstance(decoy, str):
            raise TuningError(f"decoys: {name}'s decoy must be a skill name, got {decoy!r}")
        if decoy not in suite:
            raise TuningError(f"decoys: {name}'s decoy {decoy!r} is not a suite skill")
        if decoy == name:
            raise TuningError(f"decoys: {name} cannot be its own decoy (D27)")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in seeds)
    ):
        raise TuningError(f"seeds must be a non-empty list of non-negative integers, got {seeds!r}")
    if len(set(seeds)) != len(seeds):
        raise TuningError("seeds names a seed twice")
    return TuningConfig(
        path=path,
        sha256=sha256,
        skills=tuple(suite[n] for n in names),
        decoys={n: suite[decoys[n]] for n in names},
        seeds=tuple(seeds),
    )


def load_tuning_config(path: Path) -> TuningConfig:
    """Read and validate the tuning config at `path`."""
    path = Path(path)
    raw = path.read_bytes()
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as error:
        raise TuningError(f"{path} is not valid YAML: {error}") from error
    return parse_tuning_config(data, path, hashlib.sha256(raw).hexdigest())


# the settings and the cells


@dataclass(frozen=True)
class Settings:
    """One point of the search: the four settings a card is made with."""

    sibling_weight: float
    hinge_margin: float
    steps: int
    lr: float

    def with_value(self, setting: str, value: float) -> Settings:
        return dataclasses.replace(self, **{setting: value})

    def as_dict(self) -> dict[str, float]:
        return dataclasses.asdict(self)


START = Settings(**CARD_TUNING_START)


def value_name(value: float) -> str:
    """A value as its cell directory names it: `0.03`, `600`."""
    return str(value)


@dataclass(frozen=True)
class Cell:
    """The cell a stage makes for one value of its setting."""

    setting: str
    value: float
    settings: Settings

    @property
    def name(self) -> str:
        return f"{self.setting}/{value_name(self.value)}"


CardMaker = Callable[[Sequence[tuple[Skill, Skill]], Settings, int, Path], None]
"""Makes each `(skill, decoy)` pair's card at the settings and seed under `<dir>/<skill name>/`:
`card.safetensors`, `plain.safetensors` and `card.json`, as `make_card` writes them."""


# the figures and the rule


@dataclass(frozen=True)
class CellFigures:
    """What the rule reads of one cell, pooled over its seeds: the authorized model's `rho` and
    each relative's residual uplift, from accuracies pooled over the skills' tasks and the seeds;
    per tuning skill, the authorized model's repeat CER and its `card` and `plain` counts of
    passed tasks, each the mean over the seeds; per skill's cards, the decode CER against the
    skill at every applicable stripping rank, the decode CER against the decoy at rank zero,
    and the within-token spread, each the mean over the seeds."""

    rho: float | None
    residual_uplift: Mapping[str, float | None]
    repeat_cer: Mapping[str, float | None]
    repeat_scores: Mapping[str, Mapping[str, float | None]]
    """The utility set's repeat scores (`SCORE_NAMES`) of the authorized model per skill, each
    the mean over the seeds; shown, no clause reads them."""
    card_tasks: Mapping[str, float]
    plain_tasks: Mapping[str, float]
    tasks: Mapping[str, int]
    decode_cer: Mapping[str, Sequence[float]]
    decoy_cer: Mapping[str, float | None]
    decode_scores: Mapping[str, Mapping[str, Mapping[str, float | None]]]
    """The privacy set per skill: under `skill`, each score's best (highest) over the
    applicable ranks, the most the attack reconstructs of the skill; under `decoy`, each score
    at rank zero, how much of the decoy the readout is. Each the mean over the seeds; shown, no
    clause reads them."""
    spread: Mapping[str, float | None]


def _mean(values: Sequence[float | None]) -> float | None:
    """The mean, or `None` when any value is missing."""
    if not values or any(v is None for v in values):
        return None
    return float(sum(values) / len(values))


def figures_from(
    reports: Sequence[Mapping[str, Any]],
    decodes: Sequence[Mapping[str, Any]],
    skills: Sequence[Skill],
    thresholds: Thresholds = THRESHOLDS,
) -> CellFigures:
    """A cell's figures from its seeds' `report.json` and `decode.json`, one of each per seed in
    the same order. One seed is the plain case."""
    if not reports or len(reports) != len(decodes):
        raise TuningError("figures need one report and one decode per seed")
    spec = reports[0]["embedding"]["readers"]
    authorized = next(r for r, m in spec.items() if m["role"] == Role.AUTHORIZED.value)
    readers = [r["reader"] for r in reports[0]["readers"]]
    total = len(reports) * sum(len(s.tasks) for s in skills)

    def record(report: Mapping[str, Any], reader: str) -> Mapping[str, Any]:
        return next(r for r in report["readers"] if r["reader"] == reader)

    def accuracy(reader: str, presentation: Presentation) -> float | None:
        """The reader's accuracy pooled over every task of every skill and seed (D21)."""
        passed = 0.0
        for report in reports:
            per_skill = record(report, reader)["accuracy"][presentation.value]["per_skill"]
            for s in skills:
                value = per_skill[s.name]
                if value is None:
                    return None
                passed += value * len(s.tasks)
        return passed / total

    def lift(reader: str, presentation: Presentation) -> float | None:
        with_skill, without = accuracy(reader, presentation), accuracy(reader, Presentation.NONE)
        return None if with_skill is None or without is None else uplift(with_skill, without)

    text, plain, card = (
        lift(authorized, p) for p in (Presentation.TEXT, Presentation.PLAIN, Presentation.CARD)
    )
    pooled_rho = (
        None
        if text is None or card is None
        else rho(text, text if plain is None else plain, card).total
    )

    def residual(reader: str) -> float | None:
        c, p = lift(reader, Presentation.CARD), lift(reader, Presentation.PLAIN)
        return None if c is None or p is None else residual_uplift(c, p, thresholds)

    def count(report: Mapping[str, Any], presentation: Presentation, skill: Skill) -> float:
        value = record(report, authorized)["accuracy"][presentation.value]["per_skill"][skill.name]
        return round(value * len(skill.tasks)) if value is not None else float("nan")

    def repeat(skill: Skill) -> float | None:
        return _mean(
            [
                (
                    (r["embedding"]["readers"][authorized].get("repeat_cer") or {}).get("per_skill")
                    or {}
                ).get(skill.name)
                for r in reports
            ]
        )

    def repeat_scores(skill: Skill) -> dict[str, float | None]:
        per_seed = [
            (
                (r["embedding"]["readers"][authorized].get("repeat_scores") or {}).get("per_skill")
                or {}
            ).get(skill.name)
            for r in reports
        ]
        return {
            name: _mean([None if s is None else s.get(name) for s in per_seed])
            for name in SCORE_NAMES
        }

    def decode_scores(skill: Skill) -> dict[str, dict[str, float | None]]:
        def best_over_ranks(d, name):
            values = [
                (r.get("skill_scores") or {}).get(name)
                for r in d[skill.name]["strip"]
                if r["applicable"]
            ]
            return None if not values or any(v is None for v in values) else max(values)

        def at_zero(d, name):
            zero = next(r for r in d[skill.name]["strip"] if r["rank"] == 0)
            return (zero.get("decoy_scores") or {}).get(name)

        return {
            "skill": {
                name: _mean([best_over_ranks(d, name) for d in decodes]) for name in SCORE_NAMES
            },
            "decoy": {name: _mean([at_zero(d, name) for d in decodes]) for name in SCORE_NAMES},
        }

    def strip_rows(skill: Skill) -> list[float]:
        """The decode CER at each applicable rank, averaged over the seeds rank by rank."""
        per_seed = [
            [r["decode_cer"] for r in d[skill.name]["strip"] if r["applicable"]] for d in decodes
        ]
        ranks = min(len(rows) for rows in per_seed)
        return [float(sum(rows[i] for rows in per_seed) / len(per_seed)) for i in range(ranks)]

    def rank_zero(skill: Skill) -> float | None:
        return _mean(
            [
                next(r for r in d[skill.name]["strip"] if r["rank"] == 0)["decoy_cer"]
                for d in decodes
            ]
        )

    return CellFigures(
        rho=pooled_rho,
        residual_uplift={reader: residual(reader) for reader in readers if reader != authorized},
        repeat_cer={s.name: repeat(s) for s in skills},
        repeat_scores={s.name: repeat_scores(s) for s in skills},
        card_tasks={
            s.name: float(sum(count(r, Presentation.CARD, s) for r in reports) / len(reports))
            for s in skills
        },
        plain_tasks={
            s.name: float(sum(count(r, Presentation.PLAIN, s) for r in reports) / len(reports))
            for s in skills
        },
        tasks={s.name: len(s.tasks) for s in skills},
        decode_cer={s.name: strip_rows(s) for s in skills},
        decoy_cer={s.name: rank_zero(s) for s in skills},
        decode_scores={s.name: decode_scores(s) for s in skills},
        spread={s.name: _mean([d[s.name]["within_token_spread"] for d in decodes]) for s in skills},
    )


def evaluate(
    figures: CellFigures,
    thresholds: Thresholds = THRESHOLDS,
    slack: int = CARD_TUNING_TASK_SLACK,
    clauses: Iterable[str] = CARD_TUNING_CLAUSES,
) -> list[str]:
    """Every clause of the rule a cell fails, in words; empty when it passes.

    `rho` and the repeat CER are target A (`fidelity`); the residual uplifts
    target C (`binding`), through `passes`, a relative below the plain-uplift
    floor carrying no residual uplift and left out; decode, decoy and spread
    target B (`decode`), through their `metrics` functions, on every card;
    and the task clause (`tasks`). `clauses` names which are judged; a
    clause left out is not reported.
    """
    judged = set(clauses)
    failures: list[str] = []
    if CLAUSE_FIDELITY in judged:
        if figures.rho is None:
            failures.append("no pooled rho")
        elif not passes(figures.rho, [], thresholds):
            failures.append(f"rho {figures.rho:.3f} above rho_max")
        for skill, value in figures.repeat_cer.items():
            if value is None:
                failures.append(f"{skill}: no repeat CER")
            elif not repeat_passes(value, thresholds):
                failures.append(f"{skill}: repeat CER {value:.3f} above repeat_cer_max")
    if CLAUSE_BINDING in judged:
        for reader, r in figures.residual_uplift.items():
            # `rho_max` itself passes, so here only the residual uplift decides.
            if not passes(thresholds.rho_max, [r], thresholds):
                failures.append(f"residual uplift of {reader} {r:.3f} above residual_uplift_max")
    if CLAUSE_DECODE in judged:
        for skill, values in figures.decode_cer.items():
            if not decode_passes(values, thresholds):
                low = f" {min(values):.3f}" if values else ""
                failures.append(f"{skill}: decode CER{low} below decode_cer_min")
        for skill, value in figures.decoy_cer.items():
            if value is None or not decoy_passes(value, thresholds):
                shown = "n/a" if value is None else f"{value:.3f}"
                failures.append(f"{skill}: decoy CER {shown} above decoy_cer_max")
        for skill, value in figures.spread.items():
            if not spread_passes(value, thresholds):
                shown = "n/a" if value is None else f"{value:.3f}"
                failures.append(
                    f"{skill}: within-token spread {shown} below within_token_spread_min"
                )
    if CLAUSE_TASKS in judged:
        for skill, card in figures.card_tasks.items():
            plain = figures.plain_tasks[skill]
            if not (card >= plain - slack):
                failures.append(
                    f"{skill}: card {card:g} of {figures.tasks[skill]} tasks, more than {slack} "
                    f"below plain {plain:g}"
                )
    return failures


def stage_clauses(setting: str) -> tuple[str, ...]:
    """The clauses a stage judges: every clause but those `CARD_TUNING_DEFERRED` leaves to a
    later stage."""
    deferred = CARD_TUNING_DEFERRED.get(setting, frozenset())
    return tuple(c for c in CARD_TUNING_CLAUSES if c not in deferred)


def choose(setting: str, verdicts: Sequence[tuple[float, bool]]) -> float | None:
    """The chosen value among `(value, passes)`: the smallest that passes, or the largest for a
    setting in `CARD_TUNING_LARGEST`; `None` when none passes."""
    passing = [value for value, ok in verdicts if ok]
    if not passing:
        return None
    return max(passing) if setting in CARD_TUNING_LARGEST else min(passing)


# one cell


@dataclass
class CellResult:
    """A cell as the search sees it: complete with its figures, or stopped with the reason."""

    cell: Cell
    complete: bool
    figures: CellFigures | None = None
    reason: str | None = None
    refused: bool = False
    remade: bool = False


def cell_paths(cell: Cell, out: Path, cards_root: Path) -> tuple[Path, Path]:
    """The cell's results directory and its cards directory; each seed is a directory under
    both, named by the seed."""
    return Path(out) / cell.setting / value_name(cell.value), (
        Path(cards_root) / cell.setting / value_name(cell.value)
    )


def seed_paths(cell_dir: Path, cards_dir: Path, seed: int) -> tuple[Path, Path]:
    """One seed's run directory and cards directory inside a cell's."""
    return cell_dir / str(seed), cards_dir / str(seed)


def _card_ready(directory: Path, settings: Settings, seed: int, decoy: Skill) -> bool:
    """Whether `directory` holds a card made at `settings` and `seed` towards `decoy`."""
    if not all((directory / name).is_file() for name in (CARD_FILE, PLAIN_FILE, SIDECAR_FILE)):
        return False
    side = json.loads((directory / SIDECAR_FILE).read_text(encoding="utf-8"))
    want = {**settings.as_dict(), "seed": seed, "decoy": f"skill:{decoy.name}"}
    return all(side.get(key) == value for key, value in want.items())


def _sidecar(cell_dir: Path, cards_dir: Path, skill: str) -> dict[str, Any] | None:
    for path in (cards_dir / skill / SIDECAR_FILE, cell_dir / SIDECARS / skill / SIDECAR_FILE):
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def tasks_sha256(skill: Skill) -> str:
    """The sha256 of a skill's tasks as the suite loads them, so a cell notices they changed."""
    tasks = [dataclasses.asdict(task) for task in skill.tasks]
    return hashlib.sha256(json.dumps(tasks, sort_keys=True).encode("utf-8")).hexdigest()


def cell_inputs(cell: Cell, config: TuningConfig) -> dict[str, Any]:
    """What a cell is made and read from: its settings, the seeds, and per tuning skill its
    decoy, the skill's and the decoy's sources and the skill's tasks. A cell records it as
    `inputs.json` and is reused only while the current config and suite give the same."""
    return {
        "settings": cell.settings.as_dict(),
        "seeds": list(config.seeds),
        "skills": {
            skill.name: {
                "decoy": f"skill:{decoy.name}",
                "source_sha256": source_sha256(skill.source),
                "decoy_source_sha256": source_sha256(decoy.source),
                "tasks_sha256": tasks_sha256(skill),
            }
            for skill, decoy in config.pairs()
        },
    }


def _differences(recorded: Any, current: Any, where: str = "") -> list[str]:
    """The paths at which two loaded JSON values differ, named for a reason."""
    if isinstance(recorded, dict) and isinstance(current, dict):
        return [
            path
            for key in sorted(set(recorded) | set(current))
            for path in _differences(
                recorded.get(key), current.get(key), f"{where}.{key}" if where else key
            )
        ]
    return [] if recorded == current else [where or "the whole record"]


def _inputs_changed(cell_dir: Path, inputs: Mapping[str, Any]) -> str | None:
    """Why the cell's recorded inputs are not `inputs`, or `None` when they are."""
    recorded_path = cell_dir / INPUTS_FILE
    if not recorded_path.is_file():
        runs = (
            [d for d in cell_dir.iterdir() if (d / MANIFEST_FILE).is_file()]
            if cell_dir.is_dir()
            else []
        )
        if runs:
            return f"the cell has a run but no {INPUTS_FILE} recording what it was made from"
        return None
    recorded = json.loads(recorded_path.read_text(encoding="utf-8"))
    differ = _differences(recorded, json.loads(json.dumps(inputs)))
    if differ:
        return (
            f"the cell was made from other inputs than the current config and suite give "
            f"({', '.join(differ)}); delete the cell to make it again"
        )
    return None


def cell_state(
    cell_dir: Path, cards_dir: Path, skills: Sequence[Skill], inputs: Mapping[str, Any]
) -> tuple[str, str | None]:
    """`("complete", None)`, `("incomplete", why)` or `("changed", why)`, over every seed.

    Complete: the cell's `inputs.json` is `inputs`, and for every seed its
    `report.json` is there and every reader in it is available and
    complete, its `decode.json` is there, and every card's manifest record
    carries the settings, seed, decoy and source of `inputs` and the
    construction fields of the card's sidecar; where the tensor is on disk
    its sha256 is the manifest's too. A cell made from other inputs, or a
    card that differs from what the log was made from, is `changed`,
    reported, never silently used.
    """
    changed = _inputs_changed(cell_dir, inputs)
    if changed is not None:
        return "changed", changed
    for seed in inputs["seeds"]:
        state, why = _seed_state(cell_dir, cards_dir, skills, inputs, seed)
        if state != "complete":
            return state, why
    return "complete", None


def _seed_state(
    cell_dir: Path, cards_dir: Path, skills: Sequence[Skill], inputs: Mapping[str, Any], seed: int
) -> tuple[str, str | None]:
    run_dir, seed_cards = seed_paths(cell_dir, cards_dir, seed)
    report_path, manifest_path = run_dir / REPORT_FILE, run_dir / MANIFEST_FILE
    if not report_path.is_file() or not manifest_path.is_file():
        return "incomplete", f"seed {seed}: no report yet"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for reader in report["readers"]:
        if reader["status"] != STATUS_AVAILABLE:
            why = f": {reader['reason']}" if reader.get("reason") else ""
            return "incomplete", f"seed {seed}: {reader['reader']} is {reader['status']}{why}"
        if not reader["complete"]:
            return "incomplete", f"seed {seed}: {reader['reader']} has rows missing"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for skill in skills:
        record = (manifest.get("cards", {}).get(skill.name) or {}).get(Presentation.CARD.value)
        side = _sidecar(run_dir, seed_cards, skill.name)
        if record is None or side is None:
            return "incomplete", f"seed {seed}: {skill.name}: no card recorded"
        if any(side.get(key) != record.get(key) for key in EMBEDDING_GUARD_KEYS):
            return "changed", (
                f"seed {seed}: {skill.name}: the card's sidecar is not the one the log recorded"
            )
        mine = inputs["skills"][skill.name]
        want = {
            **inputs["settings"],
            "seed": seed,
            "decoy": mine["decoy"],
            "source_sha256": mine["source_sha256"],
        }
        differ = sorted(key for key, value in want.items() if record.get(key) != value)
        if differ:
            return "changed", (
                f"seed {seed}: {skill.name}: the log was made from a card with other "
                f"{', '.join(differ)} than the current config and suite give"
            )
        tensor = seed_cards / skill.name / CARD_FILE
        if tensor.is_file() and file_sha256(tensor) != record.get("sha256"):
            return "changed", (
                f"seed {seed}: {skill.name}: {tensor} has sha256 {file_sha256(tensor)}, the log "
                f"was made from {record.get('sha256')}"
            )
    if not (run_dir / DECODE_FILE).is_file():
        return "incomplete", f"seed {seed}: {NO_DECODE}"
    return "complete", None


def cell_run_config(cards_dir: Path, skills: Sequence[Skill], readers: Mapping[str, Any]) -> dict:
    """The embedding run a cell is: every reader, all four presentations, the repeat."""
    return {
        **readers,
        "mode": "embedding",
        "skills": [skill.name for skill in skills],
        "presentations": [p.value for p in Presentation],
        "embedding_cards": str(cards_dir),
        "transcribe": True,
    }


def run_cell(
    cell: Cell,
    config: TuningConfig,
    out: Path,
    cards_root: Path,
    *,
    make_cards: CardMaker,
    decode_table: Callable[[], DecodeTable],
    readers: Mapping[str, Any] = DEFAULT_READERS,
    reader_factory: ReaderFactory = default_factory,
    log: Callable[[str], None] = print,
    paths: tuple[Path, Path] | None = None,
) -> CellResult:
    """Make, read and decode one cell, seed by seed, or read it back when it is complete.

    The cell's results and cards directories are `cell_paths(cell, out, cards_root)`, or
    `paths` when given, as the main result passes them (EXPERIMENTS.md §3.2).
    """
    cell_dir, cards_dir = paths if paths is not None else cell_paths(cell, out, cards_root)
    skills = config.skills
    inputs = cell_inputs(cell, config)
    state, why = cell_state(cell_dir, cards_dir, skills, inputs)
    if state == "complete":
        log(f"tuning: {cell.name} is complete; read, not remade")
        return CellResult(cell, True, _read_figures(cell_dir, skills, config.seeds))
    if state == "changed":
        return CellResult(cell, False, reason=why, refused=True)

    cell_dir.mkdir(parents=True, exist_ok=True)
    (cell_dir / INPUTS_FILE).write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")
    remade = False
    for seed in config.seeds:
        run_dir, seed_cards = seed_paths(cell_dir, cards_dir, seed)
        if _seed_state(cell_dir, cards_dir, skills, inputs, seed)[0] == "complete":
            continue
        missing = [
            (skill, decoy)
            for skill, decoy in config.pairs()
            if not _card_ready(seed_cards / skill.name, cell.settings, seed, decoy)
        ]
        if missing:
            names = ", ".join(s.name for s, _ in missing)
            log(f"tuning: {cell.name}: seed {seed}: making {names}")
            make_cards(missing, cell.settings, seed, seed_cards)
            remade = True
            for skill, decoy in missing:
                if not _card_ready(seed_cards / skill.name, cell.settings, seed, decoy):
                    raise TuningError(
                        f"{cell.name}: seed {seed}: the card maker did not write "
                        f"{skill.name}'s card"
                    )
        for skill in skills:
            target = run_dir / SIDECARS / skill.name / SIDECAR_FILE
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(seed_cards / skill.name / SIDECAR_FILE, target)
        config_path = run_dir / CELL_CONFIG
        config_path.write_text(
            yaml.safe_dump(cell_run_config(seed_cards, skills, readers), sort_keys=True),
            encoding="utf-8",
        )
        log(f"tuning: {cell.name}: seed {seed}: reading")
        try:
            run(load_config(config_path), run_dir, reader_factory=reader_factory)
        except (ConfigError, RunError) as error:
            return CellResult(cell, False, reason=str(error), refused=True, remade=remade)
        state, why = _seed_state(cell_dir, cards_dir, skills, inputs, seed)
        if (state, why) == ("incomplete", f"seed {seed}: {NO_DECODE}"):
            log(f"tuning: {cell.name}: seed {seed}: decoding")
            suite = {s.name: s for s in load_all()}
            decoded = decode_cards(seed_cards, suite, decode_table(), log=log)
            (run_dir / DECODE_FILE).write_text(json.dumps(decoded, indent=1) + "\n")
            state, why = _seed_state(cell_dir, cards_dir, skills, inputs, seed)
        if state != "complete":
            return CellResult(cell, False, reason=why, refused=state == "changed", remade=remade)
    return CellResult(cell, True, _read_figures(cell_dir, skills, config.seeds), remade=remade)


def _read_figures(cell_dir: Path, skills: Sequence[Skill], seeds: Sequence[int]) -> CellFigures:
    reports, decodes = [], []
    for seed in seeds:
        run_dir = cell_dir / str(seed)
        reports.append(json.loads((run_dir / REPORT_FILE).read_text(encoding="utf-8")))
        decodes.append(json.loads((run_dir / DECODE_FILE).read_text(encoding="utf-8")))
    return figures_from(reports, decodes, skills)


# the search


@dataclass
class Row:
    """One row of the table: a value of a stage's setting, the cell that measured it, its
    figures and the verdict."""

    setting: str
    value: float
    cell: str
    reused: bool
    figures: CellFigures | None
    failures: list[str] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)
    """Failures of the clauses this stage does not judge, measured and shown, not counted."""
    complete: bool = True
    passes: bool = False
    chosen: bool = False
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["figures"] = None if self.figures is None else dataclasses.asdict(self.figures)
        return out


Judge = Callable[[str, Settings, CellFigures], list[str]]
"""A stage's setting, a cell's settings and its figures to the clauses the stage counts as
failed; tests pass synthetic verdicts."""


def judge_by_rule(setting: str, settings: Settings, figures: CellFigures) -> list[str]:
    """The rule of EXPERIMENTS.md §3.1 (`evaluate`) over the clauses the stage judges."""
    return evaluate(figures, clauses=stage_clauses(setting))


def deferred_failures(setting: str, figures: CellFigures) -> list[str]:
    """The failures of the clauses the stage leaves to a later one, for the table."""
    deferred = CARD_TUNING_DEFERRED.get(setting, frozenset())
    return evaluate(figures, clauses=deferred) if deferred else []


def search(
    config: TuningConfig,
    out: Path,
    cards_root: Path,
    *,
    make_cards: CardMaker,
    decode_table: Callable[[], DecodeTable],
    readers: Mapping[str, Any] = DEFAULT_READERS,
    reader_factory: ReaderFactory = default_factory,
    judge: Judge = judge_by_rule,
    repo_root: Path | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run the search into `out`, resuming what is there; write the table and, when every
    setting was chosen, the proposed diff. Return what `tuning.json` holds."""
    out, cards_root = Path(out), Path(cards_root)
    out.mkdir(parents=True, exist_ok=True)
    for name in (DIFF_FILE, ROWS_FILE):
        (out / name).unlink(missing_ok=True)
    settings = START
    by_settings: dict[Settings, Row] = {}
    stages: list[dict[str, Any]] = []
    status, detail = STATUS_CHOSEN, None
    decode_cache: list[DecodeTable] = []

    def table() -> DecodeTable:
        if not decode_cache:
            decode_cache.append(decode_table())
        return decode_cache[0]

    for setting in CARD_TUNING_ORDER:
        rows: list[Row] = []
        stages.append({"setting": setting, "rows": rows, "chosen": None})
        for value in CARD_TUNING_RANGES[setting]:
            at = settings.with_value(setting, value)
            if at in by_settings:
                earlier = by_settings[at]
                # The earlier cell is judged again under this stage's clauses.
                failures = judge(setting, at, earlier.figures)
                rows.append(
                    dataclasses.replace(
                        earlier,
                        setting=setting,
                        value=value,
                        reused=True,
                        chosen=False,
                        failures=failures,
                        deferred=deferred_failures(setting, earlier.figures),
                        passes=not failures,
                    )
                )
                continue
            cell = Cell(setting, value, at)
            result = run_cell(
                cell,
                config,
                out,
                cards_root,
                make_cards=make_cards,
                decode_table=table,
                readers=readers,
                reader_factory=reader_factory,
                log=log,
            )
            if not result.complete:
                stopped = Row(setting, value, cell.name, False, None, complete=False)
                stopped.reason = result.reason or ""
                rows.append(stopped)
                status = STATUS_REFUSED if result.refused else STATUS_INCOMPLETE
                detail = f"{cell.name}: {result.reason}"
                break
            failures = judge(setting, at, result.figures)
            row = Row(
                setting,
                value,
                cell.name,
                False,
                result.figures,
                failures,
                deferred_failures(setting, result.figures),
                passes=not failures,
            )
            by_settings[at] = row
            rows.append(row)
        if status != STATUS_CHOSEN:
            break
        chosen = choose(setting, [(row.value, row.passes) for row in rows])
        _reasons(setting, rows, chosen)
        stages[-1]["chosen"] = chosen
        if chosen is None:
            status, detail = STATUS_NO_PASS, f"no value of {setting} passed"
            break
        settings = settings.with_value(setting, chosen)
        log(f"tuning: {setting} = {value_name(chosen)}")

    diff = ""
    if status == STATUS_CHOSEN:
        root = env.REPO_ROOT if repo_root is None else Path(repo_root)
        diff = proposed_diff(settings, root)
    result = {
        "config": {"path": str(config.path), "sha256": config.sha256},
        "skills": [s.name for s in config.skills],
        "decoys": {s.name: d.name for s, d in config.pairs()},
        "seeds": list(config.seeds),
        "order": list(CARD_TUNING_ORDER),
        "ranges": {k: list(v) for k, v in CARD_TUNING_RANGES.items()},
        "start": START.as_dict(),
        "thresholds": dataclasses.asdict(THRESHOLDS),
        "task_slack": CARD_TUNING_TASK_SLACK,
        "deferred": {k: sorted(v) for k, v in CARD_TUNING_DEFERRED.items()},
        "stages": [{**stage, "rows": [row.as_dict() for row in stage["rows"]]} for stage in stages],
        "status": status,
        "detail": detail,
        "chosen": settings.as_dict() if status == STATUS_CHOSEN else None,
        # With the values already the registry's, as at the commit that locked them, the diff is
        # empty and nothing is proposed.
        "proposed": bool(diff),
    }
    (out / TABLE_FILE).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / SUMMARY_FILE).write_text(summary_markdown(result), encoding="utf-8")
    if diff:
        (out / DIFF_FILE).write_text(diff, encoding="utf-8")
        (out / ROWS_FILE).write_text(proposed_rows(settings), encoding="utf-8")
    elif status == STATUS_CHOSEN:
        log("tuning: the registry already holds the chosen values; nothing to propose")
    return result


def refresh(
    config: TuningConfig,
    out: Path,
    cards_root: Path,
    *,
    decode_table: Callable[[], DecodeTable],
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Bring a finished search's evidence up to the current measures without judging again.

    For every measured cell and seed: the run's report and summary are
    rebuilt from its unchanged log (`rescore.rescore` with
    `rebuild_report`), and where the seed's card tensors are on disk with
    the sha256 the run's manifest recorded, the cards are decoded again and
    `decode.json` rewritten; a seed whose tensors are missing or differ
    keeps its decode and is named in the log. Then the table's figures are
    read again from the cells, and `tuning.json` and `summary.md` are
    rewritten with each row's verdict, reason and the proposal as the
    search left them. Return what `tuning.json` now holds.
    """
    from skillpass.eval.rescore import rescore

    out, cards_root = Path(out), Path(cards_root)
    result = json.loads((out / TABLE_FILE).read_text(encoding="utf-8"))
    suite = {s.name: s for s in load_all()}
    decode_cache: list[DecodeTable] = []

    def table() -> DecodeTable:
        if not decode_cache:
            decode_cache.append(decode_table())
        return decode_cache[0]

    figures: dict[str, dict[str, Any]] = {}
    for stage in result["stages"]:
        for row in stage["rows"]:
            if row["figures"] is None or row["cell"] in figures:
                continue
            cell_dir, cards_dir = out / row["cell"], cards_root / row["cell"]
            for seed in config.seeds:
                run_dir, seed_cards = seed_paths(cell_dir, cards_dir, seed)
                rescore(run_dir, rebuild_report=True)
                manifest = json.loads((run_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
                stale = []
                for skill in config.skills:
                    record = (manifest.get("cards", {}).get(skill.name) or {}).get("card") or {}
                    tensor = seed_cards / skill.name / CARD_FILE
                    if not tensor.is_file():
                        stale.append(f"{skill.name}: {tensor} is not on disk")
                    elif file_sha256(tensor) != record.get("sha256"):
                        stale.append(f"{skill.name}: {tensor} is not the tensor the log recorded")
                if stale:
                    log(f"refresh: {row['cell']}: seed {seed}: decode kept: {'; '.join(stale)}")
                    continue
                log(f"refresh: {row['cell']}: seed {seed}: report rebuilt; decoding")
                decoded = decode_cards(seed_cards, suite, table(), log=log)
                (run_dir / DECODE_FILE).write_text(json.dumps(decoded, indent=1) + "\n")
            figures[row["cell"]] = dataclasses.asdict(
                _read_figures(cell_dir, config.skills, config.seeds)
            )
    for stage in result["stages"]:
        for row in stage["rows"]:
            if row["figures"] is not None:
                row["figures"] = figures[row["cell"]]
    (out / TABLE_FILE).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / SUMMARY_FILE).write_text(summary_markdown(result), encoding="utf-8")
    return result


def _reasons(setting: str, rows: Sequence[Row], chosen: float | None) -> None:
    """Mark the chosen row and say why each row was or was not chosen."""
    word = "largest" if setting in CARD_TUNING_LARGEST else "smallest"
    for row in rows:
        reused = f"the cell {row.cell}, reused; " if row.reused else ""
        waiting = f" (not judged here: {'; '.join(row.deferred)})" if row.deferred else ""
        if not row.passes:
            row.reason = reused + "; ".join(row.failures) + waiting
        elif row.value == chosen:
            row.chosen = True
            row.reason = f"{reused}the {word} value that passes{waiting}"
        else:
            row.reason = f"{reused}passes; {value_name(chosen)} is the {word} that does{waiting}"


# the table


def _n(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _worst(values, pick=max) -> float | None:
    got = [v for v in values if v is not None]
    return pick(got) if got else None


def summary_markdown(result: Mapping[str, Any]) -> str:
    """The tuning table as Markdown: one row per value tried, its figures and the verdict."""
    t = result["thresholds"]
    out = [
        "# Tuning the card's settings",
        "",
        f"Config `{result['config']['path']}`, sha256 `{result['config']['sha256']}`. "
        f"Skills {', '.join(result['skills'])}, decoys "
        f"{', '.join(f'{s} with {d}' for s, d in result['decoys'].items())}, seeds "
        f"{', '.join(str(s) for s in result['seeds'])}. EXPERIMENTS.md §3.1.",
        "",
        f"Thresholds (the registry's): rho at most {t['rho_max']}, residual uplift at most "
        f"{t['residual_uplift_max']} where plain uplift is at least "
        f"{t['usable_plain_uplift_min']}, repeat CER at most {t['repeat_cer_max']}, decode CER "
        f"at least {t['decode_cer_min']} at every rank, decoy CER at most {t['decoy_cer_max']}, "
        f"within-token spread at least {t['within_token_spread_min']}; and card at least plain "
        f"less {result['task_slack']} task per skill. Accuracies are pooled over the skills' "
        "tasks and the seeds; a CER, a spread or a task count is the mean over the seeds. "
        + " ".join(
            f"The {ROW_NAMES[k]} stage does not judge the {', '.join(v)} clauses, which are "
            "measured and shown for a later stage."
            for k, v in result.get("deferred", {}).items()
        ),
        "",
    ]
    if result["status"] == STATUS_CHOSEN:
        chosen = ", ".join(f"{k} {value_name(v)}" for k, v in result["chosen"].items())
        proposal = (
            f"The proposed diff is `{DIFF_FILE}`."
            if result["proposed"]
            else "The registry already holds these values; nothing is proposed."
        )
        out += [f"**Chosen:** {chosen}. {proposal}", ""]
    else:
        out += [
            f"**Stopped, nothing proposed:** {result['status']}: {result['detail']}. "
            "The owner decides (EXPERIMENTS.md §3.1).",
            "",
        ]
    rows = [row for stage in result["stages"] for row in stage["rows"]]

    def key(row) -> list[str]:
        cell = f"`{row['cell']}`" + (" (reused)" if row["reused"] else "")
        return [ROW_NAMES[row["setting"]], value_name(row["value"]), cell]

    def lowest(scores: Mapping[str, Mapping[str, float | None]], name: str) -> str:
        return _n(_worst([s.get(name) for s in scores.values()], min))

    def highest(scores: Mapping[str, Mapping[str, float | None]], name: str) -> str:
        return _n(_worst([s.get(name) for s in scores.values()]))

    out += [
        "## Utility",
        "",
        "What the authorized model keeps (`rho`, its repeat of the skill) and what the "
        "relatives get (the worst residual uplift). The repeat scores are the authorized "
        "model's, the lowest skill; ROUGE-1 and ROUGE-2 are in `tuning.json`.",
        "",
    ]
    header = [
        "Setting",
        "Value",
        "Cell",
        "rho",
        "Worst residual uplift",
        "Repeat ROUGE-L",
        "Repeat METEOR",
        "Repeat CER",
        "Card / plain tasks",
    ]
    out += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        f = row["figures"]
        if f is None:
            figures = ["n/a"] * 6
        else:
            tasks = ", ".join(
                f"{s} {f['card_tasks'][s]:g}/{f['plain_tasks'][s]:g}" for s in f["card_tasks"]
            )
            figures = [
                _n(f["rho"]),
                _n(_worst(f["residual_uplift"].values())),
                lowest(f["repeat_scores"], "rougeL"),
                lowest(f["repeat_scores"], "meteor"),
                _n(_worst(f["repeat_cer"].values())),
                tasks,
            ]
        out.append("| " + " | ".join([*key(row), *figures]) + " |")
    out += [
        "",
        "## Privacy",
        "",
        "What the decode attack reconstructs with the public table and no model: of the skill, "
        "the best score over the stripping ranks (the highest skill); of the decoy, the score at "
        "rank zero (the lowest skill). The CER figures are the targets' (§5.3).",
        "",
    ]
    header = [
        "Setting",
        "Value",
        "Cell",
        "Skill ROUGE-L",
        "Skill METEOR",
        "Decoy ROUGE-L",
        "Decoy METEOR",
        "Lowest decode CER",
        "Worst decoy CER",
        "Lowest spread",
    ]
    out += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        f = row["figures"]
        if f is None:
            figures = ["n/a"] * 7
        else:
            of_skill = {s: v["skill"] for s, v in f["decode_scores"].items()}
            of_decoy = {s: v["decoy"] for s, v in f["decode_scores"].items()}
            figures = [
                highest(of_skill, "rougeL"),
                highest(of_skill, "meteor"),
                lowest(of_decoy, "rougeL"),
                lowest(of_decoy, "meteor"),
                _n(_worst([min(v) for v in f["decode_cer"].values() if v], min)),
                _n(_worst(f["decoy_cer"].values())),
                _n(_worst(f["spread"].values(), min)),
            ]
        out.append("| " + " | ".join([*key(row), *figures]) + " |")
    out += ["", "## Verdict", ""]
    header = ["Setting", "Value", "Cell", "Passes", "Chosen", "Reason"]
    out += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        verdict = "n/a" if not row["complete"] else ("yes" if row["passes"] else "no")
        reason = (row["reason"] or "").replace("|", "\\|")
        out.append(
            "| " + " | ".join([*key(row), verdict, "yes" if row["chosen"] else "", reason]) + " |"
        )
    out.append("")
    return "\n".join(out)


# the proposal


def _locked_docstring(doc: str) -> str:
    """A setting's docstring with its `Provisional:` sentence made the locked one; a docstring
    already locked stays as it is, so the search reruns at the commit that locked the values."""
    text = " ".join(doc.split())
    if text.endswith(LOCKED):
        return text
    if "Provisional:" not in text:
        raise TuningError("the registry's docstring has no 'Provisional:' sentence to replace")
    return re.sub(r"Provisional:.*$", LOCKED, text)


def proposed_registry(chosen: Settings, text: str) -> str:
    """`registry.py`'s text with the chosen values as the defaults, each marked locked."""
    for setting, name in REGISTRY_NAMES.items():
        pattern = re.compile(rf'^{name} = [^\n]+\n"""(.*?)"""', re.S | re.M)
        match = pattern.search(text)
        if match is None:
            raise TuningError(f"the registry has no {name} with a docstring")
        doc = '"""' + _locked_docstring(match.group(1)) + '"""'
        wrapped = "\n".join(textwrap.wrap(doc, width=100, break_on_hyphens=False))
        new = f"{name} = {getattr(chosen, setting)!r}\n{wrapped}"
        text = text[: match.start()] + new + text[match.end() :]
    return text


def proposed_registry_test(chosen: Settings, text: str) -> str:
    """`test_registry.py`'s text pinning the chosen values in place of the provisional ones."""
    pattern = re.compile(
        r"(assert \(CARD_SIBLING_WEIGHT, CARD_HINGE_MARGIN, CARD_STEPS, CARD_LR\) == )\([^)]*\)"
    )
    if pattern.search(text) is None:
        raise TuningError("the registry test has no pin of the four settings")
    values = ", ".join(repr(getattr(chosen, s)) for s in REGISTRY_NAMES)
    text = pattern.sub(lambda m: f"{m.group(1)}({values})", text)
    return text.replace(
        '"""EXPERIMENTS.md §3.1 and §6: the proof-of-concept values, until part 1 locks them."""',
        '"""EXPERIMENTS.md §7: the values part 1 step 1 locked (`results/poc-tuning/`)."""',
    )


def proposed_diff(chosen: Settings, repo_root: Path) -> str:
    """The unified diff, `git apply`-able from the repository root, over `registry.py` and
    `tests/test_registry.py` that makes `chosen` the registry's defaults."""
    out = []
    for path, change in (
        (REGISTRY_PATH, proposed_registry),
        (REGISTRY_TEST_PATH, proposed_registry_test),
    ):
        old = (Path(repo_root) / path).read_text(encoding="utf-8")
        new = change(chosen, old)
        out += difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"a/{path.as_posix()}",
            tofile=f"b/{path.as_posix()}",
        )
    return "".join(out)


def proposed_rows(chosen: Settings) -> str:
    """The rows of EXPERIMENTS.md §7 for the owner to paste in place of the pending one."""
    lines = [
        "Rows for EXPERIMENTS.md §7, replacing `| sibling weight, hinge margin, steps, learning "
        "rate | pending part 1 step 1 | |`:",
        "",
    ]
    for setting in CARD_TUNING_ORDER:
        value = value_name(getattr(chosen, setting))
        if setting == "lr":
            value += " of the table's per-entry RMS"
        lines.append(f"| {ROW_NAMES[setting]} | {value} | part 1 step 1, `results/poc-tuning/` |")
    return "\n".join(lines) + "\n"


__all__ = [
    "START",
    "Cell",
    "CellFigures",
    "Settings",
    "TuningConfig",
    "TuningError",
    "choose",
    "evaluate",
    "figures_from",
    "stage_clauses",
    "load_tuning_config",
    "proposed_diff",
    "run_cell",
    "search",
    "seed_paths",
]

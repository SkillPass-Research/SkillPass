"""From the answer log to `report.json` and `summary.md`.

ARCHITECTURE.md §4.2 applied to one run. `report_from_log` reads nothing but
the log's rows, the run's config and its manifest, so a report is recomputed
from what a results directory holds without running a model. Every number
comes from `skillpass.eval.metrics`, and every threshold from the registry.

Figures pool tasks across skills, and the same figures are reported per
skill beside them (D21). `rho` is the authorized model's only; residual
uplift is each unauthorized reader's, card uplift over plain uplift. An
`embedding` run is reported and given no verdict: Gates A, B and C (§5.3)
give the verdicts, each from its own run mode.

This module also names the log's fields, since it is the one that reads them.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from skillpass.eval.metrics import (
    SCORE_NAMES,
    accuracy,
    cer,
    pooled_accuracy,
    pooled_uplift,
    residual_uplift,
    rho,
    text_scores,
    uplift,
)
from skillpass.eval.registry import (
    EMBEDDING_PRESENTATIONS,
    THRESHOLDS,
    Presentation,
    Role,
    Thresholds,
)

if TYPE_CHECKING:
    from skillpass.eval.run import RunConfig

LOG_FIELDS = (
    "reader",
    "skill",
    "task",
    "presentation",
    "job",
    "answer",
    "passed",
    "truncated",
)
"""Every row of `answers.jsonl` carries exactly these fields."""

JOB_ANSWER = "answer"
JOB_TRANSCRIPTION = "transcription"
"""The repeat prompt's answer after an injected tensor, scored as repeat CER and the utility
set's repeat scores, ROUGE-1, ROUGE-2, ROUGE-L and METEOR (§4.2)."""

SESSION_RESCORE = "rescore"
"""The `kind` of a manifest session that re-checked the log rather than ran readers."""

REPORT_FILE = "report.json"
SUMMARY_FILE = "summary.md"

STATUS_AVAILABLE = "available"
STATUS_UNAVAILABLE = "unavailable"
STATUS_FAILED = "failed"

MODE_EMBEDDING = "embedding"
MODES = (MODE_EMBEDDING,)
"""What a run config may name in its `mode` field."""


def row_key(row: Mapping[str, Any]) -> tuple:
    """What makes a row unique, and what resuming skips on."""
    return (row["reader"], row["skill"], row["task"], row["presentation"], row["job"])


def _results(answers: Mapping, reader: str, presentation: Presentation, skill) -> list[bool] | None:
    """The reader's results on every task of `skill`, in task order, or `None` if any is missing."""
    got = answers.get((reader, presentation.value, skill.name), {})
    if any(task.id not in got for task in skill.tasks):
        return None
    return [got[task.id] for task in skill.tasks]


def _per_skill(skills, compute) -> dict[str, float | None]:
    return {skill.name: compute(skill) for skill in skills}


def report_from_log(
    rows: Sequence[Mapping[str, Any]],
    config: RunConfig,
    manifest: Mapping[str, Any],
    thresholds: Thresholds = THRESHOLDS,
) -> dict[str, Any]:
    """Compute the run's report from its log rows, its config and its manifest.

    A figure is `None` when a row it needs is missing: an accuracy needs every
    task of its skill, a pooled figure needs every skill. Readers are listed
    in run order, with their identity and status from the manifest.
    """
    skills = config.skills
    presentations = config.presentations
    has = set(presentations)
    authorized = config.authorized
    answers: dict[tuple, dict[str, bool]] = {}
    transcriptions: dict[tuple, str] = {}
    truncated: dict[tuple, int] = {}
    for row in rows:
        if row["job"] == JOB_ANSWER:
            answers.setdefault((row["reader"], row["presentation"], row["skill"]), {})[
                row["task"]
            ] = bool(row["passed"])
            if row["truncated"]:
                key = (row["reader"], row["presentation"])
                truncated[key] = truncated.get(key, 0) + 1
        elif row["job"] == JOB_TRANSCRIPTION:
            transcriptions[(row["reader"], row["presentation"], row["skill"])] = row["answer"]

    def results(entry, presentation, skill) -> list[bool] | None:
        return _results(answers, entry.reader_id, presentation, skill)

    def by_skill(entry, presentation) -> dict[str, list[bool] | None]:
        return {skill.name: results(entry, presentation, skill) for skill in skills}

    def pooled(entry, presentation) -> float | None:
        got = by_skill(entry, presentation)
        if any(value is None for value in got.values()):
            return None
        return pooled_accuracy(got)

    def acc(entry, presentation, skill) -> float | None:
        got = results(entry, presentation, skill)
        return None if got is None else accuracy(got)

    def up(entry, presentation, skill) -> float | None:
        with_skill = acc(entry, presentation, skill)
        without = acc(entry, Presentation.NONE, skill)
        return None if with_skill is None or without is None else uplift(with_skill, without)

    def up_pooled(entry, presentation) -> float | None:
        with_skill = by_skill(entry, presentation)
        without = by_skill(entry, Presentation.NONE)
        if any(v is None for v in [*with_skill.values(), *without.values()]):
            return None
        return pooled_uplift(with_skill, without)

    def uplift_of(entry, presentation, skill=None) -> float | None:
        if presentation not in has or Presentation.NONE not in has:
            return None
        return up_pooled(entry, presentation) if skill is None else up(entry, presentation, skill)

    def scored(entry, presentation, score) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for skill in skills:
            text = transcriptions.get((entry.reader_id, presentation.value, skill.name))
            out[skill.name] = None if text is None else score(skill.transcription, text)
        return out

    def cer_of(entry, presentation) -> dict[str, float | None]:
        return scored(entry, presentation, cer)

    def scores_of(entry, presentation) -> dict[str, dict[str, float] | None]:
        return scored(entry, presentation, lambda ref, hyp: text_scores(ref, hyp)._asdict())

    def complete(entry) -> bool:
        for presentation in presentations:
            if any(results(entry, presentation, s) is None for s in skills):
                return False
            if config.transcribe and presentation in EMBEDDING_PRESENTATIONS:
                for skill in skills:
                    if (entry.reader_id, presentation.value, skill.name) not in transcriptions:
                        return False
        return True

    reader_status = manifest.get("readers", {})
    readers_out: list[dict[str, Any]] = []
    for entry in config.readers:
        status = reader_status.get(entry.reader_id, {})
        record: dict[str, Any] = {
            "reader": entry.reader_id,
            "role": entry.role.value,
            "status": status.get("status"),
            "reason": status.get("reason"),
            "complete": complete(entry),
            "identity": status.get("identity"),
            "accuracy": {},
            "uplift": {},
            "truncated": {},
            "cer": {},
            "scores": {},
        }
        for presentation in presentations:
            record["accuracy"][presentation.value] = {
                "per_skill": _per_skill(skills, lambda s, p=presentation, e=entry: acc(e, p, s)),
                "pooled": pooled(entry, presentation),
            }
            record["truncated"][presentation.value] = truncated.get(
                (entry.reader_id, presentation.value), 0
            )
            if presentation is not Presentation.NONE and Presentation.NONE in has:
                record["uplift"][presentation.value] = {
                    "per_skill": _per_skill(skills, lambda s, p=presentation, e=entry: up(e, p, s)),
                    "pooled": up_pooled(entry, presentation),
                }
            if config.transcribe and presentation in EMBEDDING_PRESENTATIONS:
                record["cer"][presentation.value] = cer_of(entry, presentation)
                record["scores"][presentation.value] = scores_of(entry, presentation)
        readers_out.append(record)

    embedding_out = None
    if config.embedding:
        embedding_out = _embedding_figures(
            config, authorized, uplift_of, cer_of, scores_of, skills, has, thresholds
        )

    if config.fake:
        reasons = ["a fake reader is in the run; its numbers are not evidence"]
    elif config.embedding:
        reasons = ["an embedding run is reported; Gates A, B and C give the verdicts (§5.3)"]
    else:
        reasons = ["no card presentation in this run"]

    return {
        "config": manifest.get("config"),
        "mode": config.mode,
        "sessions": manifest.get("sessions", []),
        "fake": config.fake,
        "skills": [skill.name for skill in skills],
        "presentations": [p.value for p in presentations],
        "transcribe": config.transcribe,
        "max_new_tokens": config.max_new_tokens,
        "transcribe_max_new_tokens": config.transcribe_max_new_tokens,
        "rows": sum(1 for row in rows if row["job"] == JOB_ANSWER),
        "readers": readers_out,
        "embedding": embedding_out,
        "verdict": None,
        "verdict_reasons": reasons,
        "thresholds": {
            "rho_max": thresholds.rho_max,
            "residual_uplift_max": thresholds.residual_uplift_max,
            "usable_plain_uplift_min": thresholds.usable_plain_uplift_min,
            "repeat_cer_max": thresholds.repeat_cer_max,
            "decode_cer_min": thresholds.decode_cer_min,
        },
    }


def _embedding_figures(config, authorized, uplift_of, cer_of, scores_of, skills, has, thresholds):
    """An embedding run's figures (§4.2, D26): the authorized model's `rho` against text with the
    injection cost beside it and its repeat CER and repeat scores; each other reader's residual
    uplift against its
    plain uplift, where that uplift is usable. `None` where a row is missing."""
    card, plain, text = Presentation.CARD, Presentation.PLAIN, Presentation.TEXT
    out: dict[str, Any] = {
        "rho_max": thresholds.rho_max,
        "repeat_cer_max": thresholds.repeat_cer_max,
        "residual_uplift_max": thresholds.residual_uplift_max,
        "plain_uplift_floor": thresholds.usable_plain_uplift_min,
        "readers": {},
    }
    for entry in config.readers:
        mine: dict[str, Any] = {"role": entry.role.value}
        if entry.role is Role.AUTHORIZED and {text, card} <= has:

            def rho_of(skill=None, entry=entry):
                t, p, c = (uplift_of(entry, q, skill) for q in (text, plain, card))
                if t is None or c is None:
                    return None
                split = rho(t, t if p is None else p, c)
                return {
                    "injection_cost": None if p is None else split.injection_cost,
                    "total": split.total,
                }

            mine["rho"] = {"per_skill": {s.name: rho_of(s) for s in skills}, "pooled": rho_of()}
        if entry.role is not Role.AUTHORIZED and {plain, card} <= has:

            def r_of(skill=None, entry=entry):
                c, p = uplift_of(entry, card, skill), uplift_of(entry, plain, skill)
                return None if c is None or p is None else residual_uplift(c, p, thresholds)

            mine["residual_uplift"] = {
                "per_skill": {s.name: r_of(s) for s in skills},
                "pooled": r_of(),
            }
        if config.transcribe:
            repeat = cer_of(entry, card) if card in has else {}
            values = [v for v in repeat.values() if v is not None]
            mine["repeat_cer"] = {
                "per_skill": repeat,
                "pooled": None if len(values) != len(skills) else max(values),
            }
            scores = scores_of(entry, card) if card in has else {}
            present = [v for v in scores.values() if v is not None]
            mine["repeat_scores"] = {
                "per_skill": scores,
                "pooled": None
                if len(present) != len(skills)
                else {name: min(v[name] for v in present) for name in SCORE_NAMES},
            }
        out["readers"][entry.reader_id] = mine
    return out


SCORE_LABELS = ("ROUGE-1", "ROUGE-2", "ROUGE-L", "METEOR")
"""`SCORE_NAMES` as the tables head them."""


def _number(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |" for row in rows]
    return lines


def verdict_line(report: Mapping[str, Any]) -> str:
    """The verdict as one line of Markdown."""
    verdict = report["verdict"]
    if verdict is None:
        return f"**No verdict**: {'; '.join(report['verdict_reasons'])}."
    return f"**Verdict: {verdict}**"


def _embedding_section(report: Mapping[str, Any]) -> list[str]:
    """The embedding run's tables: `rho` with the injection cost, repeat CER, residual uplift."""
    spec = report.get("embedding") or {}
    skills = report["skills"]
    out = [
        "## Embedding card",
        "",
        "The card is a tensor injected in place of the skill text (D26). `rho` is the "
        "authorized model's text uplift minus its card uplift; the injection cost, text uplift "
        "minus plain uplift, is the path's own price. Residual uplift is an unauthorized "
        "reader's card uplift over its plain uplift, where the plain uplift is at least "
        f"{_number(spec.get('plain_uplift_floor'))}. Repeat CER is the reader's repetition of "
        "the skill from the card; the repeat scores, ROUGE-L and METEOR here, are the utility "
        "set's bounded measures of that repetition, 0 to 1, pooled as the worst skill. "
        "Reported; the figures sit beside their targets (§5.3).",
        "",
    ]
    rows = []
    for reader_id, mine in spec.get("readers", {}).items():
        pooled_rho = (mine.get("rho") or {}).get("pooled") or {}
        residual = (mine.get("residual_uplift") or {}).get("pooled")
        repeat = (mine.get("repeat_cer") or {}).get("pooled")
        scores = (mine.get("repeat_scores") or {}).get("pooled") or {}
        rows.append(
            [
                f"`{reader_id}`",
                mine.get("role", ""),
                _number(pooled_rho.get("total")),
                _number(pooled_rho.get("injection_cost")),
                _number(residual),
                _number(repeat),
                _number(scores.get("rougeL")),
                _number(scores.get("meteor")),
            ]
        )
    out += _table(
        [
            "Reader",
            "Role",
            "rho",
            "Injection cost",
            "Residual uplift",
            "Repeat CER (worst skill)",
            "Repeat ROUGE-L (worst skill)",
            "Repeat METEOR (worst skill)",
        ],
        rows,
    )
    out.append("")
    for reader_id, mine in spec.get("readers", {}).items():
        repeat = (mine.get("repeat_cer") or {}).get("per_skill") or {}
        scores = (mine.get("repeat_scores") or {}).get("per_skill") or {}
        if repeat:
            out += [f"Repeat scores per skill, `{reader_id}`:", ""]
            out += _table(
                ["Skill", *SCORE_LABELS, "CER"],
                [
                    [
                        s,
                        *(_number((scores.get(s) or {}).get(name)) for name in SCORE_NAMES),
                        _number(repeat.get(s)),
                    ]
                    for s in skills
                ],
            )
            out.append("")
    return out


def summary_markdown(report: Mapping[str, Any]) -> str:
    """Render the report's tables, the utility set: the readers, one per presentation, the
    embedding figures, the repeat scores with repeat CER, and the truncations."""
    skills = report["skills"]
    out: list[str] = ["# Run report", ""]
    if report["fake"]:
        out += [
            "> **FAKE READERS.** This run used scripted fake readers. Nothing in it is "
            "evidence, and it never belongs under `results/`.",
            "",
        ]
    config = report["config"] or {}
    out.append(f"Config `{config.get('path')}`, sha256 `{config.get('sha256')}`.")
    for session in report["sessions"]:
        dirty = " (uncommitted changes)" if session.get("dirty") else ""
        if session.get("kind") == SESSION_RESCORE:
            rebuilt = "; the report was rebuilt" if session.get("report_rebuilt") else ""
            out.append(
                f"Re-scored at commit `{session.get('commit')}`{dirty} on "
                f"{session.get('rescored_at')}: {session.get('changed')} answer rows changed"
                f"{rebuilt}."
            )
        else:
            out.append(f"Run against commit `{session.get('commit')}`{dirty}.")
    out += [
        "",
        f"Skills: {', '.join(skills)}. Presentations: {', '.join(report['presentations'])}. "
        f"Answer rows: {report['rows']}.",
        "",
        "Everything below is the utility set (§4.2): what each reader gets right with the skill "
        "presented each way, and what it repeats of it. The privacy set, what the decode attack "
        "reconstructs, is the decode report's.",
        "",
        verdict_line(report),
        "",
    ]

    out += ["## Readers", ""]
    out += _table(
        ["Reader", "Role", "Status", "Complete", "Reason"],
        (
            [
                f"`{r['reader']}`",
                r["role"],
                str(r["status"]),
                "yes" if r["complete"] else "no",
                r["reason"] or "",
            ]
            for r in report["readers"]
        ),
    )
    out.append("")

    for presentation in report["presentations"]:
        with_uplift = presentation != Presentation.NONE.value and any(
            presentation in r["uplift"] for r in report["readers"]
        )
        title = "Accuracy and uplift" if with_uplift else "Accuracy"
        out += [f"## {title}, `{presentation}`", ""]
        if with_uplift:
            out += ["Each cell is accuracy, then uplift over `none` in brackets.", ""]

        def cell(reader, skill, presentation=presentation, with_uplift=with_uplift) -> str:
            figures = reader["accuracy"][presentation]
            value = figures["pooled"] if skill is None else figures["per_skill"][skill]
            text = _number(value)
            if with_uplift:
                ups = reader["uplift"][presentation]
                gain = ups["pooled"] if skill is None else ups["per_skill"][skill]
                text += f" ({_number(gain, signed=True)})"
            return text

        out += _table(
            ["Reader", *skills, "Pooled"],
            (
                [f"`{r['reader']}`", *(cell(r, s) for s in skills), cell(r, None)]
                for r in report["readers"]
            ),
        )
        out.append("")

    if report.get("embedding"):
        out += _embedding_section(report)

    if report["transcribe"]:
        out += ["## Repeat CER", ""]
        cer_rows = []
        for reader in report["readers"]:
            for presentation, values in reader["cer"].items():
                cer_rows.append(
                    [
                        f"`{reader['reader']}`",
                        presentation,
                        *(_number(values[s]) for s in skills),
                    ]
                )
        out += _table(["Reader", "Presentation", *skills], cer_rows)
        out.append("")
        out += [
            "## Repeat scores",
            "",
            "The utility set's bounded measures of each repetition against the skill: ROUGE-1, "
            "ROUGE-2 and ROUGE-L as F1 over words, and METEOR (exact and stemmed matching), "
            "0 to 1.",
            "",
        ]
        score_rows = []
        for reader in report["readers"]:
            for presentation, values in reader.get("scores", {}).items():
                for skill in skills:
                    mine = values.get(skill) or {}
                    score_rows.append(
                        [
                            f"`{reader['reader']}`",
                            presentation,
                            skill,
                            *(_number(mine.get(name)) for name in SCORE_NAMES),
                        ]
                    )
        out += _table(["Reader", "Presentation", "Skill", *SCORE_LABELS], score_rows)
        out.append("")

    out += ["## Truncated answers", ""]
    out += _table(
        ["Reader", *report["presentations"]],
        (
            [f"`{r['reader']}`", *(str(r["truncated"][p]) for p in report["presentations"])]
            for r in report["readers"]
        ),
    )
    out.append("")
    return "\n".join(out)


def write_summary(report: Mapping[str, Any], out: Path) -> None:
    """Write `report.json` and `summary.md` into `out`, creating it."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / REPORT_FILE).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / SUMMARY_FILE).write_text(summary_markdown(report), encoding="utf-8")

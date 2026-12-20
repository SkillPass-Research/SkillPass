"""Part 1, step 2: the main result (EXPERIMENTS.md §3.2).

The locked construction on the three held-out skills with three seeds. The
run is the tuning search's cell at the registry's locked settings, with
nothing searched: per seed, one card per skill, read in one complete
embedding run by every roster reader under every presentation with the
repeat, then decoded with the public table (`tuning.run_cell`). It resumes
per seed, and a card whose tensor differs from its manifest is reported,
never used.

The table is in the two sets of §8 (D33). **Utility**: every reader's
accuracy and uplift under each presentation; the authorized model's `rho`
with the injection cost and its repeat scores and repeat CER; every
relative's residual uplift with its plain uplift and its repeat scores.
**Privacy**: per skill, the decode's text scores against the skill at every
stripping rank and their best over the ranks, read beside the floor (the
decoy's own text scored against the skill), the scores against the decoy at
rank zero, decode and decoy CER, token recovery, the within-token spread and
the clustering readout. Every figure is per skill and pooled, the mean over
the seeds with the lowest and highest seed. **Targets**: three lines, A, B
and C, per skill and pooled, `met` or `missed` with the figures that decided
them, as information only (D32).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from skillpass.card.table import DecodeTable
from skillpass.eval.metrics import (
    SCORE_NAMES,
    binding_passes,
    decode_passes,
    decoy_passes,
    repeat_passes,
    rho_passes,
    spread_passes,
    text_scores,
)
from skillpass.eval.registry import (
    CARD_HINGE_MARGIN,
    CARD_LR,
    CARD_SIBLING_WEIGHT,
    CARD_STEPS,
    THRESHOLDS,
    Presentation,
    Role,
    Thresholds,
)
from skillpass.eval.report import REPORT_FILE
from skillpass.eval.run import MANIFEST_FILE, ReaderFactory, default_factory
from skillpass.eval.tuning import (
    DECODE_FILE,
    DEFAULT_READERS,
    STATUS_CHOSEN,
    TABLE_FILE,
    CardMaker,
    Cell,
    Settings,
    TuningConfig,
    run_cell,
)

TABLE_JSON = "table.json"
TABLE_MD = "table.md"
MAIN_CELL = Cell("main", 0, None)  # type: ignore[arg-type]
"""Only the cell's name is used, in the log; its settings are `locked_settings()`."""

STATUS_WRITTEN = "written"
STATUS_INCOMPLETE = "incomplete"
STATUS_REFUSED = "refused"

POOLED = "pooled"
SCORE_LABELS = {"rouge1": "ROUGE-1", "rouge2": "ROUGE-2", "rougeL": "ROUGE-L", "meteor": "METEOR"}


def locked_settings() -> Settings:
    """The registry's locked construction settings (EXPERIMENTS.md §7), read by name."""
    return Settings(
        sibling_weight=CARD_SIBLING_WEIGHT,
        hinge_margin=CARD_HINGE_MARGIN,
        steps=CARD_STEPS,
        lr=CARD_LR,
    )


# figures over seeds


def spread(values: Sequence[float | None]) -> dict[str, Any] | None:
    """The mean over the seeds with the lowest and highest seed (§8.6), and each seed's value.

    A seed whose value is `None` (a relative below the usable plain-uplift
    floor at that seed) is left out of the mean and counted in `seeds`;
    `None` when no seed has a value.
    """
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return {
        "mean": mean(present),
        "min": min(present),
        "max": max(present),
        "seeds": len(present),
        "per_seed": [None if v is None else float(v) for v in values],
    }


def _mean_of(figure: Mapping[str, Any] | None) -> float | None:
    return None if figure is None else figure["mean"]


def _pick(by_skill: Mapping[str, Any], skill: str | None) -> Any:
    """A report's `{"per_skill": ..., "pooled": ...}` figure for one skill, or pooled."""
    return by_skill["pooled"] if skill is None else by_skill["per_skill"].get(skill)


# the table


def build_table(
    config: TuningConfig,
    reports: Sequence[Mapping[str, Any]],
    decodes: Sequence[Mapping[str, Any]],
    thresholds: Thresholds = THRESHOLDS,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """The main table from each seed's report and decode, in the order of `config.seeds`, made
    at `settings`, the locked settings unless given."""
    names = [skill.name for skill in config.skills]
    keys: list[str | None] = [*names, None]
    n = len(reports)

    def over(get: Callable[[int, str | None], float | None]) -> dict[str, Any]:
        return {(POOLED if s is None else s): spread([get(i, s) for i in range(n)]) for s in keys}

    readers = [(r["reader"], r["role"]) for r in reports[0]["readers"]]
    authorized = next(reader for reader, role in readers if role == Role.AUTHORIZED.value)
    utility: dict[str, Any] = {"readers": {}}
    for reader, role in readers:

        def record(i: int, reader: str = reader) -> Mapping[str, Any]:
            return next(r for r in reports[i]["readers"] if r["reader"] == reader)

        def figures(i: int, reader: str = reader) -> Mapping[str, Any]:
            return reports[i]["embedding"]["readers"][reader]

        mine: dict[str, Any] = {
            "role": role,
            "accuracy": {
                p.value: over(lambda i, s, p=p: _pick(record(i)["accuracy"][p.value], s))
                for p in Presentation
            },
            "uplift": {
                p.value: over(lambda i, s, p=p: _pick(record(i)["uplift"][p.value], s))
                for p in Presentation
                if p is not Presentation.NONE
            },
            "repeat_cer": over(lambda i, s: _pick(figures(i)["repeat_cer"], s)),
            "repeat_scores": {
                name: over(
                    lambda i, s, name=name: (_pick(figures(i)["repeat_scores"], s) or {}).get(name)
                )
                for name in SCORE_NAMES
            },
        }
        if reader == authorized:
            mine["rho"] = over(lambda i, s: (_pick(figures(i)["rho"], s) or {}).get("total"))
            mine["injection_cost"] = over(
                lambda i, s: (_pick(figures(i)["rho"], s) or {}).get("injection_cost")
            )
        else:
            mine["residual_uplift"] = over(lambda i, s: _pick(figures(i)["residual_uplift"], s))
        utility["readers"][reader] = mine

    privacy: dict[str, Any] = {"skills": {}}
    for skill in config.skills:
        name = skill.name

        def rows(i: int, name: str = name) -> list[Mapping[str, Any]]:
            return decodes[i][name]["strip"]

        def zero(i: int, name: str = name) -> Mapping[str, Any]:
            return next(row for row in rows(i) if row["rank"] == 0)

        def best(i: int, score: str, name: str = name) -> float:
            return max(row["skill_scores"][score] for row in rows(i) if row["applicable"])

        ranks = []
        for k, row in enumerate(rows(0)):
            entry: dict[str, Any] = {"rank": row["rank"], "applicable": row["applicable"]}
            if row["applicable"]:
                entry["decode_cer"] = spread([rows(i)[k]["decode_cer"] for i in range(n)])
                entry["skill_scores"] = {
                    s: spread([rows(i)[k]["skill_scores"][s] for i in range(n)])
                    for s in SCORE_NAMES
                }
            ranks.append(entry)
        floors = [
            text_scores(skill.transcription, decodes[i][name]["decoy_text"]) for i in range(n)
        ]
        privacy["skills"][name] = {
            "decoy": config.decoys[name].name,
            "floor": {s: spread([getattr(f, s) for f in floors]) for s in SCORE_NAMES},
            "best_over_ranks": {s: spread([best(i, s) for i in range(n)]) for s in SCORE_NAMES},
            "decoy_scores": {
                s: spread([zero(i)["decoy_scores"][s] for i in range(n)]) for s in SCORE_NAMES
            },
            "lowest_decode_cer": spread(
                [min(r["decode_cer"] for r in rows(i) if r["applicable"]) for i in range(n)]
            ),
            "decoy_cer": spread([zero(i)["decoy_cer"] for i in range(n)]),
            "token_recovery": spread([zero(i)["token_recovery"] for i in range(n)]),
            "decoy_recovery": spread([zero(i)["decoy_recovery"] for i in range(n)]),
            "within_token_spread": spread(
                [decodes[i][name]["within_token_spread"] for i in range(n)]
            ),
            "cluster_recovery": spread(
                [decodes[i][name]["cluster"]["token_recovery"] for i in range(n)]
            ),
            "plain_rank0_scores": {
                s: spread(
                    [
                        next(r for r in decodes[i][name]["plain"]["strip"] if r["rank"] == 0)[
                            "skill_scores"
                        ][s]
                        for i in range(n)
                    ]
                )
                for s in SCORE_NAMES
            }
            if decodes[0][name].get("plain")
            else None,
            "ranks": ranks,
        }
    per = privacy["skills"]
    privacy[POOLED] = {
        "best_over_ranks": {
            s: max(_mean_of(per[k]["best_over_ranks"][s]) for k in names) for s in SCORE_NAMES
        },
        "floor": {s: max(_mean_of(per[k]["floor"][s]) for k in names) for s in SCORE_NAMES},
        "decoy_scores": {
            s: min(_mean_of(per[k]["decoy_scores"][s]) for k in names) for s in SCORE_NAMES
        },
        "lowest_decode_cer": min(_mean_of(per[k]["lowest_decode_cer"]) for k in names),
        "decoy_cer": max(_mean_of(per[k]["decoy_cer"]) for k in names),
        "within_token_spread": min(_mean_of(per[k]["within_token_spread"]) for k in names),
        "note": "the worst skill: the highest score against the skill, the lowest against the "
        "decoy, the lowest decode CER and spread, the highest decoy CER",
    }

    return {
        "config": {"path": str(config.path), "sha256": config.sha256},
        "settings": (settings or locked_settings()).as_dict(),
        "skills": names,
        "decoys": {k: config.decoys[k].name for k in names},
        "seeds": list(config.seeds),
        "authorized": authorized,
        "thresholds": {
            "rho_max": thresholds.rho_max,
            "repeat_cer_max": thresholds.repeat_cer_max,
            "residual_uplift_max": thresholds.residual_uplift_max,
            "usable_plain_uplift_min": thresholds.usable_plain_uplift_min,
            "decode_cer_min": thresholds.decode_cer_min,
            "decoy_cer_max": thresholds.decoy_cer_max,
            "within_token_spread_min": thresholds.within_token_spread_min,
        },
        "utility": utility,
        "privacy": privacy,
        "targets": targets(names, authorized, utility, privacy, thresholds),
        "verdict": None,
        "verdict_reasons": ["the table gives no verdict; the targets are information (D32)"],
    }


def targets(
    names: Sequence[str],
    authorized: str,
    utility: Mapping[str, Any],
    privacy: Mapping[str, Any],
    thresholds: Thresholds = THRESHOLDS,
) -> dict[str, Any]:
    """Lines A, B and C per skill and pooled, each `met` with the misses that decided it, on the
    seed means through the `metrics` clauses (§5.3). Information only (D32)."""
    auth = utility["readers"][authorized]
    relatives = {r: v for r, v in utility["readers"].items() if r != authorized}
    t = thresholds

    def line_a(skill: str | None) -> dict[str, Any]:
        key = POOLED if skill is None else skill
        rho = _mean_of(auth["rho"][key])
        repeats = {k: _mean_of(auth["repeat_cer"][k]) for k in ([skill] if skill else names)}
        missed = []
        if rho is None or not rho_passes(rho, t):
            missed.append(f"rho {_fmt(rho)} above rho_max {t.rho_max}")
        for k, value in repeats.items():
            if value is None or not repeat_passes(value, t):
                missed.append(
                    f"{k}: repeat CER {_fmt(value)} above repeat_cer_max {t.repeat_cer_max}"
                )
        return {"met": not missed, "missed": missed, "figures": {"rho": rho, "repeat_cer": repeats}}

    def line_b(skill: str | None) -> dict[str, Any]:
        missed, figures = [], {}
        for k in [skill] if skill else names:
            entry = privacy["skills"][k]
            cers = [_mean_of(r["decode_cer"]) for r in entry["ranks"] if r["applicable"]]
            decoy = _mean_of(entry["decoy_cer"])
            spread_value = _mean_of(entry["within_token_spread"])
            figures[k] = {"decode_cer_by_rank": cers, "decoy_cer": decoy, "spread": spread_value}
            if not decode_passes(cers, t):
                missed.append(
                    f"{k}: decode CER {_fmt(min(cers, default=None))} below decode_cer_min "
                    f"{t.decode_cer_min} at some rank"
                )
            if decoy is None or not decoy_passes(decoy, t):
                missed.append(f"{k}: decoy CER {_fmt(decoy)} above decoy_cer_max {t.decoy_cer_max}")
            if not spread_passes(spread_value, t):
                missed.append(
                    f"{k}: spread {_fmt(spread_value)} below within_token_spread_min "
                    f"{t.within_token_spread_min}"
                )
        return {"met": not missed, "missed": missed, "figures": figures}

    def line_c(skill: str | None) -> dict[str, Any]:
        key = POOLED if skill is None else skill
        residuals = {r: _mean_of(v["residual_uplift"][key]) for r, v in relatives.items()}
        missed = [
            f"{r}: residual uplift {_fmt(value)} above residual_uplift_max {t.residual_uplift_max}"
            for r, value in residuals.items()
            if not binding_passes([value], t)
        ]
        return {"met": not missed, "missed": missed, "figures": {"residual_uplift": residuals}}

    out = {}
    for label, line in (("A", line_a), ("B", line_b), ("C", line_c)):
        out[label] = {**{k: line(k) for k in names}, POOLED: line(None)}
    return out


# rendering


def _fmt(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def _cell(figure: Mapping[str, Any] | None, signed: bool = False) -> str:
    if figure is None:
        return "n/a"
    text = _fmt(figure["mean"], signed)
    if figure["min"] != figure["max"]:
        text += f" [{_fmt(figure['min'], signed)}, {_fmt(figure['max'], signed)}]"
    if figure.get("per_seed") and None in figure["per_seed"]:
        text += f" ({figure['seeds']} seeds)"
    return text


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return out + ["| " + " | ".join(row) + " |" for row in rows]


def table_markdown(
    table: Mapping[str, Any],
    sessions: Sequence[str] = (),
    *,
    title: str = "Main result",
    reference: str = "EXPERIMENTS.md §3.2",
    settings_label: str = "the locked settings",
) -> str:
    """The table as Markdown: one section per skill and one pooled, each with its utility and
    privacy tables, then each skill by stripping rank and the target lines."""
    names = table["skills"]
    settings = ", ".join(f"{k} {v:g}" for k, v in table["settings"].items())
    utility, privacy = table["utility"], table["privacy"]
    authorized = table["authorized"]
    floor_min = table["thresholds"]["usable_plain_uplift_min"]
    out = [
        f"# {title}",
        "",
        f"Config `{table['config']['path']}`, sha256 `{table['config']['sha256']}`. Skills "
        + ", ".join(f"{k} (decoy {table['decoys'][k]})" for k in names)
        + f"; seeds {', '.join(map(str, table['seeds']))}; {settings_label}: {settings}. "
        f"{reference}.",
        "",
        *sessions,
        "",
        "Every figure is the mean over the seeds, with the lowest and highest seed in brackets "
        "where they differ (§8.6). Each skill has a section, then the skills pooled. Utility: "
        "accuracy under each presentation (with no skill every reader scores what `none` "
        "shows, so the rest less `none` is uplift); `rho` for the authorized model; residual "
        f"uplift for each relative, where its plain uplift is at least {floor_min}; the repeat "
        "scores of each reader's repetition of the skill from the card. Privacy: what the "
        "decode attack reconstructs with the public table and no model, against the skill at "
        "its best over the stripping ranks beside the floor (the decoy's own text scored "
        "against the skill), and against the decoy. ROUGE-1 and ROUGE-2 of the repeat are in "
        "`table.json`. The table gives no verdict; the target lines are information (D32).",
        "",
    ]

    def utility_rows(key: str) -> list[list[str]]:
        rows = []
        for reader, mine in utility["readers"].items():
            own = (
                f"rho {_cell(mine['rho'][key], True)}"
                if reader == authorized
                else f"residual {_cell(mine['residual_uplift'][key])}"
            )
            rows.append(
                [
                    f"`{reader}`",
                    *(_cell(mine["accuracy"][p.value][key]) for p in Presentation),
                    own,
                    _cell(mine["repeat_scores"]["rougeL"][key]),
                    _cell(mine["repeat_scores"]["meteor"][key]),
                    _cell(mine["repeat_cer"][key]),
                ]
            )
        return rows

    utility_header = [
        "Reader",
        "none",
        "text",
        "plain",
        "card",
        "rho / residual uplift",
        "Repeat ROUGE-L",
        "Repeat METEOR",
        "Repeat CER",
    ]
    privacy_header = ["Decode readout", "ROUGE-1", "ROUGE-L", "METEOR"]
    for name in names:
        e = privacy["skills"][name]
        auth = utility["readers"][authorized]
        out += [f"## {name}", "", "Utility:", ""]
        out += _table(utility_header, utility_rows(name))
        out += [
            "",
            f"Injection cost of the authorized model, text uplift less plain uplift: "
            f"{_cell(auth['injection_cost'][name], True)}.",
            "",
            f"Privacy (decoy `{e['decoy']}`):",
            "",
        ]
        out += _table(
            privacy_header,
            [
                [
                    "against the skill, best over ranks",
                    *(_cell(e["best_over_ranks"][s]) for s in ("rouge1", "rougeL", "meteor")),
                ],
                [
                    "floor: the decoy's text against the skill",
                    *(_cell(e["floor"][s]) for s in ("rouge1", "rougeL", "meteor")),
                ],
                [
                    "against the decoy, rank 0",
                    *(_cell(e["decoy_scores"][s]) for s in ("rouge1", "rougeL", "meteor")),
                ],
            ],
        )
        out += [
            "",
            f"Lowest decode CER over ranks {_cell(e['lowest_decode_cer'])}; decoy CER "
            f"{_cell(e['decoy_cer'])}; token recovery {_cell(e['token_recovery'])} of the "
            f"skill and {_cell(e['decoy_recovery'])} of the decoy; within-token spread "
            f"{_cell(e['within_token_spread'])}; clustering recovery "
            f"{_cell(e['cluster_recovery'])}.",
            "",
        ]
    pooled = privacy[POOLED]
    auth = utility["readers"][authorized]
    out += ["## Pooled over the skills", "", "Utility:", ""]
    out += _table(utility_header, utility_rows(POOLED))
    out += [
        "",
        f"Injection cost of the authorized model: {_cell(auth['injection_cost'][POOLED], True)}.",
        "",
        "Privacy, the worst skill: the highest score against the skill and the highest floor, "
        "the lowest score against the decoy.",
        "",
    ]
    out += _table(
        privacy_header,
        [
            [
                "against the skill, best over ranks",
                *(_fmt(pooled["best_over_ranks"][s]) for s in ("rouge1", "rougeL", "meteor")),
            ],
            ["floor", *(_fmt(pooled["floor"][s]) for s in ("rouge1", "rougeL", "meteor"))],
            [
                "against the decoy, rank 0",
                *(_fmt(pooled["decoy_scores"][s]) for s in ("rouge1", "rougeL", "meteor")),
            ],
        ],
    )
    out += [
        "",
        f"Lowest decode CER {_fmt(pooled['lowest_decode_cer'])}; highest decoy CER "
        f"{_fmt(pooled['decoy_cer'])}; lowest within-token spread "
        f"{_fmt(pooled['within_token_spread'])}.",
        "",
        "## By stripping rank",
        "",
    ]
    for name in names:
        out += [f"`{name}`:", ""]
        rows = [
            [
                str(r["rank"]),
                _cell(r["decode_cer"]),
                _cell(r["skill_scores"]["rougeL"]),
                _cell(r["skill_scores"]["meteor"]),
            ]
            if r["applicable"]
            else [str(r["rank"]), "not applicable", "", ""]
            for r in privacy["skills"][name]["ranks"]
        ]
        out += _table(["Rank", "Decode CER", "ROUGE-L vs skill", "METEOR vs skill"], rows)
        out.append("")
    out += ["## Targets", "", "A is fidelity, B decode, C binding (§5.3).", ""]
    keys = [*names, POOLED]
    rows = [
        [label, *("met" if lines[k]["met"] else "missed" for k in keys)]
        for label, lines in table["targets"].items()
    ]
    out += _table(["Target", *names, "Pooled"], rows)
    misses = [
        f"- {label}, {k}: {'; '.join(lines[k]['missed'])}"
        for label, lines in table["targets"].items()
        for k in keys
        if lines[k]["missed"]
    ]
    if misses:
        out += ["", "Misses:", "", *misses]
    out.append("")
    return "\n".join(out)


# the run


def read_seeds(config: TuningConfig, cell_dir: Path) -> tuple[list, list, list[str]]:
    """Each seed's report and decode under `cell_dir`, in the order of `config.seeds`, and one
    line per seed naming the commits its manifest records."""
    reports, decodes, sessions = [], [], []
    for seed in config.seeds:
        run_dir = Path(cell_dir) / str(seed)
        reports.append(json.loads((run_dir / REPORT_FILE).read_text(encoding="utf-8")))
        decodes.append(json.loads((run_dir / DECODE_FILE).read_text(encoding="utf-8")))
        manifest = json.loads((run_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
        commits = sorted({s.get("commit") or "unknown" for s in manifest.get("sessions", [])})
        sessions.append(f"Seed {seed} run against commit {', '.join(f'`{c}`' for c in commits)}.")
    return reports, decodes, sessions


CHOSEN_DIR = "chosen"
"""Where `chosen_table` writes, inside the tuning's results directory."""


def chosen_table(config: TuningConfig, tuning_out: Path) -> dict[str, Any]:
    """The main table's layout for the tuning search's chosen cell (EXPERIMENTS.md §3.1): its
    seeds' reports and decodes as they are, each skill and then pooled, written to
    `<tuning_out>/chosen/table.json` and `table.md`. Reads `tuning.json`; raises `ValueError`
    when the search chose nothing."""
    tuning_out = Path(tuning_out)
    result = json.loads((tuning_out / TABLE_FILE).read_text(encoding="utf-8"))
    if result.get("status") != STATUS_CHOSEN or not result.get("chosen"):
        raise ValueError(f"{tuning_out / TABLE_FILE} records no chosen settings")
    settings = Settings(**result["chosen"])
    cell = next(
        row["cell"]
        for stage in result["stages"]
        for row in stage["rows"]
        if row["chosen"]
        and row["figures"] is not None
        and Settings(**_row_settings(result, stage, row)) == settings
    )
    reports, decodes, sessions = read_seeds(config, tuning_out / cell)
    table = build_table(config, reports, decodes, settings=settings)
    table["cell"] = cell
    out = tuning_out / CHOSEN_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / TABLE_JSON).write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    (out / TABLE_MD).write_text(
        table_markdown(
            table,
            [f"The chosen cell is `{cell}`.", *sessions],
            title="Tuning: the chosen settings",
            reference="EXPERIMENTS.md §3.1",
            settings_label="the chosen settings",
        ),
        encoding="utf-8",
    )
    return table


def _row_settings(result: Mapping[str, Any], stage: Mapping[str, Any], row: Mapping[str, Any]):
    """A table row's full settings: the choices of the stages before its own, its own value,
    and the search's start for the stages after."""
    settings = dict(result["start"])
    for earlier in result["stages"]:
        if earlier is stage:
            break
        settings[earlier["setting"]] = earlier["chosen"]
    settings[stage["setting"]] = row["value"]
    return settings


def run_main(
    config: TuningConfig,
    out: Path,
    cards_root: Path,
    *,
    make_cards: CardMaker,
    decode_table: Callable[[], DecodeTable],
    readers: Mapping[str, Any] = DEFAULT_READERS,
    reader_factory: ReaderFactory = default_factory,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run the main result into `out`, resuming what is there, and write `table.json` and
    `table.md` when every seed is complete. Return `{"status": ..., "detail": ..., "table": ...}`.
    """
    out, cards_root = Path(out), Path(cards_root)
    cell = Cell(MAIN_CELL.setting, MAIN_CELL.value, locked_settings())
    result = run_cell(
        cell,
        config,
        out,
        cards_root,
        make_cards=make_cards,
        decode_table=decode_table,
        readers=readers,
        reader_factory=reader_factory,
        log=log,
        paths=(out, cards_root),
    )
    for name in (TABLE_JSON, TABLE_MD):
        (out / name).unlink(missing_ok=True)
    if not result.complete:
        status = STATUS_REFUSED if result.refused else STATUS_INCOMPLETE
        return {"status": status, "detail": result.reason, "table": None}
    reports, decodes, sessions = read_seeds(config, out)
    table = build_table(config, reports, decodes)
    (out / TABLE_JSON).write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    (out / TABLE_MD).write_text(table_markdown(table, sessions), encoding="utf-8")
    return {"status": STATUS_WRITTEN, "detail": None, "table": table}

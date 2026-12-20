"""Part 2's table on SOP-Bench, in part 1's layout: one section per domain, then pooled.

Per domain, utility: every reader's success under `none`, `text`, `plain` and `card` (the card
as the mean over the seeds with the lowest and highest seed), the authorized model's `rho` and
injection cost, each relative's residual uplift against its own plain uplift (where that uplift
reaches the registry's floor), the repeat scores, and the agent's diagnostics (episodes with no
final answer, tool calls). Privacy: the decode's text scores against the procedure at their
best over the stripping ranks, beside the floor, and against the decoy. The target lines, A, B
and C, through the `metrics` clauses, as information (D32).

A domain where the procedure as text does not lift the authorized model by the registry's
usable floor is marked: it measures nothing about the card (§4.1), and the main pool leaves it
out. A second pool over every domain is given beside it.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from skillpass.eval.main_result import _cell, _fmt, _table, spread
from skillpass.eval.metrics import (
    SCORE_NAMES,
    binding_passes,
    cer,
    constant_answer,
    decode_passes,
    decoy_passes,
    repeat_passes,
    residual_uplift,
    rho,
    rho_passes,
    spread_passes,
    text_scores,
    uplift,
)
from skillpass.eval.registry import THRESHOLDS, Presentation, Role, Thresholds
from skillpass.sopbench.domain import answer_key

REPORT_FILE = "report.json"
TABLE_FILE = "table.md"
POOLED, POOLED_ALL = "pooled", "pooled, every domain"


def _mean(values: Sequence[bool]) -> float | None:
    return None if not values else sum(values) / len(values)


def build_report(config, out: Path, thresholds: Thresholds = THRESHOLDS) -> dict[str, Any]:
    """Every figure from `answers.jsonl`, the decodes and the manifest in `out`."""
    from skillpass.sopbench.runner import (
        JOB_ANSWER,
        JOB_REPEAT,
        SopBenchError,
        log_key,
        read_log,
        read_manifest,
    )

    out = Path(out)
    manifest = read_manifest(out)
    rows = read_log(out)
    seen: set[tuple] = set()
    for r in rows:
        if log_key(r) in seen:
            raise SopBenchError(
                f"{out}/answers.jsonl holds {log_key(r)} twice; it would count twice"
            )
        seen.add(log_key(r))
    seeds = list(config.seeds)
    readers = [(e.reader_id, e.role) for e in config.readers]
    authorized = next(r for r, role in readers if role is Role.AUTHORIZED)

    # passed[reader][domain][(presentation, seed)] -> list of bool, in task order
    passed: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    diag: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0, 0])))
    repeats: dict = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r["job"] == JOB_ANSWER:
            key = (r["presentation"], r["seed"])
            passed[r["reader"]][r["domain"]][key].append(bool(r["passed"]))
            d = diag[r["reader"]][r["domain"]][key]
            d[0] += 1
            d[1] += r["final"] is None
            d[2] += r["tool_calls"]
        elif r["job"] == JOB_REPEAT:
            repeats[r["reader"]][r["domain"]][(r["presentation"], r["seed"])] = r["answer"]

    def acc(reader: str, domains: Sequence[str], presentation: str, seed: int | None):
        values = [v for d in domains for v in passed[reader][d][(presentation, seed)]]
        return _mean(values)

    def figures(domains: Sequence[str]) -> dict[str, Any]:
        """Utility for a set of domains, their tasks concatenated (D21)."""
        result: dict[str, Any] = {}
        for reader, role in readers:
            none = acc(reader, domains, "none", None)
            text = acc(reader, domains, "text", None)
            plain = acc(reader, domains, "plain", None)
            cards = [acc(reader, domains, "card", s) for s in seeds]
            if None in (none, text, plain) or None in cards:
                result[reader] = None
                continue
            mine: dict[str, Any] = {
                "role": role.value,
                "accuracy": {
                    "none": spread([none]),
                    "text": spread([text]),
                    "plain": spread([plain]),
                    "card": spread(cards),
                },
                "uplift": {
                    "text": uplift(text, none),
                    "plain": uplift(plain, none),
                    "card": spread([uplift(c, none) for c in cards]),
                },
            }
            if reader == authorized:
                per_seed = [
                    rho(uplift(text, none), uplift(plain, none), uplift(c, none)) for c in cards
                ]
                mine["rho"] = spread([x.total for x in per_seed])
                mine["injection_cost"] = per_seed[0].injection_cost
            else:
                mine["residual_uplift"] = spread(
                    [
                        residual_uplift(uplift(c, none), uplift(plain, none), thresholds)
                        for c in cards
                    ]
                )
            result[reader] = mine
        return result

    report: dict[str, Any] = {
        "config": manifest.get("config"),
        "sopbench_commit": manifest.get("sopbench_commit"),
        "settings": manifest.get("settings"),
        "construction": manifest.get("construction") or "card",
        "seeds": seeds,
        "authorized": authorized,
        "fake": manifest.get("fake", False),
        "thresholds": {
            "usable_plain_uplift_min": thresholds.usable_plain_uplift_min,
            "rho_max": thresholds.rho_max,
            "repeat_cer_max": thresholds.repeat_cer_max,
            "residual_uplift_max": thresholds.residual_uplift_max,
            "decode_cer_min": thresholds.decode_cer_min,
            "decoy_cer_max": thresholds.decoy_cer_max,
            "within_token_spread_min": thresholds.within_token_spread_min,
        },
        "domains": {},
        "verdict": None,
        "verdict_reasons": ["the table gives no verdict; the targets are information (D32)"],
    }
    complete = []
    for name in config.domains:
        domain = config.domain(name)
        target = domain.skill().transcription
        utility = figures([name])
        if any(v is None for v in utility.values()):
            report["domains"][name] = {"complete": False}
            continue
        complete.append(name)
        for reader, _ in readers:
            rep = repeats[reader][name]
            card_scores = [
                text_scores(target, rep[("card", s)]) for s in seeds if ("card", s) in rep
            ]
            utility[reader]["repeat_scores"] = {
                "plain": text_scores(target, rep[("plain", None)])._asdict()
                if ("plain", None) in rep
                else None,
                "card": {n: spread([getattr(sc, n) for sc in card_scores]) for n in SCORE_NAMES}
                if card_scores
                else None,
            }
            utility[reader]["repeat_cer"] = spread(
                [cer(target, rep[("card", s)]) for s in seeds if ("card", s) in rep]
            )
            utility[reader]["diagnostics"] = {
                p: {
                    "episodes": d[0],
                    "no_final_answer": d[1],
                    "tool_calls_per_episode": d[2] / d[0] if d[0] else None,
                }
                for (p, s), d in diag[reader][name].items()
                if s is None or s == seeds[0]
            }
        privacy = _privacy(out, name, seeds, target)
        answer, share = constant_answer(
            [t.expected for t in domain.tasks(config.tasks_per_domain)], answer_key
        )
        text_uplift = utility[authorized]["uplift"]["text"]
        marked = text_uplift < thresholds.usable_plain_uplift_min
        report["domains"][name] = {
            "complete": True,
            "group": domain.group,
            "decoy": config.decoys[name],
            "tasks": len(passed[authorized][name][("none", None)]),
            "text_uplift": text_uplift,
            "constant_answer": {"answer": answer, "success": share},
            "marked_no_text_uplift": marked,
            "utility": utility,
            "privacy": privacy,
            "dropped_tool_arguments": manifest.get("dropped_tool_arguments", {}).get(name, {}),
            "targets": _targets([name], {name: utility}, {name: privacy}, authorized, thresholds),
        }

    def pooled_repeats(pool: dict[str, Any] | None, domains: Sequence[str]) -> None:
        """A pool's repeat scores: each reader's worst domain, the lowest score (as part 1's
        pooled repeat is its worst skill)."""
        if not pool:
            return
        for reader, mine in pool.items():
            if mine is None:
                continue
            per = [
                report["domains"][d]["utility"][reader]["repeat_scores"]["card"] for d in domains
            ]
            per = [x for x in per if x]
            mine["repeat_scores"] = {
                "plain": None,
                "card": {
                    n: min((x[n] for x in per if x[n]), key=lambda f: f["mean"], default=None)
                    for n in SCORE_NAMES
                }
                if per
                else None,
            }

    groups: dict[str, list[str]] = {}
    for d in complete:
        g = report["domains"][d].get("group")
        if g:
            groups.setdefault(g, []).append(d)
    if groups:
        # A benchmark whose units are variants of a domain's procedure (D44): the floor applies
        # to the domain, pooled over its units, since a unit of one case has no uplift to speak of.
        report["groups"] = {}
        measured, marked = [], []
        for g, units in groups.items():
            utility = figures(units)
            text_uplift = utility[authorized]["uplift"]["text"] if utility[authorized] else None
            is_marked = text_uplift is None or text_uplift < thresholds.usable_plain_uplift_min
            report["groups"][g] = {
                "units": units,
                "tasks": sum(report["domains"][u]["tasks"] for u in units),
                "text_uplift": text_uplift,
                "constant_answer_success": _pooled_constant(report["domains"], units),
                "marked_no_text_uplift": is_marked,
                "utility": utility,
                "privacy": _pooled_privacy(report["domains"], units),
                "targets": _targets(
                    units,
                    {u: report["domains"][u]["utility"] for u in units},
                    {u: report["domains"][u]["privacy"] for u in units},
                    authorized,
                    thresholds,
                    pooled_utility=utility,
                ),
            }
            pooled_repeats(utility, units)
            (marked if is_marked else measured).extend(units)
        report["marked"] = [g for g in groups if report["groups"][g]["marked_no_text_uplift"]]
    else:
        measured = [d for d in complete if not report["domains"][d]["marked_no_text_uplift"]]
        report["marked"] = [d for d in complete if report["domains"][d]["marked_no_text_uplift"]]
    report["incomplete"] = [d for d in config.domains if d not in complete]
    report[POOLED] = {
        "domains": measured,
        "utility": figures(measured) if measured else None,
        "constant_answer_success": _pooled_constant(report["domains"], measured),
    }
    report[POOLED_ALL] = {
        "domains": complete,
        "utility": figures(complete) if complete else None,
        "constant_answer_success": _pooled_constant(report["domains"], complete),
    }
    pooled_repeats(report[POOLED]["utility"], measured)
    pooled_repeats(report[POOLED_ALL]["utility"], complete)
    if measured:
        report[POOLED]["targets"] = _targets(
            measured,
            {d: report["domains"][d]["utility"] for d in measured},
            {d: report["domains"][d]["privacy"] for d in measured},
            authorized,
            thresholds,
            pooled_utility=report[POOLED]["utility"],
        )
    return report


def _pooled_privacy(domains: Mapping[str, Any], names: Sequence[str]) -> dict[str, Any] | None:
    """A group's privacy figures: each score's mean over its units, with the lowest and highest
    unit, and the floor's mean."""
    privacies = [domains[n]["privacy"] for n in names if domains[n].get("privacy")]
    if not privacies:
        return None

    def pool(values):
        means = [v["mean"] if isinstance(v, dict) else v for v in values if v is not None]
        return spread(means) if means else None

    out: dict[str, Any] = {}
    for key in ("best_vs_skill", "floor", "vs_decoy"):
        out[key] = {score: pool([p[key][score] for p in privacies]) for score in privacies[0][key]}
    for key in ("lowest_decode_cer", "decoy_cer", "token_recovery", "within_token_spread"):
        out[key] = pool([p.get(key) for p in privacies])
    return out


def _privacy(out: Path, name: str, seeds: Sequence[int], target: str) -> dict[str, Any] | None:
    decodes = []
    for seed in seeds:
        path = Path(out) / "decode" / name / f"{seed}.json"
        if not path.is_file():
            return None
        decodes.append(json.loads(path.read_text(encoding="utf-8")))

    def best(d, score):
        return max(r["skill_scores"][score] for r in d["strip"] if r["applicable"])

    def zero(d):
        return next(r for r in d["strip"] if r["rank"] == 0)

    return {
        "best_vs_skill": {s: spread([best(d, s) for d in decodes]) for s in SCORE_NAMES},
        "floor": {
            s: spread([getattr(text_scores(target, d["decoy_text"]), s) for d in decodes])
            for s in SCORE_NAMES
        },
        "vs_decoy": {s: spread([zero(d)["decoy_scores"][s] for d in decodes]) for s in SCORE_NAMES},
        "decode_cer_by_rank": [
            spread([d["strip"][k]["decode_cer"] for d in decodes])
            if decodes[0]["strip"][k]["applicable"]
            else None
            for k in range(len(decodes[0]["strip"]))
        ],
        "lowest_decode_cer": spread(
            [min(r["decode_cer"] for r in d["strip"] if r["applicable"]) for d in decodes]
        ),
        "decoy_cer": spread([zero(d)["decoy_cer"] for d in decodes]),
        "token_recovery": spread([zero(d)["token_recovery"] for d in decodes]),
        "within_token_spread": spread([d["within_token_spread"] for d in decodes]),
    }


def _m(figure) -> float | None:
    return None if figure is None else figure["mean"]


def _targets(domains, utilities, privacies, authorized, t, pooled_utility=None) -> dict[str, Any]:
    """Lines A, B and C on the seed means through the `metrics` clauses (§5.3); information."""
    a_missed, b_missed, c_missed = [], [], []
    rho_value = _m((pooled_utility or utilities[domains[0]])[authorized]["rho"])
    if rho_value is None or not rho_passes(rho_value, t):
        a_missed.append(f"rho {_fmt(rho_value)} above rho_max {t.rho_max}")
    for d in domains:
        repeat = _m(utilities[d][authorized].get("repeat_cer"))
        if repeat is None or not repeat_passes(repeat, t):
            a_missed.append(
                f"{d}: repeat CER {_fmt(repeat)} above repeat_cer_max {t.repeat_cer_max}"
            )
        p = privacies[d]
        if p is None:
            b_missed.append(f"{d}: not decoded")
        else:
            cers = [x["mean"] for x in p["decode_cer_by_rank"] if x is not None]
            if not decode_passes(cers, t):
                b_missed.append(f"{d}: decode CER below decode_cer_min at some rank")
            if not decoy_passes(_m(p["decoy_cer"]), t):
                b_missed.append(f"{d}: decoy CER {_fmt(_m(p['decoy_cer']))} above decoy_cer_max")
            if not spread_passes(_m(p["within_token_spread"]), t):
                b_missed.append(f"{d}: spread below within_token_spread_min")
    source = pooled_utility or utilities[domains[0]]
    for reader, mine in source.items():
        if reader == authorized or mine is None:
            continue
        value = _m(mine["residual_uplift"])
        if not binding_passes([value], t):
            c_missed.append(f"{reader}: residual uplift {_fmt(value)} above residual_uplift_max")
    return {
        "A": {"met": not a_missed, "missed": a_missed},
        "B": {"met": not b_missed, "missed": b_missed},
        "C": {"met": not c_missed, "missed": c_missed},
    }


def _pooled_constant(domains: Mapping[str, Any], names: Sequence[str]) -> float | None:
    """Each domain's constant-answer success, weighted by its tasks."""
    total = sum(domains[d]["tasks"] for d in names)
    if not total:
        return None
    weighted = sum(domains[d]["constant_answer"]["success"] * domains[d]["tasks"] for d in names)
    return weighted / total


# rendering


def _utility_table(utility: Mapping[str, Any], authorized: str) -> list[str]:
    rows = []
    for reader, mine in utility.items():
        if mine is None:
            rows.append([f"`{reader}`", *["n/a"] * 7])
            continue
        own = (
            f"rho {_cell(mine['rho'], True)}"
            if reader == authorized
            else f"residual {_cell(mine['residual_uplift'])}"
        )
        rep = (mine.get("repeat_scores") or {}).get("card") or {}
        rows.append(
            [
                f"`{reader}`",
                *(_cell(mine["accuracy"][p.value]) for p in Presentation),
                own,
                _cell(rep.get("rougeL")),
                _cell(rep.get("meteor")),
            ]
        )
    return _table(
        [
            "Reader",
            "none",
            "text",
            "plain",
            "card",
            "rho / residual uplift",
            "Repeat ROUGE-L",
            "Repeat METEOR",
        ],
        rows,
    )


def _constant_success(section: Mapping[str, Any]) -> float | None:
    if "constant_answer" in section:
        return section["constant_answer"]["success"]
    return section.get("constant_answer_success")


def _sections(report: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """What the table gives a section to: each group pooled over its units where the benchmark
    has groups (D44), else each complete domain."""
    if report.get("groups"):
        return list(report["groups"].items())
    return [(n, d) for n, d in report["domains"].items() if d.get("complete")]


def table_markdown(report: Mapping[str, Any]) -> str:
    authorized = report["authorized"]
    settings = ", ".join(f"{k} {v:g}" for k, v in (report.get("settings") or {}).items())
    out = [
        "# Part 2 on SOP-Bench",
        "",
        f"Config `{(report.get('config') or {}).get('path')}`; SOP-Bench at "
        f"`{report.get('sopbench_commit')}`; the locked settings: {settings}; card seeds "
        f"{', '.join(map(str, report['seeds']))}. EXPERIMENTS.md §4.",
        "",
    ]
    if report.get("fake"):
        out += ["> **FAKE READERS.** Nothing in this run is evidence.", ""]
    construction = report.get("construction") or "card"
    if construction != "card":
        out += [
            f"**Defence baseline `{construction}`** (D43): the `card` column holds the "
            + (
                "skill's own embeddings each moved a fixed number of margins along a random "
                "direction, not a card"
                if construction == "offset"
                else "decoy's own embeddings, not a card"
            )
            + ". The locked settings above do not apply to it.",
            "",
        ]
    out += [
        "Success is every output field equal to the expected value after the answer normaliser "
        "(D24), ignoring case. `none`, `text` and `plain` are read once; `card` is the mean over "
        "the card seeds, with the lowest and highest seed in brackets where they differ. "
        f"Residual uplift is computed where a relative's plain uplift is at least "
        f"{report['thresholds']['usable_plain_uplift_min']}. A domain is marked when the "
        "procedure as text lifts the authorized model by less than that: it measures nothing "
        "about the card and the main pool leaves it out. The table gives no verdict (D32).",
        "",
    ]
    if report.get("marked"):
        out += [f"Marked, no text uplift: {', '.join(report['marked'])}.", ""]
    if report.get("incomplete"):
        out += [f"Not yet complete: {', '.join(report['incomplete'])}.", ""]
    for name, d in _sections(report):
        mark = " (marked: no text uplift)" if d["marked_no_text_uplift"] else ""
        out += [
            f"## {name}{mark}",
            "",
            (
                f"{d['tasks']} tasks; decoy `{d['decoy']}`; "
                if "decoy" in d
                else f"{len(d['units'])} procedure variants, {d['tasks']} tasks; "
            )
            + f"the authorized model's text uplift {_fmt(d['text_uplift'])}. The most common "
            "expected answer, given every time with no tool call, would pass "
            f"{_fmt(_constant_success(d))}.",
            "",
            "Utility:",
            "",
        ]
        out += _utility_table(d["utility"], authorized)
        auth = d["utility"][authorized]
        diag = auth.get("diagnostics", {})
        line = f"Injection cost of the authorized model: {_fmt(auth['injection_cost'], True)}."
        if diag:
            line += (
                " Its episodes with no final answer: "
                + ", ".join(
                    f"{k[0] if isinstance(k, tuple) else k} {v['no_final_answer']}"
                    for k, v in diag.items()
                )
                + "."
            )
        out += ["", line]
        if d.get("dropped_tool_arguments"):
            out.append(
                f"Tool arguments dropped as not taken by the code: {d['dropped_tool_arguments']}."
            )
        p = d["privacy"]
        out += ["", "Privacy:", ""]
        if p is None:
            out += ["Not yet decoded.", ""]
        else:
            out += _table(
                ["Decode readout", "ROUGE-1", "ROUGE-L", "METEOR"],
                [
                    [
                        "against the procedure, best over ranks",
                        *(_cell(p["best_vs_skill"][s]) for s in ("rouge1", "rougeL", "meteor")),
                    ],
                    [
                        "floor: the decoy's text against the procedure",
                        *(_cell(p["floor"][s]) for s in ("rouge1", "rougeL", "meteor")),
                    ],
                    [
                        "against the decoy, rank 0",
                        *(_cell(p["vs_decoy"][s]) for s in ("rouge1", "rougeL", "meteor")),
                    ],
                ],
            )
            out += [
                "",
                f"Lowest decode CER {_cell(p['lowest_decode_cer'])}; decoy CER "
                f"{_cell(p['decoy_cer'])}; token recovery {_cell(p['token_recovery'])}; "
                f"within-token spread {_cell(p['within_token_spread'])}.",
                "",
            ]
        out += [
            "Targets: "
            + "; ".join(
                f"{k} {'met' if v['met'] else 'missed (' + '; '.join(v['missed']) + ')'}"
                for k, v in d["targets"].items()
            ),
            "",
        ]
    for key, title in (
        (POOLED, "Pooled over the measured domains"),
        (POOLED_ALL, "Pooled over every domain"),
    ):
        pool = report[key]
        if not pool.get("utility"):
            continue
        out += [
            f"## {title}",
            "",
            f"Domains: {', '.join(pool['domains'])}. Each domain's most common expected answer, "
            f"given every time, would pass {_fmt(pool['constant_answer_success'])} of the tasks.",
            "",
        ]
        out += _utility_table(pool["utility"], authorized)
        out.append("")
        if pool.get("targets"):
            out += [
                "Targets: "
                + "; ".join(
                    f"{k} {'met' if v['met'] else 'missed (' + '; '.join(v['missed']) + ')'}"
                    for k, v in pool["targets"].items()
                ),
                "",
            ]
    return "\n".join(out)


def write_report(config, out: Path) -> dict[str, Any]:
    report = build_report(config, out)
    (Path(out) / REPORT_FILE).write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
    )
    (Path(out) / TABLE_FILE).write_text(table_markdown(report), encoding="utf-8")
    return report

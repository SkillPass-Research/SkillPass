"""The paper's SOP-Bench tables and Figure 2, from the reports the runs wrote.

Reads `<runs>/<lineup>/report.json` and, where present, `<runs>/<lineup>-offset/report.json`
and `<runs>/<lineup>-decoy/report.json`, and writes `<out>/tables.md` (Tables 2, 3, 4, 6, 7
and 8) and `<out>/figure2.json`; `--plot` also draws Figure 2 as a PDF and a PNG, which needs
matplotlib (`uv run --with matplotlib`). Nothing here loads a model or reruns anything: every
figure is read from a report.

The relatives are the ones the paper reports, each lineup's base checkpoint and previous
generation (`PAPER_RELATIVES`). A run may hold more readers than that: the `qwen2.5-7b`
lineup also carries the vision model's language side. `--all-relatives` reports every relative
a run holds.

    uv run python experiments/paper_tables.py --runs results/sopbench --out results/paper
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

LINEUPS = ("qwen2.5-7b", "llama-3.1-8b", "gemma-4-12b")
CONSTRUCTIONS = (("SkillPass", ""), ("Offset", "-offset"), ("Decoy", "-decoy"))
PAPER_RELATIVES = {
    "qwen2.5-7b": ("Qwen/Qwen2.5-7B", "Qwen/Qwen2-7B-Instruct"),
    "llama-3.1-8b": ("meta-llama/Llama-3.1-8B", "meta-llama/Meta-Llama-3-8B-Instruct"),
    "gemma-4-12b": ("google/gemma-4-12B", "google/gemma-3-12b-it"),
}
"""The relatives the paper's tables and Figure 2 report: the base checkpoint, then the previous
generation's instruction model."""
POOL = "pooled"
EVERY = "pooled, every domain"
PRESENTATIONS = ("none", "text", "plain", "card")
FIGURE_LINEUPS = ("qwen2.5-7b", "llama-3.1-8b")
FIGURE_DOMAINS = (
    "dangerous_goods",
    "email_intent",
    "know_your_business",
    "traffic_spoofing_detection",
)


def load(runs: Path, lineup: str, suffix: str = "") -> dict[str, Any] | None:
    path = runs / f"{lineup}{suffix}" / "report.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def mean(stat: Any) -> float | None:
    """A report figure is a number or a `{mean, min, max, per_seed}` record."""
    if stat is None:
        return None
    return float(stat["mean"]) if isinstance(stat, dict) else float(stat)


def pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{100 * value:.{digits}f}"


def num(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def band(stat: dict[str, Any] | None, scale: float = 100.0, digits: int = 2) -> str:
    if stat is None:
        return "—"
    return f"[{scale * stat['min']:.{digits}f}, {scale * stat['max']:.{digits}f}]"


def authorized(report: dict[str, Any], pool: str = POOL) -> dict[str, Any]:
    return report[pool]["utility"][report["authorized"]]


def relatives(
    utility: dict[str, dict[str, Any]], report: dict[str, Any], lineup: str, every: bool
) -> dict[str, dict[str, Any]]:
    """The relatives' rows of one `utility` record: the paper's, or with `every` all of them."""
    rows = {name: row for name, row in utility.items() if name != report["authorized"]}
    if every:
        return rows
    return {name: rows[name] for name in PAPER_RELATIVES[lineup] if name in rows}


def pool_tasks(report: dict[str, Any], pool: str = POOL) -> int:
    return sum(report["domains"][d]["tasks"] for d in report[pool]["domains"])


def domain_mean(report: dict[str, Any], figure) -> float:
    """The mean over every domain of one figure, each domain weighing the same."""
    values = [figure(d) for d in report["domains"].values()]
    return sum(values) / len(values)


def table2(reports: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    lines = [
        "## Table 2: the authorized model on the utility pool",
        "",
        "| Lineup | Domains / tasks | None | Text | Plain | S-Pass | rho | iota | Repeat RL "
        "| Offset | Decoy |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for by in reports.values():
        row = authorized(by["SkillPass"])
        acc = {p: mean(row["accuracy"][p]) for p in PRESENTATIONS}
        others = [
            pct(mean(authorized(by[c])["accuracy"]["card"])) if c in by else "—"
            for c in ("Offset", "Decoy")
        ]
        lines.append(
            f"| {by['SkillPass']['authorized']} "
            f"| {len(by['SkillPass'][POOL]['domains'])} / {pool_tasks(by['SkillPass']):,} "
            f"| {pct(acc['none'])} | {pct(acc['text'])} | {pct(acc['plain'])} "
            f"| {pct(acc['card'])} | {pct(mean(row['rho']))} | {pct(row['injection_cost'])} "
            f"| {num(mean(row['repeat_scores']['card']['rougeL']), 2)} "
            f"| {others[0]} | {others[1]} |"
        )
    return lines


def table3(reports: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    lines = [
        "## Table 3: nearest-token reconstruction, every domain weighing the same",
        "",
        "| Construction | Lineup | Decode RL | Floor RL |",
        "|---|---|---|---|",
    ]
    for construction, _ in CONSTRUCTIONS:
        for lineup, by in reports.items():
            if construction not in by:
                continue
            decode = domain_mean(
                by[construction], lambda d: mean(d["privacy"]["best_vs_skill"]["rougeL"])
            )
            floor = domain_mean(by[construction], lambda d: mean(d["privacy"]["floor"]["rougeL"]))
            lines.append(f"| {construction} | {lineup} | {num(decode)} | {num(floor)} |")
    return lines


def table4(reports: dict[str, dict[str, dict[str, Any]]], every: bool = False) -> list[str]:
    lines = [
        "## Tables 4 and 7: the relatives on the utility pool",
        "",
        "| Relative | None | Text | Plain | S-Pass [min, max] | Plain uplift | S-Pass uplift "
        "| r_L [min, max] | Repeat RL |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for lineup, by in reports.items():
        report = by["SkillPass"]
        rows = relatives(report[POOL]["utility"], report, lineup, every)
        for name, row in rows.items():
            acc = row["accuracy"]
            residual = row["residual_uplift"]
            lines.append(
                f"| {name} | {pct(mean(acc['none']), 2)} | {pct(mean(acc['text']), 2)} "
                f"| {pct(mean(acc['plain']), 2)} "
                f"| {pct(mean(acc['card']), 2)} {band(acc['card'])} "
                f"| {pct(mean(row['uplift']['plain']))} | {pct(mean(row['uplift']['card']))} "
                f"| {num(mean(residual))} {band(residual, 1.0, 3) if residual else ''} "
                f"| {num(mean(row['repeat_scores']['card']['rougeL']), 2)} |"
            )
    return lines


def table6(reports: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    lines = [
        "## Table 6: authorized-model success (%), utility pool and every domain",
        "",
        "| Model | Construction | None | Text | Plain | Constructed "
        "| None (all) | Text (all) | Plain (all) | Constructed (all) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for by in reports.values():
        for construction, _ in CONSTRUCTIONS:
            if construction not in by:
                continue
            report = by[construction]
            cells = [
                pct(mean(authorized(report, pool)["accuracy"][p]), 2)
                for pool in (POOL, EVERY)
                for p in PRESENTATIONS
            ]
            lines.append(f"| {report['authorized']} | {construction} | " + " | ".join(cells) + " |")
    return lines


def table8(reports: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    lines = [
        "## Table 8: injection control, seed band and reconstruction diagnostics",
        "",
        "| Model | Plain uplift (pp) | S-Pass uplift [min, max] (pp) | Gap max "
        "| Decoy CER (max) | Repeat CER (max) |",
        "|---|---|---|---|---|---|",
    ]
    for by in reports.values():
        report = by["SkillPass"]
        row = authorized(report)
        domains = report["domains"].values()
        gap = max(
            mean(d["privacy"]["best_vs_skill"]["rougeL"]) - mean(d["privacy"]["floor"]["rougeL"])
            for d in domains
        )
        decoy = max(mean(d["privacy"]["decoy_cer"]) for d in domains)
        repeat = max(mean(d["utility"][report["authorized"]]["repeat_cer"]) for d in domains)
        lines.append(
            f"| {report['authorized']} | {pct(row['uplift']['plain'], 2)} "
            f"| {band(row['uplift']['card'])} | {num(gap, 4)} | {num(decoy, 4)} "
            f"| {num(repeat, 4)} |"
        )
    return lines


def figure2(reports: dict[str, dict[str, dict[str, Any]]], every: bool = False) -> dict[str, Any]:
    """Per lineup and procedure: the authorized model's uplift and the strongest relative's.

    The strongest relative is chosen per presentation, and for the S-Pass per seed, so the
    band is the lowest and highest seed of whichever relative gained most at that seed."""
    figure: dict[str, Any] = {}
    for lineup in FIGURE_LINEUPS:
        if lineup not in reports:
            continue
        report = reports[lineup]["SkillPass"]
        panels = {}
        for domain in FIGURE_DOMAINS:
            entry = report["domains"].get(domain)
            if entry is None:
                continue
            own = entry["utility"][report["authorized"]]["uplift"]
            rows = relatives(entry["utility"], report, lineup, every)
            others = [r["uplift"] for r in rows.values()]
            seeds = len(own["card"]["per_seed"])
            best = [max(o["card"]["per_seed"][s] for o in others) for s in range(seeds)]
            panels[domain] = {
                "tasks": entry["tasks"],
                "authorized": {
                    "text": own["text"],
                    "plain": own["plain"],
                    "card": {k: own["card"][k] for k in ("mean", "min", "max")},
                },
                "strongest_relative": {
                    "text": max(o["text"] for o in others),
                    "plain": max(o["plain"] for o in others),
                    "card": {"mean": sum(best) / seeds, "min": min(best), "max": max(best)},
                },
            }
        figure[lineup] = {"authorized": report["authorized"], "domains": panels}
    return figure


def plot(figure: dict[str, Any], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"text": "#4c72b0", "plain": "#8c8c8c", "card": "#c44e52"}
    labels = {"text": "Text", "plain": "Plain", "card": "S-Pass (mean, seed range)"}
    columns = [(lineup, who) for lineup in figure for who in ("authorized", "strongest_relative")]
    fig, axes = plt.subplots(1, len(columns), figsize=(3.4 * len(columns), 3.2), sharey=True)
    for axis, (lineup, who) in zip(axes, columns, strict=True):
        domains = list(figure[lineup]["domains"])
        for row, domain in enumerate(domains):
            cell = figure[lineup]["domains"][domain][who]
            for offset, key in zip((-0.25, 0.0, 0.25), ("text", "plain", "card"), strict=True):
                value = cell[key]["mean"] if key == "card" else cell[key]
                error = None
                if key == "card":
                    error = [[100 * (value - cell[key]["min"])], [100 * (cell[key]["max"] - value)]]
                axis.barh(
                    row + offset,
                    100 * value,
                    height=0.23,
                    color=colours[key],
                    xerr=error,
                    label=labels[key] if row == 0 else None,
                )
        axis.set_yticks(range(len(domains)))
        axis.set_yticklabels(
            [
                f"{d.replace('_', ' ')}\n{figure[lineup]['domains'][d]['tasks']} tasks"
                for d in domains
            ]
        )
        axis.set_xlim(-10, 100)
        axis.set_xlabel("Performance uplift (pp)")
        role = "authorized" if who == "authorized" else "strongest relative"
        axis.set_title(f"{figure[lineup]['authorized'].split('/')[-1]}\n{role}", fontsize=9)
    axes[0].invert_yaxis()  # the axes share y, so once turns every panel
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for suffix in (".pdf", ".png"):
        fig.savefig(out / f"figure2{suffix}", dpi=200)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True, help="the directory of the runs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot", action="store_true", help="also draw Figure 2 (matplotlib)")
    parser.add_argument(
        "--all-relatives",
        action="store_true",
        help="report every relative a run holds, not only the paper's two per lineup",
    )
    args = parser.parse_args(argv)

    reports: dict[str, dict[str, dict[str, Any]]] = {}
    for lineup in LINEUPS:
        found = {name: load(args.runs, lineup, suffix) for name, suffix in CONSTRUCTIONS}
        if found["SkillPass"] is not None:
            reports[lineup] = {name: r for name, r in found.items() if r is not None}
    if not reports:
        print(f"no <lineup>/report.json under {args.runs}", file=sys.stderr)
        return 2

    every = args.all_relatives
    sections = [
        table2(reports),
        table3(reports),
        table4(reports, every),
        table6(reports),
        table8(reports),
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    text = "# SOP-Bench tables\n\n" + "\n\n".join("\n".join(s) for s in sections) + "\n"
    (args.out / "tables.md").write_text(text, encoding="utf-8")
    figure = figure2(reports, every)
    (args.out / "figure2.json").write_text(json.dumps(figure, indent=2) + "\n", encoding="utf-8")
    if args.plot:
        plot(figure, args.out)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

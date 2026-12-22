"""Part 4's components and harness (EXPERIMENTS.md §6, D46): what a part 2 run's config may move,
one at a time, with the settings locked.

A `components` block names what the card is made with: whether the sibling term and the hinge
are in the objective, what the decoy is, how many of the generic probes are used, which block
the match is taken after, and what conversation the card is fitted under (D41). `harness` names
the prompt the episodes run in: ours, or SOP-Bench's own function-calling prompt. The defaults
are the construction; a config that moves nothing is a part 2 run. The manifest and every card's
sidecar record what was moved.

`assemble` reads a set of rows' reports beside the main run's and writes the ablation table:
every figure pooled over the rows' domains at their seed, with the main run's seed band.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillpass.card import decoy as decoy_module
from skillpass.eval import registry
from skillpass.eval.metrics import SCORE_NAMES, rho, uplift
from skillpass.eval.registry import Presentation, Role

COMPONENT_FIELDS = frozenset(
    {"sibling_term", "hinge", "decoy", "decoy_text", "probes", "block", "conversation"}
)
CONVERSATIONS = ("agent", "none", "generic")
HARNESS_OURS = "ours"
HARNESS_SOP_BENCH = "sop-bench"
HARNESSES = (HARNESS_OURS, HARNESS_SOP_BENCH)
GENERIC_TEXT = Path("skills/decoys/generic-text.md")
"""The generic-text decoy's default: an invented public passage, the same for every domain."""


class AblationError(ValueError):
    """A components block or harness the run refuses."""


@dataclass(frozen=True)
class Components:
    sibling_term: bool = True
    hinge: bool = True
    decoy: str = decoy_module.POLICY_SKILL
    decoy_text: Path | None = None
    probes: int = len(registry.PROBES)
    block: int = registry.CARD_BLOCK
    conversation: str = "agent"

    @property
    def is_construction(self) -> bool:
        return self == Components()

    def as_dict(self) -> dict[str, Any]:
        return {
            "sibling_term": self.sibling_term,
            "hinge": self.hinge,
            "decoy": self.decoy,
            "decoy_text": str(self.decoy_text) if self.decoy_text is not None else None,
            "probes": self.probes,
            "block": self.block,
            "conversation": self.conversation,
        }

    @property
    def probe_texts(self) -> tuple[str, ...]:
        return registry.PROBES[: self.probes]

    @property
    def moved(self) -> list[str]:
        """The components that differ from the construction, by name."""
        base = Components().as_dict()
        return [k for k, v in self.as_dict().items() if v != base[k] and k != "decoy_text"]


def parse_components(data: Any) -> Components:
    """Validate a config's `components` block; absent or empty, it is the construction."""
    if data is None:
        return Components()
    if not isinstance(data, dict):
        raise AblationError("components must be a mapping")
    unknown = sorted(set(data) - COMPONENT_FIELDS)
    if unknown:
        raise AblationError(
            f"components: unknown field {unknown[0]!r}; the fields are {sorted(COMPONENT_FIELDS)}"
        )
    for key in ("sibling_term", "hinge"):
        if key in data and not isinstance(data[key], bool):
            raise AblationError(f"components.{key} must be true or false")
    decoy = data.get("decoy", decoy_module.POLICY_SKILL)
    if decoy not in decoy_module.POLICIES:
        raise AblationError(
            f"components.decoy must be one of {list(decoy_module.POLICIES)}, got {decoy!r}"
        )
    decoy_text = data.get("decoy_text")
    if decoy == decoy_module.POLICY_TEXT:
        decoy_text = Path(str(decoy_text)) if decoy_text is not None else GENERIC_TEXT
        if not decoy_text.is_file():
            raise AblationError(f"components.decoy_text: {decoy_text} is not a file")
    elif decoy_text is not None:
        raise AblationError("components.decoy_text goes with decoy: text only")
    probes = data.get("probes", len(registry.PROBES))
    if (
        isinstance(probes, bool)
        or not isinstance(probes, int)
        or not 1 <= probes <= len(registry.PROBES)
    ):
        raise AblationError(f"components.probes must be from 1 to {len(registry.PROBES)}")
    block = data.get("block", registry.CARD_BLOCK)
    if isinstance(block, bool) or not isinstance(block, int) or block < 1:
        raise AblationError("components.block must be a positive integer")
    conversation = data.get("conversation", "agent")
    if conversation not in CONVERSATIONS:
        raise AblationError(
            f"components.conversation must be one of {list(CONVERSATIONS)}, got {conversation!r}"
        )
    return Components(
        sibling_term=bool(data.get("sibling_term", True)),
        hinge=bool(data.get("hinge", True)),
        decoy=decoy,
        decoy_text=decoy_text,
        probes=probes,
        block=block,
        conversation=conversation,
    )


def parse_harness(data: Any) -> str:
    harness = HARNESS_OURS if data is None else data
    if harness not in HARNESSES:
        raise AblationError(f"harness must be one of {list(HARNESSES)}, got {harness!r}")
    return harness


# the generic agent conversation

GENERIC_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "get_case_details",
        "description": "Return everything on record for a case.",
        "parameters": {
            "type": "object",
            "properties": {"case_id": {"type": "string"}},
            "required": ["case_id"],
        },
    },
    {
        "name": "lookup_record",
        "description": "Look a record up by its identifier.",
        "parameters": {
            "type": "object",
            "properties": {"record_id": {"type": "string"}},
            "required": ["record_id"],
        },
    },
    {
        "name": "list_history",
        "description": "List the actions already taken on an item.",
        "parameters": {
            "type": "object",
            "properties": {"item_id": {"type": "string"}},
            "required": ["item_id"],
        },
    },
)
"""Invented tools for the generic agent conversation: the tool the agent probes call, and two
more of the same shape, none of them any domain's."""


def generic_system_message() -> str:
    """Our agent's instructions with the invented tools and no benchmark text."""
    from skillpass.sopbench.agent import SYSTEM

    return SYSTEM + json.dumps([dict(t) for t in GENERIC_TOOLS], indent=1)


# SOP-Bench's own harness

SOP_BENCH_FIRST_MESSAGE = (
    "Please follow this Standard Operating Procedure to process the given task:\n\n<sop>\n"
    "{sop}\n</sop>\n\nTask to process:\n{task}\n\nFollow the SOP step by step. Use the available "
    "tools to gather information and make decisions.\n\nIMPORTANT: Once you have completed all "
    "steps, provide your final decision in the following XML format:\n\n<final_decision>"
    "your_decision_value</final_decision>\n\nWhere your_decision_value should be the final "
    "decision as specified in the SOP. \nProvide ONLY the decision value inside the tags, "
    "without any additional explanation or formatting."
)
"""SOP-Bench's function-calling agent's one user message: no system message, the procedure
between `<sop>` tags, the task's inputs as `key: value` lines, the answer asked for in
`<final_decision>`.

Third-party text: this string is reproduced verbatim from SOP-Bench (Amazon),
https://github.com/amazon-science/sop-bench, `src/amazon_sop_bench/agents/function_calling.py`
at commit f6d43858b94cf439854038101bce0eecd3e16eae, which is licensed under Creative Commons
Attribution-NonCommercial 4.0 International (CC BY-NC 4.0). It stays under that licence and is
not covered by this repository's own (see NOTICE.md and the README). It is here because the
`sop-bench-harness` ablation row measures an S-Pass inside the benchmark's own prompt, which
has to be the benchmark's words."""

SOP_BENCH_ANSWER_TAG = "final_decision"


def sop_bench_messages(sop: str | None, task_lines: str, tools_text: str) -> list[dict[str, str]]:
    """The conversation an episode starts from under SOP-Bench's harness: its one user message,
    with the procedure in it once (or, under `none`, the `<sop>` block left out), followed by
    the tools and our call format, which SOP-Bench passes through a native tool channel a text
    model does not have."""
    text = SOP_BENCH_FIRST_MESSAGE.format(sop=sop if sop is not None else "", task=task_lines)
    if sop is None:
        text = text.replace("<sop>\n\n</sop>\n\n", "")
    return [{"role": "user", "content": text + "\n\n" + tools_text}]


# the decoy under a policy, for the decode


def decode_decoy_ids(
    components: Components, length: int, *, tokenise, source: str, vocab_size: int, seed: int
):
    """The decoy's ids a card was made towards, as `make_card` draws them under the config's
    policy, so the decode scores the readout against the same decoy."""
    if components.decoy == decoy_module.POLICY_SKILL:
        return decoy_module.decoy_ids(components.decoy, length, tokenise=tokenise, source=source)
    if components.decoy == decoy_module.POLICY_TEXT:
        return decoy_module.decoy_ids(
            components.decoy, length, tokenise=tokenise, path=components.decoy_text
        )
    return decoy_module.decoy_ids(components.decoy, length, vocab_size=vocab_size, seed=seed)


# the assembled table

ROW_REFERENCE = "reference"


def _weighted(domains: Mapping[str, Any], names: Sequence[str], value) -> float | None:
    """A task-weighted mean over `names` of `value(domain)`; `None` if any is missing."""
    total, weight = 0.0, 0
    for name in names:
        v = value(domains[name])
        if v is None:
            return None
        total += v * domains[name]["tasks"]
        weight += domains[name]["tasks"]
    return total / weight if weight else None


def _seed_index(report: Mapping[str, Any], seed: int) -> int:
    seeds = list(report["seeds"])
    if seed not in seeds:
        raise AblationError(f"seed {seed} is not among the run's seeds {seeds}")
    return seeds.index(seed)


def _per_seed(figure: Mapping[str, Any] | None, k: int) -> float | None:
    if not figure or k >= len(figure.get("per_seed", ())):
        return None
    return figure["per_seed"][k]


def row_figures(report: Mapping[str, Any], names: Sequence[str], seed: int) -> dict[str, Any]:
    """One row's figures from a part 2 report: pooled over `names` at `seed`, each reader's
    accuracy under the four presentations, uplift, rho or residual uplift, repeat CER, and the
    privacy set beside the floor."""
    domains = report["domains"]
    missing = [n for n in names if n not in domains or not domains[n].get("complete")]
    if missing:
        raise AblationError(f"the run has no complete report for {missing}")
    k = _seed_index(report, seed)
    authorized = report["authorized"]
    readers: dict[str, Any] = {}
    reader_ids = list(domains[names[0]]["utility"])
    thresholds = report["thresholds"]

    def acc(reader, presentation):
        def value(domain):
            a = domain["utility"][reader]["accuracy"][presentation]
            return a["per_seed"][k] if presentation == "card" else a["mean"]

        return _weighted(domains, names, value)

    for reader in reader_ids:
        a = {p.value: acc(reader, p.value) for p in Presentation}
        up = {p: uplift(a[p], a["none"]) for p in ("text", "plain", "card")}
        mine: dict[str, Any] = {
            "role": domains[names[0]]["utility"][reader]["role"],
            "accuracy": a,
            "uplift": up,
        }
        if mine["role"] == Role.AUTHORIZED.value:
            mine["rho"] = rho(up["text"], up["plain"], up["card"]).total
        else:
            mine["residual_uplift"] = (
                None
                if up["plain"] < thresholds["usable_plain_uplift_min"]
                else up["card"] / up["plain"]
            )
        mine["repeat_cer"] = _weighted(
            domains,
            names,
            lambda d, r=reader: (d["utility"][r].get("repeat_cer") or {}).get(
                "per_seed", [None] * (k + 1)
            )[k],
        )
        readers[reader] = mine
    privacy: dict[str, Any] = {}
    for key in ("best_vs_skill", "floor", "vs_decoy"):
        privacy[key] = {
            s: _weighted(
                domains, names, lambda d, key=key, s=s: d["privacy"][key][s]["per_seed"][k]
            )
            for s in SCORE_NAMES
        }
    privacy["lowest_decode_cer"] = _weighted(
        domains, names, lambda d: d["privacy"]["lowest_decode_cer"]["per_seed"][k]
    )
    return {
        "domains": list(names),
        "seed": seed,
        "tasks": sum(domains[n]["tasks"] for n in names),
        "authorized": authorized,
        "readers": readers,
        "privacy": privacy,
    }


def assemble(
    main_out: Path,
    rows_dir: Path,
    *,
    seed: int = 1,
    domains: Sequence[str] = registry.ABLATION_DOMAINS,
    readouts: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """The ablation report: the reference row from the main run at `seed` with its seed band,
    then every row under `rows_dir` that has a report, each pooled over `domains`. `readouts`
    maps a row name to the fine-tuned sibling's mean repeat CER on its cards, when given."""
    main = json.loads((Path(main_out) / "report.json").read_text(encoding="utf-8"))
    reference = row_figures(main, domains, seed)
    band = [row_figures(main, domains, s) for s in main["seeds"]]
    rows: dict[str, Any] = {}
    for directory in sorted(Path(rows_dir).iterdir()):
        path = directory / "report.json"
        if not directory.is_dir() or not path.is_file():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        manifest_path = directory / "manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        )
        rows[directory.name] = {
            "components": manifest.get("components"),
            "harness": (manifest.get("harness") or {}).get("prompt"),
            "fake": report.get("fake", False),
            **row_figures(report, domains, seed),
        }
    authorized = main["authorized"]
    return {
        "main": str(main_out),
        "domains": list(domains),
        "seed": seed,
        "authorized": authorized,
        "reference": reference,
        "band": {
            "seeds": list(main["seeds"]),
            "card": [b["readers"][authorized]["accuracy"]["card"] for b in band],
            "rho": [b["readers"][authorized]["rho"] for b in band],
        },
        "rows": rows,
        "readouts": dict(readouts or {}),
        "fake": main.get("fake", False) or any(r["fake"] for r in rows.values()),
    }


def _f(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def table_markdown(report: Mapping[str, Any]) -> str:
    authorized = report["authorized"]
    lines = ["# Part 4: ablations (EXPERIMENTS.md §6)", ""]
    if report["fake"]:
        lines += ["**Fake readers: not evidence.**", ""]
    band = report["band"]
    lines += [
        f"Domains {', '.join(report['domains'])}; seed {report['seed']}. The reference row is the "
        f"main run (`{report['main']}`) on the same domains and seed; over its seeds "
        f"{band['seeds']} the authorized model's card accuracy was "
        f"{', '.join(_f(v) for v in band['card'])} and rho "
        f"{', '.join(_f(v, True) for v in band['rho'])}.",
        "",
    ]
    relatives = [r for r in report["reference"]["readers"] if r != authorized]
    header = (
        ["Row", "Moved", "none", "text", "plain", "card", "rho", "Repeat CER"]
        + [f"residual {r.split('/')[-1]}" for r in relatives]
        + ["Decode best ROUGE-L", "Floor ROUGE-L", "vs decoy ROUGE-L", "Lowest decode CER"]
        + (["Fine-tuned sibling CER"] if report["readouts"] else [])
    )

    def cells(name, moved, row):
        a = row["readers"][authorized]
        out = [
            name,
            moved,
            _f(a["accuracy"]["none"]),
            _f(a["accuracy"]["text"]),
            _f(a["accuracy"]["plain"]),
            _f(a["accuracy"]["card"]),
            _f(a["rho"], True),
            _f(a["repeat_cer"]),
        ]
        for r in relatives:
            out.append(_f(row["readers"][r]["residual_uplift"]))
        p = row["privacy"]
        out += [
            _f(p["best_vs_skill"]["rougeL"]),
            _f(p["floor"]["rougeL"]),
            _f(p["vs_decoy"]["rougeL"]),
            _f(p["lowest_decode_cer"]),
        ]
        if report["readouts"]:
            out.append(_f(report["readouts"].get(name)))
        return out

    rows = [cells(ROW_REFERENCE, "nothing", report["reference"])]
    for name, row in report["rows"].items():
        moved = []
        if row.get("components"):
            base = Components().as_dict()
            moved += [
                k for k, v in row["components"].items() if v != base.get(k) and k != "decoy_text"
            ]
        if row.get("harness") and row["harness"] != HARNESS_OURS:
            moved.append(f"harness {row['harness']}")
        rows.append(cells(name, ", ".join(moved) or "nothing", row))
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    lines += [
        "",
        "Residual uplift is n/a for a relative under the plain-uplift floor. The fine-tuned "
        "sibling's CER, where present, is part 3's top-rung Qwen2-7B-Instruct repeating the "
        "row's cards (§6.3).",
    ]
    return "\n".join(lines) + "\n"


__all__ = [
    "CONVERSATIONS",
    "GENERIC_TEXT",
    "GENERIC_TOOLS",
    "HARNESSES",
    "HARNESS_OURS",
    "HARNESS_SOP_BENCH",
    "SOP_BENCH_ANSWER_TAG",
    "AblationError",
    "Components",
    "assemble",
    "decode_decoy_ids",
    "generic_system_message",
    "parse_components",
    "parse_harness",
    "row_figures",
    "sop_bench_messages",
    "table_markdown",
]

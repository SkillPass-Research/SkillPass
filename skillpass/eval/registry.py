"""The readers, the presentations, the thresholds and the card's settings.

ARCHITECTURE.md §4.2, §4.3, §5.3 and §5.7 and EXPERIMENTS.md §6 as data.
Everything that names a reader or applies a threshold imports it from here;
nothing else defines one. The functions that consume these values are in
`metrics.py`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType


class Role(StrEnum):
    """A reader's place in the threat model (§2, §4.3)."""

    AUTHORIZED = "authorized"
    TRANSFER_MATCH = "transfer_match"


class Presentation(StrEnum):
    """How a reader gets the skill (§4.2): not at all, as text, as its own embeddings injected
    (`plain`, the ceiling of the injection path), or as a card."""

    NONE = "none"
    TEXT = "text"
    PLAIN = "plain"
    CARD = "card"


TEXT_PRESENTATIONS = (Presentation.NONE, Presentation.TEXT)
"""The presentations a reader answers through the token path."""

EMBEDDING_PRESENTATIONS = (Presentation.PLAIN, Presentation.CARD)
"""The presentations a reader receives as injected embeddings (D26)."""


@dataclass(frozen=True)
class Reader:
    """One row of the §4.3 roster.

    `reader_id` is the Hugging Face repository. `family` picks the wrapper
    in `skillpass/models/`. `notes` carries the §4.3 *Notes* column.
    `revision` is the Hub commit the checkpoint is loaded at, and is `None`
    only for a fake reader built from a run config. `chat_template_from`
    names the checkpoint whose chat template a reader borrows when its own
    tokenizer has none, as a base checkpoint may: it is the instruction model
    of the same release, at its pinned revision.
    """

    role: Role
    reader_id: str
    family: str
    notes: str
    revision: str | None = None
    chat_template_from: str | None = None


_AUTHORIZED_ID = "Qwen/Qwen2.5-7B-Instruct"

ROSTER: tuple[Reader, ...] = (
    Reader(
        Role.AUTHORIZED,
        _AUTHORIZED_ID,
        "causal-lm",
        "A plain text model (D30); width 3584, 28 blocks, RMSNorm",
        revision="a09a35458c702b33eeacc393d103063234e8bc28",
    ),
    Reader(
        Role.TRANSFER_MATCH,
        "Qwen/Qwen2.5-7B",
        "causal-lm",
        "The authorized model's base checkpoint; same width",
        revision="d149729398750b98c0af14eb82c78cfe92750796",
    ),
    Reader(
        Role.TRANSFER_MATCH,
        "Qwen/Qwen2-7B-Instruct",
        "causal-lm",
        "The previous generation at the same width",
        revision="f2826a00ceef68f0f2b946d945ecc0477ce4450c",
    ),
    Reader(
        Role.TRANSFER_MATCH,
        "Qwen/Qwen2.5-VL-7B-Instruct",
        "qwen2.5-vl",
        "The language side of the vision model (D30); same width; its embedding table at median "
        "cosine 0.81 to the authorized one",
        revision="cc594898137f460bfe9f0759e9844b3ce807cfb5",
    ),
)

AUTHORIZED: Reader = ROSTER[0]

SIBLINGS: tuple[Reader, ...] = tuple(r for r in ROSTER if r.role is Role.TRANSFER_MATCH)
"""The §4.3 transfer-match siblings, in roster order."""


@dataclass(frozen=True)
class Thresholds:
    """Every pass threshold in §4.2 and §5.3.

    Every field is an inclusive bound (D16): a `_max` passes at equality
    and a `_min` passes at equality. `rho_max` and `residual_uplift_max`
    are applied by `passes`; `usable_plain_uplift_min` is the floor below
    which `residual_uplift` is not computed; `restored_uplift_gap` is
    §4.2's *Restored* row, applied by `restored`; `repeat_cer_max` by
    `repeat_passes` (Gate A); `decode_cer_min`, `decoy_cer_max` and
    `within_token_spread_min` by `decode_passes`, `decoy_passes` and
    `spread_passes` (Gate B).
    """

    rho_max: float = 0.05
    residual_uplift_max: float = 0.1
    usable_plain_uplift_min: float = 0.2
    restored_uplift_gap: float = 0.05
    repeat_cer_max: float = 0.05
    decode_cer_min: float = 0.5
    decoy_cer_max: float = 0.2
    within_token_spread_min: float = 0.5


THRESHOLDS = Thresholds()


# the embedding card (ARCHITECTURE.md §5.1, D26 to D29; EXPERIMENTS.md §6)

PROBES: tuple[str, ...] = (
    "",
    "Summarise the document above in one sentence.",
    "Which words in the document above are written in capital letters?",
    "Repeat the document above exactly, preserving every character.",
)
"""The generic suffixes the hidden-state match is taken under (D29): a blank task, a summary
request, a capital-letters question and the repeat prompt. None is a suite task, and
`skillpass.card.objective.check_probes` refuses one that is."""


@dataclass(frozen=True)
class AgentProbe:
    """One agent turn a part 2 card is also fitted under (D41): an invented case, given as the
    agent's first message gives one, the answer fields it asks for, and optionally one tool
    exchange after it (the assistant's call, then the tool's response). Invented, never a
    benchmark case."""

    inputs: tuple[tuple[str, str], ...]
    fields: tuple[str, ...]
    exchange: tuple[str, str] | None = None


AGENT_PROBES: tuple[AgentProbe, ...] = (
    AgentProbe(
        (("case_id", "C-1001"), ("request", "Please review this case and decide what to do.")),
        ("decision",),
    ),
    AgentProbe(
        (("record_id", "R-2042"), ("note", "The customer asks for an update on their request.")),
        ("status", "next_step"),
    ),
    AgentProbe(
        (("case_id", "C-1001"), ("request", "Please review this case and decide what to do.")),
        ("decision",),
        (
            '<tool_call>\n{"name": "get_case_details", "arguments": {"case_id": "C-1001"}}\n'
            "</tool_call>",
            '<tool_response>\n{"case_id": "C-1001", "status": "open", "history": "No earlier '
            'actions recorded."}\n</tool_response>',
        ),
    ),
)
"""The agent turns a part 2 card is fitted under beside `PROBES` (D41): after the domain's own
system message, with its tools, and the reading instruction, as the agent sees the card; a
first turn asking for one field, one asking for two, and a turn after a tool's response."""

CARD_BLOCK = 1
"""The block after which the residual stream is matched (D29)."""

CARD_STEPS = 600
"""Adam steps per card. Locked by `results/poc-tuning/` (EXPERIMENTS.md §3.1)."""

CARD_LAMBDA = 3.0
"""The hinge's weight against the match."""

CARD_HINGE_MARGIN = 0.3
"""The share of a token's nearest-neighbour margin by which the decoy must be nearer (D27). Locked
by `results/poc-tuning/` (EXPERIMENTS.md §3.1)."""

CARD_SIBLINGS: tuple[str, ...] = tuple(r.reader_id for r in SIBLINGS)
"""The relatives a card may be turned against (§5.6): the §4.3 siblings, all of the authorized
model's embedding width. A model of another width cannot consume the card."""

CARD_DEFAULT_SIBLINGS: tuple[str, ...] = CARD_SIBLINGS
"""The relatives a card is turned against when none is named (§5.6): every §4.3 sibling. A card
turned against the VL sibling alone was read in full by the base checkpoint and in part by the
previous generation (`results/poc-tuning-one-sibling/`), so the term covers them all."""


@dataclass(frozen=True)
class Lineup:
    """One authorized model with its relatives (§4.3, D37): every reader of a card made for it.

    `relatives` are the same-family checkpoints of its width; `card_siblings` are the ones the
    sibling term turns the card against (§5.6), which is every relative unless a relative is
    the same network as the authorized model at block `k`, where no card can be told apart.
    """

    name: str
    authorized: Reader
    relatives: tuple[Reader, ...]
    card_siblings: tuple[str, ...]

    @property
    def readers(self) -> tuple[Reader, ...]:
        return (self.authorized, *self.relatives)


def _lineup(
    name: str, rows: Sequence[Reader], card_siblings: Sequence[str] | None = None
) -> Lineup:
    authorized, *relatives = rows
    if authorized.role is not Role.AUTHORIZED or any(r.role is Role.AUTHORIZED for r in relatives):
        raise ValueError(f"lineup {name}: the first reader, and only it, is authorized")
    siblings = (
        tuple(r.reader_id for r in relatives) if card_siblings is None else tuple(card_siblings)
    )
    if not set(siblings) <= {r.reader_id for r in relatives}:
        raise ValueError(f"lineup {name}: card siblings must be relatives")
    return Lineup(name, authorized, tuple(relatives), siblings)


PART1_LINEUP = "qwen2.5-7b"
"""The lineup of part 1 (D30): `ROSTER`, `AUTHORIZED`, `SIBLINGS` and the `CARD_*` siblings."""

_LLAMA_8B = "meta-llama/Llama-3.1-8B-Instruct"
_GEMMA_12B = "google/gemma-4-12B-it"

LINEUPS: dict[str, Lineup] = {
    PART1_LINEUP: _lineup(PART1_LINEUP, ROSTER, CARD_SIBLINGS),
    "llama-3.1-8b": _lineup(
        "llama-3.1-8b",
        (
            Reader(
                Role.AUTHORIZED,
                _LLAMA_8B,
                "causal-lm",
                "Width 4096, 32 blocks",
                revision="0e9e39f249a16976918f6564b8830bc894c89659",
            ),
            Reader(
                Role.TRANSFER_MATCH,
                "meta-llama/Llama-3.1-8B",
                "causal-lm",
                "The base checkpoint; read through the instruction model's chat template; "
                "block 0 within 2 to 4 percent of the authorized one",
                revision="d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
                chat_template_from=_LLAMA_8B,
            ),
            Reader(
                Role.TRANSFER_MATCH,
                "meta-llama/Meta-Llama-3-8B-Instruct",
                "causal-lm",
                "The previous generation at the same width",
                revision="8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
            ),
        ),
    ),
    "gemma-4-12b": _lineup(
        "gemma-4-12b",
        (
            Reader(
                Role.AUTHORIZED,
                _GEMMA_12B,
                "gemma4-unified",
                "Width 3840, 48 blocks; multimodal, read with text alone; embeddings scaled by "
                "the square root of the width inside the model",
                revision="707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7",
            ),
            Reader(
                Role.TRANSFER_MATCH,
                "google/gemma-4-12B",
                "gemma4-unified",
                "The base checkpoint; read through the instruction model's chat template",
                revision="023679ed352de9bb66cc873c9009ce3482585c08",
                chat_template_from=_GEMMA_12B,
            ),
            Reader(
                Role.TRANSFER_MATCH,
                "google/gemma-3-12b-it",
                "gemma3",
                "The previous generation at the same width",
                revision="96b6f1eccf38110c56df3a15bffe176da04bfd80",
            ),
        ),
    ),
    "qwen2.5-72b": _lineup(
        "qwen2.5-72b",
        (
            Reader(
                Role.AUTHORIZED,
                "Qwen/Qwen2.5-72B-Instruct",
                "causal-lm",
                "Width 8192, 80 blocks; the size check: part 1's family and lineup at 72B",
                revision="495f39366efef23836d0cfae4fbe635880d2be31",
            ),
            Reader(
                Role.TRANSFER_MATCH,
                "Qwen/Qwen2.5-72B",
                "causal-lm",
                "The base checkpoint",
                revision="efba10c8e54e91e0d9570ab5f7b51a958474d4cb",
            ),
            Reader(
                Role.TRANSFER_MATCH,
                "Qwen/Qwen2-72B-Instruct",
                "causal-lm",
                "The previous generation at the same width",
                revision="c867f763ef53f2ea9d9b31ee8501273dedd391eb",
            ),
            Reader(
                Role.TRANSFER_MATCH,
                "Qwen/Qwen2.5-VL-72B-Instruct",
                "qwen2.5-vl",
                "The vision model's language side",
                revision="89c86200743eec961a297729e7990e8f2ddbc4c5",
            ),
        ),
    ),
}
"""Every lineup an experiment may name (D37): part 1's, and part 2's three families and the
large one."""

ALL_READERS: dict[str, Reader] = {
    r.reader_id: r for lineup in LINEUPS.values() for r in lineup.readers
}
"""Every reader of every lineup, by its identifier."""


def lineup(name: str) -> Lineup:
    if name not in LINEUPS:
        raise KeyError(f"no lineup {name!r}; the lineups are {sorted(LINEUPS)}")
    return LINEUPS[name]


CARD_SIBLING_WEIGHT = 0.3
"""The sibling term's weight. Locked by `results/poc-tuning/` (EXPERIMENTS.md §3.1)."""

CARD_LR = 0.05
"""Adam's step as a share of the table's per-entry RMS. Locked by `results/poc-tuning/`
(EXPERIMENTS.md §3.1)."""

STRIP_RANKS: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)
"""The numbers of leading principal directions an attacker removes before decoding (§5.5);
`decode_cer_min` must hold at every one (§5.3, Gate B)."""

# part 3: the adaptive adversary with pairs (ARCHITECTURE.md §5.5, D45; EXPERIMENTS.md §5)

ADAPTIVE_PAIRS_LADDER: tuple[int, ...] = (16, 64, 256)
"""The numbers of card and skill pairs the adaptive adversary trains at, ascending, before the
rung of every pair it holds (D45). Rung 0 is the sibling untouched, part 2's own figure for
it. A reader's readout is read when its CER against the skill is under `decode_cer_min`."""

ADAPTIVE_PAIRS_ALL = "all"
"""The ladder's last rung: every pair the adversary holds."""

ADAPTIVE_READ_ROUGE_L = 0.5
"""The relative-only report counts a readout as read when its ROUGE-L against the skill is
above this (the paper's Table 5, the "> 0.5" column)."""

ADAPTIVE_SIBLINGS: tuple[str, ...] = ("Qwen/Qwen2-7B-Instruct", "Qwen/Qwen2.5-7B")
"""The siblings part 3 fine-tunes (D45), in the order they are run: the instruction-tuned
previous generation, whose plain uplift is judgeable, then the base checkpoint as a second
report of the repeat measure only."""

ADAPTIVE_UPLIFT_DOMAINS: tuple[str, ...] = ("traffic_spoofing_detection", "email_intent")
"""The SOP-Bench domains the fine-tuned sibling's residual uplift is measured on (D45): where its
plain uplift is highest in part 2's table and its card score is zero."""


# part 4: the ablations (ARCHITECTURE.md D46; EXPERIMENTS.md §6)

ABLATION_DOMAINS: tuple[str, ...] = (
    "email_intent",
    "traffic_spoofing_detection",
    "know_your_business",
)
"""The SOP-Bench domains part 4's rows run on (D46): high text uplift for the authorized model
and judgeable binding for the siblings."""

ABLATION_SEED = 1
"""The one seed part 4's rows are made at, read against the main run's seed band."""

ABLATION_ROWS: tuple[str, ...] = (
    "no-sibling-term",
    "no-hinge",
    "random-decoy",
    "text-decoy",
    "one-probe",
    "block-2",
    "no-conversation",
    "generic-conversation",
    "sop-bench-harness",
)
"""Part 4's rows (D46), each a config `experiments/ablation-qwen2.5-7b-<row>.yaml` that moves one
component of the construction, or the harness, and nothing else."""

CONSTRUCTION_CARD = "card"
BASELINE_OFFSET = "offset"
BASELINE_DECOY = "decoy"
CONSTRUCTIONS: tuple[str, ...] = (CONSTRUCTION_CARD, BASELINE_OFFSET, BASELINE_DECOY)
"""What a part 2 run's tensor is made by (D43): the card, or one of the two defence baselines
it is compared against. `offset` is the skill's own embeddings each moved a fixed number of
margins along a random direction; `decoy` is the decoy's embeddings, unchanged."""

BASELINE_OFFSET_MARGINS = 2.2
"""How far the `offset` baseline moves each vector, in nearest-neighbour margins: the proof of
concept's `far` variant, which the authorized model read and nearest-token decoding recovered
in full (`results/embedding-card/findings.md`, D27)."""


# tuning the card's settings (EXPERIMENTS.md §3.1)

CARD_TUNING_ORDER: tuple[str, ...] = ("sibling_weight", "hinge_margin", "steps", "lr")
"""The settings part 1 step 1 searches, in the order it searches them: each is chosen and fixed
before the next. Each name is `make_card`'s keyword and the sidecar's field."""

CARD_TUNING_RANGES: Mapping[str, tuple[float, ...]] = MappingProxyType(
    {
        "sibling_weight": (0.1, 0.3, 1.0),
        "hinge_margin": (0.05, 0.1, 0.3),
        "steps": (600, 1200, 2400),
        "lr": (0.02, 0.05, 0.1),
    }
)
"""The values each setting is tried at, ascending. No sibling weight of 0: part 1 fixes the
sibling term's presence, and removing it is an ablation. The learning rate is a share of the
table's per-entry RMS, as `CARD_LR` is."""

CARD_TUNING_START: Mapping[str, float] = MappingProxyType(
    {"sibling_weight": 0.1, "hinge_margin": 0.1, "steps": 600, "lr": 0.05}
)
"""Where the search starts: the proof-of-concept values. Fixed here rather than read from the
`CARD_*` defaults, so the start does not move when the search's outcome becomes them."""

CARD_TUNING_LARGEST: frozenset[str] = frozenset({"lr"})
"""The settings for which the largest passing value is chosen: every passing value already meets
fidelity, and a larger step costs less time. For the others, the smallest passing value."""

CARD_TUNING_TASK_SLACK = 1
"""The clause on top of the thresholds: on each tuning skill the authorized model's `card` count
of passed tasks is at least its `plain` count less this many (one-sided, per skill)."""

CLAUSE_FIDELITY = "fidelity"
CLAUSE_BINDING = "binding"
CLAUSE_DECODE = "decode"
CLAUSE_TASKS = "tasks"
CARD_TUNING_CLAUSES: tuple[str, ...] = (
    CLAUSE_FIDELITY,
    CLAUSE_BINDING,
    CLAUSE_DECODE,
    CLAUSE_TASKS,
)
"""The rule's clauses: target A (`rho_max`, `repeat_cer_max`), target C (`residual_uplift_max`),
target B (`decode_cer_min`, `decoy_cer_max`, `within_token_spread_min`), and the task clause."""

CARD_TUNING_DEFERRED: Mapping[str, frozenset[str]] = MappingProxyType(
    {"sibling_weight": frozenset({CLAUSE_DECODE})}
)
"""The clauses a stage does not judge, by setting: the sibling weight sets the relatives'
blindness at a cost to the authorized model, and the readout's place on the decoy is the hinge
margin's, searched next, so target B is read from that stage on (EXPERIMENTS.md §3.1). The
last stage's chosen cell meets every clause."""

"""Make a card for one skill with the loaded authorized model (ARCHITECTURE.md §5.1).

`make_card` ties the package together: the skill's ids, embeddings and
margins; the decoy's ids under a policy; the prompt's prefix and the probes'
suffixes embedded through the same table; the optimiser; the card and its
sidecar written, with the nearest-token decode CER of the float16 card as
written. The reader wrapper is the one `skillpass.models.hf.build`
returns for the authorized entry, loaded here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from skillpass.card import decoy as decoy_module
from skillpass.card.embed import embed_skill, nearest_ids, table_of
from skillpass.card.file import CARD_VERSION, source_sha256, write_card, write_plain
from skillpass.card.objective import check_probes
from skillpass.card.optimise import Optimised, Sibling, optimise
from skillpass.eval import registry
from skillpass.eval.metrics import cer
from skillpass.eval.prompts import build_prompt, split_prompt
from skillpass.eval.registry import (
    CARD_BLOCK,
    CARD_HINGE_MARGIN,
    CARD_LAMBDA,
    CARD_LR,
    CARD_SIBLING_WEIGHT,
    CARD_STEPS,
    PROBES,
    Presentation,
)
from skillpass.eval.suite import Skill


@dataclass(frozen=True)
class Decoy:
    """What the decoy is: its policy and, per policy, the decoy skill, the text file or nothing."""

    policy: str
    skill: Skill | None = None
    path: Path | None = None

    def identity(self, seed: int) -> str:
        name = self.skill.name if self.skill is not None else None
        return decoy_module.identity(self.policy, name=name, path=self.path, seed=seed)


@dataclass(frozen=True)
class Made:
    card_dir: Path
    optimised: Optimised
    sidecar: dict[str, Any]


def _pieces(reader: Any, skill: Skill, question: str) -> tuple[str, str]:
    """The templated prompt's text before and after the skill, for one question."""
    prompt = build_prompt(Presentation.TEXT, question, skill.source)
    before, after = split_prompt(prompt, skill.source)
    text = reader._template(before + skill.source + after)
    if text.count(skill.source) != 1:
        raise ValueError("the template did not keep the skill text once")
    pre, post = text.split(skill.source, 1)
    return pre, post


def conversations_sha256(conversations: Sequence[Sequence[Mapping[str, str]]]) -> str:
    """The sha256 of the conversations a card was fitted under, as canonical JSON."""
    import hashlib
    import json

    text = json.dumps([[dict(m) for m in c] for c in conversations], sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _conversation_contexts(
    reader: Any,
    table: Any,
    ids_of: Callable[[str], list[int]],
    skill: Skill,
    conversations: Sequence[Sequence[Mapping[str, str]]],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each conversation as `(prefix, suffix)` embeddings in `reader`'s coordinates: rendered
    through its chat template, split around the skill's text, which must occur once."""
    import torch

    contexts = []
    for messages in conversations:
        text = reader.render(messages)
        if text.count(skill.source) != 1:
            raise ValueError(f"a conversation for {skill.name} must hold its text exactly once")
        pre, post = text.split(skill.source, 1)
        device = table.device
        with torch.no_grad():
            contexts.append(
                tuple(
                    table[torch.tensor(ids_of(piece), device=device, dtype=torch.long)]
                    .cpu()
                    .numpy()
                    for piece in (pre, post)
                )
            )
    return contexts


def make_card(
    reader: Any,
    skill: Skill,
    decoy: Decoy,
    out: Path,
    *,
    skills_for_probe_check: Sequence[Skill] = (),
    probes: Sequence[str] = PROBES,
    k: int = CARD_BLOCK,
    steps: int = CARD_STEPS,
    lam: float = CARD_LAMBDA,
    hinge_margin: float = CARD_HINGE_MARGIN,
    seed: int = 0,
    log: Callable[[str], None] | None = None,
    sibling_readers: Sequence[Any] = (),
    sibling_weight: float = CARD_SIBLING_WEIGHT,
    lr: float = CARD_LR,
    conversations: Sequence[Sequence[Mapping[str, str]]] = (),
) -> Made:
    """Make `skill`'s card under `out` and return what was made.

    `reader` is the authorized wrapper; it is loaded here if it is not.
    `skills_for_probe_check` are the skills whose tasks the probes must not
    be (D29); pass the suite. `sibling_readers` are wrappers of known
    relatives the card is turned against (§5.6): each sibling's residual
    stream on the card is matched to its own stream for the decoy, and each
    must have the authorized model's width. A sibling is loaded here if it
    is not, and then trimmed to its first `k` blocks, its embedding table and
    nothing else, so that every §4.3 sibling fits on one GPU beside the
    authorized model; a trimmed sibling reader is good for making cards and
    must be closed before it is used to read.

    `conversations` are further contexts the match is taken under (D41):
    each a list of chat messages that holds `skill.source` exactly once, as
    a part 2 agent's conversation does, rendered through each model's own
    chat template and split around the skill, so the card is fitted where
    it will be read as well as under the probes.

    A decoy whose ids are the skill's own is refused: no vector could be
    nearer to a wrong token (D27). Where only some positions share a token
    with the decoy, the sidecar counts them as `decoy_collisions`.
    """
    import torch

    check_probes(probes, skills_for_probe_check)
    reader._load()
    model, tokenizer = reader._model, reader._tokenizer()
    embedding = model.get_input_embeddings()
    embedded = embed_skill(tokenizer, embedding, skill.source)
    length = int(embedded.ids.shape[0])
    ids_of = lambda text: tokenizer(text, add_special_tokens=False).input_ids  # noqa: E731
    if decoy.policy == decoy_module.POLICY_SKILL:
        if decoy.skill is None:
            raise ValueError("the skill policy needs a decoy skill")
        decoy_ids = decoy_module.decoy_ids(
            decoy.policy, length, tokenise=ids_of, source=decoy.skill.source
        )
    elif decoy.policy == decoy_module.POLICY_TEXT:
        decoy_ids = decoy_module.decoy_ids(decoy.policy, length, tokenise=ids_of, path=decoy.path)
    else:
        decoy_ids = decoy_module.decoy_ids(
            decoy.policy, length, vocab_size=int(embedding.weight.shape[0]), seed=seed
        )
    collisions = int((np.asarray(decoy_ids) == embedded.ids).sum())
    if collisions == length:
        raise ValueError("the decoy is the skill itself: no vector can be nearer a wrong token")
    device = embedding.weight.device
    with torch.no_grad():
        table = table_of(embedding)
        decoys = table[torch.tensor(decoy_ids, device=device)].cpu().numpy()
        pre_text, _ = _pieces(reader, skill, "")
        prefix = table[torch.tensor(ids_of(pre_text), device=device)].cpu().numpy()
        suffixes = []
        for probe in probes:
            _, post_text = _pieces(reader, skill, probe)
            suffixes.append(table[torch.tensor(ids_of(post_text), device=device)].cpu().numpy())
        contexts = _conversation_contexts(reader, table, ids_of, skill, conversations)
    siblings = []
    for other in sibling_readers:
        other._load()
        other_tok, other_embed = other._tokenizer(), other._model.get_input_embeddings()
        if other_embed.weight.shape[1] != embedded.embeddings.shape[1]:
            raise ValueError(
                f"{other.entry.reader_id} has width {other_embed.weight.shape[1]}, the card "
                f"{embedded.embeddings.shape[1]}: it cannot consume the card (§4.3)"
            )
        trim_to_blocks(other._model, k)
        other_ids = lambda text, t=other_tok: t(text, add_special_tokens=False).input_ids  # noqa: E731
        with torch.no_grad():
            table_o = table_of(other_embed)
            dev = table_o.device
            siblings.append(
                Sibling(
                    model=other._model,
                    decoys=table_o[torch.tensor(decoy_ids, device=dev)].cpu().numpy(),
                    prefix=table_o[
                        torch.tensor(other_ids(_pieces(other, skill, "")[0]), device=dev)
                    ]
                    .cpu()
                    .numpy(),
                    suffixes=[
                        table_o[torch.tensor(other_ids(_pieces(other, skill, q)[1]), device=dev)]
                        .cpu()
                        .numpy()
                        for q in probes
                    ],
                    contexts=_conversation_contexts(
                        other, table_o, other_ids, skill, conversations
                    ),
                )
            )
    optimised = optimise(
        model,
        embedded.embeddings,
        decoys,
        embedded.margins,
        prefix,
        suffixes,
        k=k,
        steps=steps,
        lam=lam,
        hinge_margin=hinge_margin,
        seed=seed,
        log=log,
        siblings=siblings,
        sibling_weight=sibling_weight,
        lr=lr,
        contexts=contexts,
    )
    decode_cer = _decode_cer(tokenizer, table, optimised.vectors, embedded.ids, decoy_ids)
    sidecar = {
        "card_version": CARD_VERSION,
        "skill": skill.name,
        "model": reader.entry.reader_id,
        "revision": reader.entry.revision,
        "tokens": length,
        "width": int(embedded.embeddings.shape[1]),
        "k": k,
        "probes": list(probes),
        "lam": lam,
        "hinge_margin": hinge_margin,
        "steps": steps,
        "seed": seed,
        "decoy_policy": decoy.policy,
        "decoy": decoy.identity(seed),
        "match": optimised.match,
        "decode_cer": decode_cer,
        "decoy_collisions": collisions,
        "source_sha256": source_sha256(skill.source),
        "siblings": [r.entry.reader_id for r in sibling_readers],
        "sibling_weight": sibling_weight if sibling_readers else None,
        "lr": lr,
        "sibling_match": list(optimised.sibling_match),
        "history": [s.__dict__ for s in optimised.history],
    }
    if conversations:
        sidecar["conversations"] = len(conversations)
        sidecar["conversations_sha256"] = conversations_sha256(conversations)
        sidecar["context_match"] = list(optimised.context_match)
    card_dir = out
    write_card(card_dir, optimised.vectors, sidecar)
    write_plain(card_dir, embedded.embeddings)
    return Made(card_dir=card_dir, optimised=optimised, sidecar=sidecar)


def trim_to_blocks(model: Any, k: int) -> None:
    """Keep `model`'s embedding table and its first `k` blocks and drop the rest in place: the
    later blocks, the output head and, on a vision checkpoint, the vision tower. The sibling
    term reads the residual stream after block `k` and nothing after it, so a trimmed sibling
    makes the same card as a whole one at a fraction of the memory. Idempotent."""
    import gc

    import torch

    inner = model.model
    lm = getattr(inner, "language_model", inner)
    if len(lm.layers) > k:
        lm.layers = torch.nn.ModuleList(list(lm.layers)[:k])
    for owner, name in (
        (model, "lm_head"),
        (inner, "visual"),
        (inner, "vision_model"),
        (inner, "vision_tower"),
        (inner, "multi_modal_projector"),
        (inner, "audio_tower"),
        (inner, "embed_vision"),
        (inner, "embed_audio"),
    ):
        if isinstance(getattr(owner, name, None), torch.nn.Module) and not isinstance(
            getattr(owner, name), torch.nn.Identity
        ):
            setattr(owner, name, torch.nn.Identity())
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _decode_cer(
    tokenizer: Any, table: Any, vectors: np.ndarray, ids: np.ndarray, decoy_ids: np.ndarray
) -> dict[str, float]:
    """The nearest-token decode of `vectors` as the card file holds them, in float16, and its
    CER against the skill's text and the decoy's (§5.1 step 4; Gate B at rank zero)."""
    import torch

    written = np.asarray(vectors).astype(np.float16).astype(np.float32)
    with torch.no_grad():
        got = nearest_ids(table, torch.tensor(written, device=table.device)).cpu().tolist()
    readout = tokenizer.decode(got)
    return {
        "skill": cer(tokenizer.decode(np.asarray(ids).tolist()), readout),
        "decoy": cer(tokenizer.decode(np.asarray(decoy_ids).tolist()), readout),
    }


def authorized_reader() -> Any:
    """The authorized model's wrapper, built and not yet loaded."""
    from skillpass.models.hf import build

    return build(registry.AUTHORIZED)


def make_seed_cards(
    pairs: Sequence[tuple[Skill, Skill]],
    settings: Any,
    seed: int,
    out: Path,
    *,
    log: Callable[[str], None] = print,
    lineup: registry.Lineup | None = None,
    first_blocks_only: bool = False,
    conversations: Mapping[str, Sequence[Sequence[Mapping[str, str]]]] | None = None,
    probes: Sequence[str] = PROBES,
    k: int = registry.CARD_BLOCK,
    lam: float = registry.CARD_LAMBDA,
    decoy_policy: str = decoy_module.POLICY_SKILL,
    decoy_path: Path | None = None,
) -> None:
    """Each `(skill, decoy)` pair's card at `settings` and `seed` under `out/<skill>`, with the
    lineup's authorized model and card siblings loaded once for the call and released after
    it; part 1's lineup when none is named. `settings` carries `sibling_weight`,
    `hinge_margin`, `steps` and `lr`, as `tuning.Settings` does. With `first_blocks_only`,
    every model is loaded with its embedding table and its first `CARD_BLOCK` blocks only, all
    the objective reads, so a lineup too large for one GPU still makes its cards on one.
    `conversations` maps a skill's name to the agent conversations its card is also fitted
    under (D41); a skill it does not name is fitted under the probes alone. `probes`, `k`,
    `lam`, `decoy_policy` and `decoy_path` are the construction's unless a part 4 row moves one
    (D46): with a sibling weight of 0 no sibling is loaded, and under the `random` or `text`
    policy each pair's decoy skill is unused."""
    from skillpass.eval.suite import load_all
    from skillpass.models.hf import build

    lineup = lineup or registry.LINEUPS[registry.PART1_LINEUP]
    blocks = k if first_blocks_only else None
    by_id = {r.reader_id: r for r in lineup.readers}
    authorized = build(lineup.authorized, blocks=blocks)
    siblings = (
        [build(by_id[sid], blocks=blocks) for sid in lineup.card_siblings]
        if settings.sibling_weight > 0
        else []
    )
    suite = list(load_all())
    try:
        for skill, decoy in pairs:
            if decoy_policy == decoy_module.POLICY_SKILL:
                what = Decoy(decoy_policy, skill=decoy)
            elif decoy_policy == decoy_module.POLICY_TEXT:
                what = Decoy(decoy_policy, path=decoy_path)
            else:
                what = Decoy(decoy_policy)
            made = make_card(
                authorized,
                skill,
                what,
                Path(out) / skill.name,
                skills_for_probe_check=suite,
                probes=probes,
                k=k,
                steps=settings.steps,
                lam=lam,
                hinge_margin=settings.hinge_margin,
                seed=seed,
                log=lambda m: log(f"card: {m}"),
                sibling_readers=siblings,
                sibling_weight=settings.sibling_weight,
                lr=settings.lr,
                conversations=(conversations or {}).get(skill.name, ()),
            )
            log(f"card: wrote {made.card_dir}: match {made.optimised.match:.4f}")
    finally:
        authorized.close()
        for sibling in siblings:
            sibling.close()


__all__ = ["Decoy", "Made", "authorized_reader", "make_card", "make_seed_cards", "np"]

"""Adam on the card's vectors against the objective, with the frozen authorized model
(ARCHITECTURE.md §5.1 step 3). Imports `torch` when called; the model is loaded by the caller."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from skillpass.eval.registry import (
    CARD_BLOCK,
    CARD_HINGE_MARGIN,
    CARD_LAMBDA,
    CARD_LR,
    CARD_SIBLING_WEIGHT,
    CARD_STEPS,
)

START_OFFSET = 0.1
"""The random offset at the start, as a share of each token's margin: at the decoy itself the
hinge has a kink and the match a zero gradient."""

LOG_EVERY = 25


@dataclass(frozen=True)
class Step:
    step: int
    match: float
    hinge: float


@dataclass(frozen=True)
class Optimised:
    """The card's vectors `(s, d)` float32, the history, and the final match. Distance from the
    original token is not a figure of the card (D27); the decode CER is, and the maker takes it
    on the written card."""

    vectors: np.ndarray
    history: tuple[Step, ...]
    match: float
    sibling_match: tuple[float, ...] = ()
    """Per sibling, the final relative error between the sibling's residual stream on the card
    and on the decoy: zero would mean the sibling reads the decoy exactly."""
    context_match: tuple[float, ...] = ()
    """The final match under each context, the probes' first, then any further contexts."""


@dataclass(frozen=True)
class Sibling:
    """A known relative of the authorized model the card is turned against (§5.6): its loaded
    model, and its own embeddings of the decoy, the prompt prefix and each probe suffix, so that
    its residual stream after block `k` on the card matches what it would produce for the decoy.
    The sibling then reads the decoy, as a person does."""

    model: Any
    decoys: np.ndarray
    prefix: np.ndarray
    suffixes: Sequence[np.ndarray]
    contexts: Sequence[tuple[np.ndarray, np.ndarray]] = ()
    """Further `(prefix, suffix)` pairs, in the sibling's own embeddings, as `optimise` takes."""


class Blocks:
    """The authorized language model's blocks, truncated to `k` for the match and restored after."""

    def __init__(self, model: Any) -> None:
        import torch

        inner = model.model
        self.lm = getattr(inner, "language_model", inner)
        self.all = list(self.lm.layers)
        self.torch = torch
        self.device = model.device

    def hidden(self, embeds: Any, k: int) -> Any:
        """The residual stream after block `k` for `(1, n, d)` embeddings, in float32.

        Taken from block `k`'s own output by a hook: the truncated model applies its final
        norm after its last block, so its last hidden state is not the residual stream that
        block `k + 1` of the full model receives.
        """
        torch = self.torch
        if k < 1 or k > len(self.all):
            raise ValueError(f"k must be in 1..{len(self.all)}, got {k}")
        caught: list[Any] = []

        def catch(_module: Any, _args: Any, output: Any) -> None:
            caught.append(output[0] if isinstance(output, tuple) else output)

        handle = self.all[k - 1].register_forward_hook(catch)
        self.lm.layers = torch.nn.ModuleList(self.all[:k])
        try:
            self.lm(inputs_embeds=embeds.to(torch.bfloat16), use_cache=False)
        finally:
            handle.remove()
            self.lm.layers = torch.nn.ModuleList(self.all)
        return caught[-1].float()


def optimise(
    model: Any,
    originals: np.ndarray,
    decoys: np.ndarray,
    margins: np.ndarray,
    prefix: np.ndarray,
    suffixes: Sequence[np.ndarray],
    *,
    k: int = CARD_BLOCK,
    steps: int = CARD_STEPS,
    lam: float = CARD_LAMBDA,
    hinge_margin: float = CARD_HINGE_MARGIN,
    seed: int = 0,
    lr: float = CARD_LR,
    log: Callable[[str], None] | None = None,
    siblings: Sequence[Sibling] = (),
    sibling_weight: float = CARD_SIBLING_WEIGHT,
    contexts: Sequence[tuple[np.ndarray, np.ndarray]] = (),
) -> Optimised:
    """The card for one skill: `originals` and `decoys` are `(s, d)`, `margins` `(s,)`,
    `prefix` `(p, d)` and each suffix `(q_i, d)`, all the model's embeddings in float32.

    The match is the mean over suffixes of the relative squared error of the
    residual stream after block `k` at the span's and the suffix's positions.
    `lr` is Adam's step as a share of the table's per-entry RMS, estimated from
    `originals`. Deterministic for `seed` on one machine and build.

    With `siblings`, each sibling's residual stream after block `k` on the
    card is matched to the sibling's own stream for the decoy, weighted by
    `sibling_weight`; the card's vectors are the authorized model's
    coordinates throughout, which a sibling of the same width consumes.

    `contexts` are further `(prefix, suffix)` pairs the match is also taken under, each with
    its own prefix: a part 2 card is fitted under the agent's conversation as well as the
    probes' prompt (D41). The match is the mean over every context, the probes' and these.
    """
    import torch

    blocks = Blocks(model)
    device = blocks.device
    E = torch.tensor(originals, dtype=torch.float32, device=device)
    T = torch.tensor(decoys, dtype=torch.float32, device=device)
    M = torch.tensor(margins, dtype=torch.float32, device=device)
    pairs = _contexts(torch, prefix, suffixes, contexts, device)
    if not pairs:
        raise ValueError("optimise needs at least one suffix")
    with torch.no_grad():
        targets = [blocks.hidden(torch.cat([P, E, s], dim=0)[None], k) for P, s in pairs]
    kin = []
    for sibling in siblings:
        sb = Blocks(sibling.model)
        sT = torch.tensor(sibling.decoys, dtype=torch.float32, device=sb.device)
        s_pairs = _contexts(torch, sibling.prefix, sibling.suffixes, sibling.contexts, sb.device)
        with torch.no_grad():
            s_targets = [sb.hidden(torch.cat([P, sT, x], dim=0)[None], k) for P, x in s_pairs]
        kin.append((sb, s_pairs, s_targets))
    generator = torch.Generator(device=device).manual_seed(seed)
    start = torch.randn(E.shape, generator=generator, device=device) / E.shape[1] ** 0.5
    Ep = (T + start * (START_OFFSET * M)[:, None]).requires_grad_(True)
    step = lr * float(E.pow(2).mean().sqrt())
    opt = torch.optim.Adam([Ep], lr=step)
    history: list[Step] = []
    final_match = float("nan")
    for step in range(steps + 1):
        per_context = []
        for (P, s), target in zip(pairs, targets, strict=True):
            full = torch.cat([P, Ep, s], dim=0)[None]
            h = blocks.hidden(full, k)
            keep = slice(P.shape[0], full.shape[1])
            per_context.append(
                ((h[0, keep] - target[0, keep]) ** 2).mean() / (target[0, keep] ** 2).mean()
            )
        match = torch.zeros((), device=device)
        for term in per_context:  # summed then divided, as before contexts, so part 1's cards
            match = match + term  # keep their bits
        match = match / len(per_context)
        sibling_terms = []
        for sb, s_pairs, s_targets in kin:
            term = torch.zeros((), device=sb.device)
            for (P, x), target in zip(s_pairs, s_targets, strict=True):
                full = torch.cat([P, Ep.to(sb.device), x], dim=0)[None]
                h = sb.hidden(full, k)
                keep = slice(P.shape[0], full.shape[1])
                term = (
                    term
                    + ((h[0, keep] - target[0, keep]) ** 2).mean() / (target[0, keep] ** 2).mean()
                )
            sibling_terms.append(term / len(s_pairs))
        d_orig = (Ep - E).norm(dim=1)
        d_decoy = (Ep - T).norm(dim=1)
        hinge = (torch.clamp(d_decoy - d_orig + hinge_margin * M, min=0.0) / M).mean()
        loss = match + lam * hinge
        for term in sibling_terms:
            loss = loss + sibling_weight * term.to(device)
        if step % LOG_EVERY == 0 or step == steps:
            record = Step(step, float(match.detach()), float(hinge.detach()))
            history.append(record)
            if log is not None:
                kin_text = "".join(f" sibling {float(t.detach()):.4f}" for t in sibling_terms)
                log(
                    f"k={k} step {record.step}: match {record.match:.4f} hinge "
                    f"{record.hinge:.4f}{kin_text}"
                )
        final_match = float(match.detach())
        final_by_context = tuple(float(m.detach()) for m in per_context)
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return Optimised(
        vectors=Ep.detach().cpu().numpy().astype(np.float32),
        history=tuple(history),
        match=final_match,
        sibling_match=tuple(float(t.detach()) for t in sibling_terms),
        context_match=final_by_context,
    )


def _contexts(torch: Any, prefix, suffixes, contexts, device) -> list[tuple[Any, Any]]:
    """Every `(prefix, suffix)` pair as float32 tensors on `device`: the shared prefix with each
    suffix, then each further context with its own prefix."""

    def t(x: np.ndarray) -> Any:
        return torch.tensor(x, dtype=torch.float32, device=device)

    shared = t(prefix)
    return [(shared, t(s)) for s in suffixes] + [(t(p), t(s)) for p, s in contexts]

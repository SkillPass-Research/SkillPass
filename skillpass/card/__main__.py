"""Make one card.

python -m skillpass.card --skill <name> --decoy-policy skill --decoy <name> --out <dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from skillpass.card import decoy as decoy_module
from skillpass.card.make import Decoy, authorized_reader, make_card
from skillpass.env import load_dotenv_from_repo_root
from skillpass.eval import registry
from skillpass.eval.registry import CARD_BLOCK, CARD_HINGE_MARGIN, CARD_LAMBDA, CARD_STEPS
from skillpass.eval.suite import load_all


def main(argv=None) -> int:
    load_dotenv_from_repo_root()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skill", required=True)
    p.add_argument("--decoy-policy", choices=decoy_module.POLICIES, default="skill")
    p.add_argument("--decoy", help="the decoy skill's name, or the text file's path")
    p.add_argument("--k", type=int, default=CARD_BLOCK)
    p.add_argument("--steps", type=int, default=CARD_STEPS)
    p.add_argument("--lam", type=float, default=CARD_LAMBDA)
    p.add_argument("--hinge-margin", type=float, default=CARD_HINGE_MARGIN)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--sibling",
        action="append",
        default=None,
        help="a roster reader id the card is turned against (§5.6); may repeat; "
        "default the registry's CARD_DEFAULT_SIBLINGS",
    )
    p.add_argument("--no-sibling", action="store_true", help="turn the card against no relative")
    p.add_argument("--sibling-weight", type=float, default=registry.CARD_SIBLING_WEIGHT)
    p.add_argument("--lr", type=float, default=registry.CARD_LR)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    skills = {s.name: s for s in load_all()}
    if a.skill not in skills:
        print(f"card: no skill {a.skill!r}; the suite has {sorted(skills)}", file=sys.stderr)
        return 2
    if a.decoy_policy == decoy_module.POLICY_SKILL:
        if a.decoy not in skills:
            print(f"card: no decoy skill {a.decoy!r}", file=sys.stderr)
            return 2
        if a.decoy == a.skill:
            print("card: a skill cannot be its own decoy (D27)", file=sys.stderr)
            return 2
        decoy = Decoy(a.decoy_policy, skill=skills[a.decoy])
    elif a.decoy_policy == decoy_module.POLICY_TEXT:
        if not a.decoy:
            print("card: the text policy needs --decoy <path>", file=sys.stderr)
            return 2
        decoy = Decoy(a.decoy_policy, path=Path(a.decoy))
    else:
        decoy = Decoy(a.decoy_policy)
    from skillpass.models.hf import build

    by_id = {r.reader_id: r for r in registry.ROSTER}
    if a.no_sibling:
        a.sibling = []
    elif a.sibling is None:
        a.sibling = list(registry.CARD_DEFAULT_SIBLINGS)
    for sid in a.sibling:
        if sid not in registry.CARD_SIBLINGS:
            print(
                f"card: {sid!r} is not a sibling of the card's width; "
                f"--sibling takes {list(registry.CARD_SIBLINGS)}",
                file=sys.stderr,
            )
            return 2
    made = make_card(
        authorized_reader(),
        skills[a.skill],
        decoy,
        a.out,
        skills_for_probe_check=list(skills.values()),
        k=a.k,
        steps=a.steps,
        lam=a.lam,
        hinge_margin=a.hinge_margin,
        seed=a.seed,
        log=lambda m: print(f"card: {m}", flush=True),
        sibling_readers=[build(by_id[sid]) for sid in a.sibling],
        sibling_weight=a.sibling_weight,
        lr=a.lr,
    )
    print(
        f"card: wrote {made.card_dir}: match {made.optimised.match:.4f}, decode CER "
        f"{made.sidecar['decode_cer']['skill']:.2f} against the skill and "
        f"{made.sidecar['decode_cer']['decoy']:.2f} against the decoy"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

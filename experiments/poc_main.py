"""Part 1, step 2: the main result (EXPERIMENTS.md §3.2).

    uv run python experiments/poc_main.py --config experiments/poc-main.yaml \
        --out results/poc/main --cards cards/poc-main

The run is `skillpass.eval.main_result.run_main`: the tuning search's cell at
the registry's locked settings, one card per skill and seed, each seed read
in one complete embedding run by every reader in the roster and decoded
with the authorized model's public table. Needs the gpu group and a CUDA
GPU. Run it again over the same `--out` to resume: a complete seed is read
back, not remade. Exit code 0 when the table is written, whatever it says;
1 when a seed could not be completed or a card changed under its log; 2 for
a bad config.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from skillpass.env import load_dotenv_from_repo_root
from skillpass.eval.main_result import STATUS_WRITTEN, TABLE_JSON, TABLE_MD, run_main
from skillpass.eval.suite import Skill
from skillpass.eval.tuning import Settings, TuningError, load_tuning_config


def make_cards(pairs: Sequence[tuple[Skill, Skill]], settings: Settings, seed: int, out: Path):
    """Each pair's card at the locked settings and `seed`, with the authorized model and the
    default siblings loaded once for the call and released after it."""
    from skillpass.card.make import make_seed_cards

    make_seed_cards(pairs, settings, seed, out, log=lambda m: print(m, flush=True))


def main(argv=None) -> int:
    load_dotenv_from_repo_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="the main-result config")
    parser.add_argument("--out", type=Path, required=True, help="the results directory")
    parser.add_argument("--cards", type=Path, required=True, help="where the tensors go")
    args = parser.parse_args(argv)
    try:
        config = load_tuning_config(args.config)
    except TuningError as error:
        print(f"main: {error}", file=sys.stderr)
        return 2
    from skillpass.card.table import authorized_decode_table

    result = run_main(
        config,
        args.out,
        args.cards,
        make_cards=make_cards,
        decode_table=authorized_decode_table,
        log=lambda m: print(m, flush=True),
    )
    if result["status"] != STATUS_WRITTEN:
        print(f"main: stopped, no table: {result['status']}: {result['detail']}", file=sys.stderr)
        return 1
    print(f"main: wrote {args.out / TABLE_JSON} and {args.out / TABLE_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

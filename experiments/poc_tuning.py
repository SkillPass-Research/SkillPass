"""Part 1, step 1: the sequential search over the card's four settings (EXPERIMENTS.md §3.1).

    uv run python experiments/poc_tuning.py --config experiments/poc-tuning.yaml \
        --out results/poc-tuning --cards cards/poc-tuning

The search is `skillpass.eval.tuning.search`; this file wires it to the real
pieces. Cards are made with the authorized model turned against the
registry's `CARD_DEFAULT_SIBLINGS`, all loaded for one seed's cards and
released before the readers load; each seed of each cell is read by every
reader in the roster; the decode uses the authorized model's public table,
fetched once.
Needs the gpu group and a CUDA GPU. Run it again over the same `--out` to
resume: a complete cell is read back, not remade. With `--refresh` no card
is made and no reader runs: every measured cell's runs are rebuilt from
their logs, their cards are decoded again where the tensors are on disk
and match the manifest, and the table's figures are read again, with its
verdicts, reasons and proposal kept; it brings a finished search's
evidence up to the current measures. Exit code 0 when the table is
written, whatever it found; 2 for a bad config.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from skillpass.env import load_dotenv_from_repo_root
from skillpass.eval.suite import Skill
from skillpass.eval.tuning import (
    STATUS_CHOSEN,
    Settings,
    TuningError,
    load_tuning_config,
    refresh,
    search,
)


def make_cards(pairs: Sequence[tuple[Skill, Skill]], settings: Settings, seed: int, out: Path):
    """Each pair's card at `settings` and `seed`, with the authorized model and the default
    siblings loaded once for the call and released after it."""
    from skillpass.card.make import make_seed_cards

    make_seed_cards(pairs, settings, seed, out, log=lambda m: print(m, flush=True))


def main(argv=None) -> int:
    load_dotenv_from_repo_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="the tuning config")
    parser.add_argument("--out", type=Path, required=True, help="the results directory")
    parser.add_argument("--cards", type=Path, required=True, help="where the tensors go")
    parser.add_argument(
        "--chosen-table",
        action="store_true",
        help="write the chosen cell's table, each skill and pooled, into <out>/chosen/, "
        "running nothing",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="rebuild the cells' reports and decodes and rewrite the table's figures, judging "
        "nothing",
    )
    args = parser.parse_args(argv)
    try:
        config = load_tuning_config(args.config)
    except TuningError as error:
        print(f"tuning: {error}", file=sys.stderr)
        return 2
    from skillpass.card.table import authorized_decode_table

    if args.chosen_table:
        from skillpass.eval.main_result import CHOSEN_DIR, chosen_table

        try:
            chosen_table(config, args.out)
        except ValueError as error:
            print(f"tuning: {error}", file=sys.stderr)
            return 2
        print(f"tuning: wrote {args.out / CHOSEN_DIR}/table.json and table.md")
        return 0
    if args.refresh:
        refresh(
            config,
            args.out,
            args.cards,
            decode_table=authorized_decode_table,
            log=lambda m: print(m, flush=True),
        )
        print(f"tuning: refreshed {args.out}/tuning.json and summary.md")
        return 0

    result = search(
        config,
        args.out,
        args.cards,
        make_cards=make_cards,
        decode_table=authorized_decode_table,
        log=lambda m: print(m, flush=True),
    )
    if result["status"] == STATUS_CHOSEN:
        print(f"tuning: chosen {result['chosen']}; the proposed diff is in {args.out}")
    else:
        print(f"tuning: stopped, nothing proposed: {result['status']}: {result['detail']}")
    print(f"tuning: wrote {args.out}/tuning.json and summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())

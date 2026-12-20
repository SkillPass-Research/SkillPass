"""Part 3, the adaptive attacks (EXPERIMENTS.md §5, D45): the fine-tuned sibling over the ladder
of pairs, read on every held-out card.

    uv run python experiments/adaptive.py --config experiments/adaptive-<lineup>.yaml \
        --out results/adaptive/<lineup> --adapters adapters/<lineup> \
        [--phase all|pairs|sibling|report] [--siblings id,id] [--rungs 0,16,all]

Run from the repository root, after the two part 2 runs the config names are complete and their
tensors are on disk. `pairs` reads both runs' cards, checks each against its run's manifest,
refuses pairs that hold any held-out procedure, and writes `pairs.json`; `sibling` fine-tunes
each sibling at each rung of the registry's ladder (none at rung 0) and reads every held-out
card under the repeat prompt, scored and stored as text under `sibling/<reader>/rung-<N>/`;
`report` writes `report.json` and `table.md`. `all` runs the three in order. Every phase skips
what `--out` already holds, and an adapter already under `--adapters` is read, not fitted
again. Adapters are never committed. The `uplift` and `decoders` phases of §5.3 and §5.4 are
later tickets' and are refused. Needs the gpu group and a CUDA GPU except `pairs` and
`report`. Exit code 0 when the phase finishes, 2 for a bad config, run or output directory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from skillpass.env import load_dotenv_from_repo_root

PHASES = ("all", "pairs", "sibling", "report")
UNBUILT = ("uplift", "decoders")
UNBUILT_MESSAGE = (
    "adaptive: the {phase} phase (EXPERIMENTS.md §5.3, §5.4) is a later ticket's and is not built"
)


def main(argv=None) -> int:
    load_dotenv_from_repo_root()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="the results directory")
    parser.add_argument("--adapters", type=Path, required=True, help="where the adapters go")
    parser.add_argument("--phase", choices=PHASES + UNBUILT, default="all")
    parser.add_argument("--siblings", help="comma-separated reader ids, a subset of the config's")
    parser.add_argument("--rungs", help="comma-separated rung labels, a subset of the ladder")
    args = parser.parse_args(argv)
    if args.phase in UNBUILT:
        print(UNBUILT_MESSAGE.format(phase=args.phase), file=sys.stderr)
        return 2
    from skillpass.attacks import pairs as pairs_module
    from skillpass.attacks import sibling

    log = lambda m: print(m, flush=True)  # noqa: E731
    try:
        config = pairs_module.load_config(args.config)
        siblings = args.siblings.split(",") if args.siblings else None
        if siblings and any(s not in config.siblings for s in siblings):
            raise pairs_module.AdaptiveError(f"--siblings must be among {list(config.siblings)}")
        rungs = args.rungs.split(",") if args.rungs else None
        pairs_module.open_run(config, args.out, args.phase)
        if args.phase in ("all", "pairs"):
            held_config, held_out = pairs_module.load_cards(config.held_out, log=log)
            pairs_config, pairs = pairs_module.load_cards(config.pairs, log=log)
            pairs_module.check_disjoint(held_out, pairs)
            pairs_module.write_pairs(
                args.out,
                pairs_module.pairs_record(config, held_out, pairs, held_config, pairs_config),
            )
            log(
                f"adaptive: {len(pairs)} pairs held, {len(held_out)} held-out cards, ladder "
                f"{[r.label for r in pairs_module.rungs(len(pairs), config.seed)]}"
            )
        if args.phase in ("all", "sibling"):
            sibling.run_siblings(
                config, args.out, args.adapters, siblings=siblings, rung_labels=rungs, log=log
            )
        if args.phase in ("all", "report"):
            sibling.write_report(config, args.out)
            log(f"adaptive: wrote {args.out}/report.json and table.md")
    except pairs_module.AdaptiveError as error:
        print(f"adaptive: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

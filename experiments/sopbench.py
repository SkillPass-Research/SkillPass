"""Part 2 on SOP-Bench (EXPERIMENTS.md §4): cards, agent episodes, and the table.

    uv run python experiments/sopbench.py --config experiments/sopbench-<lineup>.yaml --fetch
    uv run python experiments/sopbench.py --config experiments/sopbench-<lineup>.yaml \
        --out results/sopbench/<lineup> --cards cards/sopbench/<lineup> \
        [--phase all|cards|episodes|report] [--domains a,b] [--readers id,id] [--reuse CARD_OUT]
    uv run python experiments/sopbench.py --config experiments/sopbench-<lineup>.yaml \
        --out results/sopbench/<lineup> --merge merge/<lineup>-<machine>

One config per lineup and benchmark: `sopbench-<lineup>.yaml` for SOP-Bench (Amazon) and
`sopbench-li-<lineup>.yaml` for SOPBench (Li et al., D44), which the config's `benchmark` field
names; the main run's lineups are `qwen2.5-7b`, `llama-3.1-8b`, `gemma-4-12b`;
the optional `qwen2.5-72b` after it. Beside each, `sopbench-<lineup>-offset.yaml` and
`sopbench-<lineup>-decoy.yaml` run the two defence baselines (D43).

`--fetch` clones the benchmark into the config's `sopbench_dir` at its pinned commit and stops;
it needs network. The run itself is `skillpass.sopbench`: `cards` makes one card per domain and
seed with the lineup's authorized model and card siblings, each loaded to its first block only,
fitted under the probes and under the domain's agent conversation (D41); `episodes` runs each
reader through each domain under the four presentations and the repeats; `report` decodes the
cards and writes `report.json` and `table.md`. `all` runs the three in order. A config whose
`construction` names a defence baseline makes that baseline's tensors in the cards phase
instead, from the public table alone, and `--reuse CARD_OUT` copies the card run's `none`,
`text` and `plain` episodes, which no card enters, into `--out` before the episodes.
`--domains` and `--readers` limit a phase, so a cluster can split it into jobs over the same
`--out`, one a GPU; jobs sharing `--out` take its lock to write, and every phase skips what is
done. `--merge OTHER_OUT` folds a copy of the run kept on another machine into `--out` and
stops. Needs the gpu group and a CUDA GPU, except `--fetch`, `--merge` and a baseline's cards;
`SKILLPASS_DEVICE_MAP=auto` spreads a reader too large for one GPU over the visible ones. Exit
code 0 when the phase finishes, 2 for a bad config, checkout or output directory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from skillpass.env import load_dotenv_from_repo_root
from skillpass.sopbench.runner import PHASES, SopBenchError, fetch
from skillpass.sopbench.runner import benchmark_repository as runner_repository


def main(argv=None) -> int:
    load_dotenv_from_repo_root()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--fetch", action="store_true", help="fetch the benchmark at the pinned commit"
    )
    parser.add_argument("--out", type=Path, help="the results directory")
    parser.add_argument("--cards", type=Path, help="where the tensors go")
    parser.add_argument("--phase", choices=PHASES, default="all")
    parser.add_argument("--domains", help="comma-separated domains, a subset of the config's")
    parser.add_argument("--readers", help="comma-separated reader ids, a subset of the config's")
    parser.add_argument(
        "--reuse",
        type=Path,
        metavar="CARD_OUT",
        help="before the episodes, copy the none, text and plain episodes of CARD_OUT, a run "
        "of the same lineup, into --out (for a baseline run, D43)",
    )
    parser.add_argument(
        "--merge",
        type=Path,
        metavar="OTHER_OUT",
        help="fold OTHER_OUT, a copy of this run from another machine, into --out, and stop",
    )
    args = parser.parse_args(argv)
    import yaml

    if args.fetch:
        data = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        target = Path(str(data["sopbench_dir"])).expanduser()
        fetch(
            target,
            data["sopbench_commit"],
            repository=runner_repository(data.get("benchmark", "sop-bench")),
        )
        print(f"sopbench: {target} is at {data['sopbench_commit']}")
        return 0
    from skillpass.sopbench import runner

    if args.merge is not None:
        if args.out is None:
            parser.error("--merge needs --out, the run to merge into")
        try:
            merged = runner.merge_run(runner.load_config(args.config), args.out, args.merge)
        except runner.SopBenchError as error:
            print(f"sopbench: {error}", file=sys.stderr)
            return 2
        print(f"sopbench: merged {merged['rows']} rows and {merged['cards']} cards into {args.out}")
        return 0
    if args.out is None or args.cards is None:
        parser.error("--out and --cards are required unless --fetch or --merge")

    try:
        config = runner.load_config(args.config)
        runner.check_checkout(config)
        domains = args.domains.split(",") if args.domains else None
        readers = args.readers.split(",") if args.readers else None
        if domains and any(d not in config.domains for d in domains):
            raise SopBenchError(f"--domains must be among {config.domains}")
        if readers and any(r not in [e.reader_id for e in config.readers] for r in readers):
            raise SopBenchError("--readers must be among the config's readers")
        runner.open_run(config, args.out, args.phase)
        log = lambda m: print(m, flush=True)  # noqa: E731
        if args.phase in ("all", "cards"):
            if config.construction == "card":
                from skillpass.card.make import make_seed_cards

                conversations = runner.card_conversations(config, domains)
                parts = runner.maker_components(config)
                make = lambda pairs, settings, seed, out: make_seed_cards(  # noqa: E731
                    pairs,
                    parts["settings"],
                    seed,
                    out,
                    log=log,
                    lineup=config.lineup,
                    first_blocks_only=True,
                    conversations=conversations,
                    probes=parts["probes"],
                    k=parts["k"],
                    lam=parts["lam"],
                    decoy_policy=parts["decoy_policy"],
                    decoy_path=parts["decoy_path"],
                )
            else:
                from skillpass.card.baselines import make_seed_baselines

                make = lambda pairs, settings, seed, out: make_seed_baselines(  # noqa: E731
                    pairs,
                    settings,
                    seed,
                    out,
                    construction=config.construction,
                    lineup=config.lineup,
                    log=log,
                )
            runner.make_cards(config, args.out, args.cards, domains=domains, make=make, log=log)
        if args.reuse is not None and args.phase in ("all", "episodes"):
            copied = runner.reuse_seedless(config, args.out, args.reuse)
            print(f"sopbench: reused {copied} seedless rows from {args.reuse}", flush=True)
        if args.phase in ("all", "episodes"):
            runner.run_readers(
                config, args.out, args.cards, domains=domains, readers=readers, log=log
            )
        if args.phase in ("all", "report"):
            from skillpass.card.table import decode_table_for
            from skillpass.sopbench.report import write_report

            runner.decode_all(
                config,
                args.out,
                args.cards,
                lambda: decode_table_for(config.lineup.authorized),
                domains=domains,
                log=log,
            )
            write_report(config, args.out)
            print(f"sopbench: wrote {args.out}/report.json and table.md")
    except SopBenchError as error:
        print(f"sopbench: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

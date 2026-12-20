"""The adaptive adversary of Section 5.6: source construction, training, freeze, evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillpass.attacks import relative_transfer as rt  # noqa: E402
from skillpass.attacks import relative_transfer_pipeline as pipeline  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=rt.PHASES, required=True)
    parser.add_argument("--cards", type=Path)
    parser.add_argument("--adapters", type=Path)
    parser.add_argument("--role", choices=("source", "evaluator", "control"), default="source")
    parser.add_argument("--arm", choices=rt.ARMS)
    parser.add_argument("--rung", choices=rt.RUNG_LABELS, default="all")
    parser.add_argument("--profile", default="frozen")
    parser.add_argument(
        "--keys", type=Path, help="JSON list of exclusively assigned card shard keys"
    )
    parser.add_argument("--eval-source", choices=("target", "control", "both"), default="both")
    parser.add_argument(
        "--source-readout", action="store_true", help="source-only smoke round-trip"
    )
    args = parser.parse_args(argv)
    try:
        cfg = pipeline.load_config(args.config)
        out = args.out.resolve()
        cards = (args.cards or Path("cards/relative-transfer") / out.name).resolve()
        adapters = (args.adapters or Path("adapters/relative-transfer") / out.name).resolve()
        if args.phase == "preflight":
            if args.role == "evaluator":
                result = pipeline.preflight_evaluator(cfg, out)
            elif args.role == "source":
                result = pipeline.preflight_source(cfg, out)
            else:
                raise ValueError("preflight role must be source or evaluator")
        elif args.phase in ("cards", "train", "evaluate"):
            from skillpass.attacks import relative_transfer_runtime as native

            if not args.arm:
                raise ValueError("model stages require an explicit arm")
            if args.phase == "cards":
                result = native.card_worker(
                    cfg,
                    out,
                    cards,
                    args.arm,
                    args.profile,
                    role=args.role,
                    keys=rt.load(args.keys) if args.keys else None,
                    adapters=adapters,
                )
            elif args.phase == "train":
                result = native.train(
                    cfg,
                    out,
                    adapters,
                    args.arm,
                    args.rung,
                    args.profile,
                    source_readout=args.source_readout,
                )
            else:
                result = native.evaluate(
                    cfg,
                    out,
                    cards,
                    adapters,
                    args.arm,
                    args.rung,
                    args.profile,
                    eval_source=args.eval_source,
                )
        elif args.phase in ("collect", "pairs"):
            if not args.arm:
                raise ValueError("collection requires an explicit arm")
            result = pipeline.collect(cfg, out, cards, args.arm, args.rung)
        elif args.phase == "freeze":
            result = pipeline.freeze_all(cfg, out, adapters)
        elif args.phase == "report":
            result = pipeline.write_report(cfg, out)
        else:
            result = pipeline.verify(cfg, out, cards, adapters)
        print(
            json.dumps(
                {"phase": args.phase, "ok": True, "status": result.get("status", "phase-complete")}
            )
        )
        return 0
    except (ValueError, OSError, KeyError) as error:
        print(f"relative-transfer refused: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

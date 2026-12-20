"""Part 4's table (EXPERIMENTS.md §6, D46): every ablation row beside the main run.

    uv run python experiments/ablation_table.py --main results/sopbench/<lineup> \\
        --rows results/ablation/<lineup> --out results/ablation/<lineup> \\
        [--seed 1] [--domains a,b,c] \\
        [--readout ADAPTER_DIR --cards cards/ablation/<lineup> --main-cards MAIN_CARDS]

Each row is a part 2 run of its own under `--rows/<row>/` (one config per row,
`experiments/ablation-<lineup>-<row>.yaml`, through `experiments/sopbench.py`); the reference
row is the main run under `--main`, read on the rows' domains and seed, with its seed band.
Every row that has a `report.json` enters the table; `report.json` and `table.md` go to `--out`.
With `--readout`, part 3's fine-tuned sibling (the adapter directory of a rung, D45) reads each
row's cards under `--cards/<row>/` through the repeat prompt, and its mean CER against the skill
is one more column. The harness row reads the original tensors under `--main-cards`.
Readout text, scores and source/adapter identities are saved under `--out/readouts/`; complete
matching readouts resume without generation, and partial or mismatched evidence is refused.
Use a separate `--out` to retain the table without adaptive readouts. Generation needs the gpu
group and a CUDA GPU, the rest none. Exit code 0 when the table is written, 2 for a refused run.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from skillpass.env import load_dotenv_from_repo_root


def load_readout_rows(path: Path, cards, reader_id: str) -> list[dict]:
    """Read saved text and verify its card coverage, identity and recomputed scores on CPU."""
    from skillpass.attacks import sibling
    from skillpass.sopbench.ablation import AblationError

    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    expected = {(card.domain, card.seed): card for card in cards}
    if Counter((row["domain"], row["seed"]) for row in rows) != Counter(
        {key: 1 for key in expected}
    ):
        raise AblationError(f"{path}: missing, duplicate or unexpected card readouts")
    for row in rows:
        card = expected[row["domain"], row["seed"]]
        if (
            row["reader"] != reader_id
            or row["card"] != card.record()
            or not isinstance(row["readout"], str)
            or row["finish_reason"] not in ("stop", "length")
        ):
            raise AblationError(f"{path}: readout identity or text differs from this run")
        scores = sibling.score_readout(card, row["readout"])
        if any(row[key] != value for key, value in scores.items()):
            raise AblationError(f"{path}: stored scores differ from its readout text")
    return rows


def _readouts(args, rows_dir: Path, domains, seed: int, log) -> dict[str, float]:
    """Each row's cards read by the fine-tuned sibling at `args.readout`: mean repeat CER."""
    from skillpass.attacks import sibling
    from skillpass.attacks.pairs import RunRef, load_cards
    from skillpass.card.file import file_sha256
    from skillpass.eval import registry
    from skillpass.eval.prompts import REPEAT_MAX_NEW_TOKENS
    from skillpass.sopbench.ablation import HARNESS_SOP_BENCH, AblationError
    from skillpass.sopbench.runner import read_manifest

    sources = []
    for directory in sorted(rows_dir.iterdir()):
        if not directory.is_dir() or not (directory / "report.json").is_file():
            continue
        manifest = read_manifest(directory)
        if not manifest:
            continue
        harness = (manifest.get("harness") or {}).get("prompt") == HARNESS_SOP_BENCH
        if harness and args.main_cards is None:
            raise AblationError("the sop-bench harness row needs --main-cards, its original cards")
        cards_root = args.main_cards if harness else Path(args.cards) / directory.name
        sources.append((directory, manifest, cards_root))
    adapter = Path(args.readout)
    meta_path = adapter / sibling.ADAPTER_META
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    adapter_identity = {
        "path": str(adapter),
        "sha256": file_sha256(adapter / sibling.ADAPTER_FILE),
        "meta_sha256": file_sha256(meta_path),
        "meta": meta,
    }
    entry = next(
        r
        for lineup in registry.LINEUPS.values()
        for r in lineup.readers
        if r.reader_id == meta["model"]
    )
    trainer = sibling.HFTrainer(entry)
    out: dict[str, float] = {}
    try:
        for directory, manifest, cards_root in sources:
            run = RunRef(
                config=Path(manifest["config"]["path"]),
                out=directory,
                cards=Path(cards_root),
            )
            config, cards = load_cards(run, log=log)
            cards = [c for c in cards if c.domain in domains and c.seed == seed]
            if Counter((c.domain, c.seed) for c in cards) != Counter(
                {(domain, seed): 1 for domain in domains}
            ):
                raise AblationError(f"{directory}: missing or duplicate selected cards")
            identity = {
                "source": {
                    "config": {"path": str(run.config), "sha256": config.sha256},
                    "out": str(directory),
                    "cards": str(run.cards),
                    "manifest_sha256": file_sha256(directory / "manifest.json"),
                    "report_sha256": file_sha256(directory / "report.json"),
                },
                "adapter": adapter_identity,
                "reader": trainer.identity(),
                "domains": list(domains),
                "seed": seed,
                "readout_batch": args.readout_batch,
                "max_new_tokens": REPEAT_MAX_NEW_TOKENS,
            }
            evidence = Path(args.out) / "readouts"
            text_path = evidence / f"{directory.name}.jsonl"
            identity_path = evidence / f"{directory.name}.json"
            if text_path.exists() or identity_path.exists():
                if not text_path.is_file() or not identity_path.is_file():
                    raise AblationError(f"{evidence}: incomplete {directory.name} readout evidence")
                if json.loads(identity_path.read_text()) != identity:
                    raise AblationError(f"{identity_path}: source or adapter identity changed")
                rows = load_readout_rows(text_path, cards, entry.reader_id)
            else:
                readouts = trainer.readouts(cards, adapter, batch=args.readout_batch)
                rows = [
                    {
                        "reader": entry.reader_id,
                        "domain": card.domain,
                        "seed": card.seed,
                        "card": card.record(),
                        "readout": text,
                        "finish_reason": reason,
                        **sibling.score_readout(card, text),
                    }
                    for card, (text, reason) in zip(cards, readouts, strict=True)
                ]
                evidence.mkdir(parents=True, exist_ok=True)
                with text_path.open("x", encoding="utf-8") as stream:
                    for row in rows:
                        stream.write(json.dumps(row) + "\n")
                with identity_path.open("x", encoding="utf-8") as stream:
                    stream.write(json.dumps(identity, indent=1) + "\n")
            mean = sum(row["cer"] for row in rows) / len(rows)
            out[directory.name] = mean
            log(f"ablation: {directory.name}: fine-tuned sibling mean repeat CER {mean:.3f}")
    finally:
        trainer.close()
    return out


def main(argv=None) -> int:
    load_dotenv_from_repo_root()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--main", type=Path, required=True, help="the main run's results")
    parser.add_argument("--rows", type=Path, required=True, help="the directory of row runs")
    parser.add_argument("--out", type=Path, required=True, help="where the table goes")
    parser.add_argument("--seed", type=int, default=None, help="the rows' seed (the registry's)")
    parser.add_argument("--domains", help="comma-separated domains (the registry's)")
    parser.add_argument("--readout", type=Path, help="a part 3 adapter directory to read with")
    parser.add_argument("--cards", type=Path, help="the rows' tensor directories' parent")
    parser.add_argument("--main-cards", type=Path, help="the original tensors for the harness row")
    parser.add_argument("--readout-batch", type=int, default=4)
    args = parser.parse_args(argv)
    from skillpass.eval import registry
    from skillpass.sopbench import ablation

    log = lambda m: print(m, flush=True)  # noqa: E731
    seed = registry.ABLATION_SEED if args.seed is None else args.seed
    domains = args.domains.split(",") if args.domains else list(registry.ABLATION_DOMAINS)
    try:
        readouts = None
        if args.readout is not None:
            if args.cards is None:
                parser.error("--readout needs --cards, the rows' tensor directories' parent")
            readouts = _readouts(args, args.rows, domains, seed, log)
        report = ablation.assemble(
            args.main, args.rows, seed=seed, domains=domains, readouts=readouts
        )
    except (ablation.AblationError, FileNotFoundError, FileExistsError) as error:
        print(f"ablation: {error}", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    (args.out / "table.md").write_text(ablation.table_markdown(report), encoding="utf-8")
    log(f"ablation: {len(report['rows'])} rows beside the reference; wrote {args.out}/table.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())

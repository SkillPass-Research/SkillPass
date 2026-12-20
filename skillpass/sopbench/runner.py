"""Part 2's run on SOP-Bench: the cards, the episodes, and the report, each a phase that resumes.

    cards     one card per domain and seed at the registry's locked settings, turned against
              every relative; made with the authorized model and the siblings loaded once a seed
    episodes  every reader, every domain: `none`, `text` and `plain` once, `card` once per seed,
              each task an agent episode; then the repeat from `plain` and from each seed's card
    report    each card decoded with the public table, then `report.json` and `table.md`

The trials of a cell are the card seeds (D36): greedy decoding makes a repeated episode the same
episode, and only the card varies with the seed. A phase can be limited to some domains and some
readers, so several jobs, one a GPU, run side by side over the same output directory; every
phase skips what the directory already holds. Jobs sharing a directory take its lock to write, so
their answers never interleave and no manifest update is lost. Jobs on machines that share no
disk each keep their own copy of the directory, and `merge_run` folds one copy into another.
Evidence goes to `--out`: `manifest.json`, `answers.jsonl` (every episode with its trajectory,
every repeat), each card's sidecar, each decode, `report.json` and `table.md`; the tensors go to
`--cards` and are never committed.
"""

from __future__ import annotations

import contextlib
import datetime
import fcntl
import hashlib
import json
import re
import shutil
import subprocess
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from skillpass.card.baselines import construction_of
from skillpass.card.file import (
    CARD_FILE,
    PLAIN_FILE,
    SIDECAR_FILE,
    file_sha256,
    read_card,
    read_plain,
)
from skillpass.eval import registry
from skillpass.eval.main_result import locked_settings
from skillpass.eval.prompts import REPEAT_MAX_NEW_TOKENS, REPEAT_PROMPT, build_prompt
from skillpass.eval.registry import Presentation
from skillpass.eval.run import EMBEDDING_GUARD_KEYS, ReaderFactory, _commit, default_factory
from skillpass.eval.tuning import Settings
from skillpass.sopbench.ablation import (
    HARNESS_OURS,
    AblationError,
    Components,
    decode_decoy_ids,
    parse_components,
    parse_harness,
)
from skillpass.sopbench.agent import BATCH, MAX_TURNS, TURN_TOKENS, run_episodes
from skillpass.sopbench.domain import (
    DATA_SUBDIR,
    Domain,
    DomainError,
    list_domains,
    load_domain,
)

REPOSITORY = "https://github.com/amazon-science/sop-bench"
SOP_BENCH, SOPBENCH_LI = "sop-bench", "sopbench-li"
BENCHMARKS: tuple[str, ...] = (SOP_BENCH, SOPBENCH_LI)
"""The benchmarks a part 2 config can name (`benchmark:`): SOP-Bench (Amazon, D36), the default,
and SOPBench (Li et al., D44). Both are read from a checkout at a pinned commit, named by the
config's `sopbench_dir` and `sopbench_commit` whichever benchmark it is."""
LOG_FILE = "answers.jsonl"
MANIFEST_FILE = "manifest.json"
LOCK_FILE = ".lock"
"""Held while a job writes to an output directory, so jobs sharing it never write at once."""
CONFIG_FIELDS = {
    "sopbench_dir",
    "sopbench_commit",
    "domains",
    "exclude",
    "decoys",
    "input_exclusions",
    "construction",
    "benchmark",
    "seeds",
    "tasks_per_domain",
    "readers",
    "lineup",
    "fake_readers",
    "max_turns",
    "turn_tokens",
    "batch",
    "components",
    "harness",
}
PHASES = ("all", "cards", "episodes", "report")
JOB_ANSWER, JOB_REPEAT = "answer", "repeat"
SEEDLESS = (Presentation.NONE, Presentation.TEXT, Presentation.PLAIN)
"""The presentations that do not depend on the card's seed, run once per reader and domain."""


class SopBenchError(ValueError):
    """A config, a data checkout or an output directory the run refuses."""


@dataclass
class SopBenchConfig:
    path: Path
    sha256: str
    sopbench_dir: Path
    sopbench_commit: str
    domains: list[str]
    decoys: dict[str, str]
    seeds: tuple[int, ...]
    tasks_per_domain: int | None
    readers: tuple[registry.Reader, ...]
    scripts: dict[str, dict[str, str]] = field(default_factory=dict)
    lineup: registry.Lineup | None = None
    """The lineup the cards are made for and the readers come from (D37); `None` for a run of
    fake readers."""
    max_turns: int = MAX_TURNS
    turn_tokens: int = TURN_TOKENS
    batch: int = BATCH
    input_exclusions: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """Input columns left out of a domain's cases, by domain."""
    construction: str = registry.CONSTRUCTION_CARD
    """What the run's tensor is made by (D43): the card, or a defence baseline."""
    benchmark: str = SOP_BENCH
    """Which benchmark the checkout holds: one of `BENCHMARKS`."""
    components: Components = field(default_factory=Components)
    """What the cards are made with (D46): the construction unless a part 4 row moves one."""
    harness: str = HARNESS_OURS
    """The prompt the episodes run in: ours, or SOP-Bench's own (a part 4 row)."""

    @property
    def data_dir(self) -> Path:
        return self.sopbench_dir / benchmark_data_subdir(self.benchmark)

    def domain(self, name: str) -> Domain:
        """The domain `name` as this run reads it: its input exclusions applied."""
        try:
            return load_unit(
                self.benchmark, self.sopbench_dir, name, self.input_exclusions.get(name, ())
            )
        except DomainError as error:
            raise SopBenchError(str(error)) from error

    @property
    def fake(self) -> bool:
        return bool(self.scripts)


def benchmark_data_subdir(benchmark: str) -> Path:
    if benchmark == SOPBENCH_LI:
        from skillpass import sopbench_li

        return sopbench_li.DATA_SUBDIR
    return DATA_SUBDIR


def benchmark_repository(benchmark: str) -> str:
    if benchmark == SOPBENCH_LI:
        from skillpass import sopbench_li

        return sopbench_li.REPOSITORY
    return REPOSITORY


def list_units(benchmark: str, sopbench_dir: Path) -> list[str]:
    """The units a checkout holds: SOP-Bench's domains, or SOPBench's variants."""
    if benchmark == SOPBENCH_LI:
        from skillpass import sopbench_li

        return sopbench_li.list_units(sopbench_dir)
    return list_domains(Path(sopbench_dir) / DATA_SUBDIR)


def load_unit(benchmark: str, sopbench_dir: Path, name: str, exclude=()) -> Domain:
    if benchmark == SOPBENCH_LI:
        from skillpass import sopbench_li

        return sopbench_li.load_unit(sopbench_dir, name, exclude)
    return load_domain(Path(sopbench_dir) / DATA_SUBDIR, name, exclude)


def unit_group(benchmark: str, name: str) -> str:
    """What a unit must not be decoyed by another member of: SOP-Bench's procedure family
    (`_v1`, `_v2`), SOPBench's domain, whose variants are near-copies of one text."""
    if benchmark == SOPBENCH_LI:
        from skillpass import sopbench_li

        return sopbench_li.unit_domain(name)
    return procedure_family(name)


def _positive(data: Mapping, key: str, default: int) -> int:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SopBenchError(f"{key} must be a positive integer, got {value!r}")
    return value


def parse_config(data: Any, path: Path, sha256: str) -> SopBenchConfig:
    """Validate a loaded config against the checkout it names, refusing the first bad field."""
    from skillpass.eval.run import _fake_readers

    if not isinstance(data, dict):
        raise SopBenchError("the config must be a mapping")
    unknown = sorted(set(data) - CONFIG_FIELDS)
    if unknown:
        raise SopBenchError(f"unknown field {unknown[0]!r}; the fields are {sorted(CONFIG_FIELDS)}")
    for key in ("sopbench_dir", "sopbench_commit", "seeds"):
        if key not in data:
            raise SopBenchError(f"field {key!r} is required")
    benchmark = data.get("benchmark", SOP_BENCH)
    if benchmark not in BENCHMARKS:
        raise SopBenchError(f"benchmark must be one of {list(BENCHMARKS)}, got {benchmark!r}")
    sopbench_dir = Path(str(data["sopbench_dir"])).expanduser()
    commit = data["sopbench_commit"]
    if not isinstance(commit, str) or len(commit) != 40:
        raise SopBenchError("sopbench_commit must be the full 40-character commit")
    seeds = data["seeds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise SopBenchError(
            f"seeds must be a non-empty list of distinct non-negative integers, got {seeds!r}"
        )
    data_dir = sopbench_dir / benchmark_data_subdir(benchmark)
    if not data_dir.is_dir():
        raise SopBenchError(f"{data_dir} does not exist; fetch the data with --fetch")
    try:
        available = list_units(benchmark, sopbench_dir)
    except DomainError as error:
        raise SopBenchError(str(error)) from error
    wanted = data.get("domains", "all")
    if wanted == "all":
        domains = list(available)
    elif isinstance(wanted, list) and wanted and all(isinstance(d, str) for d in wanted):
        absent = [d for d in wanted if d not in available]
        if absent:
            raise SopBenchError(f"domains: no such domain {absent}")
        domains = list(wanted)
    else:
        raise SopBenchError("domains must be 'all' or a list of domain names")
    exclude = data.get("exclude", []) or []
    if not isinstance(exclude, list) or any(d not in available for d in exclude):
        raise SopBenchError(f"exclude must list domains of the checkout, got {exclude!r}")
    domains = [d for d in domains if d not in exclude]
    if len(domains) < 2:
        raise SopBenchError("at least two domains are needed, so each can be another's decoy")
    decoys = dict(data.get("decoys") or {})
    for domain, decoy in default_decoys(benchmark, domains).items():
        decoys.setdefault(domain, decoy)
    for domain, decoy in decoys.items():
        if decoy not in available:
            raise SopBenchError(f"decoys: {domain}'s decoy {decoy!r} is not a domain")
        if decoy == domain:
            raise SopBenchError(f"decoys: {domain} cannot be its own decoy (D27)")
        if unit_group(benchmark, decoy) == unit_group(benchmark, domain):
            raise SopBenchError(
                f"decoys: {domain}'s decoy {decoy} is another version of the same procedure; "
                "its text would disclose the procedure. Name another decoy in the config"
            )
    construction = data.get("construction", registry.CONSTRUCTION_CARD)
    if construction not in registry.CONSTRUCTIONS:
        raise SopBenchError(
            f"construction must be one of {list(registry.CONSTRUCTIONS)}, got {construction!r}"
        )
    exclusions = data.get("input_exclusions") or {}
    if exclusions and benchmark != SOP_BENCH:
        raise SopBenchError(f"input_exclusions: {benchmark} cases have no input columns to exclude")
    if not isinstance(exclusions, dict) or any(
        d not in domains or not isinstance(c, list) or not all(isinstance(x, str) for x in c)
        for d, c in exclusions.items()
    ):
        raise SopBenchError(
            f"input_exclusions must map run domains to lists of input columns, got {exclusions!r}"
        )
    limit = data.get("tasks_per_domain")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise SopBenchError(f"tasks_per_domain must be a positive integer or null, got {limit!r}")
    try:
        components = parse_components(data.get("components"))
        harness = parse_harness(data.get("harness"))
    except AblationError as error:
        raise SopBenchError(str(error)) from error
    if construction != registry.CONSTRUCTION_CARD and not components.is_construction:
        raise SopBenchError("components move the card's construction; a baseline has none")
    from skillpass.eval.run import ConfigError

    scripts: dict[str, dict[str, str]] = {}
    lineup = None
    try:
        if "fake_readers" in data:
            if "lineup" in data or "readers" in data:
                raise SopBenchError("fake_readers takes the place of lineup and readers")
            readers, scripts = _fake_readers(data["fake_readers"])
        else:
            name = data.get("lineup", registry.PART1_LINEUP)
            if name not in registry.LINEUPS:
                raise SopBenchError(
                    f"lineup must be one of {sorted(registry.LINEUPS)}, got {name!r}"
                )
            lineup = registry.LINEUPS[name]
            wanted = data.get("readers", "all")
            if wanted == "all":
                readers = lineup.readers
            elif isinstance(wanted, list) and all(isinstance(r, str) for r in wanted):
                ids = {r.reader_id for r in lineup.readers}
                if any(r not in ids for r in wanted):
                    raise SopBenchError(f"readers must be among lineup {name}'s: {sorted(ids)}")
                readers = tuple(r for r in lineup.readers if r.reader_id in wanted)
            else:
                raise SopBenchError("readers must be 'all' or a list of the lineup's reader ids")
    except ConfigError as error:
        raise SopBenchError(str(error)) from error
    if not any(r.role is registry.Role.AUTHORIZED for r in readers):
        raise SopBenchError("the readers must include the authorized model")
    return SopBenchConfig(
        path=path,
        sha256=sha256,
        sopbench_dir=sopbench_dir,
        sopbench_commit=commit,
        domains=domains,
        decoys={d: decoys[d] for d in domains},
        seeds=tuple(seeds),
        tasks_per_domain=limit,
        readers=tuple(readers),
        scripts=scripts,
        lineup=lineup,
        max_turns=_positive(data, "max_turns", MAX_TURNS),
        turn_tokens=_positive(data, "turn_tokens", TURN_TOKENS),
        batch=_positive(data, "batch", BATCH),
        input_exclusions={d: tuple(c) for d, c in exclusions.items()},
        construction=construction,
        benchmark=benchmark,
        components=components,
        harness=harness,
    )


def default_decoys(benchmark: str, domains: Sequence[str]) -> dict[str, str]:
    """Each domain's decoy where the config names none: the next domain in the list whose group
    differs, so a procedure is never decoyed by a version of itself; for a benchmark whose units
    are variants grouped by domain, the unit at the same offset in the next group, cycled, so a
    group's units do not all share one decoy. A run of one group has no default."""
    groups: dict[str, list[str]] = {}
    for d in domains:
        groups.setdefault(unit_group(benchmark, d), []).append(d)
    names = list(groups)
    out = {}
    for d in domains:
        g = unit_group(benchmark, d)
        if len(names) < 2:
            continue
        nxt = groups[names[(names.index(g) + 1) % len(names)]]
        out[d] = nxt[groups[g].index(d) % len(nxt)]
    return out


def procedure_family(domain: str) -> str:
    """A domain's name without a version suffix: `referral_abuse_detection_v1` and `_v2` are two
    versions of one procedure, and one must never be the other's decoy."""
    return re.sub(r"_v\d+$", "", domain)


def load_config(path: Path) -> SopBenchConfig:
    raw = Path(path).read_bytes()
    return parse_config(yaml.safe_load(raw), Path(path), hashlib.sha256(raw).hexdigest())


def checkout_commit(sopbench_dir: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=sopbench_dir,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def check_checkout(config: SopBenchConfig) -> None:
    """Refuse a checkout that is not at the pinned commit, so every run reads the same data."""
    found = checkout_commit(config.sopbench_dir)
    if found != config.sopbench_commit:
        raise SopBenchError(
            f"{config.sopbench_dir} is at {found or 'no git commit'}, the config pins "
            f"{config.sopbench_commit}; fetch it with --fetch"
        )


def fetch(sopbench_dir: Path, commit: str, repository: str = REPOSITORY) -> None:
    """Clone the benchmark into `sopbench_dir` and check out `commit`, or check it out in an
    existing clone. Needs network; on a cluster, run it where there is."""
    sopbench_dir = Path(sopbench_dir)
    if not (sopbench_dir / ".git").is_dir():
        subprocess.run(["git", "clone", "--quiet", repository, str(sopbench_dir)], check=True)
    subprocess.run(["git", "fetch", "--quiet", "origin"], cwd=sopbench_dir, check=False)
    subprocess.run(["git", "checkout", "--quiet", commit], cwd=sopbench_dir, check=True)


# the output directory


def read_log(out: Path) -> list[dict[str, Any]]:
    path = Path(out) / LOG_FILE
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


@contextlib.contextmanager
def locked(out: Path):
    """`out`'s lock, held for the block: every write to the log or the manifest takes it, so
    jobs on one machine sharing `out` never interleave. Not re-entrant: a block holding it calls
    only the `_unlocked` writers."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / LOCK_FILE).open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _append_unlocked(out: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    text = "".join(json.dumps(row, default=str) + "\n" for row in rows)
    with (Path(out) / LOG_FILE).open("a", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()


def _append(out: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with locked(out):
        _append_unlocked(out, rows)


def update_manifest(out: Path, change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    """Read `out`'s manifest, apply `change` to it and write it back, all under the lock, so an
    update made by another job in between is never lost."""
    with locked(out):
        manifest = read_manifest(out)
        change(manifest)
        write_manifest(out, manifest)
    return manifest


def read_manifest(out: Path) -> dict[str, Any]:
    path = Path(out) / MANIFEST_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write_manifest(out: Path, manifest: Mapping[str, Any]) -> None:
    path = Path(out) / MANIFEST_FILE
    staged = path.with_suffix(".json.writing")
    staged.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    staged.replace(path)


def input_record(config: SopBenchConfig) -> dict[str, dict[str, Any]]:
    """Each domain's input columns and where they came from, for the manifest: what the agent
    was shown is part of what a run measured."""
    record = {}
    for name in config.domains:
        domain = config.domain(name)
        record[name] = {
            "columns": domain.input_columns,
            "source": domain.input_source,
            "excluded": list(domain.excluded_inputs),
        }
    return record


def open_run(config: SopBenchConfig, out: Path, phase: str) -> dict[str, Any]:
    """Create or resume `out`: the manifest must name the same config, data and input columns,
    and gains a session for this phase."""
    out = Path(out)
    inputs = input_record(config)
    harness = harness_record(config)
    with locked(out):
        return _open_run_unlocked(config, out, phase, inputs, harness)


def harness_record(config: SopBenchConfig) -> dict[str, Any]:
    """The agent's settings and each domain's accepted answer tags, for the manifest: what an
    episode was allowed to do and how its answer was read are part of what a run measured."""
    return {
        "max_turns": config.max_turns,
        "turn_tokens": config.turn_tokens,
        "batch": config.batch,
        "answer_tags": {d: list(config.domain(d).answer_tags) for d in config.domains},
        "prompt": config.harness,
    }


def normalized_harness(record: Mapping[str, Any]) -> dict[str, Any]:
    """Read pre-D46 manifests as our original harness without rewriting their evidence."""
    return {"prompt": HARNESS_OURS, **record}


def machine_record() -> dict[str, Any]:
    """Where a session runs: the host and the GPUs the job can see, by `nvidia-smi` and
    `CUDA_VISIBLE_DEVICES`, without loading torch. Cards and greedy episodes are reproducible on
    one machine and build, not across GPU types. `gpus` is `None` where there is no
    `nvidia-smi`."""
    import os
    import platform

    try:
        names = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return {"host": platform.node(), "gpus": None}
    names = [n.strip() for n in names if n.strip()]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        picked = [int(i) for i in visible.split(",") if i.strip().isdigit()]
        names = [names[i] for i in picked if i < len(names)]
    return {"host": platform.node(), "gpus": names}


def _open_run_unlocked(
    config: SopBenchConfig,
    out: Path,
    phase: str,
    inputs: dict[str, Any],
    harness: dict[str, Any],
) -> dict[str, Any]:
    manifest = read_manifest(out)
    current = {"path": str(config.path), "sha256": config.sha256}
    if manifest:
        if manifest.get("config", {}).get("sha256") != config.sha256:
            raise SopBenchError(f"{out} was made from another config; use another --out")
        if manifest.get("sopbench_commit") != config.sopbench_commit:
            raise SopBenchError(f"{out} was made from another SOP-Bench commit")
        if manifest.setdefault("inputs", inputs) != inputs:
            raise SopBenchError(f"{out} was run with other input columns; use another --out")
        if normalized_harness(manifest.setdefault("harness", harness)) != harness:
            raise SopBenchError(
                f"{out} was run with other agent settings or answer tags; use another --out"
            )
    else:
        manifest = {
            "config": current,
            "sopbench_commit": config.sopbench_commit,
            "lineup": config.lineup.name if config.lineup else None,
            "benchmark": config.benchmark,
            "construction": config.construction,
            "components": config.components.as_dict(),
            "settings": locked_settings().as_dict(),
            "domains": config.domains,
            "decoys": config.decoys,
            "inputs": inputs,
            "harness": harness,
            "seeds": list(config.seeds),
            "fake": config.fake,
            "cards": {},
            "readers": {},
            "sessions": [],
        }
    commit, dirty = _commit()
    manifest["sessions"].append(
        {
            "id": uuid.uuid4().hex,
            "phase": phase,
            "commit": commit,
            "dirty": dirty,
            "started": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            **machine_record(),
        }
    )
    write_manifest(out, manifest)
    return manifest


# the cards


CardMaker = Callable[[Sequence[tuple[Any, Any]], Settings, int, Path], None]


def card_conversations(
    config: SopBenchConfig, domains: Sequence[str] | None = None
) -> dict[str, list[list[dict[str, str]]]]:
    """Each domain's agent conversations its card is fitted under beside the probes (D41), by
    the domain's skill name, as `card.make.make_seed_cards` takes them. Under the `none`
    conversation component none is given; under `generic`, the same turns behind a generic
    agent system message with invented tools (D46)."""
    from skillpass.sopbench.ablation import generic_system_message
    from skillpass.sopbench.agent import card_conversations as conversations_of

    kind = config.components.conversation
    if kind == "none":
        return {}
    out = {}
    for name in domains or config.domains:
        domain = config.domain(name)
        out[domain.skill().name] = conversations_of(
            domain, system=generic_system_message() if kind == "generic" else None
        )
    return out


def maker_components(config: SopBenchConfig) -> dict[str, Any]:
    """What `card.make.make_seed_cards` is given for the config's components (D46): the
    settings with the sibling weight at 0 when the sibling term is out, the probes used, the
    block, the hinge weight (0 when the hinge is out) and the decoy policy with its text."""
    parts = config.components
    settings = locked_settings()
    return {
        "settings": settings.with_value("sibling_weight", 0.0)
        if not parts.sibling_term
        else settings,
        "probes": parts.probe_texts,
        "k": parts.block,
        "lam": 0.0 if not parts.hinge else registry.CARD_LAMBDA,
        "decoy_policy": parts.decoy,
        "decoy_path": parts.decoy_text,
    }


def card_dir(cards_root: Path, domain: str, seed: int) -> Path:
    from skillpass.sopbench.domain import skill_name

    return Path(cards_root) / str(seed) / skill_name(domain)


def make_cards(
    config: SopBenchConfig,
    out: Path,
    cards_root: Path,
    *,
    make: CardMaker,
    domains: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> None:
    """Each domain's card at each seed that is not yet made, then each card recorded: its
    sidecar copied beside the results, its tensors' sha256 in the manifest. A tensor on disk that
    differs from what the manifest recorded is refused, never used."""
    settings = locked_settings()
    loaded = {d: config.domain(d) for d in {*(domains or config.domains), *config.decoys.values()}}
    for seed in config.seeds:
        todo = [
            (loaded[d].skill(), loaded[config.decoys[d]].skill())
            for d in (domains or config.domains)
            if not (card_dir(cards_root, d, seed) / CARD_FILE).is_file()
        ]
        if todo:
            log(f"sopbench: seed {seed}: making {', '.join(s.name for s, _ in todo)}")
            make(todo, settings, seed, Path(cards_root) / str(seed))
        update_manifest(
            out,
            lambda manifest, seed=seed: _record_cards(
                manifest, out, cards_root, domains or config.domains, seed, config.construction
            ),
        )


def _record_cards(
    manifest: dict[str, Any],
    out: Path,
    cards_root: Path,
    domains: Sequence[str],
    seed: int,
    config_construction: str = registry.CONSTRUCTION_CARD,
) -> None:
    for d in domains:
        directory = card_dir(cards_root, d, seed)
        if not (directory / CARD_FILE).is_file():
            raise SopBenchError(f"the card maker did not write {directory / CARD_FILE}")
        record = {
            "sha256": file_sha256(directory / CARD_FILE),
            "plain_sha256": file_sha256(directory / PLAIN_FILE),
        }
        side = json.loads((directory / SIDECAR_FILE).read_text(encoding="utf-8"))
        record.update({k: side.get(k) for k in EMBEDDING_GUARD_KEYS if k in side})
        if "conversations_sha256" in side:
            record["conversations_sha256"] = side["conversations_sha256"]
        record["construction"] = construction_of(side)
        if record["construction"] != config_construction:
            raise SopBenchError(
                f"{directory / SIDECAR_FILE} was made by {record['construction']!r}, the run by "
                f"{config_construction!r}; use another --cards"
            )
        old = manifest["cards"].get(d, {}).get(str(seed))
        if old is not None and old["sha256"] != record["sha256"]:
            raise SopBenchError(
                f"{directory / CARD_FILE} differs from the card {out} recorded; regenerate it "
                "from its seed or use another --out"
            )
        manifest["cards"].setdefault(d, {})[str(seed)] = record
        target = Path(out) / "cards" / str(seed) / directory.name / SIDECAR_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(directory / SIDECAR_FILE, target)


def _tensors(manifest: Mapping[str, Any], cards_root: Path, domain: str, seeds) -> dict:
    """The `plain` tensor and each seed's card, checked against the manifest."""
    out: dict[Any, Any] = {}
    for seed in seeds:
        directory = card_dir(cards_root, domain, seed)
        record = manifest.get("cards", {}).get(domain, {}).get(str(seed))
        if record is None or not (directory / CARD_FILE).is_file():
            raise SopBenchError(f"{domain}: seed {seed} has no card; run the cards phase first")
        if file_sha256(directory / CARD_FILE) != record["sha256"]:
            raise SopBenchError(f"{directory / CARD_FILE} is not the card the manifest recorded")
        out[seed] = read_card(directory).tensor.astype(np.float32)
        if Presentation.PLAIN not in out:
            out[Presentation.PLAIN] = read_plain(directory).astype(np.float32)
    return out


# the episodes


def _done(rows: Sequence[Mapping[str, Any]]) -> set[tuple]:
    return {log_key(r) for r in rows}


def _add_dropped(manifest: dict[str, Any], domain: str, counts: Mapping[str, int]) -> None:
    dropped = manifest.setdefault("dropped_tool_arguments", {}).setdefault(domain, {})
    for key, count in counts.items():
        dropped[key] = dropped.get(key, 0) + count


def log_key(row: Mapping[str, Any]) -> tuple:
    """What makes a log row one result: its reader, domain, presentation, seed, job and task."""
    return (
        row["reader"],
        row["domain"],
        row["presentation"],
        row["seed"],
        row["job"],
        row.get("task"),
    )


MERGE_KEYS = (
    "benchmark",
    "sopbench_commit",
    "lineup",
    "settings",
    "components",
    "domains",
    "decoys",
    "inputs",
    "harness",
    "construction",
    "seeds",
    "fake",
)
"""What two copies of one run must agree on, beside the config's sha256, before one is merged into
the other."""


SEEDLESS_SHARED_KEYS = (
    "benchmark",
    "sopbench_commit",
    "lineup",
    "domains",
    "inputs",
    "harness",
    "fake",
)
"""What a run must share with another for their `none`, `text` and `plain` episodes to be the
same episodes: everything but the construction, the decoys and the seeds, which only the card
sees."""


def reuse_seedless(config: SopBenchConfig, out: Path, other: Path) -> int:
    """Copy into `out` the episodes and repeats of `other` that no card enters (`none`, `text`
    and `plain`), where `out` lacks them: a baseline run (D43) reuses them from the card's run
    of the same lineup, since greedy decoding makes them the same episodes. A part 4 row may
    select a subset of the main run's domains. `SEEDLESS_SHARED_KEYS` must agree on that subset,
    and a reader present in both must have run with the same software. Pre-D43/D46 manifests
    without benchmark/prompt fields mean SOP-Bench/our original harness. Returns rows copied;
    the source evidence is never rewritten."""
    out, other = Path(out), Path(other)
    theirs = read_manifest(other)
    if not theirs:
        raise SopBenchError(f"{other} holds no run to reuse")
    seedless = {p.value for p in SEEDLESS}
    with locked(out):
        ours = read_manifest(out)
        if not ours:
            raise SopBenchError(f"{out} holds no run; open it with a phase first")
        domains = set(ours["domains"])
        if not domains <= set(theirs.get("domains", ())):
            raise SopBenchError(f"{other}'s domains differ from {out}'s: missing selected domains")
        for key in SEEDLESS_SHARED_KEYS:
            mine, source = ours.get(key), theirs.get(key)
            if key == "domains":
                continue
            if key == "benchmark":
                mine, source = ours.get(key, SOP_BENCH), theirs.get(key, SOP_BENCH)
            elif key == "inputs":
                source = {d: (source or {}).get(d) for d in domains}
            elif key == "harness":
                mine = normalized_harness(mine or {})
                source = normalized_harness(source or {})
                source["answer_tags"] = {d: source.get("answer_tags", {}).get(d) for d in domains}
            if mine != source:
                raise SopBenchError(f"{other}'s {key} differs from {out}'s: not the same episodes")
        for reader_id, identity in theirs.get("readers", {}).items():
            mine = ours["readers"].setdefault(reader_id, identity)
            if mine != identity:
                raise SopBenchError(f"{reader_id} ran with another identity in {other}")
        done = _done(read_log(out))
        rows = []
        for row in read_log(other):
            if row["domain"] in domains and row["presentation"] in seedless and row["seed"] is None:
                key = log_key(row)
                if key not in done:
                    done.add(key)
                    rows.append(row)
        _append_unlocked(out, rows)
        ours.setdefault("reused_seedless", []).append({"from": str(other), "rows": len(rows)})
        write_manifest(out, ours)
    return len(rows)


def merge_run(config: SopBenchConfig, out: Path, other: Path) -> dict[str, int]:
    """Fold `other`, a copy of the run in `out` kept on another machine, into `out`: its episodes
    and repeats that `out` lacks, its cards' records and sidecars, its readers' identities, its
    dropped tool arguments and its sessions. Both must be the same run (`MERGE_KEYS`, the config)
    with the same cards; a reader that ran on both with different identities is refused, since
    its results would mix software. Merging the same copy again adds nothing."""
    out, other = Path(out), Path(other)
    theirs = read_manifest(other)
    if not theirs:
        raise SopBenchError(f"{other} holds no run to merge")
    with locked(out):
        ours = read_manifest(out)
        if not ours:
            raise SopBenchError(f"{out} holds no run; open it with a phase first")
        if ours.get("config", {}).get("sha256") != config.sha256:
            raise SopBenchError(f"{out} was made from another config")
        if theirs.get("config", {}).get("sha256") != config.sha256:
            raise SopBenchError(f"{other} was made from another config")
        for key in MERGE_KEYS:
            if ours.get(key) != theirs.get(key):
                raise SopBenchError(f"{other} is another run: its {key} differs from {out}'s")
        cards = 0
        for domain, by_seed in theirs.get("cards", {}).items():
            for seed, record in by_seed.items():
                mine = ours["cards"].get(domain, {}).get(seed)
                if mine is not None and mine["sha256"] != record["sha256"]:
                    raise SopBenchError(
                        f"{other}'s card for {domain} at seed {seed} differs from {out}'s"
                    )
                if mine is None:
                    ours["cards"].setdefault(domain, {})[seed] = record
                    cards += 1
        for path in sorted((other / "cards").glob(f"*/*/{SIDECAR_FILE}")):
            target = out / path.relative_to(other)
            if not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        for reader_id, identity in theirs.get("readers", {}).items():
            mine = ours["readers"].setdefault(reader_id, identity)
            if mine != identity:
                raise SopBenchError(
                    f"{reader_id} ran with another identity in {other}: {mine} against {identity}"
                )
        done = _done(read_log(out))
        rows = []
        for row in read_log(other):
            key = log_key(row)
            if key not in done:
                done.add(key)
                rows.append(row)
        _append_unlocked(out, rows)
        for domain, counts in theirs.get("dropped_tool_arguments", {}).items():
            _add_dropped(ours, domain, counts)
        known = {x.get("id") for x in ours["sessions"]}
        ours["sessions"].extend(
            {**session, "merged_from": str(other)}
            for session in theirs.get("sessions", [])
            if session.get("id") is None or session["id"] not in known
        )
        write_manifest(out, ours)
    return {"rows": len(rows), "cards": cards}


def run_readers(
    config: SopBenchConfig,
    out: Path,
    cards_root: Path,
    *,
    domains: Sequence[str] | None = None,
    readers: Sequence[str] | None = None,
    reader_factory: ReaderFactory = default_factory,
    log: Callable[[str], None] = print,
) -> None:
    """Every chosen reader through every chosen domain, skipping what the log holds."""
    manifest = read_manifest(out)
    domains = list(domains or config.domains)
    entries = [e for e in config.readers if readers is None or e.reader_id in readers]
    for entry in entries:
        done = _done(read_log(out))
        reader = reader_factory(entry, config.scripts.get(entry.reader_id))
        try:
            identity = reader.identity()

            def record_identity(current, reader_id=entry.reader_id, actual=identity):
                previous = current["readers"].get(reader_id)
                if previous is not None and previous != actual:
                    raise SopBenchError(
                        f"{reader_id} ran with another identity in {out}; "
                        "use the same reader software as its existing or reused episodes"
                    )
                current["readers"][reader_id] = actual

            manifest = update_manifest(out, record_identity)
            for name in domains:
                domain = config.domain(name)
                tasks = domain.tasks(config.tasks_per_domain)
                tensors = _tensors(manifest, cards_root, name, config.seeds)
                toolbox = domain.toolbox()
                runs = [(p, None) for p in SEEDLESS] + [
                    (Presentation.CARD, s) for s in config.seeds
                ]
                for presentation, seed in runs:
                    pending = [
                        t
                        for t in tasks
                        if (entry.reader_id, name, presentation.value, seed, JOB_ANSWER, t.id)
                        not in done
                    ]
                    tensor = (
                        tensors[seed]
                        if presentation is Presentation.CARD
                        else tensors.get(presentation)
                    )
                    for start in range(0, len(pending), config.batch):
                        chunk = pending[start : start + config.batch]
                        records = run_episodes(
                            reader,
                            presentation,
                            chunk,
                            domain,
                            toolbox,
                            tensor
                            if presentation in (Presentation.PLAIN, Presentation.CARD)
                            else None,
                            max_turns=config.max_turns,
                            turn_tokens=config.turn_tokens,
                            harness=config.harness,
                        )
                        _append(
                            out,
                            [
                                {
                                    "reader": entry.reader_id,
                                    "domain": name,
                                    "presentation": presentation.value,
                                    "seed": seed,
                                    "job": JOB_ANSWER,
                                    **r,
                                }
                                for r in records
                            ],
                        )
                    if pending:
                        log(
                            f"sopbench: {entry.reader_id}: {name}: {presentation.value}"
                            + (f" seed {seed}" if seed is not None else "")
                            + f": {len(pending)} episodes"
                        )
                repeats = [(Presentation.PLAIN, None)] + [
                    (Presentation.CARD, s) for s in config.seeds
                ]
                todo = [
                    (p, s)
                    for p, s in repeats
                    if (entry.reader_id, name, p.value, s, JOB_REPEAT, None) not in done
                ]
                if todo:
                    prompt = build_prompt(Presentation.TEXT, REPEAT_PROMPT, domain.sop)
                    items = [
                        (
                            tensors[s] if p is Presentation.CARD else tensors[Presentation.PLAIN],
                            prompt,
                            domain.sop,
                        )
                        for p, s in todo
                    ]
                    answers = reader.read_embeds_many(items, max_new_tokens=REPEAT_MAX_NEW_TOKENS)
                    _append(
                        out,
                        [
                            {
                                "reader": entry.reader_id,
                                "domain": name,
                                "presentation": p.value,
                                "seed": s,
                                "job": JOB_REPEAT,
                                "answer": a,
                            }
                            for (p, s), a in zip(todo, answers, strict=True)
                        ],
                    )
                if toolbox is not None and toolbox.dropped:
                    update_manifest(
                        out, lambda m, n=name, t=toolbox: _add_dropped(m, n, dict(t.dropped))
                    )
        finally:
            reader.close()


# the decode


def decode_all(
    config: SopBenchConfig,
    out: Path,
    cards_root: Path,
    decode_table,
    *,
    domains: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> None:
    """Each card decoded with the public table (§5.5), the plain embeddings as the control,
    written to `decode/<domain>/<seed>.json` with every readout's text."""
    from skillpass.attacks.decode import decode_report
    from skillpass.card import decoy as decoy_module

    manifest = read_manifest(out)
    table = None
    for name in domains or config.domains:
        domain: Domain = config.domain(name)
        decoy = config.domain(config.decoys[name])
        for seed in config.seeds:
            path = Path(out) / "decode" / name / f"{seed}.json"
            if path.is_file():
                continue
            tensors = _tensors(manifest, cards_root, name, [seed])
            table = table or decode_table()
            ids = np.asarray(table.tokenise(domain.sop))
            decoy_ids = decoy_module.decoy_ids(
                "skill", len(ids), tokenise=table.tokenise, source=decoy.sop
            )
            if not config.components.is_construction:
                decoy_ids = decode_decoy_ids(
                    config.components,
                    len(ids),
                    tokenise=table.tokenise,
                    source=decoy.sop,
                    vocab_size=int(np.asarray(table.table).shape[0]),
                    seed=seed,
                )
            report = decode_report(
                table.table,
                tensors[seed],
                ids,
                decoy_ids,
                detokenise=table.detokenise,
                skill_text=domain.skill().transcription,
                plain=tensors[Presentation.PLAIN],
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
            log(f"sopbench: decoded {name} seed {seed}")

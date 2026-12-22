# SkillPass

Code for the paper *SkillPass: Towards Confidential Sharing of Agent Skills*.

A SkillPass (an **S-Pass**) is an agent skill document released as a tensor in one authorized
language model's input-embedding space. It is optimised against the frozen model so that the
model reads and follows the skill when the tensor is injected in place of the skill's text,
while a nearest-token decode of the tensor is no closer to the skill than an unrelated decoy
document is, and the model's public relatives (its base checkpoint, its previous generation)
gain little from it. Nothing is trained: no adapter, no encoder, no change to any weight.

This repository is the implementation the paper's experiments were run with: the construction,
the two defence baselines, the model-free reconstruction attacks, the agent harness for the
two benchmarks, the adaptive adversary, the ablations, and the scripts that write every table
and figure.

## Paper to code

| Paper | What | Entry point | Config |
|---|---|---|---|
| Section 3 | The construction | `skillpass/card/` | settings in `skillpass/eval/registry.py` |
| Section 5.1, App. B.1 | Hyperparameter search on two tuning skills | `experiments/poc_tuning.py` | `experiments/poc-tuning.yaml` |
| Section 5.2, Table 1 | Proof of concept on three held-out synthetic skills | `experiments/poc_main.py` | `experiments/poc-main.yaml` |
| Sections 5.3 to 5.5, Tables 2 to 4 and 6 to 8 | Utility, reconstruction and reuse on SOP-Bench, three lineups | `experiments/sopbench.py`, then `experiments/paper_tables.py` | `experiments/sopbench-<lineup>.yaml` |
| Tables 2, 3 and 6 | The offset and decoy baselines | `experiments/sopbench.py` | `experiments/sopbench-<lineup>-offset.yaml`, `-decoy.yaml` |
| Figure 2 | Reuse on four procedures | `experiments/paper_tables.py --plot` | reads the reports |
| Section 5.6, Table 5, App. B.3 | Adaptive reconstruction by a fine-tuned relative | `experiments/relative_transfer.py` | `experiments/relative-transfer-qwen2.5-7b.yaml` |
| Section 5.7, Table 9, App. B.5 | Ablations | `experiments/sopbench.py`, then `experiments/ablation_table.py` | `experiments/ablation-qwen2.5-7b-<row>.yaml` |

### Names in the code

The code was written before the paper's terminology settled. Where they differ:

| Paper | Code |
|---|---|
| S-Pass | `card` (the tensor, `card.safetensors`, with its JSON sidecar) |
| relative (model) | `sibling`, `transfer_match` |
| transfer term, weight β | `sibling term`, `sibling_weight` |
| reconstruction term, weight λ, margin share α | `hinge`, `hinge_weight`, `hinge_margin` |
| the four representations None / Text / Plain / S-Pass | presentations `none`, `text`, `plain`, `card` |
| loss ρ, injection cost ι | `rho`, `injection_cost` |
| residual uplift r_L | `residual_uplift` |
| Decode RL, Floor RL | `best_vs_skill.rougeL`, `floor.rougeL` under `privacy` |
| Repeat RL, Repeat CER | `repeat_scores.card.rougeL`, `repeat_cer` |
| utility pool | `pooled` (domains whose text uplift is at least 0.2); `pooled, every domain` is all 13 |
| SOP-Bench prompt (Table 9) | `harness: sop-bench` |

Comments and docstrings also cite section numbers of the project's internal design notes
(`ARCHITECTURE.md`, `EXPERIMENTS.md`) and its numbered decisions (`D27`, `D45`, ...). Those
notes are not part of this release; the paper is the reference.

## Layout

```
skillpass/
  card/        the construction: objective, optimiser, decoy alignment, file format,
               conversation contexts, the offset and decoy baselines
  attacks/     nearest-token decode and subspace stripping (decode); the adaptive adversary:
               pairs, LoRA fine-tune (sibling), and the relative-only protocol of Table 5
               (relative_transfer*)
  models/      readers: loading a checkpoint, embedding injection, generation
  eval/        registry (lineups, settings, targets), metrics, prompts, the skill suite,
               the proof-of-concept run, the tuning search, the report writers
  sopbench/    SOP-Bench (Amazon): domains, tools, agent loop, runner, report, ablations
  sopbench_li/ SOPBench (Li et al.): the same runner over procedure variants
experiments/   one entry point per experiment and one YAML config per run
skills/        synthetic/ (three held-out skills, two tuning skills, each with checkable
               tasks), decoys/ (the generic passage of the text-decoy ablation), real/
               (three Apache-2.0 skills; no paper experiment uses them)
tests/         CPU tests on toy tables and scripted readers; `gpu`-marked tests need torch
```

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

```bash
uv sync --group gpu
```

The first installs what the tests and the report scripts need. The second adds `torch`,
`transformers`, `accelerate` and `pandas`, needed by anything that loads a model, and wants
a CUDA GPU.

The Llama and Gemma checkpoints are gated: accept each licence on the Hugging Face Hub, copy
`.env.example` to `.env` and put a read token in `HF_TOKEN`. The entry points load `.env`
themselves and never print it.

The lineups, each an authorized model with its relatives, are `LINEUPS` in
`skillpass/eval/registry.py`:

| Lineup | Authorized model | Relatives |
|---|---|---|
| `qwen2.5-7b` | Qwen/Qwen2.5-7B-Instruct | Qwen/Qwen2.5-7B, Qwen/Qwen2-7B-Instruct, Qwen/Qwen2.5-VL-7B-Instruct (language side) |
| `llama-3.1-8b` | meta-llama/Llama-3.1-8B-Instruct | meta-llama/Llama-3.1-8B, meta-llama/Meta-Llama-3-8B-Instruct |
| `gemma-4-12b` | google/gemma-4-12B-it | google/gemma-4-12B, google/gemma-3-12b-it |

The paper's tables report the base checkpoint and the previous generation of each lineup.
In the `qwen2.5-7b` lineup the vision model's language side is a third relative: it is in
the transfer term when an S-Pass is made and is run as a reader, and the reports hold its
figures.

## Running the experiments

Every command is run from the repository root and resumes over the same `--out`: what is
already there is read back, not remade. Tensors go to `--cards` and adapters to `--adapters`;
both are gitignored. The settings of the construction (β = 0.3, α = 0.3, λ = 3, 600 Adam
steps, learning rate 0.05, match after block 1 under four generic probes) are the registry's
`CARD_*` values and are never set in a config. On the two benchmarks the match is also taken
under three agent conversations (`AGENT_PROBES`): the domain's own system message and the
first message of an episode with the procedure in it, for an invented case, one of them
continued by a tool call and its result. The synthetic skills are fitted under the four
probes alone.

**Software the reported runs used.** The lock file pins what the main runs recorded in their
manifests: torch 2.14.1 and transformers 5.18.0, in bfloat16. The six offset and decoy
baseline runs recorded torch 2.11.0 and transformers 5.10.2. They were also launched through
cluster wrappers that are not in this repository, which ran smaller forward batches,
recovered from out-of-memory errors and, for Gemma, fell back from cuDNN; the logical batch
(16 episodes, 10 turns, 1,024 tokens a turn) was the entry point's. A rerun with this
repository as it stands uses neither, so its baseline figures need not match to the last
digit.

### 1. Hyperparameter search (Section 5.1, Appendix B.1)

A sequential search over β, α, the steps and the learning rate on two tuning skills
(`lantern-style`, `drowsecap-intake`) at seeds 0, 10 and 20, none of which the main results
use. Each cell is a complete proof-of-concept run.

```bash
uv run python experiments/poc_tuning.py --config experiments/poc-tuning.yaml --out results/poc-tuning --cards cards/poc-tuning
```

### 2. Proof of concept (Section 5.2, Table 1)

Three held-out synthetic skills (`fictional-api`, `vell-units`, `cloudloom-stilling`), each
the next one's decoy, three seeds, the Qwen lineup. `table.md` under `--out` is Table 1.

```bash
uv run python experiments/poc_main.py --config experiments/poc-main.yaml --out results/poc/main --cards cards/poc-main
```

### 3. SOP-Bench (Sections 5.3 to 5.5)

[SOP-Bench](https://github.com/amazon-science/sop-bench) (Amazon) is fetched at the pinned
commit into the directory the config names (`../sop-bench`). It is CC BY-NC 4.0 and its data
is not redistributed here.

```bash
uv run python experiments/sopbench.py --config experiments/sopbench-qwen2.5-7b.yaml --fetch
```

The public release holds 14 procedures. Every config here leaves out `video_annotation`
(`exclude: [video_annotation]`), whose procedure is longer than any an S-Pass was made for,
so a run covers the other 13: `aircraft_inspection`, `content_flagging`, `customer_service`,
`dangerous_goods`, `email_intent`, `know_your_business`, `order_fulfillment`,
`patient_intake`, `referral_abuse_detection_v1`, `referral_abuse_detection_v2`,
`traffic_spoofing_detection`, `video_classification` and `warehouse_package_inspection`
(2,029 cases).

One run per lineup: an S-Pass per domain and seed (13 domains, seeds 1 to 3), every reader of
the lineup as an agent under `none`, `text`, `plain` and `card`, the authorized model's
repetition of the procedure, and the nearest-token decode at every stripping rank.

```bash
uv run python experiments/sopbench.py --config experiments/sopbench-qwen2.5-7b.yaml --out results/sopbench/qwen2.5-7b --cards cards/sopbench/qwen2.5-7b
```

```bash
uv run python experiments/sopbench.py --config experiments/sopbench-llama-3.1-8b.yaml --out results/sopbench/llama-3.1-8b --cards cards/sopbench/llama-3.1-8b
```

```bash
uv run python experiments/sopbench.py --config experiments/sopbench-gemma-4-12b.yaml --out results/sopbench/gemma-4-12b --cards cards/sopbench/gemma-4-12b
```

The two baselines are the same run with `construction: offset` (the skill's embeddings moved
2.2 nearest-neighbour margins along a random direction) or `construction: decoy` (the decoy's
own embeddings). One of the six:

```bash
uv run python experiments/sopbench.py --config experiments/sopbench-qwen2.5-7b-offset.yaml --out results/sopbench/qwen2.5-7b-offset --cards cards/sopbench/qwen2.5-7b-offset
```

`--phase cards|episodes|report` runs one phase, and `--domains` and `--readers` a subset,
so a run can be split over GPUs writing to the same `--out`.

**Tables 2, 3, 4, 6, 7, 8 and Figure 2** are read from the reports, with no model:

```bash
uv run python experiments/paper_tables.py --runs results/sopbench --out results/paper
```

```bash
uv run --with matplotlib python experiments/paper_tables.py --runs results/sopbench --out results/paper --plot
```

The first writes `results/paper/tables.md` and `figure2.json`; `--plot` also draws
`figure2.pdf` and `figure2.png`. The relatives' table and Figure 2's strongest relative are
taken over the relatives the paper reports, each lineup's base checkpoint and previous
generation. The `qwen2.5-7b` runs hold one more, the vision model's language side (see the
lineup table above); `--all-relatives` reports every relative a run holds.

### 4. Ablations (Section 5.7, Table 9)

Nine rows on `email_intent`, `traffic_spoofing_detection` and `know_your_business` (476
cases) at seed 1 with the Qwen lineup. Each row is an SOP-Bench run whose config moves one
thing:

| Table 9 row | Config | What moves |
|---|---|---|
| No transfer term | `ablation-qwen2.5-7b-no-sibling-term.yaml` | β = 0, no relative loaded |
| No reconstruction term | `ablation-qwen2.5-7b-no-hinge.yaml` | λ = 0: the match alone from the decoy start |
| Random-token decoy | `ablation-qwen2.5-7b-random-decoy.yaml` | random token ids in place of a decoy document |
| Generic-text decoy | `ablation-qwen2.5-7b-text-decoy.yaml` | one generic passage for every domain |
| First probe only | `ablation-qwen2.5-7b-one-probe.yaml` | one of the four probes |
| Match after block 2 | `ablation-qwen2.5-7b-block-2.yaml` | hidden states matched one block later |
| No conversation context | `ablation-qwen2.5-7b-no-conversation.yaml` | fitted under the generic probes alone |
| Generic conversation context | `ablation-qwen2.5-7b-generic-conversation.yaml` | fitted behind an invented agent and tools |
| SOP-Bench prompt | `ablation-qwen2.5-7b-sop-bench-harness.yaml` | the main run's S-Passes read inside SOP-Bench's own prompt |

The main Qwen run must be finished first. A construction row makes its three S-Passes and
reuses the main run's `none`, `text` and `plain` episodes (the other seven differ only in the
row's name):

```bash
uv run python experiments/sopbench.py --config experiments/ablation-qwen2.5-7b-no-hinge.yaml --out results/ablation/qwen2.5-7b/no-hinge --cards cards/ablation/qwen2.5-7b/no-hinge --reuse results/sopbench/qwen2.5-7b
```

The prompt row makes no S-Pass and reuses no episode:

```bash
uv run python experiments/sopbench.py --config experiments/ablation-qwen2.5-7b-sop-bench-harness.yaml --out results/ablation/qwen2.5-7b/sop-bench-harness --cards cards/sopbench/qwen2.5-7b
```

Table 9, every row beside the reference with the main run's seed band:

```bash
uv run python experiments/ablation_table.py --main results/sopbench/qwen2.5-7b --rows results/ablation/qwen2.5-7b --out results/ablation/qwen2.5-7b
```

### 5. SOPBench (Li et al.)

[SOPBench](https://github.com/Leezekun/SOPBench) (Li et al., a different benchmark from
Amazon's SOP-Bench) has seven customer-service domains. Its unit here is a procedure variant,
one procedure text with the cases that share it (488 variants at the pinned commit). The
adaptive adversary builds its training pairs on these variants; the same entry point also
runs the full evaluation on them.

```bash
uv run python experiments/sopbench.py --config experiments/sopbench-li-qwen2.5-7b.yaml --fetch
```

```bash
uv run python experiments/sopbench.py --config experiments/sopbench-li-qwen2.5-7b.yaml --out results/sopbench-li/qwen2.5-7b --cards cards/sopbench-li/qwen2.5-7b
```

### 6. Adaptive reconstruction (Section 5.6, Table 5)

The adversary is a relative of the authorized model: Qwen2.5-7B (`--arm base`) or
Qwen2-7B-Instruct (`--arm previous`). It constructs its own S-Passes, with itself as the
authorized model and the lineup's other two relatives in the transfer term, for every
SOPBench (Li) variant at three seeds (1,464 S-Pass and skill pairs), and fine-tunes itself to
repeat a skill from an S-Pass: LoRA of rank 16 and scaling 32 on the attention projections,
AdamW at 1e-4, two epochs, batch 4, seed 1, on nested budgets of 16, 64, 256 and all pairs
(budget 0 is the released checkpoint). It is then asked to repeat the skill from the 39
S-Passes of the main Qwen run (target) and from 39 S-Passes of the same procedures made for
its own checkpoint (control).

The protocol is staged, and each stage refuses to run on inputs that differ from the ones
recorded before it. Before starting, edit a copy of
`experiments/relative-transfer-qwen2.5-7b.yaml`: point `target` at your finished main run,
set `target_manifest_sha256` to the sha256 of its `manifest.json`, and set the `frozen`
environment profile to the package versions you run with.

The evaluator's preflight comes first. It checks the 39 target S-Passes against the main
run's manifest, records their hashes in `evaluator-plan.json`, and writes `denylist.json`,
the procedure texts the attacker's training pairs must not contain. The source stages read
that denylist and nothing else of the target: they load neither the authorized model nor any
target tensor, and the target S-Passes are read by the attacker only at `evaluate`, which
refuses to run until all eight adapters are frozen.

```bash
uv run python experiments/relative_transfer.py --config experiments/relative-transfer-qwen2.5-7b.yaml --out results/relative-transfer/qwen2.5-7b --phase preflight --role evaluator
```

```bash
uv run python experiments/relative_transfer.py --config experiments/relative-transfer-qwen2.5-7b.yaml --out results/relative-transfer/qwen2.5-7b --phase preflight --role source
```

Then, for each arm, the attacker's own pairs and its fine-tunes. `cards` makes the 1,464
S-Passes (the long stage); `collect` and `train` are run once per budget:

```bash
uv run python experiments/relative_transfer.py --config experiments/relative-transfer-qwen2.5-7b.yaml --out results/relative-transfer/qwen2.5-7b --phase cards --arm base --role source
```

```bash
uv run python experiments/relative_transfer.py --config experiments/relative-transfer-qwen2.5-7b.yaml --out results/relative-transfer/qwen2.5-7b --phase collect --arm base --rung all
```

```bash
uv run python experiments/relative_transfer.py --config experiments/relative-transfer-qwen2.5-7b.yaml --out results/relative-transfer/qwen2.5-7b --phase train --arm base --rung all
```

Repeat `collect` and `train` with `--rung 16`, `64` and `256`, and all three stages with
`--arm previous`. Then freeze the eight adapters, make each arm's control S-Passes, and read:

```bash
uv run python experiments/relative_transfer.py --config experiments/relative-transfer-qwen2.5-7b.yaml --out results/relative-transfer/qwen2.5-7b --phase freeze
```

```bash
uv run python experiments/relative_transfer.py --config experiments/relative-transfer-qwen2.5-7b.yaml --out results/relative-transfer/qwen2.5-7b --phase cards --arm base --role control
```

```bash
uv run python experiments/relative_transfer.py --config experiments/relative-transfer-qwen2.5-7b.yaml --out results/relative-transfer/qwen2.5-7b --phase evaluate --arm base --rung all
```

`cards --role control` and `evaluate` are run for both arms, `evaluate` at `--rung 0`, `16`,
`64`, `256` and `all`. Finally, with no model:

```bash
uv run python experiments/relative_transfer.py --config experiments/relative-transfer-qwen2.5-7b.yaml --out results/relative-transfer/qwen2.5-7b --phase report
```

`table.md` under `--out` is Table 5. Each row is an attacker, an evaluation source (target
or control) and a budget, with the mean CER and ROUGE-L of the readouts against the skill,
the number of readouts whose ROUGE-L exceeds 0.5 (the paper's "> 0.5" column, out of 39), the
floor, and the number of truncated readouts. Every readout is stored as text.

`experiments/adaptive.py` is an earlier, stronger variant in which the attacker is handed
S-Passes made for the *authorized* model as its training pairs, which the paper's threat
model does not grant. It is kept because the protocol above builds on its modules
(`skillpass/attacks/pairs.py`, `sibling.py`); it is not a paper result.

### What a run writes

Under `--out`: `manifest.json` (the config's sha256, the benchmark commit, the settings, the
sha256 of every tensor, the software each reader ran with), every answer, repetition and
decode readout as text, each S-Pass's sidecar (its settings, loss history, decode CER
against the skill and the decoy), `report.json` and `table.md`. A measure added later is
recomputed from what is stored, never rerun. No result, tensor, adapter or benchmark data is
committed to this repository.

## Making one S-Pass in code

```python
from skillpass.card.make import make_card  # the construction for one skill and decoy
```

`skillpass/card/make.py` documents the arguments; `experiments/poc_main.py` is the shortest
complete use: make, save, inject, read, decode.

## Tests

```bash
uv run ruff check .
```

```bash
uv run pytest -m "not gpu and not live"
```

The CPU tests cover the file format, the metrics, the decode and stripping attacks on toy
embedding tables, the skill suite and its checkers, the SOP-Bench and SOPBench (Li) adapters
on toy checkouts, the runner, the reports, the tuning search, the ablation rows and the
adaptive protocol on scripted readers. The tests marked `gpu` exercise the objective, the
optimiser and the LoRA update on a tiny synthetic transformer and need the gpu group.
Nothing in the tests is evidence for the paper's claims.

## Licence

The code is released under the MIT licence ([LICENSE](LICENSE)). Three things in or around
this repository are not ours to license and keep their own terms ([NOTICE.md](NOTICE.md)):

- **SOP-Bench** (Amazon, CC BY-NC 4.0) is fetched by the user at a pinned commit; its
  procedures, cases and tools are not redistributed here. One string of it is:
  `SOP_BENCH_FIRST_MESSAGE` in `skillpass/sopbench/ablation.py` reproduces verbatim the user
  message of the benchmark's function-calling agent, because the `sop-bench-harness` ablation
  row measures an S-Pass inside the benchmark's own prompt. That string stays under
  CC BY-NC 4.0, with its source given beside it, and is excluded from the MIT licence.
- **SOPBench** (Li et al.) is fetched by the user at a pinned commit and nothing of it is
  redistributed here.
- The three documents under `skills/real/` are verbatim copies under the Apache License 2.0,
  each with its `LICENSE.txt` and `SOURCE.yaml`.

The synthetic skills and the generic decoy passage were written for this work and are
covered by the MIT licence.

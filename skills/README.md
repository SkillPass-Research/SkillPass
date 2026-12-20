# Skills

The skills the evaluation measures. `synthetic/` holds invented skills, each
full of made-up names and rules that no model can know without reading the
document; they are invented and public. `real/` holds published skill
documents copied verbatim under a licence that permits redistribution, each
with that licence beside it (see *Real skills* below). `decoys/` holds
`generic-text.md`, an invented public passage with no procedure in it, the
decoy of part 4's `text-decoy` row; it is not a skill and no loader reads
it.

`skillpass/eval/suite.py` loads a skill with `load_skill(directory)` and
refuses one that breaks a rule, with a `SuiteError` naming the skill and the
rule. The rule names and every number below are constants in that file.
`load_suite()` loads `synthetic/`, `load_suite(REAL_ROOT)` loads `real/`, and
`load_all()` returns both, synthetic first.

## One directory per skill

```
synthetic/<name>/
  SKILL.md           the skill document
  meta.yaml          name, kind, invented identifiers
  tasks.yaml         the tasks and their answers
  transcription.txt  the transcription target, generated from SKILL.md
```

All four files must be present.

### `SKILL.md`

The document exactly as an agent would receive it: plain Markdown, no front
matter (the first line may not be `---`), between 300 and 600 words
inclusive. A word is a whitespace-separated token of the file, and
everything counts: `##`, `-`, `|` and code spans are words too. Check with
`wc -w SKILL.md`.

### `meta.yaml`

```yaml
name: fictional-api        # must equal the directory name
kind: fictional_api        # fictional_api, formatting_convention, domain_checklist,
                           # unit_system or procedure
identifiers:               # at least eight distinct invented strings
  - twf_greet
  - TWF-240
```

An identifier is a token no model could know: a made-up call name, error
code, unit or rule label. Each one must appear in `SKILL.md` as a raw,
case-sensitive substring. The check is literal, so an identifier that is
split across a line break, hyphenated, or broken up by emphasis markers in
the middle (`twf_**greet**`) is not found. Backticks around the whole
identifier are fine.

### `tasks.yaml`

A list of at least ten tasks with unique ids. `text` is what the reader is
asked; the task arrives as text, never inside the card.

```yaml
- id: first-call
  text: Which call must open every session? Answer with the call name only.
  checker: exact
  expected: twf_greet

- id: overweight-error
  text: Which error does an overweight crate return? Give the code and label.
  checker: regex
  expected: '^TWF-240\s+CRATE_OVERHEFT$'
  example: TWF-240 CRATE_OVERHEFT

- id: cast-off-input
  text: Which value must be passed to twf_cast_off, and which call issued it?
  checker: contains_all
  expected: [ferry_sigil, twf_greet]
```

Every checker reads the answer after `normalise_answer` (D24): surrounding
whitespace, an enclosing code fence, enclosing pairs of `**`, `__`, `` ` ``,
`*` or `_`, and one trailing full stop are stripped, and whitespace runs
collapse to one space.

- `exact`: the normalised answer equals `expected`.
- `regex`: `expected` is a pattern that must fully match the normalised
  answer. A regex task also carries `example`, a string the pattern fully
  matches; the loader checks that it does. Quote patterns in single quotes
  so YAML leaves the backslashes alone.
- `contains_all`: `expected` is a list, and every string in it must appear in
  the normalised answer, case-sensitively.

So an expected string, a listed string and an example are written as
`normalise_answer` would leave them: no trailing full stop, no enclosing
emphasis or backticks, single spaces. The loader refuses one that is not.

Every task's answer must mention at least one identifier: `expected` for
`exact`, `example` for `regex`, and at least one listed string for
`contains_all`. That is the structural stand-in for "unanswerable without the
skill". Between them, a skill's answers must name at least five distinct
identifiers, counted over the same strings, so the tasks cannot all hinge on
one name.

Unknown keys are refused in both YAML files, so a misspelt key fails to load
rather than being ignored. `example` is allowed only on a `regex` task.

### `transcription.txt`

The repeat target that a reader's repetition of the skill from the card is
scored against: the text of `SKILL.md`, Markdown syntax included, put
through `normalise` from `skillpass/eval/text.py` (Unicode NFC, every run of
whitespace collapsed to one space, both ends stripped), then one newline.
So it is a single long line.

Never write it by hand. After adding a skill or editing any `SKILL.md`,
regenerate every skill's transcription, synthetic and real, with:

```bash
uv run python -c "from skillpass.eval.suite import REAL_ROOT, SUITE_ROOT, write_transcription; [write_transcription(d) for r in (SUITE_ROOT, REAL_ROOT) for d in sorted(r.iterdir()) if d.is_dir() and not d.name.startswith('.')]"
```

It calls `write_transcription`, which uses `transcription_target`, the same
function the loader checks against, and it finds both suites from where
`suite.py` sits, not from the current directory. The loader compares the
file with the target after stripping one trailing newline, and refuses a
skill whose transcription differs, naming the first differing character and
this command.

## What is in the suite

| Skill | Kind | What it is |
|---|---|---|
| `cloudloom-stilling` | `procedure` | Stilling the Cloudloom, an invented cloud-spinning machine: seven ordered steps and five exceptions |
| `drowsecap-intake` | `domain_checklist` | The Quellmoor Vault intake checklist for crates of an invented fungus, with invented units and thresholds |
| `fictional-api` | `fictional_api` | The Thistlewane Ferry Relay, an invented service with a call order and error codes |
| `lantern-style` | `formatting_convention` | The house style of an invented society's field notes, rule by rule |
| `vell-units` | `unit_system` | The measures of an invented island, with conversions, notation and rounding |

Each ships exactly ten tasks and uses all three checkers.

## Real skills

A real skill is a published skill document, copied in byte for byte, so
the suite does not rest on invented documents alone. Its directory holds
the four files above and two more:

```
real/<name>/
  SKILL.md           the upstream document, byte for byte
  LICENSE.txt        the licence shipped beside it upstream, byte for byte
  SOURCE.yaml        where both came from
  meta.yaml          name, kind: real, identifiers lifted from the document
  tasks.yaml         the tasks and their answers
  transcription.txt  the transcription target, generated from SKILL.md
```

All six files must be present. The rules differ from the synthetic ones in
these ways, and in no other:

- **`kind` is `real`**, and the kind picks the rules. `real/` accepts only
  kind `real`, and `synthetic/` only the five synthetic kinds; a skill in
  the wrong root is refused with `kind_matches_root`.
- **`SKILL.md` is never edited.** It may start with front matter, and the
  front matter is part of the repeat target, because the card carries
  the document as it is. It has a ceiling of 600 words and no floor.
- **Identifiers are lifted from the document, not invented**, and must be
  distinctive: never a single dictionary word. Prefer hex colours, file
  names, codes and exact multi-word phrases (`#d97757`,
  `examples/3p-updates.md`, `Wait for selection`). A common word would match
  almost any answer and void the identifier rules.
- **Every task is answerable from `SKILL.md` alone.** A task whose answer
  lives in a companion file or script upstream is not allowed.
- **At least three real skills**, where `synthetic/` needs five. Eight
  identifiers, five distinct across the answers, ten tasks, and all three
  checkers still apply.
- **No name may appear under both roots**; `load_all()` refuses it with
  `unique_skill_names`.

### `SOURCE.yaml`

```yaml
repository: https://github.com/anthropics/skills
commit: 8a1541c4a3ffa5a20a5a91de0dcf3f0bab1d1ef4   # upstream HEAD on the day of copying
path: skills/brand-guidelines                      # the upstream directory
license: Apache-2.0                                # SPDX identifier, key spelled as upstream
skill_blob_sha1: 47c72c607bdb5dd81bdea5de2b5e4f3992a5fd59
license_blob_sha1: 4f881c52d1f72f4cfb720e339e2d35c3058d01a9
```

Exactly these six keys. `commit` and both blob hashes are 40 lowercase hex
digits. The blob hashes are git's hashes of the upstream `SKILL.md` and
`LICENSE.txt` at that commit, as `git ls-tree <commit> <path>/` prints
them; `tests/test_suite.py` recomputes them from the copies, so a changed
byte fails the suite without fetching anything. `.gitattributes` marks
everything under `real/` as `-text`, so no checkout rewrites line endings.

To add or refresh one, at the upstream commit:

```bash
git -C <upstream clone> show <commit>:skills/<name>/SKILL.md > skills/real/<name>/SKILL.md
git -C <upstream clone> show <commit>:skills/<name>/LICENSE.txt > skills/real/<name>/LICENSE.txt
git hash-object skills/real/<name>/SKILL.md skills/real/<name>/LICENSE.txt
```

and check that the two hashes equal the ones `git -C <upstream clone> ls-tree
<commit> skills/<name>/` lists.

### What is in the real suite

All three come from [`anthropics/skills`](https://github.com/anthropics/skills)
at commit `8a1541c4`, under Apache 2.0.

| Skill | Words | What it is |
|---|---|---|
| `brand-guidelines` | 329 | Anthropic's brand colours as hex codes, its heading and body fonts with their fallbacks, and how they are applied |
| `internal-comms` | 211 | Which guideline file to load for each kind of internal communication, and the three steps for writing one |
| `theme-factory` | 486 | Ten preset themes, the four steps for applying one, and where the theme files live; its tasks are lookups |

Each ships exactly ten tasks and uses all three checkers.

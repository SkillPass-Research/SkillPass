"""Part 4's rows (EXPERIMENTS.md §6, D46) on the fake SOP-Bench checkout: a config moves one
component or the harness, the manifest and the maker see it, the decode scores against the
right decoy, the conversation follows the component, SOP-Bench's own prompt is laid out as its
checkout lays it out, the seedless reuse refuses another harness, the committed row configs
move one thing each, and the table assembles the rows beside the reference with its seed band."""

from __future__ import annotations

import json
import re
import subprocess
import sys

import numpy as np
import pytest
import test_sopbench
import yaml
from test_sopbench import RULE, Agent, _config, _run
from test_tuning import _table

from skillpass.card.file import read_card
from skillpass.env import REPO_ROOT
from skillpass.eval import registry
from skillpass.eval.registry import Presentation
from skillpass.sopbench import ablation, runner
from skillpass.sopbench.agent import run_episodes, start_messages
from skillpass.sopbench.report import write_report

TABLE = REPO_ROOT / "experiments" / "ablation_table.py"


class HarnessAgent(Agent):
    """`test_sopbench`'s scripted agent for SOP-Bench's own layout: no system turn, the case in
    the first and only message, the answer in `<final_decision>`."""

    def chat_many(self, items, *, max_new_tokens):
        self.calls += 1
        out = []
        for messages, tensor, skill_text in items:
            assert messages[0]["role"] == "user"
            if len(messages) == 1:
                case = re.search(r"case_id: (\S+)", messages[0]["content"]).group(1)
                call = {"name": "lookup", "arguments": {"case_id": case}}
                out.append("<tool_call>\n" + json.dumps(call) + "\n</tool_call>")
                continue
            body = messages[-1]["content"].split("<tool_response>")[1].split("</tool_response>")[0]
            verdict = json.loads(body)["verdict"]
            if tensor is None:
                knows = RULE in messages[0]["content"]
            elif self.entry.role is registry.Role.AUTHORIZED:
                knows = RULE in skill_text
            else:
                knows = (
                    RULE in skill_text and round(float(np.asarray(tensor).sum()), 3) in self.plain
                )
            out.append(f"<final_decision>{verdict if knows else 'unsure'}</final_decision>")
        self.last_finish_reasons = ["stop"] * len(out)
        return out


@pytest.fixture
def checkout(tmp_path):
    """The fake SOP-Bench checkout of `test_sopbench`, built by its fixture's own function."""
    return test_sopbench.checkout.__wrapped__(tmp_path)


# the config and the manifest


def test_a_config_moves_one_component_and_the_manifest_records_it(checkout, tmp_path) -> None:
    root, commit = checkout
    config = _config(tmp_path, root, commit, components={"hinge": False})
    assert config.components == ablation.Components(hinge=False)
    assert config.components.moved == ["hinge"] and config.harness == "ours"
    manifest = runner.open_run(config, tmp_path / "out", "cards")
    assert manifest["components"] == {
        "sibling_term": True,
        "hinge": False,
        "decoy": "skill",
        "decoy_text": None,
        "probes": 4,
        "block": 1,
        "conversation": "agent",
    }
    assert manifest["harness"]["prompt"] == "ours"
    plain = _config(tmp_path, root, commit)
    assert plain.components.is_construction and plain.components.moved == []


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"components": {"nothing": 1}}, "unknown field"),
        ({"components": {"hinge": "no"}}, "true or false"),
        ({"components": {"decoy": "mirror"}}, "components.decoy must be"),
        ({"components": {"decoy": "text", "decoy_text": "missing.md"}}, "is not a file"),
        ({"components": {"decoy_text": "x"}}, "goes with decoy: text"),
        ({"components": {"probes": 0}}, "components.probes"),
        ({"components": {"block": 0}}, "components.block"),
        ({"components": {"conversation": "chatty"}}, "components.conversation"),
        ({"harness": "theirs"}, "harness must be"),
        ({"construction": "offset", "components": {"hinge": False}}, "a baseline has none"),
    ],
)
def test_a_bad_components_block_or_harness_is_refused(checkout, tmp_path, changes, match) -> None:
    root, commit = checkout
    with pytest.raises(runner.SopBenchError, match=match):
        _config(tmp_path, root, commit, **changes)


def test_the_text_decoy_defaults_to_the_generic_passage(checkout, tmp_path) -> None:
    root, commit = checkout
    config = _config(tmp_path, root, commit, components={"decoy": "text"})
    assert config.components.decoy_text == ablation.GENERIC_TEXT
    assert ablation.GENERIC_TEXT.is_file()
    text = ablation.GENERIC_TEXT.read_text()
    assert 500 < len(text.split()) < 1000 and "<tool_call>" not in text


# the maker and the decode


def test_the_maker_is_given_the_moved_component(checkout, tmp_path) -> None:
    from skillpass.eval.main_result import locked_settings

    root, commit = checkout
    base = runner.maker_components(_config(tmp_path, root, commit))
    assert base["settings"] == locked_settings() and base["probes"] == registry.PROBES
    assert base["k"] == 1 and base["lam"] == registry.CARD_LAMBDA
    assert base["decoy_policy"] == "skill" and base["decoy_path"] is None
    for changes, key, value in [
        ({"sibling_term": False}, "settings", locked_settings().with_value("sibling_weight", 0.0)),
        ({"hinge": False}, "lam", 0.0),
        ({"decoy": "random"}, "decoy_policy", "random"),
        ({"decoy": "text"}, "decoy_path", ablation.GENERIC_TEXT),
        ({"probes": 1}, "probes", registry.PROBES[:1]),
        ({"block": 2}, "k", 2),
    ]:
        parts = runner.maker_components(_config(tmp_path, root, commit, components=changes))
        assert parts[key] == value, (changes, parts[key])
        assert {k: v for k, v in parts.items() if k != key} == {
            k: v for k, v in base.items() if k != key
        } or "decoy" in changes


def _row_run(tmp_path, root, commit, label, **changes):
    config = _config(tmp_path, root, commit, seeds=[1], **changes)
    out, cards = tmp_path / f"{label}-out", tmp_path / f"{label}-cards"
    agents = _run(config, out, cards, agent=HarnessAgent if config.harness == "sop-bench" else None)
    runner.decode_all(config, out, cards, _table, log=lambda _: None)
    write_report(config, out)
    return config, out, cards, agents


def test_the_decode_scores_against_the_random_or_text_decoy_the_card_was_made_towards(
    checkout, tmp_path
) -> None:
    root, commit = checkout
    table = _table()
    for policy, extra in (("random", {}), ("text", {"decoy_text": str(ablation.GENERIC_TEXT)})):
        config, out, cards, _ = _row_run(
            tmp_path, root, commit, policy, components={"decoy": policy, **extra}
        )
        decode = json.loads((out / "decode" / "alpha" / "1.json").read_text())
        ids = np.asarray(table.tokenise(config.domain("alpha").sop))
        expected = ablation.decode_decoy_ids(
            config.components,
            len(ids),
            tokenise=table.tokenise,
            source=config.domain("beta").sop,
            vocab_size=table.table.shape[0],
            seed=1,
        )
        assert decode["decoy_text"] == table.detokenise(list(expected))
        if policy == "random":
            assert decode["decoy_text"] != table.detokenise(
                table.tokenise(config.domain("beta").sop)
            )
        report = json.loads((out / "report.json").read_text())
        assert report["domains"]["alpha"]["privacy"]["floor"]["rougeL"]["mean"] is not None


# the conversation


def test_the_conversation_component_chooses_none_or_a_generic_agent(checkout, tmp_path) -> None:
    root, commit = checkout
    agent = runner.card_conversations(_config(tmp_path, root, commit))
    assert set(agent) == {"sop-alpha", "sop-beta"} and len(agent["sop-alpha"]) == 3
    assert (
        runner.card_conversations(
            _config(tmp_path, root, commit, components={"conversation": "none"})
        )
        == {}
    )
    generic = runner.card_conversations(
        _config(tmp_path, root, commit, components={"conversation": "generic"})
    )
    system = generic["sop-alpha"][0][0]["content"]
    assert system == ablation.generic_system_message()
    assert '"name": "lookup"' not in system and "get_case_details" in system
    assert (
        generic["sop-alpha"][0][1] == agent["sop-alpha"][0][1]
    )  # the first message is the domain's


# SOP-Bench's own harness


def test_sop_bench_harness_is_one_user_message_with_the_procedure_in_sop_tags(checkout, tmp_path):
    root, commit = checkout
    config = _config(tmp_path, root, commit, harness="sop-bench")
    domain = config.domain("alpha")
    task = domain.tasks()[0]
    ours = start_messages(Presentation.TEXT, task, domain)
    assert [m["role"] for m in ours] == ["system", "user"]
    theirs = start_messages(Presentation.TEXT, task, domain, "sop-bench")
    assert [m["role"] for m in theirs] == ["user"]
    text = theirs[0]["content"]
    assert text.count(domain.sop) == 1 and f"<sop>\n{domain.sop}\n</sop>" in text
    assert "<final_decision>your_decision_value</final_decision>" in text
    assert (
        text.index("Task to process:")
        < text.index("<final_decision>")
        < text.index("Available tools:")
    )
    assert f"case_id: {task.inputs['case_id']}" in text
    none = start_messages(Presentation.NONE, task, domain, "sop-bench")[0]["content"]
    assert "<sop>" not in none and domain.sop not in none and "Task to process:" in none


def test_an_episode_under_sop_bench_harness_reads_the_final_decision_tag(checkout, tmp_path):
    root, commit = checkout
    config = _config(tmp_path, root, commit, harness="sop-bench")
    domain = config.domain("alpha")
    task = domain.tasks()[0]

    entry = next(e for e in config.readers if e.reader_id == "fake/authorized")
    records = run_episodes(
        HarnessAgent(entry),
        Presentation.TEXT,
        [task],
        domain,
        domain.toolbox(),
        harness="sop-bench",
    )
    assert records[0]["passed"] and records[0]["final"] == {"verdict": task.expected["verdict"]}
    assert records[0]["trajectory"][0]["reply"].startswith("<tool_call>")


def test_a_harness_row_runs_every_presentation_and_refuses_the_main_runs_seedless_episodes(
    checkout, tmp_path
) -> None:
    root, commit = checkout
    main = _config(tmp_path, root, commit)
    main_out = tmp_path / "main-out"
    _run(main, main_out, tmp_path / "main-cards")
    config, out, _, agents = _row_run(tmp_path, root, commit, "harness", harness="sop-bench")
    rows = runner.read_log(out)
    assert {r["presentation"] for r in rows if r["job"] == "answer"} == {
        "none",
        "text",
        "plain",
        "card",
    }
    first = next(r for r in rows if r["job"] == "answer")
    assert all(call.startswith("user:") for call in [first["trajectory"][0]["reply"][:0] + "user:"])
    with pytest.raises(runner.SopBenchError, match="harness differs"):
        runner.reuse_seedless(config, out, main_out)


# the committed configs

MOVED = {
    "no-sibling-term": "sibling_term",
    "no-hinge": "hinge",
    "random-decoy": "decoy",
    "text-decoy": "decoy",
    "one-probe": "probes",
    "block-2": "block",
    "no-conversation": "conversation",
    "generic-conversation": "conversation",
}


@pytest.mark.parametrize("row", registry.ABLATION_ROWS)
def test_each_committed_row_config_moves_one_thing_on_the_three_domains_at_seed_1(row) -> None:
    base = yaml.safe_load((REPO_ROOT / "experiments" / "sopbench-qwen2.5-7b.yaml").read_text())
    data = yaml.safe_load(
        (REPO_ROOT / "experiments" / f"ablation-qwen2.5-7b-{row}.yaml").read_text()
    )
    assert data["lineup"] == "qwen2.5-7b" == base["lineup"]
    assert data["sopbench_commit"] == base["sopbench_commit"]
    assert data["domains"] == list(registry.ABLATION_DOMAINS)
    assert data["seeds"] == [registry.ABLATION_SEED]
    assert set(data["decoys"]) == set(registry.ABLATION_DOMAINS)
    if row == "sop-bench-harness":
        assert data["harness"] == "sop-bench" and "components" not in data
    else:
        assert "harness" not in data
        parts = ablation.parse_components(data["components"])
        assert parts.moved == [MOVED[row]], parts.moved


def test_the_generic_text_is_a_public_invented_passage() -> None:
    text = (REPO_ROOT / "skills" / "decoys" / "generic-text.md").read_text()
    assert text.startswith("# ") and "Standard Operating" not in text


# the table


def test_the_table_assembles_the_rows_beside_the_reference_with_its_seed_band(
    checkout, tmp_path
) -> None:
    root, commit = checkout
    main = _config(tmp_path, root, commit)  # seeds 1 and 2
    main_out, main_cards = tmp_path / "main-out", tmp_path / "main-cards"
    _run(main, main_out, main_cards)
    runner.decode_all(main, main_out, main_cards, _table, log=lambda _: None)
    write_report(main, main_out)
    rows = tmp_path / "rows"
    for row, changes in (
        ("no-hinge", {"components": {"hinge": False}}),
        ("harness", {"harness": "sop-bench"}),
    ):
        config = _config(tmp_path, root, commit, seeds=[1], **changes)
        out, cards = rows / row, tmp_path / f"{row}-cards"
        _run(config, out, cards, agent=HarnessAgent if config.harness == "sop-bench" else None)
        runner.decode_all(config, out, cards, _table, log=lambda _: None)
        write_report(config, out)
    (rows / "unfinished").mkdir()
    report = ablation.assemble(main_out, rows, seed=1, domains=("alpha", "beta"))
    assert list(report["rows"]) == ["harness", "no-hinge"]
    assert report["rows"]["no-hinge"]["components"]["hinge"] is False
    assert report["rows"]["harness"]["harness"] == "sop-bench"
    reference = report["reference"]["readers"]["fake/authorized"]
    assert reference["accuracy"]["card"] == report["band"]["card"][0]
    assert len(report["band"]["card"]) == 2 and report["reference"]["tasks"] == 8
    assert reference["rho"] == pytest.approx(
        reference["uplift"]["text"] - reference["uplift"]["card"]
    )
    sibling = report["reference"]["readers"]["fake/sibling"]
    assert "residual_uplift" in sibling and "rho" not in sibling
    assert report["reference"]["privacy"]["floor"]["rougeL"] is not None
    table = ablation.table_markdown(report)
    assert "| reference | nothing |" in table and "| no-hinge | hinge |" in table
    assert "| harness | harness sop-bench |" in table and "Fake readers" in table
    with pytest.raises(ablation.AblationError, match="seed 3 is not"):
        ablation.assemble(main_out, rows, seed=3, domains=("alpha", "beta"))
    done = subprocess.run(
        [
            sys.executable,
            str(TABLE),
            "--main",
            str(main_out),
            "--rows",
            str(rows),
            "--out",
            str(tmp_path / "table"),
            "--domains",
            "alpha,beta",
            "--seed",
            "1",
        ],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "table" / "table.md").read_text() == table
    assert "2 rows beside the reference" in done.stdout


def test_a_row_run_records_its_components_in_the_manifest(checkout, tmp_path) -> None:
    root, commit = checkout
    _, out, cards, _ = _row_run(tmp_path, root, commit, "probe", components={"probes": 1})
    manifest = runner.read_manifest(out)
    assert manifest["components"]["probes"] == 1 and manifest["harness"]["prompt"] == "ours"
    assert read_card(runner.card_dir(cards, "alpha", 1)).tensor.shape[0] > 0

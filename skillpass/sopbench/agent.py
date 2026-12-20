"""The tool-calling agent: one episode per task, every episode of a batch advanced a turn at a time.

The conversation opens with a system message describing the tools and how to call them, the
same for every presentation and every reader, so no reader depends on its chat template's own
tool format. The first user message is the `text` presentation's prompt (D19): the reading
instruction, the procedure, then the task; `none` has the task alone; `plain` and `card` are the
`text` conversation with the tensor in the procedure's place (`Reader.chat_many`). Each reply's
tool calls are run and their results returned as the next user message; an episode ends at a
reply with no tool call, or after `max_turns`. Its answer is the last `<final_output>` JSON.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from skillpass.eval.prompts import SEPARATOR, TASK_PREFIX, TEXT_INSTRUCTION
from skillpass.eval.registry import Presentation
from skillpass.sopbench.domain import (
    TOOL_RESPONSE_TAG,
    Domain,
    Task,
    ToolBox,
    default_task_text,
    final_answer,
    tool_calls,
)

MAX_TURNS = 10
"""Turns per episode, as SOP-Bench's function-calling agent allows."""
TURN_TOKENS = 1024
"""The token budget of one reply. At 512, the first run cut off most replies on the longest
procedure, from the procedure as text and from the card alike."""
BATCH = 16
"""Episodes advanced together; each turn is one batched generation of at most this many."""

SYSTEM = (
    "You are an agent that completes tasks by calling tools. To call a tool, reply with one or "
    'more blocks of the form\n<tool_call>\n{"name": <tool name>, "arguments": {<arguments>}}'
    "\n</tool_call>\nand nothing after them; each result comes back in a <tool_response> block. "
    "When you have your final answer, reply with it and no tool call.\n\nAvailable tools:\n"
)


def system_message(domain: Domain) -> str:
    """The benchmark's own instructions, where it has any, then ours and the tools."""
    text = SYSTEM + json.dumps(domain.tools, indent=1)
    return f"{domain.system_text}\n\n{text}" if domain.system_text else text


def task_text(task: Task, domain: Domain | None = None) -> str:
    """What the agent is asked: the domain's rendering of the case, SOP-Bench's by default."""
    return domain.task_text(task) if domain is not None else default_task_text(task)


def card_conversations(domain: Domain, system: str | None = None) -> list[list[dict[str, str]]]:
    """The agent conversations a card for `domain` is fitted under beside the generic probes
    (D41): each `registry.AGENT_PROBES` turn after the domain's own system message and the
    `text` presentation's first message, the procedure in it once, exactly as an episode
    begins. The cases are invented; only the system message is the domain's, unless `system`
    gives another (a part 4 row's generic agent, D46)."""
    from skillpass.eval.registry import AGENT_PROBES

    conversations = []
    for i, probe in enumerate(AGENT_PROBES):
        task = Task(f"probe-{i}", dict(probe.inputs), dict.fromkeys(probe.fields, ""))
        messages = [
            {"role": "system", "content": system if system is not None else system_message(domain)},
            {"role": "user", "content": first_message(Presentation.TEXT, task, domain)},
        ]
        if probe.exchange is not None:
            call, response = probe.exchange
            messages += [
                {"role": "assistant", "content": call},
                {"role": "user", "content": response},
            ]
        conversations.append(messages)
    return conversations


def harness_answer_tags(harness: str) -> tuple[str, ...]:
    from skillpass.sopbench.ablation import HARNESS_SOP_BENCH, SOP_BENCH_ANSWER_TAG

    return (SOP_BENCH_ANSWER_TAG,) if harness == HARNESS_SOP_BENCH else ()


def start_messages(
    presentation: Presentation, task: Task, domain: Domain, harness: str = "ours"
) -> list[dict[str, str]]:
    """The conversation an episode starts from. Ours: the domain's system message and the
    presentation's first message. SOP-Bench's (D46): its one user message, no system message,
    the procedure between `<sop>` tags, with the tools and our call format appended."""
    from skillpass.sopbench.ablation import HARNESS_SOP_BENCH, sop_bench_messages

    if harness == HARNESS_SOP_BENCH:
        return sop_bench_messages(
            None if presentation is Presentation.NONE else domain.sop,
            task_text(task, domain),
            SYSTEM + json.dumps(domain.tools, indent=1),
        )
    return [
        {"role": "system", "content": system_message(domain)},
        {"role": "user", "content": first_message(presentation, task, domain)},
    ]


def first_message(presentation: Presentation, task: Task, domain: Domain) -> str:
    question = TASK_PREFIX + task_text(task, domain)
    if presentation is Presentation.NONE:
        return question
    return TEXT_INSTRUCTION + SEPARATOR + domain.sop + SEPARATOR + question


def run_tools(
    env: Any, reply: str, domain: Domain | None = None, made: list[dict[str, Any]] | None = None
) -> str | None:
    """The `<tool_response>` blocks for the reply's calls, or `None` when it makes none. A tool's
    refusal, or a call that is not valid JSON, goes back to the agent as an error. Each call made
    is appended to `made` as `{"name", "arguments", "result", "error"}`, for the judge."""
    calls = domain.read_tool_calls(reply) if domain is not None else tool_calls(reply)
    if not calls:
        return None
    out = []
    for call in calls:
        arguments = call.get("arguments") if isinstance(call, dict) else None
        error = None
        try:
            if "_unparsed" in call or "name" not in call or not isinstance(arguments, dict):
                raise ValueError("the tool call is not a JSON object with a name and arguments")
            result = env.call(call["name"], dict(arguments))
        except Exception as exc:  # noqa: BLE001 - the agent sees the tool's own refusal
            error = f"{type(exc).__name__}: {exc}"
            result = {"error": error}
        if made is not None:
            made.append(
                {
                    "name": str(call.get("name", "")),
                    "arguments": dict(arguments) if isinstance(arguments, dict) else None,
                    "result": result,
                    "error": error,
                }
            )
        out.append(f"{TOOL_RESPONSE_TAG}\n{json.dumps(result, default=str)}\n</tool_response>")
    return "\n".join(out)


@dataclass
class Episode:
    task: Task
    messages: list[dict[str, str]]
    domain: Domain
    env: Any
    turns: list[dict[str, Any]] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    finished: bool = False
    extra_tags: tuple[str, ...] = ()
    """Answer tags the harness asks for beside the domain's own."""

    def record(self) -> dict[str, Any]:
        final = None
        tags = tuple(self.domain.answer_tags) + tuple(
            t for t in self.extra_tags if t not in self.domain.answer_tags
        )
        for turn in reversed(self.turns):
            final = final_answer(turn["reply"], tags, list(self.task.expected))
            if final is not None:
                break
        verdict = self.domain.judge(self.task, self.calls, self.env, final)
        return {
            "task": self.task.id,
            "expected": self.task.expected,
            "final": verdict.get("final", final),
            "passed": bool(verdict["passed"]),
            "lenient": bool(verdict.get("lenient", verdict["passed"])),
            "turns": len(self.turns),
            "tool_calls": len(self.calls),
            "finished": self.finished,
            "trajectory": self.turns,
            **({"judge": verdict["judge"]} if "judge" in verdict else {}),
        }


def run_episodes(
    reader,
    presentation: Presentation,
    tasks: Sequence[Task],
    domain: Domain,
    toolbox: ToolBox,
    tensor=None,
    *,
    max_turns: int = MAX_TURNS,
    turn_tokens: int = TURN_TOKENS,
    harness: str = "ours",
) -> list[dict[str, Any]]:
    """Every task's episode under `presentation`, in task order; `tensor` is the `plain` or
    `card` tensor and `None` otherwise. `harness` is ours, or SOP-Bench's own prompt (D46)."""
    injected = presentation in (Presentation.PLAIN, Presentation.CARD)
    if injected and tensor is None:
        raise ValueError(f"the {presentation.value} presentation needs its tensor")
    episodes = [
        Episode(
            task,
            start_messages(presentation, task, domain, harness),
            domain,
            domain.episode_env(toolbox, task),
            extra_tags=harness_answer_tags(harness),
        )
        for task in tasks
    ]
    for _ in range(max_turns):
        live = [e for e in episodes if not e.finished]
        if not live:
            break
        items = [
            (e.messages, tensor if injected else None, domain.sop if injected else None)
            for e in live
        ]
        replies = reader.chat_many(items, max_new_tokens=turn_tokens)
        for episode, reply in zip(live, replies, strict=True):
            reply = reply.split(TOOL_RESPONSE_TAG)[0]  # a result the model writes is not one
            episode.messages.append({"role": "assistant", "content": reply})
            response = run_tools(episode.env, reply, domain, episode.calls)
            episode.turns.append({"reply": reply, "tools": response})
            if response is None:
                episode.finished = True
            else:
                episode.messages.append({"role": "user", "content": response})
    return [e.record() for e in episodes]

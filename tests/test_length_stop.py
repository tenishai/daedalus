"""A reply cut off by max_tokens (finish_reason "length") on the litellm engine.

Its tool calls never run: each gets an error result telling the model to re-issue it.
A cut-off reply with no tool call follows tools.on_truncated (default: reply, as before).
"""

import asyncio
import copy

from daedalus.agent import Agent
from daedalus.bundle import Bundle
from daedalus.protocols import LLMResponse, ToolCall
from daedalus.task import ReasonCode, Task, TaskState
from tests.fakes import FakeTools, ScriptedLLM
from tests.test_agent_tools import READ_SPEC, WRITE_SPEC, make_agent


class SnapshotLLM(ScriptedLLM):
    """Keeps a copy of what each call sent (ScriptedLLM keeps the live list)."""

    async def complete(self, messages, tools=None):
        reply = await super().complete(messages, tools=tools)
        self.calls[-1] = copy.deepcopy(messages)
        return reply


def cut(*calls, text=""):
    return LLMResponse(text=text, tool_calls=list(calls), finish_reason="length")


WRITE = ToolCall(id="w1", name="files__write", arguments={"path": "/a", "content": "half"})


async def test_tool_calls_of_a_cut_reply_are_not_run(tmp_path):
    llm = SnapshotLLM(cut(WRITE), "done")
    tools = FakeTools([READ_SPEC, WRITE_SPEC])
    agent = make_agent(tmp_path, allow=["files.write"], llm=llm, tools=tools)
    task = await agent.handle_task(Task.from_text("write it"))
    assert tools.calls == []
    assert task.agent_text() == "done" and task.state is not TaskState.FAILED
    sent = llm.calls[-1]
    assert sent[-2]["role"] == "assistant" and sent[-2]["tool_calls"][0]["id"] == "w1"
    assert sent[-1] == {
        "role": "tool",
        "tool_call_id": "w1",
        "content": sent[-1]["content"],
    }
    assert sent[-1]["content"].startswith('Tool call "files.write" was not executed')
    assert "Re-issue the tool call" in sent[-1]["content"]


async def test_a_complete_reply_runs_its_tool_calls_as_before(tmp_path):
    ok = LLMResponse(text="", tool_calls=[WRITE], finish_reason="tool_calls")
    tools = FakeTools([READ_SPEC, WRITE_SPEC], {"files.write": "ok"})
    agent = make_agent(tmp_path, allow=["files.write"], llm=ScriptedLLM(ok, "done"), tools=tools)
    await agent.handle_task(Task.from_text("write it"))
    assert len(tools.calls) == 1


async def test_salvaged_calls_from_a_cut_reply_are_not_run(tmp_path):
    text = '<tool_call>{"name": "files__write", "arguments": {"path": "/a"}}</tool_call>'
    llm = SnapshotLLM(cut(text=text), "done")
    tools = FakeTools([READ_SPEC, WRITE_SPEC])
    agent = make_agent(
        tmp_path, allow=["files.write"], llm=llm, tools=tools,
        tools_extra="  salvage_text_calls: true\n",
    )
    await agent.handle_task(Task.from_text("write it"))
    assert tools.calls == []
    assert llm.calls[-1][-1]["content"].startswith('Tool call "files.write" was not executed')


async def test_a_cut_reply_without_calls_is_the_answer_by_default(tmp_path):
    agent = make_agent(tmp_path, allow=[], llm=ScriptedLLM(cut(text="partial")))
    task = await agent.handle_task(Task.from_text("go"))
    assert task.state is not TaskState.FAILED
    assert task.agent_text().startswith("partial\n\n[reply truncated")


async def test_on_truncated_fail_marks_the_task_failed(tmp_path):
    agent = make_agent(
        tmp_path, allow=[], llm=ScriptedLLM(cut(text="partial")),
        tools_extra="  on_truncated: fail\n",
    )
    task = await agent.handle_task(Task.from_text("go"))
    assert task.state is TaskState.FAILED and task.reason_code is ReasonCode.BUDGET_EXHAUSTED
    assert task.agent_text().startswith("partial\n\n[reply truncated")


async def test_on_truncated_continue_asks_the_model_to_carry_on(tmp_path):
    llm = SnapshotLLM(cut(text="thinking..."), "finished")
    agent = make_agent(tmp_path, allow=[], llm=llm, tools_extra="  on_truncated: continue\n")
    task = await agent.handle_task(Task.from_text("go"))
    assert task.agent_text() == "finished"
    sent = llm.calls[-1]
    assert sent[-2] == {"role": "assistant", "content": "thinking..."}
    assert sent[-1]["role"] == "user" and "cut off by the output token limit" in sent[-1]["content"]


async def test_on_truncated_continue_is_bounded_by_max_steps_when_set(tmp_path):
    llm = ScriptedLLM(*[cut(text="more") for _ in range(20)])
    agent = make_agent(
        tmp_path, allow=[], llm=llm,
        tools_extra="  on_truncated: continue\n  max_steps: 10\n  on_exhausted: stop\n",
    )
    task = await agent.handle_task(Task.from_text("go"))
    assert task.state is TaskState.FAILED and task.reason_code is ReasonCode.POLICY_VIOLATION
    assert len(llm.calls) == 10


class AlwaysCutLLM:
    """Every reply is cut off by max_tokens, after a short wait, so only time ends it."""

    def __init__(self):
        self.calls = 0

    async def complete(self, messages, tools=None):
        self.calls += 1
        await asyncio.sleep(0.01)
        return cut(text="more")


async def test_on_truncated_continue_is_bounded_by_the_tasks_time(tmp_path):
    # No max_steps (the default): the task's time is the bound, as for any other step.
    (tmp_path / "agent.yaml").write_text(
        "name: x\nmodel:\n  id: m\ntask_timeout: 0.5\n"
        "tools:\n  provider: none\n  on_truncated: continue\n  allow: []\n"
    )
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are x.")
    llm = AlwaysCutLLM()
    agent = Agent(Bundle.load(tmp_path), llm=llm, tools=FakeTools([]))
    task = await asyncio.wait_for(agent.handle_task(Task.from_text("go")), 5)
    assert task.state is TaskState.FAILED and task.reason_code is ReasonCode.ESCALATION
    assert llm.calls > 1


def big_cut(*calls, text=""):
    return LLMResponse(
        text=text, tool_calls=list(calls), finish_reason="length",
        input_tokens=5000, output_tokens=10,
    )


async def test_a_cut_reply_with_calls_over_the_context_limit_stops_the_task(tmp_path):
    # Refusing the calls would send a still larger prompt: context_tokens comes first.
    llm = ScriptedLLM(*[big_cut(WRITE) for _ in range(5)], "done")
    tools = FakeTools([READ_SPEC, WRITE_SPEC])
    agent = make_agent(
        tmp_path, allow=["files.write"], llm=llm, tools=tools,
        tools_extra="  context_tokens: 4000\n  on_exhausted: stop\n",
    )
    task = await agent.handle_task(Task.from_text("write it"))
    assert len(llm.calls) == 1 and tools.calls == []
    assert task.state is TaskState.FAILED and task.reason_code is ReasonCode.BUDGET_EXHAUSTED


async def test_on_truncated_continue_over_the_context_limit_stops_the_task(tmp_path):
    llm = ScriptedLLM(*[big_cut(text="more") for _ in range(5)], "done")
    agent = make_agent(
        tmp_path, allow=[], llm=llm,
        tools_extra="  on_truncated: continue\n  context_tokens: 4000\n  on_exhausted: stop\n",
    )
    task = await agent.handle_task(Task.from_text("go"))
    assert len(llm.calls) == 1
    assert task.state is TaskState.FAILED and task.reason_code is ReasonCode.BUDGET_EXHAUSTED

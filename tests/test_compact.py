"""tools.compact: the litellm loop stubs old tool results once the prompt grows.

Off by default: a bundle without the block must send exactly what it sent before.
"""

import asyncio
import copy

import pytest

from daedalus.agent import Agent
from daedalus.bundle import Bundle
from daedalus.engines.litellm import compact_tool_results
from daedalus.protocols import LLMResponse, ToolCall
from daedalus.task import ReasonCode, Task
from tests.fakes import FakeTools, ScriptedLLM
from tests.test_agent_tools import READ_SPEC, make_agent

BIG = "x" * 5000


class SnapshotLLM(ScriptedLLM):
    """ScriptedLLM keeps a reference to the live message list; this keeps a copy of
    what each call actually sent."""

    async def complete(self, messages, tools=None):
        reply = await super().complete(messages, tools=tools)
        self.calls[-1] = copy.deepcopy(messages)
        return reply


def read_turn(i, input_tokens):
    return LLMResponse(
        text="",
        tool_calls=[ToolCall(id=f"c{i}", name="files__read", arguments={"path": f"/f{i}"})],
        input_tokens=input_tokens,
    )


def tool_messages(sent):
    return [m for m in sent if m["role"] == "tool"]


async def run(tmp_path, tools_extra, *turns, result=BIG, events=None):
    llm = SnapshotLLM(*turns, "done")
    agent = make_agent(
        tmp_path, allow=["files.read"], llm=llm,
        tools=FakeTools([READ_SPEC], {"files.read": result}), tools_extra=tools_extra,
    )
    if events is not None:
        agent.on_event = events.append
    task = await agent.handle_task(Task.from_text("read them all"))
    return llm, task


async def test_without_the_block_every_result_is_resent_whole(tmp_path):
    llm, task = await run(tmp_path, "", *(read_turn(i, 900_000) for i in range(6)))
    assert task.agent_text() == "done"
    last = tool_messages(llm.calls[-1])
    assert len(last) == 6 and all(m["content"] == BIG for m in last)


async def test_old_results_are_stubbed_once_the_prompt_reaches_at_tokens(tmp_path):
    extra = "  compact:\n    at_tokens: 1000\n    keep_recent: 2\n"
    llm, task = await run(tmp_path, extra, *(read_turn(i, 1000) for i in range(5)))
    assert task.agent_text() == "done"
    last = tool_messages(llm.calls[-1])
    assert [m["tool_call_id"] for m in last] == [f"c{i}" for i in range(5)]
    assert [m["content"] for m in last[-2:]] == [BIG, BIG]
    for i, m in enumerate(last[:-2]):
        assert m["content"].startswith("[earlier result removed to save context: files__read")
        assert f'"/f{i}"' in m["content"] and "5000 characters" in m["content"]


async def test_nothing_is_stubbed_below_at_tokens(tmp_path):
    extra = "  compact:\n    at_tokens: 1000\n    keep_recent: 1\n"
    llm, _ = await run(tmp_path, extra, *(read_turn(i, 999) for i in range(4)))
    assert all(m["content"] == BIG for m in tool_messages(llm.calls[-1]))


async def test_short_results_are_kept_whole(tmp_path):
    extra = "  compact:\n    at_tokens: 10\n    keep_recent: 1\n    min_chars: 100\n"
    llm, _ = await run(tmp_path, extra, *(read_turn(i, 50) for i in range(4)), result="short")
    assert all(m["content"] == "short" for m in tool_messages(llm.calls[-1]))


async def test_a_compaction_is_traced(tmp_path):
    events = []
    extra = "  compact:\n    at_tokens: 1000\n    keep_recent: 1\n"
    await run(tmp_path, extra, *(read_turn(i, 2000) for i in range(3)), events=events)
    compacts = [e for e in events if e["type"] == "compact"]
    assert compacts and compacts[0]["input_tokens"] == 2000
    assert compacts[0]["results"] == 1 and compacts[0]["chars_removed"] > 4000


def test_the_threshold_must_sit_below_context_tokens(tmp_path):
    from daedalus.bundle import BundleError

    with pytest.raises((BundleError, ValueError)):
        make_agent(
            tmp_path, allow=["files.read"],
            tools_extra="  context_tokens: 1000\n  compact:\n    at_tokens: 1000\n",
        )


def test_compact_replaces_messages_and_is_idempotent():
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function",
             "function": {"name": "files__read", "arguments": '{"path": "/a"}'}},
            {"id": "b", "type": "function",
             "function": {"name": "files__read", "arguments": '{"path": "/b"}'}},
        ]},
        {"role": "tool", "tool_call_id": "a", "content": BIG},
        {"role": "tool", "tool_call_id": "b", "content": BIG},
    ]
    original = messages[2]
    assert compact_tool_results(messages, keep_recent=1, min_chars=1000)[0] == 1
    assert original["content"] == BIG  # the old dict is untouched; the slot was replaced
    assert messages[2]["tool_call_id"] == "a" and messages[3]["content"] == BIG
    assert compact_tool_results(messages, keep_recent=1, min_chars=0) == (0, 0)


def _history(*calls):
    """A user message, then one assistant call and its tool result per (id, name, path,
    content) tuple."""
    messages = [{"role": "user", "content": "go"}]
    for call_id, name, path, content in calls:
        messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": call_id, "type": "function",
             "function": {"name": name, "arguments": f'{{"path": "{path}"}}'}}]})
        messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
    return messages


def _content(messages, call_id):
    return next(m["content"] for m in messages
                if m.get("role") == "tool" and m["tool_call_id"] == call_id)


def test_a_stale_view_of_a_file_goes_before_an_older_unique_one():
    messages = _history(
        ("a", "files__read", "/only-once", BIG),
        ("b", "files__read", "/twice", BIG),
        ("c", "files__read", "/twice", BIG),   # the newer read of /twice
        ("d", "exec__run", "", "ok"),
    )
    # Room for one stub: it must be the stale /twice view, not the older /only-once.
    count, _ = compact_tool_results(messages, keep_recent=1, min_chars=100, target_chars=1)
    assert count == 1
    assert _content(messages, "b").startswith("[earlier result removed")
    assert "later read of the same file" in _content(messages, "b")
    assert _content(messages, "a") == BIG and _content(messages, "c") == BIG


def test_stubbing_stops_once_the_target_is_removed():
    messages = _history(*[(f"r{i}", "files__read", f"/f{i}", BIG) for i in range(5)])
    count, removed = compact_tool_results(messages, keep_recent=1, min_chars=100,
                                          target_chars=6000)
    assert count == 2 and removed >= 6000          # oldest two, then stop
    assert _content(messages, "r2") == BIG


def test_a_stub_keeps_the_error_lines():
    log = "\n".join(["compiling crate"] * 300 + [
        "test review::tests::tainted ... FAILED",
        "thread 'main' panicked at crates/core/src/review.rs:340",
    ] + ["noise"] * 300)
    messages = _history(("t", "exec__run", "", log), ("u", "exec__run", "", "ok"))
    compact_tool_results(messages, keep_recent=1, min_chars=100)
    stub = _content(messages, "t")
    assert "review::tests::tainted ... FAILED" in stub
    assert "panicked at crates/core/src/review.rs:340" in stub
    assert "compiling crate" not in stub


def test_the_error_lines_are_capped():
    log = "\n".join(f"error number {i}" for i in range(100))
    messages = _history(("t", "exec__run", "", log), ("u", "exec__run", "", "ok"))
    compact_tool_results(messages, keep_recent=1, min_chars=100)
    assert _content(messages, "t").count("error number") == 12


def test_two_different_parts_of_one_file_are_not_stale_views():
    def part(call_id, offset):
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": call_id, "type": "function", "function": {
                "name": "files__read",
                "arguments": f'{{"path": "/big", "offset": {offset}, "limit": 200}}'}}]}
    messages = [
        {"role": "user", "content": "go"},
        *_history(("a", "files__read", "/older", BIG))[1:],
        part("p1", 1), {"role": "tool", "tool_call_id": "p1", "content": BIG},
        part("p2", 201), {"role": "tool", "tool_call_id": "p2", "content": BIG},
        part("p3", 201), {"role": "tool", "tool_call_id": "p3", "content": BIG},
        *_history(("d", "exec__run", "", "ok"))[1:],
    ]
    # Room for one stub. p2 is stale (p3 read the same part); p1 is not, since nothing
    # read lines 1-200 again.
    count, _ = compact_tool_results(messages, keep_recent=1, min_chars=100, target_chars=1)
    assert count == 1
    assert "later read of the same file" in _content(messages, "p2")
    assert _content(messages, "p1") == BIG and _content(messages, "a") == BIG
    # With no target, p1 and the older read are stubbed too, but never called replaced.
    compact_tool_results(messages, keep_recent=1, min_chars=100)
    assert _content(messages, "p1").startswith("[earlier result removed")
    assert "later read" not in _content(messages, "p1")


def test_a_whole_file_read_makes_an_earlier_part_stale():
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "p", "type": "function",
            "function": {"name": "files__read",
                         "arguments": '{"path": "/big", "offset": 1, "limit": 200}'}}]},
        {"role": "tool", "tool_call_id": "p", "content": BIG},
        *_history(("w", "files__read", "/big", BIG), ("d", "exec__run", "", "ok"))[1:],
    ]
    compact_tool_results(messages, keep_recent=1, min_chars=100, target_chars=1)
    assert "later read of the same file" in _content(messages, "p")


def test_a_stub_no_shorter_than_its_result_is_not_made():
    errors = "\n".join(f"error: assertion failed in test_case_number_{i:02d} at line {i}"
                       for i in range(12))
    content = errors + "\n" + "y" * max(0, 1001 - len(errors) - 1)
    messages = _history(("a", "files__read", "/" + "p" * 190, content),
                        ("d", "exec__run", "", "ok"))
    assert compact_tool_results(messages, keep_recent=1, min_chars=1000) == (0, 0)
    assert _content(messages, "a") == content


class SlowLastReadTools:
    """files.read answers BIG at once, except for /hang, which never returns."""

    async def tools(self):
        return [READ_SPEC]

    async def call(self, name, payload):
        if payload.get("path") == "/hang":
            await asyncio.Event().wait()
        return BIG


async def test_the_step_that_ran_out_of_time_is_not_compacted(tmp_path):
    # Only the last step's prompt reaches at_tokens, and its tool call runs past the
    # landing: the loop stops there, so the wrap-up sees the earlier results whole.
    def read(i, path, input_tokens):
        return LLMResponse(text="", tool_calls=[
            ToolCall(id=f"c{i}", name="files__read", arguments={"path": path})],
            input_tokens=input_tokens)
    llm = SnapshotLLM(read(1, "/f1", 10), read(2, "/f2", 10), read(3, "/hang", 50000),
                      "partial")
    (tmp_path / "agent.yaml").write_text(
        "name: x\nmodel:\n  id: m\ntask_timeout: 0.5\n"
        "tools:\n  provider: none\n  compact:\n    at_tokens: 40000\n    keep_recent: 1\n"
        "  allow: [files.read]\n"
    )
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are x.")
    agent = Agent(Bundle.load(tmp_path), llm=llm, tools=SlowLastReadTools())
    task = await asyncio.wait_for(agent.handle_task(Task.from_text("go")), 5)
    assert task.reason_code is ReasonCode.ESCALATION
    wrap_up = llm.calls[-1]
    assert llm.tools_seen[-1] is None
    assert [m["content"] for m in tool_messages(wrap_up)][:2] == [BIG, BIG]


def test_a_non_scalar_offset_is_not_a_read_key():
    # A malformed call (files.read refuses it) must not crash compaction later.
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "p", "type": "function",
            "function": {"name": "files__read",
                         "arguments": '{"path": "/big", "offset": 1, "limit": 5}'}}]},
        {"role": "tool", "tool_call_id": "p", "content": BIG},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "q", "type": "function",
            "function": {"name": "files__read", "arguments": '{"path": "/big", "offset": [1]}'}}]},
        {"role": "tool", "tool_call_id": "q", "content": BIG},
        *_history(("d", "exec__run", "", "ok"))[1:],
    ]
    count, _ = compact_tool_results(messages, keep_recent=1, min_chars=100)
    assert count == 2
    assert "later read" not in _content(messages, "p")


class WholeReadRefusedTools:
    """files.read answers a part, and refuses a whole-file read, as files.read does
    for a file over max_bytes."""

    async def tools(self):
        return [READ_SPEC]

    async def call(self, name, payload):
        if payload.get("offset") is None and payload.get("limit") is None:
            raise ValueError("'/big' exceeds the 200000-byte read limit")
        return BIG


async def test_a_later_read_that_failed_does_not_make_an_earlier_one_stale(tmp_path):
    def read(i, arguments, input_tokens=10):
        return LLMResponse(text="", tool_calls=[
            ToolCall(id=f"c{i}", name="files__read", arguments=arguments)],
            input_tokens=input_tokens)
    llm = SnapshotLLM(
        read(1, {"path": "/big", "offset": 1, "limit": 200}),
        read(2, {"path": "/big"}),                       # refused
        read(3, {"path": "/other", "offset": 1, "limit": 5}, input_tokens=50000),
        "done",
    )
    agent = make_agent(
        tmp_path, allow=["files.read"], llm=llm, tools=WholeReadRefusedTools(),
        tools_extra="  compact:\n    at_tokens: 40000\n    keep_recent: 1\n",
    )
    await agent.handle_task(Task.from_text("go"))
    first = next(m["content"] for m in tool_messages(llm.calls[-1])
                 if m["tool_call_id"] == "c1")
    assert first.startswith("[earlier result removed")   # stubbed as an old result
    assert "later read" not in first                     # but never called replaced


async def test_a_malformed_offset_in_the_history_does_not_crash_compaction(tmp_path):
    def read(i, arguments, input_tokens=10):
        return LLMResponse(text="", tool_calls=[
            ToolCall(id=f"c{i}", name="files__read", arguments=arguments)],
            input_tokens=input_tokens)
    llm = SnapshotLLM(
        read(1, {"path": "/big", "offset": [1]}),
        read(2, {"path": "/big", "offset": 1, "limit": 5}),
        read(3, {"path": "/big", "offset": [1]}, input_tokens=50000),
        "done",
    )
    agent = make_agent(
        tmp_path, allow=["files.read"], llm=llm,
        tools=FakeTools([READ_SPEC], {"files.read": BIG}),
        tools_extra="  compact:\n    at_tokens: 40000\n    keep_recent: 1\n",
    )
    task = await agent.handle_task(Task.from_text("go"))
    assert task.agent_text() == "done"

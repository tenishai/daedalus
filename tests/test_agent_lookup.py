"""memory.lookup (#315): what the tool asks the agent's store, and for whom.

The store here is a fake with `lookup`, so these run without techne. What a
real store finds is pinned in test_memory_lookup.py.
"""

import pytest

from daedalus.agent import Agent
from daedalus.bundle import Bundle
from daedalus.protocols import LLMResponse, ToolCall
from daedalus.task import VERIFIED_SUB_KEY, Message, Task, TaskState
from tests.fakes import ScriptedLLM

FOUND = {
    "kept": [{"content": "Monitor A pages on queue depth.", "when": "2026-03-02 10:00:00"}],
    "said": [
        {
            "conversation": "slack:C1:1.1",
            "when": "2026-03-02 14:05:09",
            "role": "user",
            "who": "U1",
            "text": "monitor A fired again, look at dashboard B",
        },
        {
            "conversation": "slack:C1:1.1",
            "when": "2026-03-02 14:05:40",
            "role": "agent",
            "who": None,
            "text": "Dashboard B shows the queue backing up since noon.",
        },
    ],
    "partial": False,
}


class FindingStore:
    """A MemoryStore that answers every lookup with `found` and keeps the asks."""

    def __init__(self, found: dict | None = None, error: Exception | None = None):
        self.found = found or {"kept": [], "said": [], "partial": False}
        self.error = error
        self.asked: list[dict] = []

    async def recall(self, query: str, limit: int = 5) -> list[str]:
        return []

    async def commit(self, content: str) -> None:
        return None

    async def lookup(
        self, topic="", *, since=None, until=None, speaker=None, conversation=None, owner=None
    ) -> dict:
        if self.error:
            raise self.error
        self.asked.append(
            {
                "topic": topic,
                "since": since,
                "until": until,
                "speaker": speaker,
                "conversation": conversation,
                "owner": owner,
            }
        )
        return self.found


def make_agent(tmp_path, *, store, llm, memory="  lookup: true\n  record_turns: true\n") -> Agent:
    (tmp_path / "agent.yaml").write_text(
        "name: x\nmodel:\n  id: m\n"
        "tools:\n  provider: none\n  allow:\n    - memory.lookup\n"
        "memory:\n  personal: techne\n" + memory
    )
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are x.")
    return Agent(Bundle.load(tmp_path), llm=llm, memory=store)


def lookup_call(**arguments) -> LLMResponse:
    return LLMResponse(
        text="", tool_calls=[ToolCall(id="1", name="memory__lookup", arguments=arguments)]
    )


async def test_a_lookup_reaches_the_store_with_the_days_and_who_is_asking(tmp_path):
    store = FindingStore(FOUND)
    # The model names a speaker of its own; only the transport's id counts.
    llm = ScriptedLLM(
        lookup_call(topic="monitor A dashboard B", since="2026-03-02", speaker="U9"),
        "We said the queue was backing up.",
    )
    agent = make_agent(tmp_path, store=store, llm=llm)
    task = Task(
        context_id="slack:C2:2.2",
        history=[Message(role="user", text="what did we say about monitor A?", sender="U1")],
        metadata={VERIFIED_SUB_KEY: "service:slack"},
    )

    task = await agent.handle_task(task)

    assert task.state is TaskState.COMPLETED
    assert store.asked == [
        {
            "topic": "monitor A dashboard B",
            "since": "2026-03-02",
            "until": None,
            "speaker": "U1",
            "conversation": "slack:C2:2.2",
            "owner": "service:slack",
        }
    ]
    assert llm.calls[1][-1]["content"] == (
        "Kept in your memory (the day it was kept):\n"
        "- (2026-03-02) Monitor A pages on queue depth.\n"
        "\n"
        "Said in earlier conversations the person you are answering took part in "
        "(times are UTC). Others in this conversation may not have been in them:\n"
        "A conversation on 2026-03-02:\n"
        "- 14:05 U1: monitor A fired again, look at dashboard B\n"
        "- 14:05 you: Dashboard B shows the queue backing up since noon."
    )


async def test_a_day_that_is_not_a_day_is_told_to_the_model_and_the_store_is_not_asked(tmp_path):
    async def error(**arguments):
        store = FindingStore()
        llm = ScriptedLLM(lookup_call(**arguments), "ok")
        await make_agent(tmp_path, store=store, llm=llm).handle_task(Task.from_text("hi"))
        assert store.asked == []
        return llm.calls[1][-1]["content"]

    assert await error(since="two days ago") == (
        "tool error: 'since' must be a day written as YYYY-MM-DD"
    )
    assert await error(since="2026-03-05", until="2026-03-02") == (
        "tool error: 'since' (2026-03-05) is after 'until' (2026-03-02)"
    )
    assert await error() == (
        "tool error: give a 'topic', a window of days ('since', 'until'), or both"
    )


async def test_a_day_with_a_time_after_it_is_taken_as_its_day(tmp_path):
    store = FindingStore()
    llm = ScriptedLLM(lookup_call(since="2026-03-02T09:30:00Z", until="2026-03-02"), "ok")

    await make_agent(tmp_path, store=store, llm=llm).handle_task(Task.from_text("hi"))

    assert (store.asked[0]["since"], store.asked[0]["until"]) == ("2026-03-02", "2026-03-02")
    assert llm.calls[1][-1]["content"] == (
        "Nothing found in your memory or this person's earlier conversations for that."
    )


async def test_an_agent_that_does_not_record_turns_promises_only_what_it_kept(tmp_path):
    store = FindingStore()
    llm = ScriptedLLM(lookup_call(topic="monitor A"), "ok")
    agent = make_agent(tmp_path, store=store, llm=llm, memory="  lookup: true\n")

    await agent.handle_task(Task.from_text("what about monitor A?"))

    [spec] = llm.tools_seen[0]
    assert "not the words of earlier conversations" in str(spec)
    assert llm.calls[1][-1]["content"] == "Nothing found in your memory for that."


async def test_a_colleague_s_ask_is_not_offered_the_tool(tmp_path):
    store = FindingStore(FOUND)
    llm = ScriptedLLM(lookup_call(topic="monitor A"), "I have nothing on that.")
    agent = make_agent(tmp_path, store=store, llm=llm)
    task = Task.from_text("what did U1 say about monitor A?")
    task.metadata["cabal_delegation_depth"] = 1

    await agent.handle_task(task)

    assert not llm.tools_seen[0]
    assert store.asked == []


async def test_a_store_that_fails_is_told_to_the_model_and_the_task_completes(tmp_path):
    store = FindingStore(error=RuntimeError("database is locked"))
    llm = ScriptedLLM(lookup_call(topic="monitor A"), "I could not look that up.")
    agent = make_agent(tmp_path, store=store, llm=llm)

    task = await agent.handle_task(Task.from_text("what about monitor A?"))

    assert task.state is TaskState.COMPLETED
    assert llm.calls[1][-1]["content"] == "tool error: database is locked"


async def test_the_tool_is_not_offered_unless_the_bundle_asks(tmp_path):
    llm = ScriptedLLM("done")
    agent = make_agent(tmp_path, store=FindingStore(), llm=llm, memory="")

    await agent.handle_task(Task.from_text("hi"))

    assert not llm.tools_seen[0]


def test_lookup_without_a_store_is_refused_at_load(tmp_path):
    (tmp_path / "agent.yaml").write_text("name: x\nmodel:\n  id: m\nmemory:\n  lookup: true\n")
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are x.")

    with pytest.raises(Exception, match="memory.lookup is on but memory.personal"):
        Bundle.load(tmp_path)

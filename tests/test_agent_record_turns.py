"""Recording every turn (#192): what the agent hands its store after a task.

The store here is a fake with `record_turn`, so these run without techne. The
rows that reach a real store are pinned in test_memory_record_turns.py.
"""

import pytest

from daedalus.agent import Agent
from daedalus.bundle import Bundle
from daedalus.memory.turns import FOLLOWED_ROW, FOLLOWED_TEXT
from daedalus.protocols import LLMResponse, ToolCall
from daedalus.task import FOLLOWED_KEY, VERIFIED_SUB_KEY, Message, Task, TaskState
from tests.fakes import FakeTools, ScriptedLLM

GET_SPEC = {"name": "monitors.get", "description": "read a monitor", "parameters": {}}


class TurnStore:
    """A MemoryStore that keeps every turn it was handed."""

    def __init__(self, error: Exception | None = None):
        self.turns: list[tuple[str, list[dict], str | None]] = []
        self.error = error

    async def recall(self, query: str, limit: int = 5) -> list[str]:
        return []

    async def commit(self, content: str) -> None:
        return None

    async def record_turn(self, conversation, rows, *, owner=None) -> None:
        if self.error:
            raise self.error
        self.turns.append((conversation, rows, owner))


def make_agent(tmp_path, *, store, llm, record="  record_turns: true\n", tools=None) -> Agent:
    (tmp_path / "agent.yaml").write_text(
        "name: x\nmodel:\n  id: m\n"
        "tools:\n  provider: none\n  allow:\n    - monitors.*\n"
        "memory:\n  personal: techne\n" + record
    )
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are x.")
    return Agent(
        Bundle.load(tmp_path), llm=llm, memory=store, tools=tools or FakeTools([GET_SPEC])
    )


def tool_turn(*calls: ToolCall) -> LLMResponse:
    return LLMResponse(text="", tool_calls=list(calls))


async def test_a_turn_reaches_the_store_as_the_person_the_tools_and_the_reply(tmp_path):
    store = TurnStore()
    llm = ScriptedLLM(
        tool_turn(ToolCall(id="1", name="monitors__get", arguments={"name": "A"})),
        "monitor A is quiet",
    )
    tools = FakeTools([GET_SPEC], {"monitors.get": "state: ok"})
    agent = make_agent(tmp_path, store=store, llm=llm, tools=tools)
    task = Task(
        context_id="slack:C1:1.1",
        history=[Message(role="user", text="how is monitor A?", sender="U1")],
        metadata={VERIFIED_SUB_KEY: "service:slack"},
    )

    task = await agent.handle_task(task)

    assert task.state is TaskState.COMPLETED
    [(conversation, rows, owner)] = store.turns
    assert (conversation, owner) == ("slack:C1:1.1", "service:slack")
    assert rows == [
        {"kind": "person", "text": "how is monitor A?", "speaker": "U1"},
        {
            "kind": "tool",
            "tool": "monitors.get",
            "text": 'arguments: {"name": "A"}\nresult (ok): state: ok',
        },
        {"kind": "reply", "text": "monitor A is quiet"},
    ]


async def test_a_later_turn_hands_over_only_itself(tmp_path):
    store = TurnStore()
    agent = make_agent(tmp_path, store=store, llm=ScriptedLLM("first", "second"))
    task = Task(context_id="c", history=[Message(role="user", text="one", sender="U1")])
    task = await agent.handle_task(task)
    task.history.append(Message(role="user", text="two", sender="U2"))

    await agent.handle_task(task)

    assert store.turns[1][1] == [
        {"kind": "person", "text": "two", "speaker": "U2"},
        {"kind": "reply", "text": "second"},
    ]


async def test_a_followed_conversation_says_so_once(tmp_path):
    store = TurnStore()
    agent = make_agent(tmp_path, store=store, llm=ScriptedLLM("first", "second"))
    task = Task(
        context_id="slack:C1:1.1",
        history=[Message(role="user", text="one", sender="U1")],
        metadata={FOLLOWED_KEY: True},
    )
    task = await agent.handle_task(task)
    task.history.append(Message(role="user", text="two", sender="U1"))

    await agent.handle_task(task)

    mark = {"kind": "tool", "tool": FOLLOWED_ROW, "text": FOLLOWED_TEXT}
    assert store.turns[0][1][0] == mark
    assert mark not in store.turns[1][1]


async def test_the_room_s_sender_is_the_speaker_only_when_the_room_is_believed(tmp_path):
    async def speaker(sub):
        store = TurnStore()
        agent = make_agent(tmp_path, store=store, llm=ScriptedLLM("ok"))
        metadata = {"room_sender": {"email": "ada@example.com"}, VERIFIED_SUB_KEY: sub}
        await agent.handle_task(
            Task(history=[Message(role="user", text="hello")], metadata=metadata)
        )
        return store.turns[0][1][0].get("speaker")

    assert await speaker("service:kobo") == "ada@example.com"
    assert await speaker("agent:other") is None


async def test_a_name_the_room_sends_is_recorded_beside_the_sign_in(tmp_path):
    store = TurnStore()
    agent = make_agent(tmp_path, store=store, llm=ScriptedLLM("ok"))
    sender = {"email": "ada@example.com", "name": " Ada\nLovelace <x> "}
    task = Task(
        history=[Message(role="user", text="hello")],
        metadata={"room_sender": sender, VERIFIED_SUB_KEY: "service:kobo"},
    )

    await agent.handle_task(task)

    person = store.turns[0][1][0]
    assert task.history[0].sender_label.endswith("<ada@example.com>, in the room's chat")
    # A name cannot carry brackets of its own: the address shown is the room's.
    assert (person["speaker"], person["name"]) == ("ada@example.com", "Ada Lovelace x")


async def test_a_colleague_s_ask_is_recorded_as_an_agent_s_line(tmp_path):
    store = TurnStore()
    agent = make_agent(tmp_path, store=store, llm=ScriptedLLM("ok"))
    task = Task.from_text("is the count done?")
    task.metadata.update({"cabal_delegation_depth": 1, "daedalus_asked_by": "helper"})

    await agent.handle_task(task)

    assert store.turns[0][1][0]["speaker"] == "agent:helper"


async def test_a_store_that_fails_is_traced_and_the_task_still_completes(tmp_path):
    store = TurnStore(error=RuntimeError("disk is full"))
    agent = make_agent(tmp_path, store=store, llm=ScriptedLLM("done"))
    events = []
    agent.on_event = events.append

    task = await agent.handle_task(Task(history=[Message(role="user", text="hi")]))

    assert task.state is TaskState.COMPLETED
    assert task.agent_text() == "done"
    assert [e for e in events if e["type"] == "turn_record_error"] == [
        {"type": "turn_record_error", "error": "disk is full"}
    ]


async def test_nothing_is_recorded_unless_the_bundle_asks(tmp_path):
    store = TurnStore()
    agent = make_agent(tmp_path, store=store, llm=ScriptedLLM("done"), record="")

    await agent.handle_task(Task(history=[Message(role="user", text="hi")]))

    assert store.turns == []


def test_recording_turns_without_a_store_is_refused_at_load(tmp_path):
    (tmp_path / "agent.yaml").write_text(
        "name: x\nmodel:\n  id: m\nmemory:\n  record_turns: true\n"
    )
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are x.")

    with pytest.raises(Exception, match="memory.record_turns is on but memory.personal"):
        Bundle.load(tmp_path)

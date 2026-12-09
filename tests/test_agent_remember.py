"""memory.remember (#316): what the tool hands the agent's store, and for whom.

The store here is a fake with `remember`, so these run without techne. What a
real store keeps is pinned in test_memory_remember.py.
"""

import pytest

from daedalus.agent import Agent
from daedalus.bundle import Bundle
from daedalus.protocols import LLMResponse, ToolCall
from daedalus.task import VERIFIED_SUB_KEY, Message, Task, TaskState
from tests.fakes import ScriptedLLM

FACT = "The deploy freeze starts on Thursday at 5pm."


class KeepingStore:
    """A MemoryStore that keeps every statement it was asked to remember."""

    def __init__(self, error: Exception | None = None):
        self.kept: list[dict] = []
        self.error = error

    async def recall(self, query: str, limit: int = 5) -> list[str]:
        return []

    async def commit(self, content: str) -> None:
        return None

    async def remember(
        self, fact, *, speaker=None, conversation=None, owner=None, **held
    ) -> dict:
        if self.error:
            raise self.error
        # `held` is {"top": False} when the runtime holds the row below the top.
        self.kept.append(
            {"fact": fact, "speaker": speaker, "conversation": conversation, "owner": owner}
            | held
        )
        if "password" in fact:
            return {"id": len(self.kept), "outcome": "saved", "redacted": True}
        return {"id": len(self.kept), "outcome": "saved"}


def make_agent(tmp_path, *, store, llm, remember="  remember: true\n") -> Agent:
    (tmp_path / "agent.yaml").write_text(
        "name: x\nmodel:\n  id: m\n"
        "tools:\n  provider: none\n  allow:\n    - memory.remember\n"
        "memory:\n  personal: techne\n" + remember
    )
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are x.")
    return Agent(Bundle.load(tmp_path), llm=llm, memory=store)


def remember_call(**arguments) -> LLMResponse:
    return LLMResponse(
        text="", tool_calls=[ToolCall(id="1", name="memory__remember", arguments=arguments)]
    )


async def test_a_statement_reaches_the_store_with_who_said_it_and_where(tmp_path):
    store = KeepingStore()
    # The model names a speaker of its own; only the transport's id counts.
    llm = ScriptedLLM(remember_call(fact=FACT, speaker="U9"), "Noted.")
    agent = make_agent(tmp_path, store=store, llm=llm)
    task = Task(
        context_id="slack:C1:1.1",
        history=[Message(role="user", text="remember the freeze is Thursday 5pm", sender="U1")],
        metadata={VERIFIED_SUB_KEY: "service:slack"},
    )

    task = await agent.handle_task(task)

    assert task.state is TaskState.COMPLETED
    assert store.kept == [
        {
            "fact": FACT,
            "speaker": "U1",
            "conversation": "slack:C1:1.1",
            "owner": "service:slack",
        }
    ]
    assert llm.calls[1][-1]["content"] == "Remembered."


async def test_the_room_s_sender_is_the_speaker_only_when_the_room_is_believed(tmp_path):
    async def speaker(sub):
        store = KeepingStore()
        agent = make_agent(tmp_path, store=store, llm=ScriptedLLM(remember_call(fact=FACT), "ok"))
        metadata = {"room_sender": {"email": "ada@example.com"}, VERIFIED_SUB_KEY: sub}
        await agent.handle_task(
            Task(history=[Message(role="user", text="remember this")], metadata=metadata)
        )
        return store.kept[0]["speaker"]

    assert await speaker("service:kobo") == "ada@example.com"
    assert await speaker("agent:other") is None


async def test_what_a_colleague_asks_to_have_kept_is_kept_as_that_agent_s(tmp_path):
    async def kept(**metadata):
        store = KeepingStore()
        llm = ScriptedLLM(remember_call(fact=FACT), "Kept.")
        agent = make_agent(tmp_path, store=store, llm=llm)
        task = Task.from_text("remember the freeze is Thursday 5pm")
        task.metadata.update({"cabal_delegation_depth": 1, **metadata})
        await agent.handle_task(task)
        assert [tool["function"]["name"] for tool in llm.tools_seen[0]] == ["memory__remember"]
        return store.kept[0]

    # A program's id, written by the runtime, and never the top weight.
    named = await kept(daedalus_asked_by="Lab  Helper")
    unnamed = await kept()

    assert (named["speaker"], named["top"]) == ("agent:Lab-Helper", False)
    assert (unnamed["speaker"], unnamed["top"]) == ("agent:unnamed", False)


async def test_a_store_that_fails_is_told_to_the_model_and_the_task_completes(tmp_path):
    store = KeepingStore(error=RuntimeError("disk is full"))
    llm = ScriptedLLM(remember_call(fact=FACT), "I could not save that.")
    agent = make_agent(tmp_path, store=store, llm=llm)

    task = await agent.handle_task(Task.from_text("remember the freeze is Thursday 5pm"))

    assert task.state is TaskState.COMPLETED
    assert llm.calls[1][-1]["content"] == "tool error: disk is full"


async def test_the_model_is_told_when_a_secret_was_left_out(tmp_path):
    llm = ScriptedLLM(remember_call(fact="The printer password is hunter2!x."), "Kept.")
    agent = make_agent(tmp_path, store=KeepingStore(), llm=llm)

    await agent.handle_task(Task.from_text("remember the printer password is hunter2!x"))

    told = llm.calls[1][-1]["content"]
    assert told.startswith("Remembered. The password, key or token in it was left out")


async def test_the_model_is_told_when_the_store_refused_a_statement_it_took_out(tmp_path):
    class Refusing(KeepingStore):
        async def remember(self, fact, **who) -> dict:
            return {"id": None, "outcome": "refused"}

    llm = ScriptedLLM(remember_call(fact="The side gate code phrase is two blue herons."), "Ok.")
    agent = make_agent(tmp_path, store=Refusing(), llm=llm)

    await agent.handle_task(Task.from_text("remember the side gate code phrase again"))

    told = llm.calls[1][-1]["content"]
    assert told.startswith("Not kept: this was taken out of memory before")


async def test_the_tool_does_not_invite_talk_about_what_was_not_saved(tmp_path):
    llm = ScriptedLLM("done")
    agent = make_agent(tmp_path, store=KeepingStore(), llm=llm)

    await agent.handle_task(Task.from_text("hi"))

    said = str(llm.tools_seen[0])
    assert "Use it only for what they asked you to keep." in said
    assert "do not tell a person that you did not save something" in said
    # The wording that had replies say "I haven't saved this, since you didn't ask".
    assert "Do not call it for anything they did not ask you to keep" not in said


async def test_the_tool_is_not_offered_unless_the_bundle_asks(tmp_path):
    llm = ScriptedLLM("done")
    agent = make_agent(tmp_path, store=KeepingStore(), llm=llm, remember="")

    await agent.handle_task(Task.from_text("hi"))

    assert not llm.tools_seen[0]


def test_remember_without_a_store_is_refused_at_load(tmp_path):
    (tmp_path / "agent.yaml").write_text("name: x\nmodel:\n  id: m\nmemory:\n  remember: true\n")
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are x.")

    with pytest.raises(Exception, match="memory.remember is on but memory.personal"):
        Bundle.load(tmp_path)

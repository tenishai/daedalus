"""memory.weighted (#315): what the model reads from memory, inside fixed ceilings.

The store here is a fake with `reading`, so these run without techne. What a
real store returns is pinned in test_memory_weighted.py.
"""

import pytest

from daedalus.agent import _MESSAGE_NOTE, Agent
from daedalus.bundle import Bundle
from daedalus.memory import reading
from daedalus.task import VERIFIED_SUB_KEY, Message, Task
from tests.fakes import ScriptedLLM, whole_prompt

DAY = "2026-11-03"


class ReadingStore:
    """A MemoryStore that hands back the rows it was built with."""

    def __init__(self, always=(), person=(), hits=()):
        self.rows = {"always": list(always), "person": list(person), "hits": list(hits)}
        self.asked: list[tuple[str, str | None]] = []
        self.recalled: list[str] = []

    async def recall(self, query: str, limit: int = 5) -> list[str]:
        self.recalled.append(query)
        return ["found by search"]

    async def commit(self, content: str) -> None:
        return None

    async def reading(self, query, *, speaker=None, always_chars=0) -> dict:
        self.asked.append((query, speaker))
        return self.rows


def make_agent(tmp_path, *, store, llm, weighted="  weighted: true\n") -> Agent:
    (tmp_path / "agent.yaml").write_text(
        "name: x\nmodel:\n  id: m\nmemory:\n  personal: techne\n" + weighted
    )
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are x.")
    return Agent(Bundle.load(tmp_path), llm=llm, memory=store)


async def system_prompt(tmp_path, store, task=None, **kwargs) -> str:
    llm = ScriptedLLM("ok")
    agent = make_agent(tmp_path, store=store, llm=llm, **kwargs)
    await agent.handle_task(
        task or Task(history=[Message(role="user", text="how is the queue?", sender="U1")])
    )
    return whole_prompt(llm.calls[0])


async def test_kept_rows_are_in_the_prompt_whatever_the_message_asks(tmp_path):
    store = ReadingStore(
        always=[{"id": 1, "content": "The freeze starts Thursday at 5pm.", "speakers": ["U1"]}],
        person=[{"id": 2, "content": "Likes hiking.", "when": "2026-11-03T10:00:00"}],
        hits=[{"content": "The queue dashboard is the second tab.", "source": "local"}],
    )

    system = await system_prompt(tmp_path, store)

    assert store.asked == [("how is the queue?", "U1")]
    always = system.index(reading.ALWAYS_HEADING)
    assert "- The freeze starts Thursday at 5pm. (from U1)" in system
    # What is always kept is in the system prompt, the part that is the same from
    # one task to the next; the clock and the rest open the newest message.
    assert always < system.index("## Clock") < system.index(reading.PERSON_HEADING)
    assert "the person who sent the newest message is `U1`" in system
    assert "- (2026-11-03) Likes hiking." in system
    assert system.index(reading.PERSON_HEADING) < system.index("## What you remember")
    assert "- (memory) The queue dashboard is the second tab." in system


async def test_the_memory_part_is_the_same_size_for_a_thousand_rows_and_ten_thousand(tmp_path):
    def store(count: int) -> ReadingStore:
        return ReadingStore(
            always=[
                {"id": i, "content": f"kept fact {i:05d} " + "a" * 60, "speakers": ["U1"]}
                for i in range(count)
            ],
            person=[
                {"id": count + i, "content": f"small talk {i:05d} " + "b" * 60, "when": DAY}
                for i in range(count)
            ],
            hits=[
                {"content": f"hit {i:05d} " + "c" * 3000, "source": "local"} for i in range(count)
            ],
        )

    (tmp_path / "small").mkdir()
    (tmp_path / "big").mkdir()
    small = await system_prompt(tmp_path / "small", store(1_000))
    big = await system_prompt(tmp_path / "big", store(10_000))

    assert len(big) == len(small)
    memory = big[big.index(reading.ALWAYS_HEADING) :]
    ceilings = reading.ALWAYS_CHARS + reading.PERSON_CHARS + reading.SEARCH_CHARS
    # The rows fit their ceilings; the intros, the clock and the headings are the rest.
    # The fixed note on how messages open (#297) is not memory.
    assert _MESSAGE_NOTE in memory
    assert len(memory) - len(_MESSAGE_NOTE) < ceilings + 2_500
    # A row that was cut says so.
    assert memory.count(reading.CLIPPED) == 3
    assert reading.clip("d" * 500, 100).endswith(reading.CLIPPED)
    assert len(reading.clip("d" * 500, 100)) == 100


async def test_the_room_s_sender_reads_their_rows_only_when_the_room_is_believed(tmp_path):
    async def speaker(sub):
        store = ReadingStore()
        metadata = {"room_sender": {"email": "ada@example.com"}, VERIFIED_SUB_KEY: sub}
        task = Task(history=[Message(role="user", text="hello")], metadata=metadata)
        await system_prompt(tmp_path, store, task)
        return store.asked[0][1]

    assert await speaker("service:kobo") == "ada@example.com"
    assert await speaker("agent:other") is None


async def test_the_prompt_is_built_as_before_unless_the_bundle_asks(tmp_path):
    store = ReadingStore(always=[{"id": 1, "content": "kept", "speakers": []}])

    system = await system_prompt(tmp_path, store, weighted="")

    assert store.asked == []
    assert store.recalled == ["how is the queue?"]
    assert reading.ALWAYS_HEADING not in system
    assert "- (memory) found by search" in system


def test_weighted_without_a_store_is_refused_at_load(tmp_path):
    (tmp_path / "agent.yaml").write_text("name: x\nmodel:\n  id: m\nmemory:\n  weighted: true\n")
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are x.")

    with pytest.raises(Exception, match="memory.weighted is on but memory.personal"):
        Bundle.load(tmp_path)

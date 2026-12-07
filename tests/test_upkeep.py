"""The memory upkeep timer (#315): what one pass does, when it runs, and that
the Agent builds and starts it only when the bundle asks.

The store and the lane here are fakes, so these run without techne. What a
real store's pass does is pinned in test_memory_upkeep.py.
"""

import asyncio
import logging

import pytest

from daedalus.agent import Agent
from daedalus.bundle import Bundle
from daedalus.memory import secret, upkeep
from daedalus.memory.filter import says_nothing
from daedalus.memory.upkeep import Upkeep
from daedalus.protocols import LLMResponse
from daedalus.task import Message, Task
from tests.fakes import ScriptedLLM
from tests.test_filter import KEEP, LinesStore, answer

DONE = {"closed": 2, "merged": 1, "reaffirmed": 3, "settled": 0, "failed": []}


class Kept:
    """A store with the timer's two calls."""

    def __init__(self, unread=(), done=None):
        self.rows = list(unread)
        self.done = DONE if done is None else done
        self.passes = 0
        self.asked: list[dict] = []

    async def maintain(self) -> dict:
        self.passes += 1
        if isinstance(self.done, Exception):
            raise self.done
        return dict(self.done)

    async def unread(self, *, limit, quiet_seconds, skip) -> list[dict]:
        self.asked.append({"limit": limit, "quiet_seconds": quiet_seconds, "skip": list(skip)})
        skipped = {name for name, _ in skip}
        return [row for row in self.rows if row["conversation"] not in skipped]


class Noted:
    """The lane as the timer sees it."""

    def __init__(self, *, room=True, waiting=()):
        self.room = room
        self.held = list(waiting)
        self.notes: list[tuple] = []

    def has_room(self) -> bool:
        return self.room

    def waiting(self) -> list[tuple]:
        return list(self.held)

    def note(self, conversation, *, lines) -> None:
        self.notes.append((conversation, lines))


class Clock:
    """Time that moves only when the timer sleeps."""

    def __init__(self):
        self.now = 1000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)


def timer(store, lane=None, **how):
    seen: list[dict] = []
    clock = how.pop("clock", None) or Clock()
    made = Upkeep(
        store,
        lane,
        every_seconds=how.pop("every_seconds", 3600.0),
        emit=lambda kind, **fields: seen.append({"kind": kind, **fields}),
        sleep=clock.sleep,
        clock=clock,
        **how,
    )
    return made, seen, clock


def unread(name="daedalus:c1", through=7, lines=2) -> dict:
    return {"conversation": name, "through": through, "lines": lines}


async def test_a_pass_looks_after_the_store_and_hands_over_what_was_left_unread(caplog):
    store, lane = Kept([unread()]), Noted(waiting=[("c9", "sub")])
    made, seen, clock = timer(store, lane)
    clock.now += 900

    with caplog.at_level(logging.INFO, logger="daedalus.memory.upkeep"):
        done = await made.run_once()

    assert store.passes == 1
    assert lane.notes == [("daedalus:c1", 2)]
    # What the lane already holds is not asked for again.
    assert store.asked == [
        {"limit": upkeep.CONVERSATIONS, "quiet_seconds": 300.0, "skip": [("c9", "sub")]}
    ]
    assert done == {**DONE, "unread": 1, "seconds": 0.0}
    assert seen == [{"kind": "upkeep_run", **done}]
    # The last run and its result are in the agent's log.
    assert "memory upkeep: closed=2 merged=1 reaffirmed=3 settled=0 unread=1" in caplog.text


async def test_just_after_a_start_every_recorded_line_counts_as_left_unread():
    store = Kept()
    made, _, clock = timer(store, Noted())
    clock.now += 120

    await made.run_once()

    # Nothing older than the start can be waiting in this process's lane.
    assert store.asked[0]["quiet_seconds"] == 120.0


async def test_a_pass_waits_for_a_running_turn_and_then_runs_anyway():
    turns = [True, True, False]
    store = Kept()
    made, _, clock = timer(store, busy=lambda: turns.pop(0))
    stuck, _, long = timer(Kept(), busy=lambda: True)

    await made.run_once()
    done = await stuck.run_once()

    assert (clock.slept, store.passes) == ([upkeep.BUSY_SECONDS] * 2, 1)
    assert long.slept == [upkeep.BUSY_SECONDS] * upkeep.BUSY_TRIES
    assert done["closed"] == 2


async def test_a_conversation_that_stays_unread_is_handed_over_three_times_then_left_a_day():
    store, lane = Kept([unread(through=7)]), Noted()
    made, _, clock = timer(store, lane)

    for _ in range(5):
        await made.run_once()
    handed, last = len(lane.notes), await made.run_once()
    clock.now += upkeep.RETRY_AFTER_SECONDS
    await made.run_once()

    assert (handed, last["unread"]) == (upkeep.HANDOVERS, 0)
    assert len(lane.notes) == upkeep.HANDOVERS + 1


async def test_a_conversation_that_grew_is_handed_over_as_new_lines():
    store, lane = Kept([unread(through=7)]), Noted()
    made, _, _ = timer(store, lane)

    await made.run_once()
    await made.run_once()
    store.rows = [unread(through=9, lines=1)]
    for _ in range(5):
        await made.run_once()

    assert lane.notes == [("daedalus:c1", 2)] * 2 + [("daedalus:c1", 1)] * upkeep.HANDOVERS


async def test_nothing_is_handed_over_past_the_ceiling_or_without_a_filter():
    full, alone = Kept([unread()]), Kept([unread()])
    lane = Noted(room=False)
    capped, _, _ = timer(full, lane)
    unfiltered, seen, _ = timer(alone)

    await capped.run_once()
    await unfiltered.run_once()

    assert (lane.notes, full.asked, alone.asked) == ([], [], [])
    assert (full.passes, alone.passes) == (1, 1)
    assert seen[0]["unread"] == 0


async def test_a_pass_that_fails_is_said_and_the_timer_goes_on():
    store = Kept(done=RuntimeError("the store is locked"))
    made, seen, clock = timer(store, every_seconds=600.0)

    made.start()
    while store.passes < 2:
        await asyncio.sleep(0)
    await made.aclose()

    assert seen[:2] == [{"kind": "upkeep_error", "error": "the store is locked"}] * 2
    # The first pass soon after the start, then one each interval.
    assert clock.slept[:2] == [upkeep.FIRST_SECONDS, 600.0]


async def test_a_part_that_failed_is_named_and_the_rest_is_reported():
    class NoUnread(Kept):
        async def unread(self, **how):
            raise RuntimeError("no such table")

    store = NoUnread(done={**DONE, "failed": ["merged"]})
    made, seen, _ = timer(store, Noted())

    done = await made.run_once()

    assert done["failed"] == ["merged", "unread"]
    assert (seen[0]["kind"], seen[0]["closed"]) == ("upkeep_run", 2)


def test_a_blanked_line_says_nothing():
    assert says_nothing(secret.MARK)
    assert says_nothing(f"<@U9> {secret.MARK} thanks")


# -- the Agent ----------------------------------------------------------------


class UpkeepStore(LinesStore, Kept):
    def __init__(self, lines=None, unread=()):
        LinesStore.__init__(self, lines)
        Kept.__init__(self, unread)


def make_agent(tmp_path, *, store, llm, memory) -> Agent:
    (tmp_path / "agent.yaml").write_text(
        "name: pilot\nmodel:\n  id: m\ntools:\n  provider: none\n"
        "memory:\n  personal: techne\n" + memory
    )
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are pilot.")
    return Agent(Bundle.load(tmp_path), llm=llm, memory=store)


async def test_the_agent_runs_the_timer_only_when_the_bundle_asks(tmp_path):
    off = make_agent(tmp_path, store=UpkeepStore(), llm=ScriptedLLM(), memory="")
    on = make_agent(
        tmp_path, store=UpkeepStore(), llm=ScriptedLLM(), memory="  upkeep: true\n"
    )
    often = make_agent(
        tmp_path,
        store=UpkeepStore(),
        llm=ScriptedLLM(),
        memory="  upkeep: true\n  upkeep_minutes: 15\n",
    )
    # A store with no upkeep of its own to run: nothing to time.
    plain = make_agent(tmp_path, store=LinesStore(), llm=ScriptedLLM(), memory="  upkeep: true\n")

    assert (off._upkeep, plain._upkeep) == (None, None)
    assert (on._upkeep.every_seconds, on._upkeep.lane) == (3600, None)
    assert often._upkeep.every_seconds == 900


async def test_the_timer_starts_when_the_agent_serves_and_not_for_one_task(tmp_path):
    agent = make_agent(
        tmp_path, store=UpkeepStore(), llm=ScriptedLLM("Hello."), memory="  upkeep: true\n"
    )
    running: list[bool] = []

    class Served:
        async def serve(self, agent):
            running.append(agent._upkeep._task is not None)

    await agent.handle_task(Task(history=[Message(role="user", text="hi")]))
    after_one_task = agent._upkeep._task
    agent.transports = lambda: [Served()]
    await agent.serve()

    assert after_one_task is None
    assert running == [True]
    assert agent._upkeep._task is None  # stopped with the agent


async def test_the_timer_sees_a_turn_that_is_running(tmp_path):
    seen: list[bool] = []

    class Watching(ScriptedLLM):
        async def complete(self, messages, tools=None):
            seen.append(agent._upkeep.busy())
            return await super().complete(messages, tools)

    agent = make_agent(
        tmp_path, store=UpkeepStore(), llm=Watching("Hello."), memory="  upkeep: true\n"
    )

    before = agent._upkeep.busy()
    await agent.handle_task(Task(history=[Message(role="user", text="hi")]))

    assert (before, seen, agent._upkeep.busy()) == (False, [True], False)


async def test_lines_left_unread_reach_the_filter_through_the_agent_s_timer(tmp_path):
    store = UpkeepStore(unread=[unread("daedalus:c1")])
    llm = ScriptedLLM(LLMResponse(text=answer(KEEP), input_tokens=40, output_tokens=9))
    both = "  record_turns: true\n  filter: true\n  upkeep: true\n"
    agent = make_agent(tmp_path, store=store, llm=llm, memory=both)
    agent._filter_lane.quiet_seconds = 0.0
    events: list[dict] = []
    agent.on_event = events.append

    done = await agent._upkeep.run_once()
    await asyncio.wait_for(agent._filter_lane._task, 2)

    assert done["unread"] == 1
    assert [kept["fact"] for kept in store.kept] == [KEEP["fact"]]
    assert [mark[0] for mark in store.marks] == ["daedalus:c1"]
    kinds = [event["type"] for event in events]
    assert "upkeep_run" in kinds and "filter_read" in kinds
    await agent.aclose()


def test_upkeep_without_a_store_is_refused_at_load(tmp_path):
    (tmp_path / "agent.yaml").write_text(
        "name: pilot\nmodel:\n  id: m\ntools:\n  provider: none\nmemory:\n  upkeep: true\n"
    )
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are pilot.")

    with pytest.raises(Exception, match="memory.upkeep is on but memory.personal is"):
        Bundle.load(tmp_path)


@pytest.mark.parametrize("minutes", [4, 1441])
def test_the_interval_has_a_floor_and_a_ceiling(tmp_path, minutes):
    (tmp_path / "agent.yaml").write_text(
        "name: pilot\nmodel:\n  id: m\ntools:\n  provider: none\n"
        f"memory:\n  personal: techne\n  upkeep: true\n  upkeep_minutes: {minutes}\n"
    )
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are pilot.")

    with pytest.raises(Exception, match="upkeep_minutes"):
        Bundle.load(tmp_path)

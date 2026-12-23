"""The clock: bookings in one file, a timer that runs them as tasks, the
schedules a bundle names, and later.* with which the agent books itself work."""

from __future__ import annotations

import asyncio
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from daedalus.agent import Agent
from daedalus.bundle import Bundle, BundleError
from daedalus.cli import _EVENT_LINES
from daedalus.clock import Clock, ClockStore, Schedule, cron
from daedalus.clock.store import CANCELLED, DONE, FAILED, LATER, PENDING, SCHEDULE, TAKEN
from daedalus.protocols import LLMResponse, ToolCall
from daedalus.task import CLOCK_KEY, Message, Task
from daedalus.tools.colleagues import current_context_id
from daedalus.tools.later import LaterToolProvider
from tests.fakes import ScriptedLLM

UTC = ZoneInfo("UTC")
NOON = datetime(2026, 12, 26, 12, 0, tzinfo=UTC).timestamp()  # a Saturday


def store(tmp_path) -> ClockStore:
    return ClockStore(tmp_path / "memory" / "clock.db")


# -- the store ---------------------------------------------------------------------


def test_a_booking_is_taken_once_and_only_when_due(tmp_path):
    kept = store(tmp_path)
    made = kept.book(source=LATER, due_at=NOON + 60, message="look again", now=NOON)
    assert made.status == PENDING
    assert kept.claim(NOON, "a", 3600) is None  # not due yet
    taken = kept.claim(NOON + 60, "a", 3600)
    assert taken is not None and taken.id == made.id
    assert kept.claim(NOON + 60, "b", 3600) is None  # the other process skips it
    assert kept.get(made.id).status == TAKEN


def test_a_booking_a_dead_process_took_comes_back_after_the_lease(tmp_path):
    kept = store(tmp_path)
    made = kept.book(source=LATER, due_at=NOON, message="m", now=NOON)
    assert kept.claim(NOON, "died", lease_seconds=600) is not None
    assert kept.claim(NOON + 300, "b", lease_seconds=600) is None
    again = kept.claim(NOON + 601, "b", lease_seconds=600)
    assert again is not None and again.id == made.id


def test_finish_cancel_and_pending(tmp_path):
    kept = store(tmp_path)
    first = kept.book(source=LATER, due_at=NOON + 10, message="first", now=NOON)
    second = kept.book(source=LATER, due_at=NOON + 5, message="second", now=NOON)
    assert [b.id for b in kept.pending()] == [second.id, first.id]  # soonest first
    assert kept.cancel(second.id) is True
    assert kept.cancel(second.id) is False  # not pending any more
    assert kept.get(second.id).status == CANCELLED
    kept.finish(first.id, DONE, "posted in C1", NOON + 20)
    assert kept.get(first.id).status == DONE
    assert kept.pending() == []


def test_sync_schedules_forgets_a_changed_expression_and_drops_a_gone_one(tmp_path):
    kept = store(tmp_path)
    kept.sync_schedules({"sweep": "0 9 * * *", "old": "0 0 * * *"})
    kept.set_next_due("sweep", NOON)
    kept.set_next_due("old", NOON)
    kept.book(source=SCHEDULE, name="old", due_at=NOON, message="m", now=NOON)
    kept.sync_schedules({"sweep": "30 9 * * *"})
    assert kept.next_due("sweep") is None  # recomputed on the next tick
    assert kept.next_due("old") is None
    assert kept.pending() == []  # the gone schedule's booking was cancelled


# -- the timer ---------------------------------------------------------------------


class Time:
    """Time that moves only when the clock sleeps."""

    def __init__(self, now=NOON):
        self.now = now
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)


def timer(tmp_path, schedules=(), *, run=None, time=None, **how):
    ran: list = []
    seen: list[dict] = []
    time = time or Time()

    async def default_run(booking):
        ran.append(booking)
        return "reply recorded"

    kept = store(tmp_path)
    made = Clock(
        kept,
        list(schedules),
        run=run or default_run,
        zone=UTC,
        emit=lambda kind, **fields: seen.append({"kind": kind, **fields}),
        sleep=time.sleep,
        now=time,
        worker="test",
        **how,
    )
    kept.sync_schedules({s.name: s.cron.text for s in made.schedules})
    return made, kept, ran, seen, time


def sweep(expr="0 13 * * *", reply_to=None, if_missed="skip") -> Schedule:
    return Schedule("sweep", cron.parse(expr), "Sweep the clusters.", reply_to, if_missed)


def missed(seen: list[dict]) -> list[dict]:
    return [e for e in seen if e["kind"] == "clock_missed"]


async def settle(clock: Clock):
    """Let the booking the clock is working finish (its store calls run in a thread)."""
    if clock._working is not None:
        await asyncio.wait_for(asyncio.shield(clock._working), 2.0)
    await asyncio.sleep(0)


async def test_a_schedule_fires_at_its_minute_and_not_at_first_sight(tmp_path):
    clock, kept, ran, seen, time = timer(tmp_path, [sweep("0 13 * * *")])
    await clock.tick()  # first sight: the next firing is learned, nothing runs
    assert kept.next_due("sweep") == NOON + 3600
    assert ran == []
    time.now = NOON + 3600 + 20  # 13:00:20, inside the tick
    await clock.tick()
    await settle(clock)
    assert [b.name for b in ran] == ["sweep"]
    assert ran[0].message == "Sweep the clusters." and ran[0].source == SCHEDULE
    assert kept.get(ran[0].id).status == DONE
    assert kept.next_due("sweep") == NOON + 3600 * 25  # tomorrow 13:00
    assert [e["kind"] for e in seen] == ["clock_run"]
    assert seen[0]["where"] == "reply recorded"


async def test_a_minute_that_passed_while_the_agent_was_down_is_missed_not_run(tmp_path):
    clock, kept, ran, seen, time = timer(tmp_path, [sweep("0 13 * * *")])
    await clock.tick()
    time.now = NOON + 3600 + 1200  # 13:20: twenty minutes late, past LATE_SECONDS
    await clock.tick()
    await settle(clock)
    assert ran == []
    assert [(e["kind"], e["name"]) for e in seen] == [("clock_missed", "sweep")]
    assert kept.next_due("sweep") == NOON + 3600 * 25  # and the clock moves on


async def test_an_hourly_schedule_down_for_an_hour_runs_once_not_twice(tmp_path):
    # Due at :05 each hour. The agent dies at 12:04 and is back at 13:04:10, so
    # its first tick lands at 13:05:10, inside the very minute it should fire.
    clock, kept, ran, seen, time = timer(tmp_path, [sweep("5 * * * *")])
    time.now = NOON + 4 * 60
    await clock.tick()  # learns 12:05
    time.now = NOON + 3600 + 5 * 60 + 10
    await clock.tick()
    await settle(clock)
    assert [b.due_at for b in ran] == [NOON + 3600 + 5 * 60]  # 13:05 ran, 12:05 did not
    assert [(e["due"], e["count"]) for e in missed(seen)] == [(NOON + 5 * 60, 1)]
    assert kept.next_due("sweep") == NOON + 2 * 3600 + 5 * 60  # 14:05, found from 13:05


async def test_run_once_runs_the_newest_missed_minute_late_and_only_that_one(tmp_path):
    # A nightly report at 01:00, down from 00:50 until 09:20 three days later.
    clock, kept, ran, seen, time = timer(tmp_path, [sweep("0 1 * * *", if_missed="run_once")])
    await clock.tick()  # learns 01:00 tomorrow
    time.now = NOON + 3 * 86400 + 9 * 3600 + 20 * 60  # Tuesday 21:20
    await clock.tick()
    await settle(clock)
    # Three 01:00s passed (days 1, 2, 3); the newest runs late, the two older are missed.
    day = 86400
    assert [b.due_at for b in ran] == [NOON + 13 * 3600 + 2 * day]
    assert [(e["first"], e["due"], e["count"]) for e in missed(seen)] == [
        (NOON + 13 * 3600, NOON + 13 * 3600 + day, 2)
    ]
    assert kept.next_due("sweep") == NOON + 13 * 3600 + 3 * day


async def test_run_once_with_one_missed_minute_reports_nothing_missed(tmp_path):
    clock, kept, ran, seen, time = timer(tmp_path, [sweep("5 * * * *", if_missed="run_once")])
    time.now = NOON + 4 * 60
    await clock.tick()  # learns 12:05
    time.now = NOON + 50 * 60  # 12:50: 45 minutes late
    await clock.tick()
    await settle(clock)
    assert [b.due_at for b in ran] == [NOON + 5 * 60]
    assert missed(seen) == []


async def test_a_long_outage_reports_the_missed_minutes_once_with_a_count(tmp_path):
    clock, kept, ran, seen, time = timer(tmp_path, [sweep("* * * * *")])
    await clock.tick()  # learns 12:01
    time.now = NOON + 30 * 60 + 20  # back at 12:30:20
    await clock.tick()
    await settle(clock)
    assert [b.due_at for b in ran] == [NOON + 30 * 60]  # the fresh minute runs
    assert [(e["first"], e["due"], e["count"]) for e in missed(seen)] == [
        (NOON + 60, NOON + 29 * 60, 29)
    ]
    assert kept.next_due("sweep") == NOON + 31 * 60


async def test_while_a_persons_turn_runs_the_booking_waits_for_the_next_tick(tmp_path):
    busy = [True]
    clock, kept, ran, seen, time = timer(tmp_path, busy=lambda: busy[0])
    kept.book(source=LATER, due_at=NOON, message="m", now=NOON)
    await clock.tick()
    await settle(clock)
    assert ran == [] and kept.pending() != []
    busy[0] = False
    await clock.tick()
    await settle(clock)
    assert len(ran) == 1


async def test_one_booking_runs_at_a_time_and_the_tick_keeps_booking_schedules(tmp_path):
    gate = asyncio.Event()
    started: list[int] = []

    async def slow(booking):
        started.append(booking.id)
        await gate.wait()
        return "reply recorded"

    clock, kept, ran, seen, time = timer(tmp_path, [sweep("0 13 * * *")], run=slow)
    await clock.tick()
    kept.book(source=LATER, due_at=NOON, message="a", now=NOON)
    kept.book(source=LATER, due_at=NOON, message="b", now=NOON)
    await clock.tick()
    while not started:
        await asyncio.sleep(0)
    time.now = NOON + 3600 + 10
    await clock.tick()  # the first is still running: nothing new starts...
    assert started == [1]
    assert len(kept.pending()) == 2  # ...but the schedule's minute became a booking
    gate.set()
    await settle(clock)
    await clock.tick()
    await settle(clock)
    assert len(started) == 2


async def test_a_run_that_fails_marks_the_booking_and_says_so(tmp_path):
    async def boom(booking):
        raise RuntimeError("the model is away")

    clock, kept, ran, seen, time = timer(tmp_path, run=boom)
    made = kept.book(source=LATER, due_at=NOON, message="m", now=NOON)
    await clock.tick()
    await settle(clock)
    assert kept.get(made.id).status == FAILED
    assert seen[0]["kind"] == "clock_error" and "away" in seen[0]["error"]


async def test_start_runs_ticks_on_the_interval_and_aclose_stops_them(tmp_path):
    clock, kept, ran, seen, time = timer(tmp_path, tick_seconds=60.0)
    kept.book(source=LATER, due_at=NOON, message="m", now=NOON)
    clock.start()
    clock.start()  # a second call does nothing
    for _ in range(100):
        await asyncio.sleep(0.01)
        if ran:
            break
    await clock.aclose()
    assert time.slept and set(time.slept) == {60.0}
    assert len(ran) == 1
    assert clock._task is None


# -- the agent ---------------------------------------------------------------------


def make_agent(tmp_path, *, clock="", builtin="", allow=(), llm=None) -> Agent:
    allow_yaml = "".join(f"    - {p}\n" for p in allow) or "    []\n"
    (tmp_path / "agent.yaml").write_text(
        "name: pilot\nmodel:\n  id: m\n"
        "tools:\n  provider: none\n" + builtin + "  allow:\n" + allow_yaml + clock
    )
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are pilot.")
    return Agent(Bundle.load(tmp_path), llm=llm or ScriptedLLM("All quiet."))


SWEEP = (
    "clock:\n  timezone: America/New_York\n  schedules:\n"
    "    - name: morning-sweep\n      cron: '30 8 * * mon-fri'\n"
    "      message: Sweep the clusters and say what is off.\n"
    "      reply_to: slack:C0DE\n"
)


def test_the_bundle_builds_a_clock_only_when_it_keeps_one(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "off").mkdir()
    assert make_agent(tmp_path / "off")._clock is None
    (tmp_path / "on").mkdir()
    agent = make_agent(tmp_path / "on", clock=SWEEP)
    assert agent._clock is not None
    [schedule] = agent._clock.schedules
    assert schedule.name == "morning-sweep" and schedule.reply_to == "slack:C0DE"
    assert str(agent._clock.zone) == "America/New_York"
    assert agent._clock_store.path == tmp_path / ".cache" / "daedalus" / "pilot" / "clock.db"
    (tmp_path / "later").mkdir()
    only_later = make_agent(tmp_path / "later", builtin="  builtin:\n    later: {}\n")
    assert only_later._clock is not None and only_later._clock.schedules == []


def test_the_store_sits_beside_a_techne_memory(tmp_path):
    class Store:
        db_path = tmp_path / "techne" / "techne.db"

    agent = Agent(make_agent(tmp_path, clock=SWEEP).bundle, llm=ScriptedLLM(), memory=Store())
    assert agent._clock_store.path == tmp_path / "techne" / "clock.db"


@pytest.mark.parametrize(
    ("clock", "says"),
    [
        (SWEEP.replace("'30 8 * * mon-fri'", "'30 25 * * *'"), "hour field '25' has 25"),
        (SWEEP.replace("slack:C0DE", "email:bob"), "write slack:<channel id>"),
        (SWEEP.replace("America/New_York", "Mars/Olympus"), "not a time zone name"),
        (SWEEP.replace("morning-sweep", "Morning Sweep"), "lowercase letters, digits"),
        (SWEEP + SWEEP.split("schedules:\n")[1], "names repeat: morning-sweep"),
    ],
)
def test_a_bad_schedule_is_refused_at_load_in_words(tmp_path, clock, says):
    with pytest.raises(Exception, match=says):  # pydantic's ValidationError, as for memory
        make_agent(tmp_path, clock=clock)


async def test_the_clock_starts_with_serve_and_never_for_one_task(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    agent = make_agent(tmp_path, clock=SWEEP, llm=ScriptedLLM("Hello."))
    running: list[bool] = []

    class Served:
        async def serve(self, agent):
            running.append(agent._clock._task is not None)

    await agent.handle_task(Task(history=[Message(role="user", text="hi")]))
    assert agent._clock._task is None
    agent.transports = lambda: [Served()]
    await agent.serve()
    assert running == [True]
    assert agent._clock._task is None  # stopped with the agent


async def test_a_schedules_run_is_a_task_from_the_clock_posted_where_it_says(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    llm = ScriptedLLM("Nothing is off.")
    agent = make_agent(tmp_path, clock=SWEEP, llm=llm)
    posted: list[tuple] = []

    class Poster:
        async def post(self, channel, text, *, thread_ts=None):
            posted.append((channel, text, thread_ts))
            return "1.1"

    agent._slack_poster = lambda: Poster()
    booking = agent._clock_store.book(
        source=SCHEDULE,
        name="morning-sweep",
        due_at=NOON,
        message="Sweep the clusters and say what is off.",
        reply_to="slack:C0DE",
        now=NOON,
    )
    where = await agent._run_booking(booking)
    assert where == "posted in C0DE"
    assert posted == [("C0DE", "Nothing is off.", None)]
    prompt = llm.calls[0][-1]["content"]
    assert "(From your clock, running the schedule morning-sweep.)" in prompt
    assert "Sweep the clusters and say what is off." in prompt


async def test_a_follow_up_continues_its_slack_thread_and_carries_its_note(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    llm = ScriptedLLM("The deploy finished.")
    agent = make_agent(tmp_path, builtin="  builtin:\n    later: {}\n", llm=llm)
    posted: list[tuple] = []

    class Poster:
        async def post(self, channel, text, *, thread_ts=None):
            posted.append((channel, text, thread_ts))
            return "1.1"

    agent._slack_poster = lambda: Poster()
    booking = agent._clock_store.book(
        source=LATER,
        due_at=NOON,
        message="Check whether the deploy finished.",
        carry="deployment gojira/apps, started 11:50",
        conversation="slack:C0DE:1700000000.000100",
        now=NOON,
    )
    where = await agent._run_booking(booking)
    assert where == "posted in C0DE thread 1700000000.000100"
    assert posted == [("C0DE", "The deploy finished.", "1700000000.000100")]
    prompt = llm.calls[0][-1]["content"]
    assert "(From your clock, with the follow-up you booked at 2026-12-26 12:00 UTC.)" in prompt
    assert "What you noted when you booked this: deployment gojira/apps, started 11:50" in prompt


async def test_without_a_place_the_reply_is_recorded_and_a_slack_place_needs_slack(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    agent = make_agent(tmp_path, builtin="  builtin:\n    later: {}\n")
    quiet = agent._clock_store.book(source=LATER, due_at=NOON, message="m", now=NOON)
    assert await agent._run_booking(quiet) == "reply recorded"
    loud = agent._clock_store.book(
        source=LATER, due_at=NOON, message="m", reply_to="slack:C0DE", now=NOON
    )
    with pytest.raises(RuntimeError, match="no slack transport with a bot token"):
        await agent._run_booking(loud)


async def test_the_clocks_task_carries_its_key(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    agent = make_agent(tmp_path, builtin="  builtin:\n    later: {}\n")
    seen: list[Task] = []
    real = agent.handle_task

    async def spy(task):
        seen.append(task)
        return await real(task)

    agent.handle_task = spy
    booking = agent._clock_store.book(source=LATER, due_at=NOON, message="m", now=NOON)
    await agent._run_booking(booking)
    assert seen[0].metadata[CLOCK_KEY] == {"booking": booking.id, "source": LATER, "name": None}
    assert seen[0].context_id == f"clock:{booking.id}"


# -- later.* ------------------------------------------------------------------------


async def test_later_book_writes_the_booking_with_this_conversation(tmp_path):
    kept = store(tmp_path)
    tool = LaterToolProvider(kept, now=lambda: NOON)
    current_context_id.set("slack:C0DE:1.2")
    said = await tool.call("later.book", {"message": "Look again.", "in_minutes": 10, "carry": "x"})
    assert said.startswith("Booked #1 for 2026-12-26 12:10 UTC.")
    [made] = kept.pending()
    assert (made.message, made.carry, made.conversation, made.due_at) == (
        "Look again.",
        "x",
        "slack:C0DE:1.2",
        NOON + 600,
    )
    assert "Look again." in await tool.call("later.list", {})
    assert await tool.call("later.cancel", {"id": 1}) == "Cancelled #1."
    assert await tool.call("later.list", {}) == "Nothing is booked."
    assert await tool.call("later.cancel", {"id": 1}) == "There is no waiting booking #1."


@pytest.mark.parametrize(
    ("payload", "says"),
    [
        ({"message": "m"}, "Say when"),
        ({"message": "m", "in_minutes": 0}, "between 1 and"),
        ({"message": "m", "in_minutes": 5, "at": "2027-01-01T00:00:00+00:00"}, "not both"),
        ({"message": "m", "at": "tomorrow"}, "not an ISO 8601 time"),
        ({"message": "m", "at": "2027-01-01T00:00:00"}, "has no zone or offset"),
        ({"message": "m", "at": "2020-01-01T00:00:00+00:00"}, "has already passed"),
        ({"message": "", "in_minutes": 5}, "Say what to do"),
    ],
)
async def test_later_book_refuses_a_bad_time_in_words(tmp_path, payload, says):
    tool = LaterToolProvider(store(tmp_path), now=lambda: NOON)
    assert says in await tool.call("later.book", payload)
    assert store(tmp_path).pending() == []


async def test_later_book_at_an_iso_time(tmp_path):
    tool = LaterToolProvider(store(tmp_path), now=lambda: NOON)
    said = await tool.call("later.book", {"message": "m", "at": "2026-12-27T09:00:00+01:00"})
    assert "2026-12-27 08:00 UTC" in said


async def test_the_model_books_through_the_tool_loop(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    llm = ScriptedLLM(
        LLMResponse(
            text="",
            tool_calls=[
                ToolCall(
                    id="1",
                    name="later__book",
                    arguments={"message": "Check the deploy.", "in_minutes": 15},
                )
            ],
        ),
        "I'll check in fifteen minutes.",
    )
    agent = make_agent(
        tmp_path, builtin="  builtin:\n    later: {}\n", allow=["later.*"], llm=llm
    )
    done = await agent.handle_task(
        Task(context_id="slack:C0DE:9.9", history=[Message(role="user", text="deploying")])
    )
    assert done.agent_text() == "I'll check in fifteen minutes."
    [made] = agent._clock_store.pending()
    assert made.conversation == "slack:C0DE:9.9" and made.message == "Check the deploy."


def test_an_unknown_builtin_names_later_among_the_groups(tmp_path):
    with pytest.raises(BundleError, match=r"available: files, exec, ask, later"):
        make_agent(tmp_path, builtin="  builtin:\n    cron: {}\n")


# -- the CLI's lines ----------------------------------------------------------------


def test_the_cli_says_what_the_clock_did():
    ran = {"name": "sweep", "booking": 3, "seconds": 4.2, "where": "posted in C1"}
    assert _EVENT_LINES["clock_run"](ran) == "[clock] sweep: ran in 4.2s, posted in C1"
    later = {"name": None, "booking": 7, "seconds": 1.0, "where": "reply recorded"}
    assert _EVENT_LINES["clock_run"](later) == "[clock] booking 7: ran in 1.0s, reply recorded"
    assert _EVENT_LINES["clock_error"]({"error": "no db"}) == "[clock] the tick failed: no db"
    assert _EVENT_LINES["clock_error"]({"name": "sweep", "error": "x"}) == "[clock] sweep failed: x"
    missed = _EVENT_LINES["clock_missed"]({"name": "sweep", "due": NOON})
    assert missed == "[clock] sweep was due at 2026-12-26 12:00 UTC and the agent was not running"

"""The clock: work that starts because it is time, not because someone wrote.

Every `tick_seconds` the clock does two small things and, when there is work,
one large one. It turns each schedule whose minute has come into a booking
(or marks it missed, when that minute passed more than `late_seconds` ago,
which only happens when the process was down). Then, unless a person's turn is
running or a booking is already being worked, it takes the longest-due booking
and runs it through the agent as a task. The tick itself calls no model: a
quiet agent costs a few reads of a small file an hour.

One booking runs at a time, in its own asyncio task, so a long run does not
stop the clock from noticing the next schedule. Like the upkeep timer this
starts from Agent.serve() and never from a one-shot run, and it runs in an
empty context so its events are not counted as any task's.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import os
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from zoneinfo import ZoneInfo

from daedalus.clock import cron
from daedalus.clock.store import DONE, FAILED, SCHEDULE, Booking, ClockStore

log = logging.getLogger(__name__)

#: A schedule found due this long after its minute is reported missed, not run:
#: the agent was not running when it came round. Ten minutes leaves room for a
#: slow tick, a restart that took a while and a clock that drifts.
LATE_SECONDS = 600.0
#: A booking taken this long ago by a process that never finished it is pending
#: again. A task's own bound (`task_timeout`) is fifteen minutes by default.
LEASE_SECONDS = 3600.0


@dataclass(frozen=True)
class Schedule:
    name: str
    cron: cron.Cron
    message: str
    reply_to: str | None
    #: skip (the default, cron's answer) or run_once: see bundle.ScheduleSpec.
    if_missed: str = "skip"


class Clock:
    """The clock timer: one per agent. start() begins it, aclose() stops it.
    `run(booking)` is the agent's: it builds the task, runs it and delivers
    the reply, returning a short description of where the reply went."""

    def __init__(
        self,
        store: ClockStore,
        schedules: list[Schedule],
        *,
        run: Callable[[Booking], Awaitable[str]],
        zone: ZoneInfo,
        tick_seconds: float = 60.0,
        late_seconds: float = LATE_SECONDS,
        lease_seconds: float = LEASE_SECONDS,
        emit: Callable[..., None] | None = None,
        busy: Callable[[], bool] | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        now: Callable[[], float] = time.time,
        worker: str | None = None,
    ):
        self.store = store
        self.schedules = list(schedules)
        self.run = run
        self.zone = zone
        self.tick_seconds = tick_seconds
        self.late_seconds = late_seconds
        self.lease_seconds = lease_seconds
        self.emit = emit or (lambda kind, **fields: None)
        self.busy = busy or (lambda: False)
        self.sleep = sleep
        self.now = now
        self.worker = worker or os.environ.get("HOSTNAME") or socket.gethostname()
        self._task: asyncio.Task | None = None
        self._working: asyncio.Task | None = None

    def start(self) -> None:
        """Begin the timer. Call from the event loop; a second call does nothing."""
        if self._task is not None:
            return
        self.store.sync_schedules({s.name: s.cron.text for s in self.schedules})
        self._task = asyncio.create_task(self._run(), context=contextvars.Context())

    async def aclose(self) -> None:
        """Stop the timer. A booking being worked is cut; its row comes back
        after the lease, so the next process to serve picks it up."""
        for attr in ("_working", "_task"):
            task = getattr(self, attr)
            setattr(self, attr, None)
            if task is None:
                continue
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    async def _run(self) -> None:
        while True:
            await self.sleep(self.tick_seconds)
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("clock: the tick failed", exc_info=True)
                self.emit("clock_error", error=str(exc))

    async def tick(self) -> None:
        now = self.now()
        await asyncio.to_thread(self._book_due_schedules, now)
        if self._working is not None and not self._working.done():
            return
        if self.busy():
            return
        booking = await asyncio.to_thread(self.store.claim, now, self.worker, self.lease_seconds)
        if booking is None:
            return
        self._working = asyncio.create_task(self._work(booking))

    def _book_due_schedules(self, now: float) -> None:
        for schedule in self.schedules:
            due = self.store.next_due(schedule.name)
            if due is None:
                # First sight of this schedule (or its expression changed): the
                # next firing is the next minute it names, never the one that
                # is passing now, so a restart cannot fire a schedule twice.
                self.store.set_next_due(schedule.name, schedule.cron.next_after(now, self.zone))
                continue
            if due > now:
                continue
            # Walk the minutes the schedule named from the one we were waiting
            # for up to now. Only the newest is a candidate to run, and only
            # when it is fresh; every older one passed while the agent was not
            # running and is reported, not run. An hourly schedule that missed
            # one firing in an outage gets one run at its next minute, never
            # two in a row (one late run when it says if_missed: run_once), and
            # the next minute is found from the schedule's own
            # minutes rather than from now, so a restart inside a due minute does
            # not swallow that minute.
            missed: list[float] = []
            while True:
                following = schedule.cron.next_after(due, self.zone)
                if following > now:
                    break
                missed.append(due)
                due = following
            if now - due > self.late_seconds and schedule.if_missed != "run_once":
                missed.append(due)
            else:
                # Fresh, or the schedule asked for its newest missed minute to run
                # late: one booking either way.
                self.store.book(
                    source=SCHEDULE,
                    name=schedule.name,
                    due_at=due,
                    message=schedule.message,
                    reply_to=schedule.reply_to,
                    now=now,
                )
            if missed:
                log.warning(
                    "clock: schedule %s was due at %s and the agent was not running (%d missed)",
                    schedule.name,
                    cron.describe(missed[-1], self.zone),
                    len(missed),
                )
                self.emit(
                    "clock_missed",
                    name=schedule.name,
                    due=missed[-1],
                    first=missed[0],
                    count=len(missed),
                )
            self.store.set_next_due(schedule.name, schedule.cron.next_after(due, self.zone))

    async def _work(self, booking: Booking) -> None:
        started = self.now()
        label = booking.name or f"booking {booking.id}"
        try:
            where = await self.run(booking)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("clock: %s failed", label, exc_info=True)
            await asyncio.to_thread(
                self.store.finish, booking.id, FAILED, str(exc)[:1000], self.now()
            )
            self.emit("clock_error", name=booking.name, booking=booking.id, error=str(exc))
            return
        await asyncio.to_thread(self.store.finish, booking.id, DONE, where, self.now())
        seconds = round(self.now() - started, 1)
        log.info("clock: %s ran in %ss; %s", label, seconds, where)
        self.emit(
            "clock_run",
            name=booking.name,
            booking=booking.id,
            source=booking.source,
            seconds=seconds,
            where=where,
        )

"""Memory upkeep on a timer inside the runtime (#315).

A chat agent has no hook that fires when a conversation ends and nobody at a
command line, so nothing else closes a quiet conversation, merges rows that
say the same thing, or keeps a fact in use from fading. One timer does, with
no extra process to deploy.

Each pass does two things. It calls the store's `maintain()`: one bounded
pass that calls no model and deletes nothing that was kept (what it does is
the store's to say; a memory backend that does its own upkeep answers with
nothing done). Then it asks the store's `unread()` for recorded conversations
the memory filter has not read and hands them to the filter's lane. That is
how lines survive a restart: the lane holds what waits in memory, so lines
recorded just before the process stopped would otherwise wait for that
conversation's next turn, which may never come.

The pass takes nothing out of memory. A row the filter took out as a secret
stays out: the lines it was said in are blanked in the record, which is what
the lane and the closing pass read, and the store refuses the same statement
when it comes again.

This file imports no store and no model. A pass is not started while a turn
is running; it waits, up to BUSY_TRIES times, and then runs anyway.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import time

log = logging.getLogger(__name__)

# The first pass runs this long after the runtime starts, so lines left unread
# by a restart are picked up without waiting a whole interval.
FIRST_SECONDS = 120.0
# While a turn is running the pass waits this long and looks again, this many
# times.
BUSY_SECONDS = 30.0
BUSY_TRIES = 20
# How many unread conversations one pass hands to the filter's lane, how old
# a person's line must be before it counts as left unread (the lane reads a
# turn within a minute or two), and how often one conversation is handed over
# while it stays unread at the same line: the lane tries each hand-over a few
# times itself. After that it is left alone for RETRY_AFTER_SECONDS, so a
# conversation the model cannot read costs a few questions a day and one a
# long outage left unread is still picked up.
CONVERSATIONS = 5
UNREAD_AFTER_SECONDS = 300.0
HANDOVERS = 3
RETRY_AFTER_SECONDS = 24 * 3600.0
_HANDED_HELD = 500
_PARTS = ("closed", "merged", "reaffirmed", "settled")


class Upkeep:
    """The upkeep timer: one per agent. start() begins it, aclose() stops it,
    run_once() is one pass.

    `store` has `maintain()` and may have `unread()`; `lane` is the memory
    filter's Lane, or None when the filter is off, and then only maintain()
    runs. `busy()` says whether a turn is running. `emit(kind, **fields)` gets
    "upkeep_run" with what the pass did and "upkeep_error"; both are logged
    too. Nothing here raises into the Agent."""

    def __init__(
        self,
        store,
        lane=None,
        *,
        every_seconds: float,
        emit=None,
        busy=None,
        first_seconds: float = FIRST_SECONDS,
        sleep=asyncio.sleep,
        clock=time.monotonic,
    ):
        self.store = store
        self.lane = lane
        self.every_seconds = every_seconds
        self.emit = emit or (lambda kind, **fields: None)
        self.busy = busy or (lambda: False)
        self.first_seconds = first_seconds
        self.sleep = sleep
        self.clock = clock
        self._started = clock()
        # conversation -> (the line it was unread through, times handed over,
        # when it was last handed over)
        self._handed: dict[str, tuple[int, int, float]] = {}
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        """Begin the timer. Call from the event loop; a second call does
        nothing."""
        if self._task is None or self._task.done():
            self._started = self.clock()
            # An empty context, as for the filter's lane: a pass is no part of
            # any task, so what it emits is not counted as one's.
            self._task = asyncio.create_task(self._run(), context=contextvars.Context())

    async def aclose(self) -> None:
        """Stop the timer. A pass that is running is cut; what it had not
        done waits for the next start."""
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _run(self) -> None:
        await self.sleep(self.first_seconds)
        while True:
            await self.run_once()
            await self.sleep(self.every_seconds)

    async def run_once(self) -> dict | None:
        """One pass. Returns what it did, or None when it failed (logged and
        emitted, never raised)."""
        try:
            for _ in range(BUSY_TRIES):
                if not self.busy():
                    break
                await self.sleep(BUSY_SECONDS)
            began = self.clock()
            done = dict(await self.store.maintain() or {})
            failed = list(done.get("failed") or [])
            try:
                unread = await self._hand_over()
            except Exception:
                log.warning("memory upkeep: looking for unread conversations failed", exc_info=True)
                unread = 0
                failed.append("unread")
            result = {part: int(done.get(part) or 0) for part in _PARTS}
            result.update(unread=unread, failed=failed)
            result["seconds"] = round(self.clock() - began, 2)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("memory upkeep: the pass failed", exc_info=True)
            self.emit("upkeep_error", error=str(exc))
            return None
        log.info(
            "memory upkeep: %s",
            " ".join(f"{key}={value}" for key, value in result.items() if key != "failed")
            + (f" failed={','.join(failed)}" if failed else ""),
        )
        self.emit("upkeep_run", **result)
        return result

    async def _hand_over(self) -> int:
        """Hand the conversations left unread to the filter's lane. Returns
        how many."""
        unread = getattr(self.store, "unread", None)
        if self.lane is None or unread is None or not self.lane.has_room():
            # Past the day's ceiling the lane reads nothing; the lines wait.
            return 0
        now = self.clock()
        given_up = [
            (name, None)
            for name, (_, times, at) in self._handed.items()
            if times >= HANDOVERS and now - at < RETRY_AFTER_SECONDS
        ]
        found = await unread(
            limit=CONVERSATIONS,
            # After a start nothing older than the start is in the lane.
            quiet_seconds=min(UNREAD_AFTER_SECONDS, now - self._started),
            skip=[*self.lane.waiting(), *given_up],
        )
        for row in found:
            name = row["conversation"]
            through, times, _ = self._handed.pop(name, (row["through"], 0, now))
            if through != row["through"] or times >= HANDOVERS:
                times = 0  # other lines by now, or it has been left alone a day
            self._handed[name] = (row["through"], times + 1, now)
            self.lane.note(name, lines=row["lines"])
        while len(self._handed) > _HANDED_HELD:
            del self._handed[next(iter(self._handed))]
        return len(found)

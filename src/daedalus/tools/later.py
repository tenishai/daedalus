"""later.*: the agent books work for itself at a time (the clock runs it).

`later.book` writes one booking to the clock's store with the conversation it
was booked in, so the follow-up continues that conversation: a Slack thread's
booking answers in the thread. `later.list` and `later.cancel` read and cancel
pending bookings. On with `tools.builtin.later: {}` and the names in
`tools.allow`; never on a program-asked turn (`knowledge_only` is False), so a
colleague cannot fill another agent's calendar.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from zoneinfo import ZoneInfo

from daedalus.clock import cron
from daedalus.clock.store import LATER, ClockStore
from daedalus.tools.colleagues import current_context_id

BOOK_TOOL = "later.book"
LIST_TOOL = "later.list"
CANCEL_TOOL = "later.cancel"

#: The furthest ahead a booking may be: a year, the clock's own horizon.
MAX_MINUTES = 366 * 24 * 60

_SPECS = [
    {
        "name": BOOK_TOOL,
        "description": (
            "Book a message to yourself at a later time; the clock runs it as a new "
            "task in this same conversation and the reply goes where this one goes. "
            "Use it to check back on something that is still running, to follow up "
            "when an answer has not come, or to do a piece of work at a set time. "
            "Give `in_minutes` or `at`, not both."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": "What to do when the time comes, written to yourself.",
                },
                "in_minutes": {
                    "type": "integer",
                    "description": "How many minutes from now.",
                },
                "at": {
                    "type": "string",
                    "description": "A time in ISO 8601 with an offset or zone, "
                    "such as 2026-12-23T09:00:00+00:00.",
                },
                "carry": {
                    "type": "string",
                    "description": "Facts the follow-up will need that you have now "
                    "and may not have then: ids, names, what you saw.",
                },
            },
            "required": ["message"],
        },
    },
    {
        "name": LIST_TOOL,
        "description": "List the bookings waiting to run, with their ids and times.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": CANCEL_TOOL,
        "description": "Cancel a waiting booking by id (from later.list or later.book).",
        "parameters": {
            "type": "object",
            "properties": {"id": {"type": "integer", "description": "The booking's id."}},
            "required": ["id"],
        },
    },
]


class LaterToolProvider:
    knowledge_only = False

    def __init__(self, store: ClockStore, zone: ZoneInfo | None = None, now=cron.now):
        self.store = store
        self.zone = zone or ZoneInfo("UTC")
        self.now = now

    async def tools(self) -> list[dict]:
        return [dict(spec) for spec in _SPECS]

    async def call(self, name: str, payload: dict) -> str:
        if name == BOOK_TOOL:
            return await self._book(payload)
        if name == LIST_TOOL:
            return await self._list()
        if name == CANCEL_TOOL:
            return await self._cancel(payload)
        return f"Unknown tool: {name}"

    async def _book(self, payload: dict) -> str:
        message = str(payload.get("message") or "").strip()
        if not message:
            return "Say what to do when the time comes (message)."
        now = self.now()
        try:
            due = _due(payload, now)
        except ValueError as exc:
            return str(exc)
        carry = str(payload.get("carry") or "").strip() or None
        booking = await asyncio.to_thread(
            self.store.book,
            source=LATER,
            due_at=due,
            message=message,
            carry=carry,
            conversation=current_context_id.get(),
            now=now,
        )
        return (
            f"Booked #{booking.id} for {cron.describe(due, self.zone)}. "
            "The clock will run it as a new task in this conversation."
        )

    async def _list(self) -> str:
        pending = await asyncio.to_thread(self.store.pending)
        if not pending:
            return "Nothing is booked."
        lines = [
            json.dumps(
                {
                    "id": b.id,
                    "due": cron.describe(b.due_at, self.zone),
                    "from": b.name or "later.book",
                    "message": b.message[:200],
                }
            )
            for b in pending
        ]
        return "\n".join(lines)

    async def _cancel(self, payload: dict) -> str:
        try:
            booking_id = int(payload.get("id"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return "Give the booking's id (a number from later.list)."
        if await asyncio.to_thread(self.store.cancel, booking_id):
            return f"Cancelled #{booking_id}."
        return f"There is no waiting booking #{booking_id}."


def _due(payload: dict, now: float) -> float:
    """The booking's time from `in_minutes` or `at`; ValueError says what is wrong."""
    minutes = payload.get("in_minutes")
    at = str(payload.get("at") or "").strip()
    if minutes is not None and at:
        raise ValueError("Give in_minutes or at, not both.")
    if minutes is not None:
        try:
            minutes = int(minutes)
        except (TypeError, ValueError):
            raise ValueError("in_minutes must be a whole number of minutes.") from None
        if not 1 <= minutes <= MAX_MINUTES:
            raise ValueError(f"in_minutes must be between 1 and {MAX_MINUTES} (a year).")
        return now + minutes * 60
    if not at:
        raise ValueError("Say when: in_minutes (from now) or at (an ISO 8601 time).")
    try:
        when = datetime.fromisoformat(at)
    except ValueError:
        raise ValueError(
            f"{at!r} is not an ISO 8601 time; write it like 2026-12-23T09:00:00+00:00."
        ) from None
    if when.tzinfo is None:
        raise ValueError(f"{at!r} has no zone or offset; add one, such as +00:00.")
    due = when.timestamp()
    if due <= now:
        raise ValueError(f"{at!r} has already passed.")
    if due - now > MAX_MINUTES * 60:
        raise ValueError(f"{at!r} is more than a year away.")
    return due

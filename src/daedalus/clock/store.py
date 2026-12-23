"""The clock's bookings: one SQLite file beside the agent's memory.

A booking is one piece of work due at a time: a schedule's next firing, or a
follow-up the agent booked for itself with `later.book`. The file lives on the
memory volume (`clock.db` beside `techne.db`), so a booking survives a restart,
and a row is taken with one statement that only succeeds while it is still
pending, so two processes on the same file never both run it. A row taken by a
process that died comes back after `lease_seconds`.

Plain sqlite3, synchronous: the timer calls it through asyncio.to_thread.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

CLOCK_FILENAME = "clock.db"

#: A booking's `source`.
SCHEDULE = "schedule"
LATER = "later"

PENDING = "pending"
TAKEN = "taken"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bookings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    name TEXT,
    due_at REAL NOT NULL,
    message TEXT NOT NULL,
    carry TEXT,
    conversation TEXT,
    reply_to TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at REAL NOT NULL,
    taken_at REAL,
    taken_by TEXT,
    finished_at REAL,
    result TEXT
);
CREATE INDEX IF NOT EXISTS idx_bookings_due ON bookings(status, due_at);
CREATE TABLE IF NOT EXISTS schedules (
    name TEXT PRIMARY KEY,
    cron TEXT NOT NULL,
    next_due REAL
);
"""


@dataclass(frozen=True)
class Booking:
    id: int
    source: str
    name: str | None
    due_at: float
    message: str
    carry: str | None
    conversation: str | None
    reply_to: str | None
    status: str
    created_at: float

    @classmethod
    def _from_row(cls, row: sqlite3.Row) -> Booking:
        return cls(
            id=row["id"],
            source=row["source"],
            name=row["name"],
            due_at=row["due_at"],
            message=row["message"],
            carry=row["carry"],
            conversation=row["conversation"],
            reply_to=row["reply_to"],
            status=row["status"],
            created_at=row["created_at"],
        )


def clock_path(memory_db_path: str | Path) -> Path:
    """The clock's file lives beside the techne db, on the same volume."""
    return Path(memory_db_path).parent / CLOCK_FILENAME


class ClockStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    @contextmanager
    def _connect(self):
        """One autocommit connection, closed whatever happens (#95)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            conn.executescript(_SCHEMA)
            yield conn
        finally:
            conn.close()

    # -- schedules -------------------------------------------------------------

    def sync_schedules(self, wanted: dict[str, str]) -> None:
        """Make the schedules table say what the bundle says: a schedule whose
        expression changed forgets its next firing (recomputed on the next
        tick), one the bundle dropped is removed with its pending bookings."""
        with self._connect() as conn:
            known = {row["name"]: row["cron"] for row in conn.execute("SELECT * FROM schedules")}
            for name in set(known) - set(wanted):
                conn.execute("DELETE FROM schedules WHERE name = ?", (name,))
                conn.execute(
                    "UPDATE bookings SET status = ? WHERE source = ? AND name = ? AND status = ?",
                    (CANCELLED, SCHEDULE, name, PENDING),
                )
            for name, cron in wanted.items():
                if known.get(name) != cron:
                    conn.execute(
                        "INSERT INTO schedules(name, cron, next_due) VALUES (?, ?, NULL) "
                        "ON CONFLICT(name) DO UPDATE SET cron = excluded.cron, next_due = NULL",
                        (name, cron),
                    )

    def next_due(self, name: str) -> float | None:
        with self._connect() as conn:
            row = conn.execute("SELECT next_due FROM schedules WHERE name = ?", (name,)).fetchone()
        return None if row is None else row["next_due"]

    def set_next_due(self, name: str, when: float) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE schedules SET next_due = ? WHERE name = ?", (when, name))

    # -- bookings --------------------------------------------------------------

    def book(
        self,
        *,
        source: str,
        due_at: float,
        message: str,
        now: float,
        name: str | None = None,
        carry: str | None = None,
        conversation: str | None = None,
        reply_to: str | None = None,
    ) -> Booking:
        with self._connect() as conn:
            row = conn.execute(
                "INSERT INTO bookings(source, name, due_at, message, carry, conversation, "
                "reply_to, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING *",
                (source, name, due_at, message, carry, conversation, reply_to, PENDING, now),
            ).fetchone()
        return Booking._from_row(row)

    def claim(self, now: float, worker: str, lease_seconds: float) -> Booking | None:
        """Take the longest-due pending booking, or None. A booking another
        worker took more than `lease_seconds` ago is pending again first."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE bookings SET status = ?, taken_at = NULL, taken_by = NULL "
                "WHERE status = ? AND taken_at < ?",
                (PENDING, TAKEN, now - lease_seconds),
            )
            # One statement takes the row. The trailing `AND status = ?` is
            # redundant on SQLite, where a statement is atomic, and is what
            # keeps two sessions from both taking the row the day this table
            # lives in Postgres (the second UPDATE re-reads the row after the
            # first commits and finds it taken).
            row = conn.execute(
                "UPDATE bookings SET status = ?, taken_at = ?, taken_by = ? "
                "WHERE id = (SELECT id FROM bookings WHERE status = ? AND due_at <= ? "
                "ORDER BY due_at LIMIT 1) AND status = ? RETURNING *",
                (TAKEN, now, worker, PENDING, now, PENDING),
            ).fetchone()
        return None if row is None else Booking._from_row(row)

    def finish(self, booking_id: int, status: str, result: str | None, now: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE bookings SET status = ?, finished_at = ?, result = ? WHERE id = ?",
                (status, now, result, booking_id),
            )

    def cancel(self, booking_id: int) -> bool:
        """Cancel a pending booking; False when there is no such pending row."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE bookings SET status = ? WHERE id = ? AND status = ?",
                (CANCELLED, booking_id, PENDING),
            )
        return cur.rowcount == 1

    def pending(self, limit: int = 50) -> list[Booking]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM bookings WHERE status = ? ORDER BY due_at LIMIT ?",
                (PENDING, limit),
            ).fetchall()
        return [Booking._from_row(row) for row in rows]

    def get(self, booking_id: int) -> Booking | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM bookings WHERE id = ?", (booking_id,)).fetchone()
        return None if row is None else Booking._from_row(row)

"""Conversation journal: the durable record the daily-learnings summarizer
reads, and the one a transport reads a thread back from after a restart
(`load`; the Slack transport keeps its thread map in memory and this is the
only copy that survives the process). Checkpoints cannot serve this purpose --
a task's checkpoint row is dropped the moment the task completes
(engines/litellm.py, LiteLLMEngine.run), and checkpoints carry neither
timestamps in their payload nor a list API. This journal is the opposite
trade: one row per (context_id, owner), upserted AT completion, kept
for RETENTION_DAYS, pruned on every write.

It lives in journal.db beside the techne db on the agent's persistent
volume (see journal_path), NOT in ~/.cache -- the journal must survive pod
restarts to answer "what happened yesterday".

Best-effort by contract: the one runtime writer (Agent._journal_conversation)
wraps record() in try/except -- a journal failure must never fail the task
that produced the conversation.

Timestamps are ISO-8601 UTC strings; every stamp is written with the same
offset, so lexicographic comparison in SQL is chronologically correct.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

JOURNAL_FILENAME = "journal.db"
RETENTION_DAYS = 7

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS conversations ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "context_id TEXT NOT NULL, "
    "history TEXT NOT NULL, "
    "created_at TEXT NOT NULL)"
)


def journal_path(memory_db_path: str | Path) -> Path:
    """The journal lives beside the techne db, on the same volume."""
    return Path(memory_db_path).parent / JOURNAL_FILENAME


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(_SCHEMA)
    # The verified sub that wrote the row (#212); NULL without auth. Added in
    # place on a journal from before it, since rows live only RETENTION_DAYS.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(conversations)")}
    if "owner" not in columns:
        conn.execute("ALTER TABLE conversations ADD COLUMN owner TEXT")
    # Whether the transport was following this conversation without being
    # asked each time (a Slack thread the agent was mentioned in at the top).
    # Read back by `load` so a restart keeps following it. Same in-place add.
    if "followed" not in columns:
        conn.execute("ALTER TABLE conversations ADD COLUMN followed INTEGER NOT NULL DEFAULT 0")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_conversations_created_at "
        "ON conversations(created_at)"
    )
    return conn


def record(
    path: str | Path,
    context_id: str,
    history: list[dict],
    *,
    owner: str | None = None,
    followed: bool = False,
    now: datetime | None = None,
) -> None:
    """Record one completed conversation, upserted per context_id.
    `history` is a list of {"role": ..., "text": ...} dicts, plus
    "sender" when the transport knew who spoke (Message.model_dump()
    shape). Slack keeps one Task per thread, so
    Task.history accumulates across turns -- each write's history is a
    superset of the last one recorded under the same context_id. Without
    the upsert an N-turn thread would leave N rows, each holding a bigger
    copy of the same conversation (quadratic growth); the prior row for
    this context_id is deleted before the new one is inserted, in the same
    transaction, so exactly one row per (context_id, owner) ever survives. Rows
    older than RETENTION_DAYS are pruned in the same write, so the journal
    is self-limiting without any separate sweeper.

    `owner` is the task's verified sub under auth (#212). The upsert replaces
    only the row with the same context_id AND owner: the contextId is the
    caller's choice, so without this another sub could reuse it and replace
    this caller's row. Without auth every row's owner is NULL, as before.

    `followed` says the transport answers in this conversation unasked (see
    _connect); it rides on the row so `load` can hand it back."""
    moment = now or datetime.now(UTC)
    cutoff = (moment - timedelta(days=RETENTION_DAYS)).isoformat()
    conn = _connect(Path(path))
    try:
        conn.execute(
            "DELETE FROM conversations WHERE context_id = ? AND owner IS ?",
            (context_id, owner),
        )
        conn.execute(
            "INSERT INTO conversations (context_id, history, created_at, owner, followed) "
            "VALUES (?, ?, ?, ?, ?)",
            (context_id, json.dumps(history), moment.isoformat(), owner, int(bool(followed))),
        )
        conn.execute("DELETE FROM conversations WHERE created_at < ?", (cutoff,))
        conn.commit()
    finally:
        conn.close()


def recent(
    path: str | Path, *, hours: int = 24, now: datetime | None = None
) -> list[dict]:
    """Conversations from the last `hours`, oldest first. A missing journal
    file reads as no conversations, never an error; a row whose history
    fails to parse is skipped rather than sinking the read."""
    journal = Path(path)
    if not journal.exists():
        return []
    moment = now or datetime.now(UTC)
    cutoff = (moment - timedelta(hours=hours)).isoformat()
    conn = _connect(journal)
    try:
        rows = conn.execute(
            "SELECT context_id, history, created_at FROM conversations "
            "WHERE created_at >= ? ORDER BY created_at",
            (cutoff,),
        ).fetchall()
    finally:
        conn.close()
    out: list[dict] = []
    for context_id, history, created_at in rows:
        try:
            parsed = json.loads(history)
        except json.JSONDecodeError:
            continue
        out.append(
            {"context_id": context_id, "history": parsed, "created_at": created_at}
        )
    return out


def load(path: str | Path, context_id: str, *, owner: str | None = None) -> dict | None:
    """The one conversation recorded under `context_id` by `owner`, as
    {"history": [...], "followed": bool, "created_at": str}, or None when there
    is none. The transport that keeps conversations in memory calls this on a
    miss, so a process restart does not turn a running thread into a blank one.
    Same owner rule as `record`: a row another sub wrote is not this caller's.
    A missing journal file, or a row whose history fails to parse, reads as
    None, never an error."""
    journal = Path(path)
    if not journal.exists():
        return None
    conn = _connect(journal)
    try:
        row = conn.execute(
            "SELECT history, followed, created_at FROM conversations "
            "WHERE context_id = ? AND owner IS ? ORDER BY created_at DESC LIMIT 1",
            (context_id, owner),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    try:
        history = json.loads(row[0])
    except json.JSONDecodeError:
        return None
    if not isinstance(history, list):
        return None
    return {"history": history, "followed": bool(row[1]), "created_at": row[2]}

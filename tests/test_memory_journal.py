"""The conversation journal: what the learnings summarizer reads.

Plain sqlite + stdlib -- no techne dependency, so no importorskip here.
"""

from datetime import UTC, datetime, timedelta

from daedalus.memory.journal import journal_path, recent, record

NOW = datetime(2026, 9, 1, 12, 0, tzinfo=UTC)


def test_journal_path_is_sibling_of_memory_db(tmp_path):
    assert journal_path(tmp_path / "techne.db") == tmp_path / "journal.db"


def test_record_then_recent_roundtrips(tmp_path):
    path = tmp_path / "journal.db"
    history = [{"role": "user", "text": "hi"}, {"role": "agent", "text": "hello"}]
    record(path, "slack:C1:171", history, now=NOW)

    rows = recent(path, now=NOW)

    assert len(rows) == 1
    assert rows[0]["context_id"] == "slack:C1:171"
    assert rows[0]["history"] == history


def test_recent_excludes_rows_older_than_window(tmp_path):
    path = tmp_path / "journal.db"
    record(path, "old", [{"role": "user", "text": "stale"}], now=NOW - timedelta(hours=25))
    record(path, "new", [{"role": "user", "text": "fresh"}], now=NOW - timedelta(hours=1))

    rows = recent(path, now=NOW)

    assert [r["context_id"] for r in rows] == ["new"]


def test_recent_orders_oldest_first(tmp_path):
    path = tmp_path / "journal.db"
    record(path, "first", [{"role": "user", "text": "a"}], now=NOW - timedelta(hours=3))
    record(path, "second", [{"role": "user", "text": "b"}], now=NOW - timedelta(hours=1))

    rows = recent(path, now=NOW)

    assert [r["context_id"] for r in rows] == ["first", "second"]


def test_record_prunes_past_retention(tmp_path):
    path = tmp_path / "journal.db"
    record(path, "ancient", [{"role": "user", "text": "x"}], now=NOW - timedelta(days=8))
    record(path, "today", [{"role": "user", "text": "y"}], now=NOW)

    # The 8-day-old row was pruned by today's write; widen the read window
    # past it to prove deletion rather than mere filtering.
    rows = recent(path, hours=24 * 30, now=NOW)

    assert [r["context_id"] for r in rows] == ["today"]


def test_recent_missing_file_reads_as_empty(tmp_path):
    assert recent(tmp_path / "journal.db", now=NOW) == []


def test_record_upserts_per_context_id(tmp_path):
    # Slack keeps one Task per thread, so Task.history accumulates across
    # turns -- an N-turn thread recording the same context_id N times must
    # leave exactly one row (the latest history), not N growing copies.
    path = tmp_path / "journal.db"
    short = [{"role": "user", "text": "turn one"}]
    long = [
        {"role": "user", "text": "turn one"},
        {"role": "agent", "text": "ack"},
        {"role": "user", "text": "turn two"},
    ]
    record(path, "slack:C1:171", short, now=NOW - timedelta(minutes=5))
    record(path, "slack:C1:171", long, now=NOW)

    rows = recent(path, now=NOW)

    assert len(rows) == 1
    assert rows[0]["context_id"] == "slack:C1:171"
    assert rows[0]["history"] == long


# ---- #212: under auth, a reused contextId cannot replace another sub's row ----


def test_another_owner_reusing_a_context_id_does_not_replace_the_row(tmp_path):
    from daedalus.memory import journal

    path = tmp_path / "journal.db"
    journal.record(path, "ctx-1", [{"role": "user", "text": "alice's question"}], owner="alice")
    journal.record(path, "ctx-1", [{"role": "user", "text": "bob's overwrite"}], owner="bob")
    texts = sorted(r["history"][0]["text"] for r in journal.recent(path))
    assert texts == ["alice's question", "bob's overwrite"]


def test_the_same_owner_still_upserts(tmp_path):
    from daedalus.memory import journal

    path = tmp_path / "journal.db"
    journal.record(path, "ctx-1", [{"role": "user", "text": "turn 1"}], owner="alice")
    journal.record(path, "ctx-1", [{"role": "user", "text": "turn 1 and 2"}], owner="alice")
    assert [r["history"][0]["text"] for r in journal.recent(path)] == ["turn 1 and 2"]


def test_without_auth_it_upserts_as_before(tmp_path):
    from daedalus.memory import journal

    path = tmp_path / "journal.db"
    journal.record(path, "ctx-1", [{"role": "user", "text": "a"}])
    journal.record(path, "ctx-1", [{"role": "user", "text": "b"}])
    assert [r["history"][0]["text"] for r in journal.recent(path)] == ["b"]


def test_a_journal_from_before_the_owner_column_is_upgraded(tmp_path):
    import sqlite3

    from daedalus.memory import journal

    path = tmp_path / "journal.db"
    old = sqlite3.connect(path)
    old.execute(
        "CREATE TABLE conversations (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "context_id TEXT NOT NULL, history TEXT NOT NULL, created_at TEXT NOT NULL)"
    )
    old.commit()
    old.close()
    journal.record(path, "ctx-1", [{"role": "user", "text": "x"}], owner="alice")
    assert [r["context_id"] for r in journal.recent(path)] == ["ctx-1"]


# ---- #305: a transport reads a conversation back after a restart ----


def test_load_returns_the_recorded_conversation_and_whether_it_was_followed(tmp_path):
    from daedalus.memory import journal

    path = tmp_path / "journal.db"
    history = [
        {"role": "user", "text": "hey", "sender": "U1"},
        {"role": "agent", "text": "hi"},
    ]
    journal.record(path, "slack:C1:10.0", history, followed=True, now=NOW)
    journal.record(path, "slack:C1:20.0", history, now=NOW)

    assert journal.load(path, "slack:C1:10.0") == {
        "history": history,
        "followed": True,
        "created_at": NOW.isoformat(),
    }
    assert journal.load(path, "slack:C1:20.0")["followed"] is False


def test_load_of_an_unknown_conversation_or_a_missing_journal_is_none(tmp_path):
    from daedalus.memory import journal

    path = tmp_path / "journal.db"
    assert journal.load(path, "slack:C1:10.0") is None  # no file at all
    journal.record(path, "slack:C1:10.0", [{"role": "user", "text": "hey"}], now=NOW)
    assert journal.load(path, "slack:C1:99.0") is None


def test_load_honours_the_owner_like_record_does(tmp_path):
    from daedalus.memory import journal

    path = tmp_path / "journal.db"
    journal.record(path, "ctx-1", [{"role": "user", "text": "alice's"}], owner="alice")
    assert journal.load(path, "ctx-1") is None
    assert journal.load(path, "ctx-1", owner="bob") is None
    assert journal.load(path, "ctx-1", owner="alice")["history"][0]["text"] == "alice's"


def test_a_journal_from_before_followed_reads_and_writes(tmp_path):
    """A journal.db written by an older daedalus has no `followed` column; the
    first open adds it, and its rows read back as not followed."""
    import sqlite3

    from daedalus.memory import journal

    path = tmp_path / "journal.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE conversations (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "context_id TEXT NOT NULL, history TEXT NOT NULL, created_at TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO conversations (context_id, history, created_at) VALUES (?, ?, ?)",
        ("slack:C1:10.0", '[{"role": "user", "text": "old"}]', NOW.isoformat()),
    )
    conn.commit()
    conn.close()

    assert journal.load(path, "slack:C1:10.0") == {
        "history": [{"role": "user", "text": "old"}],
        "followed": False,
        "created_at": NOW.isoformat(),
    }
    journal.record(path, "slack:C1:10.0", [{"role": "user", "text": "new"}], followed=True, now=NOW)
    assert journal.load(path, "slack:C1:10.0")["followed"] is True

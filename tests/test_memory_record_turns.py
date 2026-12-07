"""TechneMemoryStore.record_turn (#192): a conversation's turns land in techne's own
tables, one session per conversation, and nothing about a chat is queued to leave."""

import sqlite3

import pytest

pytest.importorskip("techne.api", reason="needs techne 0.19.1 or later")

from daedalus.memory.techne import TechneMemoryStore, session_id  # noqa: E402

TURN_ONE = [
    {"kind": "person", "text": "how is monitor A?", "speaker": "U1"},
    {"kind": "tool", "tool": "monitors.get", "text": "arguments: {}\nresult (ok): quiet"},
    {"kind": "reply", "text": "monitor A is quiet"},
]
TURN_TWO = [
    {"kind": "person", "text": "and dashboard B?"},
    {"kind": "reply", "text": "dashboard B is green"},
]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TECHNE_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("standalone: true\n")
    from techne.core.database import init_db

    init_db(tmp_path / "techne.db")
    return tmp_path


def _rows(home, sql):
    with sqlite3.connect(f"file:{home / 'techne.db'}?mode=ro", uri=True) as db:
        return db.execute(sql).fetchall()


async def test_two_turns_are_one_open_session_with_a_row_per_event(home):
    store = TechneMemoryStore(home=home)

    await store.record_turn("slack:C1:1.1", TURN_ONE)
    await store.record_turn("slack:C1:1.1", TURN_TWO)

    assert _rows(home, "select id, ended_at from sessions") == [("daedalus:slack:C1:1.1", None)]
    assert _rows(home, "select tool_name, content from observations order by id") == [
        ("user_prompt", "speaker: U1\nhow is monitor A?"),
        ("monitors.get", "arguments: {}\nresult (ok): quiet"),
        ("assistant_reply", "monitor A is quiet"),
        ("user_prompt", "and dashboard B?"),
        ("assistant_reply", "dashboard B is green"),
    ]
    assert _rows(home, "select session_id from threads") == [("daedalus:slack:C1:1.1",)]
    # The words of a chat stay in this store: nothing is queued to go anywhere.
    assert _rows(home, "select count(*) from outbox") == [(0,)]


async def test_two_callers_with_one_conversation_id_do_not_share_a_session(home):
    store = TechneMemoryStore(home=home)

    await store.record_turn("thread-1", TURN_TWO, owner="service:a")
    await store.record_turn("thread-1", TURN_TWO, owner="service:b")

    ids = {row[0] for row in _rows(home, "select id from sessions")}
    assert ids == {session_id("thread-1", "service:a"), session_id("thread-1", "service:b")}
    assert len(ids) == 2
    assert all("service:" not in i for i in ids)

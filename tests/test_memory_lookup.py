"""TechneMemoryStore.lookup (#315): what the `memory.lookup` tool finds in a real
store, by topic, by a window of days, or both, and for whom."""

import sqlite3
from datetime import UTC, datetime, timedelta

import pytest

pytest.importorskip("techne.api", reason="needs techne 0.19.1 or later")

from techne.core import knowledge  # noqa: E402

from daedalus.memory.techne import TechneMemoryStore, session_id  # noqa: E402


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("TECHNE_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("standalone: true\n")
    from techne.core.database import init_db

    init_db(tmp_path / "techne.db").close()
    return TechneMemoryStore(home=tmp_path, use_vectors=False)


def day(ago: int) -> str:
    return (datetime.now(UTC) - timedelta(days=ago)).strftime("%Y-%m-%d")


async def talk(store, conversation, asked, answered, *, speaker="U1", owner=None, ago=0):
    """One recorded exchange, moved `ago` days into the past."""
    await store.record_turn(
        conversation,
        [
            {"kind": "person", "text": asked, "speaker": speaker},
            {"kind": "tool", "tool": "monitors.get", "text": "result (ok): state: alert"},
            {"kind": "reply", "text": answered},
        ],
        owner=owner,
    )
    if ago:
        with sqlite3.connect(store.db_path) as db:
            db.execute(
                "update observations set timestamp = ? where session_id = ?",
                (f"{day(ago)} 14:05:09", session_id(conversation, owner)),
            )


def said(found):
    return [(row["conversation"], row["role"], row["who"], row["text"]) for row in found["said"]]


async def test_a_day_s_talk_comes_back_though_newer_talk_matches_the_topic_better(store):
    await talk(store, "c-old", "monitor A fired, look at dashboard B", "B shows a backlog.", ago=2)
    for i in range(60):
        await talk(
            store, f"c-new-{i}", "monitor A dashboard B monitor A dashboard B", f"Still fine {i}."
        )

    found = await store.lookup(
        "monitor A and dashboard B", since=day(2), until=day(2), speaker="U1", conversation="now"
    )

    assert said(found) == [
        ("c-old", "user", "U1", "monitor A fired, look at dashboard B"),
        ("c-old", "agent", None, "B shows a backlog."),
    ]
    assert found["said"][0]["when"] == f"{day(2)} 14:05:09"
    assert found["partial"] is False


async def test_a_window_with_no_topic_is_that_window_s_talk_in_order(store):
    await talk(store, "c1", "is the queue ok?", "Yes.", ago=3)
    await talk(store, "c2", "and the cache?", "Also fine.", ago=2)
    await talk(store, "c3", "today's question", "today's answer")

    found = await store.lookup(since=day(3), until=day(2), speaker="U1")

    assert said(found) == [
        ("c1", "user", "U1", "is the queue ok?"),
        ("c1", "agent", None, "Yes."),
        ("c2", "user", "U1", "and the cache?"),
        ("c2", "agent", None, "Also fine."),
    ]


async def test_a_one_letter_word_alone_does_not_find_a_row(store):
    await talk(store, "c-b", "monitor B is noisy", "Muted monitor B.", ago=1)
    await talk(store, "c-a", "monitor A is noisy", "Muted monitor A.", ago=1)
    await talk(store, "c-none", "a quiet day, nothing to see", "Good.", ago=1)

    found = await store.lookup("monitor A", since=day(1), until=day(1), speaker="U1")

    # The quiet day has the word "a" and is not about a monitor. Both monitors
    # are handed back, in the order they were talked about.
    assert [row["conversation"] for row in found["said"]] == ["c-b", "c-b", "c-a", "c-a"]


async def test_the_best_match_is_kept_when_only_so_many_rows_are_handed_back(store, monkeypatch):
    monkeypatch.setattr("daedalus.memory.techne._LOOKUP_SAID", 2)
    await talk(store, "c-b", "monitor B is noisy", "Muted monitor B.", ago=1)
    await talk(store, "c-a", "monitor A is noisy", "Muted monitor A.", ago=1)

    found = await store.lookup("monitor A", since=day(1), until=day(1), speaker="U1")

    assert [row["conversation"] for row in found["said"]] == ["c-a", "c-a"]
    assert found["partial"] is True


async def test_a_topic_with_no_window_finds_the_exchange_it_was_part_of(store):
    await talk(store, "c1", "what does the lantern job do?", "It rebuilds the nightly index.")
    await talk(store, "c2", "is lunch ready?", "I cannot tell.")

    found = await store.lookup("lantern", speaker="U1", conversation="now")

    assert said(found) == [
        ("c1", "user", "U1", "what does the lantern job do?"),
        ("c1", "agent", None, "It rebuilds the nightly index."),
    ]


async def test_a_person_is_shown_only_the_conversations_they_took_part_in(store):
    await talk(store, "c-theirs", "the lantern job failed for me", "Rerun it.", speaker="U2")
    await talk(store, "c-owned", "the lantern job again", "Rerun it.", owner="someone-else")
    await talk(store, "c-now", "what about the lantern job?", "Looking.")

    as_one = await store.lookup("lantern job", speaker="U1", conversation="c-now")
    as_two = await store.lookup("lantern job", speaker="U2", conversation="c-now")
    by_day = await store.lookup(since=day(0), speaker="U1", conversation="c-now")

    # U1 spoke only in the conversation being answered, which the model already has.
    assert as_one["said"] == [] and by_day["said"] == []
    assert said(as_two) == [
        ("c-theirs", "user", "U2", "the lantern job failed for me"),
        ("c-theirs", "agent", None, "Rerun it."),
    ]
    # The same person under another caller is that caller's conversation.
    owned = await store.lookup("lantern job", speaker="U1", owner="someone-else")
    assert [row["conversation"] for row in owned["said"]] == ["c-owned", "c-owned"]


async def test_what_was_kept_is_found_by_topic_and_by_the_day_it_was_kept(store):
    def keep(content, **kwargs):
        return knowledge.store(store.db_path, content, type="fact", **kwargs)

    await store.remember("The lantern job runs at 02:00 UTC.", speaker="U1", conversation="c1")
    old = keep("The lantern job used to run hourly.", confidence="medium", tags="speaker:U1")
    keep("Likes the lantern festival.", confidence="low", tags="speaker:U2")
    with sqlite3.connect(store.db_path) as db:
        db.execute(
            "update knowledge set created_at = ?, updated_at = ? where id = ?",
            (f"{day(40)} 09:00:00", f"{day(40)} 09:00:00", old),
        )

    by_topic = await store.lookup("lantern", speaker="U1")
    by_day = await store.lookup(since=day(41), until=day(39), speaker="U1")
    theirs = await store.lookup("lantern festival", speaker="U2")

    # U2's small talk is theirs to be reminded of, and nobody else's.
    assert sorted(row["content"] for row in by_topic["kept"]) == [
        "The lantern job runs at 02:00 UTC.",
        "The lantern job used to run hourly.",
    ]
    assert by_day["kept"] == [
        {
            "content": "The lantern job used to run hourly.",
            "when": f"{day(40)} 09:00:00",
            "speakers": ["U1"],
        }
    ]
    assert "Likes the lantern festival." in [row["content"] for row in theirs["kept"]]


async def test_a_window_that_holds_more_than_was_read_says_so(store, monkeypatch):
    await talk(store, "c1", "the oldest question", "the oldest answer", ago=3)
    await talk(store, "c2", "a newer question", "a newer answer", ago=1)

    whole = await store.lookup(since=day(5), speaker="U1")
    # Each exchange is three rows: the message, a tool call and the reply.
    monkeypatch.setattr("daedalus.memory.techne._LOOKUP_LOG_ROWS", 3)
    cut = await store.lookup(since=day(5), speaker="U1")

    assert cut["partial"] is True
    assert [row["conversation"] for row in cut["said"]] == ["c2", "c2"]
    assert whole["partial"] is False and len(whole["said"]) == 4


async def test_the_asker_s_conversations_are_opened_before_other_people_s(store, monkeypatch):
    monkeypatch.setattr("daedalus.memory.techne._LOOKUP_SESSIONS", 2)
    await talk(store, "c-mine", "my question about the queue", "my answer", ago=1)
    for i in range(5):
        await talk(store, f"c-other-{i}", "their question", "their answer", speaker="U2")

    found = await store.lookup(since=day(1), speaker="U1")
    monkeypatch.setattr("daedalus.memory.techne._LOOKUP_SESSIONS", 1)
    await talk(store, "c-mine-too", "my other question", "my other answer")
    short = await store.lookup(since=day(1), speaker="U1")

    assert [row["conversation"] for row in found["said"]] == ["c-mine", "c-mine"]
    # Other people's conversations left unopened are not something U1 is owed.
    assert found["partial"] is False
    # One of U1's own left unopened is.
    assert [row["conversation"] for row in short["said"]] == ["c-mine", "c-mine"]
    assert short["partial"] is True


async def test_an_empty_store_finds_nothing(store):
    assert await store.lookup("anything", since=day(1), speaker="U1") == {
        "kept": [],
        "said": [],
        "partial": False,
    }

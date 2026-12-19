"""TechneMemoryStore.remember (#316): a statement a person asked the agent to keep
is one row at techne's top confidence, checked for before it is written."""

import sqlite3

import pytest

pytest.importorskip("techne.api", reason="needs techne 0.19.1 or later")

from daedalus.memory.techne import TechneMemoryStore, session_id  # noqa: E402

FACT = "The deploy freeze starts on Thursday at 5pm."


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("TECHNE_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("standalone: true\n")
    from techne.core.database import init_db

    init_db(tmp_path / "techne.db").close()
    return TechneMemoryStore(home=tmp_path, use_vectors=False)


def _live(store):
    with sqlite3.connect(f"file:{store.db_path}?mode=ro", uri=True) as db:
        return db.execute(
            "select content, tags, confidence, source, origin_session from knowledge "
            "where superseded_by is null order by id"
        ).fetchall()


async def test_said_twice_is_one_row_and_a_new_conversation_recalls_it(store):
    first = await store.remember(FACT, speaker="U1", conversation="slack:C1:1.1", owner="sub")
    again = await store.remember(
        "the deploy  freeze starts on thursday at 5pm", speaker="U1", conversation="slack:C2:2.2"
    )

    assert (first["outcome"], again["outcome"]) == ("saved", "confirmed")
    assert again["id"] == first["id"]
    assert _live(store) == [
        (FACT, "speaker:U1", "high", "person", session_id("slack:C1:1.1", "sub"))
    ]
    assert await store.recall("when does the deploy freeze start") == [FACT]


async def test_a_second_person_saying_it_is_still_one_live_row_naming_both(store):
    await store.remember(FACT, speaker="U1", conversation="c1")

    again = await store.remember(FACT, speaker="U2", conversation="c2")

    assert again["outcome"] == "confirmed"
    assert _live(store) == [
        (FACT, "speaker:U1,speaker:U2", "high", "person", session_id("c2"))
    ]


async def test_a_statement_kept_lower_is_raised_not_doubled(store):
    from techne.core import knowledge

    knowledge.store(store.db_path, FACT, confidence="low", source="colleague:y")

    told = await store.remember(FACT, speaker="U1", conversation="c1")

    assert told["outcome"] == "raised"
    assert _live(store) == [(FACT, "speaker:U1", "high", "person", session_id("c1"))]

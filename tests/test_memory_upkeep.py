"""TechneMemoryStore for memory upkeep (#315): lines a restart left unread are
found, a secret that was taken out is not learned back, and one pass closes
quiet conversations, merges rows that say the same words, re-confirms rows
that were found and settles old retire proposals. Made-up text only."""

import json
import sqlite3

import pytest

pytest.importorskip("techne.api", reason="needs techne 0.19.1 or later")

from daedalus.memory import filter as memory_filter  # noqa: E402
from daedalus.memory.techne import TechneMemoryStore, session_id  # noqa: E402
from tests.fakes import ScriptedLLM  # noqa: E402

FACT = "U1 said on 2026-03-02 that the deploy freeze starts on Thursday at 5pm."
TURN = [
    {"kind": "person", "text": "the freeze starts Thursday at 5pm", "speaker": "U1"},
    {"kind": "tool", "tool": "search", "text": "{}"},
    {"kind": "reply", "text": "Noted."},
]
NOTHING_DONE = {
    "closed": 0, "merged": 0, "reaffirmed": 0, "settled": 0, "vectors": 0, "failed": [],
}


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("TECHNE_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("standalone: true\n")
    from techne.core.database import init_db

    init_db(tmp_path / "techne.db").close()
    return TechneMemoryStore(home=tmp_path, use_vectors=False)


def _sql(store, statement, *values):
    with sqlite3.connect(store.db_path) as db:
        return db.execute(statement, values).fetchall()


def _older(store, by: str) -> None:
    """Everything in the store happened `by` earlier ("-10 minutes")."""
    _sql(store, "UPDATE observations SET timestamp = datetime(timestamp, ?)", by)
    _sql(store, "UPDATE sessions SET ended_at = datetime(ended_at, ?)", by)
    _sql(store, "UPDATE knowledge SET created_at = datetime(created_at, ?)", by)
    _sql(store, "UPDATE knowledge_candidates SET created_at = datetime(created_at, ?)", by)


def _held(store, word: str) -> list:
    """Every place in the store's file that still has `word` in it."""
    held = []
    with sqlite3.connect(f"file:{store.db_path}?mode=ro", uri=True) as db:
        for (table,) in db.execute("select name from sqlite_master where type = 'table'"):
            for column in [row[1] for row in db.execute(f'pragma table_info("{table}")')]:
                held += db.execute(
                    f'select 1 from "{table}" where cast("{column}" as text) like ?',
                    (f"%{word}%",),
                ).fetchall()
    return held


def _answer(*items: dict) -> str:
    plain = {"who": "U1", "own": False, "people": [], "same_as": None}
    return json.dumps([{**plain, **item} for item in items])


async def test_lines_a_restart_left_unread_are_found_and_read_once(store):
    await store.record_turn("c1", TURN, owner="sub")
    # A colleague's ask has no person behind it: the filter never reads it.
    asked = [{"kind": "person", "text": "who owns the rota?", "speaker": "agent:ledger"}]
    await store.record_turn("c2", [*asked, {"kind": "reply", "text": "Lee."}])
    young = await store.unread()
    _older(store, "-10 minutes")
    # The process the lines were recorded in is gone; this one finds them.
    after = TechneMemoryStore(home=store.home, use_vectors=False)

    found = await after.unread()
    waited_for = await after.unread(skip=[("c1", "sub")])
    llm = ScriptedLLM(_answer({"fact": FACT, "weight": "medium"}))
    read = await memory_filter.read_conversation(
        after, llm, found[0]["conversation"], agent="pilot"
    )

    assert young == [] and waited_for == []
    assert [(row["conversation"], row["lines"]) for row in found] == [
        (session_id("c1", "sub"), 1)
    ]
    assert read["outcomes"] == ["saved"]
    kept = _sql(store, "select content, origin_session from knowledge")
    assert kept == [(FACT, session_id("c1", "sub"))]
    assert await after.unread() == []


async def test_a_secret_that_was_taken_out_is_not_learned_back(store):
    # A code phrase in plain words: no pattern sees it at the write.
    words = "The code phrase for the side gate is two blue herons."
    said = "remember that the code phrase for the side gate is two blue herons"
    saved = await store.remember(words, speaker="U1", conversation="c1", owner="sub")
    turn = [
        {"kind": "person", "text": said, "speaker": "U1"},
        {"kind": "tool", "tool": "memory.remember", "text": 'arguments: {"fact": "' + said + '"}'},
        {"kind": "reply", "text": "Kept: the side gate code phrase is two blue herons."},
    ]
    await store.record_turn("c1", turn, owner="sub")
    new = await store.unfiltered("c1", owner="sub")
    # The filter took the row out and the process stopped before it marked
    # the lines as read.
    await store.retire(saved["id"], conversation="c1", owner="sub", through=new["through"])
    _older(store, "-7 hours")

    found = await store.unread()
    llm = ScriptedLLM()
    read = await memory_filter.read_conversation(
        store, llm, found[0]["conversation"], agent="pilot"
    )
    done = await store.maintain()
    again = await store.remember(words, speaker="U2", conversation="c2")
    said_again = await store.remember("the code phrase for the side gate is TWO blue herons")
    by_filter = await store.keep(words, weight="high", speaker="U1", conversation="c1")
    other = await store.remember("Lee owns the rota.", speaker="U1")

    # The blanked lines cost no question, and the closing pass read them blanked.
    assert (read["lines"], read["asked"], llm.calls) == (2, False, [])
    assert done == {**NOTHING_DONE, "closed": 1}
    assert await store.unread() == []
    refused = {"id": None, "outcome": "refused"}
    assert (again, said_again, by_filter) == (refused, refused, refused)
    assert other["outcome"] == "saved"
    assert _held(store, "herons") == []


async def test_a_quiet_conversation_gets_its_closing_pass_with_nobody_ending_it(store):
    await store.record_turn("c1", TURN, owner="sub")
    open_still = await store.maintain()
    _older(store, "-7 hours")

    closed = await store.maintain()
    ended = _sql(store, "select ended_at from sessions")
    again = await store.maintain()
    # Someone speaks in it the next day: it is recorded as before, and closed
    # again once it has gone quiet.
    await store.record_turn(
        "c1", [{"kind": "person", "text": "and Friday?", "speaker": "U2"}], owner="sub"
    )
    back = await store.conversation("c1", owner="sub")
    _older(store, "-7 hours")
    later = await store.maintain()

    assert open_still == NOTHING_DONE
    assert closed == {**NOTHING_DONE, "closed": 1}
    assert ended[0][0] is not None
    assert again == NOTHING_DONE
    assert [line["text"] for line in back["history"]] == [
        "the freeze starts Thursday at 5pm",
        "Noted.",
        "and Friday?",
    ]
    assert later == {**NOTHING_DONE, "closed": 1}


async def test_rows_that_say_the_same_words_become_one_and_none_is_deleted(store):
    from techne.core import knowledge

    # Two writes of one statement that missed each other, as when the lookup
    # before a write fails.
    origin = {"origin_source": "person", "origin_session": session_id("c1", "sub")}
    knowledge.store(
        store.db_path, "Lee owns the rota.", type="fact", tags="speaker:U1",
        confidence="low", source="conversation",
    )  # fmt: skip
    knowledge.store(
        store.db_path, "lee owns the  rota", type="fact", tags="speaker:U2",
        confidence="high", source="person", provenance=origin,
    )  # fmt: skip
    await store.keep(FACT, weight="medium", speaker="U1")
    too_new = await store.maintain()
    _older(store, "-2 days")

    done = await store.maintain()
    again = await store.maintain()

    assert too_new == NOTHING_DONE
    assert done == {**NOTHING_DONE, "merged": 1}
    assert again == NOTHING_DONE
    live = _sql(
        store,
        "select content, tags, confidence, source, origin_source, origin_session "
        "from knowledge where superseded_by is null order by id",
    )
    assert live == [
        (FACT, "speaker:U1", "medium", "conversation", None, None),
        (
            "Lee owns the rota.",
            "speaker:U1,speaker:U2",
            "high",
            "person",
            # Not as the remember tool's: the filter does not settle it again.
            "conversation",
            session_id("c1", "sub"),
        ),
    ]
    assert _sql(store, "select count(*) from knowledge") == [(4,)]
    assert await store.known_to(["U1"], conversation="c1", owner="sub", since="") == [
        {"id": row[0], "content": row[1]}
        for row in _sql(
            store, "select id, content from knowledge where superseded_by is null order by id desc"
        )
    ]


async def test_a_row_that_was_found_is_confirmed_again_so_it_does_not_fade(store):
    used = await store.keep(FACT, weight="medium", speaker="U1")
    unused = await store.keep("U1 said that Lee owns the rota.", weight="medium", speaker="U1")
    _sql(store, "UPDATE knowledge SET last_confirmed_at = '2026-01-01 00:00:00'")

    found = await store.recall("deploy freeze Thursday")
    looked = await store.lookup("deploy freeze", speaker="U1")
    done = await store.maintain()
    again = await store.maintain()

    assert found == [FACT] and [row["content"] for row in looked["kept"]] == [FACT]
    assert done == {**NOTHING_DONE, "reaffirmed": 1}
    assert again == NOTHING_DONE
    confirmed = dict(_sql(store, "select id, last_confirmed_at from knowledge"))
    assert confirmed[used["id"]] > "2026-12"
    assert confirmed[unused["id"]] == "2026-01-01 00:00:00"


def _propose_retiring(store, older: int, newer: int) -> None:
    """techne's conflict check, answered that the newer row replaces the older:
    a retire proposal is left pending, as it is with nobody to review it."""
    from techne.core.conflict import conflict_check_emit, conflict_check_ingest

    _sql(store, "UPDATE knowledge SET event_at = '2026-01-01T00:00:00' WHERE id = ?", older)
    _sql(store, "UPDATE knowledge SET event_at = '2026-06-01T00:00:00' WHERE id = ?", newer)
    cfg = store._config()
    for item in conflict_check_emit(cfg):
        pair = {item["focus_id"], *item["comparison_ids"]}
        if pair != {older, newer}:
            continue
        survivor = item["comparison_ids"][0]
        verdict = [{"id": survivor, "verdict": "SUPERSEDE", "content": "x", "reason": "newer"}]
        conflict_check_ingest(
            cfg, item["focus_id"], item["comparison_ids"], item["check_hash"], json.dumps(verdict)
        )


async def test_an_old_retire_proposal_is_settled_for_a_person_s_newer_statement(store):
    from techne.core import knowledge

    was = await store.keep("U1 said the office is in Building A.", weight="medium", speaker="U1")
    now = await store.remember("The office is in Building C.", speaker="U1")
    # A row an operator taught is never retired by the pass.
    taught = knowledge.store(
        store.db_path, "The standup is at 9am.", tags="standup", source="intake:chat-1"
    )
    moved = knowledge.store(
        store.db_path, "The standup is at 10am.", tags="standup", confidence="high", source="person"
    )
    _propose_retiring(store, was["id"], now["id"])
    _propose_retiring(store, taught, moved)
    pending = _sql(store, "select target_ids, status from knowledge_candidates order by id")
    too_new = await store.maintain()
    _older(store, "-2 days")

    done = await store.maintain()
    again = await store.maintain()

    assert [(json.loads(row[0]), row[1]) for row in pending] == [
        ([was["id"], now["id"]], "pending"),
        ([taught, moved], "pending"),
    ]
    assert too_new == NOTHING_DONE
    assert done == {**NOTHING_DONE, "settled": 1}
    assert again == NOTHING_DONE
    behind = dict(_sql(store, "select id, superseded_by from knowledge"))
    assert behind == {was["id"]: now["id"], now["id"]: None, taught: None, moved: None}
    decided = _sql(store, "select status, decided_by from knowledge_candidates order by id")
    assert decided == [("promoted", "daedalus-upkeep"), ("pending", None)]

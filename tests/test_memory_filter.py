"""TechneMemoryStore for the memory filter (#316): what it kept is one row at
the weight it was given, a thing said again goes one step up and never makes a
second row, and the store says how far each conversation was read."""

import sqlite3

import pytest

pytest.importorskip("techne.api", reason="needs techne 0.19.1 or later")

from daedalus.memory.techne import TechneMemoryStore, session_id  # noqa: E402

FACT = "U1 said on 2026-03-02 that the deploy freeze starts on Thursday at 5pm."
TURN = [
    {"kind": "person", "text": "the freeze starts Thursday at 5pm", "speaker": "U1"},
    {"kind": "tool", "tool": "search", "text": "{}"},
    {"kind": "reply", "text": "Noted."},
]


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


async def test_a_kept_statement_is_one_row_at_its_weight_naming_who_said_it(store):
    kept = await store.keep(FACT, weight="medium", speaker="U1", conversation="c1", owner="sub")

    assert kept["outcome"] == "saved"
    assert _live(store) == [(FACT, "speaker:U1", "medium", "conversation", session_id("c1", "sub"))]


async def test_said_again_it_goes_one_step_up_and_stays_one_row(store):
    first = await store.keep(FACT, weight="low", speaker="U1", conversation="c1")

    again = await store.keep(
        "x", weight="low", speaker="U1", conversation="c2", same_as=first["id"]
    )
    third = await store.keep(FACT, weight="low", speaker="U2", conversation="c3")
    fourth = await store.keep(FACT, weight="low", speaker="U2", conversation="c4")

    assert [k["outcome"] for k in (again, third, fourth)] == ["raised", "raised", "confirmed"]
    assert _live(store) == [
        (FACT, "speaker:U1,speaker:U2", "high", "conversation", session_id("c3"))
    ]


async def test_the_agents_own_conclusion_is_marked_as_its_own(store):
    own = "I concluded on 2026-03-02 that the config push caused the errors."

    await store.keep(own, weight="medium", own=True, people=["U1", "U2"], conversation="c1")

    assert _live(store) == [(own, "own,from:U1,from:U2", "medium", "agent", session_id("c1"))]


async def test_a_statement_that_reads_as_a_credential_is_not_kept(store):
    token = "ghp_" + "a1B2" * 9
    kept = await store.keep(f"U1 said the deploy token is {token}", weight="high", speaker="U1")

    assert kept == {"id": None, "outcome": "refused"}
    assert _live(store) == []


async def test_a_secret_said_in_a_sentence_never_reaches_the_store(store):
    said = "the password for the label printer is Tr0ub4dor&3xyz, remember it"
    # The tool call the model made is recorded too, its arguments as JSON.
    called = 'arguments: {"fact": "the stockroom door passcode is 4821"}\nresult (ok): Kept.'
    turn = [
        {"kind": "person", "text": said, "speaker": "U1"},
        {"kind": "tool", "tool": "memory.remember", "text": called},
        {"kind": "reply", "text": "Ok."},
    ]

    await store.record_turn("c1", turn)
    saved = await store.remember("The label printer password is Tr0ub4dor&3xyz.", speaker="U1")
    kept = await store.keep(
        "U1 said the label printer password is Tr0ub4dor&3xyz.", weight="high", speaker="U1"
    )
    plain = await store.remember("Lee owns the rota.", speaker="U1")

    assert (saved["outcome"], saved["redacted"]) == ("saved", True)
    assert kept == {"id": None, "outcome": "refused"}
    assert "redacted" not in plain
    assert _live(store)[0][0] == "The label printer password is <redacted:lowered-credential>"
    files = store.db_path.parent.glob("techne.db*")
    held = [path.read_bytes() for path in files]
    assert not [1 for text in held if b"Tr0ub4dor" in text or b"passcode is 4821" in text]


async def test_a_just_saved_row_is_taken_out_with_its_earlier_revisions(store):
    # Plain words, so no pattern sees it: this is the row only a reader can tell.
    secret = "The vault passphrase is open sesame."
    await store.keep(secret, weight="low", speaker="U2", conversation="c0")
    raised = await store.remember(secret, speaker="U1", conversation="c1", owner="sub")
    other = await store.remember("Lee owns the rota.", speaker="U1", conversation="c1", owner="sub")
    kept = await store.keep(FACT, weight="medium", speaker="U1", conversation="c1", owner="sub")

    elsewhere = await store.retire(raised["id"], conversation="c2", owner="sub")
    not_the_tools = await store.retire(kept["id"], conversation="c1", owner="sub")
    gone = await store.retire(raised["id"], conversation="c1", owner="sub")
    twice = await store.retire(raised["id"], conversation="c1", owner="sub")

    assert raised["outcome"] == "raised"
    assert [r["outcome"] for r in (elsewhere, not_the_tools, gone, twice)] == [
        "refused",
        "refused",
        "retired",
        "refused",
    ]
    with sqlite3.connect(f"file:{store.db_path}?mode=ro", uri=True) as db:
        left = [row[0] for row in db.execute("select content from knowledge order by id")]
    assert left == ["Lee owns the rota.", FACT]
    assert other["id"] and await store.recall("vault passphrase") == []


async def test_the_lines_a_secret_row_was_saved_in_are_blanked_in_the_record(store):
    # A code phrase in plain words: no pattern sees it at the write.
    said = "remember that the code phrase for the side gate is two blue herons"
    await store.record_turn("c1", TURN, owner="sub")
    earlier = await store.unfiltered("c1", owner="sub")
    await store.filtered("c1", earlier["through"], owner="sub", kept=1)
    saved = await store.remember(
        "The code phrase for the side gate is two blue herons.",
        speaker="U1",
        conversation="c1",
        owner="sub",
    )
    turn = [
        {"kind": "person", "text": said, "speaker": "U1"},
        {"kind": "tool", "tool": "memory.remember", "text": 'arguments: {"fact": "' + said + '"}'},
        {"kind": "reply", "text": "Kept: the side gate code phrase is two blue herons."},
    ]
    await store.record_turn("c1", turn, owner="sub")
    new = await store.unfiltered("c1", owner="sub")

    gone = await store.retire(saved["id"], conversation="c1", owner="sub", through=new["through"])

    assert (gone["outcome"], gone["lines"]) == ("retired", 3)
    back = await store.conversation("c1", owner="sub")
    assert [(line["role"], line["text"]) for line in back["history"]] == [
        ("user", "the freeze starts Thursday at 5pm"),
        ("agent", "Noted."),
        ("user", "<redacted:lowered-credential>"),
        ("agent", "<redacted:lowered-credential>"),
    ]
    assert back["history"][2]["sender"] == "U1"
    found = await store.lookup("side gate code phrase", speaker="U1", owner="sub")
    assert "herons" not in str(found)
    # Nowhere a reader looks: the lines, the threads and the summary techne
    # made of them, and their search indexes.
    with sqlite3.connect(f"file:{store.db_path}?mode=ro", uri=True) as db:
        held = []
        for (table,) in db.execute("select name from sqlite_master where type = 'table'"):
            for column in [row[1] for row in db.execute(f'pragma table_info("{table}")')]:
                held += db.execute(
                    f'select 1 from "{table}" where cast("{column}" as text) like ?',
                    ("%herons%",),
                ).fetchall()
    assert held == []


async def test_a_row_the_tool_just_saved_takes_the_weight_the_filter_gives_it(store):
    # The order a live turn has: the tool saves while the turn runs, and the
    # turn's lines are recorded when it ends.
    older = await store.keep(FACT, weight="high", speaker="U1")
    elsewhere = await store.remember("Lee owns the rota.", speaker="U1", conversation="c2")
    saved = await store.remember(
        "The freeze starts Thursday at 5pm.", speaker="U1", conversation="c1", owner="sub"
    )
    await store.record_turn("c1", TURN, owner="sub")

    new = await store.unfiltered("c1", owner="sub")
    known = await store.known_to(["U1"], conversation="c1", owner="sub", since=new["since"])
    settled = await store.keep(
        "x",
        weight="medium",
        speaker="U1",
        conversation="c1",
        owner="sub",
        same_as=saved["id"],
        settle=True,
    )
    again = await store.known_to(["U1"], conversation="c1", owner="sub", since=new["since"])

    assert new["since"] == ""
    assert known[0] == {
        "id": saved["id"],
        "content": "The freeze starts Thursday at 5pm.",
        "new": True,
    }
    assert [row["id"] for row in known if row.get("new")] == [saved["id"]]
    assert {older["id"], elsewhere["id"]} <= {row["id"] for row in known}
    assert settled["outcome"] == "lowered"
    assert not [row for row in again if row.get("new")]
    assert ("The freeze starts Thursday at 5pm.", "speaker:U1", "medium") in [
        row[:3] for row in _live(store)
    ]


async def test_only_a_row_saved_since_the_last_line_read_is_settled(store):
    before = await store.remember("Lee owns the rota.", speaker="U1", conversation="c1")
    await store.record_turn("c1", TURN)
    read = await store.unfiltered("c1")
    await store.filtered("c1", read["through"], kept=0)
    # techne's clock counts whole seconds: the first turn is a minute old by
    # the time the second one runs.
    conn = sqlite3.connect(store.db_path)
    conn.execute("UPDATE observations SET timestamp = datetime(timestamp, '-1 minute')")
    conn.execute("UPDATE knowledge SET created_at = datetime(created_at, '-1 minute')")
    conn.commit()
    conn.close()
    after = await store.remember("Friday is a half day.", speaker="U1", conversation="c1")
    await store.record_turn("c1", [{"kind": "person", "text": "and Friday?", "speaker": "U1"}])

    new = await store.unfiltered("c1")
    known = await store.known_to(["U1"], conversation="c1", since=new["since"])

    assert new["since"] < read["lines"][-1]["when"]
    assert before["id"] in {row["id"] for row in known}
    assert [row["id"] for row in known if row.get("new")] == [after["id"]]


async def test_the_store_says_how_far_a_conversation_was_read(store):
    await store.record_turn("c1", TURN, owner="sub")

    new = await store.unfiltered("c1", owner="sub")
    await store.filtered("c1", new["through"], owner="sub", kept=1)
    nothing = await store.unfiltered("c1", owner="sub")
    await store.record_turn("c1", [{"kind": "person", "text": "and Friday?", "speaker": "U2"}])
    await store.record_turn(
        "c1", [{"kind": "person", "text": "and Friday?", "speaker": "U2"}], owner="sub"
    )
    grown = await store.unfiltered("c1", owner="sub")

    assert [(line["role"], line["who"], line["text"]) for line in new["lines"]] == [
        ("user", "U1", "the freeze starts Thursday at 5pm"),
        ("agent", None, "Noted."),
    ]
    assert (nothing["lines"], nothing["through"]) == ([], None)
    assert [(line["who"], line["text"]) for line in grown["lines"]] == [("U2", "and Friday?")]

"""`memory.trusted`: the people whose words can be kept at the top weight.

Without the list anyone's can, as before. With it, what somebody else says is
still kept and still tied to them, at the middle weight at most."""

import sqlite3

import pytest

pytest.importorskip("techne.api", reason="needs techne 0.19.1 or later")

from daedalus.memory.techne import TechneMemoryStore  # noqa: E402
from daedalus.memory.turns import PERSON, TRUSTED_ROW, on_list, trusted_ids, turn_rows  # noqa: E402
from daedalus.task import Message, Task, label_email  # noqa: E402

FACT = "The deploy freeze starts on Thursday at 5pm."


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("TECHNE_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("standalone: true\n")
    from techne.core.database import init_db

    init_db(tmp_path / "techne.db").close()
    return TechneMemoryStore(home=tmp_path, use_vectors=False)


def _weights(store):
    with sqlite3.connect(f"file:{store.db_path}?mode=ro", uri=True) as db:
        return [
            row[0]
            for row in db.execute(
                "select confidence from knowledge where superseded_by is null order by id"
            )
        ]


def test_a_person_is_on_the_list_by_id_or_by_the_email_in_their_label():
    assert label_email("Ada Lovelace <Ada@Example.com>") == "Ada@Example.com"
    assert label_email("Ada Lovelace") is None and label_email(None) is None

    assert trusted_ids(None) is None
    listed = trusted_ids(["Ada@Example.com ", "U1"])
    assert on_list(listed, "U1") and on_list(listed, "U9", "ada@example.com")
    assert not on_list(listed, "U9", None) and not on_list(trusted_ids([]), "U1")
    assert on_list(None, "U9")


def test_a_listed_persons_row_is_marked_in_the_record_and_nobody_elses_is():
    def rows(sender, label, listed):
        task = Task(
            context_id="c1",
            history=[
                Message(role="user", text="hello", sender=sender, sender_label=label),
                Message(role="agent", text="hi"),
            ],
        )
        return [
            (row["kind"], row.get("tool"), row["text"])
            for row in turn_rows(task, trusted=trusted_ids(listed))
            if row["kind"] == PERSON or row.get("tool") == TRUSTED_ROW
        ]

    marked = [("tool", TRUSTED_ROW, "U1"), (PERSON, None, "hello")]
    assert rows("U1", "Ada <ada@example.com>", ["ada@example.com"]) == marked
    assert rows("U1", None, ["U1"]) == marked
    assert rows("U2", "Bo <bo@example.com>", ["ada@example.com"]) == [(PERSON, None, "hello")]
    assert rows("U1", "Ada <ada@example.com>", None) == [(PERSON, None, "hello")]


async def test_what_somebody_off_the_list_asks_to_keep_stays_at_the_middle_weight(store):
    first = await store.remember(FACT, speaker="U2", conversation="c1", top=False)
    again = await store.remember(FACT, speaker="U2", conversation="c2", top=False)
    other = await store.remember(FACT, speaker="U3", conversation="c3", top=False)

    outcomes = (first["outcome"], again["outcome"], other["outcome"])
    assert outcomes == ("saved", "confirmed", "confirmed")
    assert _weights(store) == ["medium"]
    assert (await store.reading("lunch", speaker="U9"))["always"] == []

    # Somebody on the list saying the same thing is what raises it, and it then stays there.
    assert (await store.remember(FACT, speaker="U1", conversation="c4"))["outcome"] == "raised"
    after = await store.remember(FACT, speaker="U2", conversation="c5", top=False)
    assert after["outcome"] == "confirmed"
    assert _weights(store) == ["high"]


async def test_the_filter_keeps_it_at_the_middle_weight_however_often_it_is_said(store):
    await store.keep(FACT, weight="high", speaker="U2", conversation="c1", top=False)
    assert _weights(store) == ["medium"]
    for number in range(3):
        said = {"speaker": f"U{number + 3}", "conversation": f"c{number + 2}"}
        await store.keep(FACT, weight="medium", top=False, **said)
    assert _weights(store) == ["medium"]

    await store.keep(FACT, weight="medium", speaker="U1", conversation="c9")
    assert _weights(store) == ["high"]


async def test_the_record_says_who_was_on_the_list_and_the_filter_reads_it_back(store):
    def said(who, text, listed):
        mark = [{"kind": "tool", "tool": TRUSTED_ROW, "text": who}] if listed else []
        line = {"kind": "person", "text": text, "speaker": who}
        return [*mark, line, {"kind": "reply", "text": "ok"}]

    # An email is an id too (the room's chat), and comes back as it was written.
    await store.record_turn("c1", said("ada@example.com", "the freeze starts Thursday", True))
    await store.record_turn("c1", said("bo@example.com", "lunch is at noon", False))
    await store.record_turn("c1", said("U1", "and it ends Monday", True))

    new = await store.unfiltered("c1")

    assert new["trusted"] == ["U1", "ada@example.com"]
    assert [line["who"] for line in new["lines"] if line["role"] == "user"] == [
        "ada@example.com",
        "bo@example.com",
        "U1",
    ]
    # The mark is part of the conversation, not of one read of it.
    await store.filtered("c1", new["through"])
    await store.record_turn("c1", said("bo@example.com", "one more thing", False))
    assert (await store.unfiltered("c1"))["trusted"] == ["U1", "ada@example.com"]

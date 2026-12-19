"""TechneMemoryStore.reading (#315): what a turn reads from a real store when the
bundle says `memory.weighted: true`."""

import pytest

pytest.importorskip("techne.api", reason="needs techne 0.19.1 or later")

from techne.core import knowledge  # noqa: E402

from daedalus.memory.techne import TechneMemoryStore  # noqa: E402


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("TECHNE_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("standalone: true\n")
    from techne.core.database import init_db

    init_db(tmp_path / "techne.db").close()
    return TechneMemoryStore(home=tmp_path, use_vectors=False)


def _contents(rows):
    return [row["content"] for row in rows]


async def test_a_remembered_fact_is_read_without_a_search_finding_it(store):
    await store.remember("The freeze starts Thursday at 5pm.", speaker="U1", conversation="c1")

    got = await store.reading("an unrelated question about lunch", speaker="U2")

    assert got["always"] == [
        {"id": 1, "content": "The freeze starts Thursday at 5pm.", "speakers": ["U1"], "own": False}
    ]
    assert got["person"] == [] and got["hits"] == []


async def test_small_talk_is_read_by_the_person_who_said_it_and_nobody_else(store):
    def keep(content, **kwargs):
        return knowledge.store(store.db_path, content, type="fact", **kwargs)

    keep("Is training for a race by the lake.", confidence="low", tags="speaker:U1")
    keep("Grows tomatoes by the lake.", confidence="low", tags="speaker:U12")
    keep("The lake dashboard shows queue depth.", confidence="medium", tags="speaker:U12")
    keep("A colleague said the lake cluster is old.", confidence="low", source="colleague:y")

    one = await store.reading("what about the lake?", speaker="U1")
    other = await store.reading("what about the lake?", speaker="U3")

    # `speaker:U1` is a whole tag: U12's rows are not U1's.
    assert _contents(one["person"]) == ["Is training for a race by the lake."]
    # What U1 was told is not repeated as a search hit; U12's small talk is not shown.
    assert sorted(_contents(one["hits"])) == [
        "A colleague said the lake cluster is old.",
        "The lake dashboard shows queue depth.",
    ]
    assert other["person"] == []
    assert sorted(_contents(other["hits"])) == sorted(_contents(one["hits"]))


async def test_what_is_always_read_stays_inside_its_budget_as_the_store_grows(store):
    for i in range(120):
        await store.remember(f"Made-up kept fact number {i} about service {i}.", speaker="U1")

    got = await store.reading("", speaker="U1", always_chars=1000)

    assert 0 < len(got["always"]) < 30
    assert sum(len(row["content"]) for row in got["always"]) <= 1000
    # Every row of U1's is at top confidence here, so those not read every turn
    # are still theirs to be reminded of.
    assert len(got["person"]) == 20
    assert not {row["id"] for row in got["always"]} & {row["id"] for row in got["person"]}

"""TechneMemoryStore through techne.api (#228): recall reaches installed recall
sources and keeps where each hit came from; a task's tagged facts are published once
at task end."""

import json
import threading

import pytest

pytest.importorskip("techne.api", reason="needs techne 0.19.1 or later")

import techne.core.recall_sources as rs  # noqa: E402
from techne.core.archivist import ARCHIVIST_PUBLISH_TARGET, PublishPayload  # noqa: E402
from techne.sync.sinks import DeliveryResult, OutboxSink, use_registry  # noqa: E402

from daedalus.agent import Agent  # noqa: E402
from daedalus.bundle import Bundle  # noqa: E402
from daedalus.memory.techne import TechneMemoryStore  # noqa: E402
from daedalus.task import Task, TaskState  # noqa: E402
from tests.fakes import FakeTools, ScriptedLLM  # noqa: E402


class PoolSource:
    name = "liminal_archivist"
    escalation = False

    def search(self, topic, limit):
        return [{"content": f"pool fact about {topic}", "written_by": "agent-a"}]

    def health(self):
        return True


class PoolEntryPoint:
    name = "liminal_archivist"

    def load(self):
        return PoolSource


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A techne home with the pool source allowed and the publish lane on for `team`."""
    for attr in ("_LOADED", "_FAILED", "_IN_FLIGHT", "_TEAM", "_TEAM_ERROR"):
        monkeypatch.setattr(rs, attr, {})
    monkeypatch.setattr(rs, "_WARNED", set())
    monkeypatch.setenv("TECHNE_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "standalone: true\narchivist_publish_tags: [team]\n"
        "recall:\n  allowed_sources: [liminal_archivist]\n"
    )
    from techne.core.database import init_db

    init_db(tmp_path / "techne.db").close()
    return tmp_path


def _sink(delivered):
    def handler(payload):
        delivered.append(payload)
        return DeliveryResult(ok=True)

    return OutboxSink(name=ARCHIVIST_PUBLISH_TARGET, payload_schema=PublishPayload, handler=handler)


async def test_recall_hits_name_the_pool_and_the_local_store(home, monkeypatch):
    monkeypatch.setattr(rs, "entry_points", lambda group: [PoolEntryPoint()])
    store = TechneMemoryStore(home=home)
    await store.commit("the zephyr runbook lives in ops/zephyr")

    hits = await store.recall_hits("zephyr runbook")

    assert {"content": "pool fact about zephyr runbook", "source": "liminal_archivist"} in hits
    assert {"content": "the zephyr runbook lives in ops/zephyr", "source": "local"} in hits
    assert await store.recall("zephyr runbook") == [h["content"] for h in hits]


class DiarySource:
    """A recall source whose rows say when and where they were said (daffyne's shape)."""

    name = "diary"
    escalation = False

    def search(self, topic, limit):
        return [
            {
                "content": f"diary line about {topic}",
                "source_url": "file:///op/x.jsonl#L7",
                "ts": "2026-05-06 14:02:11",
                "source": "claude-code",
                "project": "x",
            }
        ]

    def health(self):
        return True


class DiaryEntryPoint:
    name = "diary"

    def load(self):
        return DiarySource


async def test_remote_hits_keep_a_row_s_date_and_anchor(home, monkeypatch):
    """#265: provenance survives to the agent; a row without it stays {content, source}."""
    monkeypatch.setattr(rs, "entry_points", lambda group: [PoolEntryPoint(), DiaryEntryPoint()])
    store = TechneMemoryStore(home=home, recall_sources=["diary"])

    hits = await store.recall_hits("zephyr")

    assert {
        "content": "diary line about zephyr",
        "source": "diary",
        "ts": "2026-05-06 14:02:11",
        "source_url": "file:///op/x.jsonl#L7",
    } in hits
    assert {"content": "pool fact about zephyr", "source": "liminal_archivist"} in hits


async def test_bundle_named_recall_sources_are_allowed_without_a_config_write(home, monkeypatch):
    """#265: the bundle's memory.recall_sources reaches techne's allowed_sources in memory.
    The home's config.yaml allows only the pool; the diary is admitted by the bundle, and
    the file on the volume is untouched."""
    monkeypatch.setattr(rs, "entry_points", lambda group: [PoolEntryPoint(), DiaryEntryPoint()])
    before = (home / "config.yaml").read_text()

    without = await TechneMemoryStore(home=home).recall_hits("zephyr")
    assert not any(h["source"] == "diary" for h in without)

    with_diary = await TechneMemoryStore(home=home, recall_sources=["diary"]).recall_hits("zephyr")
    assert any(h["source"] == "diary" for h in with_diary)
    assert any(h["source"] == "liminal_archivist" for h in with_diary)
    assert (home / "config.yaml").read_text() == before


async def test_an_agent_built_from_a_bundle_hands_its_recall_sources_to_the_store(
    home, monkeypatch
):
    """#265: agent.yaml's memory.recall_sources reaches the store the Agent builds itself,
    so the diary answers recall with no config.yaml change."""
    monkeypatch.setattr(rs, "entry_points", lambda group: [PoolEntryPoint(), DiaryEntryPoint()])
    b = home / "bundle"
    b.mkdir()
    (b / "agent.yaml").write_text(
        "name: x\nmodel:\n  id: m\ntools:\n  provider: none\n"
        f"memory:\n  personal: techne\n  home: {home}\n  recall_sources: [diary]\n"
    )
    (b / "agent-card.json").write_text("{}")
    (b / "persona.md").write_text("You are x.")

    agent = Agent(Bundle.load(b), llm=ScriptedLLM(), tools=FakeTools([]))

    assert isinstance(agent.memory, TechneMemoryStore)
    assert agent.memory.recall_sources == ["diary"]
    assert any(h["source"] == "diary" for h in await agent.memory.recall_hits("zephyr"))


async def test_recall_keeps_full_local_content_past_the_clip(home):
    store = TechneMemoryStore(home=home)
    procedure = "## Skill: long-procedure\n\nzephyr calibration steps.\n" + ("step\n" * 300)
    await store.commit(procedure, kind="procedure")
    assert procedure in await store.recall("zephyr calibration")


async def test_recall_leaves_out_archived_knowledge(home):
    import sqlite3

    store = TechneMemoryStore(home=home)
    await store.commit("the zephyr valve is torqued to 40 Nm")
    await store.commit("the zephyr valve was torqued to 35 Nm")
    with sqlite3.connect(home / "techne.db") as conn:
        conn.execute("UPDATE knowledge SET status = 'archived' WHERE content LIKE '%35 Nm'")

    hits = await store.recall_hits("zephyr valve torqued")

    assert {"content": "the zephyr valve is torqued to 40 Nm", "source": "local"} in hits
    assert not any("35 Nm" in h["content"] for h in hits)


async def test_recall_hits_honours_k(home):
    store = TechneMemoryStore(home=home)
    for n in range(14):
        await store.commit(f"zephyr fact number {n}")
    assert len(await store.recall_hits("zephyr fact", k=3)) == 3
    assert len(await store.recall_hits("zephyr fact", k=12)) == 12


async def test_observations_do_not_crowd_out_memories(home):
    from techne.core.state import record_observation

    store = TechneMemoryStore(home=home)
    cfg = store._config()
    for n in range(15):
        record_observation(cfg, "s1", f"zephyr calibration observation {n}")
    for n in range(3):
        await store.commit(f"zephyr calibration fact {n}")
    hits = await store.recall_hits("zephyr calibration", k=5)
    assert sorted(h["content"] for h in hits) == [f"zephyr calibration fact {n}" for n in range(3)]


async def test_only_rows_from_other_stores_come_from_techne_recall(home, monkeypatch):
    import techne.api

    store = TechneMemoryStore(home=home)
    await store.commit("an unrelated local note about quokkas")
    rows = [
        {"id": 1, "content": "the zephyr peer fact", "source_table": "knowledge", "store": "peer"},
        {"id": 7, "content": "zephyr observation", "source_table": "observation", "store": "local"},
        {"id": 8, "content": "zephyr thread", "source_table": "thread", "store": "local"},
        {"content": "zephyr library document"},
        {"content": "pool row", "recall_source": "liminal_archivist", "store": "local"},
    ]
    monkeypatch.setattr(techne.api, "recall", lambda *a, **k: rows)

    hits = await store.recall_hits("zephyr", k=5)

    # The federated row keeps its own content and names its store; local id 1 (the
    # quokka note) is never fetched in its place. Local rows from recall are dropped.
    assert hits == [
        {"content": "the zephyr peer fact", "source": "peer"},
        {"content": "pool row", "source": "liminal_archivist"},
    ]


async def test_pool_hits_survive_a_full_local_page(home, monkeypatch):
    monkeypatch.setattr(rs, "entry_points", lambda group: [PoolEntryPoint()])
    store = TechneMemoryStore(home=home)
    for n in range(12):
        await store.commit(f"zephyr fact number {n}")
    hits = await store.recall_hits("zephyr fact", k=20)
    assert {"content": "pool fact about zephyr fact", "source": "liminal_archivist"} in hits


async def test_publish_reads_config_off_the_event_loop(home, monkeypatch):
    store = TechneMemoryStore(home=home)
    threads = []
    real = store._config

    def spy():
        threads.append(threading.current_thread() is threading.main_thread())
        return real()

    monkeypatch.setattr(store, "_config", spy)
    with use_registry({ARCHIVIST_PUBLISH_TARGET: _sink([])}):
        await store.publish()
    assert threads == [False]


async def test_recall_degrades_to_nothing_when_techne_fails(home, monkeypatch):
    import techne.api

    def boom(*a, **k):
        raise RuntimeError("store is gone")

    monkeypatch.setattr(techne.api, "recall", boom)
    assert await TechneMemoryStore(home=home).recall_hits("anything") == []


async def test_publish_sends_only_team_tagged_facts(home):
    store = TechneMemoryStore(home=home)
    await store.commit("the lab fact is 42", tags="team")
    await store.commit("a private note", tags="mine")
    delivered = []

    with use_registry({ARCHIVIST_PUBLISH_TARGET: _sink(delivered)}):
        result = await store.publish()

    assert [p["content"] for p in delivered] == ["the lab fact is 42"]
    assert (result["enqueued"], result["synced"]) == (1, 1)


def _scripted_agent(home, monkeypatch, memory):
    monkeypatch.setenv("DAEDALUS_SCRIPTED_ENGINE", "1")
    (home / "bundle").mkdir()
    b = home / "bundle"
    (b / "agent.yaml").write_text("name: x\nmodel:\n  id: m\ntools:\n  provider: none\n")
    (b / "agent-card.json").write_text("{}")
    (b / "persona.md").write_text("You are x.")
    return Agent(
        Bundle.load(b), llm=ScriptedLLM(), memory=memory, tools=FakeTools([]), engine="scripted"
    )


async def test_a_task_publishes_its_tagged_fact_once_at_task_end(home, monkeypatch):
    events = []
    agent = _scripted_agent(home, monkeypatch, TechneMemoryStore(home=home))
    agent.on_event = events.append
    delivered = []

    with use_registry({ARCHIVIST_PUBLISH_TARGET: _sink(delivered)}):
        task = await agent.handle_task(Task.from_text("remember: the lab fact is 42 #team"))
        assert task.state is TaskState.COMPLETED
        assert task.agent_text() == "remembered: the lab fact is 42 [team]"
        assert [p["content"] for p in delivered] == ["the lab fact is 42"]
        assert [e for e in events if e["type"] == "memory_published"][0]["synced"] == 1
        # The next task has nothing new to send.
        await agent.handle_task(Task.from_text("recall: lab fact"))
    assert len(delivered) == 1


async def test_scripted_recall_reports_each_hits_source(home, monkeypatch):
    monkeypatch.setattr(rs, "entry_points", lambda group: [PoolEntryPoint()])
    agent = _scripted_agent(home, monkeypatch, TechneMemoryStore(home=home))
    task = await agent.handle_task(Task.from_text("recall: lab fact"))
    hits = json.loads(task.agent_text())
    assert {"content": "pool fact about lab fact", "source": "liminal_archivist"} in hits


async def test_a_failing_publish_never_fails_the_task(home, monkeypatch):
    class BrokenPublish(TechneMemoryStore):
        async def publish(self):
            raise RuntimeError("sink exploded")

    events = []
    agent = _scripted_agent(home, monkeypatch, BrokenPublish(home=home))
    agent.on_event = events.append
    task = await agent.handle_task(Task.from_text("remember: still fine"))
    assert task.state is TaskState.COMPLETED
    assert [e["error"] for e in events if e["type"] == "memory_published"] == ["sink exploded"]

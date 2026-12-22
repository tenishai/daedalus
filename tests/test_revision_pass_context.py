"""A background revision pass starts a fresh chain (issue 42).

asyncio.create_task copies the caller's contextvars, so a pass started inside
handle_task used to inherit that task's delegation depth and ask at depth+1.
These tests need no techne: run_revision_pass is stubbed.
"""

from __future__ import annotations

from daedalus.agent import Agent
from daedalus.events import current_context as event_context
from daedalus.tools.colleagues import current_context_id, current_delegation_depth
from tests.fakes import CannedMemory, ScriptedLLM


class _MemoryWithDb(CannedMemory):
    db_path = "/nonexistent/techne.db"


async def test_revision_pass_does_not_inherit_the_spawning_tasks_context(tmp_path, monkeypatch):
    spec = "name: x\nmodel:\n  id: m\nmemory:\n  revision: operator\n"
    (tmp_path / "agent.yaml").write_text(spec)
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("persona")
    agent = Agent.load(tmp_path, llm=ScriptedLLM(), memory=_MemoryWithDb())

    seen: dict = {}

    async def fake_pass(db_path, llm, **kwargs):
        seen["depth"] = current_delegation_depth.get()
        seen["context_id"] = current_context_id.get()
        seen["event_context"] = event_context.get()

    monkeypatch.setattr("daedalus.memory.revision.run_revision_pass", fake_pass)

    current_delegation_depth.set(7)
    current_context_id.set("ctx-parent")
    event_context.set("task-parent")
    task = agent._start_revision_pass()
    assert task is not None
    await task

    assert seen == {"depth": 0, "context_id": None, "event_context": None}
    # the caller's own context is untouched
    assert current_delegation_depth.get() == 7
    assert current_context_id.get() == "ctx-parent"

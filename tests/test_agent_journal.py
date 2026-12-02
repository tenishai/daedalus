"""Completed conversations land in the journal; failures and system tasks
do not; a journal error never fails the task."""

from daedalus.memory.journal import recent
from daedalus.memory.learnings import LEARNINGS_MARKER
from daedalus.memory.teach import SYSTEM_TASK_KEY
from daedalus.task import ImagePart, Task, TaskState
from tests.fakes import ScriptedLLM
from tests.test_agent import make_agent


class FakeMemory:
    """Just enough memory seam: a db_path for journal_path derivation and
    inert recall/commit."""

    def __init__(self, db_path):
        self.db_path = db_path

    async def recall(self, query, k=5):
        return []

    async def commit(self, content, kind="fact"):
        return None


async def test_completed_task_journals_conversation(tmp_path):
    agent = make_agent(
        llm=ScriptedLLM("hello there"), memory=FakeMemory(tmp_path / "techne.db")
    )
    task = Task.from_text("hi")

    result = await agent.handle_task(task)

    assert result.state is TaskState.COMPLETED
    rows = recent(tmp_path / "journal.db")
    assert len(rows) == 1
    assert rows[0]["history"][0]["text"] == "hi"
    assert any(m["role"] == "agent" for m in rows[0]["history"])


async def test_agent_without_memory_db_does_not_journal(tmp_path):
    agent = make_agent(llm=ScriptedLLM("hello"))  # NoMemory: no db_path
    task = Task.from_text("hi")

    result = await agent.handle_task(task)

    assert result.state is TaskState.COMPLETED
    assert not (tmp_path / "journal.db").exists()


async def test_journal_failure_never_fails_the_task(tmp_path, monkeypatch):
    agent = make_agent(
        llm=ScriptedLLM("hello"), memory=FakeMemory(tmp_path / "techne.db")
    )

    def boom(*args, **kwargs):
        raise OSError("disk full")

    import daedalus.memory.journal as journal_module

    monkeypatch.setattr(journal_module, "record", boom)
    result = await agent.handle_task(Task.from_text("hi"))

    assert result.state is TaskState.COMPLETED


async def test_system_task_never_journals(tmp_path):
    """handle_task dispatches a system-task-marked Task before the model
    path and returns directly from _dispatch_system_task -- it never
    reaches the post-completion journaling hook, no matter how the system
    task itself resolves. Here the learnings task is refused outright (no
    VERIFIED_SUB_KEY), but the invariant under test is the journal, not
    the refusal."""
    agent = make_agent(
        llm=ScriptedLLM("hello"), memory=FakeMemory(tmp_path / "techne.db")
    )
    task = Task.from_text("Summarize your conversations.")
    task.metadata[SYSTEM_TASK_KEY] = LEARNINGS_MARKER

    result = await agent.handle_task(task)

    assert result.state is TaskState.FAILED
    assert recent(tmp_path / "journal.db") == []
    assert not (tmp_path / "journal.db").exists()


async def test_journal_strips_image_bytes_and_leaves_a_marker(tmp_path):
    agent = make_agent(
        llm=ScriptedLLM("nice photo"), memory=FakeMemory(tmp_path / "techne.db")
    )
    task = Task.from_text("look at this")
    task.history[0].images = [ImagePart(data="QUFB" * 1000, media_type="image/png")]

    result = await agent.handle_task(task)

    assert result.state is TaskState.COMPLETED
    rows = recent(tmp_path / "journal.db")
    entry = rows[0]["history"][0]
    assert "images" not in entry
    assert "QUFB" not in str(rows[0]["history"])
    assert entry["text"] == "look at this [shared 1 image(s)]"


async def test_journal_keeps_the_sender_and_omits_it_when_unknown(tmp_path):
    agent = make_agent(llm=ScriptedLLM("ok"), memory=FakeMemory(tmp_path / "techne.db"))
    task = Task.from_text("hi")
    task.history[0].sender = "U0ALICE"

    await agent.handle_task(task)

    history = recent(tmp_path / "journal.db")[0]["history"]
    assert history[0] == {"role": "user", "text": "hi", "sender": "U0ALICE"}
    assert history[1].keys() == {"role", "text"}


async def test_journal_keeps_no_sender_label(tmp_path):
    """The label is for the model's prompt; the summarizer attributes by the id."""
    agent = make_agent(llm=ScriptedLLM("ok"), memory=FakeMemory(tmp_path / "techne.db"))
    task = Task.from_text("hi")
    task.history[0].sender = "U0ALICE"
    task.history[0].sender_label = "Alice Doe <alice@example.com>"

    await agent.handle_task(task)

    history = recent(tmp_path / "journal.db")[0]["history"]
    assert history[0] == {"role": "user", "text": "hi", "sender": "U0ALICE"}


async def test_two_subs_sharing_a_context_id_each_keep_their_row(tmp_path):
    """#212: under auth the task's verified sub owns its journal row, so another
    sub reusing the contextId adds a row instead of replacing it."""
    from daedalus.task import VERIFIED_SUB_KEY

    agent = make_agent(
        llm=ScriptedLLM("one", "two"), memory=FakeMemory(tmp_path / "techne.db")
    )
    for sub, text in (("alice", "alice asks"), ("bob", "bob overwrites")):
        task = Task.from_text(text, context_id="ctx-shared")
        task.metadata[VERIFIED_SUB_KEY] = sub
        await agent.handle_task(task)

    firsts = sorted(r["history"][0]["text"] for r in recent(tmp_path / "journal.db"))
    assert firsts == ["alice asks", "bob overwrites"]


async def test_a_followed_conversation_is_journaled_as_followed(tmp_path):
    """The Slack transport marks a thread it follows on the Task (#305); the
    journal keeps the mark with the conversation so a restart can follow it
    again. A task without the mark journals as not followed."""
    from daedalus.memory.journal import load
    from daedalus.task import FOLLOWED_KEY

    agent = make_agent(llm=ScriptedLLM("hello there"), memory=FakeMemory(tmp_path / "techne.db"))
    followed = Task.from_text("hi", context_id="slack:C1:10.0")
    followed.metadata[FOLLOWED_KEY] = True
    plain = Task.from_text("hi", context_id="slack:C1:20.0")

    await agent.handle_task(followed)
    await agent.handle_task(plain)

    assert load(tmp_path / "journal.db", "slack:C1:10.0")["followed"] is True
    assert load(tmp_path / "journal.db", "slack:C1:20.0")["followed"] is False

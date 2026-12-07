"""The memory filter (#316): what it asks, how its answer is read, when its
lane reads a conversation, and that the Agent wakes it after a recorded turn.

The store here is a fake with the four calls the lane uses, so these run
without techne. What a real store keeps is pinned in test_memory_filter.py.
"""

import asyncio
import json

import pytest

from daedalus.agent import Agent
from daedalus.bundle import Bundle
from daedalus.memory import filter as memory_filter
from daedalus.memory.filter import Lane, parse, question, says_nothing
from daedalus.protocols import LLMResponse, ToolCall
from daedalus.task import VERIFIED_SUB_KEY, Message, Task, TaskState
from tests.fakes import ScriptedLLM

LINES = [
    {"role": "user", "who": "U1", "when": "2026-03-02 14:05:09", "text": "the freeze is Thursday"},
    {"role": "agent", "who": None, "when": "2026-03-02 14:05:20", "text": "Noted."},
]
KEEP = {"fact": "U1 said on 2026-03-02 that the deploy freeze is on Thursday.", "weight": "medium"}


def answer(*items: dict) -> str:
    plain = {"who": "U1", "own": False, "people": [], "same_as": None}
    return json.dumps([{**plain, **item} for item in items])


class LinesStore:
    """A store with the lane's four calls over one list of lines."""

    def __init__(self, lines=None, known=None):
        self.lines = list(LINES if lines is None else lines)
        self.known = known or []
        self.read = 0
        self.kept: list[dict] = []
        self.marks: list[tuple] = []

    async def recall(self, query: str, limit: int = 5) -> list[str]:
        return []

    async def commit(self, content: str) -> None:
        return None

    async def record_turn(self, conversation, rows, *, owner=None) -> None:
        for row in rows:
            if row["kind"] != "tool":
                role = "user" if row["kind"] == "person" else "agent"
                self.lines.append(
                    {"role": role, "who": row.get("speaker"), "when": "", "text": row["text"]}
                )

    async def unfiltered(self, conversation, *, owner=None) -> dict:
        new = self.lines[self.read :]
        return {"lines": new, "through": len(self.lines) if new else None}

    async def known_to(self, speakers, *, conversation=None, owner=None, since=None):
        return self.known

    async def keep(self, fact, **how) -> dict:
        self.kept.append({"fact": fact, **how})
        return {"id": len(self.kept), "outcome": "saved"}

    async def filtered(self, conversation, through, *, owner=None, kept=0) -> None:
        self.read = through
        self.marks.append((conversation, through, owner, kept))


@pytest.mark.parametrize(
    "text", ["", "thanks!", "<@U9> ok cool, thank you", "Good morning team", "that's all, thanks"]
)
def test_a_greeting_or_thanks_says_nothing(text):
    assert says_nothing(text)


@pytest.mark.parametrize("text", ["the freeze is Thursday", "ok 5pm", "my dog hates the rain"])
def test_a_line_with_something_in_it_is_asked_about(text):
    assert not says_nothing(text)


def test_the_question_shows_who_spoke_when_and_what_memory_holds():
    known = [
        {"id": 4, "content": "The freeze is on Thursday."},
        {"id": 7, "content": "x", "new": True},
    ]

    asked = question(LINES, agent="pilot", known=known)[1]["content"]

    assert "[2026-03-02 14:05] U1: the freeze is Thursday" in asked
    assert "[2026-03-02 14:05] assistant: Noted." in asked
    assert "#4 The freeze is on Thursday." in asked
    assert "#7 (saved just now) x" in asked


def test_the_answer_is_checked_not_trusted():
    known = [
        {"id": 4, "content": "U1 said the deploy freeze is on Thursday."},
        {"id": 5, "content": "U1 said the staging database is resized on Fridays."},
    ]
    reply = "```json\n" + answer(
        {**KEEP, "who": "U9"},  # nobody by that id spoke
        {**KEEP, "weight": "huge"},  # not a weight
        {**KEEP, "same_as": 4, "fact": "#4 " + KEEP["fact"]},  # the list's number copied
        {**KEEP, "same_as": 4},  # one row is answered for once
        {**KEEP, "same_as": 5},  # a row about something else
        {**KEEP, "same_as": 99},  # a row that was not shown
        {"weight": "high", "same_as": 5, "fact": ""},  # U1 said nothing like row 5
        {**KEEP, "fact": "same_as"},  # no sentence and no row: nothing to keep
        {**KEEP, "fact": "U1 said that the billing queue moves next sprint."},  # U1 did not
        {**KEEP, "own": True, "weight": "high", "people": ["U1", "U9"]},
    ) + "\n```"

    keeps, readable = parse(reply, LINES, known)

    assert readable
    assert [(k["speaker"], k["weight"], k["same_as"], k["settle"]) for k in keeps] == [
        ("U1", "medium", 4, False),
        ("U1", "medium", None, False),
        ("U1", "medium", None, False),
        (None, "medium", None, False),
    ]
    assert {k["fact"] for k in keeps} == {KEEP["fact"]}
    assert keeps[-1]["own"] and keeps[-1]["people"] == ["U1"]


def test_a_row_the_tool_just_saved_is_settled_and_never_written_twice():
    known = [{"id": 6, "content": "The deploy freeze is on Thursday.", "new": True}]
    told = [{"role": "user", "who": None, "when": "", "text": "the freeze is Thursday"}]

    weighed, _ = parse(answer({"weight": "medium", "same_as": 6, "fact": "#6"}), LINES, known)
    twice, _ = parse(answer({"weight": "low", "same_as": 6, "fact": ""}, KEEP), LINES, known)
    unpointed, _ = parse(answer(KEEP), LINES, known)
    muddled, _ = parse(answer({**KEEP, "own": True, "same_as": 6, "weight": "low"}), LINES, known)
    nameless, _ = parse(answer({**KEEP, "who": None}), told, known)

    row = ("U1", "The deploy freeze is on Thursday.", 6, True)
    assert [(k["speaker"], k["fact"], k["same_as"], k["settle"]) for k in weighed] == [row]
    assert [(k["weight"], k["same_as"]) for k in twice] == [("low", 6)]
    assert [(k["speaker"], k["fact"], k["same_as"], k["settle"]) for k in unpointed] == [row]
    assert [(k["own"], k["weight"], k["settle"]) for k in muddled] == [(False, "low", True)]
    assert [(k["speaker"], k["same_as"]) for k in nameless] == [(None, 6)]


def test_a_short_word_meets_its_longer_form():
    lines = [
        {"role": "user", "who": "U1", "when": "", "text": "my dog Biscuit hates the rain"},
        {"role": "user", "who": "U1", "when": "", "text": "what is a good name for a runbook?"},
    ]
    reply = answer({"fact": "U1 has a dog named Biscuit.", "weight": "low"})
    keeps, readable = memory_filter.parse(reply, lines)
    assert readable and [keep["fact"] for keep in keeps] == ["U1 has a dog named Biscuit."]


def test_only_a_just_saved_row_can_be_taken_out_whatever_the_secret_is_called():
    known = [
        {"id": 6, "content": "The printer password is correct horse battery.", "new": True},
        {"id": 7, "content": "U1 said the vault passphrase is open sesame."},
        # No word a pattern would know: the reader is the judge of this one.
        {"id": 8, "content": "The code phrase for the side gate is two blue herons.", "new": True},
    ]
    gone = [{"weight": "secret", "same_as": row, "fact": ""} for row in (6, 7, 8, 6, 99)]
    said = {"weight": "secret", "fact": "U1 said the freeze password is on Thursday."}

    keeps, readable = parse(answer(*gone, said), LINES, known)

    assert readable
    assert [(k["same_as"], k["retire"], k["fact"]) for k in keeps] == [
        (6, True, ""),
        (8, True, ""),
    ]


def test_an_answer_that_is_not_a_list_keeps_nothing():
    assert parse("I would keep the freeze.", LINES) == ([], False)
    assert parse("[]", LINES) == ([], True)


async def test_one_pass_keeps_what_came_back_and_marks_the_lines_read():
    store = LinesStore()
    llm = ScriptedLLM(answer(KEEP))

    first = await memory_filter.read_conversation(store, llm, "c1", agent="pilot", owner="sub")
    again = await memory_filter.read_conversation(store, llm, "c1", agent="pilot", owner="sub")

    assert (first["asked"], first["outcomes"]) == (True, ["saved"])
    assert store.kept[0]["fact"] == KEEP["fact"]
    assert (store.kept[0]["weight"], store.kept[0]["speaker"]) == ("medium", "U1")
    assert store.marks == [("c1", 2, "sub", 1)]
    assert (again["lines"], again["asked"]) == (0, False)
    assert len(llm.calls) == 1


async def test_a_row_taken_out_is_not_counted_as_kept():
    class Retiring(LinesStore):
        gone: list = []

        async def retire(self, row_id, *, conversation, owner=None, through=None) -> dict:
            self.gone.append((row_id, conversation, owner, through))
            return {"id": row_id, "outcome": "retired"}

    known = [{"id": 6, "content": "The printer password is correct horse battery.", "new": True}]
    reply = answer({"weight": "secret", "same_as": 6, "fact": ""})
    store, plain = Retiring(known=known), LinesStore(known=known)
    made, seen = lane(store, ScriptedLLM(reply))

    made.note("c1", owner="sub")
    await made._task
    # A store with no `retire` leaves the row, and the pass still completes.
    left = await memory_filter.read_conversation(plain, ScriptedLLM(reply), "c1", agent="pilot")

    # The store is told how far the pass read: those lines are blanked with the row.
    assert store.gone == [(6, "c1", "sub", 2)]
    assert (store.kept, store.marks) == ([], [("c1", 2, "sub", 0)])
    assert [(e["kept"], e["retired"], e["refused"]) for e in seen] == [(0, 1, 0)]
    assert made.keeps == 0
    assert (left["outcomes"], plain.marks) == ([], [("c1", 2, None, 0)])


async def test_a_turn_with_nothing_in_it_asks_no_model_and_is_still_marked_read():
    store = LinesStore([{"role": "user", "who": "U1", "when": "", "text": "thanks!"}])
    llm = ScriptedLLM()

    done = await memory_filter.read_conversation(store, llm, "c1", agent="pilot")

    assert (done["asked"], llm.calls, store.marks) == (False, [], [("c1", 1, None, 0)])


async def test_a_failed_question_leaves_the_lines_unread():
    class Down:
        async def complete(self, messages, tools=None):
            raise RuntimeError("model is down")

    store = LinesStore()

    with pytest.raises(RuntimeError):
        await memory_filter.read_conversation(store, Down(), "c1", agent="pilot")

    assert store.marks == []


def lane(store, llm, **how) -> tuple[Lane, list[dict]]:
    seen: list[dict] = []
    how = {"quiet_seconds": 0.0, "due_seconds": 0.0, **how}

    def emit(kind, **fields):
        seen.append({"type": kind, **fields})

    made = Lane(store, llm, agent="pilot", emit=emit, **how)
    return made, seen


async def test_the_lane_reads_a_quiet_conversation_once():
    store = LinesStore()
    made, seen = lane(store, ScriptedLLM(answer(KEEP)))

    made.note("c1", owner="sub")
    await made._task

    assert [k["fact"] for k in store.kept] == [KEEP["fact"]]
    assert [(e["type"], e["kept"], e["asked"]) for e in seen] == [("filter_read", 1, True)]
    assert (made.calls, made.keeps) == (1, 1)


async def test_the_lane_waits_until_a_conversation_is_due():
    store = LinesStore()
    made, _ = lane(store, ScriptedLLM(answer(KEEP)), quiet_seconds=60.0, due_seconds=60.0)

    made.note("c1")
    await asyncio.sleep(0.05)

    assert store.marks == []
    await made.aclose()


async def test_a_turn_the_tool_saved_in_is_read_without_waiting():
    store = LinesStore()
    made, seen = lane(store, ScriptedLLM(answer(KEEP)), quiet_seconds=60.0, due_seconds=60.0)

    made.note("c1", saved=True)
    await made._task

    assert store.marks == [("c1", 2, None, 1)]
    # Read once: the next turn of that conversation waits like any other.
    store.lines.append({"role": "user", "who": "U1", "when": "", "text": "and the rota is Lee"})
    made.note("c1")
    await asyncio.sleep(0.05)
    assert len(store.marks) == 1
    await made.aclose()


async def test_past_the_days_ceiling_lines_wait_unread_and_it_is_said_once():
    store = LinesStore()
    llm = ScriptedLLM(answer(KEEP))
    made, seen = lane(store, llm, calls_per_day=1)

    made.note("c1")
    await made._task
    store.lines += LINES
    made.note("c1")
    await made._task
    made.note("c1")
    await made._task

    assert len(llm.calls) == 1
    assert [e["type"] for e in seen] == ["filter_read", "filter_ceiling"]
    assert len(store.marks) == 1


async def test_a_failing_model_is_tried_a_few_times_then_left_alone():
    class Down:
        calls = 0

        async def complete(self, messages, tools=None):
            Down.calls += 1
            raise RuntimeError("model is down")

    made, seen = lane(LinesStore(), Down())

    made.note("c1")
    await made._task

    assert Down.calls == memory_filter.TRIES
    assert [e["type"] for e in seen] == ["filter_error"] * memory_filter.TRIES


def make_agent(tmp_path, *, store, llm, memory="  record_turns: true\n  filter: true\n") -> Agent:
    (tmp_path / "agent.yaml").write_text(
        "name: pilot\nmodel:\n  id: m\ntools:\n  provider: none\n"
        "memory:\n  personal: techne\n" + memory
    )
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are pilot.")
    return Agent(Bundle.load(tmp_path), llm=llm, memory=store)


async def test_after_a_recorded_turn_the_agent_wakes_the_lane(tmp_path):
    store = LinesStore([])
    llm = ScriptedLLM("Noted.", LLMResponse(text=answer(KEEP), input_tokens=40, output_tokens=9))
    agent = make_agent(tmp_path, store=store, llm=llm)
    agent._filter_lane.quiet_seconds = 0.0
    events: list[dict] = []
    agent.on_event = events.append
    task = Task(
        context_id="slack:C1:1.1",
        history=[Message(role="user", text="the freeze is Thursday", sender="U1")],
        metadata={VERIFIED_SUB_KEY: "service:slack"},
    )

    result = await agent.handle_task(task)
    await agent._filter_lane._task

    assert result.state is TaskState.COMPLETED
    assert [(k["fact"], k["speaker"], k["owner"]) for k in store.kept] == [
        (KEEP["fact"], "U1", "service:slack")
    ]
    read = [e for e in events if e["type"] == "filter_read"]
    assert [(e["lines"], e["kept"], e["input_tokens"]) for e in read] == [(2, 1, 40)]
    await agent.aclose()


async def test_a_turn_the_agent_saved_in_is_read_at_once(tmp_path):
    class Remembering(LinesStore):
        async def remember(self, fact, *, speaker=None, conversation=None, owner=None) -> dict:
            return {"id": 6, "outcome": "saved"}

    store = Remembering([])
    call = ToolCall(id="1", name="memory__remember", arguments={"fact": "Lee owns the rota."})
    llm = ScriptedLLM(LLMResponse(text="", tool_calls=[call]), "Kept.", answer())
    (tmp_path / "agent.yaml").write_text(
        "name: pilot\nmodel:\n  id: m\n"
        "tools:\n  provider: none\n  allow:\n    - memory.remember\n"
        "memory:\n  personal: techne\n  record_turns: true\n  filter: true\n  remember: true\n"
    )
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are pilot.")
    agent = Agent(Bundle.load(tmp_path), llm=llm, memory=store)
    task = Task(
        context_id="c1", history=[Message(role="user", text="remember Lee owns the rota")]
    )

    await agent.handle_task(task)
    # The quiet wait is left as shipped: only the save gets this read in time.
    await asyncio.wait_for(agent._filter_lane._task, 2)

    assert [mark[:2] for mark in store.marks] == [("c1", 2)]
    await agent.aclose()


async def test_with_the_switch_off_there_is_no_lane(tmp_path):
    agent = make_agent(
        tmp_path, store=LinesStore([]), llm=ScriptedLLM("ok"), memory="  record_turns: true\n"
    )

    assert agent._filter_lane is None


def test_the_filter_needs_recorded_turns(tmp_path):
    with pytest.raises(Exception, match="memory.filter is on"):
        make_agent(tmp_path, store=LinesStore([]), llm=ScriptedLLM(), memory="  filter: true\n")

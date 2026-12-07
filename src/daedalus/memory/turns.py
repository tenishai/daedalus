"""One conversation turn, as the rows a memory store keeps (#192).

A turn is what happened between two replies: what people said since the agent
last answered, the tool calls the agent made, and its reply. The agent builds
the rows here and hands them to a store that has `record_turn` (protocols card);
nothing in this file knows which store that is.

A turn writes only itself. The journal (journal.py) rewrites the whole
conversation on every reply, so its write grows with the thread; these rows do
not. What the runtime added to the prompt (recalled memory, the persona, the
clock) is never a row: only a person's own words, a tool call and the reply are,
so a store never learns from text the runtime injected.
"""

from __future__ import annotations

import json
from contextvars import ContextVar

from daedalus.task import FOLLOWED_KEY, Task

PERSON = "person"
TOOL = "tool"
REPLY = "reply"

# The row that says the transport answers in this conversation without being
# asked each time (task.FOLLOWED_KEY). A store keeps it under this name, and
# reads it back with the conversation, so a restart keeps following (#310).
FOLLOWED_ROW = "daedalus.followed"
FOLLOWED_TEXT = "The agent answers in this conversation without being mentioned each time."

# A row is a record of what happened, not a copy of the payload. What people and
# the agent said is kept whole; a tool call is its name, its arguments and the
# start of its result.
ARGUMENTS_LIMIT = 1000
RESULT_LIMIT = 2000
# A guard against a runaway loop filling the store, not a quota: the engine's
# own step limit stops a task long before this.
TOOL_CALLS_LIMIT = 40


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]} [clipped, {len(text)} characters in all]"


def _as_text(value) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


class TurnTools:
    """The tool calls of the task in flight, read off the trace stream
    (Agent._emit) the way RunRecorder reads it. Not thread-safe: events arrive
    on the task's own event loop."""

    def __init__(self):
        self.calls: list[dict] = []
        self.dropped = 0

    def observe(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "tool_call":
            if len(self.calls) >= TOOL_CALLS_LIMIT:
                self.dropped += 1
                return
            self.calls.append(
                {
                    "name": str(event.get("name", "")),
                    "arguments": _clip(_as_text(event.get("arguments", {})), ARGUMENTS_LIMIT),
                    "result": None,
                    "outcome": None,
                }
            )
        elif kind == "tool_result":
            name = str(event.get("name", ""))
            for call in self.calls:  # oldest unanswered call with this name
                if call["name"] == name and call["result"] is None:
                    call["result"] = _clip(_as_text(event.get("content", "")), RESULT_LIMIT)
                    call["outcome"] = event.get("outcome")
                    break


current_turn_tools: ContextVar[TurnTools | None] = ContextVar("current_turn_tools", default=None)


def _tool_text(call: dict) -> str:
    lines = [f"arguments: {call['arguments']}"]
    if call["result"] is None:
        lines.append("result: none reported")
    else:
        outcome = f" ({call['outcome']})" if call["outcome"] else ""
        lines.append(f"result{outcome}: {call['result']}")
    return "\n".join(lines)


def turn_rows(
    task: Task, tools: TurnTools | None = None, *, speaker: str | None = None
) -> list[dict]:
    """The newest turn of a completed task, oldest row first, as
    {"kind": "person" | "tool" | "reply", "text"} plus "speaker" on a person's
    row when the transport knew who spoke and "tool" on a tool's row.

    Slack keeps one Task per thread and a2a may carry earlier history, so only
    the tail counts: the user messages after the previous reply, then this
    task's tool calls, then the reply. `speaker` names who sent the newest user
    message when the message itself carries no sender (the room's chat). A task
    whose history does not end in a reply has no turn to record.

    The first recorded turn of a conversation the transport follows opens with
    one FOLLOWED_ROW, so the mark is written once and not on every turn."""
    history = task.history
    if not history or history[-1].role != "agent":
        return []
    start = len(history) - 1
    while start > 0 and history[start - 1].role == "user":
        start -= 1
    rows: list[dict] = []
    first_reply = not any(message.role == "agent" for message in history[:-1])
    if first_reply and task.metadata.get(FOLLOWED_KEY):
        rows.append({"kind": TOOL, "tool": FOLLOWED_ROW, "text": FOLLOWED_TEXT})
    said = history[start:-1]
    for index, message in enumerate(said):
        text = message.text
        if message.images:
            # Image bytes mean nothing to a text store; the marker keeps the
            # fact that images were shared, as the journal does.
            text = f"{text} [shared {len(message.images)} image(s)]".strip()
        if not text.strip():
            continue
        row = {"kind": PERSON, "text": text}
        who = message.sender or (speaker if index == len(said) - 1 else None)
        if who:
            row["speaker"] = who
        rows.append(row)
    for call in tools.calls if tools is not None else []:
        rows.append({"kind": TOOL, "tool": call["name"], "text": _tool_text(call)})
    if tools is not None and tools.dropped:
        rows.append(
            {
                "kind": TOOL,
                "tool": "daedalus.turns",
                "text": f"{tools.dropped} more tool call(s) in this turn were not recorded.",
            }
        )
    reply = history[-1].text
    if reply.strip():
        rows.append({"kind": REPLY, "text": reply})
    return rows

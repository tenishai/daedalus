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

from daedalus.memory.people import APP, is_agent, label_name
from daedalus.task import FOLLOWED_KEY, Task, label_email

PERSON = "person"
TOOL = "tool"
REPLY = "reply"

# The row that says the transport answers in this conversation without being
# asked each time (task.FOLLOWED_KEY). A store keeps it under this name, and
# reads it back with the conversation, so a restart keeps following (#310).
FOLLOWED_ROW = "daedalus.followed"
FOLLOWED_TEXT = "The agent answers in this conversation without being mentioned each time."

# The row that says the person whose line comes next is on the bundle's
# `memory.trusted` list; its text is that person's id. Who is on the list is
# decided when the line is recorded, from what the transport knew then, and
# kept with the conversation: the filter reads the lines later, maybe after a
# restart, and must not have to ask anybody again.
TRUSTED_ROW = "daedalus.trusted"


def trusted_ids(listed: list[str] | None) -> frozenset[str] | None:
    """A bundle's `memory.trusted` ready to match against: None when the bundle
    has no list (anyone's words can reach the top weight)."""
    if listed is None:
        return None
    return frozenset(str(entry).strip().casefold() for entry in listed if str(entry).strip())


def on_list(trusted: frozenset[str] | None, *ids: str | None) -> bool:
    """True when there is no list, or one of `ids` (a transport's id for a
    person, their email) is on it. Case does not count."""
    if trusted is None:
        return True
    return any(one.strip().casefold() in trusted for one in ids if one)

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


def _known_as(message, who: str) -> tuple[str | None, list[str]]:
    """(name, other ids) the transport gave for who sent `message`: for a
    person the name and the email in their label, for a program the name the
    transport shows and the id of the account it writes from."""
    if message.sender_agent:
        other = f"{APP}{message.sender}" if message.sender else None
        return message.sender_name, [other] if other and other != who else []
    email = (label_email(message.sender_label) or "").casefold()
    also = [email] if email and email != who.casefold() else []
    return label_name(message.sender_label), also


def turn_rows(
    task: Task,
    tools: TurnTools | None = None,
    *,
    speaker: str | None = None,
    trusted: frozenset[str] | None = None,
) -> list[dict]:
    """The newest turn of a completed task, oldest row first, as
    {"kind": "person" | "tool" | "reply", "text"} plus "speaker" on a person's
    row when the transport knew who spoke and "tool" on a tool's row. A row
    with a speaker also has "name" and "also" when the transport gave a name
    or another id for the same sender (the email beside a Slack id). A
    program's turn (Message.sender_agent) is a "person" row whose speaker is
    the program's id (memory/people.py).

    Slack keeps one Task per thread and a2a may carry earlier history, so only
    the tail counts: the user messages after the previous reply, then this
    task's tool calls, then the reply. `speaker` names who sent the newest user
    message when the message itself carries no sender (the room's chat). A task
    whose history does not end in a reply has no turn to record.

    The first recorded turn of a conversation the transport follows opens with
    one FOLLOWED_ROW, so the mark is written once and not on every turn.

    `trusted` is the bundle's list (trusted_ids), None without one. With it, a
    person's row whose speaker is on the list, by id or by the email in the
    message's label, has one TRUSTED_ROW in front of it."""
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
        newest = index == len(said) - 1
        who = message.sender_agent or message.sender or (speaker if newest else None)
        if who:
            row["speaker"] = who
            name, also = _known_as(message, who)
            if name:
                row["name"] = name
            if also:
                row["also"] = also
            # A program is never on the list, whatever the list says.
            listed = not is_agent(who) and on_list(
                trusted, who, label_email(message.sender_label)
            )
            if trusted is not None and listed:
                rows.append({"kind": TOOL, "tool": TRUSTED_ROW, "text": who})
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

"""ask.person: the reserved end-of-turn tool (issue #312).

An agent that needs a person's answer before it can go on calls `ask.person(question)`.
The engine treats the call as the end of the turn: the task ends `input-required` with
reason 700 (human input required) and the question as its reply, and nothing runs after
the call. The tool posts nowhere itself. The transport that carried the task delivers the
reply as it delivers any other (Slack answers in the thread and copies 700 to the
escalation route; cabal maps 700 to `input-required`), and the person's next message
continues the task with its history.

The provider only lists the tool. Engines recognise it by name (`ASK_TOOL`), so `call` is
reached only by an engine that does not honour the reservation, and says so.
"""

from __future__ import annotations

ASK_TOOL = "ask.person"

_SPEC = {
    "name": ASK_TOOL,
    "description": (
        "Stop and ask a person a question you need answered before you can go on. "
        "This ends your turn: the question is your whole reply, nothing runs after "
        "this call, and the person's answer arrives as the next message in this "
        "conversation. Ask one specific question, with what you have found so far. "
        "Call it on its own: any other tool you call in the same step does not run."
    ),
    "parameters": {
        "type": "object",
        "properties": {"question": {"type": "string", "description": "The question to ask."}},
        "required": ["question"],
    },
}

BLANK_QUESTION = f"error: {ASK_TOOL} needs a question, as non-empty text"


def question_of(arguments) -> str | None:
    """The question in a call's arguments, or None when there is none to ask."""
    value = arguments.get("question") if isinstance(arguments, dict) else None
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


class AskToolProvider:
    """Lists `ask.person`. Takes no configuration: `tools.builtin.ask: {}`."""

    # Not knowledge-only (kobo#310): a colleague's task is another agent's ask, with no
    # person in the conversation to answer, so it is withheld there.
    knowledge_only = False

    def __init__(self):
        pass

    async def tools(self) -> list[dict]:
        return [dict(_SPEC)]

    async def call(self, name: str, payload: dict) -> str:
        if name != ASK_TOOL:
            raise ValueError(f"unknown tool {name!r}")
        return (
            f"error: {ASK_TOOL} ends the turn and this engine did not end it; "
            "no question was sent."
        )

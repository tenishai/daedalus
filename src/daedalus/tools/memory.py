"""memory.remember: keep what a person asked the agent to remember (#316).

A person says "remember that the freeze starts Thursday" and the model calls
this tool with the statement. The store checks whether it already holds the
same statement and either confirms that row or writes a new one, at once and
with no model call: there is no queue and nothing for an owner to approve.

Who said it is not an argument. The runtime knows who sent the message
(`current_asking`, set by Agent.handle_task), and the model never gets to name
the speaker, so a message cannot make the agent keep something under another
person's name.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass

REMEMBER_TOOL = "memory.remember"

# A kept statement is a sentence or a few, not a document. Longer than this and
# the model is asked to state it shorter.
FACT_LIMIT = 2000

_REPLIES = {
    "saved": "Remembered.",
    "confirmed": "I already had that. Confirmed it.",
    "raised": "I already had that as less certain. It is now kept as told to me directly.",
}


@dataclass(frozen=True)
class Asking:
    """The conversation a task is answering and who sent its newest message.
    `speaker` is the transport's id for that person (a Slack user id, the
    room's believed sign-in), or None when the transport has none to give."""

    conversation: str
    owner: str | None = None
    speaker: str | None = None


# A contextvar for the reason current_context_id is one: concurrent tasks.
current_asking: ContextVar[Asking | None] = ContextVar("current_asking", default=None)


class MemoryToolProvider:
    """One tool, `memory.remember(fact)`, over a store that has `remember`
    (protocols card). Not `knowledge_only`: it writes, so it is withheld while
    the agent answers a colleague, and only a person's request reaches it."""

    def __init__(self, store):
        self.store = store

    async def tools(self) -> list[dict]:
        return [
            {
                "name": REMEMBER_TOOL,
                "description": (
                    "Keep something in your long-term memory. Call it when the person "
                    "you are answering asks you to remember, note or keep something: "
                    "a fact, a decision, a preference, how they want a thing done. "
                    "Do not call it for anything they did not ask you to keep. It is "
                    "saved at once and recalled in later conversations."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "fact": {
                            "type": "string",
                            "description": (
                                "What to remember, as one statement that will make sense "
                                "on its own later: say what and who it is about in full, "
                                "with no 'it', 'that' or 'tomorrow' that only this "
                                "conversation explains."
                            ),
                        }
                    },
                    "required": ["fact"],
                },
            }
        ]

    async def call(self, name: str, payload: dict) -> str:
        if name != REMEMBER_TOOL:
            raise LookupError(f"unknown tool {name!r}")
        fact = payload.get("fact")
        if not isinstance(fact, str) or not fact.strip():
            raise ValueError("'fact' is required")
        if len(fact) > FACT_LIMIT:
            raise ValueError(
                f"that is {len(fact)} characters; state it in under {FACT_LIMIT} "
                "and call again"
            )
        asking = current_asking.get()
        kept = await self.store.remember(
            fact,
            speaker=asking.speaker if asking else None,
            conversation=asking.conversation if asking else None,
            owner=asking.owner if asking else None,
        )
        return _REPLIES.get(kept.get("outcome"), _REPLIES["saved"])

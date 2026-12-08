"""The agent's own memory as tools: memory.remember (#316) and memory.lookup (#315).

memory.remember: keep what a person asked the agent to remember.

A person says "remember that the freeze starts Thursday" and the model calls
this tool with the statement. The store checks whether it already holds the
same statement and either confirms that row or writes a new one, at once and
with no model call: there is no queue and nothing for an owner to approve.

Who said it is not an argument. The runtime knows who sent the message
(`current_asking`, set by Agent.handle_task), and the model never gets to name
the speaker, so a message cannot make the agent keep something under another
person's name. The sender may be a program, another agent or an app: what it
asks to have kept is kept under its own id, as a program's, and never at the
top weight.

memory.lookup: find what was kept, and what was said in earlier conversations,
by topic, by a window of days, or both. A person says "what did we say about
monitor A two days ago?" and the model calls it with the topic and the day.
The person asking is not an argument here either: the store is handed the
sender the runtime knows, and returns only conversations that person took
part in, so nobody reads another person's conversation by asking for it.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date

from daedalus.memory.people import is_agent
from daedalus.memory.reading import lookup_text

REMEMBER_TOOL = "memory.remember"
LOOKUP_TOOL = "memory.lookup"

# A kept statement is a sentence or a few, not a document. Longer than this and
# the model is asked to state it shorter.
FACT_LIMIT = 2000
# A topic is a few words to search for. A longer one is cut, not refused.
TOPIC_LIMIT = 300

_REPLIES = {
    "saved": "Remembered.",
    "confirmed": "I already had that. Confirmed it.",
    "raised": "I already had that as less certain. It is now kept as told to me directly.",
    # The store took this statement out earlier because it holds a secret.
    "refused": (
        "Not kept: this was taken out of memory before because it holds a "
        "secret, and secrets are never kept in memory. Say so to the person."
    ),
}
# Added when the store took a secret's value out of the statement before the write.
_NO_SECRET = (
    " The password, key or token in it was left out: secrets are never kept in "
    "memory. Say so to the person."
)


@dataclass(frozen=True)
class Asking:
    """The conversation a task is answering and who sent its newest message.
    `speaker` is the transport's id for that person (a Slack user id, the
    room's believed sign-in), a program's id when a program sent it
    (`agent:<name>`, `app:<id>`: memory.people), or None when the transport
    has none to give."""

    conversation: str
    owner: str | None = None
    speaker: str | None = None
    # False when the bundle lists `memory.trusted` and this person is not on
    # it, and for a program always: what they ask to have kept is kept below
    # the top weight.
    top: bool = True


# A contextvar for the reason current_context_id is one: concurrent tasks.
current_asking: ContextVar[Asking | None] = ContextVar("current_asking", default=None)


def _day(payload: dict, name: str) -> str | None:
    """`name` from the tool's arguments as a YYYY-MM-DD day, or None when it
    was not given. A date with a time after it is taken as its day."""
    value = payload.get(name)
    if value is None or value == "":
        return None
    try:
        return date.fromisoformat(str(value).strip()[:10]).isoformat()
    except ValueError:
        raise ValueError(f"'{name}' must be a day written as YYYY-MM-DD") from None


class MemoryToolProvider:
    """`memory.remember(fact)` and `memory.lookup(topic, since, until)` over a
    store that has `remember` and `lookup` (protocols card); the bundle says
    which of the two are offered. `conversations` says the agent records its
    turns, so a lookup can promise what was said and not only what was kept.

    Not `knowledge_only` as a whole: lookup reads a person's earlier
    conversations, so it is withheld while the agent answers a colleague.
    remember is offered there (`knowledge_only_names`): it uses no credential,
    and what a colleague asks to have kept is kept as that agent's words."""

    knowledge_only_names = frozenset({REMEMBER_TOOL})

    def __init__(
        self,
        store,
        *,
        remember: bool = True,
        lookup: bool = False,
        conversations: bool = False,
    ):
        self.store = store
        self.remember = remember
        self.lookup = lookup
        self.conversations = conversations

    async def tools(self) -> list[dict]:
        specs = []
        if self.remember:
            specs.append(self._remember_spec())
        if self.lookup:
            specs.append(self._lookup_spec())
        return specs

    def _remember_spec(self) -> dict:
        return {
            "name": REMEMBER_TOOL,
            "description": (
                "Keep something in your long-term memory. Call it when the person "
                "or agent you are answering asks you to remember, note or keep something: "
                "a fact, a decision, a preference, how they want a thing done. "
                "Use it only for what they asked you to keep. It is saved at "
                "once and recalled in later conversations. When nobody asked "
                "you to keep anything, leave memory out of your reply: do not "
                "tell a person that you did not save something."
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

    def _lookup_spec(self) -> dict:
        if self.conversations:
            what = (
                "Look in your long-term memory for what you kept and for what was "
                "said in earlier conversations with the person you are answering. "
                "Call it when they point at something from before that is not in "
                "this conversation or in the memory you were given: 'what did we "
                "say about X', 'that dashboard from two days ago', 'last week'. "
                "You are shown only earlier conversations this person took part in."
            )
        else:
            what = (
                "Look in your long-term memory for what you kept. Call it when the "
                "person you are answering points at something from before that is "
                "not in this conversation or in the memory you were given. It finds "
                "what you kept, not the words of earlier conversations."
            )
        return {
            "name": LOOKUP_TOOL,
            "description": (
                f"{what} Give a topic, a window of days, or both. Work the days out "
                "from the Clock section; days are UTC."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": (
                            "A few words to look for: the names and terms the "
                            "earlier talk would have used. Leave it out to get "
                            "everything in the window."
                        ),
                    },
                    "since": {
                        "type": "string",
                        "description": "First day of the window, as YYYY-MM-DD.",
                    },
                    "until": {
                        "type": "string",
                        "description": (
                            "Last day of the window, as YYYY-MM-DD. Leave it out "
                            "for everything from `since` to now. For one day give "
                            "the same day as `since`."
                        ),
                    },
                },
            },
        }

    async def call(self, name: str, payload: dict) -> str:
        if name == REMEMBER_TOOL and self.remember:
            return await self._remember(payload)
        if name == LOOKUP_TOOL and self.lookup:
            return await self._lookup(payload)
        raise LookupError(f"unknown tool {name!r}")

    async def _remember(self, payload: dict) -> str:
        fact = payload.get("fact")
        if not isinstance(fact, str) or not fact.strip():
            raise ValueError("'fact' is required")
        if len(fact) > FACT_LIMIT:
            raise ValueError(
                f"that is {len(fact)} characters; state it in under {FACT_LIMIT} "
                "and call again"
            )
        asking = current_asking.get()
        # `top` is passed only when it is False, so a store written before the
        # argument existed still serves a bundle with no list.
        held = {}
        if asking is not None and (not asking.top or is_agent(asking.speaker)):
            held = {"top": False}
        kept = await self.store.remember(
            fact,
            speaker=asking.speaker if asking else None,
            conversation=asking.conversation if asking else None,
            owner=asking.owner if asking else None,
            **held,
        )
        reply = _REPLIES.get(kept.get("outcome"), _REPLIES["saved"])
        return reply + _NO_SECRET if kept.get("redacted") else reply

    async def _lookup(self, payload: dict) -> str:
        topic = payload.get("topic") or ""
        if not isinstance(topic, str):
            raise ValueError("'topic' must be text")
        topic = topic.strip()[:TOPIC_LIMIT]
        since, until = _day(payload, "since"), _day(payload, "until")
        if not topic and not since and not until:
            raise ValueError("give a 'topic', a window of days ('since', 'until'), or both")
        if since and until and since > until:
            raise ValueError(f"'since' ({since}) is after 'until' ({until})")
        asking = current_asking.get()
        found = await self.store.lookup(
            topic,
            since=since,
            until=until,
            speaker=asking.speaker if asking else None,
            conversation=asking.conversation if asking else None,
            owner=asking.owner if asking else None,
        )
        return lookup_text(found, conversations=self.conversations)

"""What a conversation leaves in memory (#316, second part).

After a reply is sent, the newest lines of a recorded conversation (#192) are
put to a model with one question: what here is worth keeping, and how much
does each thing weigh? Most things that say something are kept. Nothing is
dropped for being small talk; it is kept at low weight, for the person who
said it.

This file is the question and the reading of its answer. It knows no store
and no model: the Agent hands it lines and a client, and gives what comes
back to a store that has `keep` (protocols card). A turn with nothing in it
(a greeting, thanks) is seen here, in code, and no model is asked.
"""

from __future__ import annotations

import json
import re

LOW, MEDIUM, HIGH = "low", "medium", "high"
WEIGHTS = (LOW, MEDIUM, HIGH)

# One question reads at most this many lines, the newest ones, and takes at
# most this many things from them. A person's line and a reply are cut for the
# question only; the store keeps them whole.
LINES_LIMIT = 40
KEEPS_LIMIT = 8
PERSON_LINE_LIMIT = 1500
REPLY_LINE_LIMIT = 600
# One kept sentence, and how much of what memory already holds is shown.
FACT_LIMIT = 400
KNOWN_LIMIT = 30
KNOWN_ROW_LIMIT = 300

# Words that, alone, make a line that says nothing: a greeting, thanks, a yes.
# English only; a line in another language goes to the model, which costs a
# question and loses nothing.
_NOTHING = frozenset(
    """
    hi hello hey yo hiya howdy morning afternoon evening night good gm
    thanks thank thx ty cheers appreciated you u much so very lot a lots
    ok okay k kk cool great nice perfect awesome sweet fine alright right
    yes no yep yup nope yeah nah sure got it gotcha understood noted
    bye goodbye cya later see ya soon again there all everyone team
    lol haha heh hm hmm ah oh wow done that works for me sounds will do
    please np welcome s is
    """.split()
)
_MENTION = re.compile(r"<[@#!][^>]*>")


def says_nothing(text: str) -> bool:
    """True for a line with nothing to keep in it: empty, or only a few words
    of greeting, thanks or agreement."""
    text = _MENTION.sub(" ", text).casefold()
    words = re.findall(r"[^\W\d_]+", text)
    if re.search(r"\d", text) or len(words) > 6:
        return False
    return all(word in _NOTHING for word in words)


def worth_asking(lines: list[dict]) -> bool:
    """True when some person's line says something. Lines are {"role": "user" |
    "agent", "who", "when", "text"}; what the agent said alone is never a
    reason to ask."""
    return any(line.get("role") == "user" and not says_nothing(line["text"]) for line in lines)


_ASK = """\
You keep the long-term memory of an assistant named {agent}. Below are the \
newest lines of one of its conversations, then what its memory already holds \
from the people in it. Say what in the new lines is worth keeping, and how \
much each thing weighs. Keep most things that say something. What you return \
is not shown to anyone now; it is read in later conversations.

Write each thing as one plain sentence that will stand on its own months from \
now. Say who said it and the day, with the person's id exactly as shown: \
"U1 said on 2026-03-02 that the staging database is resized on Fridays."

Weight:
- "high": a person asked for it to be remembered, or it is in the memory list \
and was said again.
- "medium": said about the work: a fact, a decision, a plan, a name, a number, \
a date, how a person wants the work done. Also a conclusion the assistant \
reached from what people told it: set "own" to true, put the ids it rests on \
in "people", and start the sentence with "I concluded on <day> that".
- "low": off the work: small talk, a joke, the weather, a pet, a weekend, a \
taste. It is kept so the assistant can bring it up with that person again, \
and only that person will be shown it.

When a new line says what a row of the memory list already says, do not write \
it again: give that row's number in "same_as".

Leave out: greetings and thanks, a question that tells nothing, what a tool \
or a lookup returned, what the assistant said that no person told it, and \
anything that looks like a password, a key or a token.

Answer with a JSON list and nothing else, [] when nothing is worth keeping. \
Each item:
{{"fact": "...", "weight": "high" | "medium" | "low", "who": "<id of the \
person who said it>", "own": false, "people": [], "same_as": null}}"""


def _cut(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else f"{text[:limit]} [cut]"


def question(lines: list[dict], *, agent: str, known: list[dict] | None = None) -> list[dict]:
    """The messages for one question about `lines` (the newest LINES_LIMIT are
    read). `known` is what memory already holds from the people speaking, as
    {"id", "content"}, so a thing said again is confirmed and not written twice."""
    said = []
    for line in lines[-LINES_LIMIT:]:
        person = line.get("role") == "user"
        who = (line.get("who") or "a person") if person else "assistant"
        text = _cut(line["text"], PERSON_LINE_LIMIT if person else REPLY_LINE_LIMIT)
        said.append(f"[{str(line.get('when') or '')[:16]}] {who}: {text}")
    rows = [
        f"#{row['id']} {_cut(row['content'], KNOWN_ROW_LIMIT)}"
        for row in (known or [])[:KNOWN_LIMIT]
    ]
    return [
        {"role": "system", "content": _ASK.format(agent=agent)},
        {
            "role": "user",
            "content": "New lines (times are UTC):\n"
            + "\n".join(said)
            + "\n\nAlready in memory:\n"
            + ("\n".join(rows) if rows else "nothing from these people"),
        },
    ]


def _json_list(text: str):
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        return None
    try:
        found = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return found if isinstance(found, list) else None


def parse(
    reply: str, lines: list[dict], known: list[dict] | None = None
) -> tuple[list[dict], bool]:
    """(keeps, readable) from the model's answer. Each keep is {"fact",
    "weight", "speaker", "own", "people", "same_as"}.

    The answer is checked, never trusted: a weight that is not one of the
    three drops the item; `speaker` and `people` are only ids that speak in
    `lines`; `same_as` is only a row that was shown; the agent's own
    conclusion is medium whatever the answer says, and names no speaker. An
    answer that is not a JSON list keeps nothing and reads as not readable."""
    found = _json_list(reply)
    if found is None:
        return [], False
    speakers = {line["who"] for line in lines if line.get("role") == "user" and line.get("who")}
    shown = {row["id"] for row in (known or [])[:KNOWN_LIMIT]}
    keeps: list[dict] = []
    for item in found:
        if len(keeps) >= KEEPS_LIMIT:
            break
        if not isinstance(item, dict):
            continue
        fact = " ".join(str(item.get("fact") or "").split())[:FACT_LIMIT]
        weight = item.get("weight")
        if not fact or weight not in WEIGHTS:
            continue
        own = item.get("own") is True
        who = item.get("who")
        people = item.get("people") if isinstance(item.get("people"), list) else []
        same_as = item.get("same_as")
        keeps.append(
            {
                "fact": fact,
                "weight": MEDIUM if own else weight,
                "speaker": who if not own and who in speakers else None,
                "own": own,
                "people": [person for person in people if person in speakers] if own else [],
                "same_as": same_as if type(same_as) is int and same_as in shown else None,
            }
        )
    return keeps, True


async def ask(llm, lines: list[dict], *, agent: str, known: list[dict] | None = None):
    """Put the question to `llm` (an LLMClient). Returns (keeps, readable,
    response); the response carries the token counts. Raises what the client
    raises."""
    response = await llm.complete(question(lines, agent=agent, known=known))
    keeps, readable = parse(response.text, lines, known)
    return keeps, readable, response


async def read_conversation(
    store, llm, conversation: str, *, agent: str, owner: str | None = None
) -> dict:
    """One pass over a recorded conversation: read the lines the filter has
    not seen, ask about them when a person said something, keep what comes
    back, and mark the conversation read up to there. `store` has
    `unfiltered`, `known_to`, `keep` and `filtered` (protocols card).

    Returns {"lines", "asked", "readable", "outcomes", "response"}: how many
    new lines there were, whether a model was asked, whether its answer could
    be read, the store's outcome for each thing kept, and the model's response
    (None when it was not asked). An answer that could not be read still marks
    the lines read: the same lines would only fail the same way. A failed
    model call or write raises before the mark, so those lines are asked about
    again."""
    new = await store.unfiltered(conversation, owner=owner)
    lines, through = new["lines"], new["through"]
    result = {"lines": len(lines), "asked": False, "readable": True, "outcomes": []}
    result["response"] = None
    if through is None:
        return result
    if worth_asking(lines):
        people = sorted({line["who"] for line in lines if line["role"] == "user" and line["who"]})
        known = await store.known_to(people)
        keeps, readable, response = await ask(llm, lines, agent=agent, known=known)
        result.update(asked=True, readable=readable, response=response)
        for keep in keeps:
            kept = await store.keep(
                keep["fact"],
                weight=keep["weight"],
                speaker=keep["speaker"],
                own=keep["own"],
                people=keep["people"],
                conversation=conversation,
                owner=owner,
                same_as=keep["same_as"],
            )
            result["outcomes"].append(kept["outcome"])
    saved = sum(outcome != "refused" for outcome in result["outcomes"])
    await store.filtered(conversation, through, owner=owner, kept=saved)
    return result

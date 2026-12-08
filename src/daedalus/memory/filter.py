"""What a conversation leaves in memory (#316, second part).

After a reply is sent, the newest lines of a recorded conversation (#192) are
put to a model with one question: what here is worth keeping, and how much
does each thing weigh? Most things that say something are kept. Nothing is
dropped for being small talk; it is kept at low weight, for the person who
said it.

This file is the question, the reading of its answer, and the lane that asks
it in the background. It imports no store and no model: the Agent hands it a
store that has `unfiltered`, `known_to`, `keep` and `filtered` (protocols
card) and a client. A turn with nothing in it (a greeting, thanks) is seen
here, in code, and no model is asked.

The `memory.remember` tool and the lane share the work this way: the tool
saves at once, so a person who asks hears that it is kept in the same turn;
the lane reads the same lines afterwards and settles what that row weighs.

One thing is taken out of memory here, and only one: a row the tool saved
during the lines being read, when the model says it holds a secret. The
lines it was saved in are blanked in the record with it. No older row can go
this way. A secret can be named in any words ("the code phrase", "the
combination"), so the reader is the judge of that; what code holds to is
which row may go.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from daedalus.memory import secret
from daedalus.memory.people import clean_name, is_agent

log = logging.getLogger(__name__)

LOW, MEDIUM, HIGH = "low", "medium", "high"
WEIGHTS = (LOW, MEDIUM, HIGH)
# What the model answers in place of a weight for a just-saved row that holds
# a secret, and the store outcomes that are not a row kept.
SECRET = "secret"
NOT_KEPT = ("refused", "retired")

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

# When a conversation is read. At once after a turn in which the remember
# tool saved something: that row waits to be weighed, or taken out. Otherwise
# it is due once it has grown by DUE_LINES and DUE_SECONDS have passed since it
# was last read, and once more when nobody has said anything for
# QUIET_SECONDS. A failed pass is tried TRIES times.
DUE_LINES = 6
DUE_SECONDS = 60.0
QUIET_SECONDS = 20.0
TRIES = 3
# Ceilings for one agent in one UTC day: questions put to the model, and rows
# written from the answers. Past either, lines wait unread for the next day.
CALLS_PER_DAY = 300
KEEPS_PER_DAY = 200
# The answer is a short JSON list; the question never needs more.
ANSWER_TOKENS = 1500


def says_nothing(text: str) -> bool:
    """True for a line with nothing to keep in it: empty, only a few words
    of greeting, thanks or agreement, or a line that was blanked (what is
    left of it is the mark where a secret was taken out)."""
    text = _MENTION.sub(" ", text.replace(secret.MARK, " ")).casefold()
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
"U1 said on 2026-03-02 that the staging database is resized on Fridays." \
When a name is shown in brackets after the id, write the name first and the \
id in brackets: "Dana Reyes (U1) said on 2026-03-02 that ...". In "who" and \
"people" give the id alone.

An id that starts with "agent:" or "app:" is a program: another assistant or \
an app, not a person. Keep nothing from a program's lines, and no conclusion \
that rests on them. The one exception is a row marked "(saved just now)", \
described below: give its number in "same_as", with "medium" at most.

Weight:
- "high": a person asked for it to be kept, in any words ("remember", "don't \
forget", "keep in mind", "from now on", "going forward", "always do it this \
way"), or it is in the memory list and was said again.
- "medium": said about the work: a fact, a decision, a plan, a name, a number, \
a date, how a person wants the work done. Also a conclusion the assistant \
reached from what people told it: set "own" to true, put the ids it rests on \
in "people", and start the sentence with "I concluded on <day> that".
- "low": off the work: small talk, a joke, the weather, a pet, a weekend, a \
taste. It is kept so the assistant can bring it up with that person again, \
and only that person will be shown it.

When a new line says what a row of the memory list already says, do not write \
it again: give that row's number in "same_as". When the line also adds \
something the row does not say, return a second item for the new part. With \
"#4 U1 said the office is closed on Mondays" in the list, the line "the \
office is closed Mondays, so the weekly report goes out on Tuesdays" is two \
items: one with "same_as": 4, and one new sentence about the weekly report.

A row marked "(saved just now)" was saved by the assistant during these \
lines. It is not something said again, and that the assistant saved it does \
not mean a person asked for it. Give its number in "same_as" with the weight \
the person's own words call for: "high" only when they asked for it to be \
kept, "medium" when they only said it about the work, "low" for small talk. \
When such a row has a secret written out in it, give its number in "same_as" \
with "weight": "secret": the row is taken out of memory. A secret is what \
lets someone in: a password, a passcode, a passphrase or code phrase, a PIN, \
a door, gate, alarm or keypad code, a lock combination, the answer to a \
security question, a key, a token, whatever words the person used for it. \
Something that only has such a word in it (a code name, an error code, a \
password policy, a word people agreed to say) is not one. "<redacted:...>" is \
where a secret was already taken out; a row with only that in it is fine.

Leave out: greetings and thanks; what a person asked the assistant to do just \
now (a name, a draft, a summary, a status) when it tells nothing that will \
matter in a later conversation; what a tool or a lookup returned; what the \
assistant said that no person told it; and any secret, as described above, \
that a line has written out.

Answer with a JSON list and nothing else, [] when nothing is worth keeping. \
Each item:
{{"fact": "...", "weight": "high" | "medium" | "low", "who": "<id of the \
person who said it>", "own": false, "people": [], "same_as": null}}
With "same_as", "fact" is "": the row's own words are kept."""


def _cut(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else f"{text[:limit]} [cut]"


def question(lines: list[dict], *, agent: str, known: list[dict] | None = None) -> list[dict]:
    """The messages for one question about `lines` (the newest LINES_LIMIT are
    read). `known` is what memory already holds from the people speaking, as
    {"id", "content"}, so a thing said again is confirmed and not written
    twice; a row with "new" was saved by the remember tool during these lines."""
    said = []
    for line in lines[-LINES_LIMIT:]:
        person = line.get("role") == "user"
        who = (line.get("who") or "a person") if person else "assistant"
        name = clean_name(line.get("name")) if person and line.get("who") else ""
        if name:
            who = f"{who} ({name})"
        text = _cut(line["text"], PERSON_LINE_LIMIT if person else REPLY_LINE_LIMIT)
        said.append(f"[{str(line.get('when') or '')[:16]}] {who}: {text}")
    rows = [
        f"#{row['id']}{' (saved just now)' if row.get('new') else ''} "
        f"{_cut(row['content'], KNOWN_ROW_LIMIT)}"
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


# Words that say nothing about what a sentence is about, for _alike().
_COMMON = frozenset(
    "said that this with from have will were been they them their there about "
    "concluded what when which would should could into than then also".split()
)


def _about(text: str, ids: set[str]) -> set[str]:
    found = set(re.findall(r"[^\W\d_]{4,}", text.casefold()))
    for person in ids:
        found -= set(re.findall(r"[^\W\d_]{4,}", person.casefold()))
    return found - _COMMON


def _alike(fact: str, row: str, ids: set[str]) -> bool:
    """True when two sentences share enough of their words to be about the
    same thing. It guards `same_as`: a model that points one person's line at
    another row must not confirm that row."""
    one, other = _about(fact, ids), _about(row, ids)
    small = min(len(one), len(other))
    return small > 0 and len(one & other) >= max(2, small // 2)


def _said_in(sentence: str, spoken: str, ids: set[str]) -> bool:
    """True when the words of a sentence show up in what a person said, by
    the first letters of each word so "resized" meets "resize". It is how a
    thing the assistant said by itself is told from a thing a person said.
    With no word to go by on either side there is nothing to check."""
    one = {word[:4] for word in _about(sentence, ids)}
    other = {word[:4] for word in _about(spoken, ids)}
    if not one or not other:
        return True
    return len(one & other) >= min(2, len(one), len(other))


def _who(value, speakers: set[str]) -> str | None:
    """The id in `speakers` an answer names: the id itself, or the one id
    written out inside it ("Dana Reyes (U1)"), else None."""
    if not isinstance(value, str):
        return None
    if value in speakers:
        return value
    inside = [
        who
        for who in speakers
        if re.search(rf"(?<![\w@.:-]){re.escape(who)}(?![\w@-])", value)
    ]
    return inside[0] if len(inside) == 1 else None


def parse(
    reply: str, lines: list[dict], known: list[dict] | None = None
) -> tuple[list[dict], bool]:
    """(keeps, readable) from the model's answer. Each keep is {"fact",
    "weight", "speaker", "own", "people", "same_as", "settle", "retire"}.

    The answer is checked, never trusted. A weight that is not one of the
    three drops the item. `speaker` and `people` are only ids that speak in
    `lines`, and what a person is said to have said must share words with
    their own lines: the assistant repeating its memory is not a person saying
    it again. `same_as` is only a row that was shown, that the person's lines
    bear out, and that shares the sentence's words when a sentence is given.
    The agent's own conclusion is medium whatever the answer says, and names
    no speaker. A name a line carries for its speaker ("name") is no more a
    word of the sentence than the id is.

    Nothing is kept from a program's lines (people.is_agent), and no
    conclusion that rests on one or that was reached where a program spoke
    and no person is named for it. What a program asked the remember tool to
    keep is a "new" row like any other.

    A row the remember tool saved during these lines ("new") is a person's
    statement: `settle` is set, so the store gives it this weight, and a
    sentence that says the same as such a row is that row, not a second one.
    One row is answered for once. `retire` is set, and nothing else, when
    the answer says such a row holds a secret; said of any other row, or of
    a new sentence, it keeps nothing. An answer that is not a JSON list keeps
    nothing and reads as not readable."""
    found = _json_list(reply)
    if found is None:
        return [], False
    said: dict[str | None, list[str]] = {}
    for line in lines:
        if line.get("role") == "user":
            said.setdefault(line.get("who") or None, []).append(str(line.get("text") or ""))
    speakers = {who for who in said if who}
    programs = {who for who in speakers if is_agent(who)}
    # Ids and names: who said a thing is not what it is about.
    named = speakers | {
        clean_name(line.get("name"))
        for line in lines
        if line.get("role") == "user" and line.get("who") and line.get("name")
    }
    everyone = " ".join(text for texts in said.values() for text in texts)
    shown = {row["id"]: row for row in (known or [])[:KNOWN_LIMIT]}
    answered: set[int] = set()
    keeps: list[dict] = []
    for item in found:
        if len(keeps) >= KEEPS_LIMIT:
            break
        if not isinstance(item, dict):
            continue
        # A model sometimes copies the memory list's "#12 " in front of the
        # fact, or with `same_as` writes "#12" or a word where the sentence
        # goes. Under three words is no sentence.
        fact = re.sub(r"^#\d+\s+", "", " ".join(str(item.get("fact") or "").split()))[:FACT_LIMIT]
        if len(fact.split()) < 3:
            fact = ""
        weight = item.get("weight")
        own = item.get("own") is True
        who = _who(item.get("who"), speakers)
        people = item.get("people") if isinstance(item.get("people"), list) else []
        people = [person for person in (_who(one, speakers) for one in people) if person]
        same_as = item.get("same_as")
        row = shown.get(same_as) if type(same_as) is int else None
        if row is not None and row.get("new"):
            own = False
        elif own:
            if programs and (not people or any(person in programs for person in people)):
                continue  # it may rest on what a program said
            if row is not None and not (fact and _alike(fact, row["content"], named)):
                row = None
        else:
            if speakers and who is None:
                continue  # nobody by that id spoke in these lines
            if who in programs:
                continue  # a program said it; no person did
            spoken = " ".join(said[who]) if who else everyone
            if row is not None and not (
                _said_in(row["content"], spoken, named)
                and (not fact or _alike(fact, row["content"], named))
            ):
                row = None
            if row is None and fact:
                if not _said_in(fact, spoken, named):
                    continue  # the assistant said it; no person did
                row = next(
                    (
                        saved
                        for saved in shown.values()
                        if saved.get("new") and _alike(fact, saved["content"], named)
                    ),
                    None,
                )
        if row is not None and row["id"] in answered:
            continue
        if weight == SECRET:
            if row is not None and row.get("new"):
                answered.add(row["id"])
                keeps.append(
                    {
                        "fact": "",
                        "weight": SECRET,
                        "speaker": None,
                        "own": False,
                        "people": [],
                        "same_as": row["id"],
                        "settle": False,
                        "retire": True,
                    }
                )
            continue
        if row is not None and (not fact or row.get("new")):
            fact = row["content"]
        if not fact or weight not in WEIGHTS:
            continue
        if row is not None:
            answered.add(row["id"])
        keeps.append(
            {
                "fact": fact,
                "weight": MEDIUM if own else weight,
                "speaker": None if own else who,
                "own": own,
                "people": people if own else [],
                "same_as": row["id"] if row is not None else None,
                "settle": bool(row is not None and row.get("new")),
                "retire": False,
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
    store,
    llm,
    conversation: str,
    *,
    agent: str,
    owner: str | None = None,
    room: int | None = None,
    limited: bool = False,
) -> dict:
    """One pass over a recorded conversation: read the lines the filter has
    not seen, ask about them when a person said something, keep what comes
    back, and mark the conversation read up to there. `store` has
    `unfiltered`, `known_to`, `keep` and `filtered` (protocols card), and
    may have `retire`: without it a row that holds a secret is left. With it
    the row goes, and the lines of this pass are blanked in the record.

    Returns {"lines", "asked", "readable", "outcomes", "response"}: how many
    new lines there were, whether a model was asked, whether its answer could
    be read, the store's outcome for each thing kept, and the model's response
    (None when it was not asked). `room` is how many things may still be kept
    today; what does not fit is left out, and a row to take out always is.
    An answer that could not be read still marks
    the lines read: the same lines would only fail the same way. A failed
    model call or write raises before the mark, so those lines are asked about
    again.

    `limited` says the bundle lists `memory.trusted`. A thing is then kept
    with `top=False` unless the person who said it is one the store read as
    on the list in this conversation (`unfiltered`'s "trusted"); the agent's
    own conclusion, unless every person it rests on is."""
    new = await store.unfiltered(conversation, owner=owner)
    lines, through = new["lines"], new["through"]
    trusted = set(new.get("trusted") or []) if limited else None
    result = {"lines": len(lines), "asked": False, "readable": True, "outcomes": []}
    result["response"] = None
    if through is None:
        return result
    if worth_asking(lines):
        people = sorted({line["who"] for line in lines if line["role"] == "user" and line["who"]})
        known = await store.known_to(
            people, conversation=conversation, owner=owner, since=new.get("since")
        )
        keeps, readable, response = await ask(llm, lines, agent=agent, known=known)
        result.update(asked=True, readable=readable, response=response)
        retire = getattr(store, "retire", None)
        for keep in keeps:
            if keep["retire"]:
                if retire is not None:
                    gone = await retire(
                        keep["same_as"], conversation=conversation, owner=owner, through=through
                    )
                    result["outcomes"].append(gone["outcome"])
                continue
            if room is not None:
                if room <= 0:
                    continue
                room -= 1
            held = {}
            if trusted is not None:
                said_by = keep["people"] if keep["own"] else [keep["speaker"]]
                if not said_by or not all(who in trusted for who in said_by):
                    held["top"] = False
            kept = await store.keep(
                keep["fact"],
                weight=keep["weight"],
                speaker=keep["speaker"],
                own=keep["own"],
                people=keep["people"],
                conversation=conversation,
                owner=owner,
                same_as=keep["same_as"],
                settle=keep["settle"],
                **held,
            )
            result["outcomes"].append(kept["outcome"])
    saved = sum(outcome not in NOT_KEPT for outcome in result["outcomes"])
    await store.filtered(conversation, through, owner=owner, kept=saved)
    return result


@dataclass
class _Waiting:
    """One conversation with lines the lane has not read."""

    lines: int
    last: float  # when it last grew
    read: float  # when it was last read, or first noted
    tries: int = 0
    again: float | None = None  # a failed pass is tried again at this time
    now: bool = False  # the remember tool saved in it: read without waiting


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


class Lane:
    """The filter's background lane: one per agent, one conversation at a time.

    The Agent calls note() after it records a turn; the reply is already
    sent, and nothing here is awaited by a task. A conversation is read when
    it is due (see DUE_LINES), at once when the remember tool saved in the
    turn, by read_conversation(). The store's FILTER_ROW
    says how far each conversation was read, so a restart never asks about the
    same lines twice; lines that were waiting when the process stopped are
    read with the conversation's next turn, or sooner when the upkeep timer
    (memory/upkeep.py, `memory.upkeep`) finds them unread and notes them here.

    `emit(kind, **fields)` gets "filter_read", "filter_error" and
    "filter_ceiling". Nothing here raises into the Agent."""

    def __init__(
        self,
        store,
        llm,
        *,
        agent: str,
        emit=None,
        due_lines: int = DUE_LINES,
        due_seconds: float = DUE_SECONDS,
        quiet_seconds: float = QUIET_SECONDS,
        calls_per_day: int = CALLS_PER_DAY,
        keeps_per_day: int = KEEPS_PER_DAY,
        clock=time.monotonic,
        today=_today,
        limited: bool = False,
    ):
        self.store = store
        self.llm = llm
        self.agent = agent
        self.limited = limited
        self.emit = emit or (lambda kind, **fields: None)
        self.due_lines = due_lines
        self.due_seconds = due_seconds
        self.quiet_seconds = quiet_seconds
        self.calls_per_day = calls_per_day
        self.keeps_per_day = keeps_per_day
        self.clock = clock
        self.today = today
        self.calls = 0
        self.keeps = 0
        self._day = today()
        self._told = False  # the ceiling was logged today
        self._waiting: dict[tuple[str, str | None], _Waiting] = {}
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None

    def note(
        self,
        conversation: str,
        *,
        owner: str | None = None,
        lines: int = 2,
        saved: bool = False,
    ) -> None:
        """A recorded conversation grew by `lines`. `saved` says the remember
        tool saved something in that turn: the conversation is read without
        waiting. Call from the event loop."""
        now = self.clock()
        waiting = self._waiting.get((conversation, owner))
        if waiting is None:
            waiting = self._waiting[(conversation, owner)] = _Waiting(0, now, now)
        waiting.lines += lines
        waiting.last = now
        waiting.now = waiting.now or saved
        if self._task is None or self._task.done():
            # An empty context: the lane is no part of the task that woke it,
            # so what it emits is not counted as that task's.
            self._task = asyncio.create_task(self._run(), context=contextvars.Context())
        self._wake.set()

    def waiting(self) -> list[tuple[str, str | None]]:
        """The (conversation, owner) of each conversation with lines this
        lane has still to read."""
        return list(self._waiting)

    def has_room(self) -> bool:
        """False once today's ceiling is reached: nothing noted now would be
        read today."""
        return self._room()

    async def aclose(self) -> None:
        """Stop the lane. Lines not read yet stay unread in the store."""
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    def _due_at(self, waiting: _Waiting) -> float:
        if waiting.again is not None:
            return waiting.again
        if waiting.now:
            return waiting.last
        quiet = waiting.last + self.quiet_seconds
        if waiting.lines >= self.due_lines:
            return min(quiet, waiting.read + self.due_seconds)
        return quiet

    async def _run(self) -> None:
        while self._waiting:
            at, key = min((self._due_at(w), key) for key, w in self._waiting.items())
            wait = at - self.clock()
            if wait > 0:
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=wait)
                except TimeoutError:
                    pass
                continue
            try:
                await self._read(key)
            except Exception:  # the lane outlives anything a pass can do
                log.warning("the memory filter's pass failed", exc_info=True)
                self._waiting.pop(key, None)

    def _room(self) -> bool:
        """False once today's ceiling is reached; said once a day."""
        day = self.today()
        if day != self._day:
            self._day, self.calls, self.keeps, self._told = day, 0, 0, False
        if self.calls < self.calls_per_day and self.keeps < self.keeps_per_day:
            return True
        if not self._told:
            self._told = True
            log.warning(
                "the memory filter reached today's ceiling (%d questions, %d rows kept); "
                "new lines wait unread until tomorrow",
                self.calls,
                self.keeps,
            )
            self.emit("filter_ceiling", calls=self.calls, keeps=self.keeps)
        return False

    async def _read(self, key: tuple[str, str | None]) -> None:
        conversation, owner = key
        waiting = self._waiting[key]
        if not self._room():
            # Unread in the store, so the conversation's next turn on a later
            # day picks the lines up, or the upkeep timer does.
            del self._waiting[key]
            return
        noted = waiting.lines
        waiting.now = False  # a save while this pass runs sets it again
        try:
            result = await read_conversation(
                self.store,
                self.llm,
                conversation,
                agent=self.agent,
                owner=owner,
                room=self.keeps_per_day - self.keeps,
                limited=self.limited,
            )
        except Exception as exc:
            # The model was most likely asked; count it, so a failing model
            # cannot be asked without end.
            self.calls += 1
            waiting.tries += 1
            log.warning("the memory filter could not read a conversation", exc_info=True)
            self.emit("filter_error", error=str(exc), tries=waiting.tries)
            if waiting.tries >= TRIES:
                del self._waiting[key]
            else:
                waiting.again = self.clock() + self.due_seconds
            return
        outcomes = result["outcomes"]
        kept = sum(outcome not in NOT_KEPT for outcome in outcomes)
        response = result["response"]
        self.calls += 1 if result["asked"] else 0
        self.keeps += kept
        self.emit(
            "filter_read",
            lines=result["lines"],
            asked=result["asked"],
            readable=result["readable"],
            kept=kept,
            refused=outcomes.count("refused"),
            retired=outcomes.count("retired"),
            input_tokens=getattr(response, "input_tokens", 0) or 0,
            output_tokens=getattr(response, "output_tokens", 0) or 0,
        )
        if waiting.lines > noted:
            # It grew while it was read: wait for it to be due again.
            waiting.lines -= noted
            waiting.read, waiting.tries, waiting.again = self.clock(), 0, None
        else:
            del self._waiting[key]

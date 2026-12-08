"""techne-backed personal memory behind the MemoryStore seam.

techne (github.com/tenishai/techne) installs from the tenish index as
tenish-techne. Recall and publish failures degrade to no memories and no
publish — a broken memory backend must never take the agent down.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
from collections.abc import Iterable
from datetime import UTC, date, datetime
from pathlib import Path

from daedalus.memory import secret
from daedalus.memory.people import clean_name, is_agent, shown

log = logging.getLogger(__name__)

# techne.api.recall only slices its result to `limit`; this keeps all of it.
_ALL_ROWS = 1000

# techne's observations have a tool_name and no speaker field (techne#865), so a
# recorded turn (#192) says who spoke in the names below and, for a person, in a
# first line of the content.
PERSON_ROW = "user_prompt"
REPLY_ROW = "assistant_reply"
SPEAKER_PREFIX = "speaker: "

# What a person asked the agent to remember (#316): a `fact` row at techne's top
# confidence, whose `source` says a person said it and whose tags name each
# person who did. techne's `written_by` column means the instance that pushed a
# row to a shared store, so the speaker is a tag and that column is left alone.
REMEMBER_SOURCE = "person"
SPEAKER_TAG = "speaker:"
# What the filter kept from a conversation (#316, second part): a `fact` row at
# the weight the filter gave it. A person's statement has `source` conversation
# and the speaker's tag; the agent's own conclusion has `source` agent, the tag
# `own`, and a `from:` tag for each person it rests on, so it is never read as
# something a person told the agent.
KEPT_SOURCE = "conversation"
OWN_SOURCE = "agent"
OWN_TAG = "own"
FROM_TAG = "from:"
# The row that says how far the filter has read a conversation, so a restart
# does not ask about the same lines twice. Its content is "through <row id>".
FILTER_ROW = "daedalus.filter"
_STEP_UP = {"low": "medium", "medium": "high", "high": "high"}
# How many search hits are compared with a statement before it is written.
_SAME_FACT_ROWS = 10
# reading() (#315): how many of one person's rows are ranked, and how many search
# rows are fetched for each one kept, since some are left out after the search.
_PERSON_ROWS = 200
_PERSON_KEPT = 20
_SEARCH_SPARE = 4
# lookup() (#315 item 5). Kept rows and rows of conversation handed back; rows
# fetched from a search before the window and the viewer are applied; the newest
# kept rows read when only a window is given; the observations read for a
# window, newest first (techne's deed log, about 3 ms for 1,000: a window is
# reached only as far back as this many rows go, until techne can window a
# search itself); and how many conversations are opened to see who took part.
_LOOKUP_KEPT = 8
_LOOKUP_SAID = 40
_LOOKUP_SPARE = 40
_LOOKUP_LISTED = 200
_LOOKUP_LOG_ROWS = 20000
_LOOKUP_SESSIONS = 40
# session_id() with an owner: the digest that keeps one caller's conversations
# apart from another's.
_OWNED_SESSION = re.compile(r"daedalus:[0-9a-f]{16}:")
# The upkeep pass (#315). What retire() leaves of a secret: the hash of the
# statement, so the same words are refused when they come again. The newest
# _RETIRED_HELD are held, in techne's own key-value table.
RETIRED_STATE = "daedalus.retired"
_RETIRED_HELD = 500
# Where the pass keeps its own mark between runs: the last retire proposal it
# looked at.
UPKEEP_STATE = "daedalus.upkeep"
# A person's line counts as left unread once it is this old: the filter's own
# lane reads a turn within a minute or two.
UNREAD_AFTER_SECONDS = 300.0
# How many live facts one pass compares for repeats, newest first; how old a
# row must be before it is merged, and a retire proposal before it is settled,
# in days; and how many rows a search or a lookup found wait to be re-confirmed.
_REPEAT_ROWS = 2000
_SETTLED_DAYS = 1
_USED_HELD = 500
_WEIGHTS = ("low", "medium", "high")
# Who the store has heard from: the name the transport gave for an id, and the
# other ids the same sender is known by (the email beside a Slack id). Rows
# and recorded lines keep the transport's own id; this ties the ids together
# at a read, so nothing is filed again when a second id is learned. Held in
# techne's key-value table, the newest _PEOPLE_HELD senders.
PEOPLE_STATE = "daedalus.people"
_PEOPLE_HELD = 2000
# How many ids one sender is followed through.
_IDS_FOLLOWED = 8


def _normal(text: str) -> str:
    """A statement as it is compared before a write: case, runs of spaces and
    the closing punctuation do not make it a different statement."""
    return " ".join(text.casefold().split()).rstrip(" .!?")


def _no_secrets(text: str) -> str:
    """`text` as the store may hold it: what techne redacts as a credential,
    and the value of a secret said in a sentence (memory/secret.py), which
    techne does not see."""
    from techne.core.redaction import redact_credentials

    return secret.redact(redact_credentials(text))


def _tags(value: str | None) -> list[str]:
    return [tag.strip() for tag in (value or "").split(",") if tag.strip()]


def speaker_tag(speaker: str | None) -> str:
    """The tag a kept row names a person by, or "" without one. A comma or a
    space in the id would split the tag, so both are taken out."""
    return f"{SPEAKER_TAG}{''.join(speaker.replace(',', ' ').split())}" if speaker else ""


def _speakers(tags: str | None) -> list[str]:
    return [tag[len(SPEAKER_TAG) :] for tag in _tags(tags) if tag.startswith(SPEAKER_TAG)]


def _said(row: dict) -> tuple[str, str | None, str] | None:
    """(role, sender, text) for an observation that is a person's message or a
    reply, as record_turn wrote it, else None (a tool call, a note)."""
    name, content = row.get("tool_name"), str(row.get("content") or "")
    if name == REPLY_ROW:
        return "agent", None, content
    if name != PERSON_ROW:
        return None
    if content.startswith(SPEAKER_PREFIX):
        speaker, _, said = content[len(SPEAKER_PREFIX) :].partition("\n")
        return "user", speaker, said
    return "user", None, content


def _read_through(rows: list[dict]) -> int:
    """The id of the last line the filter marked as read in these rows of one
    conversation, 0 when it has read none."""
    read = 0
    for row in rows:
        if row.get("tool_name") == FILTER_ROW:
            found = re.search(r"through (\d+)", str(row.get("content") or ""))
            read = max(read, int(found.group(1))) if found else read
    return read


def _in_order(rows: list[dict]) -> list[dict]:
    # techne's timestamp counts whole seconds; the row id settles the order
    # inside one.
    return sorted(rows, key=lambda row: (str(row.get("timestamp") or ""), int(row.get("id") or 0)))


def _in_window(when, since: str | None, until: str | None) -> bool:
    """True when the day of `when` (a techne timestamp, UTC) is inside the
    window; either end may be open. Days are YYYY-MM-DD, so text compares."""
    day = str(when or "")[:10]
    if not day:
        return not (since or until)
    return (not since or day >= since) and (not until or day <= until)


def _topic_score(topic: str):
    """A function scoring a text against `topic`'s words, as (words found,
    short words found), or None for a topic with no words. A word of three
    letters or more counts wherever it appears ("monitor" in "monitors"); a
    number counts as a whole word; a shorter word ("A" in "monitor A") only
    breaks ties between texts a longer word found."""
    tokens = set(re.findall(r"\w+", topic.casefold()))
    if not tokens:
        return None
    long = {token for token in tokens if len(token) > 2 and not token.isdigit()}
    numbers = {token for token in tokens if token.isdigit()}
    short = tokens - long - numbers

    def score(text: str) -> tuple[int, int]:
        text = text.casefold()
        found = set(re.findall(r"\w+", text))
        strong = sum(word in text for word in long) + len(numbers & found)
        weak = len(short & found)
        # A topic of short words alone ("A B") is matched on them.
        return (strong, weak) if long or numbers else (weak, 0)

    return score


class Recorded(str):
    """A recorded conversation as the store names it, for a caller that was
    not in it. unread() hands these out; every method that takes a
    conversation takes one in its place, with no owner."""


def session_id(conversation: str, owner: str | None = None) -> str:
    """The techne session one conversation is recorded under. techne stores the
    id verbatim and asks the caller to namespace it. The verified sub rides in
    as a fixed-length digest for the reason the journal keys on it (#212): the
    contextId is the caller's choice, so without it another sub could reuse the
    id and write into this caller's conversation. A Recorded is that session
    already."""
    if isinstance(conversation, Recorded):
        return str(conversation)
    if not owner:
        return f"daedalus:{conversation}"
    return f"daedalus:{hashlib.sha256(owner.encode()).hexdigest()[:16]}:{conversation}"


class TechneMemoryStore:
    """recall() = this agent's live knowledge (techne search, soft-archived rows left
    out, #233), then the rows techne.api.recall finds in other stores: installed recall
    sources and federated stores, so a fact another agent published comes back through
    the team pool (#228). commit() =
    techne.knowledge.store; publish() = techne.api.publish, called once at task end,
    which sends knowledge carrying one of techne's `archivist_publish_tags` and does
    nothing when that list is empty. The agent never knows techne exists.

    techne's config comes from `home` when given (the bundle's memory.home), else
    from TECHNE_HOME, as for any techne process. `use_vectors` applies to this
    agent's own knowledge search, as before #228.

    record_turn() = one techne session per conversation, one observation per
    person's message, tool call and reply, then techne's checkpoint pass (#192).
    The Agent calls it after a completed task when the bundle says
    `memory.record_turns: true`.

    remember() = keep what a person asked the agent to remember, after checking
    the store for the same statement (#316). The `memory.remember` tool calls it.

    conversation() = a recorded conversation read back as its messages, for a
    transport that lost its own copy in a restart (#310).

    lookup() = what was kept, and what was said in the asker's own earlier
    conversations, about a topic, inside a window of days, or both (#315). The
    `memory.lookup` tool calls it.

    reading() = what a turn reads when the bundle says `memory.weighted: true`
    (#315): the rows kept at top confidence, the rows the person speaking told
    the agent, and the search hits without another person's low-confidence rows.

    unread() = the recorded conversations with a person's lines the filter has
    not read, and maintain() = one upkeep pass with no model call: the closing
    pass for conversations gone quiet, rows that say the same words merged,
    rows that were found re-confirmed, old retire proposals settled (#315).
    The upkeep timer (memory/upkeep.py) calls both when the bundle says
    `memory.upkeep: true`.
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        use_vectors: bool = True,
        *,
        home: str | Path | None = None,
        recall_sources: list[str] | None = None,
    ):
        self.use_vectors = use_vectors
        self.home = Path(home).expanduser() if home else None
        # The bundle's memory.recall_sources (#265): installed `techne.recall_sources`
        # entry points this agent may consult, by name. Added to techne's
        # recall.allowed_sources in memory on every config load; the memory volume
        # is never written for it.
        self.recall_sources = [str(name) for name in (recall_sources or [])]
        if db_path is None:
            from techne.config import techne_home

            db_path = (self.home or techne_home()) / "techne.db"
        self.db_path = Path(db_path)
        # Rows a search or a lookup returned since the last upkeep pass, which
        # re-confirms them so a fact in use does not fade (#315).
        self._used: set[int] = set()
        # The people list (PEOPLE_STATE), read once and replaced whole at a
        # write: one process writes a store.
        self._people: dict | None = None
        # Rows were written since vectors were last filled in (_fill_vectors).
        self._unfilled = False
        self._vector_lock = threading.Lock()

    def _note_used(self, row_id) -> None:
        if row_id is not None and len(self._used) < _USED_HELD:
            self._used.add(int(row_id))

    def _config(self):
        from techne.config import Config

        cfg = Config.load(self.home / "config.yaml" if self.home else None)
        cfg.db_path = self.db_path
        if self.recall_sources:
            allowed = list(cfg.recall.allowed_sources)
            cfg.recall.allowed_sources = allowed + [
                name for name in self.recall_sources if name not in allowed
            ]
        return cfg

    def _capture_config(self):
        """techne's config for recording a turn, changed in memory only. Recording
        calls no model and sends nothing out of this store: reflection and the
        model-backed thread detector stay off whatever the home's config.yaml
        says, and with no sync adapter techne queues no thread summary for
        another store. `standalone` is the name techne has for a host that is
        not a coding tool."""
        cfg = self._config()
        cfg.platform = "standalone"
        cfg.sync.adapter = "noop"
        cfg.reflect.enabled = False
        cfg.threads.detector = "heuristic"
        cfg.threads.summarizer = "heuristic"
        return cfg

    async def record_turn(
        self, conversation: str, rows: list[dict], *, owner: str | None = None
    ) -> None:
        """Record one turn (daedalus.memory.turns.turn_rows) under the
        conversation's techne session. Raises on failure; the Agent reports it
        and the task still completes."""
        await asyncio.to_thread(self._record_turn, conversation, rows, owner)

    def _record_turn(self, conversation: str, rows: list[dict], owner: str | None) -> None:
        from techne.core.state import record_observation
        from techne.lifecycle import (
            MODE_CHECKPOINT,
            init_session_for_external_id,
            run_session_end,
        )

        cfg = self._capture_config()
        session = init_session_for_external_id(cfg, session_id(conversation, owner))
        for row in rows:
            content = row["text"]
            if row["kind"] == "person":
                name = PERSON_ROW
                if row.get("speaker"):
                    content = f"{SPEAKER_PREFIX}{row['speaker']}\n{content}"
            elif row["kind"] == "reply":
                name = REPLY_ROW
            else:
                name = row.get("tool") or "tool"
            # techne redacts credentials at this write; a secret said in a
            # sentence is taken out here first.
            record_observation(cfg, session, secret.redact(content), tool_name=name)
        try:
            self._note_people(rows)
        except Exception:
            log.warning("keeping who spoke in the people list failed", exc_info=True)
        # A chat has no clear end, so the session is never closed here: the
        # checkpoint pass keeps its threads current and leaves it open.
        run_session_end(cfg, session, mode=MODE_CHECKPOINT)

    def _directory(self) -> dict:
        """The people list: {id, case folded: {"id", "name", "also"}}, where
        "also" is the other ids, case folded, the same sender is known by."""
        if self._people is None:
            from techne.core.database import connect
            from techne.core.extension_state import get_state

            held: dict = {}
            if self.db_path.exists():
                conn = connect(self.db_path)
                try:
                    held = (get_state(conn, PEOPLE_STATE) or {}).get("people") or {}
                finally:
                    conn.close()
            self._people = held if isinstance(held, dict) else {}
        return self._people

    def _note_people(self, rows: list[dict]) -> None:
        """Keep the name and the other ids a turn's rows give for who spoke
        (turns.turn_rows: "name", "also"). One small write, only when a row
        says something the list does not hold."""
        from techne.core.database import connect
        from techne.core.extension_state import set_state

        held = self._directory()
        new: dict | None = None
        for row in rows:
            who = row.get("speaker")
            if row.get("kind") != "person" or not who:
                continue
            name = clean_name(row.get("name"))
            ids = [str(who), *(str(other) for other in row.get("also") or [] if other)]
            for one in ids:
                key = one.casefold()
                others = {other.casefold() for other in ids} - {key}
                if not name and not others:
                    continue
                was = (held if new is None else new).get(key) or {}
                entry = {
                    "id": was.get("id") or one,
                    "name": name or was.get("name") or "",
                    "also": sorted(set(was.get("also") or []) | others),
                }
                if entry != was:
                    new = dict(held if new is None else new)
                    new.pop(key, None)  # the newest sender is the last one dropped
                    new[key] = entry
        if new is None:
            return
        while len(new) > _PEOPLE_HELD:
            new.pop(next(iter(new)))
        conn = connect(self.db_path)
        try:
            set_state(conn, PEOPLE_STATE, {"people": new})
        finally:
            conn.close()
        self._people = new

    def _ids(self, speaker: str | None) -> list[str]:
        """Every id `speaker` is known by, case folded, their own first."""
        if not speaker:
            return []
        held = self._directory()
        ids = [speaker.casefold()]
        for one in ids:
            if len(ids) >= _IDS_FOLLOWED:
                break
            for other in (held.get(one) or {}).get("also") or []:
                if other not in ids:
                    ids.append(other)
        return ids[:_IDS_FOLLOWED]

    def _their_tags(self, speaker: str | None) -> set[str]:
        """The tags, case folded, a row may name `speaker` by."""
        return {speaker_tag(one).casefold() for one in self._ids(speaker)}

    def _name(self, speaker: str | None) -> str | None:
        """The name the transport gave for `speaker`, under any of their ids."""
        held = self._directory()
        for one in self._ids(speaker):
            name = (held.get(one) or {}).get("name")
            if name:
                return name
        return None

    def _shown(self, speaker: str) -> str:
        """How `speaker` reads in a prompt (people.shown), with their name."""
        return shown(speaker, self._name(speaker))

    def _named(self, row: dict) -> dict:
        """`row` with "people" beside its "speakers" when that says more than
        the ids do: a name the store knows, or that the speaker is a program."""
        labels = [self._shown(one) for one in row.get("speakers") or []]
        if labels != (row.get("speakers") or []):
            row["people"] = labels
        return row

    def _fill_vectors(self, *, always: bool = False) -> int:
        """Give the rows written since the last fill their vectors, so a row
        is found by meaning as soon as it is kept and not only after the next
        start. techne writes a row without one and fills them in as a batch;
        this runs that batch, with the model already on the volume and never a
        download. Returns how many kept rows got a vector. Never raises: a
        row without a vector is still found by its words."""
        if not self.use_vectors or not (always or self._unfilled):
            return 0
        from techne.core import search

        with self._vector_lock:
            self._unfilled = False
            try:
                done = search.backfill_vectors(self.db_path, allow_download=False)
            except Exception:
                self._unfilled = True
                log.warning("filling in vectors for new rows failed", exc_info=True)
                return 0
        return int(done.get("knowledge") or 0)

    async def conversation(self, conversation: str, *, owner: str | None = None) -> dict | None:
        """The conversation record_turn recorded under this id, as
        {"history": [{"role", "text"[, "sender"]}], "followed": bool,
        "created_at": str}, or None when nothing was recorded. The shape is the
        journal's (memory/journal.py `load`), so a transport reads either.

        Only what people said and what the agent answered come back; tool
        calls stay in the store. The text is what techne kept, so a credential
        it redacted at the write stays redacted. Raises on failure; the
        transport treats that as nothing found."""
        return await asyncio.to_thread(self._conversation, conversation, owner)

    def _conversation(self, conversation: str, owner: str | None) -> dict | None:
        from techne.core.state import get_observations

        from daedalus.memory.turns import FOLLOWED_ROW

        if not self.db_path.exists():
            return None
        rows = _in_order(get_observations(self.db_path, session_id(conversation, owner)))
        history: list[dict] = []
        followed = False
        for row in rows:
            if row.get("tool_name") == FOLLOWED_ROW:
                followed = True
            said = _said(row)
            if said is None:
                continue
            role, sender, text = said
            entry = {"role": role, "text": text}
            if sender:
                entry["sender"] = sender
            history.append(entry)
        if not history:
            return None
        return {
            "history": history,
            "followed": followed,
            "created_at": str(rows[-1].get("timestamp") or ""),
        }

    async def lookup(
        self,
        topic: str = "",
        *,
        since: str | None = None,
        until: str | None = None,
        speaker: str | None = None,
        conversation: str | None = None,
        owner: str | None = None,
    ) -> dict:
        """What the store holds about `topic`, inside the days `since` to
        `until` (YYYY-MM-DD, UTC, either may be None), for the person asking, as
        {"kept": [{"content", "when", "speakers"[, "people"]}], "said":
        [{"conversation", "when", "role", "who", "text"[, "name"]}], "partial":
        bool}. `people` is `speakers` as each reads in a prompt, there when the
        store knows a name or the speaker is a program; a person is matched
        under every id they are known by.

        kept: live knowledge rows the topic finds (the newest rows when only a
        window is given), kept or last confirmed inside the window. Another
        person's low-confidence row is left out, as in reading().
        said: what people said and what was answered in recorded conversations
        `speaker` took part in, under the same `owner`, in time order inside
        each conversation. `conversation`, the one being answered, is left out:
        the model already has it. A hit comes with the other half of its
        exchange. With a window the rows of those days are read first and the
        topic's words are matched inside them, so newer rows on the same topic
        cannot crowd the window out. Without a window techne's keyword search
        finds the rows. `partial` says not everything in reach was read: the
        window holds more rows, or more conversations, than one lookup opens.

        Raises on failure; the tool reports it, so a store that could not be
        read is never taken for "nothing was said". No model is called."""
        return await asyncio.to_thread(
            self._lookup, topic, since, until, speaker, conversation, owner
        )

    def _lookup(
        self,
        topic: str,
        since: str | None,
        until: str | None,
        speaker: str | None,
        conversation: str | None,
        owner: str | None,
    ) -> dict:
        if not self.db_path.exists():
            return {"kept": [], "said": [], "partial": False}
        kept = self._kept_about(topic, since, until, speaker)
        current = session_id(conversation, owner) if conversation else None
        said, partial = self._said_about(topic, since, until, speaker, current, owner)
        return {"kept": kept, "said": said, "partial": partial}

    def _kept_about(
        self, topic: str, since: str | None, until: str | None, viewer: str | None
    ) -> list[dict]:
        from techne.core import knowledge, search

        if topic.strip():
            rows = search.search(
                self.db_path,
                topic,
                table="knowledge",
                limit=_LOOKUP_SPARE,
                use_vectors=self.use_vectors,
                include_archived=False,
            )
        elif since or until:
            rows = knowledge.list_entries(self.db_path, limit=_LOOKUP_LISTED)
        else:
            return []
        mine = self._their_tags(viewer)
        kept: list[dict] = []
        for row in rows:
            if len(kept) >= _LOOKUP_KEPT:
                break
            tags = _tags(row.get("tags"))
            said_by_others = any(tag.startswith(SPEAKER_TAG) for tag in tags)
            theirs = any(tag.casefold() in mine for tag in tags)
            if row.get("confidence") == "low" and said_by_others and not theirs:
                continue
            # search() clips a row and carries no created_at; read the row whole.
            full = knowledge.get(self.db_path, row["id"]) or row
            days = (full.get("created_at"), full.get("updated_at"))
            if (since or until) and not any(_in_window(day, since, until) for day in days if day):
                continue
            if not full.get("content"):
                continue
            self._note_used(row.get("id"))
            kept.append(
                self._named(
                    {
                        "content": full["content"],
                        "when": full.get("created_at") or full.get("updated_at"),
                        "speakers": _speakers(row.get("tags")),
                    }
                )
            )
        return kept

    def _said_about(
        self,
        topic: str,
        since: str | None,
        until: str | None,
        speaker: str | None,
        current: str | None,
        owner: str | None,
    ) -> tuple[list[dict], bool]:
        from techne.core import search
        from techne.core.state import deed_log, get_observations

        score = _topic_score(topic)
        partial = False
        known = set(self._ids(speaker))

        def asker(row: dict) -> bool:
            """A person's line the asker said, under any id they are known by.
            With no asker named, a line that names nobody."""
            said = _said(row)
            if said is None or said[0] != "user":
                return False
            return said[1] is None if speaker is None else (said[1] or "").casefold() in known

        if since or until:
            days = None
            if since:
                days = max(1, (datetime.now(UTC).date() - date.fromisoformat(since)).days + 1)
            log_rows = deed_log(self.db_path, since_days=days, limit=_LOOKUP_LOG_ROWS)
            # Newest first, and capped: a full read may have stopped short of
            # the window's first rows.
            partial = len(log_rows) >= _LOOKUP_LOG_ROWS
            scored = []
            for row in log_rows:
                said = _said(row)
                if said is None or not _in_window(row.get("timestamp"), since, until):
                    continue
                match = score(said[2]) if score else (0, 0)
                if score and not match[0]:
                    continue
                scored.append((match, row))
            # The best match first; with no topic, the days as they happened.
            if score:
                scored.sort(key=lambda pair: pair[0], reverse=True)
            else:
                scored.reverse()
            hits = [row for _, row in scored]
            # Conversations the asker is seen speaking in, inside what was just
            # read, are opened first: a busy agent's week is mostly other
            # people's, and only so many conversations are opened. The rest are
            # opened while there is room, for a conversation the asker spoke in
            # only before the window.
            theirs = {row.get("session_id") for row in log_rows if asker(row)}
            hits.sort(key=lambda row: row.get("session_id") not in theirs)
        elif score:
            theirs = set()
            hits = [
                row
                for row in search.search(
                    self.db_path,
                    topic,
                    table="observations",
                    limit=_LOOKUP_SPARE,
                    use_vectors=False,
                )
                if _said(row) is not None
            ]
        else:
            return [], False

        def mine(session: str) -> bool:
            if not session or session == current:
                return False
            if owner:
                return session.startswith(session_id("", owner))
            return session.startswith("daedalus:") and not _OWNED_SESSION.match(session)

        # A conversation is the asker's when they spoke in it. Each one is read
        # once, and the read also gives the other half of a hit's exchange.
        threads: dict[str, list[dict] | None] = {}

        def thread(session: str) -> list[dict] | None:
            nonlocal partial
            if session not in threads:
                if len(threads) >= _LOOKUP_SESSIONS:
                    # Not read. Said so only for a conversation known to be
                    # the asker's; the others were a look on the off chance.
                    partial = partial or session in theirs
                    return None
                rows = [
                    row
                    for row in _in_order(get_observations(self.db_path, session))
                    if _said(row) is not None
                ]
                threads[session] = rows if any(asker(row) for row in rows) else None
            return threads[session]

        picked: dict[str, set[int]] = {}
        count = 0
        for hit in hits:
            if count >= _LOOKUP_SAID:
                partial = True  # more matched than one lookup hands back
                break
            session = str(hit.get("session_id") or "")
            rows = thread(session) if mine(session) else None
            if not rows:
                continue
            ids = [int(row["id"]) for row in rows]
            if int(hit["id"]) not in ids:
                continue
            at = ids.index(int(hit["id"]))
            chosen = picked.setdefault(session, set())
            before = len(chosen)
            chosen.add(at)
            if rows[at]["tool_name"] == REPLY_ROW:
                # The messages this reply answered.
                back = at - 1
                while back >= 0 and rows[back]["tool_name"] == PERSON_ROW:
                    chosen.add(back)
                    back -= 1
            else:
                # The reply to this message, past anything else said before it.
                ahead = at + 1
                while ahead < len(rows) and rows[ahead]["tool_name"] == PERSON_ROW:
                    ahead += 1
                if ahead < len(rows):
                    chosen.add(ahead)
            count += len(chosen) - before

        # Conversations in the order they happened, whatever order found them.
        def first(item) -> tuple[str, int]:
            row = threads[item[0]][min(item[1])]
            return str(row.get("timestamp") or ""), int(row["id"])

        said: list[dict] = []
        for session, chosen in sorted(picked.items(), key=first):
            name = _OWNED_SESSION.sub("", session, count=1) if owner else session
            name = name.removeprefix("daedalus:")
            for at in sorted(chosen):
                row = threads[session][at]
                role, who, text = _said(row)
                line = {
                    "conversation": name,
                    "when": str(row.get("timestamp") or ""),
                    "role": role,
                    "who": who,
                    "text": text,
                }
                if who and self._name(who):
                    line["name"] = self._name(who)
                said.append(line)
        return said, partial

    async def remember(
        self,
        fact: str,
        *,
        speaker: str | None = None,
        conversation: str | None = None,
        owner: str | None = None,
        top: bool = True,
    ) -> dict:
        """Keep one statement a person asked the agent to remember. Returns
        {"id", "outcome"}: "saved" for a new row, "confirmed" when the same
        statement was already kept at top confidence, "raised" when it was kept
        lower and is now at the top, "refused" (id None) for a statement that
        was taken out of memory as a secret (retire()). Raises on failure; the
        tool reports it.

        The store is searched first, so saying the same thing twice never makes
        a second row. No model is called. A secret in the statement is not
        kept: its value is replaced before the write (techne's redaction,
        and memory/secret.py), and the result has "redacted": True.

        `top=False` says this person's words do not reach the top weight (the
        bundle's `memory.trusted` does not list them): a new row is kept at
        the middle weight, a row kept lower comes up to it, and a row already
        at the top is confirmed and otherwise left exactly as it is. A
        program's words (people.is_agent) are kept that way whatever `top`
        says."""
        return await asyncio.to_thread(self._remember, fact, speaker, conversation, owner, top)

    def _remember(
        self,
        fact: str,
        speaker: str | None,
        conversation: str | None,
        owner: str | None,
        top: bool = True,
    ) -> dict:
        said = fact.strip()
        fact = _no_secrets(said)
        kept = self._remembered(fact, speaker, conversation, owner, top and not is_agent(speaker))
        self._fill_vectors()
        return {**kept, "redacted": True} if fact != said else kept

    def _remembered(
        self,
        fact: str,
        speaker: str | None,
        conversation: str | None,
        owner: str | None,
        top: bool = True,
    ) -> dict:
        from techne.core import knowledge

        if self._was_retired(fact):
            return {"id": None, "outcome": "refused"}
        tag = speaker_tag(speaker)
        provenance = None
        if conversation:
            # The session build 1 records this conversation under (#192), so a
            # kept statement points at the turns it was said in.
            provenance = {
                "origin_source": REMEMBER_SOURCE,
                "origin_session": session_id(conversation, owner),
            }
        kept = self._same_fact(fact)
        weight = "high" if top else "medium"
        if kept is None:
            new = knowledge.store(
                self.db_path,
                fact,
                type="fact",
                tags=tag,
                confidence=weight,
                source=REMEMBER_SOURCE,
                provenance=provenance,
            )
            self._unfilled = True
            return {"id": new, "outcome": "saved"}
        tags = _tags(kept.get("tags"))
        was = kept.get("confidence")
        # Nothing to raise: the row is at the top, or as high as this person's
        # words go. A row at the top that somebody off the list says again is
        # confirmed and not given a new revision: a revision would be weighed
        # again by the filter, on the word of the person who repeated it.
        held = was == "high" or was == weight
        if held and (not tag or tag in tags or (not top and was == "high")):
            # Same statement, same person (or nobody named): the row stays as it
            # is and its confirmation date moves to now.
            knowledge.reaffirm(self.db_path, kept["id"])
            if kept.get("status") == "uncertain":
                knowledge.reconfirm(self.db_path, kept["id"])
            return {"id": kept["id"], "outcome": "confirmed"}
        # techne has no call that raises a row's confidence or adds a tag, so a
        # statement kept lower, or confirmed by someone new, becomes a new
        # revision in one transaction; the old row stays readable behind it.
        if tag and tag not in tags:
            tags.append(tag)
        new = knowledge.store(
            self.db_path,
            kept["content"],
            type="fact",
            tags=",".join(tags),
            confidence=weight,
            source=REMEMBER_SOURCE,
            provenance=provenance,
            supersedes=[kept["id"]],
        )
        self._unfilled = True
        return {"id": new, "outcome": "confirmed" if held else "raised"}

    def _same_fact(self, fact: str) -> dict | None:
        """The live `fact` row that already says this, or None. A statement is
        the same when its words are, whatever its case, spacing or closing
        punctuation; a rewording is not caught here. The lookup is techne's
        keyword search, never the vector search: no embedding is computed for a
        save. A failed lookup is logged and reads as no match, so a broken
        index costs a second row, not the person's statement."""
        from techne.core import knowledge, search

        # Credentials are redacted before a row is stored, so compare what
        # would be kept.
        want = _normal(_no_secrets(fact))
        try:
            rows = search.search(
                self.db_path,
                fact,
                table="knowledge",
                limit=_SAME_FACT_ROWS,
                use_vectors=False,
                include_archived=False,
                include_uncertain=True,
            )
            for row in rows:
                if row.get("knowledge_type") != "fact" or row.get("id") is None:
                    continue
                # search() clips a row to 500 characters; compare the whole row.
                full = knowledge.get(self.db_path, row["id"])
                if not full or full.get("superseded_by") is not None:
                    continue
                if _normal(full.get("content") or "") == want:
                    return {**full, "status": row.get("status")}
        except Exception:
            log.warning("looking for the same statement failed; saving it", exc_info=True)
        return None

    async def keep(
        self,
        fact: str,
        *,
        weight: str,
        speaker: str | None = None,
        own: bool = False,
        people: list[str] | None = None,
        conversation: str | None = None,
        owner: str | None = None,
        same_as: int | None = None,
        settle: bool = False,
        top: bool = True,
    ) -> dict:
        """Keep one thing the filter took from a conversation (#316), at
        `weight` (low, medium or high). Returns {"id", "outcome"}: "saved" for
        a new row, "raised" when the same statement was kept lower and is now
        higher, "confirmed" when nothing about its weight changed, "lowered"
        (only with `settle`), "refused" (id None) for a statement with a
        credential in it (techne's redaction, and memory/secret.py) or one
        that was taken out of memory as a secret (retire()).

        The store is checked first: `same_as` names the row the filter said
        this repeats, else the same words are looked for as in remember(). A
        statement said again never makes a second row, and goes one step up.
        `settle` says the `same_as` row was saved by the remember tool in the
        lines just read: it is not a repeat, and the row takes `weight` as it
        is, up or down. `own` marks the agent's own conclusion; `people` are
        the ids it rests on. Raises on failure; the filter logs it. No model
        is called.

        `top=False` says these words do not reach the top weight (the
        bundle's `memory.trusted` does not list who said them): a new row is
        kept at the middle weight at most, and saying a thing again brings it
        up to the middle and no further. A row already at the top stays
        there. With `settle`, a row the remember tool saved at the top was
        saved for a person on the list, and keeps the weight asked for.

        Nothing is kept from a program's lines (people.is_agent), nor a
        conclusion that rests on them: "refused". The one thing a program has
        kept is what it asked for through the remember tool, and that row is
        settled here like any other, never above the middle weight."""
        return await asyncio.to_thread(
            self._keep_and_fill,
            fact,
            weight,
            speaker,
            own,
            people or [],
            conversation,
            owner,
            same_as,
            settle,
            top,
        )

    def _keep_and_fill(self, *args) -> dict:
        kept = self._keep(*args)
        self._fill_vectors()
        return kept

    def _keep(
        self,
        fact: str,
        weight: str,
        speaker: str | None,
        own: bool,
        people: list[str],
        conversation: str | None,
        owner: str | None,
        same_as: int | None,
        settle: bool = False,
        top: bool = True,
    ) -> dict:
        from techne.core import knowledge

        fact = fact.strip()
        if weight not in _STEP_UP:
            raise ValueError(f"weight must be low, medium or high, not {weight!r}")
        program = is_agent(speaker) or any(is_agent(person) for person in people)
        top = top and not program
        asked = weight
        if not top and weight == "high":
            weight = "medium"
        if _no_secrets(fact) != fact or self._was_retired(fact):
            return {"id": None, "outcome": "refused"}
        if own:
            said_by = [OWN_TAG, *(f"{FROM_TAG}{speaker_tag(p)[len(SPEAKER_TAG):]}" for p in people)]
        else:
            said_by = [speaker_tag(speaker)] if speaker else []
        source = OWN_SOURCE if own else KEPT_SOURCE
        provenance = None
        if conversation:
            provenance = {
                "origin_source": source,
                "origin_session": session_id(conversation, owner),
            }
        kept = None
        if same_as is not None:
            row = knowledge.get(self.db_path, same_as)
            if row and row.get("type") == "fact" and row.get("superseded_by") is None:
                kept = row
        settle = settle and kept is not None
        if program and (own or not settle):
            return {"id": None, "outcome": "refused"}
        if kept is None:
            kept = self._same_fact(fact)
        if kept is None:
            new = knowledge.store(
                self.db_path,
                fact,
                type="fact",
                tags=",".join(said_by),
                confidence=weight,
                source=source,
                provenance=provenance,
            )
            self._unfilled = True
            return {"id": new, "outcome": "saved"}
        tags = _tags(kept.get("tags"))
        # The remember tool knew who sent the message it saved for: it named
        # them on the row and held the row to what their words can weigh. A
        # settle adds no name and never raises the row.
        added = [] if settle or program else [tag for tag in said_by if tag not in tags]
        was = kept.get("confidence")
        if settle:
            now = asked if was == "high" else weight
            if was in _WEIGHTS and _WEIGHTS.index(now) > _WEIGHTS.index(was):
                now = was
        else:
            now = _STEP_UP.get(was, "medium")
            if not top and now == "high" and was != "high":
                now = was
        if now == was and not added:
            knowledge.reaffirm(self.db_path, kept["id"])
            return {"id": kept["id"], "outcome": "confirmed"}
        # As in remember(): techne cannot change a row's weight or add a tag in
        # place, so the row becomes a new revision and the old one stays
        # behind it. The row keeps the source it was first kept under.
        new = knowledge.store(
            self.db_path,
            kept["content"],
            type="fact",
            tags=",".join(tags + added),
            confidence=now,
            source=kept.get("source") or source,
            provenance=provenance,
            supersedes=[kept["id"]],
        )
        self._unfilled = True
        order = ("low", "medium", "high")
        if now == was or was not in order:
            return {"id": new, "outcome": "confirmed"}
        lower = order.index(now) < order.index(was)
        return {"id": new, "outcome": "lowered" if lower else "raised"}

    async def retire(
        self,
        row_id: int,
        *,
        conversation: str,
        owner: str | None = None,
        through: int | None = None,
    ) -> dict:
        """Take one row out of memory because it holds a secret (#316).
        Returns {"id", "outcome"}: "retired", or "refused" when the row is
        not one this may take: only a live row the remember tool saved in
        `conversation`, which no pass of the filter has settled, can go.
        "lines" is how many recorded lines were blanked with it.

        The row is deleted, with the earlier revisions that say the same:
        the words themselves must go, so nothing is kept behind a newer
        row as it is for a change of weight. After it no read, search or
        prompt returns the row. SQLite does not wipe a deleted row's bytes
        from its file, and a replica keeps older copies, so this is not a
        scrub: a secret that reached the store should still be changed.
        What stays is a hash of the statement, so remember() and keep()
        refuse the same words afterwards, whoever says them and in whichever
        conversation. A rewording has another hash: telling that it is the
        same secret is the reader's work, as it was the first time.

        The row was saved in the lines the filter is reading, and those
        lines say the secret too: the person's message, the tool call, often
        the reply. With `through` (the last line of the pass, as
        unfiltered() gave it) every line recorded in `conversation` after
        the filter's last mark and up to `through` is replaced with the
        redaction marker, a person's line keeping who spoke, and techne
        works out the conversation's threads and summary again from what is
        left. So a lookup, a thread read back after a restart and the next
        pass read the marker. What else those lines said is gone from the
        record; what the filter kept from them stays as rows. Lines an
        earlier pass already read are not changed. Raises on failure; the
        filter logs it."""
        return await asyncio.to_thread(self._retire, row_id, conversation, owner, through)

    def _blank_lines(self, conversation: str, owner: str | None, through: int) -> int:
        from techne.core.database import connect
        from techne.core.state import get_observations
        from techne.lifecycle import redetect_threads

        session = session_id(conversation, owner)
        rows = get_observations(self.db_path, session)
        read = _read_through(rows)
        blanked = []
        for row in rows:
            if not read < int(row.get("id") or 0) <= through:
                continue
            if row.get("tool_name") == FILTER_ROW:
                continue
            content = str(row.get("content") or "")
            said = _said(row)
            blank = secret.MARK
            if said is not None and said[0] == "user" and said[1]:
                blank = f"{SPEAKER_PREFIX}{said[1]}\n{secret.MARK}"
            if content != blank:
                # techne's own rule for a line redacted after the write
                # (core/scrub.py): the hash of what it was, kept once.
                was = hashlib.sha256(content.encode()).hexdigest()
                blanked.append((blank, was, int(row["id"])))
        if blanked:
            conn = connect(self.db_path)
            try:
                conn.executemany(
                    "UPDATE observations SET content = ?, "
                    "content_hash = COALESCE(content_hash, ?) WHERE id = ?",
                    blanked,
                )
                conn.commit()
            finally:
                conn.close()
        # The threads and the summary techne made of this conversation quote
        # its lines; this replaces them from what the lines say now. Also with
        # nothing left to blank: a try that stopped after the update left them
        # as they were.
        redetect_threads(self._capture_config(), session)
        return len(blanked)

    def _retire(
        self, row_id: int, conversation: str, owner: str | None, through: int | None = None
    ) -> dict:
        from techne.core import knowledge
        from techne.core.database import connect

        conn = connect(self.db_path)
        try:
            head = conn.execute(
                "SELECT content FROM knowledge WHERE id = ? AND type = 'fact' "
                "AND superseded_by IS NULL AND origin_source = ? AND origin_session = ?",
                (row_id, REMEMBER_SOURCE, session_id(conversation, owner)),
            ).fetchone()
            if head is None:
                return {"id": row_id, "outcome": "refused"}
            want = _normal(str(head[0]))
            behind, look = [], [row_id]
            while look:
                older = conn.execute(
                    "SELECT id, content FROM knowledge WHERE superseded_by = ?", (look.pop(),)
                ).fetchall()
                same = [int(row[0]) for row in older if _normal(str(row[1])) == want]
                behind += same
                look += same
        finally:
            conn.close()
        # The hash first, then the lines, the row last: when this raises part
        # way the row is still there, so the lane's next try comes back here
        # and finishes.
        self._note_retired(want)
        lines = self._blank_lines(conversation, owner, through) if through else 0
        for old in [*behind, row_id]:
            knowledge.delete(self.db_path, old)
        return {"id": row_id, "outcome": "retired", "lines": lines}

    def _note_retired(self, normal: str) -> None:
        from techne.core.database import connect
        from techne.core.extension_state import get_state, set_state

        mark = hashlib.sha256(normal.encode()).hexdigest()
        conn = connect(self.db_path)
        try:
            held = list((get_state(conn, RETIRED_STATE) or {}).get("hashes") or [])
            if mark not in held:
                set_state(conn, RETIRED_STATE, {"hashes": [*held, mark][-_RETIRED_HELD:]})
        finally:
            conn.close()

    def _was_retired(self, fact: str) -> bool:
        """True when retire() took this statement out as a secret. One small
        read of techne's key-value table before a write."""
        from techne.core.database import connect
        from techne.core.extension_state import get_state

        conn = connect(self.db_path)
        try:
            held = (get_state(conn, RETIRED_STATE) or {}).get("hashes") or []
        finally:
            conn.close()
        return hashlib.sha256(_normal(fact).encode()).hexdigest() in held

    async def known_to(
        self,
        speakers: list[str],
        *,
        conversation: str | None = None,
        owner: str | None = None,
        since: str | None = None,
    ) -> list[dict]:
        """What memory already holds from `speakers`, as {"id", "content"}: each
        person's heaviest rows, then the rows read in every prompt. The filter
        shows them with its question, so a thing said again is recognised.

        A row the remember tool saved in `conversation` after `since` (the
        time unfiltered() gives: the newest line already read) also has
        "new": True and comes first; the filter settles what it weighs. The
        tool saves while a turn runs and the turn's lines are recorded when it
        ends, so the row is older than the lines it was said in: that is why
        the mark is by conversation and by the last line read, not by the
        first new line. Never raises: a failed read is logged and comes back
        empty."""
        try:
            return await asyncio.to_thread(self._known_to, speakers, conversation, owner, since)
        except Exception:
            log.warning("reading what memory holds for the filter failed", exc_info=True)
            return []

    def _known_to(
        self, speakers: list[str], conversation: str | None, owner: str | None, since: str | None
    ) -> list[dict]:
        if not self.db_path.exists():
            return []
        new = self._just_saved(conversation, owner, since) if conversation else {}
        rows = [{"id": row_id, "content": content, "new": True} for row_id, content in new.items()]
        seen = set(new)
        found = [row for speaker in speakers for row in self._told_by(speaker, seen)]
        for row in found + self._always(2000):
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            rows.append({"id": row["id"], "content": row["content"]})
        return rows

    def _just_saved(self, conversation: str, owner: str | None, since: str | None) -> dict:
        """{row id: content} of the live rows the remember tool saved in this
        conversation after `since`. A row the filter has settled into a new
        revision carries the filter's origin, so it is not found twice."""
        from techne.core.database import connect

        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT id, content FROM knowledge WHERE type = 'fact' "
                "AND superseded_by IS NULL AND origin_source = ? AND origin_session = ? "
                "AND created_at > ? ORDER BY id",
                (REMEMBER_SOURCE, session_id(conversation, owner), (since or "")[:19]),
            ).fetchall()
        finally:
            conn.close()
        return {int(row[0]): str(row[1]) for row in rows}

    async def unfiltered(self, conversation: str, *, owner: str | None = None) -> dict:
        """The lines of a recorded conversation the filter has not read yet, as
        {"lines": [{"role", "who", "when", "text"[, "name"]}], "through": row
        id}: what people said and what was answered, oldest first, after the last
        FILTER_ROW. Tool calls are never lines. "trusted" is the ids the
        conversation's record marks as on the bundle's `memory.trusted` list
        (turns.TRUSTED_ROW), wherever in it they spoke. `through` is the newest row
        read, to hand to filtered(); None when there is nothing new. `since`
        is the time of the newest line read before these ("" when none was),
        to hand to known_to(). Raises on failure."""
        return await asyncio.to_thread(self._unfiltered, conversation, owner)

    def _unfiltered(self, conversation: str, owner: str | None) -> dict:
        from techne.core.state import get_observations

        from daedalus.memory.turns import TRUSTED_ROW

        if not self.db_path.exists():
            return {"lines": [], "through": None, "since": "", "trusted": []}
        rows = _in_order(get_observations(self.db_path, session_id(conversation, owner)))
        read = _read_through(rows)
        lines: list[dict] = []
        through = None
        since = ""
        trusted: set[str] = set()
        for row in rows:
            if row.get("tool_name") == TRUSTED_ROW:
                trusted.add(str(row.get("content") or "").strip())
                continue
            if int(row.get("id") or 0) <= read:
                if _said(row) is not None:
                    since = str(row.get("timestamp") or "")
                continue
            said = _said(row)
            if said is None:
                continue
            role, who, text = said
            line = {"role": role, "who": who, "when": str(row.get("timestamp") or ""), "text": text}
            if who and self._name(who):
                line["name"] = self._name(who)
            lines.append(line)
            through = int(row["id"])
        return {"lines": lines, "through": through, "since": since, "trusted": sorted(trusted)}

    async def filtered(
        self, conversation: str, through: int, *, owner: str | None = None, kept: int = 0
    ) -> None:
        """Mark a conversation as read by the filter up to row `through`, with
        how many things were kept from those lines. Raises on failure."""
        await asyncio.to_thread(self._filtered, conversation, through, owner, kept)

    def _filtered(self, conversation: str, through: int, owner: str | None, kept: int) -> None:
        from techne.core.state import record_observation
        from techne.lifecycle import init_session_for_external_id

        cfg = self._capture_config()
        session = init_session_for_external_id(cfg, session_id(conversation, owner))
        record_observation(cfg, session, f"through {through}, kept {kept}", tool_name=FILTER_ROW)

    async def unread(
        self,
        *,
        limit: int = 5,
        quiet_seconds: float = UNREAD_AFTER_SECONDS,
        skip: Iterable[tuple[str, str | None]] = (),
    ) -> list[dict]:
        """The recorded conversations in which a person said something the
        filter has not read, as {"conversation", "through", "lines"}: a
        Recorded to hand to the filter, the newest such line, and how many
        there are. Oldest first, at most `limit`. This is how lines survive a
        restart: the filter's lane holds what waits in memory, and the mark it
        writes is in the store, so what was recorded and never marked is found
        here by the upkeep pass.

        A conversation whose newest unread line is younger than
        `quiet_seconds` is left to the lane, and so is each (conversation,
        owner) in `skip`. A program's line (a colleague's ask, another
        app's) has no person behind it and is never unread. Raises on failure."""
        return await asyncio.to_thread(self._unread, limit, quiet_seconds, list(skip))

    def _unread(self, limit: int, quiet_seconds: float, skip: list) -> list[dict]:
        from techne.core.database import connect

        if not self.db_path.exists():
            return []
        left = {session_id(conversation, owner) for conversation, owner in skip}
        conn = connect(self.db_path)
        try:
            # The mark is "through <row id>, kept <n>": the number starts at
            # the ninth character, and CAST reads it up to the comma.
            rows = conn.execute(
                "SELECT o.session_id, MAX(o.id), COUNT(*) FROM observations o "
                "LEFT JOIN (SELECT session_id, "
                "MAX(CAST(substr(content, 9) AS INTEGER)) AS read "
                "FROM observations WHERE tool_name = ? GROUP BY session_id) f "
                "ON f.session_id = o.session_id "
                "WHERE o.session_id LIKE 'daedalus:%' AND o.tool_name = ? "
                "AND o.content NOT LIKE ? AND o.content NOT LIKE ? "
                "AND o.id > COALESCE(f.read, 0) "
                "GROUP BY o.session_id "
                "HAVING datetime(MAX(o.timestamp)) <= datetime('now', ?) "
                "ORDER BY MIN(o.id) LIMIT ?",
                (
                    FILTER_ROW,
                    PERSON_ROW,
                    f"{SPEAKER_PREFIX}agent:%",
                    f"{SPEAKER_PREFIX}app:%",
                    f"-{int(quiet_seconds)} seconds",
                    limit + len(left),
                ),
            ).fetchall()
        finally:
            conn.close()
        found = [
            {"conversation": Recorded(row[0]), "through": int(row[1]), "lines": int(row[2])}
            for row in rows
            if row[0] not in left
        ]
        return found[:limit]

    async def maintain(self, *, limit: int = 20, idle_hours: int = 6) -> dict:
        """One upkeep pass over this agent's memory (#315). Returns how much
        each part did, {"closed", "merged", "reaffirmed", "settled", "vectors"}, and
        "failed": the parts that raised (each is logged and the others still
        run). No model is called, each part does at most `limit` things, and
        nothing that was kept is deleted.

        closed: a conversation nobody has added to for `idle_hours` gets
        techne's final pass (its threads brought up to date and aged, the
        session stamped as ended). A chat has no clear end, so nothing else
        ever closes one. It is read from the lines as they are now: a line
        that was blanked stays blanked in what the pass writes. A conversation
        that is spoken in again is recorded as before and closed again later.

        merged: live rows that say the same words (as remember() compares
        them) and are over a day old become one row, at the heaviest weight
        among them and naming everyone the rows named; the others stay
        readable behind it. A rewording is not merged: that takes a reader.

        reaffirmed: rows a search or a lookup returned since the last pass
        have their confirmation date moved to now, so a fact in use does not
        sink in the ranking the way an unused one does.

        settled: a retire proposal techne's conflict check left pending for
        over a day, with nobody to review it, is applied when a person's
        newer statement, kept at the same weight or higher, is the one that
        stays; the older row is kept behind it. Any other proposal is left
        pending and not looked at again.

        vectors: kept rows that had no vector yet got one (_fill_vectors), so
        a row written by any path is found by meaning within one pass."""
        return await asyncio.to_thread(self._maintain, limit, idle_hours)

    def _maintain(self, limit: int, idle_hours: int) -> dict:
        done: dict = {
            "closed": 0, "merged": 0, "reaffirmed": 0, "settled": 0, "vectors": 0, "failed": [],
        }
        if not self.db_path.exists():
            return done
        parts = (
            ("closed", lambda: self._close_quiet(limit, idle_hours)),
            ("merged", lambda: self._merge_repeats(limit)),
            ("reaffirmed", lambda: self._reaffirm_used(limit)),
            ("settled", lambda: self._settle_proposals(limit)),
            ("vectors", lambda: self._fill_vectors(always=True)),
        )
        for name, part in parts:
            try:
                done[name] = part()
            except Exception:
                log.warning("memory upkeep: the %s part failed", name, exc_info=True)
                done["failed"].append(name)
        return done

    def _close_quiet(self, limit: int, idle_hours: int) -> int:
        from techne.core.database import connect
        from techne.lifecycle import MODE_FINAL, run_session_end

        conn = connect(self.db_path)
        try:
            quiet = conn.execute(
                "SELECT s.id FROM sessions s JOIN (SELECT session_id, "
                "MAX(timestamp) AS newest FROM observations "
                "WHERE COALESCE(tool_name, '') != ? GROUP BY session_id) o "
                "ON o.session_id = s.id WHERE s.id LIKE 'daedalus:%' "
                "AND datetime(o.newest) <= datetime('now', ?) "
                "AND (s.ended_at IS NULL OR datetime(s.ended_at) < datetime(o.newest)) "
                "ORDER BY o.newest LIMIT ?",
                # The filter's own mark is not something anyone said.
                (FILTER_ROW, f"-{int(idle_hours)} hours", limit),
            ).fetchall()
        finally:
            conn.close()
        cfg = self._capture_config()
        for (session,) in quiet:
            # The conversation ended when its last line was said, not now.
            run_session_end(cfg, session, mode=MODE_FINAL, derive_if_idle_hours=idle_hours)
        return len(quiet)

    def _merge_repeats(self, limit: int) -> int:
        from techne.core import knowledge
        from techne.core.database import connect

        conn = connect(self.db_path)
        try:
            # Only rows the remember tool and the filter wrote. Over a day old,
            # so a row the tool just saved is the filter's to settle first.
            rows = conn.execute(
                "SELECT id, content, tags, confidence, source, origin_source, "
                "origin_session FROM knowledge WHERE type = 'fact' "
                "AND superseded_by IS NULL AND COALESCE(status, '') != 'archived' "
                "AND source IN (?, ?, ?) AND datetime(created_at) <= datetime('now', ?) "
                "ORDER BY id DESC LIMIT ?",
                (REMEMBER_SOURCE, KEPT_SOURCE, OWN_SOURCE, f"-{_SETTLED_DAYS} days", _REPEAT_ROWS),
            ).fetchall()
        finally:
            conn.close()
        same: dict[str, list] = {}
        for row in reversed(rows):
            same.setdefault(_normal(str(row[1])), []).append(row)
        merged = 0
        for group in same.values():
            if len(group) < 2:
                continue
            if merged >= limit:
                break
            first = group[0]
            tags: list[str] = []
            for row in group:
                tags += [tag for tag in _tags(row[2]) if tag not in tags]
            weights = [_WEIGHTS.index(row[3]) for row in group if row[3] in _WEIGHTS]
            sources = [row[4] for row in group]
            origin = next((row for row in reversed(group) if row[6]), None)
            provenance = None
            if origin is not None:
                # Not as the remember tool's: that origin marks a row the
                # filter has still to settle.
                said = KEPT_SOURCE if origin[5] in (None, REMEMBER_SOURCE) else origin[5]
                provenance = {"origin_source": said, "origin_session": origin[6]}
            knowledge.store(
                self.db_path,
                first[1],
                type="fact",
                tags=",".join(tags),
                confidence=_WEIGHTS[max(weights)] if weights else "medium",
                source=REMEMBER_SOURCE if REMEMBER_SOURCE in sources else first[4],
                provenance=provenance,
                supersedes=[int(row[0]) for row in group],
            )
            self._unfilled = True
            merged += 1
        return merged

    def _reaffirm_used(self, limit: int) -> int:
        from techne.core import knowledge

        done = 0
        while self._used and done < limit:
            row = knowledge.get(self.db_path, self._used.pop())
            if not row or row.get("type") != "fact" or row.get("superseded_by") is not None:
                continue
            knowledge.reaffirm(self.db_path, row["id"])
            done += 1
        return done

    def _settle_proposals(self, limit: int) -> int:
        from techne.core import knowledge
        from techne.core.database import connect
        from techne.core.extension_state import get_state, set_state
        from techne.core.reflect import promote_candidate

        conn = connect(self.db_path)
        try:
            state = get_state(conn, UPKEEP_STATE) or {}
            waiting = conn.execute(
                "SELECT id, target_ids FROM knowledge_candidates WHERE origin = 'conflict' "
                "AND status = 'pending' AND action = 'retire' AND id > ? "
                "AND datetime(created_at) <= datetime('now', ?) ORDER BY id LIMIT ?",
                (int(state.get("proposals") or 0), f"-{_SETTLED_DAYS} days", limit),
            ).fetchall()
        finally:
            conn.close()
        settled = 0
        for candidate, targets in waiting:
            try:
                old_id, survivor_id = (int(target) for target in json.loads(targets or "[]"))
            except (TypeError, ValueError):
                continue
            old = knowledge.get(self.db_path, old_id)
            survivor = knowledge.get(self.db_path, survivor_id)
            if not self._newer_statement_stays(old, survivor):
                continue
            promote_candidate(
                self.db_path,
                int(candidate),
                decided_by="daedalus-upkeep",
                decision_reason="a person's newer statement, kept at the same weight or higher",
            )
            settled += 1
        if waiting:
            conn = connect(self.db_path)
            try:
                state = get_state(conn, UPKEEP_STATE) or {}
                set_state(conn, UPKEEP_STATE, {**state, "proposals": int(waiting[-1][0])})
            finally:
                conn.close()
        return settled

    @staticmethod
    def _newer_statement_stays(old: dict | None, survivor: dict | None) -> bool:
        """The one kind of retire proposal the pass applies by itself: both
        rows are live facts the remember tool or the filter wrote, the one
        that stays is what a person said, it is the newer of the two, and it
        weighs at least as much. A taught row or a colleague's is never
        retired here."""
        for row in (old, survivor):
            if not row or row.get("type") != "fact" or row.get("superseded_by") is not None:
                return False
        if survivor.get("source") not in (REMEMBER_SOURCE, KEPT_SOURCE):
            return False
        if old.get("source") not in (REMEMBER_SOURCE, KEPT_SOURCE, OWN_SOURCE):
            return False
        weights = [row.get("confidence") for row in (old, survivor)]
        if any(weight not in _WEIGHTS for weight in weights):
            return False
        if _WEIGHTS.index(weights[1]) < _WEIGHTS.index(weights[0]):
            return False
        newer = (str(survivor.get("created_at") or ""), int(survivor["id"]))
        return newer > (str(old.get("created_at") or ""), int(old["id"]))

    async def recall_hits(self, query: str, k: int = 5) -> list[dict]:
        """Up to k of this agent's memories, then up to k hits from other stores, as
        {"content", "source"[, "ts", "source_url"]}: "local" for this agent's knowledge,
        else the store's or recall source's name (e.g. "liminal_archivist" for the team
        pool, "daffyne" for a transcript diary); ts and source_url when the row has them."""
        if not query.strip():
            return []
        try:
            return await asyncio.to_thread(self._recall_hits, query, k)
        except Exception:
            log.warning("techne recall failed; continuing without memories", exc_info=True)
            return []

    def _recall_hits(self, query: str, k: int) -> list[dict]:
        return self._local_hits(query, k) + self._remote_hits(query, k)

    async def reading(
        self,
        query: str,
        *,
        speaker: str | None = None,
        k: int = 5,
        always_chars: int = 2000,
    ) -> dict:
        """What one turn reads (#315), as {"always", "person", "hits", "who"}.

        always: the live rows at top confidence that techne's own selection
        fits in `always_chars`, in its order (confirmed recently first), each
        {"id", "content", "speakers"}. It does not depend on the message.
        person: up to 20 rows tagged with `speaker`, heaviest and newest first
        by techne's decay score, each {"id", "content", "when"}; low
        confidence counts here. A row already in `always` is not repeated.
        hits: recall_hits' rows, without the rows already in `always` or
        `person`, and without a low-confidence row that names other people
        and not `speaker`, so one person's small talk stays out of another
        person's conversation.
        who: the speaker as memory knows them, {"id", "shown", "ids"}: how
        they read in a prompt (people.shown) and every id they are known by,
        case folded; None without a speaker. A row can have "people" beside
        "speakers": the same ids as each reads in a prompt, when the store
        knows a name or the speaker is a program.

        Never raises: a part that fails is logged and comes back empty. No
        model is called, and no vector is computed for the first two parts."""
        return await asyncio.to_thread(self._reading, query, speaker, k, always_chars)

    def _reading(self, query: str, speaker: str | None, k: int, always_chars: int) -> dict:
        def part(name: str, read) -> list[dict]:
            try:
                return read()
            except Exception:
                log.warning("reading memory (%s) failed; left out", name, exc_info=True)
                return []

        always = part("always", lambda: self._always(always_chars))
        seen = {row["id"] for row in always}
        person = part("person", lambda: self._told_by(speaker, seen)) if speaker else []
        seen |= {row["id"] for row in person}
        hits: list[dict] = []
        if query.strip():
            hits = part("search", lambda: self._local_hits(query, k, viewer=speaker, skip=seen))
            hits += part("other stores", lambda: self._remote_hits(query, k))
        who = None
        if speaker:
            try:
                who = {"id": speaker, "shown": self._shown(speaker), "ids": self._ids(speaker)}
            except Exception:
                log.warning("reading memory (who) failed; left out", exc_info=True)
        return {"always": always, "person": person, "hits": hits, "who": who}

    def _half_life(self) -> float:
        return float(self._config().knowledge_confidence_half_life_days)

    def _always(self, chars: int) -> list[dict]:
        from techne.core.egress import select_tier0_injection

        rows = select_tier0_injection(
            self.db_path, char_budget=chars, half_life_days=self._half_life()
        )
        return [
            self._named(
                {
                    "id": row["id"],
                    "content": row["content"],
                    "speakers": _speakers(row["tags"]),
                    "own": OWN_TAG in _tags(row["tags"]),
                }
            )
            for row in rows
        ]

    def _told_by(self, speaker: str, skip: set[int]) -> list[dict]:
        from techne.core import knowledge

        theirs = self._their_tags(speaker)
        half_life = self._half_life()
        # One read for each id the person is known by. list_entries matches a
        # tag as text, so `speaker:U1` also finds `speaker:U12`: the tag is
        # checked whole afterwards.
        found: dict[int, dict] = {}
        for one in self._ids(speaker):
            for row in knowledge.list_entries(
                self.db_path, tags=speaker_tag(one), limit=_PERSON_ROWS
            ):
                if row["id"] in skip or row["id"] in found:
                    continue
                if any(tag.casefold() in theirs for tag in _tags(row.get("tags"))):
                    found[row["id"]] = row
        rows = list(found.values())

        def weight(row: dict) -> float:
            numeric = knowledge.CONFIDENCE_NUMERIC.get(row.get("confidence"), 0.6)
            return knowledge.decay_score(numeric, row.get("updated_at"), half_life)

        rows.sort(key=weight, reverse=True)
        return [
            {"id": row["id"], "content": row["content"], "when": row.get("created_at")}
            for row in rows[:_PERSON_KEPT]
        ]

    def _local_hits(
        self,
        query: str,
        k: int,
        *,
        viewer: str | None = None,
        skip: set[int] | None = None,
    ) -> list[dict]:
        """This agent's knowledge, through techne search as before #228, but without
        soft-archived rows, as techne_recall leaves them out (#233). techne_recall's
        local page mixes in observations and threads, which could fill it and push
        every memory out (Prudence, PR 230).

        `skip` is given only by reading() (#315). With it, the rows in it are
        left out, and so is a low-confidence row tagged with other people and
        not with `viewer`; spare rows are fetched so k can still be kept."""
        from techne.core import knowledge, search

        weighted = skip is not None
        mine = self._their_tags(viewer) if weighted else set()
        hits: list[dict] = []
        rows = search.search(
            self.db_path,
            query,
            table="knowledge",
            limit=k * _SEARCH_SPARE if weighted else k,
            use_vectors=self.use_vectors,
            include_archived=False,
        )
        for row in rows:
            content = row.get("content")
            if not content:
                continue
            if weighted:
                if len(hits) >= k:
                    break
                if row.get("id") in skip:
                    continue
                tags = _tags(row.get("tags"))
                said_by_others = any(tag.startswith(SPEAKER_TAG) for tag in tags)
                theirs = any(tag.casefold() in mine for tag in tags)
                if row.get("confidence") == "low" and said_by_others and not theirs:
                    continue
            if row.get("id") is not None:
                # search() clips a row to 500 characters, unmarked; a whole-file skill
                # procedure read through that clip is a summary posing as the
                # procedure. Re-fetch the full row; any failure keeps the clip.
                try:
                    full = knowledge.get(self.db_path, row["id"])
                except Exception:
                    full = None
                if full and full.get("content"):
                    content = full["content"]
                self._note_used(row["id"])
            hit = {"content": content, "source": "local"}
            # Who said a kept row rides with it, so the prompt can say whose
            # words it is (reading.said_by).
            said = _tags(row.get("tags"))
            if _speakers(row.get("tags")):
                hit["speakers"] = _speakers(row.get("tags"))
                self._named(hit)
            elif OWN_TAG in said:
                hit["own"] = True
            hits.append(hit)
        return hits

    def _remote_hits(self, query: str, k: int) -> list[dict]:
        """Rows techne recall found outside this store: a recall source (named by
        `recall_source`) or a federated store (named by `store`). Local rows are
        skipped here; _local_hits has them."""
        from techne import api

        hits: list[dict] = []
        for row in api.recall(query, limit=_ALL_ROWS, config=self._config()):
            source = row.get("recall_source") or row.get("store", "local")
            if source == "local" or not row.get("content"):
                continue
            hit = {"content": row["content"], "source": source}
            # Provenance a diary row carries (#265): when it was said and where.
            # Kept only when present, so a pool row stays {content, source}.
            for key in ("ts", "source_url"):
                if row.get(key):
                    hit[key] = str(row[key])
            hits.append(hit)
            if len(hits) >= k:
                break
        return hits

    async def recall(self, query: str, k: int = 5) -> list[str]:
        return [h["content"] for h in await self.recall_hits(query, k)]

    async def commit(self, content: str, kind: str = "fact", tags: str = "") -> None:
        from techne.core import knowledge

        await asyncio.to_thread(knowledge.store, self.db_path, content, type=kind, tags=tags)

    async def publish(self) -> dict:
        """Send tagged knowledge to the team pool. Never raises; techne.api.publish
        reports a failed step in the result's "error"."""
        try:
            from techne import api

            # _config() reads config.yaml, so it runs in the thread too.
            return await asyncio.to_thread(lambda: api.publish(config=self._config()))
        except Exception as exc:
            log.warning("techne publish failed", exc_info=True)
            return {"enqueued": 0, "synced": 0, "failed": 0, "error": str(exc)}

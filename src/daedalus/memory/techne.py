"""techne-backed personal memory behind the MemoryStore seam.

techne (github.com/tenishai/techne) installs from the tenish index as
tenish-techne. Recall and publish failures degrade to no memories and no
publish — a broken memory backend must never take the agent down.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import Path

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
# How many search hits are compared with a statement before it is written.
_SAME_FACT_ROWS = 10
# reading() (#315): how many of one person's rows are ranked, and how many search
# rows are fetched for each one kept, since some are left out after the search.
_PERSON_ROWS = 200
_PERSON_KEPT = 20
_SEARCH_SPARE = 4


def _normal(text: str) -> str:
    """A statement as it is compared before a write: case, runs of spaces and
    the closing punctuation do not make it a different statement."""
    return " ".join(text.casefold().split()).rstrip(" .!?")


def _tags(value: str | None) -> list[str]:
    return [tag.strip() for tag in (value or "").split(",") if tag.strip()]


def speaker_tag(speaker: str | None) -> str:
    """The tag a kept row names a person by, or "" without one. A comma or a
    space in the id would split the tag, so both are taken out."""
    return f"{SPEAKER_TAG}{''.join(speaker.replace(',', ' ').split())}" if speaker else ""


def _speakers(tags: str | None) -> list[str]:
    return [tag[len(SPEAKER_TAG) :] for tag in _tags(tags) if tag.startswith(SPEAKER_TAG)]


def session_id(conversation: str, owner: str | None = None) -> str:
    """The techne session one conversation is recorded under. techne stores the
    id verbatim and asks the caller to namespace it. The verified sub rides in
    as a fixed-length digest for the reason the journal keys on it (#212): the
    contextId is the caller's choice, so without it another sub could reuse the
    id and write into this caller's conversation."""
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

    reading() = what a turn reads when the bundle says `memory.weighted: true`
    (#315): the rows kept at top confidence, the rows the person speaking told
    the agent, and the search hits without another person's low-confidence rows.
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
            # techne redacts credentials at this write.
            record_observation(cfg, session, content, tool_name=name)
        # A chat has no clear end, so the session is never closed here: the
        # checkpoint pass keeps its threads current and leaves it open.
        run_session_end(cfg, session, mode=MODE_CHECKPOINT)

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
        rows = get_observations(self.db_path, session_id(conversation, owner))
        # techne orders by a timestamp that counts whole seconds; the row id
        # settles the order inside one.
        rows.sort(key=lambda row: (str(row.get("timestamp") or ""), row.get("id") or 0))
        history: list[dict] = []
        followed = False
        for row in rows:
            name, content = row.get("tool_name"), str(row.get("content") or "")
            if name == FOLLOWED_ROW:
                followed = True
            elif name == REPLY_ROW:
                history.append({"role": "agent", "text": content})
            elif name == PERSON_ROW:
                entry = {"role": "user", "text": content}
                if content.startswith(SPEAKER_PREFIX):
                    speaker, _, said = content[len(SPEAKER_PREFIX) :].partition("\n")
                    entry = {"role": "user", "text": said, "sender": speaker}
                history.append(entry)
        if not history:
            return None
        return {
            "history": history,
            "followed": followed,
            "created_at": str(rows[-1].get("timestamp") or ""),
        }

    async def remember(
        self,
        fact: str,
        *,
        speaker: str | None = None,
        conversation: str | None = None,
        owner: str | None = None,
    ) -> dict:
        """Keep one statement a person asked the agent to remember. Returns
        {"id", "outcome"}: "saved" for a new row, "confirmed" when the same
        statement was already kept at top confidence, "raised" when it was kept
        lower and is now at the top. Raises on failure; the tool reports it.

        The store is searched first, so saying the same thing twice never makes
        a second row. No model is called."""
        return await asyncio.to_thread(self._remember, fact, speaker, conversation, owner)

    def _remember(
        self, fact: str, speaker: str | None, conversation: str | None, owner: str | None
    ) -> dict:
        from techne.core import knowledge

        fact = fact.strip()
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
        if kept is None:
            new = knowledge.store(
                self.db_path,
                fact,
                type="fact",
                tags=tag,
                confidence="high",
                source=REMEMBER_SOURCE,
                provenance=provenance,
            )
            return {"id": new, "outcome": "saved"}
        tags = _tags(kept.get("tags"))
        top = kept.get("confidence") == "high"
        if top and (not tag or tag in tags):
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
            confidence="high",
            source=REMEMBER_SOURCE,
            provenance=provenance,
            supersedes=[kept["id"]],
        )
        return {"id": new, "outcome": "confirmed" if top else "raised"}

    def _same_fact(self, fact: str) -> dict | None:
        """The live `fact` row that already says this, or None. A statement is
        the same when its words are, whatever its case, spacing or closing
        punctuation; a rewording is not caught here. The lookup is techne's
        keyword search, never the vector search: no embedding is computed for a
        save. A failed lookup is logged and reads as no match, so a broken
        index costs a second row, not the person's statement."""
        from techne.core import knowledge, search
        from techne.core.redaction import redact_credentials

        # techne redacts credentials when it stores, so compare what it would keep.
        want = _normal(redact_credentials(fact))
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
        """What one turn reads (#315), as {"always", "person", "hits"}.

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
        return {"always": always, "person": person, "hits": hits}

    def _half_life(self) -> float:
        return float(self._config().knowledge_confidence_half_life_days)

    def _always(self, chars: int) -> list[dict]:
        from techne.core.egress import select_tier0_injection

        rows = select_tier0_injection(
            self.db_path, char_budget=chars, half_life_days=self._half_life()
        )
        return [
            {"id": row["id"], "content": row["content"], "speakers": _speakers(row["tags"])}
            for row in rows
        ]

    def _told_by(self, speaker: str, skip: set[int]) -> list[dict]:
        from techne.core import knowledge

        tag = speaker_tag(speaker)
        half_life = self._half_life()
        # list_entries matches a tag as text, so `speaker:U1` also finds
        # `speaker:U12`: the tag is checked whole afterwards.
        rows = [
            row
            for row in knowledge.list_entries(self.db_path, tags=tag, limit=_PERSON_ROWS)
            if tag in _tags(row.get("tags")) and row["id"] not in skip
        ]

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
        mine = speaker_tag(viewer)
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
                if row.get("confidence") == "low" and said_by_others and mine not in tags:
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
            hits.append({"content": content, "source": "local"})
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

"""daedalus CLI — create, run, chat."""

from __future__ import annotations

import asyncio
import json

import click

import daedalus
from daedalus.agent import OPERATOR_LANES, Agent, usage_text
from daedalus.bundle import BundleError
from daedalus.llm import LLMError
from daedalus.memory.secret import redact
from daedalus.scaffold import create_bundle
from daedalus.task import TaskState
from daedalus.tools.memory import LOOKUP_TOOL, REMEMBER_TOOL
from daedalus.transports.cli import CliApprover, CliTransport, run_once


@click.group()
def main() -> None:
    """Agent construction kit — an agent is a directory."""


@main.command()
def version() -> None:
    click.echo(daedalus.__version__)


@main.command()
@click.option("--out", default=None, help="Write to a file instead of stdout.")
def schema(out: str | None) -> None:
    """Print the canonical agent.yaml JSON Schema (the published bundle shape)."""
    from pathlib import Path

    from daedalus.bundle import bundle_schema

    text = json.dumps(bundle_schema(), indent=2) + "\n"
    if out:
        Path(out).write_text(text)
        click.echo(f"wrote {out}")
    else:
        click.echo(text, nl=False)


@main.command()
@click.argument("name", required=False)
def guide(name: str | None) -> None:
    """List the bundled guides, or print one as markdown (start with: guide welcome)."""
    from daedalus.docs import MANIFEST, read_guide

    if not name:
        click.echo("Bundled guides (daedalus guide <name>):\n")
        width = max(len(n) for n in MANIFEST)
        for n, line in MANIFEST.items():
            click.echo(f"  {n:<{width}}  {line}")
        return
    try:
        click.echo(read_guide(name), nl=False)
    except KeyError:
        raise click.ClickException(
            f"no bundled guide named {name!r}; choose one of: {', '.join(MANIFEST)}"
        ) from None


@main.command()
@click.argument("name")
@click.option("--dir", "parent", default=".", help="Parent directory for the new bundle.")
def create(name: str, parent: str) -> None:
    """Scaffold a new agent bundle."""
    try:
        root = create_bundle(name, parent)
    except FileExistsError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"created {root}/")
    click.echo(f"  edit {root}/persona.md, then: daedalus chat {root}")


_ENGINE_HELP = (
    "What runs the model and agent loop: litellm (default; daedalus's own loop, any "
    "model LiteLLM routes), claude-code (Claude Code is the agent; needs Claude Code "
    "and the claude-code extra) or pi (pi is the agent; needs the pi CLI, and the pi "
    "extra when the bundle has tools). Also DAEDALUS_ENGINE."
)


def _load(bundle_path: str, **overrides) -> Agent:
    try:
        return Agent.load(bundle_path, **overrides)
    except BundleError as exc:
        raise click.ClickException(str(exc)) from exc


def _short(text: str, limit: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


#: The operator-gate events (two per lane in agent.OPERATOR_LANES), named exactly
#: rather than matched by suffix.
#:
#: A SUFFIX TEST WAS TOO LOOSE AND SWALLOWED TWO STRANGERS (#49 r2 pre-pass).
#: `kind.endswith(("_allowed", "_refused"))` also caught
#: `system_task_refused` (carries `marker`) and a SECOND, pre-existing
#: `tool_refused` at agent.py:557 (carries `error`) -- neither is an operator
#: gate and neither has a `sub`, so both rendered as `for sub=None`. A looser
#: match placed after exact-match arms inherits everything they did not claim.
#:
#: THE `sub` TEST IS NOT BELT-AND-BRACES. `tool_refused` is emitted from TWO
#: call sites with different payloads -- the operator gate's (agent.py:171)
#: and the tool-execution failure at :557 -- so the NAME alone cannot tell
#: them apart. That collision is pre-existing and out of scope here; keying on
#: the field that only one of them carries is what makes this branch correct
#: without renaming an event the kaminos pane already consumes.
_OPERATOR_GATE_EVENTS = frozenset(
    f"{lane}_{decision}"
    for lane in OPERATOR_LANES
    for decision in ("allowed", "refused")
)


#: What these two carry is the agent's memory itself: what a person asked it
#: to keep, and what it kept. A secret in plain words has no shape a pattern
#: sees, and the memory filter can take it out of the store but not out of a
#: log line already written. So the log says the call happened and how long
#: its text was, never the text (#316).
_MEMORY_TOOLS = frozenset({REMEMBER_TOOL, LOOKUP_TOOL})


def _err(event: dict, key: str = "error") -> str:
    """An event's error text, redacted and cut to 500 characters (a local model's
    out-of-memory message runs ~330 and its useful part is at the end, #101)."""
    value = event.get(key)
    if isinstance(value, list | tuple):
        value = ", ".join(map(str, value))
    return _short(redact(str(value)), 500)


def _when(stamp) -> str:
    """A unix time as `2026-12-22 09:00 UTC`, or `?` when it is not one."""
    try:
        from daedalus.clock import cron

        return cron.describe(float(stamp))
    except (TypeError, ValueError):
        return "?"


#: One-line forms for events that are not worth an arm each. Each takes the event
#: and returns the text after the two-space indent. Anything that carries a person's
#: words is left out of the line (counts and names only), as for the memory tools.
_EVENT_LINES = {
    "wrap_up": lambda e: (
        "[wrap-up] wrote a partial answer"
        if e.get("ok")
        else f"[wrap-up] failed: {_err(e)}"
        if e.get("error")
        else "[wrap-up] the model returned no text"
    ),
    "context_limit": lambda e: (
        f"[limit] context limit reached at {e.get('input_tokens')} input tokens"
    ),
    "repeat_limit": lambda e: (
        f"[limit] stopped: {e.get('name')} called {e.get('count')} times in a row"
    ),
    "repeat_refused": lambda e: f"[limit] refused repeat call {e.get('count')} of {e.get('name')}",
    "loop_limit": lambda e: f"[limit] loop stopped: {e.get('reason')}",
    "task_timeout": lambda e: f"[limit] task timed out after {e.get('seconds')}s",
    "spend_limit_reached": lambda e: f"[limit] spend limit reached: {_err(e)}",
    "tool_refused": lambda e: f"[tool] refused: {_err(e)}",
    "tool_provider_error": lambda e: f"[tools] provider unavailable: {_err(e)}",
    "tool_provider_refused": lambda e: f"[tools] provider(s) refused: {_err(e, 'errors')}",
    "system_task_refused": lambda e: f"[system] refused unknown task {e.get('marker')!r}",
    "journal_error": lambda e: f"[journal] write failed: {_err(e)}",
    # The clock (clock/timer.py): what ran, what failed, what it was down for.
    "clock_run": lambda e: (
        f"[clock] {e.get('name') or 'booking ' + str(e.get('booking'))}: "
        f"ran in {e.get('seconds')}s, {e.get('where')}"
    ),
    "clock_error": lambda e: (
        f"[clock] {e.get('name') or 'booking ' + str(e.get('booking'))} failed: {_err(e)}"
        if e.get("name") or e.get("booking")
        else f"[clock] the tick failed: {_err(e)}"
    ),
    "clock_missed": lambda e: (
        f"[clock] {e.get('name')} was due at {_when(e.get('due'))} and the agent was not running"
        + (
            f" ({e['count']} minutes missed since {_when(e.get('first'))})"
            if e.get("count", 1) > 1
            else ""
        )
    ),
    "turn_record_error": lambda e: f"[memory] turn not recorded: {_err(e)}",
    "learnings_error": lambda e: f"[learnings] failed: {_err(e)}",
    "learnings_blocked": lambda e: f"[learnings] reply blocked by a rule: {_err(e, 'detail')}",
    "learnings_proposed": lambda e: f"[learnings] proposed {e.get('count')} candidate(s)",
    "teach_stored": lambda e: (
        f"[teach] stored {e.get('entries')} entr(ies) from {e.get('source')}"
    ),
    "knowledge_stored": lambda e: (
        f"[knowledge] stored {e.get('entries')} entr(ies) from {e.get('source')}"
    ),
    "knowledge_deleted": lambda e: (
        f"[knowledge] deleted {e.get('entries')} entr(ies) from {e.get('source')}"
    ),
    "tool_stored": lambda e: f"[tool] stored {e.get('filename')}",
    # Tools opened on demand (tools.defer_over): service names and counts, no text.
    "tools_deferred": lambda e: (
        "[tools] opened on demand: "
        + ", ".join(f"{name} ({count})" for name, count in (e.get("services") or {}).items())
        + (f"; open: {', '.join(e['open'])}" if e.get("open") else "")
    ),
    "tools_opened": lambda e: (
        f"[tools] opened {', '.join(e.get('services') or [])} (by {e.get('by')})"
    ),
    "tools_routed": lambda e: (
        f"[tools] router: {e.get('outcome')}"
        + (f", picked {', '.join(e['picks'])}" if e.get("picks") else "")
    ),
}

#: Events -v deliberately leaves out: `usage` is per model call (the task's total is
#: `task_usage`), `engine_finished` is printed by `_print_usage` on every run.
_QUIET_EVENTS = frozenset({"usage", "engine_finished"})


def _print_event(event: dict) -> None:
    kind = event["type"]
    if kind == "tools_offered":
        names = ", ".join(event["names"]) or "none (empty allowlist or no provider)"
        click.echo(f"  [tools] offering: {names}")
    elif kind == "tool_call":
        # The log outlives the conversation and is read by more people (#316).
        said = redact(json.dumps(event["arguments"]))
        if event["name"] in _MEMORY_TOOLS:
            said = f"({len(said)} characters, not logged)"
        click.echo(f"  [tool] → {event['name']} {_short(said)}")
    elif kind == "tool_result":
        said = redact(event["content"])
        if event.get("name") in _MEMORY_TOOLS:
            said = f"({len(said)} characters, not logged)"
        click.echo(f"  [tool] ← {_short(said)}")
    elif kind == "reasoning":
        click.echo(f"  [think] {_short(event['text'])}")
    elif kind == "salvage":
        click.echo(f"  [salvage] recovered {event['count']} text-leaked tool call(s)")
    elif kind == "bare_tool_name":
        click.echo(f"  [tools] model sent {event['given']!r}; matched to {event['resolved']}")
    elif kind == "model_resolved":
        if event.get("source") != "id":
            fell = f", fell back from {event['tier']}" if event.get("fell_back") else ""
            used = event.get("used") or event["tier"]
            click.echo(f"  [model] tier {used} -> {event['engine']} {event['id']}{fell}")
        else:
            click.echo(f"  [model] {event['engine']} {event['id']} (pinned)")
    elif kind == "recall":
        click.echo(f"  [memory] recalled {event['count']} item(s)")
    elif kind == "budget":
        click.echo(f"  [budget] -{event['spent']} tokens, {event['remaining']} remaining")
    elif kind == "task_usage":
        # One line per chat task (#268); the per-call `usage` events stay unprinted.
        fields = {k: v for k, v in event.items() if k != "type"}
        click.echo(f"  [usage] task: {usage_text(fields)}")
    elif kind == "truncated":
        click.echo(f"  [truncated] reply cut by max_tokens ({event['max_tokens']})")
    elif kind == "truncated_calls":
        click.echo(f"  [truncated] {event['count']} tool call(s) not run; asked to re-issue")
    elif kind == "truncated_continue":
        click.echo("  [truncated] reply cut by max_tokens; asked the model to continue")
    elif kind == "compact":
        click.echo(
            f"  [compact] prompt at {event['input_tokens']} tokens: stubbed "
            f"{event['results']} old tool result(s), {event['chars_removed']} chars"
        )
    elif kind == "upkeep_run":
        # Counts only (#315): the pass's last run and what it did, in the log.
        done = " ".join(
            f"{key}={event[key]}"
            for key in ("closed", "merged", "reaffirmed", "settled", "unread", "seconds")
            if key in event
        )
        failed = f" failed={','.join(event['failed'])}" if event.get("failed") else ""
        click.echo(f"  [memory] upkeep: {done}{failed}")
    elif kind == "upkeep_error":
        click.echo(f"  [memory] upkeep failed: {_short(redact(str(event.get('error'))))}")
    elif kind in _OPERATOR_GATE_EVENTS and "sub" in event:
        # THE OPERATOR GATE, RENDERED, because otherwise it is not observable
        # at all (#49 r2). `docker/entrypoint.sh` runs with -v, so this
        # function is live in every pod -- but it was a closed if/elif chain
        # that printed NOTHING for teach/knowledge/tool allowed-or-refused.
        # The sub survived only in a 100-event in-memory ring and a live SSE
        # attachment, so daedalus#47's step 1 ("read the logs and enumerate
        # what real callers present") had nothing to read. The one line that
        # makes that plan executable belongs in this diff, not in the issue.
        lane, _, decision = kind.rpartition("_")
        click.echo(f"  [{lane}] {decision} for sub={event['sub']}")
    elif kind in _EVENT_LINES:
        click.echo(f"  {_EVENT_LINES[kind](event)}")
    elif kind not in _QUIET_EVENTS:
        # A new event must not be invisible (#101): name it, with its numbers and
        # flags (never its text, which may be a person's words).
        plain = " ".join(
            f"{key}={value}"
            for key, value in event.items()
            if key != "type" and isinstance(value, bool | int | float)
        )
        click.echo(f"  [event] {kind}{' ' + plain if plain else ''}")


def _usage_line(event: dict) -> str | None:
    """The one-line usage/cost summary for an `engine_finished` event, in the
    `[budget]` style (see `_print_event` above) -- but printed every run, not only
    under -v (daedalus#135): the Fates run `daedalus` in `--rm` containers, so this
    line is the only record of what a run cost once the container is gone.

    Tokens lead because they are what's actually measured; `total_cost_usd` is the
    SDK's list-price estimate, and on a subscription (CLAUDE_CODE_OAUTH_TOKEN)
    nothing was billed per token, so it's labelled an estimate rather than a cost.

    Returns None when there's nothing worth reporting (no token counts, no turns,
    no cost) rather than printing zeros that were never measured.
    """
    models = ", ".join(event.get("models") or []) or "(model unknown)"
    parts = []
    if "input_tokens" in event:
        # Anthropic's input_tokens counts only what follows the last cache breakpoint;
        # the input a run actually sent is all three counters together (prompt-caching
        # docs: total = cache_read + cache_creation + input_tokens). A cached Opus
        # review is mostly cache reads, so leading with input_tokens alone understated
        # it by two orders of magnitude.
        read, write = event["cache_read_input_tokens"], event["cache_creation_input_tokens"]
        uncached = event["input_tokens"]
        parts.append(
            f"{read + write + uncached:,} tokens in "
            f"({read:,} cache read, {write:,} cache write, {uncached:,} uncached), "
            f"{event['output_tokens']:,} out"
        )
    if event.get("turns") is not None:
        turns = event["turns"]
        parts.append(f"{turns} turn" if turns == 1 else f"{turns} turns")
    if event.get("total_cost_usd") is not None:
        parts.append(f"~${event['total_cost_usd']:.2f} at list price")
    if not parts:
        return None
    return f"[usage] {event['engine']} {models}: " + ", ".join(parts)


def _print_usage(event: dict) -> None:
    """Unconditional counterpart to `_print_event`: wired into `daedalus run`
    regardless of -v, on stderr, so a launcher that only captures stderr still sees
    it (daedalus#135)."""
    if event["type"] != "engine_finished":
        return
    line = _usage_line(event)
    if line:
        click.echo(line, err=True)


def _metadata_option(raw: str | None, message: str | None) -> dict | None:
    """--metadata as a dict, refused before the bundle loads when it isn't a JSON object."""
    if raw is None:
        return None
    if message is None:
        raise click.UsageError("--metadata applies to a one-shot run; pass -m too.")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise click.UsageError(f"--metadata is not JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise click.UsageError("--metadata must be a JSON object")
    return value


@main.command()
@click.argument("bundle_path")
@click.option("-m", "--message", default=None, help="One-shot: send MESSAGE, print the reply.")
@click.option("-v", "--verbose", is_flag=True, help="Trace tool calls, results, and reasoning.")
@click.option("--engine", default=None, help=_ENGINE_HELP)
@click.option(
    "--recall",
    default=None,
    help="With -m: recall personal memory on this text instead of MESSAGE.",
)
@click.option(
    "--metadata",
    default=None,
    help="With -m: a JSON object merged into the task's metadata, e.g. "
    '\'{"daedalus_workspace": "src"}\' for a bundle with tools.workspace (#247).',
)
def run(
    bundle_path: str,
    message: str | None,
    verbose: bool,
    engine: str | None,
    recall: str | None,
    metadata: str | None,
) -> None:
    """Serve the bundle's declared transports, or one-shot with -m."""
    if recall is not None and message is None:
        raise click.UsageError("--recall applies to a one-shot run; pass -m too.")
    extra = _metadata_option(metadata, message)

    def on_event(event: dict) -> None:
        if verbose:
            _print_event(event)
        _print_usage(event)  # always, even without -v: see _print_usage

    agent = _load(bundle_path, on_event=on_event, engine=engine)
    if message is not None:

        async def one_shot():
            try:
                return await run_once(agent, message, recall=recall, metadata=extra)
            finally:
                await agent.aclose()

        try:
            task = asyncio.run(one_shot())
        except LLMError as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(task.agent_text())
        if task.state is TaskState.FAILED:
            raise SystemExit(1)
        return
    try:
        asyncio.run(agent.serve())
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc
    except KeyboardInterrupt:
        pass


@main.command()
@click.argument("bundle_path")
@click.option("-v", "--verbose", is_flag=True, help="Trace tool calls, results, and reasoning.")
@click.option("--engine", default=None, help=_ENGINE_HELP)
def chat(bundle_path: str, verbose: bool, engine: str | None) -> None:
    """Interactive chat with the bundle, regardless of its declared transports.

    A human is present, so tier-2 gates prompt here; headless `run` keeps
    the fail-closed DenyAll default.
    """
    agent = _load(
        bundle_path,
        approver=CliApprover(),
        on_event=_print_event if verbose else None,
        engine=engine,
    )

    async def chat_session():
        try:
            await CliTransport().serve(agent)
        finally:
            await agent.aclose()

    try:
        asyncio.run(chat_session())
    except KeyboardInterrupt:
        pass

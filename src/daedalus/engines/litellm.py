"""The LiteLLM engine: daedalus's own agent loop over any model LiteLLM routes.

The loop from Agent._loop and _wrap_up, moved with mechanical substitutions (self._emit
to turn.emit, self.bundle.spec to turn.spec, and so on); tests/test_agent_tools.py is
its behaviour spec. Tool dispatch is split: this loop maps model-safe names back to
canonical ones, and turn.call_tool (Agent._call_tool) enforces the allowlist, approval
gates and provider.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import re

from daedalus.engines.base import EngineTurn
from daedalus.llm import messages_marked, prefix_facts, tools_marked
from daedalus.protocols import LLM, ToolCall
from daedalus.task import ReasonCode, Task, TaskState
from daedalus.tools.ask import ASK_TOOL, BLANK_QUESTION, question_of
from daedalus.tools.open import OPEN_TOOL


def _munge(name: str) -> str:
    """Canonical `server.tool` -> LLM-safe function name (models dislike dots)."""
    return name.replace(".", "__")


def _strip_image_parts(messages: list[dict]) -> list[dict]:
    """Checkpoint copies of the LLM messages drop image data URIs -- replay
    fidelity for images is not a promise this system makes (same trade the
    journal already made), and a 4-image turn would otherwise re-serialize
    ~100 MB per step."""
    stripped = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            text = " ".join(p.get("text", "") for p in content if p.get("type") == "text")
            stripped.append({**message, "content": text})
        else:
            stripped.append(message)
    return stripped


_SALVAGE_CAP = 4


def _json_objects(text: str):
    decoder = json.JSONDecoder()
    index = 0
    while True:
        start = text.find("{", index)
        if start == -1:
            return
        try:
            obj, consumed = decoder.raw_decode(text[start:])
        except ValueError:
            index = start + 1
            continue
        if isinstance(obj, dict):
            yield obj
        index = start + max(consumed, 1)


# Only JSON inside these tags is salvaged (#200): a reply that quotes tool-shaped
# JSON in prose ("you asked me to repeat this: {...}") is the model talking, not
# calling. An unclosed tag runs to the end of the reply (a cut-off answer).
_TAGGED = re.compile(r"<(tool_call|tools)>(.*?)(?:</\1>|\Z)", re.S)


def salvage_enabled(spec) -> bool:
    """tools.salvage_text_calls, or on by default only for a self-hosted endpoint."""
    if spec.tools.salvage_text_calls is not None:
        return spec.tools.salvage_text_calls
    return bool(spec.model.api_base)


def salvage_tool_calls(text: str, known: set[str]) -> list[ToolCall]:
    """Recover tool calls that local models emit as text instead of structure.

    (Qwen-Coder on vLLM writes {"name": ..., "arguments": ...} inside <tools>
    tags — mimicking the definition format — so the server parser misses it.)
    Only JSON inside <tool_call> or <tools> tags counts (#200).

    Known names get executed. Unknown-but-tool-shaped names (containing '__'
    or '.') are salvaged too so the loop answers with 'unknown tool' feedback
    the model can correct from, instead of dumping the blob on the user —
    execution is still hard-gated on the offered-tool map. Plain prose,
    malformed JSON, and non-toolish names pass through as text. Duplicates
    are collapsed (degenerating models repeat themselves) and at most
    _SALVAGE_CAP calls are taken per reply.
    """
    calls: list[ToolCall] = []
    seen: set[tuple] = set()
    tagged = (m.group(2) for m in _TAGGED.finditer(text))
    for obj in (o for span in tagged for o in _json_objects(span)):
        name, args = obj.get("name"), obj.get("arguments")
        if not isinstance(name, str) or not isinstance(args, dict):
            continue
        if name not in known and "__" not in name and "." not in name:
            continue
        key = (name, json.dumps(args, sort_keys=True, default=str))
        if key in seen:
            continue
        seen.add(key)
        calls.append(ToolCall(id=f"salvaged-{len(calls)}", name=name, arguments=args))
        if len(calls) == _SALVAGE_CAP:
            return calls
    return calls


# Appended to a repeated call's result when tools.max_repeats is set (#100).
_REPEAT_NOTE = (
    "\n\n[You already made this exact call just before this one. "
    "Use what you have, or try something different.]"
)


# Returned in place of running the call that reaches tools.max_repeats: the model is
# steered off a call that is not working before the loop gives up on the task.
_REPEAT_REFUSAL = (
    "[Not run: you have made this exact call {count} times in a row. It is not getting "
    "you anywhere. Try a different tool or different arguments, or answer with what you "
    "already have.]"
)

# A call's result when the task's time ran out before or while it ran.
_CUT_OFF = "[Not finished: the task ran out of time before this call returned.]"


def _landing(spec) -> float:
    """Seconds kept back from the task's deadline for the wrap-up call: one model
    call's timeout, and never more than a fifth of the task's time."""
    return min(spec.model.request_timeout, spec.task_timeout / 5)


def _duration(seconds: float) -> str:
    """A time limit as a person says it: "15 minutes", "90 seconds"."""
    if seconds >= 60 and seconds % 60 == 0:
        minutes = int(seconds // 60)
        return f"{minutes} minute{'' if minutes == 1 else 's'}"
    return f"{seconds:g} seconds"


# The result each tool call of a max_tokens-truncated reply gets instead of running.
_TRUNCATED_CALL = (
    'Tool call "{name}" was not executed: the reply hit the output token limit '
    "(max_tokens {max_tokens}), so its arguments may be truncated. Re-issue the tool "
    "call with complete arguments."
)

# tools.on_truncated: continue -- the user turn that follows a cut-off reply.
_CONTINUE_NOTE = (
    "Your previous reply was cut off by the output token limit before you finished. "
    "Continue from where you stopped; if you meant to call a tool, call it now."
)


_NOT_RUN_SIBLING = (
    "not run: another call in this reply was malformed, so none of them ran. "
    "Send the corrected calls again."
)


def malformed_reasons(
    tool_calls: list[ToolCall], resolve, offered: dict[str, set[str]]
) -> list[str | None]:
    """Why each call is malformed (tools.retry_malformed), None where it is fine.

    Malformed means the call can't be run as written: it names no offered tool,
    its arguments didn't parse as JSON (llm.py keeps them as {"_raw": text}), or
    it leaves out an argument the tool's listed schema requires. A call that runs
    and fails is not malformed; that is the tool's answer.
    """
    reasons: list[str | None] = []
    for call in tool_calls:
        name = resolve(call.name)
        if name is None:
            reasons.append(
                f"unknown tool {call.name!r}; the tools you can call are "
                + ", ".join(sorted(offered))
            )
            continue
        if set(call.arguments) == {"_raw"}:
            reasons.append(
                f"the arguments for {call.name} are not valid JSON: "
                f"{str(call.arguments['_raw'])[:200]!r}"
            )
            continue
        missing = sorted(offered.get(_munge(name), set()) - set(call.arguments))
        reasons.append(
            f"{call.name} is missing required argument(s): {', '.join(missing)}"
            if missing else None
        )
    return reasons


def malformed_faults(tool_calls: list[ToolCall], reasons: list[str | None]) -> list[dict]:
    """The trace's view of malformed_reasons: the call's name and the kind of fault,
    plus the size of unparsed arguments, and nothing the model wrote in them."""
    faults = []
    for call, why in zip(tool_calls, reasons, strict=True):
        if why is None:
            continue
        if why.startswith("unknown tool"):
            faults.append({"name": call.name, "fault": "unknown_tool"})
        elif set(call.arguments) == {"_raw"}:
            faults.append({"name": call.name, "fault": "invalid_json",
                           "chars": len(str(call.arguments["_raw"]))})
        else:
            faults.append({"name": call.name, "fault": "missing_arguments"})
    return faults


def _arguments_key(arguments: dict) -> str:
    """Canonical form of a call's arguments, so key order doesn't hide a repeat."""
    return json.dumps(arguments, sort_keys=True, default=str)


def _to_openai(spec: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": _munge(spec["name"]),
            "description": spec.get("description", ""),
            "parameters": spec.get("parameters", {"type": "object", "properties": {}}),
        },
    }


_STUB_PREFIX = "[earlier result removed to save context: "


# Lines worth keeping when a result is stubbed: the one line that mattered in a long
# build or test log (architect pattern b1df1649ab83d416). Broad on purpose, capped below.
_ERROR_LINE = re.compile(
    r"error|fail|exception|traceback|panic|fatal|denied|refused|timed out|assert"
    r"|segfault|undefined reference|cannot find|not found|warning",
    re.I,
)
_ERROR_LINES_MAX, _ERROR_LINE_CHARS = 12, 300
#: Rough characters per token, for the stop-when-under-target check. The prompt's real
#: size comes back on the next call's usage; this only decides when to stop stubbing.
_CHARS_PER_TOKEN = 4


def _error_lines(content: str) -> list[str]:
    kept = [line.strip()[:_ERROR_LINE_CHARS] for line in content.splitlines()
            if _ERROR_LINE.search(line)]
    return kept[:_ERROR_LINES_MAX]


def _read_key(name: str, arguments: str):
    """((tool, path), part) for a call that reads a file, else None. `part` is None for
    a whole-file read and (offset, limit) for a read of part of it (files.read takes
    both). An earlier read is a stale view (architect pattern 0486f0e9971c61be) only
    when a later read of the same file covers it: a whole-file read, or the same part.
    Lines 1-200 then 201-400 of one file are two parts, and neither replaces the other."""
    if not name.endswith("read"):
        return None
    try:
        args = json.loads(arguments or "{}")
        path = args.get("path")
    except (ValueError, AttributeError):
        return None
    if not (isinstance(path, str) and path):
        return None
    offset, limit = args.get("offset"), args.get("limit")
    # Only scalars make a part: a list or object here (a malformed call, which
    # files.read refuses) is not a read of anything, and would not hash.
    if not all(v is None or isinstance(v, (int, str)) for v in (offset, limit)):
        return None
    part = None if offset is None and limit is None else (offset, limit)
    return (name, path), part


def compact_tool_results(
    messages: list[dict],
    *,
    keep_recent: int,
    min_chars: int,
    target_chars: int | None = None,
    succeeded: set | None = None,
) -> tuple:
    """Stub old tool results (tools.compact) until target_chars are removed.

    Candidates are the tool results older than the newest keep_recent, longer than
    min_chars, text, and not already stubbed. Stale file views go first: a read is
    stale when a later read of the same file that succeeded takes the whole file or
    the same part (offset, limit); two different parts of one file are both kept.
    `succeeded` holds the ids of the tool calls that returned a result (outcome ok
    or empty); a later read that failed (refused, too large, gone) covers nothing.
    None counts every call as succeeded. Then the rest, oldest first. With
    target_chars None every candidate is stubbed.

    Each stub keeps its message slot and tool_call_id, names the call and its size so
    the model can make it again, and carries up to 12 error-looking lines from the
    result, so a failing test's message outlives its log. A stubbed message is
    replaced, not edited, so anything else holding the old dict sees no change.
    Returns (count, chars removed).
    """
    calls, order = {}, []
    for message in messages:
        for call in message.get("tool_calls") or ():
            function = call.get("function", {})
            entry = (function.get("name", "?"), function.get("arguments", ""))
            calls[call.get("id")] = entry
            order.append((call.get("id"), _read_key(*entry)))
    # Walk newest first: per file, the parts read later and whether a later read took
    # the whole file. An earlier read is stale when one of those covers it. Only a
    # later read that succeeded covers anything.
    later: dict = {}
    stale = set()
    for call_id, key in reversed(order):
        if key is None:
            continue
        file, part = key
        whole, parts = later.setdefault(file, [False, set()])
        if whole or part in parts:
            stale.add(call_id)
        if succeeded is not None and call_id not in succeeded:
            continue
        if part is None:
            later[file][0] = True
        else:
            parts.add(part)

    tool_slots = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    candidates = []
    for i in tool_slots[: max(len(tool_slots) - keep_recent, 0)]:
        content = messages[i].get("content")
        if not isinstance(content, str) or len(content) <= min_chars:
            continue
        if content.startswith(_STUB_PREFIX):
            continue
        candidates.append(i)
    candidates.sort(key=lambda i: (messages[i].get("tool_call_id") not in stale, i))

    count = removed = 0
    for i in candidates:
        if target_chars is not None and removed >= target_chars:
            break
        content = messages[i]["content"]
        call_id = messages[i].get("tool_call_id")
        name, arguments = calls.get(call_id, ("?", ""))
        if len(arguments) > 200:
            arguments = arguments[:200] + "..."
        why = " (a later read of the same file replaced it)" if call_id in stale else ""
        stub = (
            f"{_STUB_PREFIX}{name} {arguments} returned {len(content)} characters{why}. "
            "Make the call again if you still need them.]"
        )
        errors = _error_lines(content)
        if errors:
            stub += "\nError-looking lines it contained:\n" + "\n".join(errors)
        if len(stub) >= len(content):
            continue  # a stub this long would save nothing; keep the result whole
        messages[i] = {**messages[i], "content": stub}
        count += 1
        removed += len(content) - len(stub)
    return count, removed


def _assistant_message(text: str, tool_calls: list[ToolCall]) -> dict:
    return {
        "role": "assistant",
        "content": text or None,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
            }
            for call in tool_calls
        ],
    }


class LiteLLMEngine:
    """Calls the model once per step and runs the tool calls it asks for."""

    name = "litellm"

    def __init__(self, llm: LLM):
        self.llm = llm

    def _caching(self) -> bool:
        """Whether this client wants prompt-cache markers on its requests
        (LiteLLMClient.caches, from the bundle's model.cache). A client that does
        not say so is sent none."""
        return getattr(self.llm, "caches", False) is True

    async def run(self, turn: EngineTurn) -> Task:
        task, messages, allowed = turn.task, turn.messages, turn.tools
        spec, emit = turn.spec, turn.emit
        # Tools opened on demand (tools.defer_over, daedalus/tools/open.py): the
        # definitions in `held` wait until their service is open, and the built-in
        # tools.open is sent with the rest. None, the usual case, holds nothing back.
        # A provider's own tool of that name is held too, so the name is sent once.
        deferral = turn.deferral
        held = deferral.names() | {OPEN_TOOL} if deferral is not None else frozenset()
        # By name, whatever order the providers listed them in: the tool definitions
        # open the part of a request a provider's prompt cache can reuse, and a
        # listing that comes back in another order would otherwise read as a new one.
        llm_tools = [
            _to_openai(tool)
            for tool in sorted(allowed, key=lambda tool: tool["name"])
            if tool["name"] not in held
        ] or None
        if deferral is not None:
            # Last of the definitions every call sends, so the cache marker
            # (tools_marked) is on it and covers them. An open service's definitions
            # go after it, so opening one leaves everything up to the marker as it was.
            llm_tools = [*(llm_tools or []), _to_openai(deferral.spec())]
        caching = self._caching()
        sent_tools = tools_marked(llm_tools) if caching else llm_tools
        stable_chars = turn.stable_chars
        # Every tool the model may call: with a deferral that is more than it was
        # sent, and a call to one whose service is not open still resolves and runs.
        known = allowed if deferral is None else [*allowed, deferral.spec()]
        by_munged = {_munge(tool["name"]): tool["name"] for tool in known}
        by_bare: dict[str, list[str]] = {}
        for tool in known:
            by_bare.setdefault(tool["name"].rsplit(".", 1)[-1], []).append(tool["name"])

        def resolve(name: str) -> str | None:
            """Canonical name for a model-returned one. Gemini sometimes drops the
            server prefix (`remember` for `colleagues__remember`, #167); accept that
            only when exactly one offered tool ends in it."""
            if name in by_munged:
                return by_munged[name]
            matches = by_bare.get(name, [])
            return matches[0] if len(matches) == 1 else None

        budget = turn.budget
        retry_malformed = spec.tools.retry_malformed
        offered = {
            _munge(tool["name"]): set((tool.get("parameters") or {}).get("required") or ())
            for tool in known
        }

        async def ask(sent: list[dict]):
            """One model call with its usage, budget and trace events, and text
            salvage. Returns (response, tool calls, cut by max_tokens)."""
            # Markers go on a copy: `sent` is the list the loop keeps and checkpoints.
            request = messages_marked(sent, stable_chars=stable_chars) if caching else sent
            # The services open now, in their fixed order: one opened in the step
            # before has its definitions in this call. None without a deferral.
            opened = (
                [_to_openai(tool) for tool in deferral.opened()] if deferral is not None else None
            )
            response = await self.llm.complete(
                request, tools=[*sent_tools, *opened] if opened else sent_tools
            )
            # One event per model call, budget or not (#268): the run record and
            # log-summed token totals both read it. The hash and sizes say what the
            # cacheable opening of this request was, so a call that read nothing
            # from the cache can be told from one whose opening changed.
            emit(
                "usage",
                model=getattr(self.llm, "model", None),
                **response.usage_fields(),
                **prefix_facts(sent, llm_tools, stable_chars=stable_chars, opened=opened),
            )
            truncated = response.finish_reason == "length"
            if truncated:
                # Silent truncation looks like a complete reply to every
                # surface downstream (finding #27, born as kobo #1/#4) —
                # trace it AND mark the reply so operators see the cut.
                emit("truncated", max_tokens=spec.model.max_tokens)
            budget.spend(response.tokens_spent())
            if budget.remaining() is not None:
                emit(
                    "budget",
                    spent=response.tokens_spent(),
                    remaining=budget.remaining(),
                )
            if response.reasoning:
                emit("reasoning", text=response.reasoning)
            tool_calls = response.tool_calls
            if not tool_calls and llm_tools and salvage_enabled(spec):
                tool_calls = salvage_tool_calls(response.text, set(by_munged))
                if tool_calls:
                    emit("salvage", count=len(tool_calls))
            return response, tool_calls, truncated

        last_attempt = ""
        context_limit = spec.tools.context_tokens
        max_repeats = spec.tools.max_repeats
        last_key, streak, repeated = None, 0, ""
        # Ids of the tool calls that returned a result this run (tools.compact: only a
        # read that succeeded makes an earlier read of the same file stale).
        succeeded: set[str] = set()
        exhausted = "steps"
        # Time is the bound every task has (task_timeout). With a wrap-up to give,
        # the loop lands before the Agent's deadline: past `land_at` it takes no new
        # step, and a model or tool call still running then is cut there, so the last
        # call has time to answer from what was found. With on_exhausted "stop" there
        # is nothing to land for, and the Agent's deadline ends the run as before.
        clock = asyncio.get_running_loop()
        land_at = None
        if turn.deadline is not None and spec.tools.on_exhausted == "wrap_up":
            land_at = turn.deadline - _landing(spec)
        max_steps = spec.tools.max_steps
        for _ in range(max_steps) if max_steps is not None else itertools.count():
            if land_at is not None and clock.time() >= land_at:
                exhausted = "time"
                break
            await turn.checkpoints.save(
                task.id,
                {
                    "task": task.model_dump(exclude={"history": {"__all__": {"images"}}}),
                    "messages": _strip_image_parts(messages),
                },
            )
            if budget.remaining() == 0:
                emit("loop_limit", reason="budget")
                # checkpoint intentionally kept: re-fund and resume()
                # The reply is read by HUMANS on every surface (a Slack
                # channel got the raw sentinel once, as an agent's entire
                # answer); machines key on state/reason, never this text.
                return task.reply(
                    "I had to stop before finishing -- this task ran past "
                    f"my token budget ({spec.model.budget.per_task_tokens}). "
                    "A narrower ask may fit; my operator can raise the limit.",
                    state=TaskState.FAILED,
                    reason=ReasonCode.BUDGET_EXHAUSTED,
                )
            try:
                async with asyncio.timeout_at(land_at) as landing:
                    response, tool_calls, truncated = await ask(messages)
                    # tools.retry_malformed: a reply whose calls name no offered tool
                    # or carry arguments that don't parse is asked again off the
                    # record. The history the model reads next holds only the reply
                    # that was finally used. 0 (the default) = never: the reply is
                    # used as it came. The retries share the step's landing: a re-ask
                    # still running at land_at is cut like any other model call.
                    # A reply cut off by max_tokens is not retried: its unparsed
                    # arguments are the cut, not a fault, and the truncation guard
                    # below tells the model the real reason. Nor is one whose prompt
                    # already reached context_tokens: the re-ask would be larger still.
                    for attempt in range(1, retry_malformed + 1):
                        reasons = malformed_reasons(tool_calls, resolve, offered)
                        if (
                            truncated
                            or not any(reasons)
                            or budget.remaining() == 0
                            or (
                                context_limit
                                and response.input_tokens is not None
                                and response.input_tokens >= context_limit
                            )
                        ):
                            break
                        # The trace says what kind of fault each call had, never
                        # its text: a bad-JSON reason quotes the raw arguments,
                        # which can hold whatever the agent read, and /events
                        # redacts content only for the event types in
                        # transports/a2a.py _CONTENT_FIELDS.
                        emit("malformed_retry", attempt=attempt,
                             faults=malformed_faults(tool_calls, reasons))
                        scratch = [*messages, _assistant_message(response.text, tool_calls)]
                        scratch += [
                            {
                                "role": "tool",
                                "tool_call_id": call.id,
                                "content": f"error: {why}" if why else _NOT_RUN_SIBLING,
                            }
                            for call, why in zip(tool_calls, reasons, strict=True)
                        ]
                        response, tool_calls, truncated = await ask(scratch)
            except TimeoutError:
                if not landing.expired():
                    raise  # the model call's own timeout, not ours to relabel
                exhausted = "time"
                break
            if (
                context_limit
                and response.input_tokens is not None
                and response.input_tokens >= context_limit
                and (tool_calls or (truncated and spec.tools.on_truncated == "continue"))
            ):
                # Stop before the tool results grow the context further (#98). Ahead of
                # both truncated paths below: refusing a cut-off reply's calls, or asking
                # it to continue, sends a still larger prompt, so it must not get past
                # the limit either. A final answer is still returned whatever its size.
                emit("context_limit", input_tokens=response.input_tokens)
                exhausted = "context"
                break
            if not tool_calls:
                if truncated and spec.tools.on_truncated == "continue":
                    # A reply cut off before it finished is not an answer: ask the
                    # model to carry on. Still bounded by the task's time, and by
                    # max_steps when one is set.
                    emit("truncated_continue", max_tokens=spec.model.max_tokens)
                    messages.append({"role": "assistant", "content": response.text or ""})
                    messages.append({"role": "user", "content": _CONTINUE_NOTE})
                    continue
                await turn.checkpoints.drop(task.id)
                text = response.text
                if truncated:
                    text += (
                        f"\n\n[reply truncated: hit the model's max_tokens "
                        f"limit ({spec.model.max_tokens})]"
                    )
                    if spec.tools.on_truncated == "fail":
                        return task.reply(
                            text, state=TaskState.FAILED, reason=ReasonCode.BUDGET_EXHAUSTED
                        )
                return task.reply(text)
            if truncated:
                # The tool calls of a reply cut off by max_tokens may carry truncated
                # arguments (a half-written file, a cut command). Run none of them and
                # tell the model why, so it can re-issue them (as pi does in
                # agent-loop.ts failToolCallsFromTruncatedMessage). Salvaged text
                # calls are cut the same way and are refused the same way.
                emit("truncated_calls", count=len(tool_calls))
                messages.append(_assistant_message(response.text, tool_calls))
                for call in tool_calls:
                    canonical = resolve(call.name) or call.name
                    note = _TRUNCATED_CALL.format(name=canonical, max_tokens=spec.model.max_tokens)
                    emit("tool_result", name=canonical, content=note, outcome="error")
                    last_attempt = f"{canonical} -> {note[:200]}"
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": note})
                continue
            # ask.person is the end of the turn (#312): the task stops input-required
            # with the question as its reply, and no call of this step runs. A call
            # with no question is not an end: it is an error result for that call
            # alone (below), and the step's other calls run as usual.
            if any(resolve(call.name) == ASK_TOOL for call in tool_calls):
                ended = await self._ask_person(turn, tool_calls, resolve)
                if ended is not None:
                    return ended
            # The same call with the same arguments, over and over, is a model stuck
            # in a loop (#100): each repeat costs a step and returns what it already
            # has. Count consecutive identical calls, across steps and within one.
            # The call that reaches max_repeats is refused below with a note to
            # change course; the loop ends only when the model makes it yet again.
            streaks = []
            for call in tool_calls:
                key = (resolve(call.name) or call.name, _arguments_key(call.arguments))
                streak = streak + 1 if key == last_key else 1
                last_key = key
                streaks.append(streak)
                if max_repeats and streak > max_repeats and not repeated:
                    repeated = key[0]
            if repeated:
                emit("repeat_limit", name=repeated, count=max_repeats)
                exhausted = "repeats"
                break

            messages.append(_assistant_message(response.text, tool_calls))
            for call, n in zip(tool_calls, streaks, strict=True):
                # Tier-1 re-check: a hallucinated name misses the map.
                name = resolve(call.name)
                canonical = name or call.name  # trace speaks canonical
                if name is not None and call.name not in by_munged:
                    emit("bare_tool_name", given=call.name, resolved=name)
                emit("tool_call", name=canonical, arguments=call.arguments)
                if name is None:
                    result = f"error: unknown or disallowed tool {call.name!r}"
                elif name == ASK_TOOL:
                    # Only a blank ask gets here (a real one ended the turn above). It
                    # is traced like any call but runs nothing and passes no gate.
                    result = BLANK_QUESTION
                elif max_repeats and n == max_repeats:
                    emit("repeat_refused", name=canonical, count=n)
                    result = _REPEAT_REFUSAL.format(count=n)
                elif exhausted == "time":
                    result = _CUT_OFF  # an earlier call in this step ran out the clock
                elif deferral is not None and name == OPEN_TOOL:
                    # The engine's own tool, like ask.person: it runs nothing and
                    # passes no gate. What it opened is sent with the next model call.
                    result, fresh = deferral.call(call.arguments)
                    if fresh:
                        emit("tools_opened", services=fresh, by="model")
                else:
                    if deferral is not None:
                        # A call to a tool whose service is not open (the model knew
                        # its name from the conversation or a skill): open it and run
                        # the call. Agent._call_tool decides whether it may run.
                        service = deferral.use(name)
                        if service is not None:
                            emit("tools_opened", services=[service], by="call")
                    try:
                        async with asyncio.timeout_at(land_at) as landing:
                            result = await turn.call_tool(name, call.arguments)
                    except TimeoutError:
                        if not landing.expired():
                            raise
                        exhausted = "time"
                        result = _CUT_OFF
                # How the call ended, from the code path (#268). Read before the
                # repeat note: a str `+` drops it.
                outcome = (
                    getattr(result, "outcome", None)
                    if name is not None and name != ASK_TOOL else "error"
                )
                if outcome in ("ok", "empty"):
                    succeeded.add(call.id)  # tools.compact: only these cover a read
                if max_repeats and 1 < n < max_repeats:
                    result += _REPEAT_NOTE
                emit("tool_result", name=canonical, content=result,
                     **({"outcome": outcome} if outcome else {}))
                last_attempt = f"{canonical} -> {result[:200]}"
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": result}
                )
            if exhausted == "time":
                break
            # tools.compact: once this prompt reached at_tokens, stub the old results
            # before the next call sends them all again. Unset = never. Past the time
            # check above, so the step that ran out of time is not compacted: the
            # wrap-up sees its results, and everything an earlier compaction left whole.
            compact = spec.tools.compact
            if (
                compact is not None
                and response.input_tokens is not None
                and response.input_tokens >= compact.at_tokens
            ):
                # Stop stubbing once the prompt is estimated back under target_ratio
                # of at_tokens, so a compaction removes a block at once and then lets
                # the prompt grow again: the cache prefix changes once per compaction,
                # not every step (architect pattern a11f2890707d55bb).
                target_tokens = int(compact.at_tokens * compact.target_ratio)
                over = max(response.input_tokens - target_tokens, 0)
                count, removed = compact_tool_results(
                    messages,
                    keep_recent=compact.keep_recent,
                    min_chars=compact.min_chars,
                    target_chars=over * _CHARS_PER_TOKEN,
                    succeeded=succeeded,
                )
                if count:
                    emit(
                        "compact",
                        input_tokens=response.input_tokens,
                        results=count,
                        chars_removed=removed,
                    )

        emit("loop_limit", reason=exhausted)
        detail = (
            f" The last thing I tried: {last_attempt}." if last_attempt else ""
        )
        if exhausted == "time":
            limit = _duration(spec.task_timeout)
            why = f"time ({limit})"
            reason = ReasonCode.ESCALATION  # 704, as the Agent's own deadline reports
            stopped = (
                "I had to stop before finishing -- this task ran past the "
                f"{limit} I have for one request.{detail} A narrower ask may fit; "
                "my operator can raise the limit (task_timeout)."
            )
        elif exhausted == "repeats":
            why = f"new things to try (I kept making the same {repeated} call)"
            reason = ReasonCode.POLICY_VIOLATION
            stopped = (
                "I had to stop before finishing -- I kept making the same "
                f"{repeated} call and it was not getting me anywhere.{detail} "
                "Try rephrasing the ask."
            )
        elif exhausted == "context":
            why = f"room in my context ({context_limit} tokens)"
            reason = ReasonCode.BUDGET_EXHAUSTED
            stopped = (
                "I had to stop before finishing -- this task reached my context "
                f"limit of {context_limit} tokens.{detail} A narrower ask may fit; "
                "my operator can raise the limit."
            )
        else:
            why = f"tool steps ({spec.tools.max_steps})"
            reason = ReasonCode.POLICY_VIOLATION
            stopped = (
                "I had to stop before finishing -- this task needed more than "
                f"the {spec.tools.max_steps} tool steps I'm allowed "
                f"in one go.{detail} A narrower ask may fit; my operator can "
                "raise the limit."
            )
        # A spent per_task_tokens budget is a hard stop: the wrap-up is one more model
        # call, so it only runs while budget remains (NoBudget reports None).
        if spec.tools.on_exhausted == "wrap_up" and budget.remaining() != 0:
            partial = await self._wrap_up(turn, messages, why, budget)
            if partial:
                return task.reply(partial, state=TaskState.FAILED, reason=reason)
        return task.reply(stopped, state=TaskState.FAILED, reason=reason)

    async def _ask_person(self, turn, tool_calls, resolve) -> Task | None:
        """The turn's end, when a step called ask.person with a question: the task
        ends input-required, reason 700. None when it had none to ask: the step then
        goes on, the blank call answered with an error and the other calls run."""
        for call in tool_calls:
            if resolve(call.name) == ASK_TOOL:
                question = question_of(call.arguments)
                if question is not None:
                    turn.emit("tool_call", name=ASK_TOOL, arguments=call.arguments)
                    # The tool's description tells the model to call it alone; any
                    # call beside it is not run, and the trace says which.
                    skipped = [resolve(c.name) or c.name for c in tool_calls if c is not call]
                    if skipped:
                        turn.emit("ask_skipped_calls", names=skipped)
                    await turn.checkpoints.drop(turn.task.id)
                    turn.emit("input_required", question=question)
                    return turn.task.reply(
                        question,
                        state=TaskState.INPUT_REQUIRED,
                        reason=ReasonCode.HUMAN_INPUT_REQUIRED,
                    )
        return None

    async def _wrap_up(
        self, turn: EngineTurn, messages: list[dict], why: str, budget
    ) -> str | None:
        """One last call with no tools offered: the best answer from what the loop
        already found, marked partial (#98). None when it fails or says nothing,
        so the caller falls back to the plain stop message."""
        from daedalus.llm import LLMError

        ask = (
            f"You have run out of {why} for this task, so this is your last turn and "
            "you cannot call any tools. Using only what you have already found, give "
            "your best answer now, and say plainly what you did not get to."
        )
        sent = [*messages, {"role": "user", "content": ask}]
        # No marker on the last message: this call offers no tools, so its opening
        # is not the one the loop's calls wrote, and nothing reads what it would write.
        request = (
            messages_marked(sent, stable_chars=turn.stable_chars, tail=False)
            if self._caching()
            else sent
        )
        try:
            response = await self.llm.complete(request, tools=None)
        except LLMError as exc:
            turn.emit("wrap_up", ok=False, error=str(exc)[:500])
            return None
        turn.emit(
            "usage",
            model=getattr(self.llm, "model", None),
            **response.usage_fields(),
            **prefix_facts(sent, None, stable_chars=turn.stable_chars),
        )
        budget.spend(response.tokens_spent())
        if response.reasoning:
            turn.emit("reasoning", text=response.reasoning)
        text = response.text.strip()
        turn.emit("wrap_up", ok=bool(text))
        if not text:
            return None
        if response.finish_reason == "length":
            # Same as the loop's own final reply (finding #27): a cut-off answer must
            # not read as complete, least of all at a small model's context ceiling.
            turn.emit("truncated", max_tokens=turn.spec.model.max_tokens)
            text += (
                f"\n\n[reply truncated: hit the model's max_tokens limit "
                f"({turn.spec.model.max_tokens})]"
            )
        return f"{text}\n\n[partial answer: I ran out of {why} before finishing]"

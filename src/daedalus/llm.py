"""LiteLLM-backed model invocation. Route strings only — no provider SDKs in core."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import TYPE_CHECKING

from daedalus.protocols import LLMResponse, ToolCall

if TYPE_CHECKING:
    from daedalus.bundle import SamplingSpec, ThinkingSpec

log = logging.getLogger(__name__)


def _count(usage, name: str) -> int | None:
    """A usage count as reported, or None when the provider left it out (#268).
    Not `or 0`: an unreported count must not read as zero."""
    value = getattr(usage, name, None)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class LLMError(RuntimeError):
    pass


class SpendLimitReached(LLMError):
    """The model gateway refused the call because the key's spend limit is used up.

    Not a fault to retry or to show raw: the agent says so in plain words and the
    task ends 702 (Agent._loop)."""


# What a LiteLLM proxy says when a key, team or user is over its budget. The status
# code differs by version (400, 429), so the words are what is matched.
_SPEND_REFUSALS = ("budget has been exceeded", "exceededbudget", "budget_exceeded")

# Read by people on every surface; machines key on the state and reason.
SPEND_LIMIT_REPLY = (
    "I can't answer right now: I've reached the spend limit set for my model calls. "
    "An admin can raise it; otherwise I can answer again once the limit resets."
)


def is_spend_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(words in lowered for words in _SPEND_REFUSALS)


# --- thinking, apart from the visible reply (tenishai/daedalus#240) -----------------
#
# Every provider-specific fact about thinking lives in this one table. A row names the
# routes it covers as (prefix, needle-or-None) pairs, first match wins, and the comment
# says what each mode sends; `thinking_kwargs` below reads it and nothing else does.
# Routes no row covers are sent nothing. The provider prefix decides, so a Claude served
# through an OpenAI-compatible proxy (`openai/claude-...`) takes the openai row.
#
#   anthropic   `anthropic/`, `vertex_ai/claude*`, `bedrock/anthropic*`, bare `claude*`.
#               on (and auto on a known reasoning model, Claude 3.7 or later): litellm's
#               `thinking={"type": "enabled", "budget_tokens": N}`, and the request's
#               max_tokens raised by N so the answer keeps its own budget. The pinned
#               litellm (1.104.2) translates that shape for the models that no longer
#               take a budget (4.7 and the 5 families: adaptive thinking plus an effort
#               level derived from N, 1024 low / 2048 medium / 4096 high / 8192 xhigh),
#               and forwards it as is to the models that do. off: nothing is sent, which
#               is "no thinking" on models that think only when asked, and the model's
#               default on those that always think (`disabled` is a 400 there, and the
#               vertex route does not drop it for us).
#   openai      `openai/`, `hosted_vllm/`: OpenAI-compatible servers in front of Qwen-style
#               models, which read `chat_template_kwargs.enable_thinking` from the body.
#               off sends False, on sends True (max_tokens raised by N, since vLLM counts
#               the think-trace against it), auto sends nothing: whether the model
#               reasons at all is unknown from its id. A proxy in front of a hosted
#               model refuses a body with a field it does not know, and the id does
#               not say which kind of server answers. So a refusal that names the
#               field is answered by asking again without it, and the client stops
#               sending it (`_refuses_template_kwargs` below).
_THINKING_ROUTES: tuple[tuple[str, tuple[tuple[str, str | None], ...]], ...] = (
    (
        "anthropic",
        (
            ("anthropic/", None),
            ("claude", None),
            ("vertex_ai/", "claude"),
            ("bedrock/", "anthropic"),
        ),
    ),
    ("openai", (("openai/", None), ("hosted_vllm/", None))),
)

#: Thinking tokens allowed on top of max_tokens when a bundle or tier names none.
DEFAULT_THINKING_BUDGET = 4096

#: The first Claude generation that thinks on request (3.7); everything from there on
#: is a reasoning model, so `auto` asks it to think with a budget of its own.
_FIRST_REASONING_CLAUDE = (3, 7)
_CLAUDE_VERSION = re.compile(r"claude-(?:[a-z]+-)*(\d+)(?:-(\d+))?")


def _thinking_family(model: str) -> str | None:
    lowered = model.lower()
    for family, routes in _THINKING_ROUTES:
        for prefix, needle in routes:
            if lowered.startswith(prefix) and (needle is None or needle in lowered):
                return family
    return None


def is_reasoning_claude(model: str) -> bool:
    """Whether a Claude route names a generation that thinks (3.7 and later). An id
    with no version in it is unknown, so `auto` leaves it alone."""
    found = _CLAUDE_VERSION.search(model.lower())
    if not found:
        return False
    major, minor = int(found.group(1)), int(found.group(2) or 0)
    return (major, minor) >= _FIRST_REASONING_CLAUDE


def thinking_kwargs(
    model: str, spec: ThinkingSpec | None, max_tokens: int
) -> tuple[dict, int]:
    """The litellm kwargs for `spec` on `model`, and the max_tokens to send.

    Returns ({}, max_tokens) whenever nothing is asked for: routes the table above
    does not know, `auto` on a model whose reasoning is unknown, and `off` where the
    route has no way to say so. Pure, so the contract tests read it directly.
    """
    mode = spec.mode if spec is not None else "auto"
    budget = (spec.budget_tokens if spec is not None else None) or DEFAULT_THINKING_BUDGET
    family = _thinking_family(model)
    if family == "anthropic":
        if mode == "on" or (mode == "auto" and is_reasoning_claude(model)):
            return (
                {"thinking": {"type": "enabled", "budget_tokens": budget}},
                max_tokens + budget,
            )
        return {}, max_tokens
    if family == "openai":
        if mode == "off":
            return {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}, max_tokens
        if mode == "on":
            return (
                {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
                max_tokens + budget,
            )
    return {}, max_tokens


def _refuses_template_kwargs(exc: Exception, kwargs: dict) -> bool:
    """Whether the provider refused this request for the `chat_template_kwargs` it
    carried. The words are the contract: every server that refuses the field names
    it, and the status code differs between them."""
    return (
        "chat_template_kwargs" in (kwargs.get("extra_body") or {})
        and "chat_template_kwargs" in str(exc)
    )


def _without_template_kwargs(kwargs: dict) -> dict:
    body = {k: v for k, v in kwargs["extra_body"].items() if k != "chat_template_kwargs"}
    rest = {k: v for k, v in kwargs.items() if k != "extra_body"}
    return {**rest, "extra_body": body} if body else rest


#: Sampling fields litellm passes as top-level kwargs on every route it maps them for.
_TOP_LEVEL_SAMPLING = ("temperature", "top_p", "presence_penalty", "frequency_penalty")
#: Fields litellm's OpenAI-compatible route drops at top level; they ride in extra_body,
#: which vLLM, llama.cpp, SGLang and OpenRouter read.
_BODY_SAMPLING = ("top_k", "min_p", "repetition_penalty")


def sampling_kwargs(
    model: str,
    sampling: SamplingSpec | None,
    by_thinking: dict[str, SamplingSpec] | None,
    thinking: ThinkingSpec | None,
) -> dict:
    """The litellm kwargs for a model's sampling: `sampling`, then the entry for an
    explicit thinking mode on top, field by field (after pi's resolveSamplingParams,
    packages/ai/src/api/simple-options.ts). Unset fields are not sent, so nothing set
    means {} and the request is byte-for-byte what it was before sampling existed.

    Claude routes refuse it: daedalus refuses sampling on any Claude route (by the
    route's prefix), because recent Claude models reject these parameters, and it
    does not try to tell model generations apart. Refusing at load says so once,
    where it can be fixed, instead of 400s at run time."""
    merged: dict = {}
    for spec in (sampling, (by_thinking or {}).get(thinking.mode) if thinking else None):
        if spec is not None:
            merged.update(spec.model_dump(exclude_none=True))
    if not merged:
        return {}
    if _thinking_family(model) == "anthropic":
        from daedalus.bundle import BundleError

        raise BundleError(
            f"model.sampling sets {', '.join(sorted(merged))} for {model}; daedalus "
            "refuses sampling on any Claude route, because recent Claude models reject "
            "these parameters; remove model.sampling for Claude routes"
        )
    kwargs = {k: merged[k] for k in _TOP_LEVEL_SAMPLING if k in merged}
    body = {k: merged[k] for k in _BODY_SAMPLING if k in merged}
    if body:
        kwargs["extra_body"] = body
    return kwargs


def _merge_kwargs(base: dict, extra: dict) -> dict:
    """`base` with `extra` laid over it; the two extra_body dicts are combined, not
    replaced, so thinking's chat_template_kwargs and sampling's top_k both go."""
    merged = {**base, **extra}
    if "extra_body" in base and "extra_body" in extra:
        merged["extra_body"] = {**base["extra_body"], **extra["extra_body"]}
    return merged


_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_SPECIAL_TOKEN = re.compile(r"<\|[^|>]{1,32}\|>")


def strip_special_tokens(text: str) -> str:
    """Remove chat-format special tokens (<|im_start|>, <|endoftext|>, ...)
    that degenerating local models leak into their output."""
    return _SPECIAL_TOKEN.sub("", text).strip()


def split_reasoning(text: str) -> tuple[str, str]:
    """Split a reasoning model's think-trace from its answer.

    Handles both ``<think>...</think>`` and the vLLM/R1 chat-template case
    where the opening tag is consumed and only ``</think>`` remains.
    Returns (reasoning, answer).
    """
    if _THINK_CLOSE not in text:
        return "", text
    reasoning, _, answer = text.rpartition(_THINK_CLOSE)
    return reasoning.replace(_THINK_OPEN, "").strip(), answer.strip()


# --- the prompt cache: a prefix that stays the same, and markers on it ----------------
#
# A provider's prompt cache reuses a request's opening only while it is the same, byte
# for byte, as one sent a few minutes before. Anthropic reads a request as the tool
# definitions, then the system prompt, then the conversation, and caches up to each
# `cache_control` marker (four a request at most). daedalus sends three:
#
#   1. on the last tool definition: the tools, which change only when a listing does;
#   2. on the stable system block (the persona, the owners' rules, the skills index:
#      Agent._stable_system), with the part that changes from task to task after it,
#      in a block of its own with no marker;
#   3. on the last message of the request, so the next model call of the same task
#      reads everything this one sent.
#
# The engine places all three (engines/litellm.py), because it knows the tools and
# where the stable block ends. A request that reaches LiteLLMClient with a plain system
# string (the memory lanes, the wrap-up) gets the system marker alone, as before.
# The lifetime is the provider's default, five minutes.

_EPHEMERAL = {"type": "ephemeral"}


def cache_wanted(mode: str, model: str | None) -> bool:
    """Whether a request to `model` carries prompt-cache markers, for the bundle's
    `model.cache`. `auto` marks an id with "claude" in it (direct, vertex_ai/,
    bedrock/, or a proxy label that names the model) and nothing else; `on` marks
    whatever the id says, for a gateway whose label does not name the model behind
    it; `off` never marks."""
    if mode == "on":
        return True
    if mode == "off":
        return False
    return "claude" in (model or "").lower()


def system_split(messages: list[dict], stable_chars: int = 0) -> tuple[str, str]:
    """(stable, volatile): the system message's text, cut where its stable block ends.
    With no cut known (0, or one outside the text) the whole text is the stable part,
    which is what a single marker on the system prompt covers. ("", "") when the
    request does not open with a system message whose content is a string."""
    if not messages or messages[0].get("role") != "system":
        return "", ""
    content = messages[0].get("content")
    if not isinstance(content, str):
        return "", ""
    if not 0 < stable_chars < len(content):
        return content, ""
    return content[:stable_chars], content[stable_chars:]


def _tail_marked(message: dict) -> dict | None:
    """`message` with a marker, or None when it has nowhere to carry one. A tool
    result takes it on the message; a user message on its last content part (a
    string becomes one text part). An empty text is left alone: a provider refuses a
    marker on one."""
    role, content = message.get("role"), message.get("content")
    if role == "tool" and isinstance(content, str) and content.strip():
        return {**message, "cache_control": dict(_EPHEMERAL)}
    if role != "user":
        return None
    if isinstance(content, str) and content.strip():
        part = {"type": "text", "text": content, "cache_control": dict(_EPHEMERAL)}
        return {**message, "content": [part]}
    if isinstance(content, list) and content and isinstance(content[-1], dict):
        last = {**content[-1], "cache_control": dict(_EPHEMERAL)}
        return {**message, "content": [*content[:-1], last]}
    return None


def messages_marked(
    messages: list[dict], *, stable_chars: int = 0, tail: bool = True
) -> list[dict]:
    """`messages` with the prompt-cache markers a request carries on its messages.

    The system message becomes content blocks: the stable block with a marker, then
    the rest of its text in a block with none, so the two blocks joined are the
    string that was given. `stable_chars` is where the stable block ends; 0 marks
    the whole system prompt. With `tail`, the newest message that can carry a marker
    gets one. A system message that is already blocks is left as it is.

    The list and its messages are never changed: the loop sends them again, and
    writes them to a checkpoint, as they were.
    """
    marked = list(messages)
    stable, volatile = system_split(messages, stable_chars)
    if stable:
        blocks = [{"type": "text", "text": stable, "cache_control": dict(_EPHEMERAL)}]
        if volatile:
            blocks.append({"type": "text", "text": volatile})
        marked[0] = {**messages[0], "content": blocks}
    if tail:
        # Newest first; a system message never takes this one (_tail_marked).
        for index in range(len(marked) - 1, -1, -1):
            with_marker = _tail_marked(marked[index])
            if with_marker is not None:
                marked[index] = with_marker
                break
    return marked


def tools_marked(tools: list[dict] | None) -> list[dict] | None:
    """`tools` with a prompt-cache marker on the last definition, which covers them
    all. The list given is not changed."""
    if not tools:
        return tools
    return [*tools[:-1], {**tools[-1], "cache_control": dict(_EPHEMERAL)}]


def prefix_facts(
    messages: list[dict],
    tools: list[dict] | None,
    *,
    stable_chars: int = 0,
    opened: list[dict] | None = None,
) -> dict:
    """What a `usage` event says about the opening of the request a provider can
    cache: a short hash of the tool definitions in the order sent plus the stable
    system block, and the size in characters of the tools, the stable block and the
    part of the system prompt after it. Never the text.

    Two model calls with one hash sent the same cacheable opening, so a call among
    them that read nothing from the cache was not caused by what daedalus sent. A
    hash that differs says the opening changed, and the sizes say where.

    `opened` is for a request whose tools are opened on demand (tools.defer_over):
    `tools` is then the definitions that are always sent, and `opened` the ones sent
    after them because their service is open. They are not in the hash, which stays
    the same as services open, and their size is reported as `opened_chars`. A call
    that read less from the cache than the one before, with one hash and another
    `opened_chars`, is a service that was opened between them. None (every other
    request) adds no field.
    """
    stable, volatile = system_split(messages, stable_chars)
    tools_text = _definitions_text(tools)
    digest = hashlib.sha256(tools_text.encode("utf-8", "surrogatepass"))
    digest.update(b"\0")
    digest.update(stable.encode("utf-8", "surrogatepass"))
    facts = {
        "prefix_hash": digest.hexdigest()[:16],
        "tools_chars": len(tools_text),
        "stable_chars": len(stable),
        "volatile_chars": len(volatile),
    }
    if opened is not None:
        facts["opened_chars"] = len(_definitions_text(opened))
    return facts


def _definitions_text(tools: list[dict] | None) -> str:
    if not tools:
        return ""
    return json.dumps(tools, separators=(",", ":"), ensure_ascii=False, default=str)


class LiteLLMClient:
    def __init__(
        self,
        model: str,
        *,
        max_tokens: int = 8192,
        api_base: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        thinking: ThinkingSpec | None = None,
        sampling: SamplingSpec | None = None,
        sampling_by_thinking: dict[str, SamplingSpec] | None = None,
        cache: str = "auto",
    ):
        self.model = model
        # Whether requests carry prompt-cache markers (the bundle's model.cache). The
        # engine reads this to place them; a client without it is sent none.
        self.caches = cache_wanted(cache, model)
        self.max_tokens = max_tokens
        # What the provider is told about thinking, and the max_tokens that goes with
        # it (#240): fixed per client, like everything else here.
        self.thinking_kwargs, self.max_tokens_sent = thinking_kwargs(model, thinking, max_tokens)
        # Fixed per client too; {} when the bundle sets no sampling.
        self.sampling_kwargs = sampling_kwargs(model, sampling, sampling_by_thinking, thinking)
        # Seconds per call (#201). None leaves litellm's own default, 6000 s.
        self.timeout = timeout
        self.api_base = api_base
        # Local OpenAI-compatible servers ignore the key but litellm demands
        # one (finding #21: spawned agents lack the operator's shell env) —
        # a bundle with api_base must be self-contained.
        if api_key is None and api_base:
            api_key = "no-auth"
        self.api_key = api_key

    async def complete(
        self, messages: list[dict], tools: list[dict] | None = None
    ) -> LLMResponse:
        try:
            import litellm
        except ImportError as exc:  # pragma: no cover
            raise LLMError("litellm is not installed — pip install tenish-daedalus") from exc

        kwargs: dict = _merge_kwargs(
            {
                "model": self.model,
                # A request the engine already marked has its system message in
                # blocks, and passes through as it is.
                "messages": messages_marked(messages, tail=False) if self.caches else messages,
                "max_tokens": self.max_tokens_sent,
                **self.thinking_kwargs,
            },
            self.sampling_kwargs,
        )
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if tools:
            kwargs["tools"] = tools
        if self.timeout is not None:
            kwargs["timeout"] = self.timeout
        try:
            try:
                response = await litellm.acompletion(**kwargs)
            except Exception as exc:
                if not _refuses_template_kwargs(exc, kwargs):
                    raise
                # A hosted model behind an OpenAI-compatible proxy: it has no chat
                # template to switch. Ask again without the field, and not send it
                # again from this client.
                log.info(
                    "%s refused chat_template_kwargs; thinking is left to the model", self.model
                )
                self.thinking_kwargs = _without_template_kwargs(self.thinking_kwargs)
                kwargs = _without_template_kwargs(kwargs)
                response = await litellm.acompletion(**kwargs)
        except Exception as exc:
            if is_spend_refusal(str(exc)):
                raise SpendLimitReached(f"{self.model}: {exc}") from exc
            raise LLMError(f"{self.model}: {exc}") from exc

        message = response.choices[0].message
        reasoning = getattr(message, "reasoning_content", None) or ""
        text = message.content or ""
        if not reasoning:
            reasoning, text = split_reasoning(text)
        text = strip_special_tokens(text)

        tool_calls = []
        for raw in getattr(message, "tool_calls", None) or []:
            try:
                arguments = json.loads(raw.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {"_raw": raw.function.arguments}
            tool_calls.append(ToolCall(id=raw.id, name=raw.function.name, arguments=arguments))

        usage = getattr(response, "usage", None)
        finish_reason = getattr(response.choices[0], "finish_reason", None)
        completion_tokens = _count(usage, "completion_tokens")
        if finish_reason == "length":
            # The one line that makes a cut reply diagnosable from the agent's log
            # (#240): did the answer run long, or did thinking eat the budget first?
            # The reply itself still gets the engine's truncated sentence.
            details = getattr(usage, "completion_tokens_details", None)
            reasoning_tokens = getattr(details, "reasoning_tokens", None)
            log.info(
                "reply truncated: model=%s max_tokens_sent=%d completion_tokens=%s "
                "reasoning_tokens=%s thinking=%s",
                self.model,
                self.max_tokens_sent,
                completion_tokens if completion_tokens is not None else "unreported",
                reasoning_tokens if reasoning_tokens is not None else "unreported",
                self.thinking_kwargs.get("thinking")
                or self.thinking_kwargs.get("extra_body")
                or "not sent",
            )
        return LLMResponse(
            text=text,
            reasoning=reasoning,
            tool_calls=tool_calls,
            input_tokens=_count(usage, "prompt_tokens"),
            output_tokens=completion_tokens,
            # litellm carries cache counts in prompt_tokens_details, and for Anthropic
            # its prompt_tokens already INCLUDES them (anthropic/chat/transformation.py,
            # calculate_usage), so these are a breakdown, not an addition.
            cache_read_input_tokens=_count(
                getattr(usage, "prompt_tokens_details", None), "cached_tokens"
            ),
            cache_creation_input_tokens=_count(
                getattr(usage, "prompt_tokens_details", None), "cache_write_tokens"
            ),
            finish_reason=finish_reason,
        )

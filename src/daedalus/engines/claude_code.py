"""The Claude Code engine: Claude Code is the agent (tenishai/agents#51).

Built on Anthropic's Claude Agent SDK (claude-agent-sdk, MIT), which runs the Claude Code
CLI bundled in its wheel; when the wheel has none it falls back to `claude` on PATH, and
a bundle's engine.claude_code.binary names a different one. The bundle's persona is the
system prompt; the bundle's tools are
served in-process through the SDK's MCP server, each call going through
EngineTurn.call_tool (allowlist, gates, provider); Claude Code's own built-in tools are
decided by the bundle's gates through the SDK's can_use_tool callback. The engine holds
no policy of its own (architect pattern 7bccb7380ff3cf03): approvals come from
turn.approve and which built-ins to withhold from turn.withheld, both the Agent's rules.

Claude Code is the agent doing the work, never a completion endpoint for our loop
(techne knowledge 3555). Shipping this engine for other people's subscriptions waits on
asking Anthropic (the SDK's terms: third parties may not offer claude.ai login).

Settings passed explicitly, and why:
- setting_sources=["user"]: never read the workspace's .claude/settings.json hooks or
  .mcp.json, which a headless run otherwise uses without a trust prompt (agents#76).
- strict_mcp_config: no MCP server loads but ours.
- permission_mode from the bundle: otherwise the operator's own default applies.
- allowed_tools = only our tools (they are gated on the call). Built-ins are not
  pre-approved here, so a built-in call that needs permission reaches can_use_tool and
  the bundle's gates, which name it claude.<Tool> (claude.Bash), as the trace does.
  Claude Code still approves some calls itself, and those never reach the gates, for
  example: read-only tools and commands (Read, Grep, Glob in the working directory;
  ls, echo), what the permission mode auto-approves, permissions.allow rules and
  PreToolUse hooks in the agent's own (user) settings. Gate what can't be allowed
  that way by leaving it out of builtin_tools.
- A built-in the Agent says nobody could approve (turn.withheld: gated, under the
  DenyAll approver) is withheld from the tool list and the model is told why, as the
  Agent does for its own tools (daedalus PR 105), instead of being offered and refused.
- An EngineTurn built with approve=None (no Agent behind it) gets no callback:
  --permission-prompts none, Claude Code's own unattended mode.
- env: an allowlist, never daedalus's whole environment (issue 353). Claude Code gets
  BASE_ENV (engines/base.py), its own login and routing variables (_CLAUDE_ENV) and the
  names in engine.claude_code.env, when set, plus DAEDALUS_ENGINE_CHILD=1 (hook recursion
  guard, architect 343f85aad7317a68) and CLAUDE_CONFIG_DIR from config_dir. The SDK merges
  options.env into os.environ and can't remove a variable, so cli_path points at a launcher
  (engines/cc_launch.py) that execs the real CLI with only those names plus the SDK's own
  variables (cc_launch.SDK_ENV and CLAUDE_AGENT_SDK_*). With no CLI to run and no `binary`
  set, the turn fails (options() raises) rather than let the SDK find one itself and run it
  unwrapped. Everything Claude
  Code gets, its commands get too. The allowlist keeps daedalus's own secrets (a Slack
  token, a provider key, an A2A secret) out; it is not a boundary, because Claude Code runs
  as daedalus's user and can read /proc/<daedalus pid>/environ (see tools/exec.py).
"""

from __future__ import annotations

import atexit
import shlex
import shutil
import stat
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

from daedalus.bundle import ClaudeCodeSpec
from daedalus.engines import cc_launch
from daedalus.engines.base import BASE_ENV, EngineTurn
from daedalus.engines.litellm import _munge
from daedalus.llm import SPEND_LIMIT_REPLY, is_spend_refusal
from daedalus.task import ReasonCode, Task, TaskState
from daedalus.tools.ask import ASK_TOOL, BLANK_QUESTION, question_of

SERVER = "daedalus"

# What Claude Code itself needs to log in and reach its model, passed when set, on top of
# BASE_ENV. These are credentials, and Claude Code's commands can read them. Anything else
# (Bedrock or Vertex routing, a gateway's key) is named in engine.claude_code.env.
_CLAUDE_ENV = (
    "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL", "CLAUDE_CONFIG_DIR",
)

_ENDING = "[Not run: this turn is ending, because ask.person was called.]"


class _Ending:
    """Set once Claude Code has called ask.person with a question (#312): the turn is
    over, so nothing of ours or Claude Code's may start, and the loop stops reading."""

    question: str | None = None


def _text_of(content) -> str:
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if p.get("type") == "text")
    return str(content or "")


def _split(messages: list[dict]) -> tuple[str, str]:
    """(system prompt, prompt): the system message, and the conversation after it.
    A single user message is passed as is; a longer history is written out."""
    has_system = bool(messages) and messages[0]["role"] == "system"
    system = _text_of(messages[0]["content"]) if has_system else ""
    rest = [m for m in messages if m["role"] != "system"]
    if len(rest) <= 1:
        return system, _text_of(rest[0]["content"]) if rest else ""
    lines = ["The conversation so far:"]
    lines += [f"{m['role']}: {_text_of(m['content'])}" for m in rest[:-1]]
    lines += ["", _text_of(rest[-1]["content"])]
    return system, "\n".join(lines)


_LAUNCHER: str | None = None  # the launcher script, made once per process (see _launcher)


class ClaudeCodeEngine:
    """Runs a turn as one Claude Code session through the Agent SDK."""

    name = "claude-code"

    def __init__(self, spec: ClaudeCodeSpec, *, query=None):
        self.spec = spec
        self._query = query  # tests pass a fake; None = claude_agent_sdk.query

    def _real_cli(self, sdk) -> str | None:
        """The absolute path of the CLI the SDK would run, as the SDK finds it: the
        bundle's `binary`, else the one bundled in the wheel, else `claude` on PATH."""
        if self.spec.binary:
            return shutil.which(self.spec.binary)
        bundled = Path(sdk.__file__).parent / "_bundled" / "claude"
        if bundled.is_file():
            return str(bundled)
        return shutil.which("claude")

    def _launcher(self) -> str:
        """A shell script that runs cc_launch.py: cli_path must be one executable. Made
        once per process (module level: Agent builds an engine per turn, and the script's
        contents don't depend on the spec). Python runs with -I, so neither the working
        folder nor PYTHONPATH/PYTHONSTARTUP from daedalus's environment is honoured."""
        global _LAUNCHER
        if _LAUNCHER is None or not Path(_LAUNCHER).is_file():
            directory = Path(tempfile.mkdtemp(prefix="daedalus-cc-"))
            atexit.register(shutil.rmtree, directory, ignore_errors=True)
            script = directory / "claude"
            script.write_text(
                "#!/bin/sh\nexec "
                f"{shlex.quote(sys.executable)} -I {shlex.quote(cc_launch.__file__)} \"$@\"\n"
            )
            script.chmod(stat.S_IRWXU)
            _LAUNCHER = str(script)
        return _LAUNCHER

    def _our_tools(
        self, turn: EngineTurn, sdk, ending: _Ending | None = None
    ) -> tuple[list, dict[str, str]]:
        """SDK tools for the turn's allowlisted tools, and model-safe -> canonical."""
        ending = ending or _Ending()
        canonical: dict[str, str] = {}
        tools = []
        for spec in turn.tools:
            safe = _munge(spec["name"])
            if safe in canonical:
                # Two tools, one model-facing name: refuse rather than pick one
                # (architect pattern bfe06c07e63879ae).
                raise ValueError(
                    f"tools {canonical[safe]!r} and {spec['name']!r} both become {safe!r}"
                )
            canonical[safe] = spec["name"]
            name = spec["name"]

            async def handler(arguments, name=name):
                if ending.question is not None:
                    return {"content": [{"type": "text", "text": _ENDING}]}
                if name == ASK_TOOL:
                    # The loop in run() ends the turn on seeing a call with a question,
                    # before the SDK runs it. One that gets here has none (or the SDK
                    # ran it first). A blank one is traced like any call, as an error,
                    # but runs nothing and passes no gate, as in the litellm engine.
                    blank = question_of(arguments) is None
                    if blank:
                        turn.emit("tool_call", name=name, arguments=arguments)
                        turn.emit("tool_result", name=name, content=BLANK_QUESTION,
                                  outcome="error")
                    return {"content": [{"type": "text",
                                         "text": BLANK_QUESTION if blank else _ENDING}]}
                turn.emit("tool_call", name=name, arguments=arguments)
                result = await turn.call_tool(name, arguments)
                outcome = getattr(result, "outcome", None)  # #268
                turn.emit("tool_result", name=name, content=result,
                          **({"outcome": outcome} if outcome else {}))
                return {"content": [{"type": "text", "text": str(result)}]}

            schema = spec.get("parameters") or {"type": "object", "properties": {}}
            tools.append(sdk.tool(safe, spec.get("description", ""), schema)(handler))
        return tools, canonical

    def _can_use_tool(self, turn: EngineTurn, sdk, ours: set[str], ending: _Ending):
        prefix = f"mcp__{SERVER}__"

        async def can_use_tool(tool_name, tool_input, context):
            if ending.question is not None:  # ask.person ended the turn: start nothing
                return sdk.PermissionResultDeny(message=_ENDING, interrupt=True)
            if tool_name.startswith(prefix) and tool_name[len(prefix):] in ours:
                return sdk.PermissionResultAllow(updated_input=tool_input)  # gated on call
            # Gates and the trace both name a built-in claude.<Tool> (claude.Bash), so a
            # gate written from what -v shows is the gate that fires.
            named = f"claude.{tool_name}"
            refusal = await turn.approve(named, tool_input)
            if refusal is None:
                return sdk.PermissionResultAllow(updated_input=tool_input)
            turn.emit("permission_denied", name=named)
            return sdk.PermissionResultDeny(
                message=refusal, interrupt=self.spec.on_denied == "stop"
            )

        return can_use_tool

    def _builtins(self, turn: EngineTurn, system: str) -> tuple[list[str], str]:
        """The built-ins to offer, and the system prompt. When nobody can approve,
        gated built-ins are withheld and the prompt says so."""
        builtins = list(self.spec.builtin_tools)
        withheld = [b for b in builtins if turn.withheld and turn.withheld(f"claude.{b}")]
        if not withheld:
            return builtins, system
        turn.emit("tools_withheld", names=[f"claude.{b}" for b in withheld])
        note = (
            "\n\n## Built-in tools you can't use in this run\n"
            "These need approval, and nobody can give it in this run, so they are not "
            f"available: {', '.join(withheld)}. If the task needs one, say what you "
            "would have done with it."
        )
        return [b for b in builtins if b not in withheld], system + note

    def options(self, turn: EngineTurn, sdk, system: str, ending: _Ending | None = None):
        ending = ending or _Ending()
        tools, canonical = self._our_tools(turn, sdk, ending)
        builtins, system = self._builtins(turn, system)
        server = sdk.create_sdk_mcp_server(name=SERVER, tools=tools)
        env = {"DAEDALUS_ENGINE_CHILD": "1"}
        if self.spec.config_dir:
            env["CLAUDE_CONFIG_DIR"] = str(Path(self.spec.config_dir).expanduser())
        kwargs: dict[str, Any] = dict(
            system_prompt=system,
            tools=builtins,
            mcp_servers={SERVER: server},
            strict_mcp_config=True,
            setting_sources=["user"],
            permission_mode=self.spec.permission_mode,
            allowed_tools=[f"mcp__{SERVER}__{safe}" for safe in canonical],
            max_turns=turn.spec.tools.max_steps,
            env=env,
        )
        if turn.workspace is not None:  # this task's workspace (#247) wins
            kwargs["cwd"] = str(turn.workspace)
        elif self.spec.cwd:  # else the directory daedalus started in (#242)
            kwargs["cwd"] = str(Path(self.spec.cwd).expanduser())
        real = self._real_cli(sdk)
        if real is not None:  # the launcher trims the environment, then runs the real CLI
            names = [*BASE_ENV, *_CLAUDE_ENV, *self.spec.env, "DAEDALUS_ENGINE_CHILD"]
            env["DAEDALUS_CC_REAL"] = real
            env["DAEDALUS_CC_ENV"] = " ".join(dict.fromkeys(names))
            kwargs["cli_path"] = self._launcher()
        elif self.spec.binary:  # nothing to run: the SDK reports it as not found
            kwargs["cli_path"] = self.spec.binary
        else:  # no cli_path would let the SDK find a CLI itself and run it unwrapped
            raise ValueError(
                "no Claude Code CLI found; install claude-agent-sdk with its bundled CLI "
                "or set engine.claude_code.binary"
            )
        if self.spec.model:
            kwargs["model"] = self.spec.model
        if turn.approve is None:
            kwargs["extra_args"] = {"permission-prompts": "none"}
        else:
            kwargs["can_use_tool"] = self._can_use_tool(turn, sdk, set(canonical), ending)
        return sdk.ClaudeAgentOptions(**kwargs)

    async def run(self, turn: EngineTurn) -> Task:
        task = turn.task
        try:
            import claude_agent_sdk as sdk
        except ImportError:
            return task.reply(
                "The Claude Code engine needs the claude-code extra: "
                "pip install 'tenish-daedalus[claude-code]'.",
                state=TaskState.FAILED,
                reason=ReasonCode.ESCALATION,
            )
        system, prompt = _split(turn.messages)
        ending = _Ending()
        try:
            options = self.options(turn, sdk, system, ending)
        except ValueError as exc:
            return task.reply(str(exc), state=TaskState.FAILED, reason=ReasonCode.ESCALATION)
        query = self._query or sdk.query
        # The model-facing name of ask.person, when the bundle offers it this turn.
        canonical_ask = (
            f"mcp__{SERVER}__{_munge(ASK_TOOL)}"
            if any(t["name"] == ASK_TOOL for t in turn.tools) else None
        )
        result = None
        stream = None
        try:
            with warnings.catch_warnings():
                # The SDK warns that our own tools are pre-approved before can_use_tool.
                # That is the design: EngineTurn.call_tool gates them on the call.
                warnings.simplefilter("ignore", sdk.CanUseToolShadowedWarning)
                stream = query(prompt=prompt, options=options)
                async for message in stream:
                    if isinstance(message, sdk.SystemMessage) and message.subtype == "init":
                        turn.emit("engine_started", engine=self.name)
                    elif isinstance(message, sdk.AssistantMessage):
                        # ask.person ends the turn (#312). Seen here, in the message
                        # that carries the call, so it is set before the SDK or Claude
                        # Code runs anything that message asked for.
                        asked = self._ask_in(message, sdk, canonical_ask)
                        if asked is not None:
                            ending.question = asked
                            turn.emit("tool_call", name=ASK_TOOL, arguments={"question": asked})
                            break
                        for block in message.content:
                            if isinstance(block, sdk.ThinkingBlock) and block.thinking:
                                turn.emit("reasoning", text=block.thinking)
                            elif isinstance(block, sdk.ToolUseBlock) and not block.name.startswith(
                                f"mcp__{SERVER}__"
                            ):  # ours are traced in the handler
                                turn.emit("tool_call", name=f"claude.{block.name}",
                                          arguments=block.input or {})
                    elif isinstance(message, sdk.ResultMessage):
                        result = message
        except sdk.CLINotFoundError:
            return task.reply(
                (f"The Claude Code engine can't run `{self.spec.binary}`. "
                 if self.spec.binary else
                 "The Claude Code engine found no Claude Code CLI (neither the one bundled "
                 "with claude-agent-sdk nor `claude` on PATH). ")
                + "Install Claude Code, or run with --engine litellm.",
                state=TaskState.FAILED,
                reason=ReasonCode.ESCALATION,
            )
        except sdk.ClaudeSDKError as exc:
            return task.reply(f"The Claude Code engine failed: {exc}",
                              state=TaskState.FAILED, reason=ReasonCode.ESCALATION)
        if ending.question is not None:
            await self._close(stream)
            turn.emit("input_required", question=ending.question)
            return task.reply(
                ending.question,
                state=TaskState.INPUT_REQUIRED,
                reason=ReasonCode.HUMAN_INPUT_REQUIRED,
            )
        return self._reply(task, turn, result)

    @staticmethod
    def _ask_in(message, sdk, canonical_ask: str | None) -> str | None:
        """The question, when this assistant message calls ask.person with one."""
        if canonical_ask is None:
            return None
        for block in message.content:
            if isinstance(block, sdk.ToolUseBlock) and block.name == canonical_ask:
                question = question_of(block.input)
                if question is not None:
                    return question
        return None

    @staticmethod
    async def _close(stream) -> None:
        """Close the SDK's stream, which is meant to stop the Claude Code process behind it
        (not shown against the real SDK; see the PR's known gaps). A
        failure to close is not the turn's failure: the question is already the reply."""
        close = getattr(stream, "aclose", None)
        if close is None:
            return
        try:
            await close()
        except Exception:  # noqa: BLE001
            pass

    def _reply(self, task: Task, turn: EngineTurn, result) -> Task:
        if result is None:
            return task.reply("The Claude Code engine ended without a result.",
                              state=TaskState.FAILED, reason=ReasonCode.ESCALATION)
        # Which models actually ran: a pin or a tier can resolve differently than meant
        # (daedalus#103), so the trace records what happened.
        #
        # Usage and cost (daedalus#135): the Fates run in --rm containers, so the trace
        # is the only record of what a run cost once the container is gone. The SDK's
        # ResultMessage carries usage/model_usage/total_cost_usd separately from
        # `models`, and all three are optional (an older CLI, or an error result) --
        # this must not raise on any of them being None. Emitted before the
        # error/max-turns branches below, same as `models`/`turns` already were, so a
        # failed run still reports what it spent.
        #
        # Field policy, picked for consistency and documented here because the issue
        # left it open: when `usage` itself is missing there is nothing measured, so
        # the four token fields are left out of the event entirely; when `usage` is
        # present but one counter is absent from it (no cache activity, say), that
        # counter is reported as 0 -- it was measured, and measured zero. Never print
        # (or report) a 0 for a counter that was never measured at all.
        fields: dict[str, Any] = {
            "engine": self.name,
            "models": sorted((result.model_usage or {}).keys()),
            "turns": result.num_turns,
            "model_usage": dict(result.model_usage or {}),
        }
        usage = result.usage
        if usage is not None:
            fields.update(
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                cache_read_input_tokens=usage.get("cache_read_input_tokens", 0),
                cache_creation_input_tokens=usage.get("cache_creation_input_tokens", 0),
            )
        if result.total_cost_usd is not None:
            fields["total_cost_usd"] = result.total_cost_usd
        turn.emit("engine_finished", **fields)
        # No token budget here: Claude Code runs the whole loop, so per_task_tokens can't
        # stop it between calls. The Agent refuses to load a bundle that sets one with
        # this engine rather than ignore it.
        text = str(result.result or "")
        if result.is_error or result.subtype != "success":
            if result.subtype == "error_max_turns":
                return task.reply(
                    "I had to stop before finishing -- this task needed more than the "
                    f"{turn.spec.tools.max_steps} turns I'm allowed in one go. A narrower "
                    "ask may fit; my operator can raise the limit.",
                    state=TaskState.FAILED,
                    reason=ReasonCode.POLICY_VIOLATION,
                )
            if is_spend_refusal(text):
                turn.emit("spend_limit_reached", error=text[:200])
                return task.reply(
                    SPEND_LIMIT_REPLY, state=TaskState.FAILED, reason=ReasonCode.BUDGET_EXHAUSTED
                )
            return task.reply(text or f"The Claude Code engine reported {result.subtype}.",
                              state=TaskState.FAILED, reason=ReasonCode.ESCALATION)
        return task.reply(text)

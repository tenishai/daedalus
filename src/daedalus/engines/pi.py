"""The pi engine: pi is the agent (the wright coder engine, decided 2026-12-21).

pi (@earendil-works/pi-coding-agent, MIT) runs as a child process in RPC mode: JSON
commands on its stdin, events and extension UI requests on its stdout. daedalus loads one
extension into it, pi_gate.ts beside this file, which does two things:

- It registers the agent's own tools: the loopback MCP bridge (engines/bridge.py) runs in
  this process, so each call reaches EngineTurn.call_tool (allowlist, gates, provider). The
  URL, bearer token and server name go to the child in DAEDALUS_PI_MCP_*; the extension
  deletes the token from its environment once read, so the commands pi runs don't inherit it.
  They can still read it from /proc/<pi pid>/environ (unsetenv doesn't change the kernel's
  copy); it reaches only the tools call_tool already gates.
- It holds every tool call, built-in or MCP, until this engine answers. pi waits with no
  timeout. The engine answers "allow", or "deny: <reason>" (which reaches the model as the
  tool's result); anything else blocks the call.

The engine holds no policy (architect pattern 7bccb7380ff3cf03). Our own MCP tools are
allowed at the hold, because call_tool gates them on the call. A built-in this run passed
in --tools goes to turn.approve under the name pi.<tool> (pi.bash), as the trace shows it;
with approve=None nobody can approve, and it is denied. Anything else (an unreadable name,
an unlisted or withheld built-in, another server's tool) is refused as not offered, without
asking a gate. An approver that raises denies the call and is traced as engine_error. A
built-in that turn.withheld says nobody could approve is left out of --tools, and the
system prompt says so.

Flags passed, and why:
- --no-extensions, then -e pi_gate.ts and (only when the bundle has tools) -e
  builtin:mcp: no discovered extension loads, and pi's own MCP support loads only to
  connect our bridge. --tools then keeps only the listed built-ins and our server's
  tools (an mcp__ entry in --tools drops every other server's tools).
- --no-skills, --no-prompt-templates, --no-themes, --no-context-files, --no-approve:
  nothing from the working folder (AGENTS.md, CLAUDE.md, .pi/) reaches the agent.
- --no-session: daedalus keeps the history; each turn starts pi fresh.
- --system-prompt <file>: the persona replaces pi's default coding prompt.
- env: an allowlist, never daedalus's whole environment (issue 350). pi gets _BASE_ENV
  and the names in engine.pi.env, when set, plus DAEDALUS_ENGINE_CHILD=1 (hook recursion
  guard), PI_OFFLINE=1 (no startup version check or model catalog refresh), and
  PI_CODING_AGENT_DIR when engine.pi.agent_dir is set. No credential is injected: pi reads
  its provider keys from its own config dir and from the variables the bundle names.
  Everything pi gets, its commands get too. The allowlist keeps daedalus's own secrets
  out; it is not a boundary, because pi runs as daedalus's user and can read
  /proc/<daedalus pid>/environ like any process of that user (see tools/exec.py).

Not honoured (pi runs the whole loop): checkpoints, a token budget (refused at load, as
for claude-code), on_exhausted, on_truncated, context_tokens, max_repeats,
retry_malformed and compact (pi compacts on its own). tools.max_steps is counted here
from pi's turn_start events, and the run is aborted past it.

The prompt cache is pi's too. pi builds every request it sends, so this engine places no
cache marker and reads neither model.cache nor EngineTurn.stable_chars: pi gets the
system prompt whole, as one text with the stable block first, and decides what to cache.
daedalus never sees those requests, so there is no per-call `usage` event and
engine_finished carries no prefix hash or sizes; it carries pi's own token counts.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import signal
import tempfile
from importlib import resources
from pathlib import Path
from typing import Any

from daedalus.bundle import PiSpec
from daedalus.engines.base import EngineTurn
from daedalus.engines.claude_code import _split
from daedalus.engines.litellm import _munge
from daedalus.llm import SPEND_LIMIT_REPLY, is_spend_refusal
from daedalus.task import ReasonCode, Task, TaskState
from daedalus.tools.ask import ASK_TOOL, BLANK_QUESTION, question_of

# Always passed to pi when set: what a Node program and the shell commands it runs need
# to work, and no variable whose job is to hold a credential. Proxies and CA bundles are
# here because a deny-by-default egress proxy (ergon's render) is how pi reaches its model
# at all. A proxy URL can carry user:password, and then pi's commands can read it, as
# they can read a provider key listed in engine.pi.env.
_BASE_ENV = (
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TZ",
    "TMPDIR", "TERM",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY",
    "http_proxy", "https_proxy", "no_proxy", "all_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS",
)

GATE_TITLE = "daedalus-approve"  # must match TITLE in pi_gate.ts
_ENDING = "[Not run: this turn is ending, because ask.person was called.]"
_DIALOGS = {"select", "confirm", "input", "editor"}
# A JSONL record from pi can be large (a whole file read back in a tool result).
_LINE_LIMIT = 64 * 1024 * 1024
_KILL_AFTER = 5.0  # seconds between asking pi to stop and killing it


def gate_path() -> Path:
    """The gate extension shipped in this package."""
    return Path(str(resources.files("daedalus.engines") / "pi_gate.ts"))


def _pi_name(server: str) -> str:
    """How pi spells an MCP server in a tool name: anything but letters, digits and _
    becomes _ (pi docs/mcp.md, Configuration rules)."""
    return re.sub(r"[^A-Za-z0-9_]", "_", server)


def _text_of(content) -> str:
    if isinstance(content, list):
        return "".join(
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
        )
    return str(content or "")


class _Run:
    """What one turn has seen so far."""

    def __init__(self) -> None:
        self.question: str | None = None  # set when ask.person ends the turn
        self.stopped: str | None = None  # a refusal that ended the run (on_denied: stop)
        self.over_steps = False
        self.turns = 0
        self.last: dict | None = None  # the last assistant message
        self.models: set[str] = set()
        self.usage = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
        self.cost = 0.0
        self.has_usage = False
        self.settled = asyncio.Event()
        self.aborting = False


class PiEngine:
    """Runs a turn as one pi process in RPC mode."""

    name = "pi"

    def __init__(self, spec: PiSpec, *, model: str | None = None):
        self.spec = spec
        # The model to ask pi for: engine.pi.model, else model.id (the Agent passes it
        # when it names a model, not a tier).
        self.model = spec.model or model

    # -- the command line ------------------------------------------------------

    def _builtins(self, turn: EngineTurn, system: str) -> tuple[list[str], str]:
        """The built-ins to offer, and the system prompt. When nobody can approve, gated
        built-ins are withheld and the prompt says so."""
        builtins = list(self.spec.builtin_tools)
        withheld = [b for b in builtins if turn.withheld and turn.withheld(f"pi.{b}")]
        if not withheld:
            return builtins, system
        turn.emit("tools_withheld", names=[f"pi.{b}" for b in withheld])
        note = (
            "\n\n## Built-in tools you can't use in this run\n"
            "These need approval, and nobody can give it in this run, so they are not "
            f"available: {', '.join(withheld)}. If the task needs one, say what you "
            "would have done with it."
        )
        return [b for b in builtins if b not in withheld], system + note

    def command(self, turn: EngineTurn, *, prompt_file: str, builtins: list[str],
                server: str | None) -> list[str]:
        cmd = [
            self.spec.binary, "--mode", "rpc", "--no-session",
            "--no-extensions", "-e", str(gate_path()),
            "--no-skills", "--no-prompt-templates", "--no-themes", "--no-context-files",
            "--no-approve",
            "--system-prompt", prompt_file,
        ]
        if server is not None:
            mcp = f"mcp__{_pi_name(server)}__"
            cmd += ["-e", "builtin:mcp", "--tools", ",".join([*builtins, f"{mcp}*"]),
                    "--exclude-tools", f"{mcp}approve"]
        else:
            cmd += ["--no-mcp"]
            cmd += ["--tools", ",".join(builtins)] if builtins else ["--no-tools"]
        if self.spec.provider:
            cmd += ["--provider", self.spec.provider]
        if self.model:
            cmd += ["--model", self.model]
        return cmd

    def environment(self) -> dict[str, str]:
        """pi's environment: the basics and the names the bundle lists, taken from ours
        when set, then the engine's own variables (which win over a listed name)."""
        names = [*_BASE_ENV, *self.spec.env]
        env = {name: os.environ[name] for name in names if name in os.environ}
        env.update(DAEDALUS_ENGINE_CHILD="1", PI_OFFLINE="1")
        if self.spec.agent_dir:
            env["PI_CODING_AGENT_DIR"] = str(Path(self.spec.agent_dir).expanduser())
        return env

    def _cwd(self, turn: EngineTurn) -> str | None:
        if turn.workspace is not None:
            return str(turn.workspace)
        if self.spec.cwd:
            return str(Path(self.spec.cwd).expanduser())
        return None

    # -- the turn ----------------------------------------------------------------

    async def run(self, turn: EngineTurn) -> Task:
        task = turn.task
        system, prompt = _split(turn.messages)
        builtins, system = self._builtins(turn, system)
        canonical: dict[str, str] = {}
        for spec in turn.tools:
            safe = _munge(spec["name"])
            if safe in canonical:
                return task.reply(
                    f"tools {canonical[safe]!r} and {spec['name']!r} both become {safe!r}",
                    state=TaskState.FAILED, reason=ReasonCode.ESCALATION,
                )
            canonical[safe] = spec["name"]
        bridge = None
        if turn.tools:
            try:
                from daedalus.engines.bridge import ToolBridge

                bridge = ToolBridge(turn)
                await bridge.__aenter__()
            except (ImportError, RuntimeError) as exc:
                return task.reply(
                    "The pi engine serves the agent's tools over the MCP bridge, which "
                    f"needs the pi extra: pip install 'tenish-daedalus[pi]' ({exc}).",
                    state=TaskState.FAILED, reason=ReasonCode.ESCALATION,
                )
        try:
            with tempfile.TemporaryDirectory(prefix="daedalus-pi-") as tmp:
                prompt_file = os.path.join(tmp, "system.md")
                with open(prompt_file, "w", encoding="utf-8") as f:
                    f.write(system)
                cmd = self.command(turn, prompt_file=prompt_file, builtins=builtins,
                                   server=bridge.server_name if bridge else None)
                env = self.environment()
                if bridge is not None:
                    env.update(DAEDALUS_PI_MCP_URL=bridge.url, DAEDALUS_PI_MCP_TOKEN=bridge.token,
                               DAEDALUS_PI_MCP_NAME=bridge.server_name)
                return await self._drive(turn, cmd, env, prompt, canonical,
                                         bridge.server_name if bridge else None,
                                         offered=frozenset(builtins))
        finally:
            if bridge is not None:
                await bridge.__aexit__(None, None, None)

    async def _drive(self, turn: EngineTurn, cmd: list[str], env: dict, prompt: str,
                     canonical: dict[str, str], server: str | None, *,
                     offered: frozenset[str] = frozenset()) -> Task:
        task = turn.task
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, cwd=self._cwd(turn), env=env, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                limit=_LINE_LIMIT, start_new_session=True,
            )
        except (FileNotFoundError, PermissionError) as exc:
            return task.reply(
                f"The pi engine can't run `{self.spec.binary}` ({exc.strerror or exc}). "
                "Install pi (npm install -g @earendil-works/pi-coding-agent; it needs Node "
                "22.19 or later), set engine.pi.binary, or run with --engine litellm.",
                state=TaskState.FAILED, reason=ReasonCode.ESCALATION,
            )
        run = _Run()
        stderr: list[str] = []
        pending: set[asyncio.Task] = set()
        write_lock = asyncio.Lock()

        async def send(record: dict) -> None:
            async with write_lock:
                if proc.stdin is None or proc.stdin.is_closing():
                    return
                proc.stdin.write((json.dumps(record) + "\n").encode())
                with contextlib.suppress(ConnectionError):
                    await proc.stdin.drain()

        async def abort() -> None:
            if not run.aborting:
                run.aborting = True
                await send({"type": "abort"})

        async def read_stderr() -> None:
            assert proc.stderr is not None
            async for line in proc.stderr:
                stderr.append(line.decode(errors="replace").rstrip())
                del stderr[:-40]

        own = f"mcp__{_pi_name(server)}__" if server else None

        async def decide(request: dict) -> None:
            try:
                asked = json.loads(request.get("placeholder") or "{}")
            except ValueError:
                asked = {}
            tool = str(asked.get("tool", ""))
            tool_input = asked.get("input") if isinstance(asked.get("input"), dict) else {}
            try:
                answer = await self._decide(turn, run, tool, tool_input, own, canonical,
                                            offered)
            except Exception as exc:  # an approver failure must answer the hold, not hang it
                turn.emit("engine_error", engine=self.name,
                          error=f"approval failed: {type(exc).__name__}: {exc}"[:500])
                answer = f"deny: approval failed ({type(exc).__name__}), so this call did not run"
            await send({"type": "extension_ui_response", "id": request["id"], "value": answer})
            if run.question is not None or run.stopped is not None:
                await abort()

        async def read_stdout() -> None:
            assert proc.stdout is not None
            async for raw in proc.stdout:
                line = raw.decode(errors="replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                kind = event.get("type")
                if kind == "extension_ui_request":
                    if event.get("title") == GATE_TITLE and event.get("method") == "input":
                        job = asyncio.create_task(decide(event))
                        pending.add(job)
                        job.add_done_callback(pending.discard)
                    elif event.get("method") in _DIALOGS:
                        # A dialog nobody here can answer (pi's own, or MCP sign-in).
                        await send({"type": "extension_ui_response", "id": event["id"],
                                    "cancelled": True})
                elif kind == "response" and event.get("command") == "prompt" and not event.get(
                    "success", True
                ):
                    run.last = {"stopReason": "error",
                                "errorMessage": str(event.get("error") or "prompt refused")}
                    run.settled.set()
                elif kind == "turn_start":
                    run.turns += 1
                    limit = turn.spec.tools.max_steps
                    if limit and run.turns > limit and not run.over_steps:
                        run.over_steps = True
                        await abort()
                elif kind == "tool_execution_start":
                    name = str(event.get("toolName", ""))
                    if not (own and name.startswith(own)):  # ours are traced by the bridge
                        turn.emit("tool_call", name=f"pi.{name}", arguments=event.get("args") or {})
                elif kind == "tool_execution_end":
                    name = str(event.get("toolName", ""))
                    if not (own and name.startswith(own)):
                        result = event.get("result") or {}
                        turn.emit("tool_result", name=f"pi.{name}",
                                  content=_text_of(result.get("content")),
                                  outcome="error" if event.get("isError") else "ok")
                elif kind == "message_end":
                    self._message(turn, run, event.get("message") or {})
                elif kind == "agent_settled":
                    run.settled.set()
                elif kind == "extension_error":
                    turn.emit("engine_error", engine=self.name, error=str(event.get("error"))[:500])

        readers = [asyncio.create_task(read_stdout()), asyncio.create_task(read_stderr())]
        try:
            turn.emit("engine_started", engine=self.name)
            await send({"type": "prompt", "id": "daedalus-1", "message": prompt})
            settled = asyncio.create_task(run.settled.wait())
            done, _ = await asyncio.wait({settled, readers[0]},
                                         return_when=asyncio.FIRST_COMPLETED)
            settled.cancel()
        finally:
            for job in list(pending):
                job.cancel()
            await self._stop(proc)
            for reader in readers:
                reader.cancel()
            await asyncio.gather(*readers, *pending, return_exceptions=True)
        return self._reply(turn, run, stderr, proc.returncode)

    async def _decide(self, turn: EngineTurn, run: _Run, tool: str, tool_input: dict,
                      own: str | None, canonical: dict[str, str],
                      offered: frozenset[str] = frozenset()) -> str:
        """The answer to one held call: "allow", or "deny: <reason>".

        Only what this engine offered can be allowed: our own server's tools, and the
        built-ins it passed in --tools. Anything else (a name it can't read, a built-in
        it didn't offer, another MCP server's tool) is refused here, without asking a
        gate, so the answer doesn't depend on pi honouring --tools."""
        if run.question is not None:
            return f"deny: {_ENDING}"
        if run.stopped is not None or run.over_steps:
            return "deny: this run is stopping"
        if own and tool.startswith(own) and tool[len(own):] in canonical:
            name = canonical[tool[len(own):]]
            if name == ASK_TOOL:
                question = question_of(tool_input)
                if question is None:
                    # Traced like any call, as an error; it reaches neither call_tool nor
                    # a gate, and the turn goes on (as in the other engines).
                    turn.emit("tool_call", name=name, arguments=tool_input)
                    turn.emit("tool_result", name=name, content=BLANK_QUESTION, outcome="error")
                    return f"deny: {BLANK_QUESTION}"
                run.question = question
                turn.emit("tool_call", name=ASK_TOOL, arguments={"question": question})
                return f"deny: {_ENDING}"
            return "allow"  # one of ours: call_tool gates it on the call
        if tool not in offered:
            label = f"pi.{tool}" if tool else "pi.<unreadable>"
            turn.emit("permission_denied", name=label)
            return f"deny: {label} was not offered to this agent"
        named = f"pi.{tool}"
        if turn.approve is None:
            refusal = f"{named}: nobody can approve it in this run"
        else:
            refusal = await turn.approve(named, tool_input)
            if run.question is not None:  # the turn ended while we waited
                return f"deny: {_ENDING}"
            if run.stopped is not None:
                return "deny: this run is stopping"
        if refusal is None:
            return "allow"
        turn.emit("permission_denied", name=named)
        if self.spec.on_denied == "stop":
            run.stopped = refusal
        return f"deny: {refusal}"

    @staticmethod
    def _message(turn: EngineTurn, run: _Run, message: dict) -> None:
        if message.get("role") != "assistant":
            return
        run.last = message
        if message.get("model"):
            run.models.add(str(message["model"]))
        for block in message.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "thinking" and block.get(
                "thinking"
            ):
                turn.emit("reasoning", text=block["thinking"])
        usage = message.get("usage")
        if isinstance(usage, dict):
            run.has_usage = True
            for key in run.usage:
                value = usage.get(key)
                if isinstance(value, (int, float)):
                    run.usage[key] += int(value)
            cost = usage.get("cost")
            if isinstance(cost, dict) and isinstance(cost.get("total"), (int, float)):
                run.cost += float(cost["total"])

    @staticmethod
    async def _stop(proc) -> None:
        """Close pi's stdin and end it: TERM, then KILL after a grace period, to its
        whole process group. That reaches pi's non-detached children (stdio MCP servers),
        also when pi has already exited. pi's bash commands run detached, in their own
        groups: pi kills them itself on TERM or stdin EOF, but not if it has to be KILLed
        (read from pi 1.10.0's package, not tested here)."""
        if proc.returncode is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)  # pi is gone; its group may not be
            return
        with contextlib.suppress(Exception):
            if proc.stdin is not None:
                proc.stdin.close()
        for sig in (signal.SIGTERM, signal.SIGKILL):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, sig)
            try:
                await asyncio.wait_for(asyncio.shield(proc.wait()), _KILL_AFTER)
                return
            except TimeoutError:
                continue
        with contextlib.suppress(Exception):
            await proc.wait()

    def _reply(self, turn: EngineTurn, run: _Run, stderr: list[str], code: int | None) -> Task:
        task = turn.task
        fields: dict[str, Any] = {"engine": self.name, "models": sorted(run.models),
                                  "turns": run.turns}
        if run.has_usage:
            fields.update(
                input_tokens=run.usage["input"], output_tokens=run.usage["output"],
                cache_read_input_tokens=run.usage["cacheRead"],
                cache_creation_input_tokens=run.usage["cacheWrite"],
            )
        # pi prices a call from its own model table and reports 0 for a model it has no
        # price for (a gateway's custom model, seen live 2026-12-21): a 0 here means
        # "unknown", so it is left out rather than reported as free.
        if run.cost > 0:
            fields["total_cost_usd"] = run.cost
        turn.emit("engine_finished", **fields)
        if run.question is not None:
            turn.emit("input_required", question=run.question)
            return task.reply(run.question, state=TaskState.INPUT_REQUIRED,
                              reason=ReasonCode.HUMAN_INPUT_REQUIRED)
        if run.stopped is not None:
            return task.reply(run.stopped, state=TaskState.FAILED,
                              reason=ReasonCode.POLICY_VIOLATION)
        if run.over_steps:
            return task.reply(
                "I had to stop before finishing -- this task needed more than the "
                f"{turn.spec.tools.max_steps} turns I'm allowed in one go. A narrower "
                "ask may fit; my operator can raise the limit.",
                state=TaskState.FAILED, reason=ReasonCode.POLICY_VIOLATION,
            )
        last = run.last
        if last is None:
            tail = "; ".join(stderr[-5:])
            return task.reply(
                f"The pi engine ended without a reply (exit {code})"
                + (f": {tail}" if tail else "."),
                state=TaskState.FAILED, reason=ReasonCode.ESCALATION,
            )
        text = _text_of(last.get("content"))
        stop = last.get("stopReason")
        if stop in ("error", "aborted"):
            error = str(last.get("errorMessage") or "")
            if is_spend_refusal(error):
                turn.emit("spend_limit_reached", error=error[:200])
                return task.reply(SPEND_LIMIT_REPLY, state=TaskState.FAILED,
                                  reason=ReasonCode.BUDGET_EXHAUSTED)
            return task.reply(error or text or f"The pi engine reported {stop}.",
                              state=TaskState.FAILED, reason=ReasonCode.ESCALATION)
        return task.reply(text)

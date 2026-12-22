"""The engine contract: what an engine is given for one turn, and what it returns."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

# Always passed to an engine's child process (pi, Claude Code) when set: what a program
# and the shell commands it runs need to work, and no variable whose job is to hold a
# credential. Proxies and CA bundles are here because a deny-by-default egress proxy
# (ergon's render) is how the child reaches its model at all. A proxy URL can carry
# user:password, and then the child's commands can read it, as they can read a key listed
# in the bundle's engine.<name>.env.
BASE_ENV = (
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TZ",
    "TMPDIR", "TERM",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY",
    "http_proxy", "https_proxy", "no_proxy", "all_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS",
)

if TYPE_CHECKING:
    from daedalus.bundle import AgentSpec
    from daedalus.protocols import Budget, CheckpointStore, MemoryStore
    from daedalus.task import Task
    from daedalus.tools.open import Deferral


@dataclass
class EngineTurn:
    """Everything an engine may use for one turn, and nothing else.

    The Agent builds this; the engine never reaches back into the Agent. `call_tool`
    takes a canonical tool name (`files.read`) and runs the Agent's allowlist check,
    approval gates and tool provider, so every engine gets the same enforcement.
    """

    task: Task
    messages: list[dict]  # system prompt, history and the user's message, as built today
    tools: list[dict]  # the allowlisted tool specs, canonical names
    call_tool: Callable[[str, dict], Awaitable[str]]
    emit: Callable[..., None]  # the trace stream (Agent._emit)
    budget: Budget
    checkpoints: CheckpointStore
    spec: AgentSpec  # limits (tools.*) and model settings, read-only
    # For tools the ENGINE runs itself (Claude Code's built-ins): the bundle's gates and
    # approver. Returns None to allow, or the refusal to show the model. None here means
    # nobody can approve, and an engine must deny.
    approve: Callable[[str, dict], Awaitable[str | None]] | None = None
    # For a tool the engine runs itself: True when nobody could approve it in this run
    # (gated, and the approver is the fail-closed DenyAll). The engine withholds such
    # tools rather than offer them to be refused. The rule lives in the Agent.
    withheld: Callable[[str], bool] | None = None
    # The agent's memory store. Model-driven engines don't touch it (the Agent recalls
    # before the turn); the scripted engine drives it directly (#227).
    memory: MemoryStore | None = None
    # This task's workspace (#247), when the bundle sets tools.workspace. An engine that
    # runs in a directory of its own (Claude Code) runs there instead of its bundle cwd.
    workspace: Path | None = None
    # When the Agent cancels this run (task_timeout), on the running loop's clock
    # (`loop.time()`). An engine with its own loop lands before it. None = not told.
    deadline: float | None = None
    # How many characters at the start of the system message are its stable block
    # (the persona, the owners' rules, the skills index: Agent._stable_system), the
    # part that is the same for every task until the bundle changes. The litellm
    # engine puts a prompt-cache marker at its end. The engines that run another
    # agent (claude-code, pi) do not read it: that agent builds its own requests.
    # 0 = not known.
    stable_chars: int = 0
    # Set when some of `tools` wait to be opened (tools.defer_over): which they are,
    # by service, and which services this conversation has open. The litellm engine
    # sends the rest, the built-in `tools.open`, and then the open services' tools;
    # `tools` still holds every tool the agent may call. None = every tool is sent,
    # and the Agent sets it for no other engine.
    deferral: Deferral | None = None


class Engine(Protocol):
    """Runs one turn of a task and returns the task with its reply and state set."""

    name: str

    async def run(self, turn: EngineTurn) -> Task: ...

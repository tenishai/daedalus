"""Starts Claude Code with an allowlisted environment (issue 353).

The Agent SDK builds the child's environment as os.environ plus ClaudeAgentOptions.env, and
options.env can only add, never remove. So the claude-code engine points the SDK's
cli_path at a one-line shell script that runs this file, and this file execs the real CLI
with only the variables on the allowlist. The SDK's merge still happens; its result goes
into this process, which throws most of it away.

Standard library only, and run by path (`python -I cc_launch.py`), so nothing of
daedalus's, the working folder's or PYTHONPATH's can be imported before the environment is trimmed.

The engine passes two variables in options.env: DAEDALUS_CC_REAL (the real CLI's absolute
path) and DAEDALUS_CC_ENV (the names to keep, space separated). Both are dropped here.
"""

from __future__ import annotations

import os
import sys

# Variables the SDK sets for the CLI (claude_agent_sdk _internal/transport/
# subprocess_cli.py, connect()), plus CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS, which the SDK
# never sets: it is the operator's own opt-in, read by the CLI, and kept so it still works.
# Kept next to the allowlist, or the SDK's control protocol and trace context would stop
# working. A name the SDK adds later is dropped until it is listed here, except
# CLAUDE_AGENT_SDK_*.
SDK_ENV = (
    "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SDK_READS_SESSION_STATE",
    "CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS", "CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING",
    "PWD", "TRACEPARENT", "TRACESTATE",
)
SDK_PREFIX = "CLAUDE_AGENT_SDK_"


def trimmed(environ: dict[str, str]) -> dict[str, str]:
    names = set(environ.get("DAEDALUS_CC_ENV", "").split()) | set(SDK_ENV)
    return {
        k: v for k, v in environ.items()
        if (k in names or k.startswith(SDK_PREFIX))
        and k not in ("DAEDALUS_CC_REAL", "DAEDALUS_CC_ENV")
    }


def main(argv: list[str]) -> None:
    real = os.environ.get("DAEDALUS_CC_REAL")
    if not real:
        sys.exit("cc_launch: DAEDALUS_CC_REAL is not set")
    os.execve(real, [real, *argv], trimmed(dict(os.environ)))


if __name__ == "__main__":
    main(sys.argv[1:])

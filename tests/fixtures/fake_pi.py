"""A stand-in for `pi --mode rpc`, for tests/test_engine_pi.py.

It speaks the parts of pi's RPC protocol the engine uses (pi docs/rpc.md, json.md,
rpc-extension-ui.md): it reads the `prompt` command, then plays FAKE_PI_SCRIPT, a JSON
list of steps, and answers `abort`. Like the real gate extension, it asks before every
tool call with an extension_ui_request (method input, title daedalus-approve) and runs the
call only on the exact answer "allow".

Steps:
  {"call": "<tool>", "input": {...}}  ask, then run it when allowed. A tool named
      mcp__<server>__<tool> is called on the daedalus bridge (DAEDALUS_PI_MCP_*), so
      call_tool really runs; any other tool "runs" by being written to the log.
  {"say": "<text>"}                   the final assistant message, then the run ends.
  {"error": "<message>"}              a final assistant message with stopReason error.
  {"wait": true}                      do nothing until aborted or killed.

FAKE_PI_LOG names a JSON-lines file it appends to: its argv and environment checks on
start, each tool result the model would see, and each tool that ran.
"""

import asyncio
import json
import os
import sys

LOG = os.environ.get("FAKE_PI_LOG")


def log(record):
    if LOG:
        with open(LOG, "a") as f:
            f.write(json.dumps(record) + "\n")


def out(record):
    sys.stdout.write(json.dumps(record) + "\n")
    sys.stdout.flush()


def assistant(text, stop="stop", error=None):
    message = {"role": "assistant", "content": [{"type": "text", "text": text}],
               "stopReason": stop, "model": "fake-model",
               "usage": {"input": 10, "output": 2, "cacheRead": 1, "cacheWrite": 0,
                         "totalTokens": 13, "cost": {"total": 0.25}}}
    if error:
        message["errorMessage"] = error
    out({"type": "message_end", "message": message})


async def call_bridge(tool, arguments):
    from mcp import ClientSession
    from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

    server = os.environ["DAEDALUS_PI_MCP_NAME"]
    prefix = "mcp__" + "".join(c if c.isalnum() or c == "_" else "_" for c in server) + "__"
    headers = {"Authorization": f"Bearer {os.environ['DAEDALUS_PI_MCP_TOKEN']}"}
    async with create_mcp_http_client(headers=headers) as http:
        async with streamable_http_client(os.environ["DAEDALUS_PI_MCP_URL"],
                                          http_client=http) as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await session.initialize()
                result = await session.call_tool(tool[len(prefix):], arguments)
    return result.content[0].text


async def main():
    log({"argv": sys.argv[1:], "cwd": os.getcwd(), "pid": os.getpid(),
         "has_token": "DAEDALUS_PI_MCP_TOKEN" in os.environ,
         "offline": os.environ.get("PI_OFFLINE"),
         "agent_dir": os.environ.get("PI_CODING_AGENT_DIR"),
         "child": os.environ.get("DAEDALUS_ENGINE_CHILD"),
         "env": sorted(os.environ)})
    script = json.loads(os.environ.get("FAKE_PI_SCRIPT", "[]"))
    reader = asyncio.StreamReader()
    loop = asyncio.get_running_loop()
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    answers: dict[str, asyncio.Future] = {}
    aborted = asyncio.Event()
    prompted = asyncio.Event()

    async def read():
        while line := await reader.readline():
            record = json.loads(line)
            kind = record.get("type")
            if kind == "prompt":
                log({"prompt": record["message"]})
                out({"id": record.get("id"), "type": "response", "command": "prompt",
                     "success": True, "data": {"disposition": "started"}})
                prompted.set()
            elif kind == "extension_ui_response":
                future = answers.pop(record["id"], None)
                if future and not future.done():
                    future.set_result(record)
            elif kind == "abort":
                log({"abort": True})
                aborted.set()
                for future in answers.values():
                    if not future.done():
                        future.set_result({"cancelled": True})
        aborted.set()  # stdin closed

    reading = asyncio.create_task(read())
    await prompted.wait()
    out({"type": "agent_start"})
    n = 0

    async def play():
        nonlocal n
        for step in script:
            out({"type": "turn_start"})
            if "call" in step:
                n += 1
                tool, args = step["call"], step.get("input", {})
                request_id = f"ask-{n}"
                answers[request_id] = loop.create_future()
                out({"type": "extension_ui_request", "id": request_id, "method": "input",
                     "title": "daedalus-approve",
                     "placeholder": json.dumps({"tool": tool, "input": args})})
                answer = await answers[request_id]
                value = answer.get("value")
                out({"type": "tool_execution_start", "toolCallId": f"c{n}",
                     "toolName": tool, "args": args})
                if value == "allow":
                    if tool.startswith("mcp__"):
                        text = await call_bridge(tool, args)
                    else:
                        text = f"ran {tool}"
                    log({"ran": tool, "input": args})
                    error = False
                else:
                    text = value[5:].strip() if isinstance(value, str) and value.startswith(
                        "deny:") else "denied: no approval came (fail closed)"
                    error = True
                log({"result": tool, "text": text, "isError": error})
                out({"type": "tool_execution_end", "toolCallId": f"c{n}", "toolName": tool,
                     "result": {"content": [{"type": "text", "text": text}]},
                     "isError": error})
            elif "say" in step:
                assistant(step["say"])
            elif "error" in step:
                assistant("", stop="error", error=step["error"])
            elif "wait" in step:
                await asyncio.Event().wait()

    player = asyncio.create_task(play())
    stopper = asyncio.create_task(aborted.wait())
    await asyncio.wait({player, stopper}, return_when=asyncio.FIRST_COMPLETED)
    if aborted.is_set() and not player.done():
        player.cancel()
        assistant("", stop="aborted")
        out({"type": "agent_end", "messages": [], "willRetry": False})
        out({"type": "agent_settled", "aborted": True})
    else:
        out({"type": "agent_end", "messages": [], "willRetry": False})
        out({"type": "agent_settled", "aborted": False})
    # Stay alive until stdin closes, as pi does in RPC mode.
    await reading


if __name__ == "__main__":
    asyncio.run(main())

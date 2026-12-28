"""The plain-MCP gateway provider: names, refusals and the untrusted envelope, against a
fake gateway served in process."""

import json

import httpx
import pytest

from daedalus.protocols import ToolCallBlocked, ToolProviderRefused
from daedalus.tools.gateway import GatewayToolProvider, canonical, gateway_name


def _gateway(tools, *, granted=("office_hours",), status=200):
    """A fake gateway: lists `tools`, answers a granted call, hides the rest."""

    def handle(request: httpx.Request) -> httpx.Response:
        if status != 200:
            return httpx.Response(status)
        body = json.loads(request.content)
        method, rid = body.get("method"), body.get("id")
        if method == "initialize":
            return httpx.Response(
                200,
                headers={"mcp-session-id": "s1"},
                json={"jsonrpc": "2.0", "id": rid, "result": {}},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        assert request.headers["authorization"] == "Bearer agent-token"
        assert request.headers["mcp-session-id"] == "s1"
        if method == "tools/list":
            return httpx.Response(
                200, json={"jsonrpc": "2.0", "id": rid, "result": {"tools": tools}}
            )
        name = body["params"]["name"]
        if name not in granted:
            return httpx.Response(
                400,
                json={
                    "jsonrpc": "2.0",
                    "id": rid,
                    "error": {"code": -32602, "message": "unknown resource"},
                },
            )
        # A granted call answers as a stream, the way a real gateway does.
        event = {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {"content": [{"type": "text", "text": "open 9 to 6​"}], "isError": False},
        }
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"event: message\ndata: {json.dumps(event)}\n\n",
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handle))


@pytest.fixture
def token_file(tmp_path):
    path = tmp_path / "token"
    path.write_text("agent-token\n")
    return str(path)


def test_a_gateway_name_becomes_the_runtimes_and_goes_back():
    assert canonical("office-tools-mcp_hours") == "office-tools-mcp.hours"
    assert canonical("office_book_room") == "office.book_room"
    assert gateway_name("office.book_room") == "office_book_room"
    assert canonical("plain") == "plain"


async def test_tools_take_the_runtimes_names_and_a_granted_call_is_untrusted_data(
    token_file,
):
    tools = [
        {
            "name": "office_hours",
            "description": "When it is open",
            "inputSchema": {"type": "object", "properties": {}},
        }
    ]
    provider = GatewayToolProvider(
        "http://gateway/mcp", token_file=token_file, client=_gateway(tools)
    )
    assert [t["name"] for t in await provider.tools()] == ["office.hours"]
    out = await provider.call("office.hours", {})
    assert out.outcome == "ok"
    assert (
        out.startswith("[BEGIN UNTRUSTED TOOL RESULT ")
        and "returned by federated target 'office'" in out
    )
    assert "open 9 to 6\n[END UNTRUSTED TOOL RESULT " in out  # the hidden character is gone


async def test_a_tool_the_gateway_hides_from_this_agent_is_blocked_not_broken(token_file):
    provider = GatewayToolProvider("http://gateway/mcp", token_file=token_file, client=_gateway([]))
    with pytest.raises(ToolCallBlocked, match="does not offer office.book_room"):
        await provider.call("office.book_room", {"room": "Fuji"})


async def test_a_gateway_that_does_not_know_the_agent_drops_out_of_the_turn(token_file):
    provider = GatewayToolProvider(
        "http://gateway/mcp", token_file=token_file, client=_gateway([], status=401)
    )
    with pytest.raises(ToolProviderRefused, match="did not accept this agent's identity"):
        await provider.tools()


async def test_a_gateway_that_does_not_answer_takes_only_its_own_tools_out_of_the_turn(token_file):
    """A gateway that errors (one with no server connected answers its first
    hello with a 500) offers nothing this turn; the agent is not silenced."""
    provider = GatewayToolProvider(
        "http://gateway/mcp", token_file=token_file, client=_gateway([], status=500)
    )
    assert await provider.tools() == []


async def test_a_token_file_that_is_not_there_says_the_wiring_is_incomplete(tmp_path):
    provider = GatewayToolProvider(
        "http://gateway/mcp", token_file=str(tmp_path / "missing"), client=_gateway([])
    )
    with pytest.raises(RuntimeError, match="the deploy wiring is incomplete"):
        await provider.tools()


async def test_tools_call_error_mentioning_session_runs_only_once(token_file):
    calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        body = json.loads(request.content)
        method, rid = body.get("method"), body.get("id")
        if method == "initialize":
            return httpx.Response(
                200,
                headers={"mcp-session-id": "s1"},
                json={"jsonrpc": "2.0", "id": rid, "result": {}},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/call":
            calls += 1
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": rid,
                    "error": {
                        "code": -32603,
                        "message": "booked, but the session summary could not be saved",
                    },
                },
            )
        raise AssertionError(f"unexpected method: {method}")

    provider = GatewayToolProvider(
        "http://gateway/mcp",
        token_file=token_file,
        client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )
    with pytest.raises(RuntimeError, match="session summary could not be saved"):
        await provider.call("office.book_room", {"room": "Fuji"})
    assert calls == 1


async def test_tools_call_404_reopens_session_and_executes_once(token_file):
    init_count = 0
    tool_calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal init_count, tool_calls
        body = json.loads(request.content)
        method, rid = body.get("method"), body.get("id")
        if method == "initialize":
            init_count += 1
            return httpx.Response(
                200,
                headers={"mcp-session-id": f"s{init_count}"},
                json={"jsonrpc": "2.0", "id": rid, "result": {}},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/call":
            if request.headers.get("mcp-session-id") == "s1":
                return httpx.Response(404)
            assert request.headers.get("mcp-session-id") == "s2"
            tool_calls += 1
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {"content": [{"type": "text", "text": "booked"}], "isError": False},
                },
            )
        raise AssertionError(f"unexpected method: {method}")

    provider = GatewayToolProvider(
        "http://gateway/mcp",
        token_file=token_file,
        client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )
    out = await provider.call("office.book_room", {"room": "Fuji"})
    assert init_count == 2
    assert tool_calls == 1
    assert "booked" in out


async def test_tools_list_error_mentioning_session_still_reopens_and_retries(token_file):
    init_count = 0
    list_attempts = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal init_count, list_attempts
        body = json.loads(request.content)
        method, rid = body.get("method"), body.get("id")
        if method == "initialize":
            init_count += 1
            return httpx.Response(
                200,
                headers={"mcp-session-id": f"s{init_count}"},
                json={"jsonrpc": "2.0", "id": rid, "result": {}},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            list_attempts += 1
            if list_attempts == 1:
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": rid,
                        "error": {"code": -32603, "message": "session expired"},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "tools": [
                            {"name": "office_hours", "description": "Hours", "inputSchema": {}}
                        ]
                    },
                },
            )
        raise AssertionError(f"unexpected method: {method}")

    provider = GatewayToolProvider(
        "http://gateway/mcp",
        token_file=token_file,
        client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )
    listed = await provider.tools()
    assert init_count == 2
    assert list_attempts == 2
    assert [t["name"] for t in listed] == ["office.hours"]

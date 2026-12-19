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

"""Tools opened on demand: a service's tool definitions are sent once the model opens
it, and a helper model may open some before the first call.

As in test_prompt_cache.py, a fake `litellm.acompletion` records the kwargs daedalus
sends, so what is checked is the request as the real client hands it to litellm.
Nothing reaches the network, and no model is asked anything here.
"""

import asyncio
import copy
import hashlib
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

import daedalus.agent as agent_module
from daedalus.agent import Agent, _with_open_note, _with_services_index
from daedalus.bundle import AgentSpec, Bundle, BundleError
from daedalus.checkpoints import SqliteCheckpoints
from daedalus.task import Message, Task
from daedalus.tools.compose import MultiToolProvider
from daedalus.tools.open import (
    MAX_OPEN,
    Deferral,
    OpenServices,
    router_picks,
    router_question,
    split,
)
from tests.fakes import FakeTools, RecordingApprover, ScriptedLLM
from tests.test_filter import LinesStore

MARK = {"type": "ephemeral"}
CLAUDE = "anthropic/claude-sonnet-4-5"
HELPER = "anthropic/claude-haiku-4-5"

SKILL = "---\nname: cost-report\nwhen_to_use: When asked for monthly spend.\n---\nRun it.\n"
QUESTION = "how many monitors alert?"


def tool(name: str, **properties) -> dict:
    return {
        "name": name,
        "description": f"{name} does its work",
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": sorted(properties),
        },
    }


#: The agent's own tool: its provider does not say `deferrable`.
OWN = [tool("files.read", path={"type": "string"})]
#: Six tools of three services, listed as a gateway would, in no order.
REMOTE = [
    tool("metrics.query", q={"type": "string"}),
    tool("metrics.list_monitors"),
    tool("tracker.search", jql={"type": "string"}),
    tool("tracker.get_issue", key={"type": "string"}),
    tool("pager.list_incidents"),
    tool("pager.get_incident", id={"type": "string"}),
]
LINES = (
    "  services:\n"
    "    metrics: Dashboards, monitors and time series.\n"
    "    tracker: Issues, their comments and their status.\n"
)


class Remote(FakeTools):
    """A provider that opts in, as the tool gateway and stdio MCP providers do."""

    deferrable = True


def _reply(text="done", calls=()):
    """A model reply. A call is a munged name, or (name, arguments)."""
    pairs = [(call, {}) if isinstance(call, str) else call for call in calls]
    tool_calls = [
        SimpleNamespace(
            id=f"call-{n}",
            function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
        )
        for n, (name, arguments) in enumerate(pairs)
    ]
    message = SimpleNamespace(content=text, reasoning_content=None, tool_calls=tool_calls or None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def opening(*services: str):
    return _reply("", calls=[("tools__open", {"services": list(services)})])


@pytest.fixture
def sent(monkeypatch):
    """Patch litellm.acompletion and stop the clock. The list holds a deep copy of
    each call's kwargs to the agent's model; `script` holds the replies still to give
    (then "done"). A call to the helper model is kept apart, in `helper`, and is
    answered with `router`: the text of its answer, or an async function to await."""
    import litellm

    class Sent(list):
        script: list = []
        router = "[]"

        def __init__(self):
            super().__init__()
            self.helper: list[dict] = []

    calls = Sent()

    async def fake(**kwargs):
        if kwargs["model"] == HELPER:
            calls.helper.append(copy.deepcopy(kwargs))
            return _reply(calls.router) if isinstance(calls.router, str) else await calls.router()
        calls.append(copy.deepcopy(kwargs))
        return calls.script.pop(0) if calls.script else _reply()

    monkeypatch.setattr(litellm, "acompletion", fake)
    monkeypatch.setattr(
        agent_module, "_utc_now", lambda: datetime(2026, 12, 22, 9, 30, tzinfo=UTC)
    )
    return calls


def make_agent(
    tmp_path, *, tools="", extra="", model="", remote=REMOTE, allow="['*']", **overrides
) -> Agent:
    """A bundle with a persona, owners' rules and a skill, one tool of its own and a
    gateway's worth of deferrable ones. `tools` and `model` are YAML for those blocks;
    `remote` is the gateway's listing, or the provider itself when a test reads its calls."""
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "agent.yaml").write_text(
        f"name: x\nmodel:\n  id: {CLAUDE}\n{model}"
        f"tools:\n  provider: none\n  allow: {allow}\n{tools}{extra}"
    )
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are x.")
    (tmp_path / "guardrails.md").write_text("Never share a password.\n")
    (tmp_path / "skills" / "cost-report").mkdir(parents=True, exist_ok=True)
    (tmp_path / "skills" / "cost-report" / "SKILL.md").write_text(SKILL)
    gateway = Remote(remote) if isinstance(remote, list) else remote
    return Agent(
        Bundle.load(tmp_path), tools=MultiToolProvider([FakeTools(OWN), gateway]), **overrides
    )


def ask(text: str = QUESTION, conversation: str | None = None, **metadata) -> Task:
    return Task(
        history=[Message(role="user", text=text, sender="U1")],
        context_id=conversation,
        metadata=metadata,
    )


def names(call: dict) -> list[str]:
    return [t["function"]["name"] for t in call["tools"]]


def system_text(call: dict) -> str:
    content = call["messages"][0]["content"]
    return content if isinstance(content, str) else "".join(b["text"] for b in content)


def last_result(call: dict) -> str:
    return call["messages"][-1]["content"]


async def run(agent: Agent, *tasks: Task) -> list[dict]:
    """Run the tasks; every event the agent emitted."""
    events: list[dict] = []
    agent.on_event = events.append
    for task in tasks or (ask(),):
        await agent.handle_task(task)
    return events


def of(events: list[dict], kind: str) -> list[dict]:
    return [e for e in events if e["type"] == kind]


def spec_of(tools: dict | None = None, model: dict | None = None) -> AgentSpec:
    return AgentSpec.model_validate(
        {"name": "x", "model": {"id": CLAUDE, **(model or {})}, "tools": tools or {}}
    )


# --- the bundle keys -------------------------------------------------------------------


def test_a_bundle_with_none_of_the_keys_defers_nothing_and_has_no_helper():
    spec = spec_of()

    assert spec.tools.defer_over is None
    assert spec.tools.services == {}
    assert spec.tools.router_timeout == 3.0
    assert spec.model.helper is None


def test_the_keys_load_and_a_service_line_is_one_line():
    spec = spec_of(
        {
            "defer_over": 10,
            "services": {"metrics": "Dashboards,\n  monitors and  time series.", "pager": None},
            "router_timeout": 0,
        },
        {"helper": HELPER},
    )

    assert spec.tools.defer_over == 10
    assert spec.tools.services == {
        "metrics": "Dashboards, monitors and time series.",
        "pager": "",
    }
    assert spec.tools.router_timeout == 0
    assert spec.model.helper == HELPER
    assert AgentSpec.model_validate(spec.model_dump()) == spec


def test_a_blank_helper_is_no_helper():
    assert spec_of(model={"helper": "  "}).model.helper is None


@pytest.mark.parametrize("tools", [{"defer_over": -1}, {"router_timeout": -0.5}])
def test_a_negative_count_or_timeout_fails_the_bundle(tools):
    with pytest.raises((BundleError, ValueError)):
        spec_of(tools)


# --- off: the request 0.18.0 sent -------------------------------------------------------

#: From daedalus 0.18.0 (316631f), the release before the keys existed: this bundle,
#: these tools, this question and this clock, a reply that calls `metrics__query` and
#: then "done". BODY is the SHA-256 of both requests' kwargs as litellm.acompletion
#: got them (json.dumps, sort_keys, separators (",", ":")), HASH the `prefix_hash` on
#: both `usage` events.
BODY_0_18_0 = "41189cd608509da0ebf0669fe43764af93418fdff9453c1a25736551ab9310b5"
HASH_0_18_0 = "7684e6f02c5d2825"
USAGE_0_18_0 = {
    "type", "model", "input_tokens", "output_tokens", "cache_read_input_tokens",
    "cache_creation_input_tokens", "prefix_hash", "tools_chars", "stable_chars",
    "volatile_chars",
}


def body(sent) -> str:
    text = json.dumps(list(sent), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize(
    "tools, model",
    [
        ("", ""),  # none of the keys
        (LINES + "  router_timeout: 5\n", f"  helper: {HELPER}\n"),  # all but the switch
        ("  defer_over: 6\n" + LINES, f"  helper: {HELPER}\n"),  # six tools is not over six
    ],
    ids=["no keys", "no defer_over", "not over the count"],
)
async def test_without_a_deferral_the_request_is_byte_for_byte_what_0_18_0_sent(
    tmp_path, sent, tools, model
):
    sent.script = [_reply("", calls=["metrics__query"])]
    agent = make_agent(tmp_path, tools=tools, model=model)

    events = await run(agent)

    assert len(sent) == 2
    assert body(sent) == BODY_0_18_0
    usage = of(events, "usage")
    assert [e["prefix_hash"] for e in usage] == [HASH_0_18_0, HASH_0_18_0]
    assert all(set(e) == USAGE_0_18_0 for e in usage)
    assert not of(events, "tools_deferred") and not of(events, "tools_routed")
    assert sent.helper == []
    assert "## Services" not in system_text(sent[0])


# --- on: what the model is sent ---------------------------------------------------------

ON = "  defer_over: 5\n" + LINES


async def test_over_the_count_the_model_gets_the_list_and_tools_open_and_no_deferred_schema(
    tmp_path, sent
):
    agent = make_agent(tmp_path, tools=ON)

    events = await run(agent)

    first, = sent
    # The agent's own tool, then tools.open, and nothing a service holds.
    assert names(first) == ["files__read", "tools__open"]
    opener = first["tools"][-1]
    assert opener["cache_control"] == MARK  # the one marker on the tools
    assert opener["function"]["parameters"] == {
        "type": "object",
        "properties": {
            "services": {
                "type": "array",
                "items": {"type": "string", "enum": ["metrics", "pager", "tracker"]},
                "description": "The services to open, by name.",
            }
        },
        "required": ["services"],
    }
    # The list ends the stable block, after the skills index, and is marked with it.
    stable, volatile = first["messages"][0]["content"]
    assert stable["cache_control"] == MARK
    assert stable["text"] == agent._stable_system() + (
        "\n\n## Services\n"
        "You can use these services. Their tools are not in your tool list until you "
        "open them: call `tools.open` with the services you need, and their tools are "
        "yours from your next step. A service stays open for this conversation.\n"
        "- `metrics` — Dashboards, monitors and time series.\n"
        "- `pager`\n"
        "- `tracker` — Issues, their comments and their status."
    )
    assert agent._stable_system().endswith("When asked for monthly spend.")
    assert "## Services" not in volatile["text"]
    assert "metrics__query" not in json.dumps(first)
    # Every tool is still the agent's to call, and the trace says which wait.
    assert of(events, "tools_offered")[0]["names"] == [t["name"] for t in OWN + REMOTE]
    assert of(events, "tools_deferred") == [
        {
            "type": "tools_deferred",
            "services": {"metrics": 2, "pager": 2, "tracker": 2},
            "open": [],
        }
    ]


async def test_an_opened_service_is_sent_on_the_next_call_in_a_fixed_order_and_the_hash_holds(
    tmp_path, sent
):
    # Asked for in one order, sent in another: by service, then by tool.
    sent.script = [opening("tracker", "metrics"), _reply("", calls=["metrics__query"])]
    remote = Remote(REMOTE)
    agent = make_agent(tmp_path, tools=ON, remote=remote)

    events = await run(agent)

    first, second, third = sent
    assert names(first) == ["files__read", "tools__open"]
    assert names(second) == names(third) == [
        "files__read", "tools__open",
        "metrics__list_monitors", "metrics__query", "tracker__get_issue", "tracker__search",
    ]
    assert last_result(second) == (
        "Opened tracker (2 tools), metrics (2 tools). "
        "Their tools are in your tool list from your next step."
    )
    # Everything up to the marker on tools.open is what the first call sent, and so
    # is the system prompt: opening a service added definitions after them.
    assert second["tools"][:2] == first["tools"]
    assert [i for i, t in enumerate(second["tools"]) if "cache_control" in t] == [1]
    assert second["messages"][0] == first["messages"][0]
    one, two, three = of(events, "usage")
    assert one["prefix_hash"] == two["prefix_hash"] == three["prefix_hash"]
    assert one["tools_chars"] == two["tools_chars"]
    assert one["opened_chars"] == 0
    unmarked = [{k: v for k, v in t.items() if k != "cache_control"} for t in second["tools"][2:]]
    assert two["opened_chars"] == len(json.dumps(unmarked, separators=(",", ":")))
    assert of(events, "tools_opened") == [
        {"type": "tools_opened", "services": ["tracker", "metrics"], "by": "model"}
    ]
    # The opened tool ran like any other.
    assert remote.calls == [("metrics.query", {})]
    assert last_result(third) == "ok: metrics.query"


async def test_a_call_to_a_tool_whose_service_is_not_open_opens_it_and_runs(tmp_path, sent):
    sent.script = [_reply("", calls=[("pager__get_incident", {"id": "P1"})])]
    remote = Remote(REMOTE)
    agent = make_agent(tmp_path, tools=ON, remote=remote)

    events = await run(agent)

    first, second = sent
    assert names(first) == ["files__read", "tools__open"]
    assert remote.calls == [("pager.get_incident", {"id": "P1"})]
    # The model reads the tool's result, not an error about an unopened service.
    assert last_result(second) == "ok: pager.get_incident"
    assert names(second)[2:] == ["pager__get_incident", "pager__list_incidents"]
    assert of(events, "tools_opened") == [
        {"type": "tools_opened", "services": ["pager"], "by": "call"}
    ]
    assert of(events, "tool_result")[0]["outcome"] == "ok"


async def test_tools_open_refuses_a_name_that_is_no_service_and_says_which_are(tmp_path, sent):
    sent.script = [opening("billing"), _reply("", calls=[("tools__open", {})])]
    agent = make_agent(tmp_path, tools=ON)

    events = await run(agent)

    _, second, third = sent
    assert last_result(second) == (
        "error: No service named billing. "
        "Give `services` as a list of names from: metrics, pager, tracker."
    )
    assert last_result(third) == (
        "error: Give `services` as a list of names from: metrics, pager, tracker."
    )
    assert names(third) == ["files__read", "tools__open"]
    assert [e["outcome"] for e in of(events, "tool_result")] == ["error", "error"]
    assert not of(events, "tools_opened")


# --- open for the conversation, four at most ---------------------------------------------

SIX = [tool(f"{service}.read") for service in ("a", "b", "c", "d", "e", "f")] + [
    tool(f"{service}.write") for service in ("a", "b", "c", "d", "e", "f")
]


async def test_a_service_stays_open_for_the_conversation_and_not_for_another(tmp_path, sent):
    sent.script = [opening("tracker")]
    agent = make_agent(tmp_path, tools=ON)

    events = await run(
        agent, ask(conversation="c1"), ask(conversation="c1"), ask(conversation="c2")
    )

    _, _, again, other = sent
    assert names(again) == ["files__read", "tools__open", "tracker__get_issue", "tracker__search"]
    assert names(other) == ["files__read", "tools__open"]
    assert [e["open"] for e in of(events, "tools_deferred")] == [[], ["tracker"], []]
    # The stable opening is the same whatever is open.
    assert len({e["prefix_hash"] for e in of(events, "usage")}) == 1
    # The turn that starts with the service open is told so; no other one is.
    assert system_text(again) == system_text(other) + open_now("`tracker` is open. Its")
    assert [OPEN_NOW in system_text(call) for call in sent] == [False, False, True, False]


async def test_the_fifth_service_closes_the_one_used_longest_ago_when_the_next_turn_starts(
    tmp_path, sent
):
    assert MAX_OPEN == 4
    # One turn opens five, then uses `a`, which was opened first.
    sent.script = [opening("a", "b", "c", "d", "e"), _reply("", calls=["a__read"])]
    agent = make_agent(tmp_path, tools="  defer_over: 5\n", remote=SIX)

    events = await run(agent, ask(conversation="c1"), ask(conversation="c1"))

    _, during, _, after = sent
    # Within the turn nothing closes: a definition is not taken away mid-task.
    assert names(during)[2:] == [f"{s}__{t}" for s in "abcde" for t in ("read", "write")]
    # The next turn starts with four: `b` was used longest ago.
    assert names(after)[2:] == [f"{s}__{t}" for s in "acde" for t in ("read", "write")]
    assert of(events, "tools_deferred")[1]["open"] == ["c", "d", "e", "a"]


def test_open_services_are_bounded_per_conversation_and_across_conversations():
    services = dict.fromkeys("abcdef", [])
    kept = OpenServices(max_open=2, max_conversations=2)

    one = kept.start_turn("c1", services)
    one += ["a", "b", "c"]
    assert kept.start_turn("c1", services) == ["b", "c"]
    # A service the listing no longer has is dropped with the turn's start.
    assert kept.start_turn("c1", {"c": []}) == ["c"]
    # A third conversation forgets the one heard from longest ago.
    kept.start_turn("c2", services).append("d")
    kept.start_turn("c1", services)
    kept.start_turn("c3", services)
    assert kept.start_turn("c1", services) == ["c"]
    assert kept.start_turn("c2", services) == []


def test_the_split_orders_services_and_their_tools_by_name_and_keeps_unprefixed_tools_out():
    listed = [tool("b.z"), tool("a-b.y"), tool("a.x"), tool("b.a"), tool("loose"), tool("own.t")]

    services = split(listed, lambda name: not name.startswith("own."))

    assert {name: [t["name"] for t in tools] for name, tools in services.items()} == {
        "a": ["a.x"], "a-b": ["a-b.y"], "b": ["b.a", "b.z"],
    }
    assert list(services) == ["a", "a-b", "b"]
    deferral = Deferral(services=services, lines={}, open=["b", "a"])
    assert [t["name"] for t in deferral.opened()] == ["a.x", "b.a", "b.z"]


def test_the_list_of_services_is_put_in_a_prompt_once():
    stable, index = "You are x.", "\n\n## Services\n- `metrics`"
    messages = [{"role": "system", "content": stable + "\n\n## Notices\n- n"}]

    once = _with_services_index(messages, stable, index)

    assert once[0]["content"] == stable + index + "\n\n## Notices\n- n"
    # A resumed task's checkpointed prompt already has it.
    assert _with_services_index(once, stable, index) == once
    # A prompt from before the rules changed does not open with today's block.
    old = [{"role": "system", "content": "You were y."}]
    assert _with_services_index(old, stable, index) == old


# --- a task that starts with services open is told which ---------------------------------

OPEN_NOW = "## Services open now"

#: From daedalus 0.19.0 (1043519), the release before the note: the bundle with `ON`,
#: this question and this clock, a reply that opens tracker and metrics, one that calls
#: `metrics__query`, then "done". The SHA-256 of the three requests (`body`) and the
#: `prefix_hash` on their `usage` events.
BODY_0_19_0 = "cb2e015378429ef471602c18a6535e3d56cf7b482c5e491ab39e861650c569f2"
HASH_0_19_0 = "3b1ca0ed793d1c5f"


def open_now(opening_words: str) -> str:
    """The note for one service ("`x` is open. Its") or several ("`x` and `y` are
    open. Their")."""
    them = "it" if opening_words.endswith("Its") else "them"
    return (
        f"\n\n{OPEN_NOW}\n{opening_words} tools are in your tool list already. "
        f"Do not open {them} again."
    )


async def test_a_task_that_starts_with_nothing_open_is_byte_for_byte_what_0_19_0_sent(
    tmp_path, sent
):
    # The model opens two services itself: its own `tools.open` result tells it so,
    # and the system prompt is not written again inside a task.
    sent.script = [opening("tracker", "metrics"), _reply("", calls=["metrics__query"])]
    agent = make_agent(tmp_path, tools=ON)

    events = await run(agent)

    assert len(sent) == 3
    assert body(sent) == BODY_0_19_0
    assert [e["prefix_hash"] for e in of(events, "usage")] == [HASH_0_19_0] * 3
    assert OPEN_NOW not in json.dumps(list(sent))


async def test_the_note_is_written_once_for_a_task_and_a_resumed_task_keeps_it(tmp_path, sent):
    # Each reply spends 15 tokens: the budget ends the task after its second step.
    sent.router = '["tracker"]'
    sent.script = [opening("metrics"), _reply("", calls=["metrics__query"])]
    agent = make_agent(
        tmp_path,
        tools=ROUTED,
        model=WITH_HELPER + "  budget:\n    per_task_tokens: 25\n",
        checkpoints=SqliteCheckpoints(tmp_path / "checkpoints.db"),
    )
    task = ask()

    await run(agent, task)
    assert len(sent) == 2
    resumed = await agent.resume(task.id)

    first, second, third = sent
    assert resumed.agent_text() == "done"
    # The router opened tracker and the model opened metrics: both are sent from the
    # second step, and the note still says what the task started with.
    assert names(second)[2:] == names(third)[2:] == [
        "metrics__list_monitors", "metrics__query", "tracker__get_issue", "tracker__search",
    ]
    assert system_text(first).endswith(open_now("`tracker` is open. Its"))
    assert first["messages"][0] == second["messages"][0] == third["messages"][0]
    assert system_text(third).count(OPEN_NOW) == 1


def test_the_note_names_the_open_services_in_the_fixed_order_and_is_put_in_a_prompt_once():
    services = {name: [tool(f"{name}.read")] for name in ("a", "b", "c")}
    lines = dict.fromkeys(services, "")

    assert Deferral(services=services, lines=lines, open=[]).open_note() == ""
    assert Deferral(services=services, lines=lines, open=["b"]).open_note() == open_now(
        "`b` is open. Its"
    )
    assert Deferral(services=services, lines=lines, open=["c", "a"]).open_note() == open_now(
        "`a` and `c` are open. Their"
    )
    three = Deferral(services=services, lines=lines, open=["c", "b", "a"]).open_note()
    assert three == open_now("`a`, `b` and `c` are open. Their")

    messages = [{"role": "system", "content": "You are x."}, {"role": "user", "content": "hi"}]
    once = _with_open_note(messages, three)
    assert once == [{"role": "system", "content": "You are x." + three}, messages[1]]
    # A resumed task's checkpointed prompt already has the note it started with.
    assert _with_open_note(once, open_now("`b` is open. Its")) == once
    assert _with_open_note(messages, "") == messages


# --- what the agent may call is decided before the split ---------------------------------


async def test_a_tool_outside_the_allowlist_is_in_no_service_and_cannot_be_called(tmp_path, sent):
    sent.script = [opening("tracker"), _reply("", calls=["tracker__get_issue"])]
    remote = Remote(REMOTE)
    agent = make_agent(
        tmp_path,
        tools="  defer_over: 2\n",
        allow="['files.*', 'metrics.*', 'tracker.search']",
        remote=remote,
    )

    await run(agent)

    first, second, third = sent
    # No pager tool is allowed, so there is no pager service to open.
    assert first["tools"][-1]["function"]["parameters"]["properties"]["services"]["items"][
        "enum"
    ] == ["metrics", "tracker"]
    assert "pager" not in system_text(first)
    assert names(second)[2:] == ["tracker__search"]
    assert "unknown or disallowed tool 'tracker__get_issue'" in last_result(third)
    assert remote.calls == []


GATE = "approvals:\n  gates:\n    - match: 'pager.*'\n      require: plan_approval\n"


async def test_a_gated_service_nobody_can_approve_is_withheld_not_deferred(tmp_path, sent):
    agent = make_agent(tmp_path, tools="  defer_over: 2\n", extra=GATE)

    events = await run(agent)

    assert of(events, "tools_deferred")[0]["services"] == {"metrics": 2, "tracker": 2}
    assert "- `pager`" not in system_text(sent[0])
    assert "Tools you can't use in this run" in system_text(sent[0])


async def test_a_gate_is_asked_for_a_call_to_a_tool_whose_service_was_not_open(tmp_path, sent):
    sent.script = [_reply("", calls=[("pager__get_incident", {"id": "P1"})])]
    remote, approver = Remote(REMOTE), RecordingApprover(False)
    agent = make_agent(
        tmp_path,
        tools="  defer_over: 2\n",
        extra=GATE,
        approver=approver,
        remote=remote,
    )

    await run(agent)

    assert [action for action, _ in approver.asked] == ["pager.get_incident"]
    assert last_result(sent[1]).startswith("blocked: pager.get_incident requires approval")
    assert remote.calls == []


async def test_a_bound_argument_is_hidden_in_an_opened_schema_and_filled_on_the_call(
    tmp_path, sent
):
    sent.script = [opening("metrics"), _reply("", calls=[("metrics__query", {"q": "mine"})])]
    remote = Remote(REMOTE)
    agent = make_agent(
        tmp_path,
        tools="  defer_over: 2\n  bind:\n    metrics.query: {q: scope.query}\n",
        remote=remote,
    )

    await run(agent, ask(scope={"query": "the room's"}))

    query = next(t for t in sent[1]["tools"] if t["function"]["name"] == "metrics__query")
    assert query["function"]["parameters"] == {"type": "object", "properties": {}, "required": []}
    assert remote.calls == [("metrics.query", {"q": "the room's"})]


# --- the litellm engine only -------------------------------------------------------------


class Capture:
    """An engine that keeps the turn it was handed and answers."""

    name = "capture"

    def __init__(self):
        self.turn = None

    async def run(self, turn):
        self.turn = turn
        return turn.task.reply("ok")


@pytest.mark.parametrize("engine", ["claude-code", "pi"])
async def test_an_engine_that_runs_another_agent_is_handed_every_tool_and_no_list(
    tmp_path, engine
):
    plain = make_agent(tmp_path / "plain", engine=engine)
    keyed = make_agent(tmp_path / "keyed", tools=ON, model=f"  helper: {HELPER}\n", engine=engine)
    turns = []
    for agent in (plain, keyed):
        capture = Capture()
        agent._engine = lambda capture=capture: capture
        await agent.handle_task(ask())
        turns.append(capture.turn)

    without, with_keys = turns
    assert with_keys.deferral is None
    assert [t["name"] for t in with_keys.tools] == [t["name"] for t in OWN + REMOTE]
    assert with_keys.tools == without.tools
    assert with_keys.messages == without.messages
    assert with_keys.stable_chars == without.stable_chars
    assert "## Services" not in with_keys.messages[0]["content"]


async def test_the_litellm_engine_is_handed_the_split(tmp_path):
    agent = make_agent(tmp_path, tools=ON)
    capture = Capture()
    agent._engine = lambda: capture

    await agent.handle_task(ask())

    turn = capture.turn
    assert sorted(turn.deferral.services) == ["metrics", "pager", "tracker"]
    assert turn.deferral.names() == {t["name"] for t in REMOTE}
    assert [t["name"] for t in turn.tools] == [t["name"] for t in OWN + REMOTE]
    assert turn.stable_chars == len(agent._stable_system()) + len(turn.deferral.index())
    assert turn.messages[0]["content"][: turn.stable_chars].endswith(
        "- `tracker` — Issues, their comments and their status."
    )


def test_the_verbose_printer_names_the_services_that_wait_and_the_ones_opened():
    from click.testing import CliRunner

    from daedalus.cli import _print_event

    def rendered(event: dict) -> str:
        with CliRunner().isolation() as (out, _err, _):
            _print_event(event)
            return out.getvalue().decode()

    waiting = {"type": "tools_deferred", "services": {"metrics": 2, "pager": 3}, "open": ["pager"]}
    assert rendered(waiting) == "  [tools] opened on demand: metrics (2), pager (3); open: pager\n"
    opened = {"type": "tools_opened", "services": ["metrics"], "by": "call"}
    assert rendered(opened) == "  [tools] opened metrics (by call)\n"
    routed = {"type": "tools_routed", "outcome": "ok", "picks": ["metrics"], "opened": []}
    assert rendered(routed) == "  [tools] router: ok, picked metrics\n"
    assert rendered({"type": "tools_routed", "outcome": "timeout", "picks": []}) == (
        "  [tools] router: timeout\n"
    )


# --- the router --------------------------------------------------------------------------

ROUTED = ON + "  router_timeout: 2\n"
WITH_HELPER = f"  helper: {HELPER}\n"


async def test_the_routers_picks_are_open_before_the_first_model_call(tmp_path, sent):
    # The answer carries words beside the list: only the names are used.
    sent.router = 'These two: ["tracker", "billing"] ROUTER-WORDS'
    agent = make_agent(tmp_path / "routed", tools=ROUTED, model=WITH_HELPER)
    plain = make_agent(tmp_path / "plain", tools=ON)

    events = await run(agent)
    plain_events = await run(plain)

    routed, unrouted = sent
    assert names(routed) == ["files__read", "tools__open", "tracker__get_issue", "tracker__search"]
    assert names(unrouted) == ["files__read", "tools__open"]
    # `billing` is no service of this agent's, so it opened nothing.
    assert of(events, "tools_routed") == [
        {"type": "tools_routed", "outcome": "ok", "picks": ["tracker"], "opened": ["tracker"]}
    ]
    assert of(events, "tools_opened") == [
        {"type": "tools_opened", "services": ["tracker"], "by": "router"}
    ]
    # Nothing the helper model wrote is in the request: everything up to tools.open
    # and the stable block are what an agent with no router sends, and so are the
    # messages, but for the note that names what is open, after the stable block.
    assert "ROUTER-WORDS" not in json.dumps(routed)
    assert routed["tools"][:2] == unrouted["tools"]
    stable, volatile = routed["messages"][0]["content"]
    plain_stable, plain_volatile = unrouted["messages"][0]["content"]
    assert stable == plain_stable and stable["cache_control"] == MARK
    assert volatile == {
        "type": "text",
        "text": plain_volatile["text"] + open_now("`tracker` is open. Its"),
    }
    assert routed["messages"][1:] == unrouted["messages"][1:]
    usage, = [e for e in of(events, "usage") if not e.get("kind")]
    plain_usage, = of(plain_events, "usage")
    assert usage["prefix_hash"] == plain_usage["prefix_hash"]
    assert usage["stable_chars"] == plain_usage["stable_chars"]


async def test_the_router_is_asked_with_the_service_lines_the_message_and_the_exchange_before(
    tmp_path, sent
):
    agent = make_agent(tmp_path, tools=ROUTED, model=WITH_HELPER)
    long = "why is the checkout monitor red? " + "x" * 1500 + "PAST-THE-CUT"
    task = Task(
        history=[
            Message(role="user", text="an older question", sender="U1"),
            Message(role="agent", text="an older answer"),
            Message(role="user", text="what broke last night?", sender="U1"),
            Message(role="agent", text="The deploy at 02:10."),
            Message(role="user", text=long, sender="U1"),
        ]
    )

    await run(agent, task)

    asked, = sent.helper
    assert asked["model"] == HELPER and "tools" not in asked
    assert asked["max_tokens"] == agent._router_llm.max_tokens_sent
    system, user = asked["messages"]
    assert system_text(asked).endswith(
        "Services:\n"
        "- metrics: Dashboards, monitors and time series.\n"
        "- tracker: Issues, their comments and their status."
    )
    assert "JSON list of at most 3 service names" in system_text(asked)
    assert user["content"] == (
        "The exchange before it:\n"
        "Person: what broke last night?\n"
        "Assistant: The deploy at 02:10.\n\n"
        "The newest message:\n" + long[:1500]
    )
    assert "older" not in json.dumps(asked) and "PAST-THE-CUT" not in json.dumps(asked)
    # Thinking is off for the helper model, as for the memory filter's.
    assert agent._router_llm.thinking_kwargs == agent._side_client(HELPER).thinking_kwargs
    assert router_question({"a": ""}, "hi", [])[1]["content"] == "The newest message:\nhi"


def test_the_routers_answer_is_at_most_three_services_it_was_given():
    services = dict.fromkeys(["a", "b", "c", "d"], "")

    assert router_picks('["a", "b", "c", "d"]', services) == ["a", "b", "c"]
    assert router_picks('```json\n["d", "zzz", "d", 7]\n```', services) == ["d"]
    assert router_picks("[]", services) == []
    # The list is read wherever it sits in the answer.
    assert router_picks('{"services": ["b"]}', services) == ["b"]
    for text in ("", "a and b", '{"services": "a"}', "[a, b]", '"a"'):
        assert router_picks(text, services) is None


async def test_the_routers_call_is_a_usage_event_of_its_own_kind_and_no_turn_of_the_task(
    tmp_path, sent
):
    sent.router = '["metrics"]'
    agent = make_agent(tmp_path, tools=ROUTED, model=WITH_HELPER)

    events = await run(agent)

    routers = [e for e in of(events, "usage") if e.get("kind")]
    assert routers == [
        {
            "type": "usage", "kind": "router", "model": HELPER, "input_tokens": 10,
            "output_tokens": 5, "cache_read_input_tokens": None,
            "cache_creation_input_tokens": None,
        }
    ]
    # The task's own record counts the agent's model: one call, its tokens.
    summary, = of(events, "task_usage")
    assert (summary["model"], summary["turns"], summary["input"]) == (CLAUDE, 1, 10)


async def test_a_router_that_is_late_opens_nothing_and_the_task_goes_on(tmp_path, sent):
    cancelled = []

    async def never():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    sent.router = never
    agent = make_agent(
        tmp_path, tools=ON + "  router_timeout: 0.05\n", model=WITH_HELPER
    )

    events = await run(agent)

    first, = sent
    assert names(first) == ["files__read", "tools__open"]
    assert of(events, "tools_routed") == [
        {"type": "tools_routed", "outcome": "timeout", "picks": [], "opened": []}
    ]
    await asyncio.sleep(0)  # on Python 3.13.12 and 3.14.3 the cancel lands a loop turn later
    assert cancelled == [True]
    assert not [e for e in of(events, "usage") if e.get("kind")]
    assert of(events, "task_usage")[0]["turns"] == 1


async def boom():
    raise RuntimeError("the helper model is down")


@pytest.mark.parametrize(
    "router, routed",
    [
        ("tracker, I think", {"outcome": "unparsed"}),
        ('{"service": "tracker"}', {"outcome": "unparsed"}),
        ('["billing"]', {"outcome": "ok"}),
        (boom, {"outcome": "error", "error": f"{HELPER}: the helper model is down"}),
    ],
    ids=["prose", "an object", "no such service", "the call failed"],
)
async def test_a_router_answer_that_names_no_service_opens_nothing(tmp_path, sent, router, routed):
    sent.router = router
    agent = make_agent(tmp_path, tools=ROUTED, model=WITH_HELPER)

    events = await run(agent)

    first, = sent
    assert names(first) == ["files__read", "tools__open"]
    assert of(events, "tools_routed") == [
        {"type": "tools_routed", "picks": [], "opened": [], **routed}
    ]
    assert not of(events, "tools_opened")


@pytest.mark.parametrize(
    "tools, model",
    [
        (ROUTED, ""),  # no helper model
        ("  defer_over: 5\n", WITH_HELPER),  # no line for any service
        (ON + "  router_timeout: 0\n", WITH_HELPER),  # switched off
        (LINES, WITH_HELPER),  # nothing is deferred
    ],
    ids=["no helper", "no lines", "timeout 0", "no defer_over"],
)
async def test_there_is_no_router_without_a_deferral_a_helper_lines_and_time(
    tmp_path, sent, tools, model
):
    agent = make_agent(tmp_path, tools=tools, model=model)

    events = await run(agent)

    assert agent._router_llm is None
    assert sent.helper == [] and not of(events, "tools_routed")


async def test_the_router_is_not_asked_again_after_a_listing_that_deferred_nothing(
    tmp_path, sent
):
    # Six tools are not over six: every definition is sent, so there is nothing to open.
    agent = make_agent(tmp_path, tools="  defer_over: 6\n" + LINES, model=WITH_HELPER)

    events = await run(agent, ask(), ask(), ask())

    assert len(sent.helper) <= 1  # the first task could not know
    assert not of(events, "tools_routed")
    assert all(names(call) == names(sent[0]) and len(names(call)) == 7 for call in sent)


@pytest.mark.parametrize("engine", ["claude-code", "pi"])
async def test_another_engine_has_no_router(tmp_path, sent, engine):
    agent = make_agent(tmp_path, tools=ROUTED, model=WITH_HELPER, engine=engine)
    agent._engine = Capture

    await agent.handle_task(ask())

    assert agent._router_llm is None and sent.helper == []


# --- the helper model and the memory filter -----------------------------------------------

FILTER = "memory:\n  personal: techne\n  record_turns: true\n  filter: true\n"


@pytest.mark.parametrize(
    "filter_model, model, asked",
    [
        ("  filter_model: openai/small-filter\n", WITH_HELPER, "openai/small-filter"),
        ("", WITH_HELPER, HELPER),
        ("", "", CLAUDE),
    ],
    ids=["filter_model", "helper", "the agent's own"],
)
def test_the_memory_filter_asks_filter_model_then_the_helper_then_the_agents_model(
    tmp_path, filter_model, model, asked
):
    from daedalus.memory.filter import ANSWER_TOKENS

    agent = make_agent(tmp_path, model=model, extra=FILTER + filter_model, memory=LinesStore([]))

    client = agent._filter_lane.llm
    assert client.model == asked
    assert client.max_tokens == ANSWER_TOKENS
    assert client is agent._side_client(asked)


def test_a_client_handed_to_the_agent_is_the_filters_unless_the_bundle_names_a_model(tmp_path):
    given = ScriptedLLM()
    plain = make_agent(tmp_path / "plain", extra=FILTER, memory=LinesStore([]), llm=given)
    named = make_agent(
        tmp_path / "named", model=WITH_HELPER, extra=FILTER, memory=LinesStore([]), llm=given
    )

    assert plain._filter_lane.llm is given
    assert named._filter_lane.llm.model == HELPER


def test_the_router_and_the_filter_share_the_helper_models_client(tmp_path):
    agent = make_agent(
        tmp_path, tools=ROUTED, model=WITH_HELPER, extra=FILTER, memory=LinesStore([])
    )

    assert agent._router_llm is agent._filter_lane.llm


def test_a_tier_word_is_not_a_helper_model(tmp_path):
    with pytest.raises(BundleError, match="model.helper is the tier 'fast'"):
        make_agent(tmp_path, model="  helper: fast\n")

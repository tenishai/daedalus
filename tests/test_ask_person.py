"""ask.person (issue #312): a reserved tool that ends the turn input-required, reason 700,
with the question as the reply. Each engine offers it and honours it, the tool posts
nothing itself, and on Slack the person's next message continues the task with its
history. No live model, Claude or Slack: scripted fakes throughout."""

import pytest

from daedalus.agent import Agent
from daedalus.bundle import BundleError
from daedalus.memory.journal import recent
from daedalus.protocols import DenyAll, ToolCall
from daedalus.task import CABAL_REASON_KEY, REASON_KEY, Message, ReasonCode, Task, TaskState
from daedalus.tools.ask import ASK_TOOL, AskToolProvider
from tests.fakes import FakeTools, ScriptedLLM
from tests.test_agent_journal import FakeMemory
from tests.test_agent_tools import READ_SPEC, make_agent, tool_turn
from tests.test_transport_slack import CH, event, make

ASK_CALL = lambda q="Which environment?", id="a": ToolCall(  # noqa: E731
    id=id, name="ask__person", arguments={"question": q}
)


class AskAndFiles(FakeTools):
    """files.read (recorded) beside the real ask.person listing."""

    async def tools(self):
        return [READ_SPEC, *await AskToolProvider().tools()]


def _agent(tmp_path, llm, tools=None, **agent_kw):
    """An agent whose bundle allows files.read and ask.person, over a provider that
    lists both."""
    base = make_agent(tmp_path, allow=["files.read", ASK_TOOL])
    return Agent(base.bundle, llm=llm, tools=tools or AskAndFiles([READ_SPEC]), **agent_kw)


# -- the provider ----------------------------------------------------------------


async def test_the_provider_lists_one_tool_that_takes_a_question():
    [spec] = await AskToolProvider().tools()
    assert spec["name"] == "ask.person"
    assert spec["parameters"]["required"] == ["question"]


async def test_a_bundle_loads_the_group_and_the_allowlist_still_decides(tmp_path):
    extra = "  builtin:\n    ask: {}\n"
    allowed = make_agent(tmp_path / "a", allow=["ask.person"], tools_extra=extra) \
        if (tmp_path / "a").mkdir() is None else None
    # No tools= given to the Agent: the provider comes from the bundle's builtin group.
    loaded = Agent(allowed.bundle, llm=ScriptedLLM("x"))
    assert [t["name"] for t in await loaded._allowed_tools()] == ["ask.person"]
    unlisted = make_agent(tmp_path, allow=["files.read"], tools_extra=extra)
    unlisted = Agent(unlisted.bundle, llm=ScriptedLLM("x"))
    assert await unlisted._allowed_tools() == []  # loaded, but the bundle did not allow it


async def test_called_by_an_engine_that_does_not_end_the_turn_it_says_so():
    result = await AskToolProvider().call(ASK_TOOL, {"question": "q"})
    assert "no question was sent" in result


async def test_an_unknown_builtin_group_still_fails_the_bundle(tmp_path):
    with pytest.raises(BundleError, match="available: files, exec, ask"):
        base = make_agent(tmp_path, allow=[], tools_extra="  builtin:\n    nope: {}\n")
        Agent(base.bundle, llm=ScriptedLLM("x"))


# -- the litellm engine ----------------------------------------------------------


async def test_litellm_a_turn_that_calls_it_ends_input_required_with_code_700(tmp_path):
    tools = AskAndFiles([READ_SPEC])
    llm = ScriptedLLM(tool_turn(ASK_CALL()), "never reached")
    agent = _agent(tmp_path, llm, tools)
    task = await agent.handle_task(Task.from_text("deploy it"))
    assert task.state is TaskState.INPUT_REQUIRED
    assert task.reason_code is ReasonCode.HUMAN_INPUT_REQUIRED
    assert task.metadata[REASON_KEY] == 700 and task.metadata[CABAL_REASON_KEY] == 700
    assert task.agent_text() == "Which environment?"
    assert len(llm.calls) == 1  # the model was not asked again
    assert tools.calls == []  # nothing ran, the ask included
    assert "ask__person" in [t["function"]["name"] for t in llm.tools_seen[0]]


async def test_litellm_calls_beside_it_in_the_same_step_do_not_run(tmp_path):
    tools = AskAndFiles([READ_SPEC])
    read = ToolCall(id="r", name="files__read", arguments={"path": "/x"})
    llm = ScriptedLLM(tool_turn(read, ASK_CALL(), read))
    task = await _agent(tmp_path, llm, tools).handle_task(Task.from_text("go"))
    assert task.state is TaskState.INPUT_REQUIRED
    assert tools.calls == []


async def test_litellm_a_blank_question_is_a_traced_error_and_its_siblings_run(tmp_path):
    tools = AskAndFiles([READ_SPEC])
    read = ToolCall(id="r", name="files__read", arguments={"path": "/x"})
    llm = ScriptedLLM(
        tool_turn(read, ToolCall(id="a", name="ask__person", arguments={"question": "  "})),
        "I decided myself",
    )
    agent = _agent(tmp_path, llm, tools)
    events: list[dict] = []
    agent.on_event = events.append
    task = await agent.handle_task(Task.from_text("go"))
    assert task.state is TaskState.COMPLETED
    assert task.agent_text() == "I decided myself"
    assert tools.calls == [("files.read", {"path": "/x"})]  # the sibling ran; the ask did not
    told = [m["content"] for m in llm.calls[1] if m["role"] == "tool"]
    assert any("needs a question" in t for t in told)
    traced = [(e["type"], e.get("outcome")) for e in events if e.get("name") == ASK_TOOL]
    assert traced == [("tool_call", None), ("tool_result", "error")]


async def test_litellm_a_missing_or_non_text_question_is_refused_too(tmp_path):
    for arguments in ({}, {"question": 7}, {"question": None}):
        llm = ScriptedLLM(
            tool_turn(ToolCall(id="a", name="ask__person", arguments=arguments)), "ok"
        )
        task = await _agent(tmp_path, llm).handle_task(Task.from_text("go"))
        assert task.state is TaskState.COMPLETED


async def test_litellm_a_turn_that_does_not_call_it_ends_completed(tmp_path):
    task = await _agent(tmp_path, ScriptedLLM("all done")).handle_task(Task.from_text("go"))
    assert task.state is TaskState.COMPLETED
    assert task.reason_code is None


async def test_litellm_the_bundle_must_allowlist_it(tmp_path):
    llm = ScriptedLLM(tool_turn(ASK_CALL()), "answered myself")
    agent = make_agent(tmp_path, allow=["files.read"], llm=llm, tools=AskAndFiles([READ_SPEC]))
    task = await agent.handle_task(Task.from_text("go"))
    assert task.state is TaskState.COMPLETED  # an unlisted ask.person is an unknown tool
    assert "ask__person" not in [t["function"]["name"] for t in llm.tools_seen[0]]


# -- the claude-code engine ------------------------------------------------------

sdk = pytest.importorskip("claude_agent_sdk", reason="the claude-code extra is not installed")

from daedalus.bundle import ClaudeCodeSpec  # noqa: E402
from daedalus.engines.claude_code import ClaudeCodeEngine  # noqa: E402
from tests.test_engine_claude_code import _fake_query, _result, _turn  # noqa: E402


def _assistant(*blocks):
    return sdk.AssistantMessage(content=list(blocks), model="m")


def _use(name, **arguments):
    return sdk.ToolUseBlock(id=f"id-{name}", name=name, input=arguments)


ASK_SPECS = (READ_SPEC, *[
    {"name": ASK_TOOL, "description": "ask", "parameters": {"type": "object"}}
])


async def test_claude_code_offers_it_as_an_in_process_mcp_tool_pre_approved(tmp_path):
    engine = ClaudeCodeEngine(ClaudeCodeSpec())
    o = engine.options(_turn(tmp_path, tools=ASK_SPECS), sdk, "persona")
    assert "mcp__daedalus__ask__person" in o.allowed_tools
    assert "daedalus" in o.mcp_servers


async def test_claude_code_a_turn_that_calls_it_ends_input_required_with_code_700(tmp_path):
    events, calls = [], []
    seen_after = []

    async def query(*, prompt, options):
        yield _assistant(_use("mcp__daedalus__ask__person", question="Which environment?"))
        seen_after.append("read past the ask")  # must never run: the loop stops at the ask
        yield _result(result="should not be the reply")

    turn = _turn(tmp_path, tools=ASK_SPECS, events=events, calls=calls)
    task = await ClaudeCodeEngine(ClaudeCodeSpec(), query=query).run(turn)
    assert task.state is TaskState.INPUT_REQUIRED
    assert task.reason_code is ReasonCode.HUMAN_INPUT_REQUIRED
    assert task.agent_text() == "Which environment?"
    assert seen_after == [] and calls == []
    assert ("input_required", {"question": "Which environment?"}) in events


async def test_claude_code_the_stream_is_closed_when_the_turn_ends(tmp_path):
    closed = []

    async def query(*, prompt, options):
        try:
            yield _assistant(_use("mcp__daedalus__ask__person", question="Q?"))
            yield _result()
        finally:
            closed.append(True)

    task = await ClaudeCodeEngine(ClaudeCodeSpec(), query=query).run(
        _turn(tmp_path, tools=ASK_SPECS)
    )
    assert task.state is TaskState.INPUT_REQUIRED and closed == [True]


async def test_claude_code_nothing_else_starts_once_the_ask_is_seen(tmp_path):
    """The SDK may run the ask's sibling calls while the loop is stopping: our tools
    refuse, and Claude Code's own are denied, from the moment the ask is seen."""
    calls, held = [], {}

    async def query(*, prompt, options):
        held["options"] = options
        yield _assistant(
            _use("mcp__daedalus__files__read", path="/x"),
            _use("mcp__daedalus__ask__person", question="Q?"),
        )
        yield _result()

    turn = _turn(tmp_path, tools=ASK_SPECS, calls=calls)
    task = await ClaudeCodeEngine(ClaudeCodeSpec(), query=query).run(turn)
    assert task.state is TaskState.INPUT_REQUIRED
    denied = await held["options"].can_use_tool("Bash", {"command": "ls"}, None)
    assert isinstance(denied, sdk.PermissionResultDeny) and denied.interrupt is True
    assert calls == []  # (the handlers' own refusal is the next test)


async def test_claude_code_sibling_calls_in_the_ask_message_and_after_it_are_not_run_by_our_loop(
    tmp_path,
):
    """What can be shown offline: our loop runs no tool call for the asking message's
    siblings (before or after the ask) and reads nothing the stream yields afterwards,
    so a later message carrying another call never reaches our events or tool path.
    Whether the real SDK or Claude Code runs the siblings itself first is not shown here."""
    events, calls = [], []
    read_after = []

    async def query(*, prompt, options):
        yield _assistant(
            _use("mcp__daedalus__files__read", path="/before"),
            _use("mcp__daedalus__ask__person", question="Q?"),
            _use("mcp__daedalus__files__read", path="/after"),
        )
        read_after.append(True)
        yield _assistant(_use("mcp__daedalus__files__read", path="/later"))
        yield _result(result="should not be the reply")

    turn = _turn(tmp_path, tools=ASK_SPECS, events=events, calls=calls)
    task = await ClaudeCodeEngine(ClaudeCodeSpec(), query=query).run(turn)
    assert task.state is TaskState.INPUT_REQUIRED and task.agent_text() == "Q?"
    assert calls == [] and read_after == []
    names = [(n, a.get("name") or a.get("path")) for n, a in events if n == "tool_call"]
    assert names == [("tool_call", ASK_TOOL)]  # only the ask is traced; no read of any path


async def test_claude_code_a_blank_question_does_not_end_the_turn(tmp_path):
    async def query(*, prompt, options):
        yield _assistant(_use("mcp__daedalus__ask__person", question=" "))
        yield _result(result="decided myself")

    task = await ClaudeCodeEngine(ClaudeCodeSpec(), query=query).run(
        _turn(tmp_path, tools=ASK_SPECS)
    )
    assert task.state is TaskState.COMPLETED and task.agent_text() == "decided myself"


async def test_claude_code_a_blank_question_is_a_traced_error_that_passes_no_gate(tmp_path):
    """The same as the litellm engine: tool_call then tool_result (error), call_tool never
    reached, and a sibling call is an ordinary call (the loop does not hold it back)."""
    events, calls = [], []
    turn = _turn(tmp_path, tools=ASK_SPECS, events=events, calls=calls)
    tools, _ = ClaudeCodeEngine(ClaudeCodeSpec())._our_tools(turn, sdk)
    by_name = {t.name: t for t in tools}
    for arguments in ({"question": " "}, {}, {"question": 7}):
        events.clear()
        out = await by_name["ask__person"].handler(arguments)
        assert "needs a question" in out["content"][0]["text"]
        assert [(n, f.get("outcome")) for n, f in events] == [
            ("tool_call", None), ("tool_result", "error")
        ]
        assert all(f["name"] == ASK_TOOL for _, f in events)
    assert calls == []
    await by_name["files__read"].handler({"path": "/x"})
    assert calls == [("files.read", {"path": "/x"})]


async def test_claude_code_a_turn_that_does_not_call_it_ends_completed(tmp_path):
    task = await ClaudeCodeEngine(ClaudeCodeSpec(), query=_fake_query(_result(result="done"))).run(
        _turn(tmp_path, tools=ASK_SPECS)
    )
    assert task.state is TaskState.COMPLETED and task.reason_code is None


async def test_claude_code_a_bundle_that_does_not_offer_it_ignores_a_call_to_it(tmp_path):
    async def query(*, prompt, options):
        yield _assistant(_use("mcp__daedalus__ask__person", question="Q?"))
        yield _result(result="done")

    task = await ClaudeCodeEngine(ClaudeCodeSpec(), query=query).run(_turn(tmp_path))
    assert task.state is TaskState.COMPLETED


async def test_claude_code_the_handler_the_sdk_runs_says_the_turn_is_ending(tmp_path):
    """Run an ask handler directly, as the SDK would if it got there first."""
    turn = _turn(tmp_path, tools=ASK_SPECS)
    engine = ClaudeCodeEngine(ClaudeCodeSpec())
    from daedalus.engines.claude_code import _Ending

    ending = _Ending()
    tools, _ = engine._our_tools(turn, sdk, ending)
    by_name = {t.name: t for t in tools}
    ask = by_name["ask__person"]
    blank = await ask.handler({"question": ""})
    assert "needs a question" in blank["content"][0]["text"]
    ending.question = "Q?"
    read = await by_name["files__read"].handler({"path": "/x"})
    assert "turn is ending" in read["content"][0]["text"]


# -- the person's answer, on Slack ----------------------------------------------


async def _slack_agent(tmp_path, llm, tools=None):
    return _agent(tmp_path, llm, tools, approver=DenyAll())


async def test_slack_the_question_goes_in_thread_and_the_answer_resumes_with_history(tmp_path):
    llm = ScriptedLLM(tool_turn(ASK_CALL("Prod or staging?")), "Deploying to staging.")
    agent = await _slack_agent(tmp_path, llm)
    transport, api, _ = make(route="slack:C0ESCALATE")

    await transport.handle_event(event("deploy it", ts="10.0"), agent)
    assert api.updates[-1][2] == "Prod or staging?" and api.updates[-1][3] == "10.0"
    assert ("10.0", "white_check_mark") in api.reacts  # a question is not a failure
    escalations = [p for p in api.posts if p[0] == "C0ESCALATE"]
    assert len(escalations) == 1 and "Prod or staging?" in escalations[0][1]
    task = transport._threads[(CH, "10.0")]
    assert task.state is TaskState.INPUT_REQUIRED
    assert task.reason_code is ReasonCode.HUMAN_INPUT_REQUIRED

    await transport.handle_event(event("staging", ts="11.0", thread="10.0"), agent)
    assert api.updates[-1][2] == "Deploying to staging."
    task = transport._threads[(CH, "10.0")]
    assert task.state is TaskState.COMPLETED
    assert task.reason_code is None  # 700 belonged to the last turn
    assert [m.text for m in task.history] == [
        "deploy it", "Prod or staging?", "staging", "Deploying to staging.",
    ]
    # the model saw the whole thread on the resumed turn
    seen = [m["content"] for m in llm.calls[1] if m["role"] in ("user", "assistant")]
    assert any("Prod or staging?" in str(c) for c in seen)
    assert any("staging" in str(c) for c in seen)
    assert len([p for p in api.posts if p[0] == "C0ESCALATE"]) == 1  # not again


async def test_slack_the_tool_itself_posts_nothing(tmp_path):
    llm = ScriptedLLM(tool_turn(ASK_CALL("Q?")))
    agent = await _slack_agent(tmp_path, llm)
    transport, api, _ = make()  # no escalation route
    await transport.handle_event(event("go", ts="20.0"), agent)
    # the placeholder, and the reply that rode its update: nothing else anywhere
    assert [p[1] for p in api.posts if p[0] == CH] == [api.posts[0][1]]
    assert len(api.updates) == 1


# -- the answer gets back in, whatever the wake mode (#312) -----------------------

SELF = "USELF"


def _channel_transport(wake):
    transport, api, _ = make()
    transport.wake = wake
    transport.user_id = SELF
    return transport, api


def _said(text, ts, thread=None, user="U1", mention=False):
    """A person's message in a channel; an @-mention arrives as Slack sends it to
    the mentioned app, as an `app_mention`."""
    extra = {"type": "app_mention"} if mention else {}
    words = f"<@{SELF}> {text}" if mention else text
    return event(words, ts=ts, thread=thread, user=user, channel_type="channel", **extra)


async def test_slack_mention_mode_the_asked_persons_reply_needs_no_mention(tmp_path):
    llm = ScriptedLLM(tool_turn(ASK_CALL("Prod or staging?")), "Deploying to staging.")
    agent = await _slack_agent(tmp_path, llm)
    transport, api = _channel_transport("mention")

    await transport.handle_event(_said("deploy it", "30.0", mention=True), agent)
    assert transport._threads[(CH, "30.0")].state is TaskState.INPUT_REQUIRED
    # someone else's reply is not the answer, and is dropped as before
    await transport.handle_event(_said("prod!", "30.5", thread="30.0", user="U2"), agent)
    assert len(llm.calls) == 1
    await transport.handle_event(_said("staging", "31.0", thread="30.0"), agent)
    assert len(llm.calls) == 2
    assert api.updates[-1][2] == "Deploying to staging."
    assert transport._threads[(CH, "30.0")].state is TaskState.COMPLETED
    # answered: the next unmentioned reply is dropped again
    await transport.handle_event(_said("thanks", "32.0", thread="30.0"), agent)
    assert len(llm.calls) == 2


@pytest.mark.parametrize("wake", ["mention", "thread"])
async def test_slack_asked_part_way_down_someone_elses_thread_the_answer_gets_in(
    tmp_path, wake
):
    llm = ScriptedLLM(tool_turn(ASK_CALL("Which service?")), "Restarting api.")
    agent = await _slack_agent(tmp_path, llm)
    transport, api = _channel_transport(wake)

    await transport.handle_event(_said("is prod down?", "40.0", user="U2"), agent)
    assert llm.calls == []  # not ours: no mention, nobody asked us
    await transport.handle_event(
        _said("restart it", "41.0", thread="40.0", mention=True), agent
    )
    assert len(llm.calls) == 1
    assert (CH, "40.0") not in transport._owned  # a mid-thread ask follows nothing
    await transport.handle_event(_said("chatter", "41.5", thread="40.0", user="U2"), agent)
    assert len(llm.calls) == 1
    await transport.handle_event(_said("the api", "42.0", thread="40.0"), agent)
    assert len(llm.calls) == 2
    assert api.updates[-1][2] == "Restarting api."
    await transport.handle_event(_said("ok", "43.0", thread="40.0"), agent)
    assert len(llm.calls) == 2


async def test_litellm_calls_skipped_beside_the_ask_are_named_in_the_trace(tmp_path):
    tools = AskAndFiles([READ_SPEC])
    read = ToolCall(id="r", name="files__read", arguments={"path": "/x"})
    llm = ScriptedLLM(tool_turn(read, ASK_CALL()))
    seen = []
    agent = _agent(tmp_path, llm, tools, on_event=seen.append)
    await agent.handle_task(Task.from_text("go"))
    skipped = [e for e in seen if e.get("type") == "ask_skipped_calls"]
    assert [e["names"] for e in skipped] == [["files.read"]]


async def test_the_tool_tells_the_model_to_call_it_alone():
    [spec] = await AskToolProvider().tools()
    assert "does not run" in spec["description"]


# -- the journal, and the a2a continuation --------------------------------------


async def test_the_question_is_journaled_so_the_answer_finds_it_after_a_restart(tmp_path):
    llm = ScriptedLLM(tool_turn(ASK_CALL("Prod or staging?")))
    agent = _agent(tmp_path, llm, memory=FakeMemory(tmp_path / "techne.db"))
    task = await agent.handle_task(Task.from_text("deploy"))
    assert task.state is TaskState.INPUT_REQUIRED
    [row] = recent(tmp_path / "journal.db")
    assert [m["text"] for m in row["history"]] == ["deploy", "Prod or staging?"]


def test_resuming_a_task_drops_the_last_turns_reason_and_keeps_the_rest():
    task = Task.from_text("q")
    task.reply("Which?", state=TaskState.INPUT_REQUIRED, reason=ReasonCode.HUMAN_INPUT_REQUIRED)
    task.metadata["keep"] = 1
    task.resume_with(Message(role="user", text="this one"))
    assert task.state is TaskState.SUBMITTED and task.reason_code is None
    assert REASON_KEY not in task.metadata and CABAL_REASON_KEY not in task.metadata
    assert task.metadata["keep"] == 1
    assert [m.text for m in task.history] == ["q", "Which?", "this one"]


async def test_a2a_an_answer_to_the_question_continues_the_same_task(tmp_path):
    """The cabal round trip against the a2a transport, with a real agent: dispatch,
    input-required with 700 and the question, an answer on the same taskId, and the
    task runs again with its history (what `cbl task --answer` sends)."""
    from starlette.testclient import TestClient

    from daedalus.transports.a2a import build_a2a_app
    from tests.test_transport_a2a import send_text

    llm = ScriptedLLM(tool_turn(ASK_CALL("Prod or staging?")), "Done: staging.")
    client = TestClient(build_a2a_app(_agent(tmp_path, llm)))

    first = send_text(client, "deploy")["result"]
    assert first["status"]["state"] == "input-required"
    assert first["status"]["message"]["parts"][0]["text"] == "Prod or staging?"
    assert first["metadata"]["cabal_reason_code"] == 700
    second = send_text(client, "staging", taskId=first["id"])["result"]
    assert second["id"] == first["id"]
    assert second["status"]["state"] == "completed"
    assert "cabal_reason_code" not in second["metadata"]
    assert [m["parts"][0]["text"] for m in second["history"]] == [
        "deploy", "Prod or staging?", "staging", "Done: staging.",
    ]


async def test_cli_the_next_line_continues_the_question_and_drops_its_reason(monkeypatch):
    """The CLI prompt continues a task through Task.resume_with, as Slack and a2a do: the
    answer follows the question in the history and the question's 700 is not carried."""
    from daedalus.transports import cli as cli_mod

    lines = iter(["deploy", "prod", None])

    async def to_thread(fn, *args):
        return next(lines)

    monkeypatch.setattr(cli_mod.asyncio, "to_thread", to_thread)
    seen = []

    class Handler:
        async def handle_task(self, task):
            seen.append((task.state, task.reason_code, [m.text for m in task.history]))
            if len(seen) == 1:
                return task.reply(
                    "Which?", state=TaskState.INPUT_REQUIRED,
                    reason=ReasonCode.HUMAN_INPUT_REQUIRED,
                )
            return task.reply("ok")

    await cli_mod.CliTransport().serve(Handler())
    assert seen == [
        (TaskState.SUBMITTED, None, ["deploy"]),
        (TaskState.SUBMITTED, None, ["deploy", "Which?", "prod"]),
    ]

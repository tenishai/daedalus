"""The pi engine: the command line it builds, the hold on every tool call, and how a run
becomes a task. No real pi: tests/fixtures/fake_pi.py speaks pi's RPC protocol, and the
engine runs it as a real child process."""

import asyncio
import importlib.metadata
import json
import os
import stat
import sys
from pathlib import Path

import pytest

from daedalus.agent import Agent
from daedalus.bundle import Bundle, BundleError, PiSpec
from daedalus.engines import EngineTurn
from daedalus.engines.pi import _BASE_ENV, PiEngine, gate_path
from daedalus.llm import SPEND_LIMIT_REPLY
from daedalus.protocols import NoBudget, NoCheckpoints
from daedalus.task import ReasonCode, Task, TaskState
from tests.test_agent_tools import READ_SPEC, make_agent

FAKE = Path(__file__).parent / "fixtures" / "fake_pi.py"
ASK_SPEC = {"name": "ask.person", "description": "ask", "parameters": {}}


def _bridge_available() -> bool:
    try:
        import uvicorn  # noqa: F401
        from mcp.server.lowlevel import Server  # noqa: F401
    except ImportError:
        return False
    return int(importlib.metadata.version("mcp").split(".")[0]) >= 2


needs_bridge = pytest.mark.skipif(
    not _bridge_available(), reason="the bridge needs mcp>=2.2 and uvicorn (the pi extra)"
)


def _fake_pi(tmp_path: Path, script: list, monkeypatch) -> Path:
    """An executable `pi` that runs the stand-in with this script; its log path."""
    binary = tmp_path / "pi"
    binary.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "fake-pi.jsonl"
    monkeypatch.setenv("FAKE_PI_SCRIPT", json.dumps(script))
    monkeypatch.setenv("FAKE_PI_LOG", str(log))
    return binary


def _log(tmp_path: Path) -> list[dict]:
    path = tmp_path / "fake-pi.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _turn(tmp_path, *, tools=(), approve: object = "unset", events=None, calls=None,
          withheld=None, max_steps_extra=""):
    bundle = tmp_path / "bundle"
    bundle.mkdir(exist_ok=True)
    agent = make_agent(bundle, allow=["files.read", "ask.person"], tools_extra=max_steps_extra)

    async def call_tool(name, arguments):
        if calls is not None:
            calls.append((name, arguments))
        return f"called {name}"

    async def allow_all(name, arguments):
        return None

    return EngineTurn(
        task=Task.from_text("go"),
        messages=[{"role": "system", "content": "persona"}, {"role": "user", "content": "go"}],
        tools=list(tools),
        call_tool=call_tool,
        emit=(lambda kind, **f: events.append((kind, f))) if events is not None
        else (lambda *a, **k: None),
        budget=NoBudget(),
        checkpoints=NoCheckpoints(),
        spec=agent.bundle.spec,
        approve=allow_all if approve == "unset" else approve,
        withheld=withheld,
    )


def _engine(binary: Path, **spec) -> PiEngine:
    # The stand-in reads its script and log path from the environment, which pi gets
    # only by name (engine.pi.env).
    spec["env"] = ["FAKE_PI_SCRIPT", "FAKE_PI_LOG", *spec.get("env", [])]
    return PiEngine(PiSpec(binary=str(binary), **spec), model="gateway-model")


# -- the command line ------------------------------------------------------------


def test_the_command_keeps_the_working_folder_out_and_loads_only_the_gate(tmp_path):
    engine = PiEngine(PiSpec(provider="gateway", builtin_tools=["read", "bash"]), model="m")
    cmd = engine.command(_turn(tmp_path), prompt_file="/p", builtins=["read", "bash"],
                         server=None)
    assert cmd[:3] == ["pi", "--mode", "rpc"]
    for flag in ("--no-session", "--no-extensions", "--no-skills", "--no-prompt-templates",
                 "--no-context-files", "--no-approve", "--no-mcp"):
        assert flag in cmd
    assert cmd[cmd.index("-e") + 1] == str(gate_path())
    assert cmd[cmd.index("--system-prompt") + 1] == "/p"
    assert cmd[cmd.index("--tools") + 1] == "read,bash"
    assert cmd[cmd.index("--provider") + 1] == "gateway"
    assert cmd[cmd.index("--model") + 1] == "m"


def test_no_tools_at_all_means_no_tools(tmp_path):
    cmd = PiEngine(PiSpec()).command(_turn(tmp_path), prompt_file="/p", builtins=[], server=None)
    assert "--no-tools" in cmd and "--tools" not in cmd and "--model" not in cmd


def test_with_our_tools_only_our_server_and_the_builtins_are_kept(tmp_path):
    cmd = PiEngine(PiSpec()).command(_turn(tmp_path), prompt_file="/p", builtins=["read"],
                                     server="daedalus-ab12")
    assert "builtin:mcp" in cmd and "--no-mcp" not in cmd
    assert cmd[cmd.index("--tools") + 1] == "read,mcp__daedalus_ab12__*"
    assert cmd[cmd.index("--exclude-tools") + 1] == "mcp__daedalus_ab12__approve"


def test_the_gate_ships_in_the_package():
    text = gate_path().read_text()
    assert 'TITLE = "daedalus-approve"' in text
    assert 'answer === "allow"' in text  # only the exact answer lets a call run


# -- the hold on every call --------------------------------------------------------


async def test_an_approved_builtin_runs_and_the_reply_comes_back(tmp_path, monkeypatch):
    binary = _fake_pi(tmp_path, [{"call": "bash", "input": {"command": "ls"}},
                                 {"say": "all done"}], monkeypatch)
    asked, events = [], []

    async def approve(name, arguments):
        asked.append((name, arguments))
        return None

    task = await _engine(binary, builtin_tools=["bash"]).run(
        _turn(tmp_path, approve=approve, events=events))
    assert task.state is TaskState.COMPLETED
    assert task.agent_text() == "all done"
    assert asked == [("pi.bash", {"command": "ls"})]
    assert {"ran": "bash", "input": {"command": "ls"}} in _log(tmp_path)
    kinds = [k for k, _ in events]
    assert kinds[0] == "engine_started" and "tool_call" in kinds and "tool_result" in kinds
    finished = dict(events)["engine_finished"]
    assert finished["models"] == ["fake-model"] and finished["total_cost_usd"] == 0.25
    assert finished["input_tokens"] == 10 and finished["cache_read_input_tokens"] == 1


async def test_a_denied_builtin_never_runs_and_the_model_gets_the_reason(tmp_path, monkeypatch):
    binary = _fake_pi(tmp_path, [{"call": "bash", "input": {"command": "rm -rf /"}},
                                 {"say": "I was refused"}], monkeypatch)
    events = []

    async def approve(name, arguments):
        return "blocked: pi.bash requires approval and it was denied"

    task = await _engine(binary, builtin_tools=["bash"]).run(
        _turn(tmp_path, approve=approve, events=events))
    log = _log(tmp_path)
    assert not any("ran" in r for r in log)
    assert {"result": "bash", "text": "blocked: pi.bash requires approval and it was denied",
            "isError": True} in log
    assert ("permission_denied", {"name": "pi.bash"}) in events
    assert task.state is TaskState.COMPLETED  # on_denied: continue


async def test_nobody_to_approve_means_every_builtin_is_denied(tmp_path, monkeypatch):
    binary = _fake_pi(tmp_path, [{"call": "read", "input": {"path": "/etc/passwd"}},
                                 {"say": "ok"}], monkeypatch)
    await _engine(binary, builtin_tools=["read"]).run(_turn(tmp_path, approve=None))
    log = _log(tmp_path)
    assert not any("ran" in r for r in log)
    assert {"result": "read", "text": "pi.read: nobody can approve it in this run",
            "isError": True} in log


async def test_on_denied_stop_ends_the_run(tmp_path, monkeypatch):
    binary = _fake_pi(tmp_path, [{"call": "bash", "input": {}}, {"say": "should not get here"}],
                      monkeypatch)

    async def approve(name, arguments):
        return "blocked: no"

    task = await _engine(binary, builtin_tools=["bash"], on_denied="stop").run(
        _turn(tmp_path, approve=approve))
    assert task.state is TaskState.FAILED
    assert task.reason_code is ReasonCode.POLICY_VIOLATION
    assert task.agent_text() == "blocked: no"
    assert {"abort": True} in _log(tmp_path)


async def test_an_unanswered_hold_ends_with_the_deadline_and_pi_is_stopped(tmp_path, monkeypatch):
    binary = _fake_pi(tmp_path, [{"call": "bash", "input": {}}, {"say": "x"}], monkeypatch)
    never = asyncio.Event()

    async def approve(name, arguments):
        await never.wait()  # the approver never answers

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(3):  # the Agent's task deadline, as in Agent._loop
            await _engine(binary, builtin_tools=["bash"]).run(_turn(tmp_path, approve=approve))
    log = _log(tmp_path)
    assert not any("ran" in r for r in log)
    with pytest.raises(ProcessLookupError):  # pi was stopped, not left running
        os.kill(log[0]["pid"], 0)


async def test_a_withheld_builtin_is_not_offered_and_the_prompt_says_why(tmp_path, monkeypatch):
    binary = _fake_pi(tmp_path, [{"say": "ok"}], monkeypatch)
    events = []
    await _engine(binary, builtin_tools=["read", "bash"]).run(
        _turn(tmp_path, events=events, withheld=lambda name: name == "pi.bash"))
    argv = _log(tmp_path)[0]["argv"]
    assert argv[argv.index("--tools") + 1] == "read"
    assert ("tools_withheld", {"names": ["pi.bash"]}) in events
    prompt = Path(argv[argv.index("--system-prompt") + 1])
    assert not prompt.exists()  # written for the run, removed after it


async def test_the_child_environment(tmp_path, monkeypatch):
    binary = _fake_pi(tmp_path, [{"say": "ok"}], monkeypatch)
    await _engine(binary, agent_dir=str(tmp_path / "agent")).run(_turn(tmp_path))
    start = _log(tmp_path)[0]
    assert start["offline"] == "1" and start["child"] == "1"
    assert start["agent_dir"] == str(tmp_path / "agent")
    assert start["has_token"] is False  # no tools, no bridge
    assert {"prompt": "go"} in _log(tmp_path)


async def test_pi_gets_only_the_basics_and_the_names_the_bundle_lists(tmp_path, monkeypatch):
    binary = _fake_pi(tmp_path, [{"say": "ok"}], monkeypatch)
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-daedalus-own")
    monkeypatch.setenv("LITELLM_API_KEY", "sk-daedalus-own")
    monkeypatch.setenv("GATEWAY_KEY", "sk-for-pi")
    monkeypatch.setenv("HTTPS_PROXY", "http://egress:4750")
    task = await _engine(binary, env=["GATEWAY_KEY"]).run(_turn(tmp_path))
    assert task.state is TaskState.COMPLETED
    seen = set(_log(tmp_path)[0]["env"])
    assert "SLACK_BOT_TOKEN" not in seen and "LITELLM_API_KEY" not in seen
    assert {"GATEWAY_KEY", "HTTPS_PROXY", "PATH", "HOME"} <= seen


def test_the_environment_is_built_from_names_not_copied():
    engine = PiEngine(PiSpec(env=["GATEWAY_KEY", "NOT_SET_HERE"], agent_dir="~/pi-agent"),
                      model="m")
    env = engine.environment()
    expected = {n for n in (*_BASE_ENV, "GATEWAY_KEY") if n in os.environ}
    assert set(env) == expected | {"DAEDALUS_ENGINE_CHILD", "PI_OFFLINE", "PI_CODING_AGENT_DIR"}
    assert env["PI_CODING_AGENT_DIR"] == os.path.expanduser("~/pi-agent")


def test_the_engine_own_variables_win_over_a_listed_name(monkeypatch):
    monkeypatch.setenv("PI_OFFLINE", "0")
    env = PiEngine(PiSpec(env=["PI_OFFLINE"]), model="m").environment()
    assert env["PI_OFFLINE"] == "1"


@pytest.mark.parametrize("bad", ["", "A=B", "GH_*", "has space", "1ST"])
def test_engine_pi_env_takes_only_variable_names(bad):
    with pytest.raises(ValueError, match="variable names"):
        PiSpec(env=[bad])


async def test_pi_gets_the_system_prompt_whole_and_no_prefix_hash_is_reported(
    tmp_path, monkeypatch
):
    """The prompt cache is pi's: it builds its own requests. So this engine cuts
    nothing at EngineTurn.stable_chars and places no marker, and since daedalus never
    sees what pi sends, it reports no opening for it."""
    binary = _fake_pi(tmp_path, [{"say": "ok"}], monkeypatch)
    engine = _engine(binary)
    handed, events = [], []
    command = engine.command

    def reading(turn, *, prompt_file, **kwargs):
        handed.append(Path(prompt_file).read_text())
        return command(turn, prompt_file=prompt_file, **kwargs)

    monkeypatch.setattr(engine, "command", reading)
    turn = _turn(tmp_path, events=events)
    turn.messages[0]["content"] = "the stable block. what changes."
    turn.stable_chars = len("the stable block.")

    await engine.run(turn)

    assert handed == ["the stable block. what changes."]
    assert turn.messages[0]["content"] == "the stable block. what changes."
    assert "usage" not in [kind for kind, _ in events]
    finished = dict(events)["engine_finished"]
    assert finished["input_tokens"] == 10  # pi's own counts are still reported
    assert not {"prefix_hash", "tools_chars", "stable_chars", "volatile_chars"} & set(finished)


async def test_max_steps_aborts_the_run(tmp_path, monkeypatch):
    binary = _fake_pi(tmp_path, [{"call": "bash"}, {"call": "bash"}, {"call": "bash"},
                                 {"say": "x"}], monkeypatch)
    turn = _turn(tmp_path, max_steps_extra="  max_steps: 2\n")
    task = await _engine(binary, builtin_tools=["bash"]).run(turn)
    assert task.state is TaskState.FAILED and "2 turns" in task.agent_text()


async def test_a_spend_refusal_is_reported_as_one(tmp_path, monkeypatch):
    binary = _fake_pi(tmp_path, [{"error": "Budget has been exceeded! Current cost: 10.1"}],
                      monkeypatch)
    task = await _engine(binary).run(_turn(tmp_path))
    assert task.state is TaskState.FAILED
    assert task.reason_code is ReasonCode.BUDGET_EXHAUSTED
    assert task.agent_text() == SPEND_LIMIT_REPLY


async def test_a_model_error_fails_the_task(tmp_path, monkeypatch):
    binary = _fake_pi(tmp_path, [{"error": "401 no such key"}], monkeypatch)
    task = await _engine(binary).run(_turn(tmp_path))
    assert task.state is TaskState.FAILED and task.reason_code is ReasonCode.ESCALATION
    assert task.agent_text() == "401 no such key"


async def test_a_missing_binary_says_how_to_install_pi(tmp_path):
    task = await _engine(tmp_path / "no-such-pi").run(_turn(tmp_path))
    assert task.state is TaskState.FAILED
    assert "@earendil-works/pi-coding-agent" in task.agent_text()


# -- the agent's own tools, over the bridge -------------------------------------------


def _naming_ours(engine: PiEngine) -> PiEngine:
    """The stand-in can't know the bridge's per-run server name: put it into the script's
    OURS__ placeholders once the engine has chosen it."""
    real_drive = engine._drive

    async def drive(turn, cmd, env, prompt, canonical, server, **kw):
        own = "mcp__" + server.replace("-", "_") + "__"
        env = {**env, "FAKE_PI_SCRIPT": env["FAKE_PI_SCRIPT"].replace("OURS__", own)}
        return await real_drive(turn, cmd, env, prompt, canonical, server, **kw)

    engine._drive = drive
    return engine


@needs_bridge
async def test_our_tool_is_allowed_at_the_hold_and_gated_by_call_tool(tmp_path, monkeypatch):
    binary = _fake_pi(tmp_path, [{"call": "OURS__files__read", "input": {"path": "/x"}},
                                 {"say": "read it"}], monkeypatch)
    calls, asked = [], []

    async def approve(name, arguments):
        asked.append(name)
        return None

    engine = _naming_ours(_engine(binary))
    task = await engine.run(_turn(tmp_path, tools=(READ_SPEC,), approve=approve, calls=calls))
    assert task.agent_text() == "read it"
    assert calls == [("files.read", {"path": "/x"})]  # reached call_tool, canonical name
    assert asked == []  # ours never go to approve: call_tool gates them
    assert _log(tmp_path)[0]["has_token"] is True


@needs_bridge
async def test_a_tool_that_only_looks_like_ours_is_refused(tmp_path, monkeypatch):
    # Same length as a real per-run server name, so a prefix check alone would pass it.
    lookalike = "mcp__daedalus_0000000000000000__files__read"
    binary = _fake_pi(tmp_path, [{"call": lookalike}, {"say": "x"}], monkeypatch)
    asked = []

    async def approve(name, arguments):
        asked.append(name)
        return None  # a gate that allows everything must not be reached

    await _engine(binary).run(_turn(tmp_path, tools=(READ_SPEC,), approve=approve))
    assert asked == []
    assert not any("ran" in r for r in _log(tmp_path))


# -- the hold refuses what the engine didn't offer (review on PR 348) --------------


@pytest.mark.parametrize("tool", ["", "write", "mcp__other__thing"])
async def test_the_hold_refuses_anything_not_offered(tmp_path, monkeypatch, tool):
    binary = _fake_pi(tmp_path, [{"call": tool}, {"say": "x"}], monkeypatch)
    asked, events = [], []

    async def approve(name, arguments):
        asked.append(name)
        return None  # allow-all: the refusal must come from the engine, not a gate

    await _engine(binary, builtin_tools=["bash"]).run(
        _turn(tmp_path, approve=approve, events=events))
    log = _log(tmp_path)
    assert asked == []
    assert not any("ran" in r for r in log)
    label = f"pi.{tool}" if tool else "pi.<unreadable>"
    assert {"result": tool, "text": f"{label} was not offered to this agent",
            "isError": True} in log
    assert ("permission_denied", {"name": label}) in events


async def test_an_offered_gated_builtin_still_goes_to_the_gate(tmp_path, monkeypatch):
    binary = _fake_pi(tmp_path, [{"call": "bash"}, {"say": "x"}], monkeypatch)
    asked = []

    async def approve(name, arguments):
        asked.append(name)
        return "no"

    await _engine(binary, builtin_tools=["bash"]).run(_turn(tmp_path, approve=approve))
    assert asked == ["pi.bash"]
    assert not any("ran" in r for r in _log(tmp_path))


async def test_a_withheld_builtin_asked_for_anyway_is_refused(tmp_path, monkeypatch):
    binary = _fake_pi(tmp_path, [{"call": "bash"}, {"say": "x"}], monkeypatch)
    await _engine(binary, builtin_tools=["bash", "read"]).run(
        _turn(tmp_path, approve=None, withheld=lambda name: name == "pi.bash"))
    assert {"result": "bash", "text": "pi.bash was not offered to this agent",
            "isError": True} in _log(tmp_path)


@needs_bridge
async def test_ask_person_ends_the_turn_with_the_question(tmp_path, monkeypatch):
    binary = _fake_pi(tmp_path, [{"call": "OURS__ask__person", "input": {"question": "Which?"}},
                                 {"call": "bash"}, {"say": "x"}], monkeypatch)
    engine = _naming_ours(_engine(binary, builtin_tools=["bash"]))
    calls = []
    task = await engine.run(_turn(tmp_path, tools=(READ_SPEC, ASK_SPEC), calls=calls))
    assert task.state is TaskState.INPUT_REQUIRED
    assert task.reason_code is ReasonCode.HUMAN_INPUT_REQUIRED
    assert task.agent_text() == "Which?"
    assert calls == []  # ask.person reached no provider
    assert not any("ran" in r for r in _log(tmp_path))  # and nothing after it ran


# -- the Agent ----------------------------------------------------------------------


def _bundle(tmp_path, engine_yaml="", budget=""):
    (tmp_path / "agent.yaml").write_text(
        "name: x\nmodel:\n  id: gateway/m\n" + budget + "tools:\n  provider: none\n"
        "  allow: []\n" + engine_yaml
    )
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are x.")
    return Bundle.load(tmp_path)


def test_the_agent_builds_a_pi_engine_with_the_model_id(tmp_path):
    agent = Agent(_bundle(tmp_path), engine="pi")
    engine = agent._engine()
    assert isinstance(engine, PiEngine) and engine.model == "gateway/m"


def test_engine_pi_model_wins_over_model_id(tmp_path):
    agent = Agent(_bundle(tmp_path, "engine:\n  pi:\n    model: sonnet\n"), engine="pi")
    assert agent._engine().model == "sonnet"


def test_a_token_budget_is_refused_with_pi(tmp_path):
    with pytest.raises(BundleError, match="pi engine can't enforce"):
        Agent(_bundle(tmp_path, budget="  budget:\n    per_task_tokens: 100\n"), engine="pi")


def test_a_pi_cwd_that_is_not_a_directory_fails_the_load(tmp_path):
    with pytest.raises(BundleError, match="engine.pi.cwd"):
        Agent(_bundle(tmp_path, "engine:\n  pi:\n    cwd: /no/such/dir\n"), engine="pi")


# -- Prudence's round 1 on PR 348 ---------------------------------------------------


async def test_an_approver_that_raises_denies_the_call_instead_of_hanging(tmp_path, monkeypatch):
    binary = _fake_pi(tmp_path, [{"call": "bash", "input": {"command": "ls"}},
                                 {"say": "carried on"}], monkeypatch)
    events = []

    async def approve(name, arguments):
        raise RuntimeError("slack is down")

    task = await asyncio.wait_for(
        _engine(binary, builtin_tools=["bash"]).run(
            _turn(tmp_path, approve=approve, events=events)), 20)
    log = _log(tmp_path)
    assert not any("ran" in r for r in log)
    result = next(r for r in log if r.get("result") == "bash")
    assert result["isError"] and "approval failed (RuntimeError)" in result["text"]
    assert any(kind == "engine_error" and "slack is down" in f["error"] for kind, f in events)
    assert task.agent_text() == "carried on"


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    try:  # reparented and not yet reaped: a zombie has already ended
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] == "Z"
    except OSError:
        return False


async def test_children_of_a_pi_that_exited_are_stopped_with_its_group(tmp_path):
    pidfile = tmp_path / "helper.pid"
    binary = tmp_path / "pi"
    binary.write_text("#!/bin/sh\nsleep 300 </dev/null >/dev/null 2>&1 &\n"
                      f'echo $! > "{pidfile}"\nexit 3\n')
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    task = await _engine(binary).run(_turn(tmp_path))
    assert "exit 3" in task.agent_text()
    pid = int(pidfile.read_text())
    for _ in range(40):
        if _gone(pid):
            break
        await asyncio.sleep(0.05)
    else:
        os.kill(pid, 9)
        raise AssertionError("pi's child outlived the turn")

"""What the agent is doing, as numbers on /metrics: counted from the trace
stream and served by the a2a transport in the Prometheus text format."""

from pathlib import Path

import pytest

from daedalus.metrics import MAX_TOOLS, Metrics

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from daedalus.agent import Agent  # noqa: E402
from daedalus.bundle import Bundle  # noqa: E402
from daedalus.task import Task  # noqa: E402
from daedalus.transports.a2a import build_a2a_app  # noqa: E402
from tests.fakes import ScriptedLLM  # noqa: E402


class _Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _samples(text: str) -> dict[str, float]:
    out = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            name, _, value = line.rpartition(" ")
            out[name] = float(value)
    return out


def test_tool_calls_are_counted_by_outcome_and_timed_per_conversation():
    """Two conversations call the same tool at once: each result is paired with its
    own conversation's call, so the time is each call's own. A call a gate refused
    counts as blocked though no result follows it."""
    clock = _Clock()
    m = Metrics(clock=clock)
    m.observe({"type": "tool_call", "name": "github_get_file"}, "thread-a")
    clock.now += 1
    m.observe({"type": "tool_call", "name": "github_get_file"}, "thread-b")
    clock.now += 2
    m.observe({"type": "tool_result", "name": "github_get_file", "outcome": "ok"}, "thread-a")
    clock.now += 4
    m.observe({"type": "tool_result", "name": "github_get_file", "outcome": "error"}, "thread-b")
    m.observe({"type": "tool_call", "name": "claude.Bash"}, "thread-a")
    m.observe({"type": "permission_denied", "name": "claude.Bash"}, "thread-a")

    s = _samples(m.render())
    assert s['agent_tool_calls_total{tool="github_get_file",outcome="ok"}'] == 1
    assert s['agent_tool_calls_total{tool="github_get_file",outcome="error"}'] == 1
    assert s['agent_tool_calls_total{tool="claude.Bash",outcome="blocked"}'] == 1
    # 3 s for thread-a's call, 6 s for thread-b's
    assert s['agent_tool_call_duration_seconds_sum{tool="github_get_file"}'] == 9.0
    assert s['agent_tool_call_duration_seconds_count{tool="github_get_file"}'] == 2


def test_model_use_is_counted_once_whichever_way_the_engine_reports_it():
    """An engine that reports each model call is counted call by call, and its
    closing total is not added again. One that runs the whole loop itself reports
    only a total with its turns. A helper's question beside the task is a call of
    its own and adds no tokens to the task's."""
    m = Metrics()
    usage = {
        "type": "usage",
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_input_tokens": 40,
    }
    m.observe(usage, "a")
    m.observe(usage, "a")
    m.observe(
        {"type": "engine_finished", "turns": 2, "input_tokens": 200, "output_tokens": 40}, "a"
    )
    m.observe({"type": "usage", "kind": "router", "input_tokens": 999}, "a")
    m.observe(
        {
            "type": "engine_finished",
            "turns": 3,
            "input_tokens": 1000,
            "output_tokens": 10,
            "cache_creation_input_tokens": 7,
        },
        "b",
    )

    s = _samples(m.render())
    assert s['agent_model_calls_total{purpose="task"}'] == 5
    assert s['agent_model_calls_total{purpose="helper"}'] == 1
    assert s['agent_model_tokens_total{kind="input"}'] == 1200
    assert s['agent_model_tokens_total{kind="output"}'] == 50
    assert s['agent_model_tokens_total{kind="cache_read"}'] == 80
    assert s['agent_model_tokens_total{kind="cache_write"}'] == 7


def test_limits_schedules_and_tasks_have_their_series():
    m = Metrics()
    for event in (
        {"type": "loop_limit", "reason": "steps"},
        {"type": "truncated"},
        {"type": "task_timeout", "seconds": 900},
        {"type": "spend_limit_reached", "error": "over"},
        {"type": "clock_run", "name": "morning-digest", "seconds": 12.0},
        {"type": "clock_error", "name": "morning-digest", "error": "boom"},
        {"type": "clock_missed", "name": "morning-digest", "count": 3},
        {"type": "clock_run", "name": None},
    ):
        m.observe(event)
    m.task_finished("completed", 0.4)
    m.task_finished("completed", 45.0)
    m.task_finished("failed", 2000.0)
    m.running = lambda: 2
    m.next_due = lambda: {"morning-digest": 1800000000.0}

    s = _samples(m.render())
    assert s['agent_task_limits_total{reason="steps"}'] == 1
    assert s['agent_task_limits_total{reason="truncated"}'] == 1
    assert s['agent_task_limits_total{reason="timeout"}'] == 1
    assert s['agent_task_limits_total{reason="spend_limit"}'] == 1
    assert s['agent_schedule_runs_total{schedule="morning-digest",outcome="ok"}'] == 1
    assert s['agent_schedule_runs_total{schedule="morning-digest",outcome="failed"}'] == 1
    assert s['agent_schedule_runs_total{schedule="morning-digest",outcome="missed"}'] == 3
    assert s['agent_schedule_runs_total{schedule="follow-up",outcome="ok"}'] == 1
    assert s['agent_schedule_next_run_timestamp_seconds{schedule="morning-digest"}'] == 1800000000.0
    assert 'agent_schedule_last_run_timestamp_seconds{schedule="morning-digest"}' in s
    assert s['agent_tasks_total{outcome="completed"}'] == 2
    assert s['agent_tasks_total{outcome="failed"}'] == 1
    assert s["agent_tasks_running"] == 2
    # a histogram: each bucket holds everything at or under its edge
    assert s['agent_task_duration_seconds_bucket{le="1.0"}'] == 1
    assert s['agent_task_duration_seconds_bucket{le="60.0"}'] == 2
    assert s['agent_task_duration_seconds_bucket{le="+Inf"}'] == 3
    assert s["agent_task_duration_seconds_count"] == 3


def test_a_bad_event_or_a_failing_source_never_raises_and_tool_names_are_capped():
    m = Metrics()
    m.observe({"type": "tool_result", "name": object(), "outcome": ["not", "a", "string"]})
    m.observe({"type": "usage", "input_tokens": "many"})
    m.observe({})
    m.running = lambda: 1 / 0
    m.next_due = lambda: {"x": "soon"}  # not a number: the page is still served
    for n in range(MAX_TOOLS + 5):
        m.observe({"type": "tool_call", "name": f"tool-{n}"}, "c")
        m.observe({"type": "tool_result", "name": f"tool-{n}", "outcome": "ok"}, "c")
    m.next_due = None
    text = m.render()
    assert "agent_tasks_running" not in text
    tools = {
        line.split('tool="')[1].split('"')[0]
        for line in text.splitlines()
        if line.startswith("agent_tool_calls_total{")
    }
    assert "other" in tools and len(tools) <= MAX_TOOLS + 2


class _Echo:
    async def handle_task(self, task: Task) -> Task:
        return task.reply("ok")


def test_the_page_is_served_open_beside_healthz_and_only_when_there_are_metrics():
    m = Metrics()
    m.task_finished("completed", 1.0)
    client = TestClient(build_a2a_app(_Echo(), metrics=m))
    page = client.get("/metrics")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/plain")
    assert 'agent_tasks_total{outcome="completed"} 1' in page.text
    assert TestClient(build_a2a_app(_Echo())).get("/metrics").status_code == 404


def test_an_agents_own_task_reaches_its_page(tmp_path: Path):
    """End to end with a real Agent: a task it handles is counted with how it ended
    and its model call, and the page the a2a app serves is the agent's own."""
    (tmp_path / "agent.yaml").write_text("name: x\nmodel:\n  id: m\n")
    (tmp_path / "agent-card.json").write_text('{"name": "x"}')
    (tmp_path / "persona.md").write_text("You are x.")
    agent = Agent(Bundle.load(tmp_path), llm=ScriptedLLM("hello"))
    client = TestClient(build_a2a_app(agent, metrics=agent.metrics))
    sent = client.post(
        "/",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "message/send",
            "params": {"message": {"role": "user", "parts": [{"kind": "text", "text": "hi"}]}},
        },
    )
    assert sent.status_code == 200 and sent.json()["result"]["status"]["state"] == "completed"

    s = _samples(client.get("/metrics").text)
    assert s['agent_tasks_total{outcome="completed"}'] == 1
    assert s["agent_task_duration_seconds_count"] == 1
    assert s["agent_tasks_running"] == 0
    assert s['agent_model_calls_total{purpose="task"}'] == 1
    assert s['agent_model_tokens_total{kind="input"}'] == 10

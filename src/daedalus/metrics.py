"""What the agent is doing, as numbers on `/metrics`.

The trace stream (`Agent._emit`) already says everything the agent does: every
tool call and its outcome, every model call and its tokens, every limit that cut
a task short, every run of the clock. This module counts those events, and the
a2a transport serves the counts in the Prometheus text format, so whatever
watches the agent can show its tasks, failures, time, tool calls and schedules
beside whether its pod is alive. It reads the trace, not either engine, so the
numbers mean the same thing for the LiteLLM loop and the Claude Code engine.

Standard library only. Counting never raises into the agent and never blocks it:
`observe` is a few dict updates on the event loop. Nothing a person wrote or a
tool returned is kept, only names and counts.

Series, all prefixed `agent_`:

- `agent_tasks_total{outcome}`: tasks handled, by how they ended (the A2A state,
  or `error` when the handler raised).
- `agent_task_duration_seconds` (histogram): how long a task took.
- `agent_tasks_running`: tasks in hand right now.
- `agent_tool_calls_total{tool, outcome}`: tool calls; outcome is `ok`, `empty`,
  `error`, `blocked` or `unknown`.
- `agent_tool_call_duration_seconds_sum` and `_count{tool}`: time spent in a tool.
- `agent_model_calls_total{purpose}`: model calls, `task` or `helper` (a question
  asked beside the task, such as the tools router).
- `agent_model_tokens_total{kind}`: tokens the task's model calls used, by kind.
- `agent_task_limits_total{reason}`: times a task was cut short: `steps`,
  `repeats`, `context`, `budget`, `timeout`, `spend_limit`, `truncated`.
- `agent_schedule_runs_total{schedule, outcome}`: the clock's runs: `ok`, `failed`
  or `missed` (due while the agent was not running).
- `agent_schedule_last_run_timestamp_seconds{schedule}` and
  `agent_schedule_next_run_timestamp_seconds{schedule}`.

A tool's name is a label, so the number of distinct names is capped
(`MAX_TOOLS`); past it a new name counts under `other`.
"""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict
from collections.abc import Callable

MAX_TOOLS = 200
#: Seconds. A task is a conversation turn: a second to a quarter of an hour.
TASK_BUCKETS = (1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 900)

_TOKEN_KINDS = (
    ("input", "input_tokens"),
    ("output", "output_tokens"),
    ("cache_read", "cache_read_input_tokens"),
    ("cache_write", "cache_creation_input_tokens"),
)
_UNKNOWN_SCHEDULE = "follow-up"  # a booking the agent made for itself has no schedule name


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(pairs: tuple[tuple[str, str], ...]) -> str:
    if not pairs:
        return ""
    return "{" + ",".join(f'{k}="{_escape(v)}"' for k, v in pairs) + "}"


def _number(value: float) -> str:
    if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
        return "+Inf" if value > 0 else "NaN"
    return repr(float(value)) if isinstance(value, float) else str(value)


class Metrics:
    """The agent's counters. One per Agent; `observe` is fed by `Agent._emit`."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()  # render runs on a worker thread
        self._tasks: dict[str, int] = defaultdict(int)
        self._task_buckets = [0] * (len(TASK_BUCKETS) + 1)
        self._task_seconds = 0.0
        self._tools: dict[tuple[str, str], int] = defaultdict(int)
        self._tool_seconds: dict[str, float] = defaultdict(float)
        self._tool_timed: dict[str, int] = defaultdict(int)
        self._tool_names: set[str] = set()
        # (conversation, tool) -> start times of calls not answered yet, oldest first
        self._open_calls: dict[tuple[str | None, str], list[float]] = defaultdict(list)
        # Conversations whose engine reported a model call of its own since its last
        # finish: their totals are already counted call by call.
        self._called: set[str | None] = set()
        self._model_calls: dict[str, int] = defaultdict(int)
        self._tokens: dict[str, int] = defaultdict(int)
        self._limits: dict[str, int] = defaultdict(int)
        self._schedule_runs: dict[tuple[str, str], int] = defaultdict(int)
        self._schedule_last: dict[str, float] = {}
        #: Set by the Agent: tasks in hand now, and each schedule's next due time.
        self.running: Callable[[], int] | None = None
        self.next_due: Callable[[], dict[str, float]] | None = None

    # ---- what the agent reports -------------------------------------------

    def task_finished(self, outcome: str, seconds: float) -> None:
        with self._lock:
            self._tasks[outcome] += 1
            self._task_seconds += seconds
            for index, edge in enumerate(TASK_BUCKETS):
                if seconds <= edge:
                    self._task_buckets[index] += 1
                    break
            else:
                self._task_buckets[-1] += 1

    def observe(self, event: dict, context: str | None = None) -> None:
        """Count one trace event. Never raises: a number that cannot be counted
        is a smaller loss than a task that fails for it."""
        try:
            with self._lock:
                self._observe(event, context)
        except Exception:  # noqa: BLE001 - see the docstring
            pass

    def _tool(self, name: str) -> str:
        if name in self._tool_names or len(self._tool_names) < MAX_TOOLS:
            self._tool_names.add(name)
            return name
        return "other"

    def _add_tokens(self, event: dict) -> None:
        for label, field in _TOKEN_KINDS:
            value = event.get(field)
            if isinstance(value, int) and value > 0:
                self._tokens[label] += value

    def _observe(self, event: dict, context: str | None) -> None:
        kind = event.get("type")
        if kind == "tool_call":
            name = self._tool(str(event.get("name") or "unknown"))
            self._open_calls[(context, name)].append(self._clock())
        elif kind == "tool_result":
            name = self._tool(str(event.get("name") or "unknown"))
            self._tools[(name, str(event.get("outcome") or "unknown"))] += 1
            started = self._open_calls.get((context, name))
            if started:
                self._tool_seconds[name] += max(0.0, self._clock() - started.pop(0))
                self._tool_timed[name] += 1
                if not started:
                    del self._open_calls[(context, name)]
        elif kind == "permission_denied":
            # A built-in the engine runs itself, refused by a gate: no tool_result follows.
            name = self._tool(str(event.get("name") or "unknown"))
            self._tools[(name, "blocked")] += 1
            started = self._open_calls.get((context, name))
            if started:
                started.pop(0)
                if not started:
                    del self._open_calls[(context, name)]
        elif kind == "usage":
            purpose = "helper" if event.get("kind") else "task"
            self._model_calls[purpose] += 1
            if purpose == "task":
                self._called.add(context)
                self._add_tokens(event)
        elif kind == "engine_finished":
            # An engine that runs the whole loop itself (Claude Code) reports one total
            # at the end and no call of its own; one that reported its calls is not
            # counted a second time (run_record.RunRecorder reads it the same way).
            if context in self._called:
                self._called.discard(context)
            else:
                turns = event.get("turns")
                self._model_calls["task"] += turns if isinstance(turns, int) and turns > 0 else 1
                self._add_tokens(event)
        elif kind == "loop_limit":
            self._limits[str(event.get("reason") or "unknown")] += 1
        elif kind == "truncated":
            self._limits["truncated"] += 1
        elif kind == "task_timeout":
            self._limits["timeout"] += 1
        elif kind == "spend_limit_reached":
            self._limits["spend_limit"] += 1
        elif kind == "clock_run":
            name = str(event.get("name") or _UNKNOWN_SCHEDULE)
            self._schedule_runs[(name, "ok")] += 1
            self._schedule_last[name] = time.time()
        elif kind == "clock_error":
            name = str(event.get("name") or _UNKNOWN_SCHEDULE)
            self._schedule_runs[(name, "failed")] += 1
            self._schedule_last[name] = time.time()
        elif kind == "clock_missed":
            name = str(event.get("name") or _UNKNOWN_SCHEDULE)
            count = event.get("count")
            self._schedule_runs[(name, "missed")] += (
                count if isinstance(count, int) and count > 0 else 1
            )

    # ---- the page -----------------------------------------------------------

    def render(self) -> str:
        """The Prometheus text format (version 0.0.4)."""
        running = self._call(self.running)
        next_due = self._call(self.next_due) or {}
        out: list[str] = []

        def family(
            name: str, kind: str, text: str, samples: list[tuple[str, tuple, float]]
        ) -> None:
            out.append(f"# HELP {name} {text}")
            out.append(f"# TYPE {name} {kind}")
            for sample, labels, value in samples:
                out.append(f"{sample}{_labels(labels)} {_number(value)}")

        with self._lock:
            family(
                "agent_tasks_total",
                "counter",
                "Tasks handled, by how they ended.",
                [
                    ("agent_tasks_total", (("outcome", o),), n)
                    for o, n in sorted(self._tasks.items())
                ],
            )
            cumulative, buckets = 0, []
            for edge, count in zip(TASK_BUCKETS, self._task_buckets, strict=False):
                cumulative += count
                buckets.append(
                    (
                        "agent_task_duration_seconds_bucket",
                        (("le", _number(float(edge))),),
                        cumulative,
                    )
                )
            total = cumulative + self._task_buckets[-1]
            buckets.append(("agent_task_duration_seconds_bucket", (("le", "+Inf"),), total))
            buckets.append(("agent_task_duration_seconds_sum", (), round(self._task_seconds, 3)))
            buckets.append(("agent_task_duration_seconds_count", (), total))
            family("agent_task_duration_seconds", "histogram", "How long a task took.", buckets)
            if running is not None:
                family(
                    "agent_tasks_running",
                    "gauge",
                    "Tasks in hand right now.",
                    [("agent_tasks_running", (), int(running))],
                )
            family(
                "agent_tool_calls_total",
                "counter",
                "Tool calls, by tool and outcome.",
                [
                    ("agent_tool_calls_total", (("tool", t), ("outcome", o)), n)
                    for (t, o), n in sorted(self._tools.items())
                ],
            )
            family(
                "agent_tool_call_duration_seconds",
                "summary",
                "Time spent in a tool.",
                [
                    (f"agent_tool_call_duration_seconds_{part}", (("tool", t),), value)
                    for t in sorted(self._tool_timed)
                    for part, value in (
                        ("sum", round(self._tool_seconds[t], 3)),
                        ("count", self._tool_timed[t]),
                    )
                ],
            )
            family(
                "agent_model_calls_total",
                "counter",
                "Model calls: the task's own, or a helper's beside it.",
                [
                    ("agent_model_calls_total", (("purpose", p),), n)
                    for p, n in sorted(self._model_calls.items())
                ],
            )
            family(
                "agent_model_tokens_total",
                "counter",
                "Tokens the task's model calls used, by kind.",
                [
                    ("agent_model_tokens_total", (("kind", k),), n)
                    for k, n in sorted(self._tokens.items())
                ],
            )
            family(
                "agent_task_limits_total",
                "counter",
                "Times a task was cut short, by what cut it.",
                [
                    ("agent_task_limits_total", (("reason", r),), n)
                    for r, n in sorted(self._limits.items())
                ],
            )
            family(
                "agent_schedule_runs_total",
                "counter",
                "Runs of the agent's clock, by schedule and outcome.",
                [
                    ("agent_schedule_runs_total", (("schedule", s), ("outcome", o)), n)
                    for (s, o), n in sorted(self._schedule_runs.items())
                ],
            )
            family(
                "agent_schedule_last_run_timestamp_seconds",
                "gauge",
                "When a schedule last ran.",
                [
                    ("agent_schedule_last_run_timestamp_seconds", (("schedule", s),), round(at, 3))
                    for s, at in sorted(self._schedule_last.items())
                ],
            )
        family(
            "agent_schedule_next_run_timestamp_seconds",
            "gauge",
            "When a schedule is next due.",
            [
                (
                    "agent_schedule_next_run_timestamp_seconds",
                    (("schedule", s),),
                    round(float(at), 3),
                )
                for s, at in sorted(next_due.items())
            ],
        )
        return "\n".join(out) + "\n"

    @staticmethod
    def _call(source: Callable | None):
        if source is None:
            return None
        try:
            return source()
        except Exception:  # noqa: BLE001 - a number that cannot be read is left out
            return None

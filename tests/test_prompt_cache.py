"""The prompt cache: a request whose opening stays the same, the markers on it, and
the hash that says whether it did.

A fake `litellm.acompletion` records the kwargs daedalus sends, so what is checked
here is the request as the real client hands it to litellm; nothing reaches the
network. What litellm then does with it for each provider is not tested here.
"""

import copy
import json
import re
from types import SimpleNamespace

import pytest

from daedalus.agent import _MESSAGE_NOTE, Agent
from daedalus.bundle import Bundle
from daedalus.llm import cache_wanted, messages_marked, prefix_facts, tools_marked
from daedalus.memory import reading
from daedalus.task import Message, Task
from tests.fakes import FakeTools

MARK = {"type": "ephemeral"}
CLAUDE = "anthropic/claude-sonnet-4-5"
#: A gateway's label for a model: nothing in it says which model answers.
LABEL = "openai/team-best"

SKILL = "---\nname: cost-report\nwhen_to_use: When asked for monthly spend.\n---\nRun it.\n"
NOTICE_HOOK = "def pre_task(message):\n    return {'notices': ['asked: ' + message]}\n"

READ = {"name": "files.read", "description": "read a file", "parameters": {}}
QUERY = {"name": "cloud.query", "description": "run a query", "parameters": {}}
WRITE = {"name": "files.write", "description": "write a file", "parameters": {}}


class Kept:
    """A MemoryStore whose always-kept rows a test can change between tasks."""

    def __init__(self, *rows: str):
        self.always = [{"id": i, "content": row, "speakers": ["U1"]} for i, row in enumerate(rows)]

    async def recall(self, query: str, limit: int = 5) -> list[str]:
        return []

    async def commit(self, content: str) -> None:
        return None

    async def reading(self, query, *, speaker=None, always_chars=0) -> dict:
        return {"always": list(self.always), "person": [], "hits": []}

    def save(self, row: str) -> None:
        """A row saved or said again goes to the front, as in a real store."""
        self.always.insert(0, {"id": len(self.always), "content": row, "speakers": ["U1"]})


def _reply(text="done", calls=()):
    tool_calls = [
        SimpleNamespace(id=f"call-{n}", function=SimpleNamespace(name=name, arguments="{}"))
        for n, name in enumerate(calls)
    ]
    message = SimpleNamespace(content=text, reasoning_content=None, tool_calls=tool_calls or None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


@pytest.fixture
def sent(monkeypatch):
    """Patch litellm.acompletion. The list holds a deep copy of each call's kwargs;
    `script` holds the replies still to give (then a plain "done")."""
    import litellm

    class Sent(list):
        script: list = []

    calls = Sent()

    async def fake(**kwargs):
        calls.append(copy.deepcopy(kwargs))
        return calls.script.pop(0) if calls.script else _reply()

    monkeypatch.setattr(litellm, "acompletion", fake)
    return calls


def make_agent(tmp_path, *, model=CLAUDE, cache=None, tools=None, store=None, extra="") -> Agent:
    """A bundle with every part of the system prompt: a persona, owners' rules, a
    skill, rows always kept in mind, and a Notice that differs with the message."""
    endpoint = "" if "claude" in model else "  api_base: http://gateway.invalid/v1\n"
    (tmp_path / "agent.yaml").write_text(
        f"name: x\nmodel:\n  id: {model}\n{endpoint}"
        + (f"  cache: {cache}\n" if cache else "")
        + "memory:\n  personal: techne\n  weighted: true\n"
        + "tools:\n  provider: none\n  allow: ['*']\n"
        + extra
    )
    (tmp_path / "agent-card.json").write_text("{}")
    (tmp_path / "persona.md").write_text("You are x.")
    (tmp_path / "guardrails.md").write_text("Never share a password.\n")
    (tmp_path / "skills" / "cost-report").mkdir(parents=True)
    (tmp_path / "skills" / "cost-report" / "SKILL.md").write_text(SKILL)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "notice.py").write_text(NOTICE_HOOK)
    return Agent(
        Bundle.load(tmp_path),
        memory=store if store is not None else Kept("The freeze starts Thursday."),
        tools=tools if tools is not None else FakeTools([READ, QUERY]),
    )


def ask(text: str) -> Task:
    return Task(history=[Message(role="user", text=text, sender="U1")])


def marked(value, path="") -> list[str]:
    """Where a request carries a cache marker, as paths into it."""
    found = []
    if isinstance(value, dict):
        if "cache_control" in value:
            found.append(path)
        for key, inner in value.items():
            found += marked(inner, f"{path}.{key}")
    elif isinstance(value, list):
        for index, inner in enumerate(value):
            found += marked(inner, f"{path}[{index}]")
    return found


def request(call: dict) -> dict:
    return {"tools": call.get("tools"), "messages": call["messages"]}


def system_text(call: dict) -> str:
    content = call["messages"][0]["content"]
    return content if isinstance(content, str) else "".join(b["text"] for b in content)


async def usage_events(agent: Agent, *texts: str) -> list[dict]:
    events: list[dict] = []
    agent.on_event = events.append
    for text in texts:
        await agent.handle_task(ask(text))
    return [e for e in events if e["type"] == "usage"]


# --- the three markers ---------------------------------------------------------------


async def test_a_claude_request_has_a_marker_on_the_tools_the_stable_block_and_the_tail(
    tmp_path, sent
):
    sent.script = [_reply("", calls=["files__read"])]
    agent = make_agent(tmp_path)

    await agent.handle_task(ask("read it"))

    first, second = sent
    # 1. The last tool definition, and only that one.
    assert [t["function"]["name"] for t in first["tools"]] == ["cloud__query", "files__read"]
    assert first["tools"][-1]["cache_control"] == MARK
    # 2. The system prompt is two blocks: the stable one marked, the rest after it.
    stable, volatile = first["messages"][0]["content"]
    assert stable == {"type": "text", "text": agent._stable_system(), "cache_control": MARK}
    assert stable["text"].startswith("You are x.")
    assert "## Rules\n" in stable["text"] and "Never share a password." in stable["text"]
    assert stable["text"].endswith("When asked for monthly spend.")  # the skills index
    assert set(volatile) == {"type", "text"}
    for part in (reading.ALWAYS_HEADING, "## Notices\n- asked: read it", _MESSAGE_NOTE):
        assert part in volatile["text"]
        assert part not in stable["text"]
    # 3. The last message of the request: the user's on the first call...
    assert first["messages"][-1]["role"] == "user"
    assert first["messages"][-1]["content"][-1]["cache_control"] == MARK
    assert marked(request(first)) == [
        ".tools[1]", ".messages[0].content[0]", ".messages[1].content[0]"
    ]
    # ...and the newest tool result on the next, with the earlier marker gone, so a
    # request never carries more than three.
    assert second["messages"][-1]["role"] == "tool"
    assert second["messages"][-1]["cache_control"] == MARK
    assert second["messages"][1]["content"] == first["messages"][1]["content"][0]["text"]
    assert marked(request(second)) == [".tools[1]", ".messages[0].content[0]", ".messages[3]"]
    # What the second call sends ahead of its new messages is what the first call sent.
    assert second["tools"] == first["tools"]
    assert second["messages"][0] == first["messages"][0]


async def test_the_model_reads_the_same_system_text_with_or_without_markers(tmp_path, sent):
    (tmp_path / "on").mkdir()
    (tmp_path / "off").mkdir()
    await make_agent(tmp_path / "on").handle_task(ask("hello"))
    await make_agent(tmp_path / "off", cache="off").handle_task(ask("hello"))

    with_markers, without = sent
    assert system_text(with_markers) == system_text(without)
    # The always-kept rows come after the skills index: the one change of order.
    text = system_text(without)
    order = ["You are x.", "## Rules", "## Skills", reading.ALWAYS_HEADING, "## Notices",
             "## How messages reach you"]
    assert [text.index(part) for part in order] == sorted(text.index(part) for part in order)


async def test_the_tools_are_sent_in_name_order_whatever_order_they_were_listed_in(
    tmp_path, sent
):
    tools = FakeTools([READ, QUERY, WRITE])
    agent = make_agent(tmp_path, tools=tools)
    await agent.handle_task(ask("one"))
    tools.specs = [WRITE, QUERY, READ]
    await agent.handle_task(ask("two"))

    names = [[t["function"]["name"] for t in call["tools"]] for call in sent]
    assert names[0] == names[1] == ["cloud__query", "files__read", "files__write"]


# --- model.cache ---------------------------------------------------------------------


async def test_cache_on_marks_a_request_whose_model_id_does_not_name_claude(tmp_path, sent):
    agent = make_agent(tmp_path, model=LABEL, cache="on")

    await agent.handle_task(ask("hello"))

    assert agent.bundle.spec.model.cache == "on"
    assert marked(request(sent[0])) == [
        ".tools[1]", ".messages[0].content[0]", ".messages[1].content[0]"
    ]


async def test_cache_off_marks_nothing_on_a_claude_model(tmp_path, sent):
    sent.script = [_reply("", calls=["files__read"])]
    agent = make_agent(tmp_path, cache="off")

    await agent.handle_task(ask("read it"))

    assert len(sent) == 2
    for call in sent:
        assert marked(request(call)) == []
        assert isinstance(call["messages"][0]["content"], str)


async def test_a_model_that_is_not_claude_is_sent_no_marker_unless_the_bundle_says_on(
    tmp_path, sent
):
    sent.script = [_reply("", calls=["files__read"])]
    agent = make_agent(tmp_path, model=LABEL)

    await agent.handle_task(ask("read it"))

    # An older bundle has no key, and that is `auto`.
    assert "cache" not in (tmp_path / "agent.yaml").read_text()
    assert agent.bundle.spec.model.cache == "auto"
    assert len(sent) == 2
    for call in sent:
        assert marked(request(call)) == []
        # Plain strings and plain tool definitions, as before there were markers.
        assert all(isinstance(m["content"], str) for m in call["messages"] if m["content"])
        assert all(set(t) == {"type", "function"} for t in call["tools"])


def test_auto_reads_the_model_id_and_on_and_off_do_not():
    assert cache_wanted("auto", "vertex_ai/claude-sonnet-4-5")
    assert cache_wanted("auto", "openai/Claude-via-proxy")
    assert not cache_wanted("auto", "openai/qwen-coder")
    assert not cache_wanted("auto", None)
    assert cache_wanted("on", "openai/qwen-coder")
    assert not cache_wanted("off", "anthropic/claude-sonnet-4-5")


def test_a_bare_yaml_on_or_off_is_read_as_the_word(tmp_path):
    # YAML 1.1 loads `on` and `off` as booleans.
    for word in ("on", "off"):
        (tmp_path / word).mkdir()
        assert make_agent(tmp_path / word, cache=word).bundle.spec.model.cache == word


# --- the stable block, and the hash that says it held ---------------------------------


async def test_the_stable_block_is_the_same_bytes_after_a_row_is_saved_and_a_notice_changes(
    tmp_path, sent
):
    store = Kept("The freeze starts Thursday.", "Deploys go out on Tuesdays.")
    agent = make_agent(tmp_path, store=store)

    first, = await usage_events(agent, "how is the queue?")
    store.save("Ada is on call this week.")
    second, = await usage_events(agent, "who is on call?")

    before, after = sent[0]["messages"][0]["content"], sent[1]["messages"][0]["content"]
    assert after[0] == before[0]
    assert after[0]["text"].encode() == before[0]["text"].encode()
    assert sent[1]["tools"] == sent[0]["tools"]
    # What changed is all in the block after it.
    assert "Ada is on call this week." in after[1]["text"]
    assert "- asked: who is on call?" in after[1]["text"]
    assert after[1]["text"] != before[1]["text"]
    assert second["prefix_hash"] == first["prefix_hash"]
    assert second["stable_chars"] == first["stable_chars"] == len(before[0]["text"])
    assert second["volatile_chars"] != first["volatile_chars"]


async def test_a_usage_event_carries_the_hash_and_sizes_and_none_of_the_prompt(tmp_path, sent):
    sent.script = [_reply("", calls=["files__read"])]
    agent = make_agent(tmp_path)

    first, second = await usage_events(agent, "read it")

    assert set(first) == {
        "type", "model", "input_tokens", "output_tokens", "cache_read_input_tokens",
        "cache_creation_input_tokens", "prefix_hash", "tools_chars", "stable_chars",
        "volatile_chars",
    }
    assert re.fullmatch(r"[0-9a-f]{16}", first["prefix_hash"])
    stable, volatile = sent[0]["messages"][0]["content"]
    unmarked = [{k: v for k, v in t.items() if k != "cache_control"} for t in sent[0]["tools"]]
    assert first["tools_chars"] == len(json.dumps(unmarked, separators=(",", ":")))
    assert first["stable_chars"] == len(stable["text"])
    assert first["volatile_chars"] == len(volatile["text"])
    # Every model call of a task sends the same opening.
    assert second["prefix_hash"] == first["prefix_hash"]
    for text in ("You are x.", "password", "cost-report", "files"):
        assert text not in json.dumps({k: v for k, v in first.items() if k != "model"})


async def test_the_hash_changes_when_a_tool_is_added_and_when_the_stable_block_changes(
    tmp_path, sent
):
    tools = FakeTools([READ, QUERY])
    agent = make_agent(tmp_path, tools=tools)

    first, = await usage_events(agent, "one")
    tools.specs = [READ, QUERY, WRITE]
    second, = await usage_events(agent, "two")

    assert second["prefix_hash"] != first["prefix_hash"]
    assert second["tools_chars"] > first["tools_chars"]
    assert second["stable_chars"] == first["stable_chars"]

    # The owners replace the rules: the stable block is the part that changed.
    from daedalus.guardrails import parse_rules, render_rules

    agent._rules = render_rules(parse_rules("Never share a password.\nAnswer in one line.\n"))
    third, = await usage_events(agent, "three")
    assert third["prefix_hash"] != second["prefix_hash"]
    assert third["tools_chars"] == second["tools_chars"]
    assert third["stable_chars"] > second["stable_chars"]


async def test_the_hash_is_reported_for_a_model_that_gets_no_markers(tmp_path, sent):
    agent = make_agent(tmp_path, model=LABEL)

    first, = await usage_events(agent, "one")
    second, = await usage_events(agent, "two")

    assert marked(request(sent[0])) == []
    assert first["prefix_hash"] == second["prefix_hash"]
    assert first["stable_chars"] == len(agent._stable_system())


def test_the_hash_reads_the_tools_in_the_order_sent():
    messages = [{"role": "system", "content": "stable"}]
    one = {"type": "function", "function": {"name": "a"}}
    two = {"type": "function", "function": {"name": "b"}}

    assert prefix_facts(messages, [one, two]) == prefix_facts(messages, [one, two])
    assert (
        prefix_facts(messages, [one, two])["prefix_hash"]
        != prefix_facts(messages, [two, one])["prefix_hash"]
    )
    # With no cut known, the whole system prompt is the stable part.
    assert prefix_facts(messages, None) | {"prefix_hash": ""} == {
        "prefix_hash": "", "tools_chars": 0, "stable_chars": 6, "volatile_chars": 0,
    }
    # Text moving across the cut is a different opening, not the same one.
    whole = [{"role": "system", "content": "stablemore"}]
    assert (
        prefix_facts(whole, None, stable_chars=6)["prefix_hash"]
        == prefix_facts(messages, None)["prefix_hash"]
    )


# --- the loop's own copy is never marked ----------------------------------------------


async def test_what_the_loop_keeps_and_checkpoints_has_no_marker(tmp_path, sent):
    from daedalus.protocols import NoCheckpoints

    saved: list[dict] = []

    class Recording(NoCheckpoints):
        async def save(self, task_id, state):
            saved.append(copy.deepcopy(state))

    sent.script = [_reply("", calls=["files__read"])]
    agent = make_agent(tmp_path)
    agent.checkpoints = Recording()

    await agent.handle_task(ask("read it"))

    assert len(saved) == 2
    assert marked(saved) == []
    assert all(isinstance(m["content"], str) for m in saved[-1]["messages"] if m["content"])
    # A task resumed from that checkpoint opens with the same stable block.
    assert agent._stable_chars(saved[-1]["messages"]) == len(agent._stable_system())


async def test_a_prompt_from_before_the_rules_changed_is_marked_whole(tmp_path):
    agent = make_agent(tmp_path)
    old = [{"role": "system", "content": "You are someone else."}, {"role": "user", "content": "x"}]

    assert agent._stable_chars(old) == 0
    system = messages_marked(old, stable_chars=0)[0]["content"]
    assert system == [{"type": "text", "text": "You are someone else.", "cache_control": MARK}]


async def test_the_wrap_up_call_marks_the_stable_block_and_nothing_after_it(tmp_path, sent):
    sent.script = [_reply("", calls=["files__read"])]
    agent = make_agent(tmp_path, extra="  max_steps: 1\n")

    events = await usage_events(agent, "read it")

    wrap_up = sent[-1]
    assert len(sent) == 2 and "tools" not in wrap_up
    assert marked(request(wrap_up)) == [".messages[0].content[0]"]
    # No tools were offered, so the opening is not the one the loop's calls sent.
    assert events[-1]["tools_chars"] == 0
    assert events[-1]["prefix_hash"] != events[0]["prefix_hash"]


# --- the marking functions ------------------------------------------------------------


def test_marking_leaves_the_callers_messages_and_tools_as_they_were():
    messages = [
        {"role": "system", "content": "stable. volatile."},
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_call_id": "1", "content": "result"},
    ]
    tools = [{"type": "function", "function": {"name": "a"}}]
    before = copy.deepcopy((messages, tools))

    out = messages_marked(messages, stable_chars=7)
    out_tools = tools_marked(tools)

    assert (messages, tools) == before
    assert out[0]["content"] == [
        {"type": "text", "text": "stable.", "cache_control": MARK},
        {"type": "text", "text": " volatile."},
    ]
    assert out[1] is messages[1]
    assert out[2] == {**messages[2], "cache_control": MARK}
    assert out_tools == [{**tools[0], "cache_control": MARK}]
    assert tools_marked(None) is None and tools_marked([]) == []


def test_the_tail_marker_goes_on_the_newest_message_that_can_carry_one():
    system = {"role": "system", "content": "s"}
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    parts = {"role": "user", "content": [{"type": "text", "text": "look"}, image]}
    empty = {"role": "tool", "tool_call_id": "2", "content": ""}
    said = {"role": "assistant", "content": "partial"}

    # A message in parts: the last part.
    assert messages_marked([system, parts])[1]["content"] == [
        {"type": "text", "text": "look"}, {**image, "cache_control": MARK},
    ]
    # An empty result and an assistant message carry none; the one before them does.
    out = messages_marked([system, {"role": "user", "content": "hi"}, said, empty])
    assert marked(out) == ["[0].content[0]", "[1].content[0]"]
    # `tail=False` marks the system prompt alone.
    assert marked(messages_marked([system, parts], tail=False)) == ["[0].content[0]"]


def test_a_request_with_no_plain_system_prompt_is_left_alone():
    no_system = [{"role": "user", "content": "hi"}]
    assert messages_marked(no_system, tail=False) == no_system
    assert marked(messages_marked(no_system)) == ["[0].content[0]"]
    blocks = [{"role": "system", "content": [{"type": "text", "text": "x"}]}]
    assert messages_marked(blocks, tail=False) == blocks

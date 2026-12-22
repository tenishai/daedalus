# Daedalus — design

**Status: IMPLEMENTED AND RELEASED.** This began as a pre-implementation design
doc and is kept as the architectural rationale, not as a plan. daedalus 0.9.0 has
shipped; §8 was written against live behaviour. Where this document and the code
disagree, the code is right — `src/daedalus/protocols.py` is the authority on the
Protocol seams.

Daedalus is an open-source agent construction kit: the assembly layer of the
tenish family. It defines a declarative **agent bundle** (a directory that *is*
an agent), a small runtime that instantiates bundles, pluggable transports so
one bundle runs in Slack, over A2A, or headless in CI, and a three-tier
approval model. A companion visual builder (a separate project, not yet released) edits bundles
the way NeXTSTEP Interface Builder edited nibs: live objects, no codegen.

## Lineage and clean-room policy

Daedalus is a clean-room design. It is informed by lessons from an earlier
internal SDK (Slack transport ergonomics, human-in-the-loop
approval bridging, "agent in 50 lines" DX) and by the sibling tenish repos
(techne, liminal, cabal), but **no code is carried over
from proprietary sources**. Where a tenish repo already solves a problem,
daedalus integrates rather than reimplements.

## Positioning: what daedalus is NOT

| Concern | Owner | Daedalus's role |
|---|---|---|
| Memory (episodic + knowledge) | techne | `MemoryStore` Protocol; techne is the default impl via extra |
| Tool gateway, credential scoping | liminal | `ToolProvider` Protocol; liminal via extra, direct MCP otherwise |
| Multi-agent orchestration, A2A broker | cabal | daedalus agents are cabal-compatible handlers; A2A transport speaks to it |
| Secrets platform | a secrets platform | daedalus reads env/file |
| Deploy | a deployment platform | a daedalus bundle is a deployable app |

Daedalus owns: the bundle format, the runtime that loads it, transports,
approvals, and the CLI/GUI developer experience.

## 1. Data model

### 1.1 The agent bundle (the "nib")

An agent is a directory. Everything the runtime needs is data in that
directory; the GUI reads and writes the same files. No code generation.

```
prudence/
├── agent-card.json    # A2A Agent Card — identity, capabilities, skills
├── persona.md         # system prompt / SOP — the single persona source
├── agent.yaml         # wiring: model, transports, tools, memory, approvals
└── skills/            # <id>/SKILL.md — seeded as procedure memory at boot,
                       #   and indexed for the skills.load tool
```

- `agent-card.json` follows the A2A `/.well-known/agent-card.json` schema.
  Identity is the card; we do not invent a parallel identity format.
- `persona.md` is plain markdown, adapted per runtime (system prompt for the
  LLM loop, injected prompt for headless CI runs).
- `agent.yaml` is the only daedalus-specific file.

### 1.2 `agent.yaml` schema (v0)

```yaml
name: prudence
card: agent-card.json
persona: persona.md
task_timeout: 900                      # seconds per task, tool calls included: the
                                        # one bound every task has (default 900). The
                                        # loop lands before it and answers from what
                                        # it found; past it the task fails, reason 704

model:
  id: anthropic/claude-sonnet-4-5      # any LiteLLM route string, or a tier word
                                        # (fast | balanced | best, §1.2a)
  # api_base: http://localhost:8000/v1 # optional — local OpenAI-compatible servers
  max_tokens: 8192                     # the visible reply's ceiling (§2.3)
  thinking:                            # apart from max_tokens (#240); litellm engine
    mode: auto                         # auto | off | on
    budget_tokens: 4096                # added on top of max_tokens; floor 1024
  request_timeout: 120                 # seconds per model call (default 120)
  cache: auto                          # prompt-cache markers: auto | on | off (§2.3c)
  # helper: anthropic/claude-haiku-4-5 # optional: a second model, on the same endpoint,
                                        # for short questions beside a task (§2.3d)
  budget:
    per_task_tokens: 200000            # spend/remaining; exhaustion -> code 702

transports:
  - kind: slack                         # no channel = every channel the app
                                        # is invited to (see 2.4); name one
                                        # with `channel: C012ABC` to pin an
                                        # allowlist instead. Tier-2 approvals
                                        # need BOTH `channel` and
                                        # `approvers: [U012ABC]`; without them
                                        # every tier-2 action is denied
  - kind: a2a
    port: 9200                          # no `auth` block = NO AUTH; boot warns off loopback
    # auth:                             # cabal-minted JWTs; see docs/arch/a2a-wire.md
    #   jwks_url: http://127.0.0.1:7400/.well-known/jwks.json
    #   issuer: cabal-core
    #   audience: scout-svc
    #   operator_subs: ["operator:*", "service:kobo"]  # the default; who may use operator lanes
  - kind: cli                           # always available for `daedalus chat`

tools:
  provider: mcp                         # mcp | liminal | colleagues | none
  servers:                              # provider=mcp: direct MCP servers
    - command: ["npx", "@modelcontextprotocol/server-github"]
  colleagues:                           # provider=colleagues: switchboard directory
    url: http://cabal:8300              # list_colleagues + ask_colleague over A2A
    token_env: CABAL_AGENT_TOKEN        # unset/empty = degraded, never a boot failure
  builtin:                              # in-process tool groups
    files: {roots: ["."]}               # files.read/list/search, read-only, rooted;
                                        # refused at load: /, /proc /sys /dev /run /etc,
                                        # $HOME or above it, $TECHNE_HOME
    exec:                               # exec.run: a command in the agent's own workspace;
      roots: ["."]                      # needs approvals.ceiling.exec: true (below).
      commands: [python, pytest, git]   # optional allowlist of bare program names
      env: [PIP_INDEX_URL]              # passed through on top of PATH/HOME/locale; the
      timeout: 300                      # agent's own env isn't passed (not a boundary: same user)
  github:
    branch_prefix: daedalus             # open_pr branches: <prefix>/<agent>/<slug>
  # max_steps: 60                       # optional: a count of model-and-tool rounds
                                        # on top of the task's time; unset = no count
  # salvage_text_calls: true            # run tool calls a model writes as text inside
                                        # <tool_call>/<tools> tags; unset = on only
                                        # when model.api_base is set
  on_exhausted: wrap_up                 # wrap_up (default) | stop: one last tool-free
                                        # call for a partial answer when the time, a
                                        # step count or the context runs out
  context_tokens: 45000                 # optional: exhausted once a prompt reaches this
  max_repeats: 5                        # the same call N times in a row: the Nth is
                                        # not run and the model is told to change
                                        # course, one more ends the loop (default 5;
                                        # null = off)
  # defer_over: 10                      # optional: past ten tools from a gateway or MCP
                                        # servers, a service's definitions are sent once
                                        # the model opens it (§2.3d); unset = always sent
  # services:                           # one line per service, by its tools' prefix
  #   github: Pull requests and issues.
  # router_timeout: 3                   # seconds model.helper may take to pick the
                                        # services a message needs (default 3; 0 = off)
  allow:                                # namespaced allowlist (ceiling)
    - github.pr_view
    - files.read
    - skills.load                       # needed for the skills index (§2.3a) when
                                        # skills/ is non-empty; boot warns without it

memory:
  personal: techne                      # techne | none  (extra: tenish-daedalus[techne])
                                        # recalls 5 entries on the prompt, or on the
                                        # task's daedalus_recall metadata (run --recall)
  team: none                            # reserved: only `none` is accepted until the
                                        # team outbox exists (see section 7)

engine:                                 # used with --engine claude-code (§2.3b)
  claude_code:
    builtin_tools: [Read, Grep]         # Claude Code built-ins allowed; default none
    permission_mode: default            # default | dontAsk | acceptEdits | plan
    on_denied: continue                 # continue | stop, when a gate denies a built-in
    env: [GH_TOKEN]                     # variables Claude Code gets beyond the basics and its
                                        # login (ANTHROPIC_API_KEY, CLAUDE_CODE_OAUTH_TOKEN,
                                        # ...); nothing else of daedalus's environment reaches
                                        # it or its commands. They can read every name listed,
                                        # and anything of daedalus's user under /proc.
    # binary, model, config_dir, cwd: optional; unset = the SDK's bundled CLI,
    # the config dir's model, the operator's CLAUDE_CONFIG_DIR, and the directory
    # daedalus started in (#242)
  pi:                                   # used with --engine pi
    provider: gateway                   # a provider in pi's models.json
    builtin_tools: [read, bash]         # pi built-ins, each gated as pi.<tool>; default none.
                                        # A listed built-in no gate matches runs unasked;
                                        # one not listed is refused, gate or no gate.
    env: [GATEWAY_KEY]                  # variables pi gets beyond the basics in pi.py's
                                        # _BASE_ENV (PATH, HOME, user and shell, locale, TZ,
                                        # temp dir, terminal, proxies, CA bundles); nothing
                                        # else of daedalus's environment reaches pi or its
                                        # commands. They can read every name listed here, a
                                        # proxy URL's user:password, and anything of
                                        # daedalus's user under /proc.
    on_denied: continue                 # continue | stop, when a gate denies a built-in
    # binary, model, agent_dir, cwd: optional; unset = `pi` on PATH, model.id, the
    # operator's ~/.pi/agent, and the directory daedalus started in

approvals:
  ceiling:                              # tier 1 — hard capability ceiling
    write: false
    hosts: [github.com]
    exec: true                          # required when tools.builtin.exec is set, or the
                                        # bundle won't load; commands run as the agent in
                                        # its container (not a security boundary)
  gates:                                # tier 2 — approval before the call
    - match: "github.pr_merge"
      require: plan_approval
  escalation:                           # tier 3 — human in the loop
    route: slack:#pr-reviews            # only slack: routes are acted on
```

Loaded into Pydantic models with `extra="allow"` on unknown sections (warn,
don't fail) so old runtimes tolerate new GUI-written fields. `${VAR}` /
`${VAR:-default}` interpolation on load; secrets never appear in the file.

### 1.2a Model tiers (#103, #129)

A bundle can say how much model it needs instead of naming one: `model.id` is either a
concrete model, or (after `${VAR}` expansion) one of the tier words `fast`, `balanced`,
`best`. Each deployment maps tiers to models once, in a YAML file named by
`DAEDALUS_TIERS`, so the same bundle runs on Claude at one site and on a local model at
another without an edit — `id: "${PRUDENCE_MODEL:-best}"` lets an operator still pin a
model while defaulting to the deployment's tier. Examples are in `examples/tiers/`.

```yaml
tiers:
  best:     {engine: claude-code, id: claude-opus-5-5}
  balanced: {engine: claude-code, id: claude-sonnet-5-5}
  fast:
    engine: litellm
    id: openai/<model>
    api_base: http://<host>:8000/v1
    api_key_env: LOCAL_API_KEY
    context_tokens: 45000              # this model on this hardware
    max_repeats: 3
    max_tokens: 16384                  # the reply ceiling for every bundle on this tier
    thinking: {mode: off}              # or {mode: on, budget_tokens: 4096}
  # a tier can alias another (balanced: best), or be null: not offered here
```

The rules (`src/daedalus/tiers.py`, `daedalus.agent._resolve_model`):
- **A concrete `model.id` is only recorded.** Any id that isn't `fast`, `balanced` or
  `best` is a model, unchanged.
- **The tier's engine is the default.** An explicit `--engine` or `DAEDALUS_ENGINE` that
  disagrees is refused at load, not silently obeyed.
- **The entry fills what the bundle left unset**: `id`, `api_base`, `api_key_env`,
  `max_tokens`, `thinking`, `request_timeout`, `tools.context_tokens`, `tools.max_repeats`,
  and the Claude Code model.
  A value the bundle set wins. The bundle default for `max_tokens` stays 8192; a
  deployment that runs reasoning models raises it on the tier (#240), which is the one
  place the room's org config has to say so.
- **A tier word never reaches LiteLLM as a model name.** With no tiers file named, load
  refuses naming the tier and `DAEDALUS_TIERS`; with a tiers file that doesn't offer the
  tier, load refuses naming the tier and the tiers the file does offer.
- **The resolved model is always on the record**, because a tier floats the way the
  `opus` alias did (an alias can start resolving to a different model with no edit on
  your side): logged at load, emitted as the `model_resolved`
  event (shown by `run -v`, replayed on `/events`), and served on the a2a agent card
  as `daedalus_model`.
- `model.tier` and `model.min_tier`, added in PR 127, are removed (issue #129, PR #132): a bundle that still sets
  either fails at load, pointing at `model.id`. The tiers *file* format is unchanged.

### 1.3 Task envelope

The unit of work is the **A2A Task** (Pydantic models mirroring A2A v1.0
Task/Message/Part). Daedalus adds no wire format. Domain semantics ride in
`task.metadata` as **reason codes** — adopting cabal's taxonomy so the two
systems interoperate without translation:

| Code | Meaning | Caller should |
|---|---|---|
| 700 | human input required (an agent that called `ask.person` ends its turn with it, #312) | prompt the operator |
| 701 | policy violation (ceiling/gate refused) | don't retry; surface |
| 702 | budget exhausted | surface; maybe re-fund |
| 703 | tool blocked (a law hook or a locked enforcement refused the call) | don't retry; surface |
| 704 | escalation requested | route to a human |

In-progress/complete/failed are plain A2A Task states, not codes. This
taxonomy has already survived one protocol-generation migration (bespoke
CHP envelope → standard A2A): the reason codes are the durable part; the
envelope should be someone else's standard.

### 1.4 Correlation

Every external conversation (Slack thread ts, A2A task id, CI run id) binds
1:1 to a runtime session via an idempotent `external_id`, mirroring techne's
`init_session_for_external_id` so memory attribution is free when techne is
wired.

## 2. Runtime API

### 2.1 The agent contract is one method

```python
class Handler(Protocol):
    async def handle_task(self, task: Task) -> Task: ...
```

No god-object base class. The batteries-included path is a small composed
runner, not inheritance:

```python
from daedalus import Agent

agent = Agent.load("./prudence")     # reads the bundle
agent.serve()                        # starts declared transports
```

`Agent` wires an engine (§2.3b), the persona, tools, and collaborators.
A deterministic (non-LLM) agent implements `Handler` directly and still gets
transports, approvals, and the bundle format.

### 2.2 Collaborators: no-op defaults, swapped at wiring

Every cross-cutting concern is a Protocol with a no-op default, injected by
the loader — never `None`-checked in the hot path:

```python
class MemoryStore(Protocol):
    async def recall(self, query: str, k: int = 5) -> list[str]: ...
    async def commit(self, content: str, kind: str = "fact") -> None: ...

class ToolProvider(Protocol):
    async def tools(self) -> list[dict]: ...
    async def call(self, name: str, payload: dict) -> str: ...

class CheckpointStore(Protocol):     # save/load/drop; enables crash-resume
class Budget(Protocol):              # spend/remaining; the engine fails 702 at remaining() == 0
class Approver(Protocol):            # tier 2/3 decisions (see §3)
class Transport(Protocol):           # serve(handler): delivers Tasks to the handler
```

Default implementations ship in-tree (in-memory/no-op/SQLite). The real backends
ship in-tree too, and agent.yaml picks them; an extra only installs what a backend
imports: `tenish-daedalus[techne]` for `memory.personal: techne`,
`tenish-daedalus[slack]` for the slack transport. There is no liminal extra:
`tools.provider: liminal` (or `tools.liminal.url`, which adds the gateway beside
another provider) needs the `tenish-liminal` package installed on its own, and the
bundle fails to load without it. There are no entry points, so a new backend is a
change to daedalus itself.

### 2.3 LLM invocation

LiteLLM route strings only — no provider SDK imports in core. Per-task token
budget (`spend` / `remaining`; the engine fails the task with 702 when
`remaining()` reaches 0). There is no client-side circuit breaker in the LLM
client; only colleague asks have one.

Reasoning-model think traces are split out of the reply into
`LLMResponse.reasoning` — never shown as the answer (first dogfood finding,
DeepSeek R1 on vLLM). They will feed the visual builder's trace pane over SSE.

**The reply ceiling and the thinking budget (#240).** `model.max_tokens` (default 8192)
is the visible reply's ceiling: every provider requires an output cap, and this one bounds
cost and keeps a full reply inside `request_timeout` and the room's 180 s relay. Providers
count thinking against the same cap, so a reasoning-heavy turn could spend the whole
budget before the answer started: a one-line reply came back as `[reply truncated ...]`
twice on one day. `model.thinking` keeps the two apart. `LiteLLMClient` asks
`daedalus.llm.thinking_kwargs` once, at construction, for the kwargs to send and the
ceiling to send with them; every provider fact lives in the `_THINKING_ROUTES` table
above it and nowhere else. For Claude routes (`anthropic/`, `vertex_ai/claude*`,
`bedrock/anthropic*`), `on`, and `auto` on a 3.7-or-later id, send litellm's
`thinking={"type": "enabled", "budget_tokens": N}` with `max_tokens + N`; the pinned
litellm translates that for the models that take an effort level instead of a budget.
`off` sends nothing: it is "no thinking" where thinking is opt-in, and the model's default
where it always thinks (`disabled` is refused there). For OpenAI-compatible routes
(`openai/`, `hosted_vllm/`) `off` and `on` send `chat_template_kwargs.enable_thinking`
in `extra_body`, `on` with the raised ceiling; `auto` sends nothing. Routes the table does
not know are sent nothing. When a response finishes with reason `length`, the client logs
one INFO line (`reply truncated: model= max_tokens_sent= completion_tokens=
reasoning_tokens= thinking=`) so the cause is readable from the agent's log; the engine
still appends the truncated sentence to the reply, since a cut answer must not read as
complete. A tier entry carries both settings, so the ceiling is per deployment per tier.

### 2.3a What the model sees each task

`Agent._messages` builds the prompt for every chat task in two parts: a system prompt
without the clock or recalled rows, so a prompt cache can reuse it for the next task (#297),
and an opening on the newest user message that holds them. With no user message in the
history, the opening goes in the system prompt. The operator lanes (teach, knowledge, tool,
learnings) don't use it; learnings builds its own prompt, which names the day it summarises
instead of a clock line.

The system prompt is a stable block, then what can differ between two tasks (§2.3c).
The stable block:

1. **The persona** (`persona.md`), then the owners' `## Rules` when there are any.
2. **`## Skills`**, one line per assigned skill (``- `id` — summary``) and an instruction
   to call `skills.load(name)` before acting on one. It appears only when `tools.allow`
   admits `skills.load` (#63).

For a task whose tools are opened on demand (§2.3d), `## Services` ends the stable block:
one line per service the task could open. It is the same text whatever is open.

After it:

3. **`## What you always keep in mind`**, with `memory.weighted` (#315). Its rows move
   when one is saved or said again.
4. **`## Notices`**: what `pre_task` law hooks returned, and the Slack wake mode when
   the task came from Slack (#147). A hook whose notices differ per task changes this
   part of the system prompt for that task, and not the stable block.
5. **`## How messages reach you`**, saying that the sections below open the newest message.

Then, at the top of the newest user message:

1. **`## Clock`**, holding `Current time (UTC): <Weekday> <ISO 8601>`, e.g.
   `Current time (UTC): Wednesday 2026-10-14T11:38:14+00:00`, then
   `Yesterday: <Weekday> <date>` and `Past week: <Weekday> <date>, …` for the seven
   days before. It is read from the pod's clock when the task starts. Weekdays come from
   a fixed English list after converting to UTC, so the pod's locale doesn't change them.
   The past week is there so the model reads "last Tuesday" instead of counting back.
   A last sentence tells the model to write out today's date and weekday before reasoning
   about a relative date, and to name the dates of any search window it builds from one.
   Turns within a task re-send the same section, so the prompt cache still hits
   (#171, #173, #175, #181, #184).
2. **`## The person speaking`**, with `memory.weighted` only: what the agent kept from
   whoever sent the message (#315).
3. **`## What you remember`**: what memory recalled for this task, opened by a short note
   on what each kind of line is, then one line per row with where it came from:
   `(memory)` for the agent's own knowledge, or the source, date and link of a row from a
   recall source such as a diary (#265, #169). A row's later lines are indented.
4. **`## The message`**, then the sender's `(From …)` line when there is one, and their
   words. The first such heading is ours: one typed into this message comes after it, and in
   recalled rows and earlier turns a line reading as any of these headings gets a
   backslash (the claude-code engine writes earlier turns into the same prompt).

A task whose tools are opened on demand and that starts with services open ends its
system prompt with `## Services open now` (§2.3d).

The loop may add one note each when it withholds or drops tools: gated tools nobody can
approve (#105), a tool provider that refused by policy (#156), and every credentialed tool
when this task is itself an answer to a colleague (#149, tenishai/kobo#310): a consulted
agent answers from what it knows and what its skills say, keeps only tools whose provider
declares `knowledge_only`, and is told to name the tool it lacked and that the asker's
owner can request it. The lanes that fetch a credential on demand (cloudtrail, the github
broker, a liminal gateway call) refuse such a task as a second wall.

**The learnings lane** is a system task (`metadata.system_task: learnings`), sent by the
room, not a chat turn. It reads the last 24 hours of the conversation journal (kept 7
days) and replies with JSON candidate statements for the room's owner to approve.
Nothing is stored by daedalus. Each candidate's `said_by` must name the speaker whose own
turn holds its quote: a Slack sender as `<@U...>`, or `user` for a plain user turn such as
the room's own chat. A candidate that fails that check is dropped (#165). The lane runs
under the law layer: locked enforcement refuses it, and its reply goes through
`post_draft` (#142).

### 2.3b Engines

A task's turn runs behind an `Engine` seam (#104). The engine is chosen by
`--engine` / `DAEDALUS_ENGINE`, then by the engine of the model tier when `model.id`
names one, then defaults to `litellm`. An explicit engine that disagrees with the tier is
refused at load.

- **`litellm`** is daedalus's own loop (§2.3): checkpoints, budget, and the
  `on_exhausted`, `context_tokens` and `max_repeats` limits.
- **`claude-code`** runs Claude Code as the agent on Anthropic's Agent SDK
  (#108, extra `tenish-daedalus[claude-code]`; the runtime image ships it, #112). The
  bundle's tools reach it through an in-process MCP server, and every call still goes
  through the bundle's allowlist and gates. Its own built-ins are offered only when
  listed in `engine.claude_code.builtin_tools`; a built-in that needs permission is gated
  as `claude.<Tool>` (e.g. `match: "claude.Bash"`).

- **`pi`** runs pi as the agent in RPC mode (engines/pi.py, extra
  `tenish-daedalus[pi]` for bundles with tools). A gate extension shipped with daedalus
  holds every tool call until the engine answers; built-ins are gated as `pi.<tool>`, the
  bundle's tools are served over the loopback MCP bridge, and only the exact answer
  "allow" lets a call run.

What a bundle author needs to know about `claude-code`:
- **Claude Code approves some built-in calls itself**, such as read-only tools, what the
  permission mode auto-approves, and allow rules in the agent's own user settings. Those
  never reach our gates. Leaving a built-in out of `builtin_tools` is the only way to be
  sure it can't run.
- **Not honoured:** checkpoints and resume, `tools.on_exhausted`, `tools.on_truncated`,
  `tools.context_tokens`, `tools.max_repeats`, `tools.retry_malformed`, `tools.compact`
  (Claude Code compacts on its own), `model.thinking` (Claude Code chooses its own),
  `model.cache` (Claude Code places its own cache markers) and `tools.defer_over`
  (Claude Code is handed every tool, §2.3d).
  `tools.max_steps`, when set, becomes Claude Code's turn limit. `task_timeout` ends the
  run with no partial answer.
- **`model.sampling` and `model.sampling_by_thinking` are refused at load on a Claude
  `model.id`**, as under litellm, because recent Claude models reject these parameters.
  On any other `model.id` they are ignored. A claude-code tier in `tiers.yaml` that sets
  `sampling` or `sampling_by_thinking` is refused at load whatever its `id`.
- **`model.budget.per_task_tokens` is refused at load**, because a token budget can't
  stop a loop Claude Code runs itself.

Engines hold no policy: the allowlist, gates and approver live in `Agent`, so every engine
gets the same enforcement. `docs/arch/engines.md` has the details.

### 2.3c The prompt cache

A provider's prompt cache reuses the opening of a request only while that opening is the
same, byte for byte, as one it was sent a few minutes before. A request is read as the
tool definitions, then the system prompt, then the conversation, so anything that
changes early costs everything after it. The litellm engine keeps the opening still and
says where it ends:

- **The tool definitions are sent in name order**, whatever order the providers listed
  them in, so the same set of tools is the same text on every call and every task.
- **The system prompt is a stable block, then the rest.** The stable block is the
  persona, the owners' rules and the skills index (`Agent._stable_system`): it changes
  when the bundle does, or when the owners replace the rules. What the agent always
  keeps in mind, the Notices, the note on how messages open, and a note about withheld
  tools come after it.
- **Three markers on a request**, of the four a provider allows: on the last tool
  definition, on the stable block, and on the last message of the request. The first
  two let the next task reuse the tools and the stable block. The third lets the next
  model call of the same task reuse everything this call sent. For a model that takes
  markers the system prompt goes out as two content blocks, the stable one marked and
  the other not; joined, they are the same text. The lifetime is the provider's
  default, five minutes.

`model.cache` says whether markers are sent. `auto`, the default and what a bundle with
no key gets, sends them when the model id has `claude` in it. `on` sends them whatever
the id says: a gateway's label for a model often does not name it. `off` sends none. A
model that gets no markers still gets the stable order, which is what a server that
caches by prefix on its own needs. The claude-code and pi engines do not read the key:
the agent they run builds its own requests and places its own markers. It is handed the
system prompt as one text, with the stable block first.

Each `usage` event says what the opening of that request was, so a call that read
nothing from the cache can be explained: `prefix_hash` (the first 16 hex digits of a
SHA-256 over the tool definitions as sent and the stable block), and `tools_chars`,
`stable_chars` and `volatile_chars`, the sizes in characters of the tool definitions,
the stable block and the rest of the system prompt. The event never holds prompt text.
Two calls with the same hash sent the same opening, so a miss between them was not
caused by what daedalus sent (the entry had expired, or the cause is past the
runtime). A different hash says the opening changed, and the sizes say which part.
Only the litellm engine has these events. Under claude-code and pi, daedalus does not
see the requests the agent sends, so there is no opening for it to report.

### 2.3d Tools opened on demand

An agent behind a tool gateway can be allowed hundreds of tools, and a request carries
every definition whether the task needs it or not. `tools.defer_over` sends a
service's definitions only once the model asks for them. It is off unless the bundle
sets it, and it is the litellm engine's: the claude-code and pi engines hand the agent
they run every tool, as before.

- **What waits.** A service is the server prefix a tool's name carries (`github` for
  `github.pr_view`). Only tools from a provider that says so can wait: a tool gateway
  (`tools.gateway`, `tools.liminal`) and stdio MCP servers (`tools.provider: mcp`). The
  agent's own tools (the built-in groups, skills, memory, the sidecars) are always
  sent. When those providers list more tools than `tools.defer_over` between them,
  the task's tools are split; at that many or fewer, every definition is sent.
- **What the model is sent.** The tools that do not wait, then one built-in,
  `tools.open`, which takes `{"services": [...]}` and whose list of names is every
  service of the task. The system prompt's stable block ends with `## Services`: each
  service and the line the bundle gives it in `tools.services`, so the model can tell
  what to open. The model calls `tools.open`, and the service's definitions are in the
  tool list from its next step. They are sent after `tools.open`, by service name and
  then tool name, whatever order they were opened in.
- **How long a service stays open.** For the conversation, in the running process: the
  next message of the same conversation starts with it open. A turn may open as many
  as it needs; when the next turn starts, the four used most recently stay open. A
  restart closes them all, and the model opens what it needs again.
- **A task that starts with services open.** `## Services` says a service's tools wait
  until it is opened, and it cannot say which are open: it is in the stable block. So
  a task that starts with services open, from an earlier turn or from the router
  below, gets a note at the end of its system prompt, `## Services open now`: their
  names, that their tools are in the tool list already, and not to open them again.
  Without it a model spends its first step opening a service that is open. The note
  is written once, before the first model call, and is not changed during the task: a
  service the model opens later is in its own `tools.open` result, and a change to
  the system prompt between two steps would cost the cache every message of the task.
- **A call to a tool that is not open.** A model can know a tool's name from earlier
  in the conversation or from a skill. The call opens the service and runs; the model
  gets the tool's result.
- **What the agent may call does not change.** `tools.allow`, the gates and
  `tools.bind` are applied to the whole listing before it is split, so a tool the
  agent may not call is in no service, and every call goes through the same checks
  whether or not its service was open. `tools.open` runs nothing and needs no entry
  in `tools.allow`.
- **The prompt cache.** The cache marker on the tools sits on `tools.open`, so the
  tools that are always sent, and the stable block with its list of services, are the
  same bytes whatever is open. On a `usage` event `prefix_hash` and `tools_chars` then
  cover the tools up to and including `tools.open`, and `opened_chars` is the size of
  the open services' definitions. The call after a service is opened reads the
  always-sent tools from the cache and pays for what follows them once.

`model.helper` names a second model, on the same endpoint and key as `model.id`, for
the short questions the runtime asks beside a task. With tools opened on demand it is
the router. While the task reads its memory, the helper is shown the `tools.services`
lines, the first 1,500 characters of the newest message and the exchange before it,
and answers with a JSON list of at most three services. Those are open before the
first model call, which saves the step in which the model would have opened them.
The task waits for the answer for `tools.router_timeout` seconds from when it asked
(default 3; 0 turns the router off). An answer that is late, fails or holds no list
opens nothing, and the task goes on as it would with no router. Only service names
are taken from the answer, and only names of services the task could open itself;
none of its text goes into the prompt; the note on what is open names the services
it opened. The router needs `tools.defer_over`,
`model.helper` and at least one line in `tools.services`. Its call is a `usage` event
with `kind: router` and the helper's model id, apart from the task's own totals.

The memory filter (`memory.filter`) asks `memory.filter_model` when the bundle names
one, then `model.helper`, then `model.id`. A tier word is not a helper: the bundle
fails to load.

### 2.4 Transports

A transport turns an external medium into Tasks and renders Task updates
back. Persona constant, transport variable:

- **cli** — `daedalus chat ./prudence` REPL; also `daedalus run` one-shot for CI.
- **a2a** — FastAPI: serves `/.well-known/agent-card.json`, accepts
  `message/send` and returns the finished task; `GET /events` streams the trace.
  This is the cabal-facing face.
- **slack** — Socket Mode. Carries the hard-won lessons as *requirements*:
  dedupe on `(channel, ts)`, thread-state store, reaction lifecycle
  (👀 → ✅/❌), graceful degradation when tokens are absent, reconnect
  supervision. Clean-room implementation.

  Every `kind: slack` block folds into **one** transport: Socket Mode
  load-balances each event to exactly one open connection per app, so a
  second transport on the same app token is a coin flip, not a second
  channel. Its reach is the union of the `channel` values those blocks
  name — **and naming none is the default**: an empty allowlist answers in
  every channel the app has been invited to, because inviting the app is
  already the human act that grants the reach and re-typing the ID is the
  same permission asked for twice (2026-09-23). Boot says which regime is
  in force, with the wake mode (`(slack listening in C1, C2, on @-mention)` vs
  `(slack listening in every channel the app is invited to, on every message)`). In channels and private groups the
  block's `wake` mode decides what is answered (2026-10-06): `mention`, the
  default and the 2026-08-31 rule (only an `app_mention`, or a plain message
  that mentions this bot); `thread` (a mention, then every reply in a thread
  the bot was asked in at the top, so a conversation continues without
  re-tagging, while a mention buried in someone else's thread adopts
  nothing); or `channel` (every message, for an agent whose job is the
  channel). `SLACK_WAKE_MODE` in the environment overrides the bundle, which
  is how a room sets it per agent. The mode is stamped on each Slack-born
  task and becomes a prompt notice, so the model knows which messages reach
  it instead of guessing (it cannot see the app's event subscriptions, so the
  manifest has to match the mode). Followed threads live in memory: after a
  restart, a `thread`-mode agent answers an old thread only when mentioned,
  and only a new thread started with a mention is followed again. In
  `mention` and `thread` mode alike, a thread whose last turn ended with an
  `ask.person` question (#312) takes the next reply from the person asked
  without a mention, wherever in the thread the agent was asked; only that
  person, only until they answer, and not across a restart. DMs
  keep full delivery in every mode, and
  subtypes/duplicates are still dropped, except the two Slack puts on a
  person's own message: `file_share` (it carries an upload) and
  `thread_broadcast` (a thread reply also sent to the channel). Those go
  through the wake rule like any other message. A bot's message is dropped too, with
  one exception: another Slack app's `app_mention` of this agent wakes it, so
  one agent can ask another in a channel. `SLACK_BOT_MENTIONS` sets what that
  mention may do: `knowledge` (the default) runs the turn as a colleague's ask,
  with knowledge-only tools and no borrowed credential, because some apps post
  words an outsider wrote; `full` gives it the tools a person's mention gets;
  `off` drops it. The agent's own words never wake it, a bot's words are
  labelled as a program's in the thread's history, a person's turn names who
  sent it and where (the prompt shows `(From Name <email>, in #channel.)` as the
  first line of their words, from users.info read once an hour per person and conversations.info
  once an hour per channel; `Name <@U...>` without `users:read.email`, `<@U...>`
  when users.info cannot be read; `in a direct message` or `in a group message`
  for a DM, `in <#C...>` when the channel cannot be named; the law hooks and
  recall still get the person's words alone), and two bounds end a loop:
  three bot-woken turns in a row per thread (a person speaking to the agent
  there starts the count again) and thirty an hour per sending app. A reaction
  wakes the agent only when `SLACK_WAKE_EMOJI` names its emoji (comma-separated;
  unset, reactions are dropped as before). It rides beside the wake mode: a
  named emoji added to a message in a channel the agent is in asks the agent
  about that message, the person who reacted is the requester, and the answer
  lands in that message's thread. The rest is fixed: a removed reaction never
  wakes it, one message wakes it once per emoji however many people add it,
  its own reactions never do, a program's reaction is treated the way a
  program's mention is (same setting, same bounds), and people's reactions
  start at most sixty turns an hour. A reply is a streamed message
  (`chat.startStream`): the agent's tool calls and recalls appear as progress
  lines under it while it works, and it becomes the answer in place; where
  streaming is refused, the hourglass placeholder path remains. Widening *where* does change
  where an approval could be asked for: tier-2 reaction approvals follow the
  channel of the latest event. So an open transport keeps tier-2 **closed**
  (`DenyAll`) and says so at boot (2026-09-24). Who may approve is a second,
  separate setting: `approvers: [U012ABC, ...]` (Slack user ids) on a
  `kind: slack` block, unioned across blocks. Reaction approvals are wired
  only when the transport has both a `channel` allowlist and `approvers`;
  with either missing, tier-2 stays `DenyAll` and boot says which. `approvers` is
  transport-wide, not per channel: the lists are unioned and apply in every
  channel the approver follows. The requester does not approve their own
  request, even when listed, so a gate needs a second person, unless the
  requester is the only listed approver: a solo operator approves their own
  actions, as `daedalus chat` does at the terminal. The requester is carried
  per task (a contextvar set when a Slack message starts the task), so this
  self-exclusion covers Slack-originated requests only: a gate reached from
  a2a, the cli or a colleague agent has no known requester, nobody is
  excluded, and any listed approver may approve. An empty `approvers: []` is
  the same as none.
  Denials (a ❌) count from anyone in the channel. DMs are admitted without
  regard to the channel allowlist, and the approver retargets to the DM. In a
  1:1 DM (`im`) only the requester is present, so a gate there is denied in
  practice unless the requester is the only listed approver; a group DM
  (`mpim`) can include another listed approver, who may approve there.
  A `channel` key whose value is empty
  (a `${VAR}` set but empty; an unset one already fails in `Bundle.load`)
  fails boot rather than reading as open. Mixed blocks
  resolve open. Tier-3 escalations go wherever `approvals.escalation.route`
  says (`slack:<channel>` for Slack), never to the first named channel.

  **Direct messages bypass the channel allowlist, by design.** An `im`/`mpim`
  event is admitted whatever `channel` lists: DMs are full-delivery (the
  tagged-only rule is for channels), and Slack delivers them only to an app a
  user chose to message. The consequence for a bundle author: with DMs on,
  any workspace member who can DM the app reaches the model and the tools the
  bundle allows, and the tool ceiling is the only limit. There is no per-user
  allowlist (tenishai/daedalus#87 left that as a feature decision). The shipped
  `docs/slack-app-manifest.yaml` does not subscribe to DM events, so this is
  opt-in: it applies only when the Slack app is given `message.im` or
  `message.mpim` and the matching history scopes.

  The read-only companion, `tools.slack_read`, takes the same three-state
  shape: the block absent is **off**, `channels: []` is **on with no
  allowlist** (every invited channel, with Slack's own `not_in_channel` as
  the refusal), and `channels: [C012ABC]` is on and exactly those. Boot
  prints a line when the lane is open, because a bundle that wrote
  `channels: []` before 2026-09-23 got the lane off and now gets it on.

  What the agent can do in Slack besides answer (2026-11-14) needs no block of
  its own: a `kind: slack` transport block adds the `slack_actions` sidecar,
  which lists nothing until the bot token is set and whose four tools pass
  through `tools.allow` like any other. `slack.post_message` posts in the
  conversation the task was asked in or in another channel (there it names
  who it is sent for); `slack.offer_choices` posts a question with buttons, or
  a menu past five choices; `slack.pins` and `slack.bookmarks` add, remove and
  list. A tool given no channel acts where the task was asked (a contextvar
  set beside the requester); the blocks' `channel` allowlist is also the list
  of other channels the tools may reach, and the conversation itself always
  passes. The sidecar is not `knowledge_only`, so a turn a program asked for
  never has it. A click and a slash command are interactions, not events:
  `interactive` / `slash_commands` requests over the socket, a `block_actions`
  or `slash_command` body at `POST /slack/events` over HTTP, deduped on
  `trigger_id`. A click is answered only on choices this runtime posted (the
  block id says so, and each element's value is the choice's own words, so an
  offer keeps no state): the first pick rewrites the message to say who chose
  what and runs as that person's next message in the thread. A slash command
  has no message of its own, so the agent posts one saying who asked what and
  answers in its thread; what stops it is told to that person alone. It is
  answered only in a conversation the agent is in (`conversations.info`),
  since the token could post in any public channel; `SLACK_COMMAND_PUBLIC=on`
  lifts that for public channels. Both are a person's act and get a person's
  tools.

FastAPI stays at the edge: nothing below a transport imports it.

## 3. Approvals — three tiers

1. **Ceiling** (static, tier 1): the `tools.allow` list is enforced at both
   tool-listing and tool-call time — the model never sees tools it can't call,
   and a hallucinated name can't bypass scope. Runtime context may *narrow*
   the ceiling, never widen it. Malformed policy fails closed.
   `approvals.ceiling.exec` is checked once, at load: without `true`, a bundle
   that configures `tools.builtin.exec` fails to load. `approvals.ceiling.write`
   and `approvals.ceiling.hosts` are parsed but not yet enforced anywhere.
2. **Gates** (tier 2): a matched operation is first turned into a plan,
   `{tool, arguments, require}` with the call's full arguments (agent.py),
   and nothing is masked: the Slack approver posts the arguments verbatim,
   so a gate on a tool that takes a secret shows it to the approval channel.
   The `Approver` decides: `CliApprover` asks at the terminal,
   `SlackReactionApprover` waits for a reaction from a listed approver, and
   the default `DenyAll` refuses, so with it a matched tool is withheld from
   the model altogether (`_unapprovable`, #105). On a yes the tool runs for
   real. Nothing runs in dry-run, no diff is rendered, and no approver defers
   to a pull request; `require` travels in the plan but nothing reads it.
3. **Escalation** (tier 3): a task the runtime can't finish (a deadline, a
   down tool provider, an engine error) ends `failed` with reason 704 in its
   metadata, and the transport carries it to a human: Slack replies with the
   escalation, cabal reads the reason code. Nothing parks a task on its own: the
   one way a task ends `input-required` is an agent calling the reserved
   `ask.person` tool (`tools.builtin.ask`, #312), which ends the turn with reason
   700 and the question as the reply. The answer arrives as a new message on the
   same task (a Slack thread reply, an a2a `taskId`), which runs a normal turn
   with the history.

**Approver routing is process-wide, by design.** The approver is an agent
collaborator, not a transport property: when a Slack transport is serving
**and has both a `channel` allowlist and `approvers`** (§2.4), it upgrades a
still-default (DenyAll) approver to reaction approvals — so a gated call
arriving via a2a or cli also posts its plan to Slack. A bare `- kind: slack`
block, or one without `approvers`, leaves tier-2 denied.
*Approvals flow to where the humans are.* An explicitly wired approver is
always respected; headless agents with no human-bearing transport keep
DenyAll and fail closed. (Decided 2026-07-06 after the visual builder's canvas
surfaced the interplay; documented rather than "fixed" — it is the correct
behavior, arrived at by accident.)

There are no secrets-hygiene primitives in core: nothing masks values in a
plan, an approval message or a log line, and nothing refuses a placeholder.
The one redaction is the a2a `/events` trace, which replaces tool arguments,
results and reasoning text with their length unless `DAEDALUS_TRACE_CONTENT=1`
(transports/a2a.py).

## 4. The visual builder (companion project)

Interface Builder for agents. Svelte 5 frontend, FastAPI backend, separate
project, talks to daedalus over a local API.

| NeXTSTEP concept | Visual builder |
|---|---|
| Palette | personas, models, transports, tool handlers, memory stores, approval policies, sibling agents |
| Canvas + outlets/actions | the agent's object graph; drag connections (memory → store, escalation → channel, tool → allowlist) |
| Inspector | attribute panel per component: model params, budgets, TTLs, gate patterns |
| The nib | the agent bundle — GUI reads/writes `agent.yaml` + card + persona; runtime "freeze-dries" it |
| Test mode (⌘R) | run the bundle in-place: chat pane + live trace pane fed by the runtime's SSE event stream |
| Live wiring (later) | connect to a running cabal, introspect its registered agents, edit and hot-reload |

The GUI writes nothing but bundle files — every canvas is reproducible from
the directory, diffable in git, reviewable in a PR. That is the whole trick.

## 5. Testing strategy

- **Fakes for every Protocol** (`tests/fakes.py`): scripted LLM, in-memory
  transports, recording approvers. No network in unit tests.
- **Golden bundles**: example bundles under `tests/golden/` loaded and
  round-tripped (load → serialize → identical), doubling as docs.
- **Contract tests** pin the public API surface.
- **Approval-path tests are adversarial**: hallucinated tool names, ceiling
  widen attempts, malformed policies — all must fail closed.

## 6. Phasing

This is the original 2026-07 plan, not what shipped; the version numbers below do not match the releases.

| Phase | Deliverable |
|---|---|
| 0 | this doc reviewed; repo created (tenishai/daedalus) |
| 1 (v0.1) | bundle spec + loader, core runtime, LiteLLM loop, cli transport, `daedalus create/run/chat`, fakes + goldens |
| 2a (v0.2) | tool loop, direct MCP `ToolProvider`, approvals tiers 1–2 |
| 2b (v0.2) | techne extra, checkpoints + budget |
| 3 (v0.3) | a2a transport + card serving, slack transport + tier-3 escalation, liminal extra |
| 4 (v0.4) | visual builder: bundle editor (palette/canvas/inspector) + test mode over SSE |
| 5 (v0.5) | visual builder live wiring against a running cabal |

## 7. Open questions — resolved 2026-07-02

- **Team memory: half now, half later.** (Superseded: the outbox was never built.
  `memory.team` accepts only `none`; team egress goes through `techne.api.publish`.) techne 0.8.0 ships the egress half —
  the sync outbox with a pluggable `SyncAdapter` Protocol (entry-point
  extensible). The v0.2 techne extra therefore wires personal memory *and*
  optionally enables the outbox so curated knowledge ships to a team store.
  Read-through team recall waits for techne to grow that seam
  (the `teammem` relocation) rather than daedalus guessing it.
- **Card signing: deferred to v0.3**, when the a2a transport lands. Identity
  without dispatch doesn't need signatures; adopt cabal's JWS approach then.
- **Visual-builder test mode: spawn-and-attach.** The GUI spawns `daedalus run` and
  attaches to its SSE stream — what you test is exactly what ships.

## 8. The cabal wire contract — discovered 2026-07-06 (v0.5 scoping)

Read from cabal @ `c8614d9`; what §7 deferred to "the cabal integration
round" resolved differently than assumed:

- **Cabal dispatches to peers via `POST <endpoint>/a2a/tasks` with a bare
  A2A Task envelope** (`broker/router.py _dispatch_remote`) — not JSON-RPC
  `message/send`, which is inbound-only on cabal's side. The a2a transport
  therefore serves both surfaces: JSON-RPC for spec callers, `/a2a/tasks`
  for a dispatching cabal. Metadata (`cabal_trace_id`, ...) rides through
  verbatim and returns in the response envelope.
- **Card signing is NOT on cabal's dispatch trust path.** Graduation
  (`POST /admin/persona/{name}/graduate`) accepts an empty card, and the
  router never verifies cards when dispatching. Trust is the **caller's
  bearer JWT**: RS256, `iss=cabal-core`, `aud=` the peer's federation
  audience, verified against cabal's JWKS. The a2a transport's opt-in
  `auth` block (jwks_url / issuer / audience) implements the peer's half.
  JWS card signing stays deferred until something actually verifies it.
- **Reason codes are dual-keyed.** Cabal reads
  `metadata["cabal_reason_code"]` (`core/a2a/codes.py`) — same 700/701/702/
  704 taxonomy; 703 was absent in cabal's taxonomy when read (2026-07-06). `Task.reply`
  writes `daedalus_reason_code` and `cabal_reason_code`; the reader prefers
  ours and falls back to cabal's.
- **The bundle shape is published.** `docs/bundle.schema.json` is the
  canonical agent.yaml contract for non-Python consumers (cabal's bundle
  reader, editors), emitted from `AgentSpec` via `daedalus schema` and
  drift-pinned by tests — the runtime controls the shape. the visual builder keeps
  validating through `AgentSpec` directly; per-transport extras (port,
  channel, auth) stay open, and unknown top-level fields load with a
  warning, never silently.

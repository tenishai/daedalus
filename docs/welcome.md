# Welcome to daedalus

daedalus turns a directory into a running agent: a persona, an A2A agent card and an
`agent.yaml` wiring file. It loads that bundle, runs each turn on a model, and serves the
agent over a terminal chat, an A2A HTTP endpoint or Slack, with tool allowlists and
approval gates around every tool call.

This guide is written for an agent explaining daedalus to its human. It ships inside the
package, so `daedalus guide welcome` prints the copy that matches the installed version.

## Where it fits

daedalus runs on its own. Its base dependencies are pydantic, pyyaml, click and litellm;
every tenish project below is optional.

- **techne** (optional): personal memory. `memory.personal: techne` recalls from and
  commits to a techne store. Needs the `techne` extra.
- **liminal** (optional): tool gateway. `tools.provider: liminal`, or `tools.liminal.url`
  beside another provider, reaches liminal's tools over MCP. Needs the `tenish-liminal`
  package installed on its own; there is no daedalus extra for it.
- **cabal** (optional): orchestration. cabal sends tasks to the a2a transport with JWTs it
  mints, and its switchboard is what `tools.provider: colleagues` talks to.
- **kobo** (optional): composes bundles and drives the operator lanes (teach, knowledge,
  tool, learnings) through cabal.

Nothing in daedalus imports cabal or kobo; they call it.

## What it can do for you

- **Make an agent in one command.** `daedalus create prudence` writes `agent.yaml`,
  `persona.md` and `agent-card.json`. Edit the persona, then `daedalus chat ./prudence`.
- **Talk to it locally.** `daedalus chat <bundle>` is a REPL. A human is present, so
  tier-2 gates ask at the terminal.
- **Get one answer from a script or CI.** `daedalus run <bundle> -m "text"` prints the
  reply and exits 1 if the task failed. A `[usage]` line with token counts goes to stderr
  after each run.
- **Serve it.** `daedalus run <bundle>` serves every transport in `transports:` (a2a,
  slack). `-v` traces tool calls, results, reasoning and model resolution.
- **Give it tools without code.** Built-in read-only file tools, a command runner, MCP
  servers, a liminal gateway, colleague agents, and room brokers for GitHub and Jira, all
  set in `agent.yaml` and filtered by `tools.allow`.
- **Validate a bundle in an editor or another language.** `daedalus schema` prints the
  agent.yaml JSON Schema; the repo commits it as `docs/bundle.schema.json`.
- **Teach it skills.** `skills/<id>/SKILL.md` files are listed in the system prompt and
  loaded on demand with the `skills.load` tool (allow it in `tools.allow`). Memory then
  holds a short card per skill, so recall can say which skill fits a question without
  pasting the whole skill into every prompt.
- **Give it rules it always follows.** `guardrails.md` holds one rule per line, and every
  task's system prompt carries them right after the persona. An operator can replace the
  list on a running agent; the next task uses it, with no restart. Rules guide the model.
  To make sure something never happens, use the allow list, a gate or a law hook.

## Options

### Engine: litellm, claude-code or pi

The operator picks the engine with `--engine` or `DAEDALUS_ENGINE`, never the bundle; the
same bundle must run either way. A model tier can also name the engine (below).

- **`litellm`** (default): daedalus's own loop, over any model litellm routes (Anthropic,
  OpenAI-compatible endpoints such as vLLM or ollama). Reach for it when: you want
  checkpoints, token budgets, `on_exhausted`, `context_tokens` and `max_repeats`, or a
  self-hosted model.
- **`claude-code`**: Claude Code is the agent, on Anthropic's Agent SDK. The bundle's
  tools reach it through a loopback MCP server inside the daedalus process, so the
  allowlist and gates still apply. Reach for it when: you want Claude Code's own loop and,
  if you list them in `engine.claude_code.builtin_tools`, its built-ins (Read, Grep,
  Bash). Cost: checkpoints, `on_exhausted`, `on_truncated`, `context_tokens`,
  `max_repeats`, `retry_malformed`, `compact` (Claude Code compacts on its own),
  `model.thinking`, `model.cache` and `tools.defer_over` are not honoured. `model.sampling` and `model.sampling_by_thinking`
  are refused at load on a Claude `model.id` and ignored on any other; a claude-code
  tier in `tiers.yaml` may not set sampling at all.
  `model.budget.per_task_tokens` is refused at load. Claude Code approves some built-in
  calls itself (read-only ones, its permission mode, the agent's own allow rules)
  without reaching daedalus's gates.
  Leaving a built-in out of `builtin_tools` is the only way to be sure it can't run.
  Claude Code gets only the basics (PATH, HOME, user and shell, locale, TZ, temp dir,
  terminal, proxies, CA bundles), its login variables (`CLAUDE_CODE_OAUTH_TOKEN`,
  `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_BASE_URL`, `CLAUDE_CONFIG_DIR`) and
  the variables `engine.claude_code.env` names, such as `GH_TOKEN`, plus
  `DAEDALUS_ENGINE_CHILD` and the SDK's own variables (`CLAUDE_AGENT_SDK_*` and the few it
  sets itself), so daedalus's own secrets stay out of its commands. With no Claude Code CLI to
  run and no `engine.claude_code.binary`, the turn fails rather than start one unwrapped. Needs the `claude-code` extra.
- **`pi`**: pi (the `pi` coding agent, a Node CLI: `npm install -g
  @earendil-works/pi-coding-agent`, Node 22.19 or later) is the agent, in RPC mode. A gate
  extension daedalus ships holds every tool call until daedalus answers, so nothing pi
  runs skips the gates: its built-ins, offered only when listed in
  `engine.pi.builtin_tools`, are gated as `pi.<tool>` (`match: "pi.bash"`), and the
  bundle's own tools reach it over a loopback MCP server and go through the allowlist and
  gates as usual. Nothing from the working folder loads (no AGENTS.md, CLAUDE.md or
  `.pi/`). Set `engine.pi.provider` and `engine.pi.model` (or `model.id`) to a model in
  pi's `models.json`, and `engine.pi.agent_dir` to keep the operator's own pi config out.
  pi gets only the basics in `engines/pi.py`'s `_BASE_ENV` (PATH, HOME, user and shell,
  locale, TZ, temp dir, terminal, proxies, CA bundles) and the variables `engine.pi.env`
  names, such as the key pi's `models.json` reads, so daedalus's own secrets stay out of
  pi's commands. Behind a TLS-intercepting proxy, commands that ignore `SSL_CERT_FILE`
  need their own variable listed there: `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`,
  `GIT_SSL_CAINFO`.
  Not honoured, as for claude-code: checkpoints, `on_exhausted`, `on_truncated`,
  `context_tokens`, `max_repeats`, `retry_malformed`, `compact`, `model.thinking`,
  `model.cache` (pi places its own cache markers) and `tools.defer_over`;
  `model.budget.per_task_tokens` is refused at load. `tools.max_steps` counts pi's turns.
  Needs the `pi` extra when the bundle has tools.

### Model: a model id or a tier

`model.id` is a litellm route string (`anthropic/claude-sonnet-4-5`, `openai/<name>`) or
one of the tier words `fast`, `balanced`, `best`. A tier is looked up in the YAML file
named by `DAEDALUS_TIERS`, which maps each tier to an engine, a model and its limits once
per deployment, `max_tokens` and `thinking` among them, so a deployment raises the reply
ceiling for every bundle on a tier (16384 for a reasoning model, say) without an edit to
the bundles. Reach for a tier when: the same bundle runs in several deployments with
different models. Cost: with no tiers file, or a tier the file doesn't offer, the bundle
refuses to load; an `--engine` that disagrees with the tier's engine is refused too.
`model.api_base` and `model.api_key_env` point at an OpenAI-compatible endpoint.

### Tools

`tools.provider` picks one primary provider:

- **`none`** (default): no remote tools. Reach for it when: the agent only talks, or uses
  built-ins and sidecars.
- **`mcp`**: stdio MCP servers listed in `tools.servers`, named `server.tool`. Reach for it
  when: an MCP server already does the job. Needs the `mcp` extra.
- **`liminal`**: the liminal gateway at `tools.liminal.url`. Reach for it when: tools and
  their credentials should live in a gateway, not in the agent. Needs `tenish-liminal`.
- **`colleagues`**: `colleagues.list_colleagues` and `colleagues.ask_colleague` against a cabal switchboard at
  `tools.colleagues.url`. Reach for it when: this agent should ask other agents. An agent
  answering a colleague's question answers from what it knows and its skills: it is offered
  no credentialed tools for that task, cannot ask onward, and says which tool the answer
  would need so the asker's owner can request it.

Built-in groups, under `tools.builtin`, stack beside the provider:

- **`files`** (`roots: [...]`): `files.read`, `files.list`, `files.search`, read-only and
  confined to the roots. A root that is `/`, at or under `/proc`, `/sys`, `/dev`, `/run` or
  `/etc`, `$HOME` or above it, or inside `$TECHNE_HOME` fails the bundle at load.
- **`exec`**: `exec.run`, an argv command in the agent's workspace with an optional
  `commands` allowlist, a timeout and capped output. Loads only with
  `approvals.ceiling.exec: true`. Cost: the command runs as the agent's user and network
  egress is not controlled, so it is not a sandbox for untrusted code.
- **`ask`**: `ask.person`, which ends the turn as a question to a person: the task ends
  `input-required` (reason 700) with the question as its reply, and the person's answer
  continues it. In a Slack channel that answer needs no mention, whatever the wake mode.
  Offer it with `tools.builtin.ask: {}` and list `ask.person` in `tools.allow`.
  Not offered for a colleague's task.

Sidecar blocks also stack beside the provider when configured: `github` and `jira` (room
brokers), `cloudtrail` (needs the `aws` extra), `slack_read`, and `liminal.url` when
liminal is not the primary. A `kind: slack` transport block adds `slack.post_message`,
`slack.offer_choices`, `slack.pins` and `slack.bookmarks` once the bot token is set. `audit_trace` adds one tool, `audit.trace`, that runs an
access-provenance audit in a fixed order over the agent's own `cloudtrail`, `slack_read`
and gateway issue-tracker tools; it needs those two blocks on. `tools.gateway.url` adds a tool gateway that speaks plain MCP (agentgateway, or any other): the agent signs in with its own identity token, read from `tools.gateway.token_file`, and the gateway decides which tools it may list and call. Reach for it when: the tools and their credentials live behind a gateway that is not liminal. It needs no extra, and if the gateway does not answer the agent starts with its other tools.

`tools.allow` is the ceiling: fnmatch patterns, and an empty list means no tools at all.

### Approvals: three tiers

1. **Ceiling.** `tools.allow` is checked when tools are listed and again at call time, so
   the model never sees a tool it can't call.
2. **Gates.** `approvals.gates: [{match: "github.open_pr"}]` sends a matched call, with
   its full arguments, to an approver. `chat` asks at the terminal; Slack asks by reaction
   from a listed `approvers` user; headless `run` and a2a deny, and a tool that would always
   be denied is withheld from the model. Reach for it when: a tool should run only after a
   person says yes. Cost: arguments are shown verbatim, secrets included.
3. **Escalation.** A task the runtime can't finish (deadline, provider down, engine error)
   ends failed with reason 704, and the transport carries that to a human:
   `approvals.escalation.route` (`slack:<channel>` for Slack), or cabal reads the code.

`approvals.ceiling.write` and `.hosts` are parsed but enforced nowhere.

### Transports: cli, a2a, slack

- **`cli`**: always available through `daedalus chat`.
- **`a2a`**: an HTTP endpoint (default `127.0.0.1:9200`) serving the agent card and taking
  tasks; this is what cabal calls. Needs the `a2a` extra. Auth: add
  `auth: {jwks_url, issuer, audience}` to verify cabal-minted JWTs on the POST routes and
  `/events`; `auth.operator_subs` (default `["operator:*", "service:kobo"]`) says who may
  use the operator lanes. Without `auth` the boot line says NO AUTH, and off loopback a
  warning goes to stderr. Reach for it when: other services or agents send it work.
- **`slack`**: with `SLACK_BOT_TOKEN` and `SLACK_APP_TOKEN`, Socket Mode. With the bot
  token alone, no socket: Slack's events arrive at `POST /slack/events` on the `a2a`
  app, forwarded by a relay that proves itself with the `X-Kobo-Relay-Secret` header
  matching `SLACK_RELAY_SECRET` (so the bundle needs an `a2a` block too). The boot
  line says which way in is active. `channel` limits where it answers (none listed =
  every invited channel), `wake` is `mention`, `thread` or `channel`, and `approvers`
  lists who may approve gates. Reaction approvals are wired only with both a `channel`
  allowlist and `approvers`. Needs the `slack` extra. Reach for it when: the agent's
  users are in Slack.

### Memory

- **`memory.personal: none`** (default): no recall. The agent still runs.
- **`memory.personal: techne`**: recalls up to five entries from the agent's own techne
  knowledge into each prompt, plus up to five from the team pool when a recall source
  such as techne-archivist-sync is installed. At the end of each task it publishes knowledge
  carrying one of techne's `archivist_publish_tags`; with that list empty, the default,
  nothing leaves the agent. `memory.home` sets the store directory and its config.yaml;
  without it the store is techne's own default (`$TECHNE_HOME`, else `~/.techne`), so set
  one or the other whenever more than one agent shares a host. Reach for it when: the
  agent should remember across conversations, or kobo will teach it. Needs the `techne`
  extra.
- **`memory.recall_sources`** (with `memory.personal: techne`): names of installed techne
  recall sources the agent may also consult, e.g. `[daffyne]` for a transcript diary
  mounted beside `techne.db`. They are added to techne's `recall.allowed_sources` in
  memory at every load; nothing is written to the volume. Recalled rows keep their date
  and `file:line` anchor. Reach for it when: the agent should answer from the operator's
  own past sessions. Needs the `diary` extra; `daedalus guide diary` walks through it.
- **`memory.record_turns: true`** (with `memory.personal: techne`, off by default): after
  each completed task the agent writes that turn into its own techne store: what each
  person said and who said it, each tool call with its arguments and result cut to a
  bounded length, and the reply. One techne session per conversation, kept open, with
  techne's threads kept current after every turn. techne redacts credentials at the
  write, and the value of a secret said in a sentence ("the password is ...") is
  taken out before it. Nothing recorded this way leaves the agent, and recording makes no model call.
  A failed write is logged and the task still completes. A Slack thread recorded this
  way continues after a restart however old it is: the transport reads it back from
  the store on its next reply, where the seven-day conversation journal alone forgets
  it after a week. The journal is still written. Reach for it when: the agent should
  keep a record of its conversations that outlives the journal.
- **`memory.remember: true`** (with `memory.personal: techne`, off by default): adds
  the `memory.remember` tool. When a person says "remember that ...", the agent keeps
  the statement in its own techne store at once, at techne's top confidence, with who
  said it (the transport's id for the person, never a name the model supplies) and
  which conversation it was said in. The store is checked first: the same statement
  said again confirms the row it already has instead of adding another, and one kept
  as a lower-confidence guess is raised. Saving makes no model call, and there is no
  queue and nothing to approve. A password, key or token in the statement is left
  out of what is kept, and the agent is told so. List `memory.remember` in
  `tools.allow`, as for any
  tool. Another agent or app can ask for a thing to be kept too: it is kept under
  that program's own id, marked as a program's words, and never at the top weight.
  The agent knows a person by every id it has seen for them (a chat member id and an
  email are one person) and by name when the transport gives one. Reach for it when:
  people should be able to teach the agent in the conversation they are already in.
- **`memory.weighted: true`** (with `memory.personal: techne`, off by default): the
  agent reads its memory by weight, inside fixed ceilings. What it keeps at techne's
  top confidence (what people asked it to remember, what was confirmed) is in every
  prompt, whether or not a search for the message would have found it. What the
  person speaking told it earlier, small talk included, is in that person's prompt
  and nobody else's. The search for the message runs as before, with long rows cut
  and marked, and a low-confidence row that names other people is left out. The
  three parts are held to 2,000, 600 and 4,000 characters, so the prompt does not
  grow with the store. No model call is added. Reach for it when: the agent should
  know what it was told without being asked the right question.
- **`memory.lookup: true`** (with `memory.personal: techne`, off by default): adds
  the `memory.lookup` tool. When a person points at something from before ("what did
  we say about monitor A two days ago?"), the agent looks it up by topic, by a window
  of days, or both. It finds what the agent kept and, with `memory.record_turns` on,
  what was said in earlier conversations: the person's message and the reply, with
  the day and time. A person is shown only conversations they took part in, and who
  is asking comes from the transport, never from the model. A window is read by its
  days first, so a busy week since does not push an older day out of reach. The
  answer is held to about 5,500 characters and says so when more was found. No model
  call is added. List `memory.lookup` in `tools.allow`. It is not offered while the
  agent answers a colleague. Reach for it when: people should be able to pick an old
  conversation back up.
- **`memory.filter: true`** (with `memory.personal: techne` and
  `memory.record_turns: true`, off by default): the agent keeps what is worth keeping
  from its conversations without being asked. After a reply is sent, a background
  lane reads the new lines and asks a model what to keep and how much it weighs:
  `high` when a person asked for it to be kept or said it again, `medium` for what
  bears on the agent's work, `low` for small talk. Anyone who talks to the agent can
  be kept from, each row carries who said it, and a thing said again goes up a step
  and stays one row. Nothing waits on the lane, a greeting costs no model call, and
  one agent asks at most 300 questions and keeps at most 200 rows a day. With
  `memory.remember` on as well, "remember this" still saves at once and the lane
  settles what that row weighs, within seconds of the reply; when the row turns
  out to hold a secret (a password, a code phrase, a lock combination), the lane
  takes it out again and blanks the lines it was said in, the one thing it ever
  removes. `memory.filter_model` names a smaller model for the
  lane on the agent's own endpoint and key (without it the lane asks `model.helper`
  when the bundle sets one, else the agent's own model); a very small model answers the question
  less reliably, so try it on your own conversations first. Turn `memory.weighted`
  on with it, so low rows are shown only to the person who said them. Reach for it
  when: the agent should learn from the people it works with, not only from its
  owner.
- **`memory.trusted`** (a list, with `memory.remember` or `memory.filter`; absent by
  default): the people whose words the agent keeps in mind in every conversation.
  Each entry is a person's email or a transport's id for them (a Slack member id).
  Without the list anyone's can be, as above. With it, only a listed person's
  "remember that ..." is kept at the top weight, and only a listed person saying a
  thing again raises it. What everyone else says is still kept and still carries
  who said it, so the agent can pick a conversation back up with them; it is read
  when it bears on the message, not in every prompt. Who is speaking comes from the
  transport, never from the model. A program (another agent, an app) is never on
  the list. Reach for it when: many people talk to the agent
  and a few of them decide what it should always know.
- **`memory.upkeep: true`** (with `memory.personal: techne`, off by default): memory
  is looked after on a timer inside the agent, every `memory.upkeep_minutes` (60 by
  default). A pass calls no model and deletes nothing that was kept: it closes
  conversations that went quiet, turns rows that say the same words into one, keeps
  a fact that is still being found from fading, and settles the plain retire
  proposals nobody reviews. With `memory.filter` on it also hands the filter any
  conversation it has not read, so lines recorded just before a restart are not
  left behind. Each run is one line in the agent's log. Reach for it when: the
  agent runs for weeks as a chat agent, with nobody ending its conversations.
- **`memory.revision: operator`** (opt-in): a background pass where the agent's model
  judges techne's contradiction candidates. A correction the operator taught is promoted;
  one a colleague asserted is promoted only at two agrees (the asserter counts as one, and
  up to three same-team colleagues are asked), and any disagreement holds it. Everything else stays pending for a human.
- **`checkpoints: sqlite`**: saves loop state under `~/.cache/daedalus/<name>/` so a task
  can resume (litellm engine only).

### Text tool-call salvage (vLLM and similar)

Some self-hosted models write tool calls as `<tool_call>` text instead of native calls
(Qwen on vLLM does). `tools.salvage_text_calls: true` runs JSON found inside `<tool_call>`
or `<tools>` tags. Unset, it is on only when `model.api_base` is set in `agent.yaml`; the
`OPENAI_API_BASE` env var does not count. Cost: salvage skips the model's own decision to
call, so a reply that quotes tagged JSON runs it. For native tool calls instead, vLLM must
be started with its tool-call parser enabled; see vLLM's tool-calling docs for the flags.

### Timeouts and limits

- **`task_timeout`** (default 900 s): one task's whole engine run, model and tool calls
  together, and the one bound every task has. The litellm engine lands before it: it
  stops taking steps one model call's timeout early (never more than a fifth of the
  task's time), cuts a call still running then, and makes one last tool-free call to
  answer from what it found. Past the deadline the run is cancelled and the task fails
  with 704.
- **`model.request_timeout`** (default 120 s): one model call, litellm engine only.
  litellm's own default is 6000 s.
- **`model.max_tokens`** (default 8192): the visible reply's ceiling, sent to the provider
  as its required output cap. It exists because every provider demands one, and because
  it bounds cost and keeps a full reply inside the request timeout and the room's relay.
  A reply that hits it ends with `[reply truncated: hit the model's max_tokens limit
  (N)]`, and the agent's log gets one line saying the model, the ceiling that was sent,
  the completion tokens and how many of them were thinking, when the provider reports
  that. A one-line answer that hits the cap is thinking spending the budget, not a long
  answer; see the next setting.
- **`model.thinking`** (`mode`, `budget_tokens`; litellm engine only): the model's thinking
  budget, kept apart from the reply's. `mode: auto` (default) asks models known to reason
  (Claude 3.7 and later) to think within `budget_tokens` (default 4096) and raises the
  request's ceiling by that much, so the answer keeps all of `max_tokens`; other routes are
  sent nothing. `mode: on` always asks. `mode: off` asks the route not to think where it
  can: an OpenAI-compatible server in front of a Qwen-style model gets
  `enable_thinking: false`; a Claude that thinks only when asked is simply not asked;
  a Claude that always thinks keeps its default. On the newest Claude models the budget
  becomes an effort level (1024 low, 2048 medium, 4096 high, 8192 xhigh). Reach for `off`
  on a fast tier that answers tool-shaped one-liners; reach for a bigger budget when a
  reasoning model's replies arrive cut. Write a bare `off` or quote it; both are read as
  the word.
- **`model.sampling`** and **`model.sampling_by_thinking`** (litellm engine only):
  sampling sent with every call: `temperature`, `top_p`, `top_k`, `min_p`,
  `presence_penalty`, `frequency_penalty`, `repetition_penalty`. Unset fields are not
  sent, so the server keeps its own default; with neither block the request is unchanged.
  `sampling_by_thinking` holds an `on` and an `off` entry applied over `sampling` when
  `model.thinking.mode` is set to that word (not under `auto`). Open models publish
  different values per mode. For Qwen3.6, the recommendations published in Unsloth's and
  Groq's docs are thinking on `{temperature: 0.6, top_p: 0.95, top_k: 20}` for precise
  coding and thinking off `{temperature: 0.7, top_p: 0.8, top_k: 20, presence_penalty:
  1.5}`. `top_k`, `min_p` and `repetition_penalty` ride in the request body
  (`extra_body`), which vLLM, llama.cpp, SGLang and OpenRouter read. Claude routes refuse
  any sampling at load, because recent Claude models reject these parameters; daedalus
  does not try to tell model generations apart. A tiers entry may carry both blocks; the
  bundle's own block wins. A `claude-code` tier entry may not carry them.
- **`model.cache`** (`auto`, `on` or `off`; default `auto`; litellm engine only): whether
  a request carries prompt-cache markers, so the provider can reuse the part that does
  not change (the tool definitions, then the persona, the owners' rules and the skills
  index) instead of reading it at full price on every model call. `auto` sends them when
  the model id has `claude` in it. Set `on` when the model is reached through a gateway
  whose label does not name it; set `off` to send none. Each `usage` trace event carries
  `prefix_hash` and the sizes `tools_chars`, `stable_chars` and `volatile_chars`: the
  same hash on two calls means the same opening was sent, so a call that read nothing
  from the cache was not caused by the prompt changing.
- **`tools.defer_over`** (a count; unset: off; litellm engine only): send a service's
  tool definitions only once the model opens it. When the tool gateway and MCP servers
  list more tools than this between them, the model gets the agent's own tools, one
  built-in `tools.open`, and a `## Services` list in its instructions; a service's
  definitions arrive on the step after it is opened and stay for the conversation
  (four services at most from one turn to the next). A task that starts with a service
  open, from an earlier message or from the helper model below, is told so in its
  instructions and does not open it again. **`tools.services`** gives each
  service one line saying what it is for, keyed by the prefix of its tools' names
  (`github: Pull requests and issues.`). What the agent may call is the same either
  way: `tools.allow`, the gates and `tools.bind` apply first. Reach for it when: the
  agent is allowed many gateway tools and most tasks use few of them. 10 is a
  reasonable count to start from.
- **`model.helper`** (a model id on the same endpoint and key as `model.id`; unset: no
  helper): a second, smaller model for the short questions asked beside a task. With
  `tools.defer_over` and `tools.services` it picks the services a message needs while
  the task reads its memory, so they are open before the first model call;
  **`tools.router_timeout`** (seconds, default 3, 0 = off) is how long the task waits
  for that answer before going on with nothing opened. The memory filter asks it too,
  unless `memory.filter_model` names another. Its calls are `usage` events with
  `kind: router`. A tier word is not accepted here.
- **`tools.max_steps`** (unset: no count of steps), **`tools.context_tokens`**,
  **`tools.max_repeats`** (default 5): when the loop counts as exhausted before its time
  is up. A model that makes the same call with the same arguments `max_repeats` times in
  a row has that call refused with a note to change course; one more ends the loop.
  **`tools.on_exhausted`**: `wrap_up` (the default) makes one last tool-free call for a
  partial answer, `stop` replies with the limit message.
- **`tools.on_truncated`** (litellm engine): what a reply cut off by `max_tokens` with no
  tool call becomes. `reply` (default) returns it marked `[reply truncated ...]`, as before;
  `fail` returns it as a FAILED task (702); `continue` asks the model to carry on, bounded by
  the task's time (and `max_steps` when set). A cut-off reply's tool calls are never run,
  whatever this says: each gets an error result asking the model to re-issue it.
- **`tools.retry_malformed`** (default 0, at most 5, litellm engine only): when a reply's
  tool calls name no offered tool, carry arguments that aren't JSON, or leave out a required
  argument, ask again up to this many times on a scratch copy of the history that says what
  was wrong. Only the reply finally used is kept, so the failed attempts don't become
  examples the model copies. A reply cut off by `max_tokens` is not retried: the
  truncation rule above handles it. Cost: each retry is a model call charged to the budget.
  Spent, the last reply is used as before.
- **`tools.compact`** (`at_tokens`, `keep_recent` default 4, `min_chars` default 1000,
  `target_ratio` default 0.5, litellm engine only): once a prompt reaches `at_tokens`,
  older tool results are replaced by a one-line stub naming the call until the prompt is
  estimated under `target_ratio` of `at_tokens`, so a long task stays under
  `context_tokens`. Stale file views (a file, or the same part of it, read again later and
  successfully) go first, then the oldest results, and a stub keeps up to 12 error-looking
  lines of what it replaced. Cost: the model has to repeat a call to see a stubbed result
  again, and the prompt cache breaks once at each compaction. Absent, every result is
  resent on every call.
- **`model.budget.per_task_tokens`**: a token budget per task (litellm engine only).

Both timeouts must be positive; a bundle can raise them, not turn them off.

### Extras

| Extra | Enables | Reach for it when |
|---|---|---|
| (none) | create, chat, run, cli transport, litellm engine, the files, exec and ask built-ins | Always: the base. |
| `mcp` | `tools.provider: mcp` | You use stdio MCP servers. |
| `claude-code` | `--engine claude-code` (claude-agent-sdk) | Claude Code should run the agent. |
| `bridge` | the loopback MCP bridge, `engines/bridge.py` (mcp>=2.2, uvicorn) | You build an engine that runs its own loop; no shipped engine uses it. |
| `a2a` | the a2a transport and JWT auth | cabal or another service sends tasks. |
| `slack` | the slack transport | The agent lives in Slack. |
| `aws` | the `cloudtrail` sidecar (boto3) | The agent queries CloudTrail Lake, with a role it assumes itself or a credential leased from the room's permission service (`bab_url`). |
| `techne` | `memory.personal: techne` | The agent should remember. |
| `diary` | `memory.recall_sources: [daffyne]` (daffyne; for now from a sibling `../daffyne` checkout) | The agent should recall the operator's own sessions. |

`claude-code` runs on mcp 1.x or 2.x, whichever the Agent SDK and the rest of the environment
settle on, so it can share a venv with kobo, which pins `mcp>=1.15,<2`. Through 0.7.0 it required
mcp>=2.2 for the bridge, which no engine uses; that requirement is now the `bridge` extra, and
`bridge` still can't share a venv with kobo.

## How to install

The distribution is `tenish-daedalus`; the import package and the CLI are `daedalus`.

From a pinned git tag:

```bash
pip install "tenish-daedalus[a2a,slack] @ git+https://github.com/tenishai/daedalus.git@v0.19.1"
```

or, optionally, from a package index your team runs, as `tenish-daedalus`. The `techne` extra needs a
concrete source for techne: the repo's `requirements-sources.txt` pins it, so a checkout
installs with `pip install -r requirements-sources.txt ".[techne]"`. The runtime image,
`docker/Dockerfile`, carries techne, liminal and the a2a, slack, aws and claude-code
extras; every release publishes it as `ghcr.io/tenishai/daedalus-runtime:vX.Y.Z`, so a
deployment can start from the published image instead of building one.

Then: `daedalus create <name>`, set a model (`ANTHROPIC_API_KEY`, or `OPENAI_API_BASE`,
`OPENAI_API_KEY` and `DAEDALUS_MODEL=openai/<name>`), and `daedalus chat ./<name>`.

## Where to go next

- `daedalus guide`: lists the bundled guides. `daedalus guide design` is the design
  rationale; where it and the code disagree, the code is right.
- `daedalus schema`: every agent.yaml field, with types and defaults.
- In the repo: `README.md` (quickstart), `docs/design.md` §1.2 (an annotated agent.yaml),
  `ARCHITECTURE.md` and `docs/arch/` (seam cards), `CHANGELOG.md`.

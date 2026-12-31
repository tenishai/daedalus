# Changelog

All notable changes to daedalus are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); the project uses semantic versioning.
Issue and pull request numbers all refer to this repository, written in full.

## [Unreleased]

The agent keeps a clock: work that starts because it is time, not because someone wrote.
No bundle or config change is needed; without `clock:` or `tools.builtin.later` nothing runs.

### Added

- **`GET /metrics`: what the agent is doing, as numbers.** The a2a app serves the agent's own
  counts in the Prometheus text format, so whatever watches the agent can show its tasks,
  failures, time, tool calls and schedules beside whether its pod is alive: tasks by how they
  ended and how long they took, tasks in hand, tool calls by tool and outcome with the time
  spent in each, model calls and tokens, the limits that cut a task short, and each schedule's
  runs, last run and next due time. The numbers are counted from the trace stream, so they mean
  the same thing for every engine. Nothing a person wrote or a tool returned is in them, only
  names and counts; the page is open like `/healthz`, for a scraper that holds no token. No
  new dependency, and no bundle or config change.
- **`clock.schedules`: things the agent does on a clock.** Each entry names a cron expression
  (five fields, month and weekday names, `@daily` and friends; a bad field is refused at load
  with its name), a message, and where the reply goes (`reply_to: slack:<channel id>` or
  `slack:<channel id>:<thread ts>`; none means recorded only). `clock.timezone` (UTC) is the
  zone the times are read in, `clock.tick_seconds` (60) how often the clock looks. The clock
  runs only while the agent serves, never in `daedalus run -m`, and starts a booking only when
  no person's turn is running. A schedule minute that passed while the agent was down is
  reported, not run, as cron does; `if_missed: run_once` on a schedule runs the newest
  missed minute late, once, however many were missed. Either way an outage never makes two
  runs back to back, and a restart inside a due minute still runs that minute.
- **`later.book`, `later.list`, `later.cancel`** (`tools.builtin.later: {}`, names in
  `tools.allow`): the agent books itself a message for later, in minutes or at an ISO 8601
  time, with a note to carry; the clock runs it as a new task in the same conversation, so a
  Slack thread's follow-up answers in the thread. Never offered on a colleague's ask.
- **One store, one run at a time.** Bookings live in `clock.db` beside the memory db (or under
  `~/.cache/daedalus/<name>/` without a techne memory), survive a restart, are taken with one
  statement that succeeds only while the row is pending, and come back after an hour if the
  process that took them died. The tick itself calls no model.
- **Events** `clock_run`, `clock_error` and `clock_missed`, printed by the CLI as
  `[clock] sweep: ran in 4.2s, posted in C0DE`.
- The task a clock run makes carries `metadata.daedalus_clock` (`task.CLOCK_KEY`) and one
  user message marked as from the clock, `(From your clock, running the schedule <name>.)`.
- **Every published runtime image carries the diary reader** (#265, second half). `release.yml`
  checks daffyne out at the tag the Dockerfile pins (`ARG DAFFYNE_VERSION`, 0.1.1: MIT, and ad-hoc SQL runs with file and network access off) and hands it
  in as a build context, as it does techne and liminal, so a bundle's
  `memory.recall_sources: [daffyne]` works on the room's runtime without a special image. Until
  now the reader rode only in a local `make image DIARY=1` build, and a room pinned to a
  published tag could not consult a diary. The `techne` CI leg installs daffyne at the same tag,
  so `tests/test_memory_diary.py` runs on main. A new test keeps the three siblings' pins,
  checkouts and build contexts in step across every build job.

### Changed

- **The runtime image pins techne 0.21.0** (was 0.19.1; `requirements-sources.txt` follows).
  0.21.0 is MIT and on PyPI as `tenish-techne`, and carries the memory fixes behind daedalus
  0.12's record-and-filter loop: a consolidate merge keeps its sources' tags, anchor and
  provenance (techne #1244); two processes filling an empty FTS index no longer corrupt it
  (#1259); `techne restore` waits for live writers and refuses rather than losing their
  commits (#1258). The `techne` extra's floor stays 0.19.1 (techne.api). Nothing changes in a
  bundle. The test suite has passed with 0.21.0 since daedalus 0.16.1.

## [0.19.1] — 2026-12-23

One fix for tools opened on demand. No bundle or config change is needed, and a bundle
without `tools.defer_over` sends what 0.19.0 sent.

### Fixed

- **A task that starts with services open is told which.** With tools opened on demand,
  a service the router opened before the first model call, or one still open from an
  earlier turn of the conversation, had its tools in the tool list while `## Services`
  still said tools wait until a service is opened. On a deployed agent the model's first
  step was then a `tools.open` call for the service that was already open, which sent the
  whole request once more for nothing. Such a task now ends its system prompt with
  `## Services open now`: the open services by name, that their tools are in the tool
  list already, and not to open them again. The note is written once, before the first
  model call, after the stable block, so `## Services`, the `tools.open` definition and
  `prefix_hash` are what they were, and a task that starts with nothing open sends what
  0.19.0 sent. A service the model opens during a task is not added to the note; the
  `tools.open` result already says so.

## [0.19.0] — 2026-12-22

Adds tools opened on demand and a helper model. Both are off unless a bundle sets them, and
with them off a request is what 0.18.0 sent. No bundle or config change is needed.

### Added

- **Tools opened on demand: `tools.defer_over` and `tools.services`** (litellm engine
  only; off unless the bundle sets `tools.defer_over`). When the tool gateway and stdio
  MCP servers list more tools than `tools.defer_over` between them, the model is sent
  the agent's own tools and one built-in, `tools.open {"services": [...]}`, and a
  service's definitions from the step after it is opened. A service is the server
  prefix of a tool's name. The system prompt's stable block ends with `## Services`,
  one line per service from `tools.services` (prefix to one line, written by whoever
  builds the bundle), and that list does not change as services open. Opened
  definitions are sent after `tools.open`, which carries the tools' cache marker, by
  service name and then tool name. A service stays open for the conversation, in the
  running process; when a turn starts, the four used most recently stay open. A call
  to a tool whose service is not open opens it and runs. `tools.open` needs no entry
  in `tools.allow`. What the agent may call is unchanged: the allow list, the gates
  and `tools.bind` are applied to the whole listing before it is split.
- **`model.helper`: a second model for short questions beside a task**, as a model id
  on the same endpoint and key as `model.id` (a tier word fails the bundle at load).
  With tools opened on demand it is the router: asked, while the task reads its
  memory, which services the newest message needs, it answers a JSON list of at most
  three, and those are open before the first model call. It is shown the
  `tools.services` lines, the first 1,500 characters of the message and the exchange
  before it. **`tools.router_timeout`** (seconds, default 3, 0 = no router) is how
  long the task waits; an answer that is late, fails or holds no list opens nothing
  and the task goes on. Only names of services the task could open itself are taken
  from the answer, and none of its text goes into the prompt.
- **Trace events for both.** `tools_deferred` (each service and its tool count, and
  what the conversation has open), `tools_opened` (the services, and `by`: `model`,
  `call` or `router`) and `tools_routed` (`outcome`: `ok`, `timeout`, `error` or
  `unparsed`, with the picks). The router's model call is a `usage` event with
  `kind: router` and the helper's model id; the task's own record and `task_usage`
  count the agent's model only. With tools opened on demand a `usage` event also
  carries `opened_chars`, the size of the open services' definitions, and its
  `prefix_hash` and `tools_chars` cover the tools up to and including `tools.open`, so
  the hash stays the same as services open.
- **Tool providers can say `deferrable = True`.** The gateway, liminal and stdio MCP
  providers do. A provider that does not is sent on every call, as before.

### Upgrading

- No bundle or config change. A bundle without `tools.defer_over` sends the requests
  0.18.0 sent, byte for byte, and its `usage` events have the same fields. Once a bundle
  turns the router on, a reader of `usage` events sees ones that carry `kind: router`:
  count them under their own `model`, not as a call of the agent's model.

### Changed

- **The memory filter asks `memory.filter_model`, then `model.helper`, then
  `model.id`.** Before, it asked `memory.filter_model` or `model.id`. A bundle with no
  `model.helper` is unchanged.

## [0.18.0] — 2026-12-22

Adds `model.cache`, puts the part of the system prompt that stays the same first, and sends
three prompt-cache markers on a request. No bundle or config change is needed.

### Added

- **`model.cache`: whether a request carries prompt-cache markers** (`auto`, `on` or `off`;
  litellm engine only). `auto` is the default and what a bundle with no key gets: markers
  when the model id has `claude` in it, as before. `on` sends them whatever the id says,
  for a model reached through a gateway whose label does not name it. `off` sends none.
  A bare `on` or `off` in YAML is read as the word.
- **Each `usage` event says what the opening of the request was.** `prefix_hash` is the
  first 16 hex digits of a SHA-256 over the tool definitions as sent and the stable part
  of the system prompt; `tools_chars`, `stable_chars` and `volatile_chars` are the sizes
  in characters of the tool definitions, that stable part and the rest of the system
  prompt. The event holds no prompt text. Two model calls with the same hash sent the
  same opening, so a call between them that read nothing from the cache was not caused
  by the prompt; a different hash says the opening changed, and the sizes say which part.
  The events are on the trace stream (`/events`, `on_event`); the `-v` printer still
  prints one line per task and not these. The litellm engine only: the claude-code and
  pi engines run an agent that builds its own requests, so they send no markers, do not
  read `model.cache`, and report no hash.

### Upgrading

- No bundle or config change. With `memory.weighted`, `## What you always keep in mind`
  now comes after `## Skills` in the system prompt instead of before it. A model sees its
  tools in name order, not in the order the providers listed them. A reader of `usage`
  events sees four new fields.

### Changed

- **The system prompt opens with a block that stays the same from task to task, and a
  request carries three cache markers instead of one** (issue #296). The persona, the
  owners' rules and the skills index come first, and nothing in them changes until the
  bundle does or the owners replace the rules. What the agent always keeps in mind, the
  Notices and the note on how messages open come after. Before, the rows the agent
  always keeps in mind sat ahead of the skills index, and the Notices sat ahead of the
  one marker, so a saved row or a notice that differed changed everything the marker
  covered. The text the model reads is the same; only that one order changed. For a
  model that takes markers the system prompt is sent as two content blocks, the stable
  one marked. The other two markers are on the last tool definition and on the last
  message of the request, so the next model call of a task reads what this one sent
  instead of paying for the conversation so far at full price. The lifetime is still the
  provider's default, five minutes. Checked against the requests the pinned litellm
  builds for the Anthropic and Bedrock routes and for an OpenAI-compatible endpoint with
  its own address; not measured against a provider.
- **Tool definitions are sent in name order.** They open the part of a request a
  provider can cache, and a listing that came back in another order read as a new one.
  The `tools_offered` event still lists them in the order the providers gave.
- **The last call of a task that ran out of steps, time or context** (the tool-free
  wrap-up) marks the stable block only. It offers no tools, so its opening is not the
  one the task's other calls sent.

## [0.17.0] — 2026-12-21

Adds the pi engine, and gives the pi and claude-code engines an allowlisted environment
instead of daedalus's whole one. A bundle whose agent's commands need a variable outside the
allowlist must now list it in `engine.pi.env` or `engine.claude_code.env`.

### Security

- **Claude Code no longer inherits daedalus's whole environment.** Under `--engine claude-code`,
  Claude Code and every command it ran could read daedalus's own secrets (a Slack token, a
  provider key, an A2A secret) with a command as plain as `env` (issue 353). The Agent SDK
  merges `os.environ` into the child's and can't remove a variable, so the engine now starts
  Claude Code through a small launcher that passes on only an allowlist: PATH, HOME, user and
  shell, locale, TZ, temp dir, terminal, proxies and CA bundles, Claude Code's own login
  variables (`CLAUDE_CODE_OAUTH_TOKEN`, `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`,
  `ANTHROPIC_BASE_URL`, `CLAUDE_CONFIG_DIR`), the names in the new `engine.claude_code.env`,
  `DAEDALUS_ENGINE_CHILD`, and the SDK's own variables (`CLAUDE_AGENT_SDK_*` and the few it
  sets itself). If no Claude Code CLI is found and `engine.claude_code.binary` is unset, the
  turn fails instead of letting the SDK run one unwrapped.
  A bundle whose agent or commands need another variable must list it there (exact names,
  no globs): `GH_TOKEN`; for Bedrock or Vertex, `CLAUDE_CODE_USE_BEDROCK` and the AWS_
  variables it uses, or `CLAUDE_CODE_USE_VERTEX`, `ANTHROPIC_VERTEX_PROJECT_ID`,
  `CLOUD_ML_REGION`, `GOOGLE_APPLICATION_CREDENTIALS`; and any model setting
  (`ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_*_MODEL`, `CLAUDE_CODE_MAX_OUTPUT_TOKENS`). Lose a
  routing variable and you get an auth error; lose a model override and Claude Code quietly
  uses a different model. It is not a boundary: Claude Code runs as daedalus's user and can still read
  `/proc/<daedalus pid>/environ`. The bundle schema gains `engine.claude_code.env`.

### Added

- **A pi engine: `--engine pi`.** pi (the `pi` coding agent, `@earendil-works/pi-coding-agent`)
  runs as the agent in RPC mode, as Claude Code does under `--engine claude-code`. A gate
  extension shipped with daedalus (`engines/pi_gate.ts`) holds every tool call until daedalus
  answers, so the built-ins a bundle lists go through its gates as `pi.<tool>`, any tool the
  engine didn't offer is refused without asking a gate, and the bundle's own tools reach pi
  over the loopback MCP bridge and go through the allowlist and gates as usual.
  Only the exact answer "allow" lets a call run. Nothing from the working folder loads (no
  AGENTS.md, CLAUDE.md or `.pi/`). Settings live under `engine.pi` (`binary`, `provider`,
  `model`, `builtin_tools`, `on_denied`, `agent_dir`, `env`, `cwd`); a bundle with tools needs
  the new `pi` extra. The bundle schema gains `engine.pi`. Built for the wrights (the coding
  agents); the bridge, unused since it landed, now has its first caller. pi doesn't inherit
  daedalus's environment: it gets PATH, HOME, user and shell, locale, TZ, temp dir, terminal,
  proxies and CA bundles, plus the variables `engine.pi.env` names (issue 350). List the key
  pi's `models.json` reads there, and whatever the agent's commands need, such as `GH_TOKEN`.
  An operator's own `PI_CODING_AGENT_DIR` reaches pi only if listed; `engine.pi.agent_dir`
  is the usual way to set it.

### Fixed

- **The claude-code engine's docs and image build match the bundled CLI.** The engine
  docstring said it runs the operator's own `claude`; since the bundled CLI became the default
  it is the fallback, or used when a bundle sets `binary` (issue 115). The image build now
  runs the bundled CLI with `--version` instead of only importing `claude_agent_sdk`, so a
  wheel without a CLI fails the build, not the first task.

- **A tool the MCP bridge refuses now shows as blocked in the run record.** The bridge's
  `approve` tool denied a call without tracing it, unlike the Claude Code engine, so the
  post_draft run record read the call as error or unknown (issue 274). It now emits
  `permission_denied` on every denial.

- **`daedalus run -v` shows the events it used to drop.** A failed wrap-up (with its error, now
  kept to 500 characters), the context limit, a repeated-call stop, a task timeout, a refused or
  failing tool provider, journal and learnings errors, and what teach, knowledge and tool
  writes stored all print a line. The learnings and guardrails gate decisions print too, so
  all five operator lanes show which `sub` reached them. An event with no line of its own
  prints `[event] <type>` and its numbers instead of nothing. The stop message for a model
  stuck repeating a call now ends "Try rephrasing the ask." (issues 101 and
  284).
- **A background revision pass no longer inherits the delegation depth of the task that started it.**
  `asyncio.create_task` copies the caller's context, so a pass started from a teach or knowledge
  task stamped its colleague re-ask with that task's depth plus one, and a deep parent chain could
  get the re-ask refused. The pass now runs in an empty context: depth starts at the top, and its
  events carry no task context id (issue 42).
### Changed

- **`exec.run` tells a model what to send when it passes a string.** The error for a `command`
  that is a string still refuses it (no pipes, redirects or globs), but now shows the argv list
  it would have meant, `["python", "-m", "pytest", "-q"]`, or the list itself when the string
  was a JSON-encoded list. A string that uses shell syntax, or cannot be split, says so instead
  of offering an argv. Strings are not accepted, JSON-encoded or not (issue 122).

- **The `## Clock` instruction no longer tells the model to read every relative date
  from the list** (issue 186). It said to read the date "from the list instead of
  counting", but the past-week list covers seven days, so a date such as "two weeks ago"
  left the model counting anyway. It still has the model write out today's date and
  weekday before any relative date, and now reads the date from the list only for a day in
  the past week. Anything that matches the `## Clock` text should expect the new wording.

## [0.16.1] — 2026-12-19

The first published version that carries what is listed under 0.16.0 below: `tools.gateway` and the
system prompt that stays the same between tasks. 0.16.0 was tagged and never published.

### Fixed

- **The test suite passes with techne 0.21.0.** That version keeps a lock file open for as long
  as a database connection lives. Twelve tests opened the memory database with `init_db` and
  dropped the connection without closing it, so the file was closed by the garbage collector
  during a later test, one that counts every resource warning. The full suite has failed on
  main since 0.21.0 came out, and it stopped the 0.16.0 release build before anything was
  published. The tests now close what they open. Nothing in the runtime changed: the seeder
  already closed its connection.

## [0.16.0] — 2026-12-19

### Added

- **`tools.gateway`, a tool provider for any gateway that speaks plain MCP.** Set
  `tools.gateway.url` to the gateway's MCP address and `tools.gateway.token_file` to the file
  the platform keeps the agent's identity token in (a service-account token made for the
  gateway's audience), or `token_env` for a token in the environment. It stacks beside the
  primary provider like the other sidecar blocks and needs no extra: the calls are plain
  JSON-RPC over HTTP. A gateway that fronts several servers names a tool `<server>_<tool>`;
  the runtime shows it as `server.tool`, so `tools.allow` patterns read the same as for every
  other provider. What a server returns reaches the model as untrusted data, in the same
  envelope the liminal provider uses. A tool the gateway does not show this agent reads as
  blocked, not broken. A gateway that does not answer when the agent starts costs the agent
  that gateway's tools and nothing else, with a warning in the log; a token file that is
  named and missing stops the start, since that is a wiring mistake.

### Upgrading

- No bundle or config change. `## Clock`, `## The person speaking` and
  `## What you remember` moved from the system prompt to the top of the newest user
  message. A persona that says "the clock in your system prompt" should say "the clock".

### Changed

- **The system prompt no longer holds the clock or recalled rows, so prompt caches can
  reuse it from one task to the next** (issue #297). It held a clock timed to the second
  and the rows recalled for the task, so no two tasks shared a cached prompt. They now open
  the newest user message, under their own headings, and `## The message` marks where the
  sender's words begin; a short section in the system prompt and the `## Rules` intro say so. They are not at the end of the system
  prompt because a llama.cpp server running Qwen4 35B reused nothing that way, and about
  2,065 of 2,430 tokens this way. A recalled row's later lines are indented, and
  a line in a recalled row or an earlier turn that is one of these headings gets a
  backslash, so neither can pass for the message or for its `(From …)` line. `## Notices`
  stays in the system prompt, so a `pre_task` hook whose notices differ per task still
  changes it. The cost: on Claude routes the one cache marker is on the system prompt, so
  the clock and the recalled rows, which used to be inside it, are now read at full price on
  every model turn of a task. The marker that moves with the conversation (issue #296)
  would cover them.

## [0.15.0] — 2026-12-09

### Added

- **`ask.person`, a tool that ends the turn as a question to a person** (issue #312). Offer it
  with `tools.builtin.ask: {}` and list `ask.person` in `tools.allow`. When an agent calls it
  with a question, the task ends `input-required` with reason 700 and the question as its
  reply; nothing runs after the call. On the litellm engine none of that step's other calls
  run (the tool's description tells the model to call it alone, and the trace names the
  skipped calls in an `ask_skipped_calls` event); on the Claude Code engine our loop closes
  the SDK stream at the call and refuses the turn's other tool calls from then on. Closing
  the stream has been tested against a scripted SDK only, not the real one. A call with no
  question ends nothing, on either engine: it is traced as an error call that runs nothing
  and passes no gate, the model is told, and the step's other calls run as usual.
  The tool posts nothing itself: the transport delivers the reply as it delivers any other.
  Slack answers in the thread and copies 700 to the escalation route. The person's next
  message in the thread, an answer on the same a2a `taskId`, or the next line at the CLI
  prompt continues the task with its history.
  On Slack the answer gets in whatever the wake mode: a thread whose last turn asked a
  question takes the next reply from the person asked without a mention, in `mention` mode
  and when the agent was asked part way down someone else's thread. Only that person, only
  until the answer arrives, and only while the process runs: after a restart the reply needs
  a mention again.
  A continuation now drops the last turn's reason code, so a thread no longer carries a
  stale 700 (or 704) into its next turn; Slack marks a question with the check mark, not
  the cross; and an `input-required` conversation is journaled like a completed one, so a
  Slack answer finds the question after a restart. A colleague's task does not get the tool.
  An unanswered question is evictable from the a2a task store like a finished task, oldest
  first past `max_tasks`; a later answer on its `taskId` then answers like an unknown id.

## [0.14.0] — 2026-12-08

### Upgrading

- **The lines an agent reads about who said what are worded differently.** A kept line
  names the person beside their id when the agent knows the name, and the block about
  the person speaking names them the same way. Nothing needs changing in a bundle. A
  test that pins the prompt text will need the new wording.

### Added

- **An agent knows a person by name, and as one person across the ids it meets them
  under** (tenishai/daedalus#332). A chat member id and an email are tied together the first time a transport
  gives both, so what a person said in one place comes back to them in another. Rows
  kept before this are covered without a migration. With no name to go on the agent
  uses the id, as before.
- **Memory tells people and programs apart** (tenishai/daedalus#332). What another agent or an app says is
  recorded under an id that marks it as a program's (`agent:<name>`, `app:<id>`). A
  program can ask for a thing to be kept, and it is kept under its own id at the
  middle weight; nothing is kept from a program in passing, and a program is never on
  `memory.trusted`. `memory.remember` is now offered while the agent answers a
  colleague; `memory.lookup` is still not.
- **Two build args trim the runtime image for agents that don't need everything.**
  `--build-arg DAEDALUS_EXTRAS=a2a,slack,aws` leaves out the `claude-code` extra (about
  410 MB, mostly the SDK's bundled CLI); a bundle that asks for `--engine claude-code` on
  such an image gets a failed task naming the missing extra. `--build-arg VERTEX=` leaves
  out `google-cloud-aiplatform` (about 200 MB) for images that never route to Vertex.
  The defaults keep all four extras and Vertex, so published images don't change.

### Changed

- **A kept line is found by meaning as soon as it is saved**, not only after the next
  start. Upkeep reports the rows it filled in as `vectors`.
- **The upkeep pass never raises a line's weight.** A line it settles keeps the weight
  and the names it had.

### Fixed

- **The runtime image is about 25% smaller (2.85 GB → 2.15 GB unpacked on amd64, same
  packages inside).** The Dockerfile copied the build stage's wheels into their own layer
  and removed them in a later one, so every pull still moved all of them; the wheels are
  now bind-mounted from the build stage for the one `pip install` and never become a layer.
  litestream's tarball likewise rode along beside the binary it had been unpacked into; it
  is now fetched and unpacked in the build stage and only the binary is copied over (the
  `litestream version` build proof stays). With both new build args empty the image is
  1.24 GB.

## [0.13.0] — 2026-12-08

### Upgrading

- **What an agent reads from its memory is worded differently.** Each line now ends with who
  said it or with `(your own note)`, and the text that introduces the kept lines and the
  recalled lines says they are what people said, with the persona and the owners' rules
  first. Nothing needs changing in a bundle. A test that pins the prompt text will need
  the new wording.

### Added

- **`memory.trusted`: a bundle names whose words the agent keeps in mind in every
  conversation** (tenishai/daedalus#328). A list of people, by email or by a transport's id
  for them. Absent by default, and then nothing changes. With a list, only those people's
  "remember that ..." is kept at the top weight, and only one of them saying a thing again
  raises it. What everyone else says is still kept and still carries who said it, so the
  agent can pick a conversation back up with them. An older runtime ignores the key with a
  warning, so a bundle can carry it before its runtime reads it.

### Changed

- **Every remembered line says where it came from** (tenishai/daedalus#328): the person who
  said it, or that it is the agent's own conclusion. A line the agent was taught or has
  confirmed carries neither mark and reads as known.

## [0.12.0] — 2026-12-07

### Upgrading

- **The litellm engine no longer runs the tool calls of a reply cut off by `max_tokens`.**
  Their arguments may be truncated (a half-written file, a cut command), so each now gets an
  error tool result telling the model to re-issue it, and the loop goes on. This includes
  tool calls salvaged from text (`tools.salvage_text_calls`). A complete reply is unchanged.
  A bundle that relied on a cut-off call running will see one extra step instead.

### Added

- **`memory.filter`: the agent keeps what is worth keeping from its
  conversations, by itself** (issue #316, part 2). With `memory.personal: techne`,
  `memory.record_turns: true` and `memory.filter: true`, a background lane reads
  each recorded conversation after the reply is sent and asks a model one
  question: what in these lines is worth keeping, and how much does it weigh.
  Each thing kept is one row at `high`, `medium` or `low`, tagged with the person
  who said it. Anyone who talks to the agent can be kept from. Nothing a person
  said is thrown away for being small talk: it is kept at `low`, where
  `memory.weighted` shows it only to the person who said it. A thing said again
  goes one step up and never becomes a second row. What the agent worked out
  from what people told it is kept at `medium`, marked as its own, with the
  people it came from. Text that reads as a credential is refused. One thing
  can be taken out of memory, and only one: a row the `memory.remember` tool
  saved during the lines being read, when the model says it holds a secret,
  whatever word the person used for it (a password, a code phrase, a lock
  combination, a door code). The model is the judge of that; code holds to
  which row may go: no older row, no row the lane kept by itself, no row of
  another conversation. The row is deleted with its earlier revisions, and
  the lines recorded in that pass (what the person said, the tool call, the
  reply) are blanked to a redaction marker, with the thread text techne made
  of them rebuilt, so neither a thread read back nor `memory.lookup` shows
  the secret again. Lines an earlier pass already read are not changed. It
  is not a scrub of the database file. The reply never waits for the lane:
  one conversation is read at a time, at once after a turn in which
  `memory.remember` saved, else once it has grown by 6 lines and a minute
  has passed, and once more after 20 seconds of quiet. A turn with nothing
  in it (a greeting, thanks) costs no model call.
  One agent asks at most 300 questions and keeps at most 200 rows a day; past
  that, lines wait in the store, and the ceiling is logged once. A restart
  loses nothing: how far a conversation was read is in the store. With
  `memory.remember` also on, the tool still saves at once, so the person hears
  it is kept in the same turn, and the lane then settles what that row weighs.
  `memory.filter_model` names a model for the lane on the agent's own endpoint
  and key; absent, the agent's model is used with thinking off. Trace events
  `filter_read` (lines, kept, retired, tokens), `filter_error` and
  `filter_ceiling`. A colleague's ask is not read.
- **`memory.upkeep`: memory is looked after on a timer inside the runtime**
  (issue #315, item 6). With `memory.personal: techne` and `memory.upkeep: true`,
  the agent runs one upkeep pass every `memory.upkeep_minutes` (60 by default,
  5 to 1440), first two minutes after it starts. There is no extra process to
  deploy, and a one-shot `daedalus run` never starts it. A pass calls no model
  and deletes nothing that was kept. It does four things in the store, each
  bounded to 20 items a pass: a conversation nobody has spoken in for 6 hours
  gets techne's closing pass, so its threads are finished without anyone
  ending it (a later turn in it is recorded as before); rows kept by
  `memory.remember` or the filter that say the same words, after case, spacing
  and closing punctuation, and are over a day old become one row that carries
  every speaker and the heaviest weight, with the old rows kept behind it as
  earlier revisions; a row that a search or `memory.lookup` found since the
  last pass is confirmed again, so a fact in use does not fade with age; and a
  retire proposal from techne's conflict check that has waited a day with no
  reviewer is accepted when it is the plain case, a person's newer statement
  replacing an older row kept from a conversation at the same weight or lower.
  Any other proposal stays pending for a person. Rewordings of one statement
  are not merged: that needs a model, and the filter already does it as lines
  are read.
  With `memory.filter` on, the pass also hands the lane up to 5 recorded
  conversations it has not read. That is what picks up lines recorded just
  before a restart or a crash: until now they waited for that conversation's
  next turn. A conversation that stays unread is handed over 3 times, then
  left for a day. Nothing is handed over past the lane's ceiling for the day.
  A pass does not start while a turn is running; it waits up to 10 minutes,
  then runs. Each run is one line in the agent's log with its counts, and a
  trace event: `upkeep_run` (closed, merged, reaffirmed, settled, unread,
  failed, seconds) or `upkeep_error`. `MemoryStore` gains two optional
  methods, `maintain()` and `unread()`; a store without `maintain` gets no
  timer, and one that does its own upkeep can answer with nothing done.
- **A secret the filter took out of memory is not learned back** (issue #315,
  item 6). When the filter retires a row as a secret, the store now keeps a
  hash of that statement (never its words), and `memory.remember` and the
  filter are refused the same statement afterwards, from anyone, in any
  conversation; the tool's result tells the model so it can tell the person.
  It matches the same words after case, spacing and closing punctuation. A
  rewording is not matched by code: it is saved and is the filter's reader's
  to judge again. The lines the secret was said in stay blanked, and a
  blanked line costs no model call when the lane reads it again after a
  restart; the closing pass reads the lines as they are stored, so a thread
  it writes cannot hold what was blanked.
- **A secret said in a sentence is taken out before it is stored** (issue
  #316). techne redacts what has a credential's shape (a vendor's token
  prefix, `password=...`); it does not see "the password for the printer is
  ...". Now the value in such a sentence is replaced with a redaction marker
  at the three writes daedalus makes: a recorded turn (`memory.record_turns`),
  a statement saved by `memory.remember` (the tool's result tells the model,
  so it can tell the person), and a row the filter would keep (refused). It
  is a pattern, in English: a made-up looking value after a word that names
  a secret. A password made of plain words, or a secret called by another
  word, is not seen by it; with `memory.filter` on, the lane's reader is the
  second net for those.
  The process log never prints what `memory.remember` or `memory.lookup`
  carried, only that the call happened and how long its text was: a line
  already written to a log is one no later pass can take back.
- **`memory.lookup`: the agent can look up an earlier conversation by topic and
  date** (issue #315, item 5). With `memory.personal: techne`, `memory.lookup: true`
  and `memory.lookup` in `tools.allow`, the model is offered one tool,
  `memory.lookup(topic, since, until)`, with the days as `YYYY-MM-DD` in UTC. It
  returns what the agent kept and, when `memory.record_turns` is on, what was said
  in earlier conversations the asking person took part in: their message and the
  reply, with day and time. Who is asking comes from the transport, never from
  the model, and another person's conversations are not returned. With a window,
  the rows of those days are read first and the topic is matched inside them, so
  newer talk on the same words cannot crowd an older day out. The answer has a
  ceiling and says when more was found than it shows, or when the window holds
  more than one lookup reads. No model call is added, and the tool is not
  offered while the agent answers a colleague.
- **A recorded Slack thread continues after a restart, however old it is** (the need
  behind issue #310). With `memory.record_turns` on, a thread the transport no
  longer holds is read back from the agent's memory store on its next reply:
  what each person said, with who said it, and each reply, in order. Tool calls
  stay in the store and are not replayed. A thread the agent was following is
  followed again: the first recorded turn of a followed conversation now opens
  with one `daedalus.followed` row. The seven-day journal is still written and
  still read; when both hold the thread, the copy with more messages is used, so
  a thread that began before recording was turned on comes back whole while the
  journal has it. A store that cannot be read leaves the journal's copy. Without
  `memory.record_turns` nothing changes.
- **`memory.weighted`: what the agent was told is in the prompt, inside fixed
  ceilings** (issue #315, items 1, 3 and 4, and where item 2's block goes). With
  `memory.personal: techne` and `memory.weighted: true`, the memory part of the
  system prompt becomes three blocks. `## What you always keep in mind` holds the
  rows kept at confidence `high`, chosen and ordered by techne's own selection for
  what to load at the start of a session, whatever the message asks; it sits after
  the owners' rules and above the clock, and a row ends with the id of who said it.
  `## The person speaking` holds a few rows tagged with the id of whoever sent the
  newest message, low confidence included, and tells the model to bring them up
  with that person only. `## What you remember` is the search as before, less the
  rows already shown and less a `low` row that names other people. The blocks are
  held to 2,000, 600 and 4,000 characters of row text (one row to 240, one search
  hit to 1,500), a cut row ends ` [clipped]`, and rows past a ceiling are left out,
  so the size of the prompt does not follow the size of the store. The two kept
  blocks are plain reads of the store: no embedding and no model call. A part that
  cannot be read is logged and left empty, and the task goes on. A `memory_read`
  event carries the three counts. Off by default, where the prompt is built exactly
  as before, and refused at load without `personal: techne`.
- **`memory.remember`: a person can tell the agent to remember something** (issue
  #316, first part). With `memory.personal: techne`, `memory.remember: true` and
  `memory.remember` in `tools.allow`, the model is offered one tool,
  `memory.remember(fact)`. A call writes the statement into the agent's techne store
  at once as a `fact` row with confidence `high`, source `person`, a `speaker:<id>`
  tag and the conversation's techne session in `origin_session`. The speaker is the
  transport's id for whoever sent the newest message (a Slack user id, or the
  sign-in a trusted room relayed); the model cannot name one. Before the write the
  store is searched for the same statement (the same words, whatever the case,
  spacing or closing punctuation): a match at `high` from the same person only has
  its confirmation date moved, and a match kept lower or said by someone new becomes
  one new revision that names every speaker and supersedes the old row. The lookup
  is techne's keyword search, so a save computes no embedding and calls no model; a
  rewording of a kept statement is not caught and adds a row. The tool is withheld
  while the agent answers a colleague. A failed write comes back to the model as a
  tool error. Off by default, and refused at load without `personal: techne`.
- **`memory.record_turns` writes every completed turn into the agent's techne store**
  (issue #192, first step). With `memory.personal: techne` and `record_turns: true`, a
  completed task adds one techne observation per event of that turn: each message a
  person sent since the last reply (`user_prompt`, with a first line `speaker: <id>`
  when the speaker is known), each tool call under the tool's name (arguments cut at
  1,000 characters, the result at 2,000, 40 calls a turn), and the reply
  (`assistant_reply`). A conversation is one techne session, `daedalus:<context id>`,
  with a digest of the verified caller in the id when there is one, so two callers that
  reuse a context id do not share a record. The session is never closed; a checkpoint
  pass after each turn keeps its threads current. That path runs with no sync adapter,
  no reflection and the heuristic thread detector, so a conversation is never queued
  to leave the agent and recording never calls a model. techne redacts credentials at
  the write. A failed write is logged, traced as `turn_record_error`, and the task
  still completes. Off by default, and refused at load without `personal: techne`.
  `journal.db` is still written and nothing reads the new rows into a prompt yet; both
  change when the agent reads its record back from the store. A resumed task is not
  recorded, as it is not journaled.
- **`tools.on_truncated`** (`reply`, `fail` or `continue`, default `reply`): what a reply
  cut off by `max_tokens` with no tool call becomes on the litellm engine. `reply` keeps
  today's behaviour; `fail` makes it a FAILED task with reason 702 so a caller can't take it
  for finished work; `continue` asks the model to carry on, bounded by the task's time (and
  by `tools.max_steps` when set).
- **A release tag publishes the package to PyPI.** `release.yml` builds
  the sdist and wheel at the tag and checks them in a `pypi-build` job with no upload token,
  and a `pypi` job uploads them by Trusted Publishing, after the image and the GitHub
  release. Before this, PyPI got a version only when someone uploaded
  it by hand, and 0.11.0 and 0.11.1 were missing until 2026-12-03 (issue #308).
- **`tools.retry_malformed` asks again, off the record, when tool calls can't run.** A
  litellm-engine reply whose calls name no offered tool, carry arguments that aren't JSON,
  or leave out an argument the tool's schema requires is not run. The model is asked again,
  up to `retry_malformed` times (at most 5), on a scratch copy of the history that holds
  the bad reply and what was wrong with each call; only the reply finally used enters the
  history. Each retry is a model call charged to the budget, not to `max_steps`, and a
  `malformed_retry` trace event records it. Retries spent, the last reply is used as before.
  0, the default, changes nothing.
- **`tools.compact` keeps a long litellm-engine task under its context limit.** Once a
  model call's prompt reaches `at_tokens`, every tool result but the newest `keep_recent`
  (default 4) and longer than `min_chars` (default 1000) is replaced by a one-line stub
  naming the call and how much it returned, so the model can make the call again. Message
  order and tool call ids are kept, so any OpenAI-compatible server accepts the result,
  and a `compact` trace event says what was removed. `at_tokens` must sit below
  `tools.context_tokens`. Stubbing goes stale file views first (a file, or the same part
  of it, read again later and successfully), then the oldest results, and stops once the
  prompt is estimated under `target_ratio` (default 0.5) of `at_tokens`. A stub keeps up
  to 12 error-looking lines from what it replaced, so a failing test's message outlives
  its log. Absent, nothing changes: every result is resent on every call, as before. The
  prompt cache breaks once at each compaction.
- **`model.sampling` and `model.sampling_by_thinking` set a model's sampling** (litellm
  engine only). Until now daedalus sent no sampling parameters, so a hosted or local
  model ran at its server's defaults. Set fields are sent (`temperature`, `top_p`,
  `presence_penalty`, `frequency_penalty` at top level; `top_k`, `min_p`,
  `repetition_penalty` in `extra_body`, merged with thinking's `chat_template_kwargs`);
  unset ones are not. `sampling_by_thinking.on` / `.off` apply over `sampling` when
  `model.thinking.mode` is that word, after pi's model-then-thinking-level merge. A tiers
  entry may carry both, the bundle winning; a claude-code tier entry may not. Claude
  routes refuse sampling at load. Absent, the request is unchanged.
- **A transcript diary as a recall source, and recalled rows that say where they came
  from** (#265, #169). A bundle may name installed `techne.recall_sources` entry points in
  `memory.recall_sources: [daffyne]`; `TechneMemoryStore` adds them to techne's
  `recall.allowed_sources` in memory on every load, so nothing is written to the memory
  volume. `recall_hits` keeps a row's `ts` and `source_url` when the source gives them,
  and the agent now reads hits, not bare strings: the system prompt's block is headed
  `## What you remember`, opens with a short note saying what a `(memory)` line is and
  what a line with another source, a date and a link is (someone else's words from that
  time, to cite and never claim), and each bullet carries its provenance:
  `- (daffyne, 2026-05-06, file:///…/s1.jsonl#L13660) the request coalescing is actually
  cool`. A store with only `recall()` renders every hit as `(memory)`. The heading replaces
  `## Recalled context`, the unlabelled block a persona's "say I don't know yet" rule beat
  on Gemini Flash (#169). The runtime image can carry the reader: a `diary` extra
  (`daffyne>=0.1.0`), `--build-context daffyne=` or `--build-arg DIARY=1` on the
  Dockerfile, `make image DIARY=1`; off by default. The entrypoint exports
  `DAFFYNE_CONFIG=$TECHNE_HOME/daffyne.yaml` when that file is on the memory volume and
  nothing set it, so an operator ships an index as two files beside `techne.db`. The guide
  `daedalus guide diary` says how to seed a specialist from one.

### Fixed

- **The `memory.remember` tool no longer has the agent say what it did not save.**
  Its description told the model not to call it for anything the person did not
  ask to keep, and some models repeated that to people ("I haven't saved this,
  since you didn't ask me to"). The description now says to use the tool only
  for what was asked for, and to leave memory out of the reply otherwise.
- **`thinking: {mode: off}` no longer fails every call to a hosted model behind an
  OpenAI-compatible proxy.** On an `openai/` route, off sends the body field that
  Qwen-style servers read (`chat_template_kwargs`). A proxy in front of a hosted model
  refuses a body with that field, so every call failed, and with it the memory
  filter, which asks with thinking off (issue #316). A refusal that names the field
  is now answered by asking once more without it, and the client stops sending it.
- **A tool call's arguments and result are printed to the log with the value of a
  secret said in a sentence taken out**, as they are stored (issue #316).

## [0.11.1] — 2026-12-02

### Fixed

- **A Slack thread survives the agent's restart.** The transport kept its thread map in
  process memory only, so after a redeploy, a liveness kill or an OOM the next reply in a
  running thread started a blank conversation and the agent said the earlier message never
  reached it (tenishai/daedalus#305, seen when a runtime bump replaced a pod between a
  question and its "try again"). Every completed turn was already written to the journal
  on the memory volume under the same key; nothing read it back. Now a thread missing from
  memory is read back from the journal on its next reply, text and senders, labelled again
  (`journal.load`; once per thread per process). A thread the agent was following in
  `thread` mode is followed again: the journal row carries `followed` (a new column, added
  in place), set from the Task's `daedalus_followed` metadata. An agent with no memory
  volume has no journal and behaves as before. The `thread` wake notice and the manifest
  comment say the new truth; the startup lines say which of the two the agent has.

## [0.11.0] — 2026-12-02

### Changed

- **Time is the one bound on a task; a count of steps is not.** A task that needed an
  eleventh tool step used to end with "this task needed more than the 10 tool steps I'm
  allowed in one go". Four defaults change so that a bundle that sets none of them gets a
  loop that keeps working until it is done or its time is up:
  - `tools.max_steps` has no default. Unset means no count of steps; a bundle that wants
    one still sets it.
  - `task_timeout` defaults to 900 s (was 600).
  - `tools.on_exhausted` defaults to `wrap_up` (was `stop`), and the litellm engine lands
    before the deadline. It stops taking steps one model call's timeout before
    `task_timeout` (never more than a fifth of the task's time), cuts a model or tool
    call still running at that point, tells the model the call did not finish, and makes
    one last tool-free call for the best answer from what was found. The task is FAILED
    with 704, as a run past the deadline always was, and its text is the partial answer.
    With `on_exhausted: stop` the deadline cancels the run as before.
  - `tools.max_repeats` defaults to 5 (was off), and reaching it no longer ends the loop
    at once. The call that makes it N identical calls in a row is not run; its result
    tells the model the call is not working and to try something else or answer. If the
    model makes the same call again the loop ends and `on_exhausted` applies. `null`
    turns the guard off.

### Upgrading

- **A bundle that relied on the old defaults sets them.** For a hard stop after N steps
  set `tools.max_steps`; for the plain stop message set `tools.on_exhausted: stop`; for a
  tool that is meant to be called with the same arguments many times in a row set
  `tools.max_repeats: null` or a higher number. A caller that waits on a task should allow
  it 900 s.
- **`EngineTurn` has a `deadline` field** (the event loop's time at which the run is
  cancelled, or None). An engine may read it; one that does not is unaffected.
- **Trace events:** `loop_limit` may carry `reason: "time"`, and `repeat_refused` (name,
  count) is new.

### Added

- **A running a2a task can be canceled** (tenishai/cabal issue 508). `POST
  /a2a/tasks/{id}/cancel` and JSON-RPC `tasks/cancel` stop the task's handler, owner-checked
  like `tasks/get`, and wait up to 3 s for it to stop. The stored task ends CANCELED, not
  FAILED 704 as other cancellations still do (issue #201), and the dispatch request answers
  200 with it. A Claude Code run stops the way `task_timeout` stops it. cabal's CancelTask
  calls this route for a task it sent here.

- **A message from the room's chat says who sent it.** A task may carry
  `metadata.room_sender.email`, the signed-in person a room relayed the message for. The
  model reads it as the same line a Slack message gets, `(From <email>, in the room's
  chat.)`, so a rule that names people holds in chat as it does in Slack. It is believed
  only on a task whose verified sub is on the operator allowlist (`auth.operator_subs`, by
  default the room's `service:kobo` and `operator:*`); from any other caller, a colleague
  agent included, the key is dropped. The line is not journaled and the law hooks and
  recall still get the person's own words.

### Fixed

- **An agent over its spend limit says so in plain words.** When the model gateway refuses
  a call because the key's budget is used up, the task ended with the gateway's raw error
  (`agent error: <model>: ... Budget has been exceeded! ...`). It now ends FAILED with 702
  and the text "I can't answer right now: I've reached the spend limit set for my model
  calls. An admin can raise it; otherwise I can answer again once the limit resets." Both
  engines; a `spend_limit_reached` event carries the gateway's own words. The refusal is
  recognized by its wording (a LiteLLM proxy's), since the status code differs by version.

## [0.10.0] — 2026-11-28

### Added

- **A release publishes the runtime image.** Pushing a `vX.Y.Z` tag runs
  `.github/workflows/release.yml`: the whole test suite on the tagged commit, the image
  built and run natively on arm64, the version check, a vulnerability scan, then the
  multi-arch image to `ghcr.io/tenishai/daedalus-runtime` under the tag and the short
  sha, with SBOM and provenance, and the GitHub release with the digest in its text.
  Nothing else builds an image (agora issue 58). An installer that deploys agents from
  a published image pulls this one; nobody needs a sibling checkout or an index token.
  The Dockerfile pins the techne and liminal tags the build uses (`TECHNE_VERSION`,
  `LIMINAL_VERSION`) and upgrades the OS packages on every release build.

### Fixed

- **The runtime image's litestream matches the image's architecture.** `ARG TARGETARCH`
  had a default of `amd64`; under buildx's docker-container driver that default wins over
  `--platform`, so an arm64 build fetched the amd64 binary (`exec format error` at the first
  replicated agent). The ARG is bare now and the build runs `litestream version` as a proof.
  Images built for amd64 were never affected.

### Changed

- **Licence: MIT.** The project moves from AGPL-3.0-or-later to MIT, with the agreement of every contributor (tenishai/agora discussion 69). Releases already published keep the licence they shipped under.

### Upgrading

- **`LLMResponse` token counts are `int | None` now, not `int`** (issue #268). None means
  the provider reported no count; the LiteLLM adapter used to turn that into 0. Code that
  does arithmetic on `input_tokens` or `output_tokens` raises a `TypeError` on None, so it
  must handle None (`LLMResponse.tokens_spent()` still counts None as 0, for budgets).
- **Write a hook that wants the run record as `post_draft(draft, record=None)`.** A
  runtime older than this one calls every `post_draft` with one argument, so a required
  second parameter raises there, and a hook that raises blocks every reply. Agents in one
  room run mixed runtime versions. `record` is None on an older runtime and on the
  learnings lane.

### Added

- **A `post_draft` hook can see the run behind the reply** (issue #268). A hook with a
  second positional parameter gets a frozen `RunRecord`: the engine and model, the model
  calls (`turns`), each tool call with its outcome (`ok`, `empty`, `error`, `blocked`, or
  `unknown` for a Claude Code built-in) and duration, tokens per call and in total,
  `total_input_tokens` (cached or not, whichever engine ran), Claude Code's cost, the
  limit the run hit (`steps`, `repeats`, `context`, `budget`) and whether a reply was cut
  at max_tokens. A total is None if any call went unreported. One-parameter hooks are
  unchanged. What a hook returns replaces the reply in history, so text it adds is
  replayed to the model on the next turn, sent to an agent that consulted this one, and
  fed to the learnings summary. A check that reads the record and only logs or blocks is
  safe; a footer is not, yet.
- **Tool outcomes come from the code path, not from the result's first words.**
  `Agent._call_tool` returns a `ToolResult` (a `str` with an `outcome`), and the engines
  put it on the `tool_result` event. A real result that starts with `error:` is `ok`. A
  gateway refusal is `blocked`: a colleague-task refusal, and liminal's policy refusal on a
  call (JSON-RPC -32001), which a provider raises as the new `ToolCallBlocked`. liminal
  uses -32001 for every token failure too (expired, bad signature, untrusted issuer, a
  failed JWKS fetch), so a `blocked` call can be a gateway auth outage: read its message. A liminal
  or MCP result is `empty` when its content blocks hold nothing, judged with liminal's
  untrusted-result envelope set aside, and with or without the notice liminal PR 234
  appends inside it after any blank blocks. Whitespace and zero-width text are blank.
- **Two cache fields on `LLMResponse`:** `cache_read_input_tokens` and
  `cache_creation_input_tokens`, read from litellm's `prompt_tokens_details`.
- **Two trace events.** The LiteLLM engine emits `usage` for every model call (the model
  and the four counts, budget or not) and `loop_limit` with the limit it stopped on.
- **One usage line per finished chat task, where a pod can see it.** A new `task_usage`
  event carries the task's totals, and `daedalus run -v` (how pods run) prints it as
  `[usage] task: engine=… model=… turns=… input=… output=… cache_read=… cache_write=…`,
  `unknown` where none was reported. The same text goes to an INFO log line, which prints
  only where the host configures logging (daedalus sets up no handler). The per-call
  `usage` events are not printed, and there is no metric.

## [0.9.0] — 2026-11-21

### Upgrading

- **Each skill is stored once more, as its card.** At its first boot on 0.9.0, an agent
  whose bundle offers `skills.load` seeds every skill into memory again as its card (see
  Changed). Nothing to do; a bundle without `skills.load` keeps the whole text.
- **A person's Slack turn starts with a line naming who sent it and where.** The line reads
  `users.info` and `conversations.info`, so it is fullest with `users:read`,
  `users:read.email`, `channels:read` and `groups:read` (room-made apps carry them).
  Without them it names the user id or the channel id instead; nothing fails.

### Added

- **The model is told where each person's Slack message was said.** A rule can now name
  Slack channels ("only answer in these channels"), so the line above a person's turn
  ends with the conversation: `(From Ada Lovelace <ada@example.com>, in #sre-requests.)`,
  `in a direct message` for a 1:1 DM, `in a group message` for a group DM, and
  `in <#C0123>` when `conversations.info` cannot name the channel (room-made apps carry
  `channels:read` and `groups:read`). A DM's id says what it is, so it is never looked
  up; any other channel is read once an hour, and a failed read is tried again after a
  minute, the same as a person. Every person path names its channel: a message, a
  reaction that wakes the agent, a pick from its choices, a slash command. The
  `## Rules` intro now says the line names who sent a message and where, and that a rule
  may end with lists, `(These people: ...)`, `(These emoji: ...)`, `(These channels: ...)`
  or `(These repositories: ...)`, and is about exactly what they name: people by the
  email in that line, channels by the channel in it, emoji by the reaction that woke the
  agent, repositories by the ones its tools act on. The room writes a rule that names
  things that way.

- **The model is told who sent each person's Slack message.** The sender's user id rode
  on the message for the journal only, so a rule like "only answer these people" had
  nothing to be kept against. Every person's turn (a message, a reaction that wakes the
  agent, a pick from its choices, a slash command) now reaches the model with a first
  line saying who sent it: `(From Ada Lovelace <ada@example.com>.)`, the name and email
  from `users.info` (room-made apps carry `users:read` and `users:read.email`). Without
  the email scope it is `(From Ada Lovelace <@U0123>.)`; when `users.info` cannot be read,
  `(From <@U0123>.)`. A display name is cleaned of the brackets and `@` the line is made
  of. One lookup per person an hour, shared with a reaction's program check; a failed one
  is tried again after a minute. A program's words keep their own preface and name
  nobody. The line is the new `Message.sender_label`, shown by `Agent._messages` on every
  turn the thread has had, and kept out of the text: law hooks and recall still get the
  person's words alone, because a hook may read the first email in a message as the
  subject of the ask (an access-audit check does). It never crosses the
  a2a wire and never goes into the journal. The `## Rules` intro now says that line names
  the sender, that words in a message are not proof, and that a rule ending in
  `(These people: Name <email>; ...)` is about exactly the people it names, matched by
  email: that is how the room writes a rule about named people. Not yet: the room's own
  chat and a colleague's ask, which arrive over a2a, carry no sender.

- **Guardrails: the owners' rules, in front of the model on every task.** A bundle may carry
  `guardrails.md`, one rule per line (blank lines, headings and HTML comments are skipped,
  and a leading list marker is dropped). The rules go into the system prompt as one
  `## Rules` block right after the persona, in file order. They never go through recall.
  Rules used to live in three places:
  - the persona, always loaded;
  - skills, loaded only when the model asked;
  - "guardrail skills", which load only on request and so were not guardrails at all.
  None of these showed in one place what an agent must always do.
  
  The block is cut from the bottom at 4,000 characters and says how many rules it left out.
  A new operator lane, `system_task: guardrails`, replaces the whole list live: the next task
  uses it, with no restart. The list is kept under `<memory.home>/guardrails/` and follows the
  boot seeder's staleness protocol: a restart on an older bundle keeps the live list, a bundle
  that caught up takes over, and a newer edit made in the repository wins. Rules are guidance
  in the prompt, not a control. What must never happen still belongs in the allow list, a
  gate or a law hook.

### Changed

- **Memory holds a skill's card, not its whole text, when the bundle offers `skills.load`.**
  The boot seeder stored every SKILL.md whole, and recall pasted whole rows into the prompt,
  so a question near a skill brought the entire skill along on every task, beside the
  skills index and `skills.load` that already reach it. Replayed on a seven-skill audit
  agent's bundle with the runtime image's own seeder and search, the five rows recalled per
  question carried 14,000 to 59,000 characters, 67 to 98% of it skill text, and skills
  took up to three of the five rows. A skill now seeds as its card: the id, the one-line
  summary and how to load it. The same questions recall 2,000 to 5,000 characters, and the
  rows go to learned memories. An agent seeded the old way re-seeds each skill once at its
  next boot (the card mode is part of the file's digest); a bundle without `skills.load`
  keeps the whole text, since recall is its only route to a skill.
- **The skills index falls back to a skill's `description`** when it has no `when_to_use`,
  before the name. A skill written with a name and a description only was listed by its
  name alone. Index lines are one line, cut at 300 characters.

## [0.8.0] — 2026-11-14

### Upgrading

- **Another Slack app's @-mention now wakes an agent.** It used to be dropped. The turn runs
  with knowledge-only tools by default, the same ceiling as a colleague's ask; set
  `SLACK_BOT_MENTIONS=off` on an agent to keep the old behaviour (see Added).

### Added

- **One agent can ask another in a Slack channel.** A message a bot wrote was dropped whole,
  so an agent that @-mentioned another agent got silence. Another app's `app_mention` now
  wakes the mentioned agent. `SLACK_BOT_MENTIONS` sets what that mention may do:
  `knowledge` (the default) answers it the way a colleague's ask over the switchboard is
  answered, with knowledge-only tools and no borrowed credential (tenishai/kobo#310),
  because some apps post text an outsider wrote and a mention inside it must not drive an
  agent's access; `full` gives it the tools a person's mention gets; `off` drops it. An
  agent never answers its own words, a bot's plain message is still dropped in every wake
  mode, and a bot's words are labelled as a program's in the thread's history. Two bounds
  end a loop between agents: three bot-woken turns in a row in one thread, after which the
  mention gets a stop-sign reaction and no answer until a person speaks to the agent there,
  and thirty an hour from one sending app.
- **A reaction can wake an agent in Slack.** `SLACK_WAKE_EMOJI` names the emoji, separated
  by commas (`ticket, eyes`); unset, a reaction is dropped as it always was. It works in
  every wake mode: a named emoji added to a message in a channel the agent is in asks the
  agent about that message. The agent reads the message, the person who reacted is the
  requester, and the answer lands in that message's thread (which a `thread`-mode agent
  then follows when the message started it). The rest is not configurable: a removed
  reaction never wakes it, one message wakes it once per emoji however many people add the
  same one, and its own reactions never do. A reaction another app left is treated the way
  another app's mention is (`SLACK_BOT_MENTIONS`, same bounds), and a reactor Slack will
  not identify is never taken for a person. People's reactions start at most sixty turns an
  hour; past that the message gets a stop-sign reaction and no answer. The app needs
  `reactions:read`, the `reaction_added` event, and `channels:history` / `groups:history`
  or `reactions:read` to read the message; `users:read` tells a person from a program.

- **An agent in Slack can post, offer choices, pin and bookmark.** A bundle with a
  `kind: slack` transport block now gets four tools once its bot token is set, each still
  subject to `tools.allow` like any other (`slack.*` allows them all): `slack.post_message`
  (a message in the conversation it was asked in, or in another channel, where it names the
  person it is sent for), `slack.offer_choices` (a question with buttons, or a menu past
  five choices), `slack.pins` and `slack.bookmarks` (add, remove, list). A tool called with
  no channel acts where the task was asked; a block's `channel` list is also the list of
  other channels the tools may reach. A turn a program asked for (a colleague's ask, another
  app's mention) never gets them. With the `chat:write.public` scope a post reaches a public
  channel the agent was never invited to; pins need `pins:read` / `pins:write`, bookmarks
  `bookmarks:read` / `bookmarks:write`. Slack's refusals come back as a sentence that names
  the missing scope.
- **A click and a slash command reach the agent.** The first pick from choices the agent
  offered rewrites that message to say who chose what, removes the buttons, and runs as that
  person's next message in the thread; nothing about an offer is kept in memory, so a
  restart between the offer and the pick loses nothing. `/its-command some words` posts a
  message in the channel saying who asked what and the agent answers in its thread; an
  empty command, or one in a conversation the agent cannot post in, is answered to that
  person alone. A command is answered only in a conversation the agent is in;
  `SLACK_COMMAND_PUBLIC=on` also answers in a public channel it was never added to. Over Socket Mode these are the `interactive` and `slash_commands` requests.
  Over HTTP the relay forwards them to the same `POST /slack/events`: a `block_actions`
  payload as Slack sent it, and a command's form fields as one JSON object with
  `"type": "slash_command"` added. A repeated `trigger_id` runs once. The app needs
  interactivity turned on and a slash command (with the `commands` scope) pointed at the
  relay or the socket.

### Fixed

- **A person's upload in a thread the agent follows is no longer dropped.** Slack marks a
  message that carries a file `file_share` and a thread reply also sent to the channel
  `thread_broadcast`. Both were dropped with the edits and joins, so in `thread` and
  `channel` wake modes a screenshot posted without a mention never reached the agent
  (a mention still worked, through `app_mention`). Both now go through the wake rule like
  any other message a person wrote. Edits, joins, deletions and a bot's uploads stay dropped.

## [0.7.1] — 2026-11-11

### Upgrading

- **`pip install "tenish-daedalus[claude-code]"` no longer brings mcp 2.x or uvicorn.** Only
  the loopback MCP bridge (`engines/bridge.py`) needed them, and no engine uses it. An
  environment that runs the bridge installs the new `bridge` extra (see Changed).
- **A slack transport block may be `optional: true`.** Such an agent boots with no Slack
  token in its environment and serves Slack once one is there; a block without the flag
  still fails boot without a token, as before. A room that wires Slack dormant at birth
  needs this release (tenishai/kobo#434).

### Added

- **`audit.trace`: the access-provenance chain in a fixed order** (`tools.audit_trace`). An
  auditing agent asked "when did this person get this access, and who approved it" used to
  pick its own steps from a skill, and sometimes skipped one, searched a partial name, or
  stopped at the first empty search. The tool runs the chain itself over the agent's own
  lanes: the provisioning log's adds, removes and account lifecycle; the access-request
  tickets naming the person's full email in a window around each add, each checked for
  naming the group, its created time and its approval; the approval recorded nearest before
  the add chosen as the authorization; and the request thread the ticket (or its parent)
  names, else an anchored search that keeps only a thread carrying the ticket's key. On when
  `tracker_site` and `tracker_project` are set; needs `cloudtrail` and `slack_read` on.
- **`slack.find_threads` reads replies too.** A request bot's opening message often names the
  requester by Slack id, and the email appears only in a reply, so a root-only scan answered
  "no thread" for a thread that existed. The find now also reads the replies of up to 150
  threads in the window. **`slack.read_thread` shows who posted and who reacted**: each
  message's author and reactions with the reacting users (the approval is often a reaction),
  resolved to names and emails when the app has `users:read`, and said plainly when not.
- **`cloudtrail.query_provisioning` returns account creation** (`user.lifecycle.create`), the
  real answer to "when was this person onboarded".

- **An agent image is the runtime and nothing else** (one runtime, bundles as artifacts;
  tenishai/kobo#434). With `BUNDLE_ARTIFACT` in the pod's environment the entrypoint pulls
  the bundle from that registry artifact at start (`docker/bundle_pull.py`: one gzip
  tarball layer, a Google access token from the pod's own identity, the last pulled bundle
  kept on the agent's volume for a start the registry cannot serve); without it the image's
  own `/bundle` runs as before. Memory replication moved into the runtime image: with
  `MEMORY_REPLICA_BUCKET` set the entrypoint writes the litestream config and runs under
  it, so an agent's Dockerfile no longer adds litestream or its own entrypoint. A slack
  transport block marked `optional: true` serves only once a Slack token is in the
  environment, instead of failing boot: the room wires Slack dormant at birth, and adding
  it later is a Secret and a restart.

### Changed

- **The `claude-code` extra no longer requires mcp 2.x** (tenishai/ergon#34). It needed
  `mcp>=2.2` and uvicorn only for the loopback MCP bridge (`engines/bridge.py`, PR 107), which
  no engine uses: the Claude Code engine serves its tools through the Agent SDK's in-process
  MCP server (PR 108). `claude-code` is now `claude-agent-sdk` alone, which accepts mcp 1.x or
  2.x, so it co-installs with kobo's `mcp>=1.15,<2` and ergon's version set can include it. The
  bridge's requirements are a new `bridge` extra, and the bridge refuses to start on mcp 1.x
  with a message naming that extra. CI runs the `claude-code` extra on mcp 1.x as a third leg.

### Fixed

- **The streamed reply opens with the agent's face too** (tenishai/daedalus#251). 0.7.0 put
  the icon on `chat.postMessage` only; a reply that streams (`chat.startStream`, the path a
  room agent answers on) opened without it, so Slack showed the app's default picture on
  every answer. The stream now carries `SLACK_ICON_URL` as its icon the same way, and falls
  back to plain when the app lacks `chat:write.customize`.

## [0.7.0] — 2026-11-03

### Upgrading

- **A custom `ToolProvider` is withheld on a colleague's task unless it says otherwise.**
  An agent answering another agent (`cabal_delegation_depth` ≥ 1) is now offered only
  tools whose provider sets `knowledge_only = True` (see Changed). A provider that only
  reads the agent's own material should set it to stay offered there.
- **Bundles that use `tools.workspace` or `tools.bind` need this release.** kobo validates
  bundles against its vendored copy of `docs/bundle.schema.json`, so refresh that copy
  before kobo builds one.

### Added

- **The agent's face on every Slack message.** With `SLACK_ICON_URL` set (the room
  serves the agent's own picture there) and the app's `chat:write.customize` scope,
  every `chat.postMessage` carries that picture as its icon, chunks included; an
  owner changes the face in the room and Slack follows on the next message. An app
  installed before the scope refuses the field once, and the transport posts plain
  from then on, never dropping a message.

- **One agent can work a different checkout on each task** (tenishai/daedalus#247,
  for tenishai/agents#171). `tools.workspace.parent` names a directory of prepared
  per-task folders, and a builtin `files` or `exec` root written as the literal
  `{workspace}` (or `{workspace}/sub`) is filled per task. Task metadata
  `daedalus_workspace` holds one folder name, never a path. A name that isn't one plain
  folder, a symlink out of the parent or a missing folder fails the task with 701 before
  any tool is listed, so a caller can choose which folder a task uses but never widen the
  roots. The token without a parent, a parent that isn't a directory (checked whenever it
  is set), or a sub-root with `..` fail at load; a parent removed after load fails the task
  with 701. The Claude Code engine runs in the task's workspace, ahead of
  `engine.claude_code.cwd`. `tools.bind` (`{tool: {argument: dotted.metadata.path}}`)
  fills a tool's arguments from task metadata on every call, before the approval gates.
  Bound arguments are removed from the listing the model sees, whatever the model sends
  for them is overwritten, and a missing value fails the call; a bind key that matches no
  offered tool emits `bind_unmatched`. `daedalus run -m … --metadata '<json object>'`
  merges into the one-shot task's metadata, so a launcher can name the workspace and
  bound values. A bundle with neither field behaves as before. `docs/bundle.schema.json`
  regenerated, so kobo's vendored copy needs refreshing for bundles that use them.

- **The thinking budget is kept apart from the visible reply's, and a cut reply says why
  in the log** (tenishai/daedalus#240). A one-line answer hit the 8192 `max_tokens` cap
  twice on one day because the provider counted the model's thinking against it.
  `model.thinking` (`mode: auto|off|on`, default `auto`; `budget_tokens`, default 4096,
  floor 1024) is new: for Claude routes, `on`, and `auto` on a 3.7-or-later id, send
  litellm's `thinking={"type": "enabled", "budget_tokens": N}` with the request's
  `max_tokens` raised by N, so the answer keeps its whole budget (litellm translates the
  shape for the models that take an effort level instead); `off` sends nothing. For
  OpenAI-compatible routes (`openai/`, `hosted_vllm/`) `off` and `on` send
  `chat_template_kwargs.enable_thinking` in `extra_body`; `auto` sends nothing. Every
  provider fact is one table in `daedalus.llm`. When a reply finishes with reason
  `length`, `LiteLLMClient` logs one INFO line with the model, the ceiling sent, the
  completion tokens and the reasoning tokens when the provider reports them; the
  truncated sentence on the reply is unchanged. A tiers-file entry may set `max_tokens`
  and `thinking`, filled when the bundle is silent, so a deployment raises the ceiling per
  tier; the bundle default stays 8192. `model.max_tokens` now carries a description and
  refuses zero. A bare YAML `off`/`on` under `thinking.mode` is read as the word, not the
  boolean YAML 1.1 makes of it. `docs/bundle.schema.json` regenerated; the greeter golden
  bundle carries the new block.
- **Slack events can arrive over HTTP, with no app-level token** (tenishai/kobo#304,
  tenishai/kobo#371). The a2a app gains `POST /slack/events`: the room's relay
  forwards Slack's event envelope exactly as Slack posted it, with the header
  `X-Kobo-Relay-Secret` equal to the agent's `SLACK_RELAY_SECRET` (503 while that env
  is unset, 403 when it differs). The route answers `200 {"accepted": true}` at once
  and schedules the same `handle_event` Socket Mode calls, so threads, wake modes,
  streaming, approvals and images are untouched; a `url_verification` body gets its
  challenge back. Transport choice at start: `SLACK_APP_TOKEN` present means Socket
  Mode exactly as before and the route answers 404; absent, with `SLACK_BOT_TOKEN`,
  means the HTTP way in and no socket is opened. One boot line says which. Both ways
  in pass through `SlackTransport.admit`, which drops a repeated `event_id` (the last
  2000 remembered) before the existing `(channel, ts)` dedupe. Existing agents, which
  all have the app-level token, change nothing.
- **`engine.claude_code.cwd` sets the directory Claude Code works in** (tenishai/daedalus#242,
  PR 243), passed to the Agent SDK as `cwd`. A path that isn't a directory fails the load
  when the claude-code engine runs the bundle; the litellm engine, which never uses it,
  still loads the same bundle. Schema regenerated.
- **The `cloudtrail` sidecar can lease its credential instead of assuming a role.** With
  `tools.cloudtrail.bab_url` and `bab_integration` set, the pod asks the room's permission
  service (bab) for a one-hour credential, proving itself with the service account token
  projected at `bab_token_file` (default `/var/run/secrets/bab/token`, audience `bab`).
  The service holds the role, narrows the session to what this agent was granted and names
  the agent in it; the pod assumes nothing and `role_arn` may be omitted. A refusal comes
  back to the model as a sentence ("I do not hold X on Y; ask my owner to request it"), a
  pending approval as "waiting for approval", and an unreachable service means no new
  credential while a cached one keeps working until it expires. The credential is re-asked
  for at least once a minute, so a grant the owner revokes stops the next call within a
  minute rather than when the hour runs out.

### Changed

- **An agent answering another agent gets knowledge-only tools** (tenishai/kobo#310, the
  strict model). When a task arrives with `cabal_delegation_depth` ≥ 1, the tools offered
  for that task are only those from providers that declare `knowledge_only = True`
  (today: `skills.load`); MCP and gateway tools, the github, jira, cloudtrail and slack
  sidecars and `colleagues.ask_colleague` are withheld (event
  `tools_withheld_for_colleague`, names listed), and the `## You are answering a
  colleague` prompt block now says so and names whose owner can request a tool the answer
  needs. As a second wall, the cloudtrail lane, the github broker mint and a liminal
  gateway call refuse on such a task before anything leaves the pod, with one sentence:
  "I can't use my own access for a task another agent asked for; your owner can request
  <permission> for <agent> on its Access page." Tasks a person started are unchanged.
  Outbound asks now carry `daedalus_asked_by: <this agent's name>` beside the depth key,
  a cross-repo string contract like `cabal_delegation_depth`; cabal copies metadata
  through verbatim. A custom `ToolProvider` that only reads the agent's own material
  should set `knowledge_only = True` to stay offered on a colleague's task; the default
  is credentialed.

### Fixed

- **MCP tool results keep the file an embedded resource carries** (PR 238). The `mcp`
  provider flattened a result to its text blocks, so a server that returns a file as an
  `EmbeddedResource` (GitHub's hosted MCP server answers `get_file_contents` that way)
  reached the model as one confirmation line. `result_text` now renders each resource's
  text after a line naming its uri and mime type, names a binary resource without
  expanding it, and still skips image blocks.

## [0.6.1] — 2026-10-31

### Upgrading

- **`memory.personal: techne` needs techne 0.19.1 or later** (tenishai/daedalus issue
  #228). The `techne` extra now requires `tenish-techne[vectors]>=0.19.1`, and an older
  techne fails the bundle at load with a `BundleError`. Reinstall with
  `pip install -U 'tenish-daedalus[techne]'` from the tenish index.

### Fixed

- **CI runs the techne-backed tests on every push and same-repo PR** (tenishai/daedalus
  issue #48). The `techne` job cloned the private techne repo, which this repository's
  CI token can't read, so it only ran by hand and failed. It now installs
  `tenish-techne` from the tenish index through the `techne` extra, with the read-only
  index token in the `TENISH_INDEX_TOKEN` repository secret.

- **The litellm engine accepts a tool name the model returned without its server prefix**
  (tenishai/daedalus issue #167). Gemini sometimes sends `remember` for
  `colleagues__remember`, and the call was refused as unknown. A bare name now resolves
  when exactly one offered tool ends in it; an ambiguous or unknown name is refused as
  before, and the allowlist check still runs on the resolved name. The trace records a
  `bare_tool_name` event when this happens.

- **The open-listener warning names the bundle and goes to the log** (tenishai/daedalus
  issue #204). An a2a transport on an address other than loopback with no `auth` block
  already printed a stderr warning; it now goes through logging at WARNING when the
  process has configured logging (else stderr, once), and the text names the
  bundle and `host:port`, says anyone who can reach it can use every tool the allowlist
  admits, and says to add `auth`. It still serves; loopback and `auth` stay quiet.

### Added

- **A model-free `scripted` engine for tests** (tenishai/daedalus issue #227). With
  `DAEDALUS_SCRIPTED_ENGINE=1`, `--engine scripted` runs one command per message instead of
  calling a model: `remember: <fact>` commits through the agent's memory store,
  `recall: <query>` replies with the store's hits as a JSON list of `content` and `source`, and
  `call: <tool> <json args>` calls a tool through the same allowlist, approval gates and
  tool provider the litellm engine uses. Anything else fails the task with reason 704.
  Without the variable the engine is refused at load. `EngineTurn` gains an optional
  `memory` field for it.

### Changed

- **techne memory reaches the team pool** (tenishai/daedalus issue #228). `TechneMemoryStore`
  still recalls up to k of the agent's own memories from its knowledge, and now adds up to
  k rows from other stores through `techne.api.recall`, the same recall `techne_recall`
  runs: a fact another agent published comes back from an installed recall source such as
  techne-archivist-sync, or from a federated store. `recall_hits()` says where each hit
  came from (`local`, or the source's or store's name, e.g. `liminal_archivist`). At the
  end of each task, including one finished by `resume()`, the agent calls
  `techne.api.publish()` once, which sends knowledge carrying one of techne's
  `archivist_publish_tags`; with that list empty, techne's default, nothing is sent.
  `MemoryStore.commit` takes `tags`, and the scripted engine's `remember:` turns `#words`
  into tags. `memory.home` now also supplies techne's config.yaml.
  The agent's own recall now leaves out soft-archived knowledge, as `techne_recall`
  does; before, it returned it (tenishai/daedalus issue #233).

## [0.6.0] — 2026-10-26

### Upgrading

- **`tools.builtin.files` refuses roots that serve the host** (tenishai/daedalus issue
  #199). `roots: ["/"]` used to load, and `files.read` then served `/proc/self/environ`,
  the agent's whole environment, to anyone who could message it. A root is now refused at
  load, with a `BundleError` naming it, when it is `/`, at or under `/proc`, `/sys`, `/dev`,
  `/run` or `/etc`, `$HOME` or any directory above it, or at or under `$TECHNE_HOME`.
  Symlinks are resolved first. A bundle with such a root fails to boot until the root names
  a workspace directory.
- **Text tool calls are salvaged only inside tags, and only for self-hosted models by
  default** (tenishai/daedalus issue #200). The litellm engine used to run any tool-shaped
  JSON it found in a reply, including JSON the model only quoted, so a caller could ask
  the model to repeat `{"name": "exec__run", ...}` and have it run, skipping the model's
  own decision to call. Salvage now reads only JSON inside `<tool_call>` or `<tools>` tags,
  and it runs only when the new `tools.salvage_text_calls` is true. Unset, it is on when
  `model.api_base` is set (a self-hosted endpoint such as vLLM) and off otherwise. A
  self-hosted model that leaks bare JSON outside tags is no longer salvaged; its reply comes
  back as text. `docs/bundle.schema.json` gains the field, so a vendored copy (kobo)
  needs re-vendoring to accept it.
- **`GET /events` needs a token when the a2a transport has `auth`.** Send the same
  `Authorization: Bearer <cabal-minted JWT>` the POST routes take (same issuer and
  audience); without it the route returns 401. Bundles with no `auth` block are unchanged.
  kaminos's trace proxy sends no token, so its trace pane, like its test chat, works only
  against bundles without `auth`.
- **`/events` no longer carries tool arguments, tool results or reasoning text by default.**
  `tool_call`, `tool_result` and `reasoning` events go out with `arguments_chars`,
  `content_chars` and `text_chars` in place of the content; names and every other event
  are unchanged. Set `DAEDALUS_TRACE_CONTENT=1` in the agent's environment to send the
  content as before. `run -v` and the Slack progress lines read the in-process bus and
  still see everything.
- **The operator lanes admit only allowlisted subs.** teach, knowledge, tool and
  learnings tasks are refused unless the verified sub is `operator:<anything>` or exactly
  `service:kobo`, the sub kobo's deploy docs mint for `CABAL_OPERATOR_TOKEN`. If your
  room's token uses another sub, the agent emits `teach_refused` (and the other
  `<lane>_refused` events) with that sub; add it to the a2a transport's `auth` block:
  `operator_subs: ["operator:*", "<your kobo sub>"]`. A list replaces the default, and an
  entry ending in `*` matches by prefix. kobo falls back to its archive commit when the
  instant lane refuses, so a refused teach lands at the next rebuild instead of being lost.
- **Tasks now have a deadline, and model calls a timeout.** An engine run that takes
  longer than `task_timeout` (agent.yaml top level, seconds, default 600) is cancelled,
  tool calls included, and the task fails with reason 704. A litellm model call that
  takes longer than `model.request_timeout` (seconds, default 120; a tiers-file entry can
  set it for its model) fails with an `LLMError`; before, litellm waited up to 6000 s. A
  bundle whose tasks legitimately run longer must raise `task_timeout`. Both fields are
  new in `docs/bundle.schema.json`, so a copy vendored elsewhere (kobo) needs
  re-vendoring to accept them.
- **`POST /a2a/tasks` with an id the agent already holds now returns 409.** It used to
  replace the stored task. cabal and kobo mint a fresh id for every dispatch, so they are
  unaffected; a caller that reuses ids must send a new one. This applies with or without
  `auth`.
- **With `auth`, a task answers only to the sub that created it.** `tasks/get` and a
  `message/send` continuation from any other sub, or from a token with no sub, get the
  same error as an unknown id. cabal's re-mint copies the caller's sub, so a person or
  kobo continuing its own task through cabal is unaffected. Without `auth`, every task
  stays visible to every caller, as before.

### Added

- **`daedalus guide`** lists the guides that ship in the package, and `daedalus guide
  welcome` prints the tour: what daedalus is, where techne, liminal, cabal and kobo fit,
  and every engine, tier, tool provider, approval tier, transport, memory option, timeout
  and extra, with when to reach for each. `daedalus guide design` prints docs/design.md.
  An unknown name exits non-zero and lists the valid ones.
- **`docs/bundle.schema.json` describes four fields**: `tools.builtin` (its groups, and the
  files roots refused at load), `tools.salvage_text_calls`, `model.request_timeout` and
  `task_timeout`, so an editor reading the schema shows them.

### Changed

- **The a2a boot line names its auth regime, and an open listener warns** (tenishai/daedalus
  issue #204). The line now reads `(a2a listening on 0.0.0.0:8080, NO AUTH)` or `..., JWT
  auth)`, and with no `auth` block on an address other than loopback the runtime also prints
  a WARNING to stderr: anyone who can reach the port can send it tasks. It does not refuse
  to start, because kobo writes no `auth` block when cabal isn't configured.
- **CI runs `scripts/check_arch_cards.py`** in the `test` and `fork-pr` jobs (issue
  #206), so a change to an anchored file without its architecture card fails the build
  instead of merging.

### Security

- **litellm is pinned exactly, to 1.104.2** (PR #193). The pin replaces a range, so a fresh
  install can no longer pick up a newer litellm; it went in after litellm 1.107.0 on PyPI
  (2026-10-21, since quarantined) shipped a credential stealer. Raise it only to a release
  someone has checked.
- **The `/events` trace stream is behind the transport's verifier.** It used to answer
  without a token even when `auth` was configured, and its replay of the last 100 events
  included full tool results: files the agent read, Slack threads, colleague answers.
  Anything that could reach the pod's port could read them (issue #196).
- **The operator-lane gate is an allowlist** (issue #195, closing issue #47). It used to
  refuse `persona:`, `agent:` and bare `operator` and admit every other verified sub, so a
  service token minted for something else could deliver a tool file, which the agent runs
  as itself at its next boot. The code and docs no longer call the tool file's
  import-statement check validation: it is a lint, and `__import__("os")` passes it.
- **a2a tasks belong to the caller that created them** (issue #197). Any token cabal
  minted for the agent's audience could read another caller's task with `tasks/get`,
  append a turn to it with `message/send`, or replace it through `POST /a2a/tasks` with
  the same id, so an agent-to-agent token could read a human operator's conversation.
  The transport now records the verified sub on each stored task and answers other subs
  as if the task did not exist, and refuses a repeated id with 409.

### Fixed

- **The a2a task store and the Slack thread map are bounded** (tenishai/daedalus issue
  #202). Both grew for the life of the pod, Slack threads with their images, until a busy
  agent was OOM-killed. The a2a store keeps at most 1000 tasks and drops the least recently
  stored finished ones (a running task is never dropped; a dropped id answers like an
  unknown one). Slack keeps the 500 most recently used threads, and a dropped thread starts
  a fresh conversation. Images still stay in a kept thread's history.
- **The files builtin and the checkpoint store no longer block the event loop**
  (tenishai/daedalus issue #205). A `files.search` over a large root, a large read or a
  sqlite checkpoint write ran on the loop and stalled every other coroutine, `/healthz`
  included. They run on a worker thread now, and `files.search` stops after 10 seconds,
  walk included, with a note saying how many files it searched and that a missing match is
  not an absent one. A regex with catastrophic backtracking on one line is still not
  bounded.
- **Under auth, a reused `contextId` no longer replaces another caller's journal row**
  (tenishai/daedalus issue #212). The journal kept one row per `context_id`, and a fresh
  `message/send` takes the caller's `contextId`, so sub B could send A's id and replace A's
  row, which is the learnings summarizer's source. Rows now carry the task's verified sub,
  and the upsert replaces only a row with the same `context_id` and owner. Without auth
  every owner is empty and nothing changes; an existing `journal.db` gains the column in
  place.
- **`docs/design.md` §3 no longer claims three security properties the code doesn't have**
  (tenishai/daedalus issue #203). Gate plans carry the call's full arguments and the Slack
  approver posts them verbatim; nothing parks a task in `input-required`; and core has no
  masking or placeholder-refusal primitives. The section now says so, and names the one
  redaction that exists (the `/events` trace).
- **A hung provider no longer holds a task for up to 100 minutes, and a failed a2a task
  no longer stays WORKING** (issue #201). litellm's default request timeout is 6000 s and
  nothing else bounded a task, so a stalled provider kept the request open after cabal
  had given up, `tasks/get` answered WORKING until the pod restarted, and the Slack
  thread kept its eyes reaction. Model calls now time out, the engine run has a
  deadline that cancels whatever is in flight, and a run past it ends FAILED with reason
  704 on every transport. When an a2a handler raises or is cancelled, its stored task is
  marked FAILED with reason 704; the HTTP and JSON-RPC errors are unchanged.


## [0.5.5] — 2026-10-15

### Upgrading

- No bundle or config change. The `## Clock` section ends with one more line, an
  instruction about relative dates. Anything that reads or matches the system prompt
  should expect it.

### Changed

- **The `## Clock` section tells the model to state today's date before working out a
  relative one.** After the past-week line it now says: "Before you reason about any
  relative date (yesterday, last Tuesday, two weeks ago), write out today's date and
  weekday from the lines above, and read the date from the list instead of counting.
  When you build a search window or filter from a relative date, say the dates you are
  using." On 0.5.4 a model asked a task question containing "last Tuesday" used a
  Wednesday a week earlier and searched the wrong days, although the list had the right
  date; with the same instruction in the question it was right (tenishai/daedalus#184).
  Whether the sentence in the section has the same effect is checked downstream. Pull
  request tenishai/daedalus#185.

## [0.5.4] — 2026-10-14

### Upgrading

- No bundle or config change. The `## Clock` section is two lines longer: after
  `Current time (UTC): …` it now carries `Yesterday: <Weekday> <date>` and
  `Past week: <Weekday> <date>, …` for the seven days before. Anything that reads or
  matches the system prompt should expect them.

### Changed

- **The `## Clock` section lists yesterday and the past week.** After the current-time
  line it now carries `Yesterday: Tuesday 2026-10-13` and
  `Past week: Tuesday 2026-10-13, Monday 2026-10-12, …`, seven days back, all from the
  same UTC reading. With only today's weekday, one model asked "What is today's weekday?
  Then give the date of last Tuesday." named a Wednesday or a Thursday, contradicting
  its own count (tenishai/daedalus#181). The section is two lines longer. Pull request
  tenishai/daedalus#182.

## [0.5.3] — 2026-10-14

### Upgrading

- No bundle or config change. The clock line's format changed from
  `Current time (UTC): <ISO 8601>` to `Current time (UTC): <Weekday> <ISO 8601>`, and it
  moved from after the skills index to a `## Clock` section right after the persona.
  Anything that reads or matches the system prompt should expect the weekday and the new
  position.

### Changed

- **The clock line names the weekday and has its own heading.** It now reads
  `Current time (UTC): Wednesday 2026-10-14T11:38:14+00:00`, under a `## Clock` heading
  placed right after the persona and before the skills index. An agent given only the ISO
  date called a Wednesday a Thursday and placed "last Tuesday" on a Monday
  (tenishai/daedalus#175). The weekday comes from the UTC reading and a fixed English
  list, not the pod's locale. Before, with skills assigned, the line followed the skills
  index and read as part of it (tenishai/daedalus#173). Pull request tenishai/daedalus#176.

## [0.5.2] — 2026-10-14

### Upgrading

- No bundle or config change. The system prompt gains a `Current time (UTC)` line after
  the persona and skills index, so it is a few tokens longer and differs from one task to
  the next. Within a task it is re-sent unchanged, so turns after the first still hit the
  prompt cache.

### Added

- **Every task tells the model the current time.** The system prompt now carries a
  `Current time (UTC): <ISO 8601>` line after the persona and skills index, read from the
  pod's clock when the task starts (tenishai/daedalus#171). Before, nothing in the prompt
  carried a date: one agent said it didn't know the date, and another invented one and
  named a source that doesn't exist. The learnings task already passes the day it
  summarises, so it is unchanged. Pull request tenishai/daedalus#172.

## [0.5.1] — 2026-10-13

### Upgrading

- No bundle or config change. A room that receives learnings sees two differences: a
  candidate from its own chat carries `said_by: "user"`, and a candidate whose attribution
  fails verification isn't sent. kobo's `learnings_require_attribution` switch is safe to
  turn on once every agent runs 0.5.1.

### Changed

- **The learnings task no longer sends unattributed candidates.** This changes what the
  room receives (tenishai/daedalus#165). An empty `said_by` used to mean either a plain
  `user:` turn (a user with no sender id, which is how the room's own chat arrives) or an
  attribution that failed verification, and the room couldn't tell which. A plain `user:`
  turn now comes back as `said_by: "user"`, checked against those turns like any named
  speaker, and a candidate whose quote isn't in the named speaker's own turns is dropped.
  A room that shows `said_by` verbatim will show `user` for candidates from its own chat.
  Pull request tenishai/daedalus#166.

## [0.5.0] — 2026-10-12

Everything since v0.4.0 (2026-09-14), 57 commits.

### Upgrading

- **The distribution is now `tenish-daedalus`** (was `daedalus` in 0.4.0): every released
  tenish Python distribution is named `tenish-<project>`. The import package
  (`import daedalus`) and the `daedalus` command are unchanged. Run
  `pip uninstall daedalus tenishai-daedalus` before installing 0.5.0: v0.4.0 installed as
  `daedalus`, and a checkout of main between tenishai/daedalus#138 and this release
  installed as `tenishai-daedalus`; pip treats each name as an unrelated project and would
  leave the old one beside the new. Extras install as `tenish-daedalus[a2a]`, and
  `pip show tenish-daedalus` looks it up. `__version__` is still the literal in
  `src/daedalus/__init__.py`, so `daedalus version` is right with any install; reinstall an
  editable checkout (`pip install -e ".[dev]"`) anyway so pip's record carries the new name.
  `v0.5.0` is the first tag that builds `tenish-daedalus`; `v0.4.0` builds `daedalus`.
- **techne 0.18.2, under its new distribution name `tenish-techne`**
  (tenishai/daedalus#152). The `techne` extra (new in this release, under Added) needs
  `tenish-techne[vectors]>=0.18.2`, and `requirements-sources.txt` pins the `v0.18.2` tag. The import package and the `techne`
  command are unchanged. Run `pip uninstall techne` before reinstalling: pip treats the two
  names as unrelated projects and would leave the old one installed beside the new one.
  `docker/Dockerfile` installs and asserts 0.18.2, from a sibling checkout or an index.
- **The runtime image needs liminal 0.4.0, under its new distribution name
  `tenish-liminal`.** `docker/Dockerfile` installs `tenish-liminal` (was
  `tenishai-liminal`), and its index path asks for `tenish-liminal>=0.4.0`. A
  sibling-checkout build wants `../liminal` at `v0.4.0` or later: pip refuses a direct
  requirement whose name doesn't match the project, so an older checkout fails the wheel
  step. The import package `liminal` is unchanged.
- **Slack tier-2 approvals need an `approvers` list** (tenishai/daedalus#141). A
  `kind: slack` block now takes `approvers: [U...]` (Slack user ids), and reaction
  approvals are wired only when the transport has both a `channel` allowlist and
  approvers. In 0.4.0 any member of an allowlisted channel, the requester included, could
  approve; with no approvers a tier-2 action is now denied before a plan is posted. Add
  `approvers` to any bundle that relies on Slack approvals.
- **Bundles that load in 0.4.0 can fail in 0.5.0.** `memory.team: outbox` is rejected,
  since it never did anything (tenishai/daedalus#142, closes tenishai/daedalus#111). A
  `cloudtrail` sidecar's `event_data_store` must be an event data store ID (a UUID) or an
  eventdatastore ARN (tenishai/daedalus#142, closes tenishai/daedalus#88). An empty
  `channel:` key on a Slack block is a boot error; leave the key out to mean every channel
  the app was invited to (tenishai/daedalus#77).
- **`github.open_pr` branches are named `daedalus/<agent>/<slug>`** (was
  `kobo/<agent>/<slug>`). Set `tools.github.branch_prefix: kobo` to keep the old names
  (tenishai/daedalus#144).
- **A bundle with skills needs `skills.load` in `tools.allow`.** 0.5.0 delivers assigned
  skills as an index in the system prompt plus a `skills.load(name)` tool. Without
  `skills.load` admitted, the index is left out, boot logs "N skill(s) assigned but
  tools.allow does not admit 'skills.load'", and the agent gets only the memory recall it
  had in 0.4.0 (tenishai/daedalus#63).
- **The `slack` extra needs slack-sdk 3.40 or later** for streamed replies
  (tenishai/daedalus#147). `wake: thread` and `wake: channel` also need `message.channels` /
  `message.groups` subscribed in the Slack app manifest.

### Added

- **Slack wake modes.** A `kind: slack` block takes `wake: mention | thread | channel`
  (`SLACK_WAKE_MODE` in the environment overrides it). `mention` is the default and
  answers the same messages as before. `thread` answers a mention and then every reply in a thread
  the agent was asked in at the top, without re-tagging; a mention deep in someone
  else's thread is answered and adopts nothing. `channel` answers every message. The
  mode rides on each Slack task as metadata and becomes a prompt notice, so the agent
  tells the truth when asked whether it must be mentioned. Mixed `wake` values across
  blocks fail the bundle. The `thread` and `channel` modes need `message.channels` /
  `message.groups` subscribed in the Slack app manifest. In `thread` mode the
  followed threads are kept in memory, so a restart forgets them: an old thread
  then needs a mention on every message, and a new thread started with a mention
  is followed again (tenishai/daedalus#147).
- **Slack replies stream, with progress.** The working message is a `chat.startStream`
  stream: each tool call, and each memory recall that finds something, appears as a
  progress line under it (a repeat straight after the same line is not shown again), and the answer lands in the same message. Events are stamped with their
  task's context id, so two threads working at once never show each other's steps. A
  workspace that refuses the stream gets the hourglass placeholder as before. The
  `slack` extra now needs slack-sdk 3.40 or later (tenishai/daedalus#147).
- **The Claude Code engine.** `daedalus run` and `daedalus chat` take `--engine claude-code`
  (or `DAEDALUS_ENGINE`) to run a bundle with Claude Code as the agent, on Anthropic's
  Agent SDK. A turn now runs behind an `Engine` seam; the LiteLLM loop is the first
  engine and Claude Code the second. The bundle's own tools, allowlist and approval gates
  still decide every call, including Claude Code's built-ins. Engines that run their own
  loop get a loopback MCP bridge to the bundle's tools. New `engine.claude_code` bundle
  block (`binary`, `model`, `builtin_tools`, `permission_mode`, `on_denied`,
  `config_dir`) and a `claude-code` extra. The runtime image ships the engine and uses the
  SDK's bundled CLI unless a bundle names a binary
  (tenishai/daedalus#104, tenishai/daedalus#107, tenishai/daedalus#108, tenishai/daedalus#112).
- **Model tiers.** A bundle can set `model.id` to `fast`, `balanced` or `best`, and each
  deployment maps those words to real models once, in a YAML file named by `DAEDALUS_TIERS`
  (`examples/tiers/`). The same bundle then runs on Claude in one place and on a local
  model in another. The resolved model is logged, emitted as a `model_resolved` event and
  served on the A2A card as `daedalus_model`. The published bundle schema now accepts
  `${VAR}` placeholders in non-string fields, which the loader already expanded, and a
  conformance test checks real bundles against it
  (tenishai/daedalus#127, tenishai/daedalus#132).
- **`exec.run` builtin.** Runs a command, as an argv list and never a shell string, in the
  agent's own workspace, on any engine. It loads only with `approvals.ceiling.exec: true`,
  confines `cwd` to the configured roots, passes an allowlisted environment, kills the
  process group on timeout or cancel, and caps each output stream. It has no sandbox: the
  runtime image runs under `tini` so killed children are reaped
  (tenishai/daedalus#121).
- **Better file tools.** `files.read` takes `offset` and `limit`, so a bundle with a low
  byte cap can still read large files. New `files.search` is a rooted regex or plain-text
  content search that returns `path:line: text` ready for `files.read`
  (tenishai/daedalus#94, tenishai/daedalus#97).
- **Loop limits that return something.** `tools.on_exhausted: wrap_up` makes one last
  tool-free model call when steps or context run out and marks the reply as a partial
  answer. `tools.context_tokens` counts a run as exhausted once a prompt reaches that size.
  `tools.max_repeats` stops a model that repeats the same tool call with the same arguments
  (tenishai/daedalus#99, tenishai/daedalus#102).
- **`daedalus run --recall`** sets what personal memory recalls on, instead of the whole
  prompt, which a large payload swamps (tenishai/daedalus#123).
- **Token usage and cost.** `engine_finished` now carries input, output and cache token
  counts, the per-model breakdown and `total_cost_usd` when the SDK reports them, and
  `daedalus run` prints one `[usage]` line to stderr. Total input counts cache reads and
  writes (tenishai/daedalus#136, tenishai/daedalus#137).
- **Conversation journal and learnings.** Completed conversations are journaled, and a
  `learnings` system task summarizes the day into candidate statements, keeping only what a
  person said (tenishai/daedalus#37).
- **Images and new tool lanes** (tenishai/daedalus#37): image attachments in Slack reach the
  model, bounded and authenticated; read-lane sidecars `slack_read` and `jira`, with
  anchored time windows; a `cloudtrail` sidecar for provisioning history through workload
  identity federation; `github.push_branch`, `github.search_prs` and an exact-branch override
  on `github.open_pr`; a `liminal` sidecar; Slack markdown tables render as aligned
  monospace blocks; and the stable prompt prefix is cached.
- **Skills are addressable.** When `tools.allow` admits `skills.load`, the system prompt
  carries a `## Skills` index, one line per assigned skill with its id and summary, and
  the model calls `skills.load(name)` to read a skill in full before acting on it. The
  index is left out when the tool isn't allowed, since the agent couldn't open anything
  it names. Boot warns when a bundle has skills but no `skills.load`, and when a skill's
  `requires:` names tools the allowlist doesn't admit; neither stops the load. The
  seeder's summary breaks the count down by knowledge and skills
  (tenishai/daedalus#63, tenishai/daedalus#62).
- **A `techne` extra** with a source pin (`requirements-sources.txt`), since techne is not on
  PyPI (tenishai/daedalus#65).
- **Open-source community files.** `CONTRIBUTING.md` with the Developer Certificate of
  Origin, `CODE_OF_CONDUCT.md`, `SUPPORT.md`, `SECURITY.md`, issue and pull request
  templates, and this changelog (tenishai/daedalus#83, tenishai/daedalus#138).
- **A DCO check** on every pull request, and a Dependabot config for pip and GitHub Actions
  (tenishai/daedalus#138).
- **Architecture cards.** `ARCHITECTURE.md` is the repo card and `docs/arch/` holds a card
  per seam (a2a-wire, approvals, bundle, engines, protocols); each pins the files it
  describes by blob sha, and `scripts/check_arch_cards.py` fails when an anchored file
  changes without its card (tenishai/daedalus#109).

### Changed

- **Slack streamed replies say what the agent is doing** (tenishai/daedalus#160). The streamed
  message opens with "On it" the instant the stream starts, so a quick turn never
  shows an empty bubble. Each progress line is built from the tool's own name, in
  the present tense, and names only the object that matters ("Reading file
  teams/data.yaml in example/infra", "Asking ledger", "Thinking it over, with 2
  things from memory"), never a query's text; a tool whose name starts with no known verb reads as
  "Using" with its provider and name ("Using Datadog mute monitor"). Progress lines
  are italic text in the message, not `task_update` chunks, which a channel
  thread did not show at all. Once the stream closes, the message is rewritten
  to the answer alone when the answer fits one Slack message; a longer answer, or a
  rewrite Slack refuses, leaves the trail above the answer.
- **The GitHub tool's default head-branch prefix is now `daedalus/`, and it is configurable.**
  `open_pr` used to name every branch `kobo/<agent>/<slug>`, which hardcoded another
  product's name. The new `tools.github.branch_prefix` bundle setting (default `daedalus`)
  gives `<prefix>/<agent>/<slug>`, the tool description the model sees names the configured
  prefix, and a value that is not a valid git ref component fails at bundle load. Bundles
  that relied on the old `kobo/` prefix should set `branch_prefix: kobo`. An exact `branch`
  argument still wins (tenishai/daedalus#144, closes tenishai/daedalus#140).
- **A bare `- kind: slack` transport answers in every channel the app was invited to.** A
  non-empty `channel` list is still an allowlist. An empty `channel` key is now a boot
  error rather than "every channel", and `slack_read.channels: []` now turns the lane on
  (tenishai/daedalus#77).
- **Gated tools nobody can approve are withheld.** With no approver wired (a headless run),
  a gated tool is no longer offered and then refused on every call; a `tools_withheld`
  event says which, and the system prompt tells the model why
  (tenishai/daedalus#105).
- **`engine.claude_code.binary` defaults to unset**, so the SDK's bundled Claude Code CLI is
  used rather than a `claude` on `PATH` (tenishai/daedalus#112).
- **Image builds** take techne and liminal from sibling checkouts or from a package index,
  and `make image` passes both contexts (tenishai/daedalus#128).
- **Every third-party GitHub Action is pinned to a full commit SHA**, and the CI header
  comment no longer names the CI host (tenishai/daedalus#138).
- **The distribution is named `tenish-daedalus`** (tenishai/daedalus#163; pyproject `name`; was
  `daedalus` in 0.4.0). The bare name `daedalus` is taken or open to squatting on PyPI, and every
  released tenish Python distribution is `tenish-<project>`, as techne is `tenish-techne`
  and liminal `tenish-liminal`. tenishai/daedalus#138 first renamed it to
  `tenishai-daedalus`, a name no release used; this release settles on `tenish-daedalus`.
  pyproject's `name`, the install hints in error messages, the runtime image, AGENTS.md,
  docs/design.md and the repo card change; the import package, the CLI and the GitHub URL
  (`github.com/tenishai/daedalus`) do not.
- **The copyright holder is "tenish and the daedalus contributors"** in a new NOTICE file
  and the README, and pyproject's `authors` is `tenish`. The licence (AGPL-3.0-or-later)
  is unchanged (tenishai/daedalus#146).
- **The README says how daedalus was built, and CONTRIBUTING.md gives the policy for
  AI-assisted contributions** (tenishai/daedalus#153).
- **The README quickstart starts from a clone**, makes a venv, and lists the environment
  for an OpenAI-compatible endpoint (`OPENAI_API_BASE`, `OPENAI_API_KEY`,
  `DAEDALUS_MODEL=openai/<model>`). The tiers example and docstring use a localhost
  placeholder instead of a private host, and the docs describe the visual builder without
  naming private repos (tenishai/daedalus#139).
- **README rewritten**, `AGENTS.md` added, the design doc marked implemented, and the
  capability-seam proposal scrubbed of internal names (tenishai/daedalus#73, which
  re-applies tenishai/daedalus#68, tenishai/daedalus#70 and tenishai/daedalus#71 after the
  history rewrite dropped them; tenishai/daedalus#75).
- **CI** runs on a self-hosted pool with a fork guard, with a manual `techne` leg that fails
  rather than skips when techne is missing, uv-managed Python so `exec` tests can start it,
  and `docker/` collected and linted (tenishai/daedalus#76, tenishai/daedalus#92,
  tenishai/daedalus#134, tenishai/daedalus#61). pytest imports the checkout it runs in
  (tenishai/daedalus#74), and a test fails if any self-hosted job loses its fork guard
  (tenishai/daedalus#154).

### Fixed

- **A colleague's refusal is shown, and no longer bans it** (tenishai/daedalus#157, closes
  tenishai/daedalus#155 and tenishai/daedalus#56). `colleagues.ask_colleague` used to
  answer any non-200 with "Asking X failed: HTTP N." For a 4xx it now includes the switchboard's reason, capped at 300 characters. A 401, 403
  or 404 is worded as a refusal that won't change on retry, and no longer counts toward
  marking the colleague down, so a policy refusal can't hide a healthy colleague for five
  minutes. Other 4xx (400, 422, 429) and 5xx still count.
- **`colleagues.ask_colleague` is limited per answer** (tenishai/daedalus#150, closes
  tenishai/daedalus#149). One answer gets at most 3 colleague asks. A repeat ask to the same colleague returns the earlier reply
  without dispatching and doesn't count. A reply that opens with "I can't" / "I don't have
  access" turns colleague asks off for the rest of the answer, and the tool result says to
  tell the user plainly. An agent answering another agent (inbound
  `cabal_delegation_depth` ≥ 1) is not offered `ask_colleague` at all, so A → B → A can't
  happen. A resumed task restores its inbound depth from the checkpoint; its ask count
  starts again at zero, because the ledger isn't checkpointed. Before this, only the turn
  budget and cabal's depth bound stopped a hunt, because every "I can't" was an HTTP 200
  and counted as a success.
- **A failed colleague ask gives back its slot and can be retried** (tenishai/daedalus#159,
  closes tenishai/daedalus#151). An ask counts toward the per-answer limit, and its reply is
  reused for a repeat, only when the switchboard answered: a 200, or a 401/403/404 policy
  refusal that a retry won't change. A transport failure, a 5xx, another 4xx, asking
  yourself or an unconfigured ask gives the slot back, and a retry to the same colleague goes
  out again; the colleague-down breaker still bounds it.
- **A liminal refusal is reported as a refusal, and the turn goes on**
  (tenishai/daedalus#158, closes tenishai/daedalus#156). A reachable gateway that answers
  with a JSON-RPC error (such as "no policy grant") now reads "liminal at <url> refused the
  request: <message>" instead of "unreachable ... is it running?", which is kept for
  transport failures and whose start-it-yourself hint appears only for loopback URLs. When
  several tool providers are composed, `MultiToolProvider` drops a refusing provider's
  tools for the turn; the agent emits `tool_provider_refused` and tells the model, once,
  that those tools are refused by policy. An outage still fails the turn, and so does a
  refusal from the only provider.
- **The runtime image builds against a current liminal.** liminal's distribution became
  `tenishai-liminal` in its 0.3.0 (tenishai/liminal#118); `docker/Dockerfile` still asked
  pip for `liminal`, so a build with a current liminal checkout failed with "liminal
  (unavailable)" (tenishai/daedalus#147). Both the wheel step and the install now name
  liminal 0.4.0's distribution, `tenish-liminal`; the import package is unchanged.
- **The README quickstart runs as written on a fresh Ubuntu machine** (tenishai/daedalus#145):
  `sudo apt update` precedes the `python3-venv` install. Found by the 2026-10-02
  clean-machine run (tenishai/agora#47).
- **A removal the store refuses no longer stops the seeder.** One undeletable entry used to
  crash-loop an agent at boot; the refusal is logged and retried next boot
  (tenishai/daedalus#79).
- **The MCP provider works with mcp 2.x**, and a string `command` plus `args` is read the way
  most configs write it; a malformed one is refused at load, naming the server
  (tenishai/daedalus#118).
- **The checkpoint store closes each SQLite connection it opens**, instead of leaving it
  to garbage collection (tenishai/daedalus#142, closes tenishai/daedalus#95).
- **`files` builtin `max_bytes` set through `${VAR:-default}`** arrives as a string and made
  every `files.read` fail. It is converted at load, and a bad value is a load error
  (tenishai/daedalus#119).
- **A `requires:` typo in a skill** (`requires: yes` parses as a boolean) no longer takes the
  agent down at boot (tenishai/daedalus#64).
- **Slack:** a mention aimed at another agent is not answered, tagged-only is enforced
  runtime-side, one transport serves many channels, and replies and approvals land where the
  event happened (tenishai/daedalus#37).
- **Stop replies** (token budget or steps exhausted) now say what happened in plain words and
  point at the remedies, instead of leaking the loop's internal sentinel text into a Slack
  channel (tenishai/daedalus#37).

### Security

- **Learnings treat transcript text as untrusted.** Text cannot forge prompt structure, and
  `said_by` must name the speaker whose turn holds the quote (tenishai/daedalus#37).
- **An open Slack transport keeps tier-2 approvals closed**, and boot warns about it
  (tenishai/daedalus#77).
- **Slack tier-2 approvers come from the bundle.** The approver allowlist used to exist
  only as a constructor argument, so any member of an allowlisted channel, the requester
  included, could approve a tier-2 action. It is now the `approvers` list on the
  `kind: slack` block; with none, tier-2 is denied. The requester never approves their own
  request unless they are the sole listed approver, and the requester is tracked per task
  (tenishai/daedalus#141, closes tenishai/daedalus#53 and tenishai/daedalus#90).
- **The learnings task goes through the law layer.** It refuses when enforcement is locked
  and runs its reply through `post_draft` hooks (tenishai/daedalus#142, closes
  tenishai/daedalus#86).
- **A cold JWKS cache makes one fetch.** Concurrent A2A verifies on a fresh process share
  a single JWKS GET instead of each making one (tenishai/daedalus#142, closes
  tenishai/daedalus#55).
- **The CloudTrail sidecar names its STS session per agent** (`daedalus-<agent>`, was a
  constant), so AWS-side audit can tell agents apart, and its `event_data_store` is
  validated before it reaches the query's `FROM` (tenishai/daedalus#142, closes
  tenishai/daedalus#88).
- **The docs say what is open.** Slack DMs bypass the channel allowlist, with the tool
  ceiling as the only limit, and the A2A `/events` GET endpoint is open even with auth
  configured, a known hardening item (tenishai/daedalus#142, closes tenishai/daedalus#87,
  part of tenishai/daedalus#91).
- **`exec.run` is opt-in and says what it is not.** Its environment allowlist is not a
  boundary, since a command runs as the same user (tenishai/daedalus#121).
- **`SECURITY.md`** describes how to report a vulnerability privately
  (tenishai/daedalus#83).

## [0.4.0] — 2026-09-14

The first tag since v0.3.0, 91 commits earlier. The change that makes this release matter is
that the delegation hop count now crosses the A2A boundary (tenishai/daedalus#40): without it,
cabal's delegation-depth guardrail cannot fire on cross-agent traffic at all.

- **Colleagues:** a directory filter and a colleague-down breaker stop offering colleagues
  that cannot answer (tenishai/daedalus#38, tenishai/daedalus#39); agents find, ask and remember
  what their colleagues tell them; a quorum of specialists can change a belief, and the
  operator's word cannot be outvoted.
- **Enforcement:** the law layer loads, composes and fails closed, and every reply passes
  through it; a returned denial now denies, and hooks get their own pool
  (tenishai/daedalus#52).
- **Memory:** techne 0.16.1 with semantic recall, the teach lane, a knowledge lane, and a boot
  seeder that converges bundle knowledge and skills into the store.
- **Slack:** a thinking placeholder that becomes the reply, long replies chunked at safe
  boundaries, and the approver of a tier-2 action is recorded (tenishai/daedalus#54).
- **Tools:** the GitHub read quartet (`list_prs`, `get_pr`, `list_releases`, `read_file`)
  and a `github.open_pr` sidecar with attribution enforcement.
- **A2A auth:** revocation has a TTL and an unknown `kid` a cooldown
  (tenishai/daedalus#50); the teach operator shield checks a prefix that is actually minted
  (tenishai/daedalus#49).
- **Runtime image:** the `daedalus-runtime` base image with a seed-then-run entrypoint.
- **Contract:** `docs/bundle.schema.json` is the published bundle schema and embeds the version.
- **Known, not fixed here:** the colleague breaker counts a 403 policy refusal as a transport
  failure (tenishai/daedalus#56).

## [0.3.0] — 2026-07-06

- **A2A transport** with agent-card serving and JSON-RPC, plus the cabal peer surface
  (`/a2a/tasks`, dual-key reason codes, JWT verification).
- **Slack transport** with reaction approvals and tier-3 escalation.
- **liminal tool gateway** as a `ToolProvider`; a down provider degrades to a task failure.
- **Events:** an `EventBus` and an SSE `/events` stream make the trace attachable.

## [0.2.0] — 2026-07-05

- Bundle loader, agent runtime and CLI transport (`daedalus create`, `run`, `chat`).
- Tool loop with an MCP provider and approval tiers 1 and 2, plus read-only builtin
  `files` tools.
- techne-backed memory, checkpoints and a token budget.
- Relicensed from Apache-2.0 to AGPL-3.0-or-later.

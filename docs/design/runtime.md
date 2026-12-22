# Runtime: what the framework ships to the user's machine

> **Design:** [Overview](README.md) · [Package](package.md) · [Framework](framework.md) · **Runtime** · [TPU agent suite](tpu-agent-suite.md)

Most of what an install puts on a user's machine comes from the package: the
skills, and everything those skills reach. A small part comes from the
framework instead, and is the same for every package. This page describes that
part, which we call the runtime: what it contains, who calls it, and what it
does.

## In one minute

- The runtime is a set of Python scripts that every build carries, so an
  installed workspace never needs a copy of the framework's source.
- Three callers use it: the harness, through **hooks**; agents, through
  commands in their instructions; and the user, through skills such as the
  trajectory export.
- Its core areas include hook dispatch, runs, contract checks, compute,
  guardrails, session journal, work items, hillclimber state management, and
  trajectory export (see **What it offers** below).
- A package configures it: the package's hooks, schemas and environment settings
  tell it what to check and where to run.

## What ships

`framework/` is one Python package, and every build ships it as is, minus the
build tools that never leave the repository (`compiler.py` and `builder/`, the
linter, the frontmatter parser, `definitions/` and `templates/`). A file has
the same path in the repository and in a build, and its imports have one form,
`from framework import utils`.

| Path | What it is |
| --- | --- |
| `framework/runtime.py` | The command-line entry point for everything on this page. |
| `framework/hooks/` | Hook dispatch: reading the harness's event, running the hook, and replying. |
| `framework/agent_contracts.py` | Contract checks for delegations and subagent results. |
| `framework/run_state.py` | Run namespaces and the session records that point at them. |
| `framework/compute/` | The compute commands and their backend drivers. |
| `framework/guardrails.py` | Sealed per-run budget, compute, wall-clock, and scope guardrails (with transcript metering in `token_usage.py` and path/shell fencing in `scope_fencing.py`). |
| `framework/journal.py` | The session journal: one experiment timeline per run. |
| `framework/bg_ledger.py` | The per-agent ledger of background work and the idle gate: a subagent does not finish while a child or command it launched is still running. |
| `framework/items.py` | The run's store of delegated work: what each agent was asked, who holds it, what came back and who waits on it. |
| `framework/hc/` | The Hillclimber's protected campaign CLI, store, detached bare Git repository, target job runner, and coordination schemas. |
| `framework/trajectory/` | The trajectory export. |
| `framework/utils.py` | Shared helpers: schema validation and safe path handling. |
| `framework/paths.py` | Locating the central store, runs, sessions, protected campaigns, and installed packages. |
| `framework/plugin_env.py` | Seeding the central store for native plugins and provisioning the managed host Python `>=3.12` virtual environment. |
| `framework/schemas/` | The schemas the runtime checks hooks and contracts against. |
| `framework/harnesses/` | One adaptor package per harness: `__init__.py`, `hooks.py`, `install.py`, and `transcripts.py` ship; `build.py` is build-only and left out. |
| `framework/installer.py` | Installs and uninstalls the build. See [Framework: Installer](framework.md#installer). |

At install time the build's `framework/` directory is copied into the central
store, at `~/.tpu-agent-suite/packages/<name>@<version>/framework/`. None of these
files comes from the package, and none is found by following a skill's
frontmatter. The compiler adds them to every build.

## How it is called

- **By the harness, through hooks.** The build registers the package's hooks
  with the harness. When an event fires, such as a session starting or a tool
  about to run, the harness runs `runtime.py hook-dispatch`.
- **By agents, through their instructions.** A prompt writes `{{runtime}}`,
  and the compiler replaces it with the command that runs the installed
  runtime. An agent runs a workload with `{{runtime}} compute run …`, for
  example.
- **By the user, through a skill.** A skill can be a thin wrapper around one
  runtime command. `/tpu-agent-export-trajectory` is one: its instructions
  tell the model to run a single `trajectory export` command and report what
  it prints.

## What it offers

| Area | Commands | Used by |
| --- | --- | --- |
| Hooks | `hook-dispatch` | the harness |
| Runs | `start-run`, `purge-data` | hooks, the user |
| Contract checks | `validate` | hooks, agents |
| Compute | `compute inspect`, `preflight`, `run`, `submit`, `job`, `port-forward` | agents |
| Compute setup | `compute setup plan`, `apply`, `verify`, `harness-config`; `config show`, `set`, `use` | agents, the session-start hook, headless installs |
| Guardrails | `guardrails status` | hooks, agents, the user |
| Session journal | `journal add`, `show`, `render` | agents |
| Work items | `items queue`, `claim`, `progress`, `answer`, `wait`, `dispatch` and others | agents |
| Hillclimber | `hc campaign`, `status`, `round`, `hypothesis`, `candidate`, `review`, `measurement`, `decision`, `accuracy`, `microbenchmark`, `e2e-benchmark`, `job` | agents |
| Trajectory export | `trajectory export` | the user, through a skill |

`items` has no `--run-id`: it always addresses the workspace's active run
(`.tpu-agent-suite/current_run_id` in workspace installs, or
`~/.tpu-agent-suite/sessions/workspaces/<hash>/current_run_id` in zero-repo
native plugin installs). The run has to exist: an id no session
started is refused rather than quietly given a store of its own.

### Hooks

A package writes each hook once, as a script or a shell command, and it runs on
every harness. The harnesses differ in what they send a hook and what they
expect back, so the runtime sits in between:

- It converts the harness's event into one common shape, described by
  `hook-input.schema.json`, and passes it to the hook on stdin.
- It runs the hook from the workspace root, whatever directory the harness
  started it in.
- It enforces the hook's timeout.
- It converts the hook's decision (`allow` or `deny`, with a reason) back into
  the format the harness expects.

The runtime also provides seven built-in hooks that a package can enable in its
`package.release.json`:

| Built-in | What it does |
| --- | --- |
| `start-run` | Creates the session's run and its `run_id`. |
| `share-run` | Gives a starting subagent the session's `run_id` as context, on harnesses with a subagent start event (Codex). |
| `validate-schema` | Checks that each delegation follows the package's delegation graph and that its request matches the callee's `accepts` schema, and checks each agent result against its `produces` schema. |
| `reap-jobs` | When a session ends, cancels compute jobs and active hillclimber serving sweeps that it left running. |
| `skill-tools` | Keeps the main conversation to the active skill's `tools` list. |
| `track-background` | Records each background agent or command an agent launches, refuses a background delegation from an agent with no shell to wait with, and clears the record when the session ends. The stop gate reads the record to tell a pause from a finished subagent. |
| `enforce-guardrails` | Enforces sealed token, USD, iteration, wall-clock, and optimization-scope/path guardrails on tool calls, records accepted optimization-arm iterations, tracks subagent transcripts for spend metering, and injects `HC_REVIEWER`/`HC_HUMAN_AUTHORED=0` actor exports into allowed `runtime.py ... hc` shell calls on harnesses supporting `PreToolUse` input rewrites (Claude Code, Antigravity, Codex). |

A hook can fail without reaching a decision: it may crash, time out, or print
something that is not valid output. Each hook declares what such a failure
means through its `on_failure` setting. The default is `deny`, which suits a
guard, where silence must not count as approval. `allow` suits a logger or a
recorder, which should never block the work. The TPU agent suite sets `allow`
on all of its hooks today. Every hook failure is logged either way.

### Runs

A run is the namespace for one session's work. The `start-run` hook creates it
when a session starts, under `~/.tpu-agent-suite/runs/<run_id>/`, and every
durable output an agent writes goes under that run's `artifacts/` directory.

A session here means the user's top-level conversation. The agents it starts
do not get runs of their own: they work under the session's run, which the
contract hook writes into each request. If `start-run` fires again in the
same session, it reuses the run it already created.

- A run id is a UTC timestamp followed by 12 random hex digits, for example
  `20260930T163833Z-7a3b9f12c4d5`.
- The workspace records which run is active, in
  `<workspace>/.tpu-agent-suite/current_run_id`. Which run each session used is
  recorded centrally, under `~/.tpu-agent-suite/sessions/`, so a subagent finds
  its parent's run from any directory.
- The runtime rejects attempts by one package to use a run that another
  package created.
- `purge-data` deletes the run history, session records, and protected campaign
  state (`~/.tpu-agent-suite/campaigns/`, including `campaign.db`, `sealed_jobs/`,
  and campaign directories) for every workspace. It asks for confirmation first.
- `journal` keeps the run's experiment journal, `journal.jsonl` and its
  rendering `experiment.md`, beside `artifacts/`. Agents that declare the
  `journal` service, and skills with a shell, are told to use it by their
  generated contract.
- `items` keeps the run's delegated work in `items/items.json` and one
  `StateChange` record per write in `items/events.jsonl`, beside `artifacts/`.
  Its lock is `~/.tpu-agent-suite/runs/.<run_id>.items.lock`, outside `items/`.
  A write must come from the worker that claimed the item.

### Contract checks

Agents exchange JSON, and the runtime checks it. The `validate-schema` hook
does this automatically at each delegation: a request that does not match the
callee's schema is refused before the callee starts, and a result that does
not match is sent back to the agent that produced it. The same check is
available as a command, `validate --schema <schema> <file>`, for an agent or a
developer who wants to check a file directly.

A request or result must be exactly one JSON object: the whole message, or a
single fenced block with any prose around it. A message with more than one
JSON object, or with an object mixed into prose outside a fence, is refused
rather than guessed at. A request with no JSON object at all is taken as the
callee's `prompt`, and is refused if its schema has no `prompt` property.

Before checking the request, the hook checks that the caller may delegate to
the callee, using the delegation graph the build publishes. The caller is the
agent the harness names on the tool call (`agent_type` on Claude Code and
Codex, `agentName` on Antigravity). On Antigravity, when the event names no
caller, the hook looks the session up in Antigravity's subagent records.

- A package agent may call only its declared delegates. That includes the
  harness's own agents, so it can't reach other package agents through them.
- A skill, like the main session, may also call the harness's own agents.
- A caller outside the graph is allowed and logged.
- No caller means the main session only where the harness reliably names the
  caller inside subagents (Claude Code, for events without an `agent_id`).
  The main session may call its active skill's delegates, or the graph's
  roots if no skill is active. Elsewhere an empty caller isn't checked.

Two rules apply to every result. Its `status` must come from the list the
schema allows, and each status names the fields that must accompany it. A
`completed` result must list at least one artifact.

A result schema can mark a string field with `x-evidence`, and the hook then
checks the value against the session's run. An `"artifact"` path must exist
inside the run's artifacts directory; the directory itself doesn't count. A
`"job_id"` must be a compute job of this run. Marks are checked wherever the
schema puts them, including list items, `additionalProperties` maps and
`oneOf` alternatives. An empty marked field counts as absent. `compiler.py
verify` rejects any other `x-evidence` value.

The hook writes the session's `run_id` into every request whose schema
declares one, replacing whatever the caller sent, so the callee always gets the
session's run. A result whose schema declares `run_id` must carry the session's
run.

Codex multi-agent V2 encrypts the delegation prompt, so no hook can read it.
The installer turns V2 off, but some models use it regardless. For an
encrypted prompt the hook checks only the delegation graph, since the callee
is still readable, and lets the delegation through. On Codex that covers only
delegations from a named subagent, since an empty caller isn't checked there.
The subagent gets the run from `share-run` when it starts, and its result is
checked as usual.

### Compute

Agents never write SSH, `kubectl` or job-polling logic into their prompts. They
call one command family, and the run's compute profile decides which backend
runs the work: `local`, `gce_tpu_vm`, `gke_pod` or `gke_job`. The
profile is `--profile` if given, else the one the run uses, else the default
in the package's `environment.json`.

| Command | What it does |
| --- | --- |
| `compute inspect` | Reports the hardware: chip type, topology and health. A value it cannot determine is reported as `null`, never `0`. |
| `compute preflight` | Checks the backend's tools, credentials and target. The session-start hook runs it for a verified profile, and `compute setup verify` runs it first. |
| `compute run` | Runs a script on the accelerator and waits for it to finish. |
| `compute submit` | Starts a batch job and returns immediately. |
| `compute job` | Manages batch jobs: `status`, `logs`, `artifacts`, `wait`, `cancel`, `list` and `reap`. |
| `compute port-forward` | Forwards a local port to a remote workload, for example a model server. |

When a command passes any `--input` or `--output`, the script runs in a fresh
directory on every backend, with its inputs copied in. That is what lets the
same command work locally and on a remote machine. If a declared output is not
produced, the command fails even when the script itself exited successfully.

Each backend is one driver module that registers itself, so adding a backend
does not change the commands above.

### Hillclimber

Iterative optimization campaigns keep their coordination state in the protected
`~/.tpu-agent-suite/campaigns/` store (`framework/hc/`), denied to agents where
the harness supports path rules:

- **SQLite coordination store (`campaign.db`).** Tracks campaigns, rounds,
  hypotheses, candidates, qualitative reviews, pooled replicate measurements,
  verdict decisions, and stopping rules (`TargetMet`, `Plateau`, `MaxRounds`).
- **Detached Git lineage and worktrees.** `hc campaign open` snapshots the
  baseline plugin source into a bare repository under
  `campaigns/<campaign_id>/git/` and seals canonical serving, accuracy, and
  microbenchmark scripts. Agents acquire isolated checkout slots under
  `<workspace>/worktrees/wt-<N>/` with `hc candidate prepare` and commit
  immutable candidates with `hc candidate propose` (combining code diffs and
  tunable `__flags.json` overrides).
- **Sealed evaluations.** `hc microbenchmark submit`, `hc e2e-benchmark submit`,
  and `hc accuracy submit` execute the sealed scripts and settle write-once
  outputs directly into `campaigns/sealed_jobs/<job_id>/sealed/`. Agents inspect
  them through `hc job logs`, `hc job artifacts`, `hc measurement search`, and
  `hc decision search`.

The schema, state transitions, and full command reference live in
[`framework/hc/README.md`](../../framework/hc/README.md).

### Trajectory export

A trajectory is the record of a session: what the user asked, what each agent
did, and what came back. When something goes wrong, the user can save it for
later diagnosis with one command, which a skill runs for them.

- **What it collects.** The transcript from the point the package's skill was
  first started in the session, the transcript of every agent beneath it, the
  run's artifacts up to a size limit, and a manifest describing the
  environment. Work the user did earlier in the same session is left out.
- **Where it goes.** To the destination the user chose: a storage bucket
  they own, or Harbor. Sharing is off until the user turns it on; the skill
  asks the first time they export and saves the answer with
  `config set --user-confirmed`. The runtime never picks a destination on its
  own.
- **How it finds the session.** The `start-run` hook records each session
  under `~/.tpu-agent-suite/sessions/`. The export looks up the session's
  record from its `run_id`, so the user does not have to supply a session id.
- **Consent for more than was asked.** If the runtime cannot find where the
  skill's work began, it refuses rather than exporting the whole session. The
  user can then agree to export everything, and the manifest records that they
  did.
- **Harness support.** Reading a transcript is specific to each harness. A
  harness without a reader yet gets a clear refusal, and nothing is saved.

The user-facing details, including the bucket layout, are in
[Using: Saving a session's trajectory](../using.md#saving-a-sessions-trajectory).

## How the runtime finds the workspace

Several of the features above keep state under `<workspace>/.tpu-agent-suite/`,
so the runtime has to know which directory the workspace is.

- **A hook is told.** The harness includes the session's directory in the
  event it sends, and the runtime uses that.
- **A command has to look.** A command an agent or user runs has no such
  event, so the runtime searches upward from the current directory for a
  `.tpu-agent-suite` directory.

Both must arrive at the same directory. Otherwise a command looks for a
session's records in a place the hook never wrote them.

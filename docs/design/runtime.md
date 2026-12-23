# Runtime: what the framework ships to the user's machine

> **Design:** [Overview](README.md) · [Package](package.md) · [Package format](package-format.md) · [Framework](framework.md) · [Installer](installer.md) · **Runtime** · [Enforcement](enforcement.md) · [TPU agent suite](tpu-agent-suite.md)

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
build-only tools listed in `BUILD_ONLY` in
[`dist_assets.py`](../../framework/builder/dist_assets.py) (the compiler, the
linter, tests and the like). A file has the same path in the repository and in
a build, and its imports have one form, `from framework import utils`.
`framework/runtime.py` is the entry point for everything on this page;
[Modular Architecture](../../framework/README.md#modular-architecture) says
what each module behind it does.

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

| Area | Command | Used by |
| --- | --- | --- |
| Hooks | `hook-dispatch` | the harness |
| Runs | `start-run`, `purge-data` | hooks, the user |
| Contract checks | `validate` | hooks, agents |
| Compute | `compute` | agents |
| Compute setup | `compute setup`, `config` | agents, the session-start hook, headless installs |
| Guardrails | `guardrails` | hooks, agents, the user |
| Session journal | `journal` | agents |
| Work items | `items` | agents |
| Hillclimber | `hc` | agents |
| Trajectory export | `trajectory export` | the user, through a skill |

Run `runtime.py <command> --help` for subcommands and flags. How hooks are
dispatched and how contracts are checked is in [Enforcement](enforcement.md).

`items` has no `--run-id`: it always addresses the workspace's active run
(`.tpu-agent-suite/current_run_id` in workspace installs, or
`~/.tpu-agent-suite/sessions/workspaces/<hash>/current_run_id` in zero-repo
native plugin installs). The run has to exist: an id no session
started is refused rather than quietly given a store of its own.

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

### Compute

Agents never write SSH, `kubectl` or job-polling logic into their prompts. They
call one command family, and the run's compute profile decides which backend
runs the work: `local`, `gce_tpu_vm`, `gke_pod` or `gke_job`. The
profile is `--profile` if given, else the one the run uses, else the default
in the package's `environment.json`.

The commands (`inspect`, `preflight`, `run`, `submit`, `job`, `port-forward`
and others) are documented in
[`framework/compute/README.md`](../../framework/compute/README.md). A few rules
hold across all of them:

- `inspect` reports a value it cannot determine as `null`, never `0`.
- The session-start hook runs `preflight` for a verified profile.
- With any `--input` or `--output`, the script runs in a fresh directory with
  its inputs copied in, so the same command works locally and remotely. A
  declared output that is not produced fails the command, even if the script
  exited successfully.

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

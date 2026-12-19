# Framework: from package to running agents

> **Design:** [Overview](README.md) · [Package](package.md) · **Framework** · [Runtime](runtime.md) · [TPU agent suite](tpu-agent-suite.md)

The framework lives in `framework/`. It allows us to develop agents that
can run on multiple harnesses: it checks that a package is consistent, builds
it for each harness, installs it in a way that can be cleanly undone, and
enforces the package's contracts while its agents run.

## In one minute

- A package goes through four stages: **package → compiler → installer →
  runtime**. Each stage runs in a different place and catches a different kind
  of mistake.
- The **compiler** runs in CI. It can see the whole package, including the
  whole delegation graph.
- The **installer** runs on the user's machine. It can see the user's
  workspace and settings.
- The **runtime** ships inside every build and runs during agent sessions. It
  can see each request and result as it happens, and holds each `items queue`
  request to the delegation graph the compiler published.
- **Compute** gives every agent that uses it one family of commands,
  `compute …`, that works the same way across four built-in backends (plus
  external drivers).

## Why a framework

A multi-agent package without a framework tends to break in the same ways:

- **Harness drift.** Every harness has its own agent file format, tool names
  and way of delegating. A prompt tuned for one harness is wrong for the next.
- **Delegation nobody can check.** Dozens of agents that delegate to each other
  form a graph too large to verify by reading. Cycles and unreachable agents
  show up only in a live session.
- **Prose as an interface.** When agents pass each other summaries, they start
  inventing results. A contract between agents has to be a schema that a
  machine checks.
- **Compute rewritten in every agent.** SSH, kubectl, job polling and file
  staging end up reimplemented, slightly differently, in each prompt that
  touches a TPU.
- **Installs that cannot be undone.** Files get dropped into a user's workspace
  with no record of what was added or what was there before.

## The pipeline

A package passes through four stages on its way to a running agent:

| Stage | Where it runs | What it works on | What it produces |
| --- | --- | --- | --- |
| Package | the repository | what the author writes | skills, agents, references, scripts, schemas and data |
| Compiler | CI, or the author's machine | the whole package | one build per harness, under `dist/<harness>/` |
| Installer | the user's machine | one build and the user's workspace | skills and agents in the harness directory; everything else in the central directory and workspace directory |
| Runtime | each agent session | each hook event, request and result | runs, artifacts, and compute jobs on the configured backend |

| Stage | What it guarantees |
| --- | --- |
| Compiler | Delegation has no cycles, is at most 3 levels deep, and reaches every agent.<br>Every tool a prose unit uses is declared.<br>Every script, reference and schema a prose unit names exists.<br>Prose names package files only through tokens.<br>Every requirement has a version pin.<br>Only a skill can ask the user.<br>Every emitted agent and skill parses with a strict loader and reads back with its declared name and description. |
| Installer | It never overwrites a file it did not add, or replaces a setting the user already has.<br>The harness version is one the package supports. |
| Runtime | Every request matches the callee's `accepts` schema, and every result its `produces` schema.<br>A completed result points to an artifact.<br>A package cannot use another package's run.<br>No path escapes its root directory. |

Each stage is the last place where a particular mistake is still cheap to
catch. A delegation cycle costs nothing to find in CI and a great deal to find
in a user's session. A file collision, on the other hand, is invisible in CI
and obvious on the user's machine.

## Compiler

`compiler.py` runs in CI and on the author's machine. The file is the
command-line entry point; the build behind it lives in `framework/builder/`.
It has six commands:

- **`compose`** prints the manifest together with everything the compiler
  discovered from it. Use it to see exactly what a build will contain.
- **`verify`** is the CI gate. It checks the delegation graph, tools, files,
  tokens, schemas, hooks, version pins and harness targets.
- **`lint`** checks the prose and scripts for problems `verify` cannot decide:
  broken links, stale paths, unused declarations, and files that no released
  skill reaches. A few of its checks are strict enough to run inside `verify`
  as errors; the rest are advisory.
- **`translate`** builds the package for one harness. It replaces tokens, maps
  portable tool names to the harness's own, and appends a **generated execution
  contract** to every prompt. Its `tpu-agent-suite-build.json` publishes the
  delegation graph `verify` checked, as `delegation`: each node's edges, the
  roots a request with no parent may reach, and the depth cap.
  It then parses everything it wrote (frontmatter, TOML, JSON) and fails if
  any agent or skill is missing or would not load with its declared name and
  description, since a harness skips such an agent without an error.
- **`explain`** shows which blocks of the prompt documents one skill or agent
  gets on one harness, and the text they render to.
- **`archive`** packages a build as a release archive.

The generated execution contract is written from the prose unit's frontmatter,
so an agent's instructions cannot drift from its schemas. There are two
versions of it:

- An **agent's contract** assumes a caller. It tells the agent to require the
  `run_id` in its request, where to write its outputs, which statuses its
  result may return and which fields each status requires, and which agents it
  may call.
- A **skill's contract** assumes the skill is where the session starts. It
  tells the skill to keep the `run_id` assigned at session start and include it
  in every request, and which agents it may call. When the skill or anything
  it delegates to uses compute, it also tells the skill to read the
  workspace's `environment.json` before delegating.

Both are written in one document, `framework/prompts/contract.md`. Each block
in it carries a label saying which units get it. The code only decides which
labels a unit matches and fills in values, and `compiler.py explain` shows
what one unit gets on one harness. The memory preamble and the context
added at session start live beside it, in `memory.md` and `session-start.md`.

Either version also gets a **session journal** section when it uses the
`journal` service: how to record hypotheses, experiments and results with
`runtime.py journal`, in one log per run. No agent's own text has to mention it.
An agent uses the journal when it declares `services: [journal]`, which agents
that form and test hypotheses do and lookup or bookkeeping agents don't; a
skill uses it, like compute, when it has a shell.

Compute is a **shared service**: only the agents and skills that use it get
the compute section. An agent uses compute only when it declares
`services: [compute]`. A skill (and the agent twin built from it) uses it when
it declares it, or when it leaves `services` out and has a shell
(`framework/builder/services.py`). `lint`'s `compute-opt-in` check flags a
prompt, or a reference of an agent with a shell, that runs
`{{runtime}} compute` in a code block without using compute.

## Installer

Packages can be installed either as **zero-repo native plugins**
(`installer.py install-plugin` or a harness marketplace, writing nothing into
the user's Git repository and automatically provisioning a managed Python
`>=3.12` host environment via `plugin_env.py`) or via pinned workspace/user
installs (`installer.py install`):

- **Native plugin mode (`install-plugin` / marketplace).** Skills, agents,
  marketplace metadata, and `${CLAUDE_PLUGIN_ROOT}` / `${PLUGIN_ROOT}` hooks
  stay self-contained inside the plugin bundle; on first
  hook entry (`plugin_env.ensure_plugin_seeded`), the runtime links
  `~/.tpu-agent-suite/packages/<name>@<version>` to the plugin root and seeds
  `~/.tpu-agent-suite/environment.json`.
- **Two `installer.py install` scopes (deprecated in `v0.8.0`; scheduled for removal in `v0.9.0`).** `project` installs into a single workspace. `user` installs
  into the harness's home directory, so the agents are available in every
  project.
- **Three locations.** Skills, agents and hooks go into the harness's
  directory. If it is a `project` installation, then environment.json and
  ownership.json go into the workspace directory. Everything they read or run
  goes into the central directory, which holds one copy of each version and
  counts how many workspaces use it. If it is a `user` installation, then
  environment.json and ownership.json also go into the central directory.
- **One package per workspace.** environment.json and ownership.json sit
  directly in `.tpu-agent-suite/`, so a workspace (or the user scope) holds one
  package. Installing a different one fails until the first is uninstalled.
- **Uninstalls from the central store.** Each version's
  `framework/installer.py` is copied into its central directory, so an install can be removed without the
  distribution it came from. The ledger names the package and version.
- **Asks nothing.** The installer checks only the harness version and Python
  packages on the user's machine. Compute is set up and checked by the first
  session (the `compute-setup` guide, through
  `runtime compute setup plan|apply|verify`).
- **Merges, never replaces.** Changes to the harness's config files only add
  entries (merging list-valued JSON settings such as `permissions.deny` by
  union). If an entry would conflict with an existing setting, the install stops
  with an error.
- **Exact uninstall.** `ownership.json` records every file, config key and
  memory block the installer added. Uninstalling removes exactly those, and
  leaves anything the user edited alone.
  Its header (`ledger_schema`, package, version) never changes shape; only
  an installer that knows `ledger_schema` reads the rest, and uninstall goes
  to the installed version's own installer.

## Runtime

`runtime.py` ships inside every build, so an installed workspace never needs a
copy of the framework's source. It dispatches hooks, creates the run for each
session, checks every request and result against its schema, runs workloads on
the configured compute backend, and exports a session's trajectory. [Runtime](runtime.md) describes each of these.

## Harness targets

A harness is supported when the framework can build for it and the package's
`package.release.json` declares a range of versions for it, under
`compatibility_targets`. The ranges change with each harness release, so they
are kept there rather than repeated here.

| Harness | Agent file format | Delegation tool | Config the installer writes |
| --- | --- | --- | --- |
| Claude Code | `agents/<name>.md` | `Agent` | `.claude/settings.json`, `.claude/hooks.json` |
| Codex | `agents/<name>.toml` | `spawn_agent`, `collaborationspawn_agent` | `.codex/config.toml`, `.codex/hooks.json` |
| Antigravity | `agents/<name>.md` | `invoke_subagent` | `.agents/hooks.json`, `.agents/plugin.json` (`~/.gemini/config/` at user scope; no path pre-authorization setting) |

- Tool names and hook event names for each harness live in two tables,
  `tool-mappings.json` and `event-mappings.json`. Each harness has one
  adaptor package under `framework/harnesses/`; a test keeps the adaptors
  and the tables naming the same harnesses.
- Each adaptor also declares what its harness can do, in its `__init__.py`.
  [`Capabilities`](../../framework/harnesses/base.py) lists the fields and
  what each one means.

## Guarantees

The framework promises the following. Some of them depend on what the
harness supports, and those only apply where the harness has that
capability. Each harness lists its capabilities in
`framework/harnesses/<harness>/__init__.py`.

- **Contracts are generated.** The execution contract in every prompt is
  written from frontmatter, and an agent's `tools` are enforced as an upper
  bound.
- **Installs are reversible.** The install record lists every change, and
  uninstalling reverses exactly those changes.
- **The runtime is self-contained.** Every build carries its own copy.
- **Extensions are additions, not rewrites.** A new compute driver, harness
  mapping, built-in hook or lint check is one new entry.

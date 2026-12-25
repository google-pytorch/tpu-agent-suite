# Building on TPU agent suite

This guide is a short day-one overview for teams building a new TPU agent or bringing an existing skill onto TPU agent suite (`tpu-agent-suite`).

```text
+--------------------+    +--------------------+    +--------------------+    +--------------------+
| 1. Package         |    | 2. Compiler        |    | 3. Installer       |    | 4. Runtime         |
| (you own)          | -> | (framework)        | -> | (framework)        | -> | (framework)        |
| prompts, schemas,  |    | checks graph, pins |    | native plugin +    |    | hooks, schemas,    |
| domain scripts     |    | builds dist/       |    | Python 3.12+ venv  |    | compute, state     |
+--------------------+    +--------------------+    +--------------------+    +--------------------+
```

## 1. What the framework gives you

| Area | Framework provides (do not rebuild) | Your team owns |
| :--- | :--- | :--- |
| TPU compute | One CLI across `local`, `gce_tpu_vm`, `gke_pod`, `gke_job`, and external drivers, including file staging, logs, and cleanup | Scripts and recipes that run on the host or TPU |
| Harnesses | Builds for Claude Code, Codex, and Antigravity, plus one-command native plugin install | One harness-neutral prompt per skill or agent |
| Contracts | Prompt contracts generated from frontmatter, static delegation checks (max depth 3, no cycles), and runtime schema checks | Request (`accepts`) and result (`produces`) schemas, plus their tests |
| State | Per-session run folders, file-locked experiment journal, delegated work queue, protected hillclimber store, spend and scope guardrails | Hypotheses, metrics, and output files |
| Shared agents | `tpu-diagnostics` (XProf profiling), `tpu-knowledge-base` (public TPU facts), and `tpu-roofline` (analytic roofline modeling) | Domain-specific skills and agents that delegate to them |
| Evals | Harbor runner, local sandbox, no-skills baseline comparisons, and PR verification gates | Eval tasks and scoring for your journeys |

## 2. Quick start

### Fastest path: let your coding agent do it

Open a clone of this repository in Antigravity, Claude Code, or Codex and paste:

> Follow @docs/developing.md (§4-§4c) to scaffold a new `[agent | skill]` named `<name>` that `<one-line purpose>`, wired into `<caller-or-manifest>`, then verify, test, lint, build, and install the plugin for that manifest.

To build and install the suite without adding a new agent or skill, ask your agent: `"Install this plugin for me."`

### Or run the steps manually

1. Set up a Python 3.12+ virtual environment, install `cicd-requirements.txt`, and install `pre-commit` hooks ([developing.md](developing.md#1-environment)).
2. Create a new agent or skill with [developing.md](developing.md#4-adding-an-agent-to-an-existing-package) (Section 4 or 4b), or convert an existing skill with [package/README.md](../package/README.md).
3. Register your skill in [package.experimental.json](../package/package.experimental.json) (serving/inference) or [package.train.json](../package/package.train.json) (training), or create a separate manifest. Leave `package.release.json` untouched until evals pass and product owners approve a release bump.
4. Verify, test, lint, build, and install the package that holds your skill:

```bash
make verify-experimental && make test
python3 framework/compiler.py lint package --manifest package.experimental.json
make build-experimental
python3 dist/<harness>/tpu-agent-suite-experimental/framework/installer.py install-plugin
```

For training, use `make verify-train`, `--manifest package.train.json`, `make build-train`, and `dist/<harness>/tpu-agent-suite-train/`. The experimental lint may already report findings in other skills, so check only that none point at your files. Plain `make install-plugin` installs only `package.release.json`, so it will not include your new skill. A workspace holds one package at a time ([developing.md](developing.md#the-experimental-package-tpu-agent-suite-experimental)).

**You are done when** your verify command prints `Successfully verified!`, your skill appears in a new harness session after installing that build, and one test prompt writes outputs under `~/.tpu-agent-suite/runs/`. Before opening a PR, run through the [Groundrules](developing.md#groundrules) and [pre-PR checklist](developing.md#4c-pre-pr-checklist-for-skills-agents-and-references) in `docs/developing.md`.

## 3. Worked example: `tpu-hello-world`

[`tpu-hello-world`](../package/agents/tpu-hello-world.md) is a small agent in this repository that runs one PyTorch operation on a TPU and checks numerical parity against CPU. Its frontmatter (abridged) declares everything the compiler needs:

```yaml
---
name: tpu-hello-world
description: Dispatches one PyTorch op onto a TPU and checks CPU parity.
tools: [read, shell]
services: [compute]
accepts: schemas/hello-world-request.json
produces: schemas/hello-world-result.json
delegates: []
scripts:
  - scripts/tpu-hello-world/hello_tpu.py
  - scripts/tpu-hello-world/hello_tpu_with_profile.py
tpu_dependencies: [torch, tpu-info]
---
```

Its compute commands never hardcode a cluster, `gcloud`/`kubectl` command, or install path. It uses template tokens, and the runtime resolves the active backend from `environment.json`:

```bash
{{runtime}} compute inspect --package {{package_tag}} --json
{{runtime}} compute run --package {{package_tag}} \
  --code {{script:tpu-hello-world/hello_tpu.py}} --timeout 900
```

## 4. Core APIs at a glance

**Package layout and tokens.** The folder under `package/` sets a file's kind: `skills/` (user-started, plain text I/O), `agents/` (isolated context, JSON I/O), `references/`, `memory/`, `scripts/`, `schemas/`, and `data/`. Manifests list only skills; the compiler discovers every reachable agent, reference, and script automatically. In prompts, reference package files with tokens such as `{{script:<path>}}`, `{{reference:<path>}}`, and `{{agent:<name>}}`, never raw paths.

**Compute.** `{{runtime}} compute` handles target checks (`inspect`, `preflight`, `versions`), synchronous scripts (`run`), asynchronous batch or serving jobs (`submit`, `job status`, `job wait`, `job logs`, `job artifacts`, `job cancel`, `job reap`, `port-forward`), and first-time configuration (`setup plan|apply|verify`). Prompts stay backend-agnostic. Agents run these commands, and the run-state commands below, from their prompts; you do not type them by hand.

**Hooks.** Hooks are automatic checks around six lifecycle events (`SessionStart`, `PreToolUse`, `PostToolUse`, `SubagentStop`, `Stop`, and `SessionEnd`). You declare a hook once as a built-in action, package script, or shell command, and the runtime normalizes stdin JSON and translates the `allow` or `deny` reply across all three harnesses.

**Run state, journal, and coordination CLI.** Each session gets its own directory under `~/.tpu-agent-suite/runs/<run_id>/`, so logs and outputs never mix across runs. Use the built-in subcommands instead of writing ad-hoc state files:

| Command | Use it to |
| :--- | :--- |
| `journal` | Log hypotheses, experiments, and results (`add`, `show`, `render`); results require `--verdict` and `--evidence` |
| `items` | Queue, claim, and answer delegated work between agents in one run |
| `hc` | Run protected hillclimber campaigns with sealed benchmark scripts and outputs |
| `guardrails` | Inspect per-run token, cost, TPU compute, wall-clock, and scope limits |
| `trajectory` | Export a session bundle for debugging or Harbor |

## 5. Where to go next

| Doc | Read it for |
| :--- | :--- |
| [docs/developing.md](developing.md) | [Groundrules](developing.md#groundrules), full agent and skill steps, [pre-PR checklist](developing.md#4c-pre-pr-checklist-for-skills-agents-and-references), two-tier eval bar, and CI gates |
| [package/README.md](../package/README.md) | Step-by-step walkthrough for converting an existing skill |
| [docs/design/README.md](design/README.md) | Architecture across [package](design/package.md), [framework](design/framework.md), [runtime](design/runtime.md), and [suite](design/tpu-agent-suite.md) |
| [framework/README.md](../framework/README.md) | Compiler commands, hook input/output schemas, installer options, and dependency trimming |
| [framework/compute/README.md](../framework/compute/README.md) | Full compute CLI flags, multi-host setup, file staging, and caching |
| [framework/hc/README.md](../framework/hc/README.md) | Protected hillclimber store and `runtime.py hc` reference |
| [eval/README.md](../eval/README.md) | Running Harbor evaluations, adding datasets, and debugging in `eval/sandbox.sh` |

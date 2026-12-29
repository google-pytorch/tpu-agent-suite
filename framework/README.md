# TPU agent suite framework

The **TPU agent suite framework** provides a domain-neutral, harness-agnostic
foundation for defining, compiling, installing, and executing collaborative
multi-agent packages across target agent harnesses (**Claude Code**,
**Codex**, and **Antigravity**).

The framework acts as a pure compiler and runtime orchestrator: it enforces
deterministic schema contracts, validates hierarchical delegation graphs, and
guarantees isolated execution namespaces and artifact provenance without
embedding domain-specific prompts or agent logic.

This page is the command and contract reference. The design, and why it is
shaped this way, is in [`docs/design/`](../docs/design/README.md).

---

## Modular Architecture

The framework is organized into distinct, specialized tools and modules:

1. **`compiler.py`** *(CI / Build)*: The CLI that verifies a package and builds it for each harness. The build code lives in **`builder/`** (`package_loader`, `package_discovery`, `package_checks`, `services`, `tokens`, `prompt_contracts`, `prompt_documents`, `harness_rules`, `hook_config`, `translators`, `dist_assets`, `verify`, `overlays`). Other code should use its public API (`load_package`, `verify_package`, `translate`, ...), exported from `builder/__init__.py`.
2. **`prompts/`** *(Build / Target Workspace)*: The text the framework adds to what the model reads, one document per place it lands: `contract.md` (agent prompts and the skill files of skills that delegate), `memory.md` (workspace memory blocks and the Antigravity rules file) and `session-start.md` (context added when a session starts; the runtime reads it, so it ships). A label on each block says when it is included, and `prompt_text.py` reads them. `compiler.py verify` checks them and `compiler.py explain` shows what a unit gets. See [prompts/README.md](prompts/README.md).
3. **`installer.py`** *(User Host)*: Distribution installation, environment setup, and uninstallation rollback.
4. **`runtime.py`** *(Target Workspace)*: CLI entry point invoked by installed hooks and agents. Implementation is split across `hooks/`, `agent_contracts.py`, and `run_state.py`.
5. **`hooks/`** *(Target Workspace)*: What `runtime.py hook-dispatch` runs for each harness event: `events.py` turns the harness payload into a canonical event, `dispatch.py` filters it and translates the reply, and `actions.py` runs the hook script, command or builtin.
6. **`compute/`** *(Unified Compute)*: Standardized compute interface for the framework, centralizing workload execution and hardware inspection across backends (local host, Cloud TPU VMs, GKE pods/jobs/clusters) so packages do not need to re-implement this. See [compute/README.md](compute/README.md).
7. **`guardrails.py`**, **`scope_fencing.py`**, **`token_usage.py`** *(Target Workspace)*: Sealed per-run token, USD, iteration, TPU compute, wall-clock, and optimization-scope/path guardrails, wired into `compute/`, `hooks/`, and `runtime.py guardrails status`.
8. **`journal.py`** *(Target Workspace)*: The session journal and its `journal` CLI verbs: one experiment timeline per run, written by agents that declare the `journal` service and by skills that have a shell, rendered to `experiment.md`. The compiler adds the rule for using it, the `## Session journal` block of `prompts/contract.md`, to those units' contracts.
9. **`bg_ledger.py`** *(Target Workspace)*: The per-agent ledger of background work and the idle gate built on it: records each launch, tells a stop made with the agent's own work live from a finished one, and refuses it on a run the harness will not resume. Wired in by `hooks/`.
10. **`items.py`** *(Target Workspace)*: The run's store of delegated work items and its `items` CLI verbs: agents queue requests for each other, workers claim, report progress on and answer them, and `watch` wakes the main agent when something becomes runnable. `queue` admits each request against the delegation graph and contracts the build publishes.
11. **`hc/`** *(Target Workspace)*: The Hillclimber's protected campaign coordination CLI (`runtime.py hc`), store (`campaign.db`), detached bare Git repository, config/input validators, JSONL telemetry under `~/.tpu-agent-suite/campaigns/`, and the standalone `target_runner.py` staged into target TPU job directories. See [hc/README.md](hc/README.md).
12. **`harnesses/`** *(Shared)*: One adaptor package per harness and their registry; `base.py` is the interface they implement. A package's `__init__.py` holds the adaptor's identity -- name, display name, config directory -- and its `capabilities` (a `Capabilities`: what the harness can do, such as skill tool limits, effort, and trajectory export), and `hooks.py` the inbound, dispatch, and outbound sides of a hook call (`canonical_event`, `before_dispatch`, `after_dispatch`, `render_reply`). `build.py` (`Harness.build`, a `HarnessBuild`) is how a package is built for the harness: its agent and skill files, tool names and hook-config shape; it is build-only, imported on first use and left out of distributions. `install.py` (`Harness.install`, a `HarnessInstall`) is where an install puts a build: the harness's part of the install plan, the settings it writes, and where a user-scope install goes; it ships, since the installer reads it. `transcripts.py` (`Harness.transcripts`, a `HarnessTranscripts`) finds a session's transcripts and converts them for the Harbor hub; a harness without one does not support trajectory export. The rest of the framework works with the package model and this interface, and does not branch on harness names. The harness-keyed lookups (`harness_mapping`, `to_harness_event`, ...) live here too.
13. **`utils.py`** and **`errors.py`** *(Shared)*: Common semver, JSON schema validation, safe path resolution, configuration merging, and `TpuAgentSuiteError` base exception.
14. **`jsonio.py`** *(Shared)*: Reading JSON and JSONL files, and atomic file writes.
15. **`paths.py`** *(Shared)*: Locating the enclosing git repository and the `~/.tpu-agent-suite` store (runs, sessions, protected campaigns and sealed jobs, packages, `environment.json`), including the installed version of a package.
16. **`plugin_env.py`** *(Shared)*: Zero-repo native plugin seeding (`~/.tpu-agent-suite/packages/<pkg>@<ver>`, `environment.json`, `$CLAUDE_ENV_FILE`) and automatic `uv`/`venv` host Python `>=3.12` provisioning (`~/.tpu-agent-suite/venvs/`).

---

## Package Lifecycle Workflow

The canonical workflow comprises four core stages: **Verification**,
**Translation**, **Installation**, and **Uninstallation**.

```
┌─────────────────────────┐       ┌────────────────────┐       ┌─────────────────────┐
│ Canonical               │ verify│ Harness-Specific   │install│ Active Project /    │
│ Package Source          ├──────►│ Distribution       ├──────►│ Workspace           │
│ (package.release.json)  │trans- │ (dist/<harness>/)  │       │ (.tpu-agent-suite/) │
└─────────────────────────┘  late └────────────────────┘       └─────────────────────┘
```

### Manifest Composition (Linking)
A diagnostic step rather than one of the four stages: prints the manifest
together with everything discovery found from its skills (agents, references,
scripts, schemas, dependencies), so you can inspect exactly what a package
resolves to before verifying or translating it:

```bash
# Pretty-print composed manifest to stdout
python3 framework/compiler.py compose path/to/package

# Write composed package.release.json to file
python3 framework/compiler.py compose path/to/package --output dist/package.release.json
```

### Variant Packages (`--manifest`, `extends`, `add_skills`)
One package directory can release more than one package. Each package has its
own manifest file in the package directory. `compose`, `verify`, `lint`,
`translate` and `explain` read `package.release.json` unless `--manifest <file>`
names another one:

```bash
python3 framework/compiler.py verify package --manifest package.experimental.json
```

A variant manifest names only what differs from a base manifest:

```json
{
  "extends": "package.release.json",
  "name": "tpu-agent-suite-experimental",
  "display_name": "TPU agent suite experimental",
  "description": "...",
  "add_skills": ["close-gaps", "decompose-optimization"]
}
```

`load_package` merges it, in `resolve_manifest_extends`, before any other
check runs:

1. Every field of the base applies first.
2. Every field the variant sets replaces the base's field of that name, whole.
   The replacement is per top-level field: a variant that sets `hooks` or
   `copy` replaces the base's whole list.
3. `add_skills` is appended to the resulting `skills`: the base's list, or the
   variant's own `skills` if it sets one.
4. `extends` and `add_skills` are removed, and the merged manifest is
   validated against the manifest schema like any other.

A change to the base, such as a new hook or a version bump, reaches every
variant without an edit.

The merge rejects:

- `add_skills` without `extends`;
- `extends` that does not name another manifest file;
- a base that itself declares `extends`: only one level is supported;
- `add_skills` that is not a list of skill names, or that repeats a skill
  already in `skills`.

### 1. Package Verification
Strictly validates manifest schema (disallowing unrecognized properties by default),
instructions integrity, tool permissions, compatibility targets, and delegation
topologies (detecting circular delegations, more than three levels below a
released skill, and unreachable subagents). It also checks the framework's
prompt documents (`prompts/`): every label, tag and `{{value}}` must be one
their code supplies:

```bash
python3 framework/compiler.py verify path/to/package

# Optionally permit extra/unrecognized manifest properties
python3 framework/compiler.py verify path/to/package --allow-extra-fields
```

### 2. Harness Translation
Compiles a canonical package into a standalone distribution tailored to a
specific agent harness (`antigravity`, `claude-code`, or `codex`).
Generates native manifests, agent system prompts, skill contracts, and bundles
the portable runtime snapshot:

```bash
python3 framework/compiler.py translate path/to/package \
    --harness [antigravity | claude-code | codex] \
    --output dist/<harness>/<package-name> \
    [--skills skill1,skill2] \
    [--include-internal] \
    [--allow-extra-fields]
```

`--skills` builds the skills it names in place of the ones `package.release.json`
lists. It may name any skill the package holds under `skills/`, released or
not. Each is built whole: the agents it delegates to, the skills it delegates
to, and every reference and script they reach all come along, and nothing is
trimmed from a skill's own delegates. `--skills tpu-agent-export-trajectory`
builds that one skill and no agents. `verify` and `compose` take the same flag.

To build less, name fewer skills. You cannot build a skill with only part of
its delegation tree, because that would test a different skill from the one
users install.

#### Seeing the text the framework adds

The build adds text to each skill and agent, such as the run journal rules
and how to delegate. That text lives in [`prompts/`](prompts/README.md).

To see what one skill or agent gets on one harness, run `explain`:

```bash
python3 framework/compiler.py explain path/to/package <skill-or-agent> \
    --harness [antigravity | claude-code | codex]
```

It lists each block the unit gets and where it is (for example
`contract.md:L35  requires: antigravity, delegates, heartbeat`), then prints the final
text. You don't need to build the package first.

#### Harness-scoped tokens

Most `{{token}}`s expand from the manifest, in `render_agent_references`. A
few can't, because their value depends on the harness being built and nothing
in the manifest knows which that is: `{{harness}}` itself, and
`{{built-in:ask_user_question}}`, which names the tool that puts a question to
the user on the two harnesses that have one and becomes the plain instruction
on the one that doesn't. They are expanded later, by `render_harness_tokens`,
once `translate` has picked a target — and deliberately left alone during
`verify`, where there is no target at all.

### 3. Content Lint
`verify` proves a package is structurally sound: declared files exist, the
delegation graph is legal, tokens resolve. It says nothing about the prose
inside instruction files, which is where a migrated package rots — links into
the old source tree, paths from the origin build system, agents referred to by
their former names, or a capability re-implemented instead of delegated.

```bash
python3 framework/compiler.py lint path/to/package [--output-format github]
```

Checks live in `lint.CHECKS`; each returns `Finding`s and the caller decides
what is fatal. `verify_package` gates on the decidable ones
(`instruction-links`, `reference-links`, `environment-contract`,
`workspace-config-paths`); the rest are reported, since several are heuristics
that can fire on legitimate content. CI runs the full set as annotations.

`lint` takes no `--skills`: it reports on the package as authored, which is
what `package.release.json` releases. It also warns about tags and values the
framework's code declares for a prompt document but no block in it uses.

---

## Tool Taxonomy & Permission Model

Packages declare all tools at the top level of `package.release.json`. Tool names must be globally unique across categories:

1. **`native_tools`**: Standard portable harness primitives (`read`, `write`, `edit`, `search`, `shell`). **Optional** — when a package omits this key entirely, the compiler injects the standard catalog from `definitions/native_tools.json`. Most packages rely on that default and never declare it.
2. **`script_tools`**: Executables shipped in the package, specifying `visibility` (`internal` | `external`) and paired `action_level` (`effect` + `scope`).
3. **`mcp_servers`**: Model Context Protocol servers with `visibility` and `action_level`.
4. **`hooks`**: Declarative lifecycle hooks (`PreToolUse`, `PostToolUse`, `SubagentStop`, `SubagentStart` (Codex only), `SessionStart`, `Stop`, `SessionEnd`) executing runtime actions or custom guard scripts.

An agent's `tools` list must be a subset of the names declared this way;
`verify` rejects any agent referencing an undeclared tool.

### Action Levels (`effect` + `scope` + `approval`)
- **`effect`**: `read` | `write` | `delete` | `execute`
- **`scope`**: `session` | `workspace` | `host`
- **`approval`** *(optional)*: `always` | `never` | `on-demand` (interactive user confirmation on step-over)

Example:

```json
{
  "script_tools": [
    {
      "name": "run_analysis",
      "path": "scripts/analyze.py",
      "visibility": "internal",
      "action_level": { "effect": "execute", "scope": "host", "approval": "on-demand" },
      "description": "Run an analysis pass on the host"
    }
  ],
  "mcp_servers": [
    {
      "name": "results_db",
      "command": "python3",
      "args": ["-m", "db_server"],
      "visibility": "external",
      "action_level": { "effect": "read", "scope": "workspace", "approval": "never" }
    }
  ],
  "hooks": [
    {
      "name": "sensitive-guard",
      "event": "PreToolUse",
      "matchers": ["read", "write", "shell"],
      "action": "script:scripts/guard.py",
      "timeout": 5,
      "visibility": "external"
    }
  ]
}
```

### Universal Lifecycle Hooks Contract

Packages declare lifecycle hooks using portable primitives. Hooks can be declared as **Script Hooks** (file-backed) or **Command Hooks** (direct shell execution):

1. **Script Hooks (`action: "script:<path>"`)**: A script shipped within the package (e.g., `scripts/guard.py`).
2. **Command Hooks (`command: "<command>"`)**: A direct shell command, utility, pipeline, or inline script (e.g., `git diff --quiet`, `flake8`, or `python3 -c "..."`).

At runtime, the embedded hook dispatcher (`runtime.py hook-dispatch`) wraps both types into a unified cross-harness lifecycle:
- **Normalized Inbound Payload**: Normalizes inbound payloads from Claude Code, Codex, and Antigravity (`agy`) into a single unified JSON schema on `stdin`.
- **Deterministic Working Directory**: Always executes hook actions with the target **workspace root** as `cwd`, avoiding harness-specific working directory discrepancies (such as `.agent/` vs `.`).
- **Timeout Enforcement**: Enforces an execution timeout (`--timeout <seconds>`, defaulting to 10s or configured via `timeout` in `package.release.json`). If hook execution exceeds the timeout, the child process is terminated and the hook is settled by its `on_failure` policy (below). The harness itself is registered with the declared timeout plus `HOOK_DISPATCH_HEADROOM_S` (5s); when the harness's `capabilities.max_event_timeout_s` imposes a lower ceiling (such as Codex's 3s cap on `SessionEnd`), the harness timeout is clamped to that ceiling and `--timeout` is clamped 1s below it (`max(1, max_timeout - 1)`), so the dispatcher's verdict reaches the harness before the harness gives up on the hook and kills it.
- **Batched Delegations**: When one tool call delegates to several subagents at once (Antigravity's `invoke_subagent` with more than one entry in `Subagents`), each `PreToolUse` hook runs once per subagent, concurrently, each run under the hook's own timeout, so the batch fits the same harness budget as a single call. Subagents the hook denies are removed from the call and the rest proceed; if it denies all of them, the call is denied. A hook script may therefore run alongside other copies of itself, and must be safe to do so.
- **Outbound Adaptation**: Validates `stdout` against `hook-output.schema.json` and adapts it to the host harness's native contract.

#### Hook Failure Policy (`on_failure`)

A hook *fails* when it does not return a verdict of its own: it times out, exits non-zero, prints non-JSON or JSON that violates `hook-output.schema.json`, or its script cannot be found. A builtin fails when it raises or outruns its timeout. Each hook, builtins included, declares what a failure becomes:

- **`"on_failure": "deny"`** (default): the failure is a `"deny"`, with the failure as its reason. Use it for guards whose silence must not be taken as consent.
- **`"on_failure": "allow"`**: the failure is an `"allow"`, so a broken or hung hook cannot trap the agent (a deny on `Stop` or `SubagentStop` keeps it running). Use it for loggers, recorders, and validators whose absence should not stop the work.

The policy only covers failures: a hook that prints `{"decision": "deny", ...}` is denied under either policy. Any non-zero exit, `2` included, is a failure, since common errors (a shell syntax error, an `argparse` usage error) exit `2` too. Every failure, under either policy, is reported on the dispatcher's `stderr` and appended to `~/.tpu-agent-suite/logs/hook_failures.jsonl`; each record names the workspace it came from.

The policy also covers the dispatcher's own failure to start. `hook-dispatch` puts its verdict in JSON and always exits `0`, so a non-zero exit from it is never a verdict — yet Claude Code reads `2` as a block and Antigravity refuses any non-zero. Three layers keep the declared policy in charge:

- The compiled command ends in a shell fallback, `... || { echo ... >&2; exit N; }`, which needs nothing installed. On tool events `N` is the policy's code: `0` for `allow`, `2` for `deny`. On `Stop`, `SubagentStop` and session events it is always `0`, since a block there means "keep going" and would loop with no way out.
- A `hook-dispatch` whose arguments do not parse is answered in the harness's shape and recorded as a `startup` failure.
- A `runtime.py` whose own imports fail exits by the policy with the reason on `stderr`.

#### Command Hook Execution Semantics

Command hooks allow running arbitrary CLI commands with standard Unix exit code semantics without writing harness-specific adapter code:

- **Exit Code `0` (Success)**:
  - **Empty Output (`""`)**: Automatically synthesized into an `"allow"` decision tailored for the host harness (`hookSpecificOutput.permissionDecision = "allow"` for Claude Code, `{"decision": "allow"}` for Antigravity, `{}` for Codex).
  - **JSON Output**: Validated against `hook-output.schema.json` and translated to the host harness.
- **Non-Zero Exit Code (Failure)**:
  - Settled by `on_failure`: a `"deny"` under the default, with `stderr` (or a fallback exit code message) as the `reason`. To block under either policy, print a JSON deny instead.

```json
{
  "name": "require-clean-working-tree",
  "event": "PreToolUse",
  "matchers": ["shell"],
  "command": "git diff --quiet",
  "timeout": 5,
  "visibility": "external"
}
```

#### Normalized Inbound Schema (`sys.stdin`)
Every hook receives this unified JSON payload defined by `schemas/hook-input.schema.json`:
- **`event`**: `"PreToolUse"` | `"PostToolUse"` | `"SubagentStop"` | `"SubagentStart"` | `"SessionStart"` | `"Stop"` | `"SessionEnd"`.
- **`tool`**: Canonical tool name (`"shell"`, `"read"`, `"write"`, `"edit"`, `"search"`, `"web_search"`, `"web_fetch"`, `"delegate"`).
- **`subagent`**: Subagent identifier (populated for `SubagentStop`, `SubagentStart` or delegation events).
- **`args`**: Normalized parameter dictionary (e.g. `{"command": "..."}`, `{"path": "..."}`, or `{"subagent": "...", "prompt": "..."}` when tool is `"delegate"`).
- **`output`**: Execution output or deliverable (`null` for `PreToolUse`, populated for `PostToolUse` and `SubagentStop`).
- **`context`**: Dictionary containing `"workspace"` and `"package"`.

> **Notes on `SubagentStop`, hand-back tools, and background work:**
> - **Turn-pause filtering:** Native harnesses fire subagent stop events on turn pauses and user interruptions; `runtime.py` filters these out so canonical `SubagentStop` hooks run **only** when a subagent finishes and owes a deliverable.
> - **Claude Code `SubagentHandback` (auto mode):** In auto mode, Claude Code subagents return results via a `SubagentHandback` tool call rather than plain text. When `schemas/event-mappings.json` declares a `handback` entry on `SubagentStop`, the compiler also binds `SubagentStop` hooks as `PreToolUse` hooks on `SubagentHandback` (`args.handback = true`, `--handback-event PreToolUse`), and skips the redundant native stop when `SubagentHandback` was offered or accepted for that prompt (`transcript_offer` / `transcript_prompt_id`).
> - **Live background tasks (`bg_ledger.py`):** A subagent stopping while a background child or `Bash` task is still running is not finished. Antigravity sets `fullyIdle` natively; on Claude Code, `track-background` intersects `PostToolUse` launches (`async_launched` / `backgroundTaskId`) with live `background_tasks` (`args.fully_idle`, `args.outstanding_work`). Interactive sessions (`CLAUDE_CODE_ENTRYPOINT=cli`) skip the pause and resume on completion; headless runs (`sdk-cli` / `claude -p`) **refuse** the stop (instructing `sleep 20`) so background work is never orphaned. Agents without `shell` cannot wait, so their contract requires foreground delegation.

#### Universal Outbound Schema (`sys.stdout`)
Every hook emitting output uses this unified JSON payload defined by `schemas/hook-output.schema.json`:

```json
{
  "decision": "allow",
  "reason": "Why denied (if decision is deny)",
  "message": "Optional user notification banner",
  "context": "Optional context injected into LLM conversation",
  "followup_message": "Optional feedback directed to the subagent to continue or repair deliverables",
  "updated_args": { ... },
  "updated_output": "..."
}
```

#### Minimalist Developer Script Hook Template

```python
#!/usr/bin/env python3
"""A universal lifecycle hook running identically on Claude Code, Antigravity, and Codex."""
import json
import sys

def main():
    data = json.load(sys.stdin)
    tool = data.get("tool")
    args = data.get("args", {})

    if tool == "shell" and "rm -rf /" in args.get("command", ""):
        print(json.dumps({
            "decision": "deny",
            "reason": "Destructive shell command prohibited."
        }))
        return

    print(json.dumps({
        "decision": "allow",
        "message": f"Verified {tool} execution."
    }))

if __name__ == "__main__":
    main()
```

### Units, frontmatter and layout

What each kind of unit is and where each one lives before and after install:
[Package](../docs/design/package.md). What its frontmatter declares and how
the compiler discovers units from the released skills:
[Package format](../docs/design/package-format.md).

---

### 4. Installation & Uninstallation (`installer.py`)

For full end-user install (`install-plugin` native user-level plugins and legacy `install` workspace installs), upgrade, headless CI, workspace memory (`CLAUDE.md` / `AGENTS.md`), and uninstall instructions, see **[`docs/install.md`](../docs/install.md)** and **[`docs/design/installer.md`](../docs/design/installer.md)**.

CLI reference summary:

```bash
# Zero-repo native plugin install (Claude Code, Antigravity, or Codex)
python3 dist/claude-code/<pkg>/framework/installer.py install-plugin

# Legacy install into project scope (requires --destination) or user scope (~/.<harness>/)
# Deprecated in v0.8.0 (scheduled for removal in v0.9.0).
python3 framework/installer.py install dist/<harness>/<pkg> --destination /path/to/project
python3 framework/installer.py install dist/<harness>/<pkg> --scope user

# Optional flags: --non-interactive, --no-upgrade, --clean, --skip-host-check, --skip-harness-check, --no-workspace-memory, --relocated-store, --force
# (Upgrading an existing install is enabled by default; ownership is tracked in ownership.json.)

# Uninstall from project or user scope
python3 framework/installer.py uninstall --destination /path/to/project
python3 framework/installer.py uninstall --scope user
```

---

## Embedded Runtime Architecture

Every generated distribution ships `framework/` as is, minus the build tools
(`compiler.py`, `builder/`, `lint.py`, `frontmatter.py`, `definitions/`, `templates/`,
the prompt documents the build compiles in, and each harness's
`harnesses/<harness>/build.py`), so
the runtime has the same paths and imports as here. Installed agent entrypoints invoke
this local runtime to manage execution sessions and artifact lifecycles without
relying on external framework installations.

### Run Namespace Isolation
Before initiating subagent delegation, a released skill allocates a
collision-resistant, timestamped run directory in central storage under
`~/.tpu-agent-suite/runs/<run-id>/`. (`$TPU_AGENT_SUITE_HOME` moves the store
for tests only; the installer refuses it, because installed hooks always run
from `~/.tpu-agent-suite`.)

```bash
python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@<version>/framework/runtime.py start-run
```

Output:

```json
{
   "created_at" : "2026-08-14T05:00:00Z",
   "environment_revision" : 1,
   "version" : "<version>",
   "package" : "tpu-agent-suite",
   "run_id" : "20260814T050000Z-7a3b9f12c4d5"
}
```

### Contract & Payload Validation
Validates input and output instances against package schemas using the
deterministic JSON Schema validator:

```bash
python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@<version>/framework/runtime.py validate \
    --schema ~/.tpu-agent-suite/packages/tpu-agent-suite@<version>/schemas/analysis-request.json \
    instance.json
```

---

## Dependency Packaging & Requirements Trimming

Packages define Python dependencies centrally to eliminate scattered requirements files and avoid conflicting per-agent ranges:

1. **Central Catalogs (`requirements-client.txt` and `requirements-tpu.txt`)**:
   - `requirements-client.txt`: Declares all host-side dependencies with explicit version constraints (e.g. `pydantic>=2.0.0`).
   - `requirements-tpu.txt`: Declares remote TPU workload dependencies with explicit version constraints (e.g. `torch>=2.11.0,<2.14`, `libtpu>=0.0.44`).
   - Package entries in central catalogs must specify version constraints; unpinned entries fail `compiler.py verify`.
   - Pip options (such as `-f` or `--extra-index-url`) are preserved when emitting distributions, while `#` maintainer comments stay in the source catalogs.
   - `compute/env_check.py` checks the installed versions against them, and fails a requirement when a distribution listed for it in `CONFLICTS` is installed too: `requirements-client.txt` on the installing machine at install, `requirements-tpu.txt` on the compute target in `compute setup verify` (see `compute/README.md`).

2. **Frontmatter Declarations**:
   - A skill, agent or reference declares only unpinned canonical package names in its `host_dependencies` and `tpu_dependencies` frontmatter arrays (e.g. `["google-cloud-aiplatform", "vertexai"]`); the compiler unions them across the package.
   - All declared dependency names must resolve against the root catalogs during `compiler.py verify`.

3. **Trimming**:
   - The compiler trims `requirements-client.txt` and `requirements-tpu.txt` to the dependencies the built units declare, omitting the rest.

---

## Core Guarantees

The guarantees every package gets on every harness are listed in
[Framework](../docs/design/framework.md#guarantees).

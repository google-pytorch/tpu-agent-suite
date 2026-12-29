# Developing TPU agent suite

How to set up a development environment, the groundrules every change follows,
what the CI gates are, and the short
path for the common contributions: a new agent, a tpu-knowledge-base source, an
eval dataset. External pull requests are not accepted at this time (see
[`CONTRIBUTING.md`](../CONTRIBUTING.md)); this guide is for maintainers.

Reference material this guide points into:

- [`docs/building.md`](building.md): short day-one overview of what the framework provides vs. what partner teams own, core APIs, and quick start.
- [`docs/design/`](design/README.md): how the framework and the suite are designed; [Package](design/package.md) covers the unit kinds and [Package format](design/package-format.md) their frontmatter and tokens.
- [`README.md`](../README.md): package/framework layout, harness matrix, install walkthrough.
- [`framework/README.md`](../framework/README.md): compiler, installer, hooks, runtime reference.
- [`package/README.md`](../package/README.md): the full guide to converting an existing skill into a TPU agent suite package.
- [`eval/README.md`](../eval/README.md): the evaluation runner.

---

## Groundrules

These apply to every change merged to `main`.

1. **New prose units follow the package format.** A new agent, skill or
   reference carries the frontmatter that
   [Package format](design/package-format.md) defines. A skill is listed under `skills` or `add_skills` in the manifest
   that ships it. Agents and references are not listed: the compiler finds
   them through the `delegates` and `references` frontmatter of the units
   that use them.
2. **No bespoke task-agnostic scripts.** Functionality that more than one agent
   needs goes through the runtime or a shared agent. For example, TPU access
   goes through `runtime.py compute` commands, not a script of your own. Every
   agent declares meaningful `accepts` and `produces` schemas.
3. **`package.release.json` ships only thoroughly tested functionality.**
   Skills listed there reach every user, so adding one is a product decision
   as well as an engineering one. New functionality is added to it only in
   the version-bump PR (the PR that sets the next `"version"`), and only once:
   - its user journeys show consistently performant eval results;
   - the product owners approve releasing it;
   - it is described in that release's `release-notes/vX.Y.Z.md`.
4. **Experimental work uses a separate manifest.** Experimental work lives
   outside `package.release.json`: `package.experimental.json` (`extends`
   `package.release.json` via `add_skills` and `add_hooks`) for serving/inference optimization
   skills, `package.train.json` (standalone `skills`) for training optimization
   skills, or a manifest of your own (see
   [The experimental package](#the-experimental-package-tpu-agent-suite-experimental)
   and [The training package](#the-training-package-tpu-agent-suite-train)).
   Keep training-only skills in `package.train.json` rather than
   `package.experimental.json` so they do not pull in inference agents or
   collide with inference skills in the same workspace. Experimental work merges
   to `main` as long as it does not break anything already released.
5. **Reuse first; duplicate only with a plan.** New prose units and code should
   reuse what already exists, within reason. Duplication is acceptable when
   reuse would risk breaking existing functionality, or would significantly slow
   down introducing or validating new functionality. In that case, the PR
   states what is duplicated and the plan for removing it.
6. **Two-tier evidence bar for PRs changing agent behavior.** Keep `main` lean
   and evidence-driven:
   - **Tier 1:** Localized bug fixes, behavior-preserving plumbing, CI, tests,
     docs, and minor prose edits (typos, broken links, or wording fixes that do
     not change agent instructions or decisions). Land normally on `main` with
     standard review, local gates, and CI smoke checks.
   - **Tier 2:** Substantive changes to prompts, skills, references,
     `framework/prompts/`, heuristics, or loop logic that alter default `main`
     behavior (including regression fixes that rewrite a shared released unit).
     Before merging, run the same agent-suite eval config on the `main`
     merge-base SHA and on the PR head SHA (`n_attempts >= 3` each) over the
     targeted task(s) or relevant subset — not the no-skills `baseline` control
     arm (see [§6](#6-adding-an-evaluation-dataset-or-config)). Name the target
     metric and show clear lift with no regressions.
   - **Tier 2 (gated):** Without `n_attempts >= 3` eval evidence, keep the
     change in a `[DRAFT]` PR or isolate it in a non-release manifest
     (`package.experimental.json` or `package.train.json`) without modifying
     shared released units (prompts, references, scripts, or hooks). The one
     exception for shared released code is gating executable Python/script loop
     logic behind an explicit off-by-default code flag (static prompt prose has
     no feature-flag mechanism). Track deferred ideas in `[DRAFT]` PRs and the
     issue tracker rather than a separate manual ledger.
   - **Exceptions (`Eval-Waiver`):** Applies only to the Tier 2 bar on existing
     default behavior (such as an urgent regression fix rewriting a shared
     released unit). Include an `Eval-Waiver` line in the PR description naming
     the reason, approving tech lead, and follow-up tracking issue.
     `Eval-Waiver` never overrides Groundrule 3's release-manifest gate; new
     scaffolding without an eval suite belongs in a non-release manifest or a
     `[DRAFT]` PR.

### Versioning

Releases follow [Semantic Versioning](https://semver.org). The interface is
what users depend on: skill names, the install layout, configuration and the
runtime CLI. Before 1.0.0:

- a regular release bumps the minor version (0.8.0 → 0.9.0) and may change
  the interface;
- a bug-fix release bumps the patch version (0.8.0 → 0.8.1) and must not.

1.0.0 marks the commitment to a stable interface. After that, an incompatible
change needs a major version bump.

---

## 1. Environment

Three environments exist, and they are not interchangeable:

| Purpose | Install | Used by |
| :--- | :--- | :--- |
| Build, verify, and test the package | `pip install -r cicd-requirements.txt` | `make verify`, `make test`, `make build`, `make lint`, `make coverage` |
| Run the installed agents on a host | `pip install -r package/requirements-client.txt` | Agent scripts at runtime (see [install.md](install.md#1-host-prerequisites)) |
| Run evaluations | `./eval/setup.sh` (uses `uv`, needs Docker) | `eval/run.py`, `verify.sh`, `sandbox.sh` |

For day-to-day work on the package you need only the first:

```bash
python3 -m venv ~/.venv/tpu_agent_suite_dev && source ~/.venv/tpu_agent_suite_dev/bin/activate
pip install -r cicd-requirements.txt
pip install pre-commit
pre-commit install
```

`.pre-commit-config.yaml` at the repo root declares `pre-commit`, `pre-push`,
and `commit-msg` hook types, so a plain `pre-commit install` sets up everything.
Among other things the hooks add a `Signed-off-by:` trailer to each commit, run
`ruff`/`yapf`/`isort`, fix markdown, validate the knowledge base, and run
`.ci/check_denylist.py` on both `git commit` and `git push`. Under
`framework/`, `google/drivers/` and `google/tests/`, `ruff` also enforces the
docstring convention (its `D` rules, Google style): public functions, methods
and classes carry a docstring whose first line is a one-sentence summary ending
in a period. In checkouts
where the repository denylist is not present on disk, place your local copy at
`~/.cache/tpu-agent-suite/denylist.yaml` before committing:

```bash
mkdir -p ~/.cache/tpu-agent-suite && cp <path-to-denylist.yaml> ~/.cache/tpu-agent-suite/denylist.yaml
```

Agent instruction files (`package/**/*.md`), knowledge base `raw/` sources and
the generated codebase symbol catalogs are excluded from formatting, since they
are consumed byte-for-byte.

---

## 2. The development loop

All `make` targets run from the repository root. `make help` lists them.

```bash
make verify   # gate: manifest schema, delegation graph, referenced files, knowledge base index/log
make test     # framework, package (translation parity), and tpu-knowledge-base unit tests
make lint           # content lint checks on instruction prose and scripts (enforced in CI + PR annotations)
make build          # compile dist/<harness>/tpu-agent-suite for all three harnesses
make install-plugin # compile and install native user-level plugin (optional HARNESS=claude-code|antigravity|codex)
```

To regenerate cross-harness compiler translation goldens after an intentional
translator change (never edit files under `testdata/translation_goldens/` by
hand; review the resulting `git diff` across all harnesses):

```bash
UPDATE_GOLDENS=1 python3 -m unittest framework/tests/builder/test_translation_goldens.py
```

When adding a new compiler feature (for example, a new frontmatter field,
template token, or hook option), add a minimal case to
`_create_golden_package()` in `test_translation_goldens.py` and re-run with
`UPDATE_GOLDENS=1`. Because `_create_golden_package()` builds on the shared
`helpers._create_valid_package()` fixture, unrelated edits to that shared
fixture will also churn the goldens; regenerating and reviewing the diff is the
expected response. Shared `compute` and `journal` prose blocks are collapsed
automatically, so wording edits there do not require updating goldens.

What each one catches:

- **`verify`** is the structural merge gate. It validates `package.release.json` against the
  schema, checks that every referenced instruction/schema/script/reference
  exists, enforces the delegation rules (no cycles, at most 3 levels below a
  released skill, every agent reachable), and runs `validate-kb`. A *released
  skill* is one that `package.release.json` lists under `skills`, or that `--skills`
  names for a build; those are the roots the compiler starts from. It also runs the
  four lint checks that are decidable (`instruction-links`, `reference-links`,
  `environment-contract`, `workspace-config-paths`).
- **`test`** runs `make test-framework`, `make test-package`, and
  `make test-knowledge-base`. The package tests include one translation parity
  suite per harness; if you change a translator or an agent's frontmatter, these
  are what break.
- **`lint`** checks instruction and script content rules not covered by `verify`.
  Findings exit non-zero (enforced in CI and surfaced as inline PR annotations),
  while informational `WARNING:` lines for unreachable files or undeclared
  catalog entries do not fail the check.
- **`build`** is what `dist/` and the evaluation staging consume.

`make test-all` additionally runs the companion `*_test.py` suites next to
package scripts; those need the host requirements installed and are local
only. `make coverage` enforces the framework coverage floor;
`make coverage-diff DIFF_BASE=origin/main` checks only your changed lines.

To try a change end to end as a native user-level plugin (zero files written to
your test workspace), run `make install-plugin` and open a new session in a
scratch directory:

```bash
make install-plugin
mkdir -p /tmp/scratch-workspace && cd /tmp/scratch-workspace && git init
```

*(Legacy pinned workspace installs via `make build && python3 framework/installer.py install dist/<harness>/tpu-agent-suite --destination /tmp/scratch-workspace --non-interactive` are deprecated in `v0.8.0` and scheduled for removal in `v0.9.0`.)* The first session sets compute up, or see
[Headless installs](install.md#headless-installs-ci-containers) to create a
profile from the command line.

### Testing a new feature across harnesses

What to test depends on what you changed:

| What you changed | Unit and schema tests (`make test`) | Cross-harness checks (`make test`) | Live harness check (manual or CI) |
| :--- | :--- | :--- | :--- |
| **Compiler change** (frontmatter field, template token, layout rule, capability check) | Add cases to `framework/tests/builder/test_translators.py`, `test_layout.py`, or `test_package.py`. | Add a minimal case to `_create_golden_package()` in `framework/tests/builder/test_translation_goldens.py` and re-run with `UPDATE_GOLDENS=1` to check the diff across `claude-code`, `antigravity`, and `codex`. Update `package/tests/test_translation_{base,claude,antigravity,codex}.py` if compiled package output changes. | `make build` and `make install-plugin HARNESS=<harness>` in a scratch workspace. |
| **Lifecycle hook or guardrail** (`PreToolUse`, delegation checks, sealing) | Add payload tests to `framework/tests/test_hooks_e2e.py` and `framework/tests/test_contract_hooks.py`. | Add shared assertions in `framework/tests/harnesses/conformance.py` and harness-specific tests in `framework/tests/harnesses/test_{claude_code,antigravity,antigravity_hooks,codex}.py`. Regenerate translation goldens if hook config changes. | Trigger the hook in a live session via `make install-plugin` or `./eval/sandbox.sh -c <config-dir>/agent-suite` (`claude-code`, `agy`, `codex`). |
| **Agent, skill, or delegation behavior** (e.g., foreground/background delegation, routing, new agent) | Add schema and example tests in `package/tests/test_<agent>_schemas.py` and run `make verify && make lint`. | `package/tests/test_translation_{claude,antigravity,codex}.py` checks compiled agent and skill wiring across all three harnesses automatically. | Run a live session via `./eval/sandbox.sh -c <config-dir>/agent-suite` (`install_claude`, `install_agy`, `install_codex`). For behavior you want gated in CI, add or update a Harbor task under `eval/datasets/` and run against `eval/configs/<config-dir>/`. |
| **Runtime command or compute driver** (`runtime.py`, `framework/compute/`, `framework/hc/`) | Add unit tests in `framework/tests/test_runtime.py`, `framework/tests/compute/`, or `framework/tests/hc/`. | Run `package/tests/test_runtime_portability.py` and `make test-framework`. | Verify end to end with `make install-plugin` or `./eval/sandbox.sh` against a cluster. |
| **Package script** (`package/scripts/<family>/`) | Add a companion `*_test.py` next to the script (`make test-all`). | `package/tests/test_script_imports_declared.py` checks that script dependencies are declared. | Run the script inside the target container or via `eval/sandbox.sh`. |

No-LLM compiler, conformance, golden, and hook-payload checks run on every PR via `make verify && make test && make lint`. Live cross-harness behavior (such as foreground vs. background delegation or real hook firing) is tested via `eval/sandbox.sh`, PR `smoke-check`, and cross-harness Harbor nightlies.

### Building a package

To build the distribution for a specific harness, run:

```bash
python3 framework/compiler.py translate package --harness <harness> --output dist/<harness>/tpu-agent-suite
```

*(Replace `<harness>` with `claude-code`, `codex`, or `antigravity`).*

The compiled distribution directory bundles translated skills, compiled agent prompts, harness configuration, lifecycle hooks, the runtime and installer (in `framework/`), dependency manifests, and a README.

If you also want to package that single distribution into an archive (`.tar.gz`):

```bash
python3 framework/compiler.py archive --dist-dir dist --output dist/archives --harness <harness>
```

To install the result, follow [install.md](install.md#2-install-upgrade-and-uninstall).

#### The experimental package (`tpu-agent-suite-experimental`)

`package/package.experimental.json` builds `tpu-agent-suite-experimental`, a package for testing. It releases everything `tpu-agent-suite` releases, plus the vLLM optimization skills (`close-gaps`, `decompose-optimization`, `write-tpu-kernels` and others).

It is a complete package, not an add-on. It has its own runtime, compute environment and hooks, and it builds every agent its skills use. A workspace holds one package at a time, so **install either `tpu-agent-suite` or `tpu-agent-suite-experimental`, not both**. To switch, uninstall the installed package first.

```bash
make build-experimental
python3 dist/<harness>/tpu-agent-suite-experimental/framework/installer.py install-plugin
```

Both packages are built from the same files in `package/`. `--manifest` selects the manifest file, and works with `compose`, `verify`, `lint`, `translate` and `explain`. It defaults to `package.release.json`.

`package.experimental.json` declares `"extends": "package.release.json"`. It takes every field of `package.release.json`, replaces `name`, `display_name` and `description`, and lists only the skills and hooks it adds under `add_skills` and `add_hooks`. A change to `package.release.json`, such as a new hook or a version bump, therefore reaches both packages. Only one level of `extends` is supported.

#### The training package (`tpu-agent-suite-train`)

`package/package.train.json` is a standalone manifest building `tpu-agent-suite-train`, an experimental training optimization and workload troubleshooting package. Build and verify it with `make build-train` and `make verify-train` (or `--manifest package.train.json`).

---

## 3. What CI runs

Every pull request runs the following checks:

| Gate | Runs | Required? |
| :--- | :--- | :--- |
| **Package & unit tests** | `make verify`, `make verify-experimental`, `make verify-train`, `make validate-kb KB_BASE=origin/<base>`, `make test`, `make test-eval`, `make build`, `compiler.py lint` (plus `--no-overlays` `verify` / `verify-experimental` / `verify-train` / `lint`, and `google/tests` when present), `make coverage`, `make coverage-diff` | yes (`coverage-diff` advisory) |
| **Formatting & denylist** | The `pre-commit` hook set plus `.ci/check_denylist.py` on PR diffs, commit messages, and PR titles | yes |
| **Dataset naming** | Eval dataset and task folder naming (`^[a-z0-9-]+$`) | yes, when `eval/**` changes |
| **Code owners** | Code-owner approval on protected onboarding, framework, documentation, and infrastructure paths | yes |
| **Smoke evaluation** | The `smoke-check` Harbor evaluation when package, framework, or evaluation files change | reported |

After a pull request merges, the push to `main` runs the **post-submit regression check** (`nexus-eval-postsubmit`):
changed `nightly-functional` tasks, the user-scope install evaluation, and the
workload-triage suite, each only when its own files change. They do not run on
open pull requests and do not gate merging.

Release builds validate `release-notes/v<version>.md` (copied from
`release-notes/TEMPLATE.md`), compile standalone per-harness archives without
internal overlays, scan the compiled `dist/` with `.ci/check_denylist.py`,
smoke-test installing the built archive(s) in a clean workspace, and emit
`SHA256SUMS`.

Run the same commands locally before pushing; CI adds nothing you cannot
reproduce with the commands in the table above plus `pre-commit run --all-files`.

---

## 4. Adding an agent to an existing package

`package/README.md` walks through converting a whole skill from scratch;
[Choosing a kind](design/package.md#choosing-a-kind) decides between a skill, an
agent, a reference, or inline prose. To scaffold one with an agent harness
(Claude Code, Antigravity, or Codex), prompt it with:

```text
Follow @docs/developing.md (§4–§4c) to scaffold a new [agent | skill] named `<name>` that <one-line purpose>, wired into `<caller-or-manifest>`.
```

Adding one agent to a domain that already exists:

1. **Write the instruction file** at `package/agents/<agent-name>.md`
   (validated against `framework/schemas/agent-frontmatter.schema.json`; never
   grant skill-only tool `ask` to an agent):

   ```yaml
   ---
   name: my-agent                       # unique, lowercase hyphen-case
   description: One line on what it does.
   tools: [read]                        # minimum of read | write | edit | shell | search | web_search | web_fetch
   accepts: schemas/my-agent-request.json   # typed input contract under schemas/
   produces: schemas/my-agent-result.json
   delegates: []
   scripts: []                          # under scripts/, copied into the dist
   references: []                       # files or directories under references/
   host_dependencies: []                # unpinned names; pinned in requirements-client.txt
   tpu_dependencies: []                 # unpinned names; pinned in requirements-tpu.txt
   ---
   ```

   In prose, name other agents with `{{agent:<name>}}` and package files with
   `{{script:..}}`, `{{reference:..}}`, `{{data:..}}` or `{{schema:..}}`, never
   by a typed-out path. Prefix workspace paths with `<workspace>/...`,
   `<work>/...`, or `workspace/...` (for example `` `<workspace>/scripts/train.py` ``
   — `./...` passes `verify`, whereas inline backticked `` `./config.json` ``
   still trips `lint`'s `bare-paths` check). The full list is in
   [Tokens](design/package-format.md#tokens).

   Don't write generic compute instructions (`run` vs. `submit`, job
   wait/logs/artifacts) or session-journal instructions. The compiler adds
   both for you:

   - **Compute:** added to every agent or skill that uses compute. An agent
     uses it only when its frontmatter says `services: [compute]`; a skill
     uses it whenever its `tools` include `shell` (or it lists none), unless
     it sets `services: []`. `lint`'s `compute-opt-in` check flags an agent
     whose instructions or references run `{{runtime}} compute` without
     declaring it, and `generic-compute-prose` flags compute instructions you
     wrote yourself.
   - **Journal:** added to every agent that declares `services: [journal]`
     (declare it when the agent forms and tests hypotheses, not for lookups
     or bookkeeping), and to every skill whose `tools` include `shell` (or
     it lists none), unless it sets `services: []`.

2. **Nothing to register; place scripts and references under their `<family>/` directory.**
   The compiler finds an agent by following `delegates` from the released
   skills, so wiring the delegation (next step) is what makes it part of the
   build. Pin any new pip dependencies in `package/requirements-client.txt` /
   `requirements-tpu.txt` (unpinned entries fail `verify`). Scripts go under
   `package/scripts/<family>/` (with companion `*_test.py` files beside them)
   and references under `package/references/<family>/`; a reference may declare
   its own scripts, references, delegates and dependencies in optional
   frontmatter (`framework/schemas/reference-frontmatter.schema.json`), and
   every reader inherits them.

   When porting an external tool or adding a multi-file Python package, flatten
   it into a single self-contained `package/scripts/<family>/` directory (like
   `package/scripts/workload-microbenchmark/`) — no nested `skills/.../scripts/`
   or single-implementation `backends/` wrappers, no standalone
   `pyproject.toml`/`setup.py`, no `..` `sys.path` walks across package roots,
   and **never** place nested `AGENTS.md` or `CLAUDE.md` files under `package/`
   or `scripts/` (harnesses auto-load nested `AGENTS.md` files into context; put
   provenance or citations in `SOURCES.md` or `references/`). Agent-invoked CLIs
   should fail fast on unknown flags (`argparse` `parse_args`, not
   `parse_known_args`).

3. **Wire the delegation.** Add the name to the `delegates` list of the agent
   that will call it, and mention it in that agent's prose with an
   `{{agent:my-agent}}` token. If it is a new top-level workflow, add a routing
   line in `package/skills/tpu-agent/SKILL.md` and to that file's `delegates`.

4. **Add schemas and contract tests** under `package/schemas/` and
   `package/tests/test_<agent>_schemas.py`. Every `schemas/*.json` is registered
   automatically. Set `"additionalProperties": false`, include valid
   `"examples"` for each outcome, and express per-status required fields with
   `"status_requires"` or `"oneOf"` (`framework/utils.py`'s
   `JSON_SCHEMA_KEYWORDS` omits `$ref`, `if`/`then`, and `allOf`;
   every `status_requires` key must appear in `properties.status.enum` and its
   fields must not be in top-level `required`; `agent_contracts.result_problems(schema, payload)`
   enforces non-empty values for `status_requires` fields and, when `artifacts`
   is a property, non-empty `artifacts` on `"status": "completed"`; leave
   `"failed"` out of `status_requires` so `test_runtime.py` confirms at least
   one failure status can always be returned). Mark string fields that hold
   artifact paths with `"x-evidence": "artifact"` and fields that hold compute
   job ids with `"x-evidence": "job_id"`, so the contract hook checks them
   against the session's run:

   ```json
   {
     "$schema": "https://json-schema.org/draft/2020-12/schema",
     "$id": "my-agent-result.json",
     "title": "my-agent Result",
     "type": "object",
     "additionalProperties": false,
     "required": ["status", "summary", "run_id"],
     "status_requires": {
       "completed": ["artifacts"],
       "invalid_input": ["missing"]
     },
     "properties": {
       "status": { "type": "string", "enum": ["completed", "invalid_input", "failed"] },
       "summary": { "type": "string", "minLength": 1 },
       "run_id": { "type": "string", "pattern": "^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{12}$" },
       "artifacts": { "type": "array", "items": { "type": "string", "minLength": 1 } },
       "missing": { "type": "array", "items": { "type": "string", "minLength": 1 } },
       "failure_reason": { "type": "string" }
     },
     "examples": [
       {
         "status": "completed",
         "summary": "Wrote report.",
         "artifacts": ["~/.tpu-agent-suite/runs/20260921T120000Z-abcdef012345/artifacts/my-agent/report.md"],
         "run_id": "20260921T120000Z-abcdef012345"
       },
       {
         "status": "invalid_input",
         "summary": "Missing model config.",
         "missing": ["model_config_path"],
         "run_id": "20260921T120000Z-abcdef012345"
       },
       {
         "status": "failed",
         "summary": "Target unreachable.",
         "failure_reason": "compute_run_failed",
         "run_id": "20260921T120000Z-abcdef012345"
       }
     ]
   }
   ```

   Follow [`package/schemas/roofline-request.json`](../package/schemas/roofline-request.json),
   [`package/schemas/roofline-result.json`](../package/schemas/roofline-result.json)
   (or [`package/schemas/code-arm-result.json`](../package/schemas/code-arm-result.json)
   when `oneOf` is needed), and
   [`package/tests/test_roofline_schemas.py`](../package/tests/test_roofline_schemas.py)
   for a complete request/result pair and contract test.

5. **Profiling?** Do not run XProf. Delegate to `{{agent:tpu-diagnostics}}`
   instead; `lint` flags direct XProf use. See
   [`package/README.md`, Step 4.5](../package/README.md#step-45-profiling-ask-tpu-diagnostics-dont-run-xprof).

6. `make verify && make test && make lint`, then build and install into a
   scratch workspace to try it.

---

## 4b. Adding a user-invocable skill

Typically, an agent is reached by delegation; a **skill** is reached by the user typing
`/<name>`. No harness in `compatibility_targets` lets an agent register a
command that users invoke directly, so a lightweight skill is how the framework gets
that effect: it is the one user-invocable surface all three harnesses share.

Use one for an action that should be close to deterministic --
`tpu-agent-export-trajectory` is the worked example. Close to, not actually: the
model still reads the skill and composes the call, so determinism is a
property of how narrowly the body is written, never something the mechanism
enforces.

1. **Write the instruction file** at
   `package/skills/<skill-name>/SKILL.md`, with frontmatter carrying
   `name` and `description` (and, if it delegates, `delegates`):

   ```yaml
   ---
   name: my-skill
   description: One line the harness shows when listing skills.
   ---
   ```

   The same resource tokens apply, plus `{{harness}}`, which resolves to the
   harness being compiled for. A skill that drives a runtime command should
   spell it once:

   ```
   {{runtime}} my-command --harness {{harness}} --package {{package_tag}}
   ```

2. **Register it in a manifest.** Skills are what users see and invoke, so
   where you register one decides who gets it. (Agents and references are
   not listed; a skill pulls them in through `delegates` and `references`.)

   - **For experimental serving / inference optimization skills,** list it under
     `add_skills` in `package/package.experimental.json` (which `extends`
     `package.release.json`; see
     [The experimental package](#the-experimental-package-tpu-agent-suite-experimental)).
   - **For experimental training skills,** list it under `skills` in
     `package/package.train.json` (standalone manifest; see
     [The training package](#the-training-package-tpu-agent-suite-train)), or
     create a separate manifest for a distinct initiative so skills from
     unrelated workflows do not collide in one workspace.
   - **To release it to every user,** it moves to `skills` in
     `package/package.release.json`. That is a product decision as much as an
     engineering one: it needs approval, and happens only in a version-bump
     PR (see [Groundrules](#groundrules)).

   ```json
   "add_skills": ["my-skill"]
   ```

   The name is the directory under `skills/`, and the document's frontmatter
   must agree with it, so the two cannot drift apart. No skill is special:
   the order in either list means nothing.

3. **Write the body to leave as little to judgement as possible.** State the
   single command to run, say what to do with each failure the command can
   report, and say plainly what the model must *not* invent -- consent flags
   especially. These narrow the model's choices rather than removing them, so
   anything that must actually be enforced belongs in the runtime the skill
   calls, not in its prose.

4. `make verify && make test && make lint && make build`. The compiler emits
   `dist/<harness>/tpu-agent-suite/skills/<skill-name>/SKILL.md` for all three
   harnesses, and `tpu-agent-suite-install.json` gains a copy rule per harness.
   Nothing else needs changing: the install specs emit one copy rule for
   every declared skill. For another manifest, pass `--manifest <file>` to
   `compose`, `verify`, `lint`, `translate` and `explain`.

---

## 4c. Pre-PR checklist for skills, agents, and references

- [ ] **Frontmatter & layout**: frontmatter validates against `framework/schemas/{agent,skill,reference}-frontmatter.schema.json`; `agents/` and `skills/<name>/` contain no subdirectories; `scripts/<family>/` is flattened into one self-contained directory (no `..` `sys.path` walks, standalone `pyproject.toml`, or nested `AGENTS.md`/`CLAUDE.md` files); `host_dependencies` / `tpu_dependencies` are unpinned names with version constraints pinned in `package/requirements-{client,tpu}.txt`.
- [ ] **Declaration & link parity**: every `scripts`, `references`, and `delegates` entry is referenced in prose (`unused-declarations`, `delegation-consistency`), and every markdown link resolves to a declared bundled file (`instruction-links`, `reference-links`).
- [ ] **Deterministic code & prose rigor**: deterministic logic lives in Python/runtime/schemas rather than prompt prose, and CLI entry points fail fast on unknown flags (`parse_args`); prompts use `{{runtime}} compute ...` without restating generic compute (`generic-compute-prose`) or journal mechanics, use `{{built-in:ask_user_question}}` in skills rather than harness-specific tools (`ask_question`, `AskUserQuestion`, `request_user_input`, `invoke_subagent`, `Bash tool`; `legacy-paths`), state no harness-specific subagent waiting (`transcript.jsonl`), cite public TPU facts via `{{agent:tpu-knowledge-base}}`, and contain zero internal/non-public references (`.ci/check_denylist.py`).
- [ ] **Local gates pass**: `make verify && make verify-experimental && make verify-train && make lint && make test && pre-commit run --all-files` (for experimental or training units, also check `python3 framework/compiler.py lint package --manifest <manifest>` reports no findings or warnings on your files).
- [ ] **Two-tier eval evidence**: satisfies [Groundrule 6](#groundrules) (`Tier 1`, matched-SHA `n_attempts >= 3` merge-base vs. PR head eval evidence on the targeted task(s), `[DRAFT]` / `Tier 2 (gated)`, or `Eval-Waiver`).

---

## 5. Contributing a tpu-knowledge-base source

Agents do not answer public TPU facts from memory: they ask the `tpu-knowledge-base`
agent, which quotes the public page and returns its URL. What it may look up is
the index at `package/data/tpu-knowledge-base/index/*.jsonl`, one row per source;
[`index/README.md`](../package/data/tpu-knowledge-base/index/README.md) defines the
row and how its answer is cached. This is the checklist.

1. **A public page**: fetch the URL and confirm it returns 200, then add a row
   with today's date in `verified`, unique `keywords`, and a `prompt` id from
   `package/data/tpu-knowledge-base/prompts/prompt_table.jsonl`
   (`catalog_test.py` fails on an unknown `prompt` or a keyword another row
   already claims).
2. **Knowledge with no citable page** (a playbook, an observed behaviour): an
   authored page under `package/data/tpu-knowledge-base/pages/` and a `page` row
   naming it. The page says which of its claims are documented and which
   observed. A playbook lists the imports it removes under `target_imports`,
   which `preflight_check` reads.
3. `make test-knowledge-base` (included in `make test`) checks the index,
   keyword resolution, and authored pages without fetching anything;
   `make test-package` checks `target_imports` across playbooks.

The knowledge base at `package/data/knowledgebase/` stays in the repository
but is not packaged, and no agent reads it. `make validate-kb` still checks its
index and log, and a change to it still needs a `log.md` entry.

---

## 6. Adding an evaluation dataset or config

Evaluations live under `eval/` as Harbor tasks. The runner
compiles and stages the package for you; see
[`eval/README.md`](../eval/README.md) for running them.

- **Layout**: `eval/datasets/<dataset>/<task>/` holding
  `task.toml`, `instruction.md`, `environment/Dockerfile`, and `tests/`
  (`test.sh` plus `reward.toml` or expectation files). Configs go in
  `eval/configs/<harness>/<name>.yaml`.
- **Naming**: dataset and task directory names must match `^[a-z0-9-]+$`
  (enforced in CI). Directories starting with `_` or `.`
  are ignored, so `_template` is fine.
- **Validate** before running anything: `./eval/verify.sh <dataset>`
  checks the config YAML and every `task.toml` against their schemas.
- **Iterate on one task without Harbor**: `eval/sandbox.sh` prepares a
  container you drive by hand. A config is required, and it decides the arm:

  ```bash
  ./eval/sandbox.sh -c claude-code/agent-suite
  ./eval/sandbox.sh -c claude-code/agent-suite -t tpu-hello-world/baseline
  ./eval/sandbox.sh --baseline                      # the control arm
  ```

  The container runs as a daemon and the shell is a `docker exec` inside a host
  tmux session, so an install or an agent run outlives the terminal that
  started it. Install with `install_claude` (or `install_agy`, `install_codex`),
  then `run_claude` (or `run_agy`, `run_codex`).

  The task's `task.toml` chooses the image and the config chooses the package
  and the environment. The repository is not mounted and no cluster credentials
  are minted, so it is a development loop rather than a faithful replica of a
  scored run.

- **Control arm**: use a config whose name contains `baseline`; it installs
  nothing, so the baseline does not quietly ship the agents you are measuring.
  [`eval/README.md`](../eval/README.md#evaluation-configs-evalconfigs) shows the pattern.
- **Matched-SHA PR comparisons (Groundrule 6)**: for `Tier 2` agent-behavior
  PRs, run the same agent-suite eval config (not the no-skills `baseline`
  control arm) on the `main` merge-base commit SHA and on the PR head commit
  SHA over the targeted task(s) or relevant subset. Pass `--n-attempts 3`
  (short form `-k 3`) on the CLI via `eval/run.py` rather than editing a
  checked-in YAML config (see
  [`eval/README.md`](../eval/README.md#running-evaluation-tasks-evalrunpy)),
  then compare both runs on the named target metric (see
  [Groundrules](#groundrules)).

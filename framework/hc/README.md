# Hillclimber State Management (`framework/hc/`)

`framework/hc/` implements the protected coordination store, detached Git lineage repository, script sealer, CLI (`{{runtime}} hc ...`), and target-side job runner (`target_runner.py`) for iterative Hillclimber optimization campaigns.

Agent sandboxes deny direct read/write access to `~/.tpu-agent-suite/campaigns/`, so agents interact with campaign state, candidate history, and sealed evaluation protocols strictly through the `runtime.py hc` CLI while editing candidate source code in managed detached worktrees under `<workspace>/worktrees/wt-<N>/`.

---

## Module Overview

| Module | Role |
| :--- | :--- |
| `constants.py` | Domain `StrEnum`s, limits (`MAX_TEXT_LENGTH`, `MAX_SHORT_LENGTH`), and structured `HcError` subclasses (`INVALID_STATE`, `VALIDATION_ERROR`, `NOT_FOUND`, `GIT_ERROR`). |
| `paths.py` | Layout helpers under `~/.tpu-agent-suite/campaigns/`, symlink rejection, and workspace subpath containment checks. |
| `db.py`, `schema.sql`, `queries.sql` | Normalized `STRICT` SQLite schema (`SCHEMA_VERSION = 1`), named `:param` queries, WAL + FK connection setup, and `BEGIN IMMEDIATE` / `SAVEPOINT` transactions. |
| `schemas.py` | Validators for Campaign, Protocol, Hypothesis, and Profile JSON configs (`framework/schemas/hc-*.json`) and canonical `__flags.json` serialization. |
| `telemetry.py` | Post-commit JSONL event buffer (`events.jsonl` and `events_unscoped.jsonl`) with `cmd.rejected` and optional `cmd.called` logging. |
| `git_ops.py` | Detached bare Git repository (`campaigns/<id>/git/`), managed worktree pool (`<workspace>/worktrees/wt-<N>/`) with per-slot index/`worktree_state.json` serialized by `git/.worktrees.lock`, 3-way merges, `refs/candidates/<id>` pinning, and root-relative `patch_sha` computation. |
| `campaign_ops.py` | Campaign lifecycle (`open`, `set-microbenchmark-protocol`, `set-baseline`, `block`, `unblock`, `close`), manifest-driven script sealing, and active-campaign/open-round guards. |
| `round_ops.py` | Round lifecycle (`round open` and `round close` with Git-path hypothesis promotion and `TargetMet` / `Plateau` / `MaxRounds` stopping rules). |
| `hypothesis_ops.py` | Hypothesis registration (`hypothesis add`) and immutable refutation (`hypothesis refute`). |
| `candidate_ops.py` | Candidate working-tree preparation (`candidate prepare`), immutable commit proposal (`candidate propose`), supersession, and abandonment (`candidate abandon`). |
| `review_ops.py` | Qualitative candidate and hypothesis reviews (`review add`) with harness-inferred reviewer identity. |
| `jobs_ops.py`, `sweep_runner.py`, `artifacts_ops.py` | Protected job submission (`microbenchmark submit`, `e2e-benchmark submit`, `accuracy submit`), detached `serving_sweep.py` wrapper orchestration, lazy job settlement (sealing directly into `sealed_jobs/` without shadowing into `runs/`), `job logs`, and read-only `job artifacts`. |
| `metrics.py` | Sealed benchmark and accuracy `summary.json` parsing, environment consistency checks, and trial-scoped raw-replicate measurement pooling. |
| `decisions.py` | Multi-cell weighted geometric mean benchmark verdicts (`Win`, `Viable`, `Neutral`, `Loss`, `Invalid`), per-cell regression guardrails, and accuracy gate evaluation. |
| `candidate_state.py` | On-the-fly strict-precedence `BenchmarkState` (`Promoted` down to `Unbenchmarked`), baseline-independent `AccuracyState` (`Accuracy_In_Flight` / `Accuracy_Passed` / `Accuracy_Failed` / `Accuracy_Unchecked`), and `prior_decisions_count` computation relative to a reference baseline. |
| `status_ops.py` | Campaign summary status (`status`) and shared read-command job settlement / telemetry setup. |
| `search_ops.py` | Dual-mode JSONL search queries (`hypothesis`, `candidate`, `review`, `measurement`, `decision`, `job`) with broad-search prose truncation and strict filter validation. |
| `headroom.py` | On-the-fly roofline headroom computation (`exact`, `subsumed`, `unprofiled`, weighted `e2e_ceiling_pct`) joining `roofline_data.json` against reconciled `--profile` JSON (`hc-profile.json`). |
| `cli.py` | Argument parser (`build_parser`) and top-level CLI dispatch / rejection logging. |
| `target_runner.py` | Standalone stdlib-only runner staged into target TPU job working directories for `serve-vllm`, `serve-sglang`, `eval-vllm`, and `run-microbenchmark`. |

---

## Protected Store Layout

```text
~/.tpu-agent-suite/campaigns/
├── campaign.db                        # Normalized STRICT SQLite coordination store (+ campaign.init.lock on cold start)
├── logs/events_unscoped.jsonl         # Rejections before a campaign ID is resolved
├── <campaign_id>/
│   ├── git/                           # Detached bare Git repo + .worktrees.lock + hc-worktrees/wt-<N>/{index,worktree_state.json}
│   ├── scripts/                       # Immutable scripts sealed from package & workspace
│   │   ├── manifest.json              # SHA-256 digests + host e2e_sweep source paths
│   │   ├── target_runner.py           # Target-side job runner
│   │   ├── serve_vllm.sh              # Canonical engine launcher (vllm or sglang)
│   │   ├── apply_vllm_patch.sh        # Sealed when engine == "vllm"
│   │   ├── eval_recipe.sh             # Sealed when accuracy_gate is non-null
│   │   ├── serving_sweep.py           # Audit copy of host E2E sweep driver
│   │   ├── forward_run.py             # Sealed when microbenchmark_target is .json
│   │   └── microbenchmark_p<pid>/     # Sealed workspace microbenchmark target
│   ├── imported_baseline/             # Sealed copies of baseline summaries imported via `campaign set-baseline`
│   ├── sweeps/                        # Sweep working directories (per-sweep .cleanup.lock)
│   └── logs/events.jsonl              # Campaign-scoped JSONL telemetry
├── sealed_jobs/<job_id>/
│   └── sealed/                        # Write-once job outputs and logs (per-job .seal.lock)
└── runs/<run_id>/active_campaign_id   # Protected run -> campaign pointer (+ .open.lock)
```

---

## Manifest-Driven Script Sealing & Protocols

Shipped benchmark and serving scripts are declared once in `package/package.release.json` under `"hillclimber"` (`e2e_sweep_script`, `e2e_sweep_companions`, `serving_scripts`, `vllm_patch_applier`, `accuracy_scripts`, `microbenchmark_runner`), verified at build time by `compiler.py verify`, bundled into distributions (including `--skills` subset builds), and published in `tpu-agent-suite-build.json`.

- **Main E2E protocol (`hc-protocol.json`):** Specifies `image`, locked `base_server_args` (campaign invariants that candidates cannot override), optional `base_client_args`, `base_eval_args` (extra `lm_eval` flags; may carry `--model_args` in JSON or comma-separated `k=v` form, into which the runner injects locked `model=${SERVED_MODEL_NAME}` and `base_url=${EVAL_BASE_URL}`; `--tasks`, `--limit`, `--model` and `--output_path` are rejected at `campaign open`), and `eval_recipe_args` (`KEY=VALUE` arguments for `eval_recipe.sh`: `EVAL_TASKS`, `EVAL_LIMIT` including `full`, `SERVER_WAIT_TIMEOUT_S`, `LM_EVAL_VERSION`, `EVAL_COORD_PORT`; `SERVED_MODEL_NAME` and `SERVER_PORT` are derived and locked). It carries no script paths: `campaign open` resolves only the scripts needed for `(campaign.engine, protocol.accuracy_gate)` from `tpu-agent-suite-build.json`, seals them under canonical filenames in `campaigns/<id>/scripts/`, and records `e2e_sweep_script` + companion host paths and SHA-256 digests in `manifest.json` so `serving_sweep.py` can run in place on the host after digest verification. If `accuracy_gate` is non-null for an engine with no `accuracy_scripts` entry (e.g. `sglang`), `campaign open` fails fast.
- **Microbenchmark protocol:** Requires `execution_spec.microbenchmark_target` naming either a `<plan>.steps.json` file (which also seals `forward_run.py`) or a standalone single-file `.py` script inside `<workspace>/` (outside `<workspace>/worktrees/`). Mutable via `campaign set-microbenchmark-protocol` only until the first `Microbenchmark` job is dispatched.

---

## State Transitions & Key Invariants

- **Campaigns (`CampaignState`):**
  - Open in `Unanchored` with `initial_version` imported read-only from `--code-dir` via a transient staging copy into `campaigns/<id>/git/`. `initial_version` holds only `vllm_torchtpu/` (re-rooted from `<prefix>/vllm_torchtpu/` in `--code-dir`) plus canonical `__flags.json` (seeded via `--initial-flags <path>`, else the source root's file, else `{}`), so candidate patches apply with `apply_vllm_patch.sh` as-is and no edit can land outside the plugin; a tree with no `vllm_torchtpu/` is imported unchanged (`.git` stripped). No editable worktree is created until `candidate prepare`.
  - Transition to `Active` once baseline measurements anchor `champion` and `entry_baseline` (from live settled jobs or verified summaries imported via `campaign set-baseline --summary ... --accuracy-score ...`).
  - `campaign block <reason>` transitions `Unanchored` or `Active` -> `Blocked`; `campaign unblock` restores `Active` (if `entry_baseline` is set) or `Unanchored`.
  - `campaign close [--abort]` transitions to terminal `Closed` (`Manual` or `Aborted`) and flushes `campaign.closed` first, then cancels remaining `Dispatched` jobs.
- **Rounds (`RoundState`):**
  - Require an `Active` campaign with a `champion`, and enforce at most one `Open` round per campaign (`Open` -> `Progressed` | `Barren`). Closing a round flushes `round.closed` and cancels any remaining `Dispatched` jobs belonging to the closing round (or all remaining campaign jobs if a stopping rule closes the campaign).
- **Hypotheses (`HypothesisState`):**
  - Created as `Open` in the current `Open` round (`lever_kind`, `target_scope`, and matching `canonical_ops` or `redundant_relayout` child rows).
  - `hypothesis refute <id> <reason>` transitions `Open` -> `Refuted`; `refutation_reason` is write-once and `Promoted` hypotheses cannot be refuted.
- **Candidates & Lineage:**
  - `candidate prepare <p1> [<p2>] [--worktree <id>] [--discard]` acquires a fresh `<workspace>/worktrees/wt-<N>/` slot (or reuses a clean `available=true` slot), marks `available=false`, and populates it from 1 or 2 distinct parent candidates (at least one descending from or equal to `champion`). `--discard` requires `--worktree <id>` to explicitly reclaim an abandoned or dirty slot.
  - `candidate propose --worktree <id> [--keep]` requires an `Open` round and a checked-out (`available=false`) worktree, verifies at least one staged parent descends from the round's `current_champion`, verifies linked `--hypotheses` are `Open`, stages outside `BEGIN IMMEDIATE` (under `git/.worktrees.lock`), re-validates DB preconditions and pins `refs/candidates/<id>` inside `BEGIN IMMEDIATE`, and after `COMMIT` sets `available=true` (or retains `available=false` with `--keep`).
  - `Abandoned` (`abandoned_reason IS NOT NULL`) and `Superseded` (`superseded_by IS NOT NULL`) are mutually exclusive; `initial_version` and `Promoted` candidates (ancestors of `champion`) can neither be abandoned nor superseded.
  - Candidate states are never stored in SQLite; `candidate_state.py` derives an orthogonal `(benchmark_state, accuracy_state)` pair on the fly:
    - `BenchmarkState` (relative to reference baseline `B`, `current_baseline` or `--baseline-measurement`, in strict precedence order): `Promoted` -> `Superseded` -> `Abandoned` -> `E2E_In_Flight` (E2E jobs only) -> `E2E_Win` / `E2E_Viable` / `E2E_Regressed` (`Neutral`, `Loss`, or `Invalid`) -> `Microbenchmark_In_Flight` -> `Microbench_Passed` / `Microbench_Regressed` (`Neutral`, `Loss`, or `Invalid`) -> `Unbenchmarked`.
    - `AccuracyState` (baseline-independent, evaluated against the immutable `initial_version`-anchored `protocol.accuracy_gate`): `Accuracy_In_Flight` -> `Accuracy_Failed` / `Accuracy_Passed` (each non-initial candidate gets at most one scored `Succeeded` accuracy evaluation) -> `Accuracy_Unchecked` (including infra-crashed `Failed` jobs with `passed_accuracy = Null`, and `Unanchored` relative-gate `initial_version` accuracy jobs that have `Succeeded` before `campaign set-baseline` anchors `relative_to` and backfills `passed_accuracy = 1`).
- **Measurements & Decisions (`DecisionVerdict`):**
  - Benchmark jobs emit canonical `summary.json` (`{"status": "ok", "cells": [{..., "replicates": [...]}], "environment": {...}}` from `serving_benchmark.py` / `serving_sweep.py` via `$PROFILE_DIR/server_env.json` or normalized by `target_runner.py` `run-microbenchmark`), and accuracy jobs emit `{"status": "ok", "scores": {<metric>: <float>}}` via `target_runner.py`.
  - `Measurements` are stateless snapshots pooling raw per-replicate samples across all verified `Succeeded` jobs for `(trial, subject, protocol)` with identical 10-field `environment` metadata.
  - `Decisions` evaluate `min_replicates` and `max_cell_regression_percentage` across every protocol cell (`Invalid` on violation), then classify the weighted geometric mean speedup delta `(prod_i (r_i ** w_i) - 1) * 100` against inclusive `[-noise_floor_percentage, +noise_floor_percentage]` (`Neutral`), `-noise_floor_percentage` (`Loss`), and `min_win_percentage` (`Win` vs. `Viable`).
- **Telemetry:**
  - Queued in `TelemetryBuffer` and flushed strictly after SQLite `COMMIT`, attaching an optional `actor` field when `HC_REVIEWER`, `TPU_AGENT_SUITE_AGENT`, or `AGENT_NAME` is set. Failed CLI invocations emit `cmd.rejected` with `[error_code]` and exit code (`2` for `INVALID_ARGS`, `1` for domain errors).

---

## CLI Subcommands

Invoked as `{{runtime}} hc [--workspace PATH] [--run-id ID] [--package TAG] <domain> <action> ...`:

Every `{{runtime}} hc` call in compiled prompts automatically receives `--package {{package_tag}}` unless `--package` is already present, so prompt authors do not need to pass it by hand.

| Command | Description |
| :--- | :--- |
| `campaign open <campaign.json> <protocol.json> --code-dir <dir> [--initial-flags <flags.json>] [--microbenchmark-protocol <micro.json>]` | Open a new `Unanchored` campaign, seal scripts, and initialize `git/` from `--code-dir` without mutating local checkouts. |
| `campaign set-microbenchmark-protocol <micro.json>` | Set or replace the microbenchmark protocol before any `Microbenchmark` job runs. |
| `campaign get-protocol [--microbenchmark]` | Return the sealed main E2E (or `--microbenchmark`) protocol in `hc-protocol.json` schema shape. |
| `campaign set-baseline <candidate_id> [--summary <summary.json>] [--accuracy-score <float> \| --accuracy-summary <summary.json>]` | Verify settled (or imported) `initial_version` E2E + Accuracy runs, anchor `entry_baseline` / `current_baseline` (and relative `accuracy_gate.relative_to`), and activate the campaign. |
| `campaign block <reason>` / `campaign unblock` | Pause a campaign pending human intervention, or resume a `Blocked` campaign. |
| `campaign close [--abort]` | Cancel `Dispatched` jobs and close the active campaign (`Manual` or `Aborted`). |
| `status` | Return active campaign summary (open round, champion, stopping-rule progress, open hypotheses, and active protocol). |
| `round open` | Open the next sequential round in an `Active` campaign. |
| `round close [<candidate_id>]` | Close the open round (`Progressed` on verified E2E `Win` + passed accuracy gate, promoting hypotheses on the Git path; `Barren` otherwise), cancel any remaining `Dispatched` jobs of the closing round, and evaluate stopping rules (`TargetMet`, `Plateau`, `MaxRounds`). |
| `hypothesis add <hypothesis.json>` / `hypothesis refute <id> <reason>` | Register an `Open` hypothesis in the current round, or mark it `Refuted`. |
| `hypothesis search [--id <id>] [--round-created <id>] [--lever-kind <k>] [--target-scope <s>] [--target-canonical-op <lk:op>] [--target-relayout-edge <p->c>] [--state <s>] [--roofline <roofline_data.json>] [--profile <profile.json>]` | Dual-mode JSONL search over hypotheses with attached reviews and optional on-the-fly roofline headroom. |
| `candidate prepare <p1> [<p2>] [--worktree <id>] [--discard]` | Acquire (or reuse) and populate `<workspace>/worktrees/wt-<N>/` from 1–2 parent candidates (`available=false`). |
| `candidate propose --worktree <id> [--keep] [--hypotheses <id> ...] [--supersedes <id>] --innovation <text> --short-innovation <text>` | Commit `<workspace>/worktrees/<id>/` as an immutable candidate, pin `refs/candidates/<id>`, and release (`available=true` unless `--keep`). |
| `candidate abandon <id> <reason>` | Mark a non-`Promoted`, non-`Superseded` candidate as `Abandoned`. |
| `candidate search [--id <id>] [--round-created <id>] [--benchmark-state <s>] [--accuracy-state <s>] [--baseline-measurement <id>] [--diff-base <initial\|champion>]` | Dual-mode JSONL search over candidates with derived `benchmark_state`, `accuracy_state`, `prior_decisions_count`, and specific-query `flags`, `code_diff`, and `flags_diff`. |
| `review add (--candidate <id> \| --hypothesis <id>) --approval <Pass\|ConditionalPass\|Fail> --comments <text> [--short-comments <text>] [--conditions <text>]` | Record a qualitative review (`--conditions` required iff `ConditionalPass`). |
| `review search [--id <id>] [--candidate <id> \| --hypothesis <id>]` | Dual-mode JSONL search over candidate and hypothesis reviews. |
| `measurement search [--id <id>] [--candidate <id>] [--trial <str>]` | JSONL search over recorded benchmark measurements, environment metadata, artifacts, jobs, and per-cell metrics. |
| `decision search [--id <id>] [--candidate <id>] [--round <id>]` | JSONL search over benchmark comparison decisions and verdicts. |
| `microbenchmark submit --candidate <id> [--trial <str>] [--baseline-candidate <id> \| --baseline-measurement <id>]` | Dispatch a single-job microbenchmark under `microbenchmark_protocol` into `campaigns/sealed_jobs/`. |
| `e2e-benchmark submit --candidate <id> [--trial <str>] [--out-dir <dir>]` | Spawn a detached `serving_sweep.py` E2E sweep under `protocol` with live mirror status in `<workspace>/`. |
| `accuracy submit --candidate <id>` | Dispatch a protected accuracy evaluation (`Unanchored` `initial_version`, or any non-`Abandoned`, non-`Superseded` campaign candidate during an `Active` open round without an already-`Dispatched` or already-scored accuracy evaluation; retries remain allowed after infra `Failed`/`Cancelled`/`Unknown` jobs where `passed_accuracy = Null`, and runs may execute before or in parallel with `e2e-benchmark submit`). |
| `job logs <job_id>` | Fetch logs for a tracked `Jobs` row, `sweep_*` wrapper, or sweep-spawned child serving job. |
| `job artifacts <job_id> [--file <relpath> \| --export <dir>] [--max-bytes <N>]` | List, stream bounded text/JSON files, or export copies of sealed job or sweep artifacts (`summary.json`, `eval_out.tar.gz`, `server.log`, `wmb_out.tgz`, sweep `bench/` files) without shadowing into `runs/`. |
| `job search [--id <id>] [--candidate <id>] [--trial <str>] [--kind <k>] [--status <s>]` | JSONL search over tracked benchmark and accuracy jobs. |

---

## Target Job Runner (`target_runner.py`)

Target TPU serving and accuracy jobs run `target_runner.py` inside the staged job working directory alongside canonical sealed launchers (`serve_vllm.sh`, `serve_sglang.sh`, `eval_recipe.sh`):

- **`__hc_context.json` (required, campaign-fixed):** Supplies `target_model` / `weights_path`, `engine`, locked `base_server_args`, `base_eval_args`, `eval_recipe_args`, `accuracy_metric`, and optional `server_port`. Without `--model_args` in `base_eval_args` the runner emits `model=${SERVED_MODEL_NAME},base_url=${EVAL_BASE_URL},num_concurrent=16`; an explicit `--model_args ""` emits only the locked keys. Inside `--model_args` values, `${SERVED_MODEL_NAME}` and `${EVAL_BASE_URL}` are left for the recipe to expand (e.g. `tokenizer=${SERVED_MODEL_NAME}`); every other `$`, backtick and quote is escaped.
- **`__flags.json` (optional, candidate-authored):** Supplies candidate `env` variables (applied to the server process only, never to `eval_recipe.sh` / `lm_eval`) and extra tunable `server_args`. Reserved model/accuracy keys (`model`, `target_model`, `base_eval_args`, `eval_recipe_args`, etc.), hard-blocked `server_args` flags (`--model`, `--model-path`, `--served-model-name`, `--load-format`, `--revision`, `--code-revision`, `--tokenizer*`), and any flag colliding with locked `base_server_args` are rejected.
- **`candidate.patch` (optional, non-empty):** Listed in `vllm_patches.txt` for `serve_vllm.sh` (`apply_vllm_patch.sh`) on `serve-vllm`, or applied idempotently via `git apply -p1` against installed `sglang` on `serve-sglang`. Empty/whitespace patches are skipped.
- **Modes:** `serve-vllm` and `serve-sglang` `exec` the staged bash launcher in place; `eval-vllm` invokes `eval_recipe.sh` (which starts the server through `target_runner.py serve-vllm` and runs `lm_eval` with locked `model=${SERVED_MODEL_NAME}` and `base_url=${EVAL_BASE_URL}` in `kv` or `json` format and default `--seed 42,42,None,42` unless `base_eval_args` sets `--seed`) and reduces `eval_out/**/results_*.json` into `summary.json`.

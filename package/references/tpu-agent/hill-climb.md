---
description: The hill-climb on one served job whose engine both benches list (today vllm), run by tpu-agent under runtime.py hc state management. Extract the pinned image's plugin source, open and anchor an hc campaign, run rounds of triage, sharding, reviews, code/kernel candidates and microbenchmarks, and promote verified stacks through sealed hc E2E benchmarks, accuracy gates and round-close stopping rules.
# The serving lane gates its arms with arm_preflight and judges them with
# arm_verdict, which import serving_analysis gates and limits.
scripts:
- scripts/common/oom_signatures.py
- scripts/common/plugin_source.py
- scripts/common/tpu_slots.py
- scripts/common/vllm_patches/apply_vllm_patch.sh
- scripts/close-gaps/arm_preflight/__init__.py
- scripts/close-gaps/arm_preflight/cli.py
- scripts/close-gaps/arm_preflight/extensions/__init__.py
- scripts/close-gaps/arm_preflight/code_gap.py
- scripts/close-gaps/arm_preflight/code_limits.py
- scripts/close-gaps/arm_preflight/kv_replay.py
- scripts/close-gaps/arm_preflight/legs.py
- scripts/close-gaps/arm_preflight/model_plugins.py
- scripts/close-gaps/arm_preflight/ports.py
- scripts/close-gaps/arm_preflight/predictor.py
- scripts/close-gaps/arm_preflight/preflight.py
- scripts/close-gaps/arm_preflight/switch_scan.py
- scripts/close-gaps/arm_preflight/trace_roofline.py
- scripts/close-gaps/arm_verdict/__init__.py
- scripts/close-gaps/arm_verdict/cli.py
- scripts/close-gaps/arm_verdict/extensions/__init__.py
- scripts/close-gaps/arm_verdict/early_verdict.py
- scripts/close-gaps/arm_verdict/ledger.py
- scripts/close-gaps/arm_verdict/lessons.py
- scripts/close-gaps/arm_verdict/metrics.py
- scripts/close-gaps/arm_verdict/microbench.py
- scripts/close-gaps/arm_verdict/run_history.py
- scripts/close-gaps/arm_verdict/stall.py
- scripts/close-gaps/arm_verdict/verify.py
- scripts/tpu-sharding/deployment.py
- scripts/tpu-sharding/hc_candidate_adapter.py
- scripts/tpu-sharding/serving_analysis/__init__.py
- scripts/tpu-sharding/serving_analysis/gates.py
- scripts/tpu-sharding/serving_analysis/limits.py
- scripts/tpu-sharding/stack_recipe.py
- scripts/accuracy-check/accuracy_gate.py
references:
- references/common/accuracy-protocol.md
delegates:
- tpu-forward-bench
- tpu-performance-optimization
- tpu-serving-bench
- tpu-diagnostics
- tpu-roofline
- tpu-pallas
- tpu-code-arm
- tpu-critical-review
- tpu-sharding
---

# Hill-climb

One served job in, one end-to-end-verified stack of wins out. Follow this when the user asks to
close the gaps on a job, once query understanding has confirmed the plan. From then on it is an
autonomous loop: it never asks the user and stops only when `hc round close` triggers a stopping
rule (`TargetMet`, `Plateau`, `MaxRounds`), a bounded session budget binds (`hc campaign close`),
or an external blocker requires human intervention (`hc campaign block`).

```
start            extract --code-dir → hc campaign open → hc campaign set-baseline
round            hc round open
  0. baseline    tpu-forward-bench: champion twice on the pinned image (profile: true)
  1. triage      tpu-performance-optimization (use_hc: true): floors, hc-profile.json, hc hypothesis add
  1b. serving    tpu-sharding: up to 3 serving and layout candidates from served traces + triage flag-env hypotheses
  2. worklist    hc hypothesis search --state Open --roofline ... --profile ... (+ advisory sol_gaps cross-check)
  3. review      tpu-critical-review (hc_target: hypothesis_id), one call per target, before TPU spend
  4. each row    4.6 serving (hc_candidate_adapter + hc e2e-benchmark/accuracy submit or tpu-serving-bench); 4.1–4.5 code/kernel/env (hc candidate prepare/propose + A/B)
  5. combine     tpu-forward-bench (or hc microbenchmark submit): combined stack vs champion → projected served gain
  6. E2E         hc e2e-benchmark submit: sealed end-of-round E2E sweep → hc decision search (Win)
  7. accuracy    hc accuracy submit (parallel with Step 6 when free slots exist): sealed accuracy gate → tpu-critical-review → hc round close <cid>
  8. next/stop   hc round close stopping rules (TargetMet / Plateau / MaxRounds) → next round or FINAL.md
```

**Single source of truth (`runtime.py hc`).** `campaign.db`, its detached bare Git repository
(`campaigns/<campaign_id>/git/`) with managed checkout worktrees (`<workspace>/worktrees/wt-<N>/`),
sealed evaluation scripts, and `events.jsonl` are the sole authoritative state for campaigns,
protocols, rounds, hypotheses, candidates (code + `__flags.json`), measurements, decisions, and
reviews. There is **no** markdown `ledger.md`, no `e2e_gap_closure.{json,md}`, and no
`tpu-code-stack` delegation. Keep lightweight scratch artifacts (saved delegation requests/results,
`hc-campaign.json`, `hc-protocol.json`, per-gap notes, `COMBINED.md`, `FINAL.md`) under
`<work>` = `{{runs}}/<run_id>/artifacts/hill-climb/<job-id>/`.

You run the `{{runtime}} hc` CLI and helper scripts below; everything else goes to a subagent.
Every mid-round microbenchmark goes to {{agent:tpu-forward-bench}}, every ad-hoc server or
unsealed subset serving benchmark to {{agent:tpu-serving-bench}}, gap ranking and hypothesis registration
to {{agent:tpu-performance-optimization}}, every serving-configuration and layout proposal (env,
vLLM flags, TP / DP / EP / DCP / PCP) to {{agent:tpu-sharding}}, all XProf to
{{agent:tpu-diagnostics}}, every later floor to {{agent:tpu-roofline}}, every Pallas/Mosaic kernel
to {{agent:tpu-pallas}}, every other `vllm_torchtpu/` code change to {{agent:tpu-code-arm}}, and
every adversarial review to {{agent:tpu-critical-review}}. Authoritative sealed E2E benchmarks
(Step 6, and Step 4.6 when its target points match the protocol grid) and sealed accuracy gates
(Step 7, and Step 4.6 precision/decoding bundle gates) run directly via
`{{runtime}} hc e2e-benchmark submit` and `{{runtime}} hc accuracy submit`.

## Start

Check these before round 1, in order; each failure stops `blocked` with the reason, before any job.

0. **The source is a finished job id**, or the server job of a baseline this session onboarded:
   its tpu-serving-bench baseline arm's server (`server_job_ids`, first entry) is the job id, its
   `summary_json` the entry baseline and `bench_request` the workload, and onboarding's
   `output_files` (`deployments_json`, `launch_recipe`) the baseline recipe. `tpu-forward-bench`
   derives its plan from the job, so a local onboarding directory with no job id stops
   `blocked: the hill-climb needs a finished job id to start from`.
1. **The engine is explicit.** Read it from the source, never assume it: `deployments.json`
   `engine`, a `bench_request`'s `--engine`, the inventory's `engine`, else the recipe's server
   command (`vllm serve` is `vllm`). Pass it in `hc-campaign.json` and on every
   `tpu-forward-bench` and `tpu-serving-bench` request. None found, or an engine the benches do
   not list (today both list only `vllm`), stops
   `blocked: engine <x> is not supported by the hill-climb's benches`.
2. **The backend has `isolated_container_jobs: true`.** Each job is a fresh container from the
   pinned image, so a patch in one arm never reaches the next. Read the active profile's `backend`
   and `backend_capabilities[backend]` from `config show`:

   ```bash
   {{runtime}} config --package {{package_tag}} show --json
   ```

   Require `backend_capabilities[<active backend>].isolated_container_jobs` to be `true`; otherwise
   stop `blocked` naming the backend and missing capability.
3. **Check for an existing campaign (`Resume`).** Run `{{runtime}} hc status --run-id <run_id>`.
   If a campaign already exists for this `run_id` (`Unanchored`, `Active`, `Blocked`, or `Closed`),
   go to **Resume** instead of opening a second campaign.
4. **A served baseline that holds its profile's only slot.** Run this before checks 5–6 (code
   extraction, baseline jobs, or `tpu-forward-bench` adapter validation), since those can claim a
   TPU slot. When the source is
   a baseline this session onboarded and its `serve` is still up, read the session's slots:

   ```bash
   python3 {{script:common/tpu_slots.py}} show --run-id <run_id>
   ```

   When **that serve's profile** has fewer than 2 slots (so the running server holds the only slot
   on its hardware), take round 1's serving capture on that running server now (`tpu-diagnostics`
   attaches without claiming a TPU slot): compute step 1b's target points (item 1) and run its
   round-1 capture (item 3). When `tpu-diagnostics` returns `reported` with `traces`, save
   `<work>/serving/capture-r1.result.json` with its capture key. Whatever it returns (`reported`,
   `failed`, `needs_input`, or `invalid_input`), **always stop the server**
   (`tpu-serving-bench` `action: stop` with the `servers` the serve returned) before check 5 so
   the profile's slot is free. When that profile has `>= 2` slots, leave the server up for step 1b.
5. **Materialize `--code-dir`, open the `hc` campaign, and anchor the baseline.**
   - **Extract `--code-dir`** (when the user did not provide an existing local plugin checkout):
     Probe the pinned image under a claimed slot using `plugin_source.py probe` and materialize
     `<work>/base_code` with `plugin_source.py base` (always release the slot once the job finishes
     or is cancelled; `hc campaign open --code-dir` skips `.git` and re-roots `vllm_torchtpu/`
     automatically):

     ```bash
     python3 {{script:common/tpu_slots.py}} claim \
       --holder hill-climb:probe --profile <profile> \
       --runtime "{{runtime}}" --package {{package_tag}} --run-id <run_id>
     {{runtime}} compute --package {{package_tag}} submit --profile <profile> \
       --image <pinned_image_digest> --recipe {{script:common/plugin_source.py}} \
       --output plugin.bundle --output plugin.json --name hc-extract-plugin \
       --json -- probe --output plugin.bundle
     python3 {{script:common/tpu_slots.py}} set-job --resource <resource> \
       --holder hill-climb:probe --job-id <job_id> --run-id <run_id>
     # Repeat `job wait` if it exits 3 (still running):
     {{runtime}} compute --package {{package_tag}} job wait --job-id <job_id> --until done
     python3 {{script:common/tpu_slots.py}} release --resource <resource> \
       --holder hill-climb:probe --run-id <run_id>
     {{runtime}} compute --package {{package_tag}} job artifacts \
       --job-id <job_id> --out-dir <work>/probe_artifacts
     python3 {{script:common/plugin_source.py}} base \
       <work>/base_code <work>/probe_artifacts --image <pinned_image_digest>
     ```
   - **Write `<work>/hc-campaign.json`, `<work>/hc-protocol.json`, and optional `<work>/initial_flags.json`:**
     - `hc-campaign.json`: `{"name", "target_model", "engine", "accelerator", "owner"}` (pinned to
       the source model, engine, and TPU accelerator).
     - `hc-protocol.json`: `workload_kind: "inference"`, `compute_profile`, `primary_metric`
       (e.g. `"output_tokens_per_s"`), `primary_metric_unit`, `primary_metric_direction`,
       `primary_metric_statistic`, `measurement_cells` (inference cells with `topology`, `prefill`,
       `decode`, `concurrency`, `weight`; weights `> 0` summing to `1.0`), `min_replicates`,
       `min_win_percentage`, `max_cell_regression_percentage`, `noise_floor_percentage`
       (`<= min_win_percentage`), `max_rounds`, `max_barren_rounds`, `target_improvement_percent`,
       `accuracy_gate` (`metric` in `<task>/<metric>[,<filter>]` format with no whitespace — e.g.
       `"mmlu_pro/exact_match,custom-extract"`, never bare `"mmlu_pro"` — plus `comparator`,
       `is_relative`, and `threshold` in native metric units: for `is_relative: true` with `gte`,
       `hc` checks `score - relative_to >= threshold`, e.g. `threshold: -0.015` for a 1.5pp max
       drop on `[0, 1]` `mmlu_pro`, leaving `relative_to` omitted/`null` at `campaign open` so
       `campaign set-baseline` anchors it), and `execution_spec`:
       - `image`: the pinned image digest (`@sha256:...`, from `profile_hardware` /
         `compute.params.image` or `docker_image`).
       - `base_server_args`: strictly **locked** campaign-invariant server flags that candidates
         cannot change or drop (e.g., `--max-model-len` when fixed, `--trust-remote-code`,
         `--no-enable-prefix-caching` when required, or `--quantization` only when fixed by the
         checkpoint/user — never lock tunable `--gpu-memory-utilization`, `--kv-cache-dtype`, or
         explorable `--quantization`; `target_runner.py` already handles the model path,
         `--served-model-name`, and `--port`).
       - `base_client_args`: extra `serving_benchmark.py` flags **appended after** `hc`'s
         auto-synthesized `--engine <engine> --model <target_model> --isl-osl <shapes> --concurrency <concs> --replicates <min_replicates>`
         (derived from `measurement_cells` + `min_replicates`) — put only extra workload flags here
         (e.g. `"--prompts-per-concurrency 4 --seed 42 --trust-remote-code"`, or `null` when
         defaults suffice; `--workload random` and ignoring EOS are already defaults) without
         duplicating `--isl-osl`, `--concurrency`, `--replicates`, `--base-url`, `--output-dir`,
         or `--resume-cells`. Leave out `--max-concurrency-limit`: an onboarding baseline's slot
         cap belongs to that config, not to wider-slot candidates; `hc` drops one below a
         protocol load, which would otherwise leave the sweep nothing to run.
       - `base_eval_args` / `eval_recipe_args`: `eval_recipe_args` accepts space-separated
         `KEY=VALUE` overrides (`EVAL_TASKS`, `EVAL_LIMIT` as `full` or positive int,
         `SERVER_WAIT_TIMEOUT_S`, `LM_EVAL_VERSION`, `EVAL_COORD_PORT`; `SERVED_MODEL_NAME` and
         `SERVER_PORT` are derived automatically). `base_eval_args` holds extra `lm_eval` flags
         parsed via `shlex.split` (single-quote JSON inside the string, or use `k=v` form
         `--model_args num_concurrent=16`; forbids `--tasks`/`-t`, `--limit`/`-L`, `--model`,
         `--output_path`/`-o`, and `model=`/`base_url=` in `--model_args`). When the chat template
         thinks unless told not to (`enable_thinking`, for some `thinking`), set that switch here
         as in the example: every accuracy job stops without it, and the protocol is sealed once
         the campaign is open. Leave it out for a model served with the Mistral tokenizer.

       Example inference `hc-protocol.json`:

       ```json
       {
         "workload_kind": "inference",
         "compute_profile": "<compute_profile>",
         "primary_metric": "output_tokens_per_s",
         "primary_metric_unit": "tok/s",
         "primary_metric_direction": "maximum",
         "primary_metric_statistic": "mean",
         "measurement_cells": [
           {"topology": "2x2x1", "prefill": 8192, "decode": 1024, "concurrency": 64, "weight": 0.5},
           {"topology": "2x2x1", "prefill": 8192, "decode": 1024, "concurrency": 128, "weight": 0.5}
         ],
         "min_replicates": 1,
         "min_win_percentage": 2.0,
         "max_cell_regression_percentage": 2.0,
         "noise_floor_percentage": 0.5,
         "max_rounds": 6,
         "max_barren_rounds": 2,
         "target_improvement_percent": null,
         "accuracy_gate": {
           "metric": "mmlu_pro/exact_match,custom-extract",
           "comparator": "gte",
           "threshold": -0.015,
           "is_relative": true
         },
         "execution_spec": {
           "image": "<registry>/<repo>@sha256:<digest>",
           "base_server_args": "--max-model-len 9216 --no-enable-prefix-caching --trust-remote-code",
           "base_client_args": "--prompts-per-concurrency 4 --seed 42 --trust-remote-code",
           "base_eval_args": "--gen_kwargs '{\"chat_template_kwargs\": {\"enable_thinking\": false}}'",
           "eval_recipe_args": "EVAL_TASKS=mmlu_pro EVAL_LIMIT=100"
         }
       }
       ```

     - `initial_flags.json` (optional): tunable baseline `{"server_args": [...], "env": {...}}`
       (e.g., initial `--tensor-parallel-size`, `--data-parallel-size`, `--max-num-seqs`,
       `--enable-expert-parallel`, `--gpu-memory-utilization`, `--kv-cache-dtype`, tunable
       `--quantization`, env vars) — kept strictly disjoint from locked `base_server_args` so
       candidates and Step 4.6's FP8/OOM retries can modify them freely in `__flags.json`.
   - **Open the campaign** (`Unanchored`; imports `--code-dir` read-only into `initial_version`,
     `<init_cid>`, returned in `hc campaign open`'s JSON output — or via `hc candidate search` on
     resume while `Unanchored` — without creating a worktree):

     ```bash
     {{runtime}} hc campaign open --run-id <run_id> \
       <work>/hc-campaign.json <work>/hc-protocol.json \
       --code-dir <code_dir> [--initial-flags <work>/initial_flags.json]
     ```

   - **Anchor the baseline (`hc campaign set-baseline`):**
     - If the source already has a verified baseline E2E `summary.json` matching the protocol cells
       and/or a recorded baseline accuracy score or `summary.json`, anchor directly using
       `<init_cid>` (`initial_version` from `hc campaign open`, or the sole candidate returned by
       `hc candidate search` when resuming `Unanchored`):

       ```bash
       {{runtime}} hc campaign set-baseline --run-id <run_id> <init_cid> \
         [--summary <source_summary.json>] \
         [--accuracy-score <float> | --accuracy-summary <acc_summary.json>]
       ```

     - For whichever baseline measurement is not yet available, run sealed baseline jobs on
       `<init_cid>` (omitting `--out-dir` so `hc e2e-benchmark submit` writes its live mirror under
       `<workspace>/sweeps/<sweep_id>/`; any explicit `--out-dir` must live inside `<workspace>/`
       outside `worktrees/`). Because `hc accuracy submit` runs directly via `compute submit`
       without booking `tpu_slots.py` itself, claim a slot (`--holder hill-climb:accuracy-c<init_cid>`)
       before `hc accuracy submit`, bind its `job_id` with `set-job`, and `release` it once settled
       (if `slots >= 2`, claiming the accuracy slot *before* `hc e2e-benchmark submit` lets
       `serving_sweep.py` share the remaining slots cleanly without overbooking; on a single-slot
       pool, wait for E2E to settle before claiming the slot for accuracy):

       ```bash
       # On slots >= 2, optionally book the accuracy slot before E2E so both run in parallel:
       python3 {{script:common/tpu_slots.py}} claim \
         --holder hill-climb:accuracy-c<init_cid> --profile <profile> \
         --runtime "{{runtime}}" --package {{package_tag}} --run-id <run_id> --wait 0
       {{runtime}} hc accuracy submit --run-id <run_id> --candidate <init_cid>
       python3 {{script:common/tpu_slots.py}} set-job --resource <resource> \
         --holder hill-climb:accuracy-c<init_cid> --job-id <acc_job_id> --run-id <run_id>
       {{runtime}} hc e2e-benchmark submit --run-id <run_id> --candidate <init_cid> --trial baseline
       ```

       Wait until both settle (`{{runtime}} hc job search --run-id <run_id> --candidate <init_cid>`),
       release the `hill-climb:accuracy-c<init_cid>` slot, then run
       `{{runtime}} hc campaign set-baseline --run-id <run_id> <init_cid>` so `campaign_state`
       becomes `"Active"` with `champion = <init_cid>`.
6. **Check microbenchmark adapter (`tpu-forward-bench`):**
   - Validate the model's microbenchmark adapter during Step 0 (`tpu-forward-bench` selects
     model-specific, else generic, else writes one per 'When no adapter fits'). Only an unreviewed
     adapter that fails validation stops a standalone climb (`hc campaign block "<reason>"`).
   - In an onboard-and-optimize session where `tpu-forward-bench` returns `blocked` here, stay
     inside the same `hc` campaign (`campaign.db`, `hc round open`/`close`, `hc hypothesis add`,
     `hc candidate prepare`/`propose`) and run in **serving-bench fallback mode**:
     - Skip microbenchmark-only Steps 0, 1, 4.1, and 5.
     - Reuse the anchored baseline `summary.json` and `tpu-diagnostics` traces / `sol_gaps`
       (if `sol_gaps` is not yet present, analyze the saved traces with `sol_context` — no live
       baseline server needed) and register actionable `>= 2%` E2E gaps via `hc hypothesis add`.
     - Run each Step 4.4 A/B (`stack_cid` vs. candidate) via {{agent:tpu-serving-bench}}
       (`candidate_id` arms) before Steps 6–7, using the next round's Step 1b served capture on the
       new champion to refresh `sol_gaps`.
     - Serving-flag and precision arms never substitute for code/kernel gaps: once winning serving
       flags settle, attack open `kernel` / `code` hypotheses via `tpu-pallas` / `tpu-code-arm`
       before Steps 6–7.

## The loop

```
while hc status shows campaign_state == "Active":
    hc round open (if no open round)
    run steps 0 -> 1 -> 1b -> 2 -> 3 -> 4 -> 5 -> 6 -> 7
    hc round close [<winning_candidate_id>]
    if campaign_state == "Closed" (TargetMet / Plateau / MaxRounds): break
```

- **State lives in `runtime.py hc`.** Never trust compacted memory. At any step or after
  compaction, orient from `{{runtime}} hc status --run-id <run_id>` plus
  `hc {hypothesis,candidate,measurement,decision,job,review} search --run-id <run_id>`.
- **Working incumbent (`stack_cid`).** At the start of each round, initialize `stack_cid` to
  `champion` from `hc status`. Every winning serving, code, kernel, or flag change in Step 4
  advances `stack_cid` to a new immutable `candidate_id` (via `hc candidate prepare` + `propose`).
  `champion` itself only advances when `hc round close <stack_cid>` verifies the sealed E2E `Win`
  and passed accuracy gate.
- **Worktree lifecycle (`--worktree <wt> --discard`).** `hc candidate propose` (without `--keep`,
  including calls inside `tpu-pallas` and `tpu-code-arm`) immediately releases `<wt>` back to the
  free pool (`available=true`). Whenever a prepared `<wt>` is not proposed (read-only triage
  inspection, a rejected `apply-candidate`, a merge conflict, or a writer exit before `propose`),
  it remains checked out (`available=false`): keep `<wt>` and pass `--worktree <wt> --discard` on
  your **next** `hc candidate prepare` to reset and reuse it rather than allocating a new slot.
- **Microbenchmarks.** Each mid-round microbenchmark is one `forward-bench-request` with
  `candidate_id` arms; save requests and results under `<work>/bench/<label>.{request,result}.json`.
  `replay` is a complete request to rerun or vary by changing only `label` and `arms`. An arm with
  verdict `base_mismatch` (applier exit 4) is not a loss: its base does not match the pinned image;
  fix and re-send. `failed` on a baseline arm: send once more, then `hc campaign block`.
- **Launches are the only budget.** Count every TPU job and server started (from `hc job search`
  and subagent result job IDs) against the user's limit when query understanding recorded one, else
  none. Keep reserve for Steps 5–7 (combine: 4 jobs; E2E: 2 servers per shape; accuracy: 1–2 jobs);
  when only that reserve remains, close open gaps as `budget` (do **not** refute their hypotheses)
  and proceed to Step 5. The serving lane (Steps 1b and 4.6) is tracked separately from a gap's
  12-launch cap.
- **Subagent answers.** `invalid_input` is your omission: re-send once with the missing fields,
  then block that gap. `needs_input` blocks only its gap and is never put to the user while the
  autonomous loop runs (overriding SKILL.md's `needs_input` rule).
- **The profiling gate.** Step 0's microbenchmark runs with `profile: true` and meets SKILL.md's
  **Mandatory profiling gate**, so no separate baseline capture is needed for code/kernel gaps.
  Step 1b takes one served capture under load at the target points for `tpu-sharding`.
- **Stopping rules.** Authoritative campaign stopping rules live in `hc round close` (`TargetMet`,
  `Plateau`, `MaxRounds`). `sol_gaps.stopping_signal` is advisory input alongside `hc` stopping
  rules. Call `{{runtime}} hc campaign block --run-id <run_id> "<reason>"` only for an external
  blocker requiring human intervention (auth/quota, baseline failing twice) after releasing all
  slots. For a bounded session whose explicit launch or wall-clock reserve runs out after final
  deliverables (never guess a wall-clock timeout when none was stated), close cleanly with
  `{{runtime}} hc campaign close --run-id <run_id>`. A queued job is waiting, not blocked.

## Slots

You claim no slot yourself outside Start check 5's probe fallback and direct `hc accuracy submit`
jobs (`--holder hill-climb:accuracy-c<cid>`); delegates and `hc e2e-benchmark submit`
(`serving_sweep.py`) claim slots from the pool-mode profile's declared `slots` in the session's
`parallel.json`, releasing them on exit.

- Record the stack `hardware` key returned by Step 0's `tpu-forward-bench` result and pass it on
  later `tpu-forward-bench`, `tpu-serving-bench`, `tpu-code-arm`, and `tpu-pallas` requests.
- **Direct `hc accuracy submit` slot booking:** Because `hc accuracy submit` dispatches directly
  via `compute submit` (unlike `hc e2e-benchmark submit`), claim a slot via
  `tpu_slots.py claim --holder hill-climb:accuracy-c<cid> --profile <profile>` (pass `--wait 0`
  when checking whether a parallel slot is free), bind `--job-id <acc_job_id>` via `set-job`, and
  `release` it immediately once the job settles or is cancelled (including after `hc round close`).
- **Before every delegation** and before `hc e2e-benchmark submit`, verify you hold no stray slot
  (`python3 {{script:common/tpu_slots.py}} show --run-id <run_id>`) and release any finished slot
  so a child is never waiting on a slot its caller holds. (Only on a multi-slot pool with
  `slots >= 2` may you hold one active `hill-climb:accuracy-c<cid>` slot concurrently while
  `hc e2e-benchmark submit` or a Step 4 delegate uses the remaining free slots.)
- **Slot lanes.** Pass `lane: serving` on a `tpu-serving-bench` request only when a `tpu-pallas`
  or `tpu-code-arm` delegate is running concurrently (on hardware keys with 2+ slots, this leaves
  one slot free for code/kernel work while `tpu-pallas` and `tpu-code-arm` claim with
  `--role code`). When no code/kernel delegate is active — including step 1b's `serve-r<round>`
  and step 4.6's unsealed serving waves — omit `lane` so serving sweeps use all available slots
  (for example, running wave-1 candidates side-by-side on 2-slot clusters).
- **At most 2 delegates at once**, counting every kind, not just TPU ones. This keeps token cost,
  slot contention, and rebase churn low while staying well under the harness's limit of 20 running
  subagents.
- **Waiting for slots.** You don't count slots yourself: delegates book them with `tpu_slots.py`,
  and if all are taken, writers and `tpu-forward-bench` wait up to about an hour for one to free
  up. If none does, they return `blocked`. Treat that like any other `blocked`.

## Resume

Campaigns are bound per `run_id` (`campaigns/runs/<run_id>/active_campaign_id`), so resume applies
within the same `run_id` (e.g. after context compaction, or by explicitly passing a prior session's
`--run-id <earlier_run_id>`). Run `{{runtime}} hc status --run-id <run_id>` and
`{{runtime}} hc job search --run-id <run_id>`:

- **`Unanchored`:** Finish anchoring the baseline (Start check 5) via `hc campaign set-baseline`.
- **`Blocked`:** Report `block_reason` unless the user resolved it; once resolved, run
  `{{runtime}} hc campaign unblock --run-id <run_id>` and continue.
- **`Closed`:** Report the final campaign state and write/update `<work>/FINAL.md` from `hc` state.
- **`Active`:** Check whether a round is currently open (`open_round_id` in `hc status`), inspect
  `hc hypothesis search --state Open`, `hc candidate search` (each row reports orthogonal
  `benchmark_state` — e.g. `Unbenchmarked`, `Microbench_Passed`, `E2E_In_Flight`, `E2E_Win` — and
  baseline-independent `accuracy_state` — `Accuracy_Unchecked`, `Accuracy_In_Flight`,
  `Accuracy_Passed`, `Accuracy_Failed`), `hc job search`, and `hc decision search`, release any
  `hill-climb:accuracy-*` slot whose job is already terminal, and continue from the next
  unfinished step. If resuming after an interrupted earlier run ID, reap orphaned jobs and sweeps
  first:

  ```bash
  {{runtime}} compute job reap --run-id <old_run_id> --include-serving
  ```

## Baselines and Serving Config

- **Entry baseline (`stopping_rule_progress.entry_baseline` in `hc status`, a measurement ID):**
  Fixed at `campaign set-baseline` on `initial_version` (`<init_cid>`); used for cumulative gain
  in `FINAL.md` and `TargetMet`.
- **Champion (`champion` candidate ID and `stopping_rule_progress.current_baseline` measurement ID
  in `hc status`):** The last candidate promoted by `hc round close <cid>` after verified E2E
  `Win` and passed accuracy gate.
- **Single flag source of truth (`__flags.json` + locked `base_server_args`):** Every candidate's
  tunable serving flags and env live in its committed `__flags.json`, while locked campaign
  invariants live in the sealed protocol (`hc campaign get-protocol`). Never maintain a second
  mutable `serving/stack-r<round>/` source of truth; materialize transient `deployments.json` and
  `launch_vllm.sh` on demand with `hc_candidate_adapter.py to-deployment`.

## Round Start

Open the round before Step 1 triage (required for `tpu-performance-optimization` `use_hc: true` to
call `hc hypothesis add`):

```bash
{{runtime}} hc round open --run-id <run_id>
```

Set `stack_cid` to `champion` from `hc status`.

## Step 0 — Baseline microbenchmark

Send {{agent:tpu-forward-bench}} one `forward-bench-request`, `label: base-r<round>`: `engine`,
`source_job`, `model_dir`, `tpu` (`topology` the source job's, `accelerator_type` from query
understanding), top-level `image` (the pinned digest), one arm `baseline` (`baseline: true`,
`candidate_id: <champion>`, `overrides: []`), `plan: {top_k: 5}`, `repeats: 2`, and `profile: true`.
The two boots establish `noise_spread_pct` for mid-round A/Bs.

Save `<work>/bench/base-r<round>.{request,result}.json`. Note `T_mix`, `noise_spread_pct`,
`coverage_pct`, the `.steps.json` plan path, and `hardware` (stack hardware key). If the plan's
projection disagrees with measured busy time by more than ~15%, record that caveat. When you want
sealed `hc microbenchmark submit` tracking for Step 5 combine runs and no microbenchmark protocol
has been sealed yet, optionally copy the validated `.steps.json` plan into `<workspace>/` (outside
`worktrees/`, as required for `execution_spec.microbenchmark_target`) and seal it with
`{{runtime}} hc campaign set-microbenchmark-protocol --run-id <run_id> <work>/hc-micro-protocol.json`.

## Step 1 — Triage

Prepare a worktree used only for reading `champion` if `tpu-performance-optimization` needs a
checkout to inspect (`{{runtime}} hc candidate prepare <champion> --run-id <run_id>`), or pass
`<code_dir>` on round 1. Send {{agent:tpu-performance-optimization}} one `perf-triage-request` with
**`use_hc: true`**: `engine`, `model`, `tpu`, `baseline` (Step 0's result path), `source_job`,
`checkout` (path to inspect), and `run_id`. Do **not** assemble `tried[]` by hand: with
`use_hc: true`, `tpu-performance-optimization` queries `hc {hypothesis,candidate,decision} search`
itself, registers proposed hypotheses directly via `hc hypothesis add` (returning
`hc_hypothesis_id` on each hypothesis), and writes `hc_profile` (`hc-profile.json`) alongside
`roofline`, `decomposition`, and `traces`.

Save `<work>/triage-r<round>.{request,result}.json`. If you opened a temporary worktree for triage,
reuse it on your next `hc candidate prepare` per **Worktree lifecycle** (`## The loop`).
`failed`: send once more, then `hc campaign block`.

## Step 1b — Serving candidates

For `vllm`, after Step 1, in round 1 and then only when the serving lane is due (below).
`tpu-sharding` runs serving and sharding rules on served traces of `stack_cid` and returns at most
three gated candidates (`max_candidates: 3`): env vars, vLLM flags, and TP / DP / EP / DCP / PCP
layouts. Triage's `flag-env` hypotheses go to the same request and come back vetted by the same
rules.

**The serving lane's budget (steps 1b and 4.6): 3 server starts per session**, plus at most one
accuracy check for a kept arm that changes precision or decoding: the long-context needle probe
and the `mmlu_pro` eval of {{reference:common/accuracy-protocol.md}}, run once, for that arm
(including a baseline-recording eval when the config has no recorded score yet; a second only in
step 4.6's one case, a bundle with MTP and precision members that failed its check). Every server
the lane starts to explore counts against the 3 (a job the cluster never ran, as step 4.6 defines
it, started no server, so it does not count, nor does a job whose image never pulled): a capture
server, a stack arm, a candidate arm, a bisection step, an FP8 memory retry. Track
`serving lane: <used>/3 server starts` in `<work>/serving/lane_budget.md` after each.

- **Round 1** captures on the onboarding server when `tpu-agent` left it up (no start; otherwise
  the capture's serve is one of the 3), asks for `max_candidates: 3`, and runs no stack arm: it
  judges against the entry baseline's `summary.json`, measured on the same image, serving config,
  and points. It measures in up to two waves (4.6).
- **A later round** runs the lane only when at least 2 starts are left (a capture and one arm)
  and, since the lane last ran, the stack kept a code, kernel, or layout change, or a layout is
  waiting for its one re-measure after a kept FP8 weights, FP8 KV cache, or MTP change (item 6
  below). Its reference is Step 6's latest measurement of `champion` (no start), and it asks for
  `max_candidates` equal to the starts left minus the capture.
- Otherwise skip steps 1b and 4.6 that round: no capture, no proposal, no bench (record
  `serving lane: skipped (<reason>)`). Never start the lane when remaining session time would not
  cover a server start (as long as the stack's last server took to start), the bench, and the
  Steps 5–7 reserve.

1. **Target points.** `<isl>:<osl>:<concurrency>` from query understanding, else each regime's peak
   in the entry baseline. Metric is output tokens/s unless the user asked for latency.
2. **Materialize `stack_cid`'s transient serving config** from `hc`:

   ```bash
   {{runtime}} hc campaign get-protocol --run-id <run_id> > <work>/serving/protocol.json
   {{runtime}} hc candidate search --run-id <run_id> --id <stack_cid> --diff-base initial \
     > <work>/serving/stack-r<round>.candidate.json
   python3 {{script:tpu-sharding/hc_candidate_adapter.py}} to-deployment \
     --candidate-json <work>/serving/stack-r<round>.candidate.json \
     --protocol-json <work>/serving/protocol.json \
     --base-launch-recipe <source_launch_recipe> \
     --model <model> --port <port> --out-dir <work>/serving/stack-r<round>
   ```

3. **Served capture: reuse one, else take one.** Key a capture by
   `<stack_cid>|<hardware>|<target_points>`:
   - Reuse `<work>/serving/capture-r<round>.result.json` if its key matches the current
     `stack_cid` (e.g., from Start check 4 or a resume).
   - Round 1 with an onboarding `serve` still running on matching hardware: capture directly on it
     with {{agent:tpu-diagnostics}} (`serving_capture` at target points + `sol_context`), then stop
     it with {{agent:tpu-serving-bench}} (`action: stop`).
   - Otherwise start a transient server with {{agent:tpu-serving-bench}} (`action: serve`,
     `label: serve-r<round>`, `hardware` the stack key, one arm with `image` the pinned digest and
     `candidate_id: <stack_cid>`, `deployment` from `<work>/serving/stack-r<round>`), capture with
     {{agent:tpu-diagnostics}} (`serving_capture` + `sol_context`), save
     `<work>/serving/capture-r<round>.result.json`, and stop the server (`action: stop`).
4. **Triage's serving hypotheses & whole-model levers.** Copy every `flag-env` hypothesis from
   `triage-r<round>.result.json` verbatim into `sharding-request.hypotheses`
   (`source: tpu-performance-optimization`, `id`, `lever`, `rationale`, `evidence`,
   `expected_gain_pct`). Do not drop or rewrite them. Also send these whole-model levers as
   hypotheses (`source: hill-climb`, `id: w.<n>`, each with its evidence) in any round the lane
   runs, for each one `stack_cid` does not run yet:
   - FP8 KV cache: `` `--kv-cache-dtype fp8` ``.
   - FP8 weights, when the checkpoint's weights are BF16: `` `--quantization fp8` `` (4.6 retries
     it at a lower `--gpu-memory-utilization` when warmup runs out of HBM).
   - MTP, when `config.json` has next-token prediction layers, `num_nextn_predict_layers` > 0 or
     `mtp_num_hidden_layers` > 0, at its top level or under `text_config` (where multimodal
     checkpoints such as Qwen3.5 and Qwen3.6 keep it):
     `` `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'` `` (the JSON in
     single quotes).
   - Capacity-frontier batching, when the session's `sol_e2e_sweep.json` has a `peak_capacity`
     `max_num_seqs_per_replica` above the stack's: `` `--max-num-seqs <that, capped by the KV fit>` ``.
   - EP overlap, when the stack runs expert parallelism and SOL reports `ep_overlap_gain_pct` of
     15% or more: `` `USE_MOE_FUSED_EP_KERNEL=1` ``.
   - Any other serving switch the session has evidence for (a knowledge-base page, `arm_preflight`'s
     unused-switch scan, a SOL finding), as `NAME=value` or `--flag value`.
   `tpu-sharding` vets them like triage's hypotheses and composes compatible same-mesh levers into
   `s-fast-stack-bundle`. Step 4.6 judges precision and decoding changes on task accuracy + needle
   recall, not token parity.
5. **Propose.** Send {{agent:tpu-sharding}} `mode: optimize`, `workload: vllm`, `traces` from the
   capture, `serving_config` from `<work>/serving/stack-r<round>`, `points`, `target_points`,
   `hf_config`, `hbm_gib_per_device`, `devices` (active `TP x DP x PP x PCP` from
   `deployments.json`), `accelerator`, `image`, `max_candidates` from the lane's budget (3 in
   round 1; see **The serving lane's budget**), `hypotheses` (omitted when none), and
   `ttft_sensitive: false` when throughput-targeted with no TTFT limit. Save
   `<work>/serving/propose-r<round>.{request,result,candidates}.json`.
6. **Register serving hypotheses & handle `vetted_hypotheses`:**
   - For any `tpu-sharding` candidate not already linked to a triage `hc_hypothesis_id`, register
     an `Open` hypothesis via `{{runtime}} hc hypothesis add --run-id <run_id> <hyp.json>`
     (`lever_kind`: `"sharding"` for layout changes, `"runtime_config"` for serving/vLLM flags,
     `"compiler_flag"` for XLA/libtpu flags).
   - A layout that lost by at most 5% on an earlier stack is measured once more after the stack's
     precision or decoding changes (FP8 weights, FP8 KV cache, or MTP kept since): its ranking at
     the old precision does not carry over.
   - When the first candidate is `s-fast-stack-bundle`, its `members` appear in `reported_only`
     with `bundle_member_of`: park them and measure only via the bundle's `bisection_plan` (4.6).
   - For `vetted_hypotheses`: `candidate`/`merged` are measured in 4.6; `reported_only` (passed and
     did not fit the round's `max_candidates`) stays `Open` for future lane runs; `rejected` with
     `not_a_serving_change` stays `Open` for 4.3 if it is an XLA/libtpu flag or `vllm_torchtpu` env
     var; any other `rejected` (hard legality rule or recorded failure) is refused — do **not**
     launch it, and call `hc hypothesis refute` only if the underlying mechanism is disconfirmed
     (not for external/blocked rules).

## Step 2 — Worklist and advisory `sol_gaps` cross-check

Query open hypotheses with live headroom directly from `hc`:

```bash
{{runtime}} hc hypothesis search --run-id <run_id> --state Open \
  --roofline <roofline_data.json> --profile <hc_profile.json>
```

Keep lightweight per-gap scratch notes in `<work>/gaps/<hid>-<slug>.md` as needed (diagnosis,
neighbours, evidence paths). When {{agent:tpu-diagnostics}} also produced `sol_gaps`
(`sol_e2e_gaps.json`), cross-check actionable `>= 2%` E2E gaps and register any unrepresented
`"kernel"` (`lever_kind: "kernel"`) or `"code"` (`lever_kind: "runtime_config"` / `"collective"`)
gap via `hc hypothesis add`. Treat `sol_gaps.stopping_signal` as advisory input; authoritative
stopping decisions come from `hc round close`.

## Step 3 — Pre-spend hypothesis review

Before spending TPU jobs on new hypotheses, send {{agent:tpu-critical-review}} one
`review-request` (`kind: claim`) **per target hypothesis** (`hc_target: {"hypothesis_id": <hid>}`),
with the hypothesis claim, supporting `artifacts` (decomposition, roofline, baseline report,
`propose-r<round>.result.json`), baseline `job_ids`, and `noise_floor` (`spread_pct` from Step 0).
`tpu-critical-review` records its review via `hc review add` and returns `hc_review_id` and
`hc_approval`. For any hypothesis `tpu-critical-review` refutes (`verdict: "REFUTED"`), call:

```bash
{{runtime}} hc hypothesis refute --run-id <run_id> <hid> "<summary + report_artifact>"
```

Carry any partial-confirmation caveats or corrections into the gap's Step 4 execution.

## Step 4 — Test each row

Run Step 1b's serving candidates first (4.6, when the serving lane ran), then test
code/kernel/flag-env hypotheses by 4.1–4.5. You may test several gaps in parallel, delegating for
each at the same time within **Slots**' 2-delegate limit (giving each parallel gap its own worktree
from `hc candidate prepare <stack_cid>`, and serializing `hc candidate prepare`/`propose`/`abandon`
CLI calls). Always check whether `stack_cid` moved before advancing it (4.4).

### 4.6 The serving rows, in up to two waves

Step 1b's candidates are measured together, one `candidate_id` arm each (no separate stack arm),
and at most one is kept. The first candidate is usually `s-fast-stack-bundle`: every compatible
same-mesh serving change in one arm (env switches, flags, batch sizing, FP8 KV, MTP), so one keep
adopts several levers. When the bundle has precision or decoding members, the second is
`s-fast-stack-perf`, the same bundle without them. Every server start counts against the lane's
budget of 3 (Step 1b).

1. **Gate every candidate** with `arm_preflight` (CPU-only; omit `--ledger` — check prior
   outcomes via `hc candidate search` / `hc decision search`). Write each candidate's knobs as
   `<work>/serving/<cand_id>.knobs.json` (its `serving_change` `env` plus `tp`, `dp`,
   `max_num_seqs`, and each vLLM flag) and the current stack's serving config the same way as
   `<work>/serving/stack-r<round>.knobs.json`, then run:

   ```bash
   python3 {{script:close-gaps/arm_preflight/cli.py}} preflight \
     --config <work>/serving/<cand_id>.knobs.json \
     --defaults <work>/serving/stack-r<round>.knobs.json \
     --repo <code_dir_or_wt> --json
   ```

   Pass `--plugin` only when `model_plugins.py` has one for the model. `passed: false` drops the
   candidate before any TPU launch (`blocked:<check>`). With no candidate left, the serving lane is
   done for the round.
2. **Materialize an immutable `hc` candidate per arm to bench:**

   ```bash
   {{runtime}} hc candidate prepare <stack_cid> --run-id <run_id> [--worktree <unused_wt> --discard]
   python3 {{script:tpu-sharding/hc_candidate_adapter.py}} apply-candidate \
     --worktree <worktree_path> \
     --serving-change <work>/serving/propose-r<round>.candidates.json \
     --cand-id <cand_id> --protocol-json <work>/serving/protocol.json
   {{runtime}} hc candidate propose --run-id <run_id> --worktree <wt_id> \
     --hypotheses <hid> --innovation "<rationale>" --short-innovation "<summary>"
   ```

   `hc_candidate_adapter.py apply-candidate` writes `__flags.json`, applies any shipped
   `vllm_patches/` declared by the candidate, and strips the runtime patch cache marker
   automatically. For derived arms in Wave 2, bisection, or FP8 OOM retries, materialize a
   dedicated `hc` candidate the same way (so `__flags.json` stays the single source of truth for
   Step 6, Step 7, and later rounds):
   - **Composed wave-2 layout arm:** prepare from `<stack_cid>`, write a merged `serving_change`
     JSON combining the layout candidate with the qualifying wave-1 arm's same-mesh changes
     (omitting any lever that needs expert parallelism when that layout has none), gate it with
     item 1's `arm_preflight`, and apply via `hc_candidate_adapter.py apply-candidate --serving-change <merged.json>`
     + `hc candidate propose`.
   - **`bisection_plan` step (including `drop_speculative`):** prepare from `<stack_cid>` (not the
     failed bundle, so dropped members do not remain), merge only the `keep_members`
     `serving_change` entries from `reported_only` (plus any retry `--gpu-memory-utilization`
     value), and apply via `hc_candidate_adapter.py apply-candidate` + `hc candidate propose`.
   - **Online FP8 HBM OOM retry (`-gmu085` / `-gmu080`):** prepare from the failed arm's `<cid>`
     (or `<stack_cid>` + `keep_members` for `drop_speculative`), set `--gpu-memory-utilization 0.85`
     (or `0.80`) in `<worktree_path>/__flags.json`, and commit via `hc candidate propose`
     (`--supersedes <failed_cid>` when retrying the same arm) so keeping that candidate
     automatically carries the lower `--gpu-memory-utilization` into Step 6, Step 7, and every
     later round.

   If `apply-candidate` rejects a candidate (locked protocol flag or patch failure), drop that
   candidate and reuse `<wt_id>` on your next `hc candidate prepare` per **Worktree lifecycle**
   (`## The loop`).
3. **Two waves.** Wave 1 is one bench of the first two candidates (`s-fast-stack-bundle` and
   `s-fast-stack-perf` when both are there, else the first two), `label: serving-r<round>`. Wave 2
   (`label: serving-r<round>-w2`) is one more start chosen from wave 1's result: when a wave-1 arm
   qualified (item 4), it is the next candidate — usually `tpu-sharding`'s top layout composed with
   the qualifying arm's same-mesh levers (unless `drop_speculative` preempts it below); when no
   wave-1 arm qualified, wave 2 is the first `bisection_plan` step (or FP8 memory retry below). A
   lane run after round 1 benches its candidates in one wave.

   Within a wave, when Step 4.6's target points match the sealed protocol grid
   (`hc campaign get-protocol`), prefer sealed `hc e2e-benchmark submit` directly for each
   candidate in the wave using the round's E2E trial (`--trial e2e-r<round>` for both wave 1 and
   wave 2, since each candidate has its own `candidate_id`) — submit wave candidates concurrently
   only when `tpu_slots.py show` has free slots for every candidate's sweep, otherwise submit them
   one at a time and wait for each sweep to settle and release its slot before submitting the next
   (because `sweep_runner.py` invokes `serving_sweep.py` with `--slot-wait-s 0`). Inspect
   `<mirror_dir>/sweep_status.json`, `hc job logs`, `hc decision search`, and `hc job artifacts`
   (`summary.json`) for `arm_verdict` and startup/OOM classification — so a winning serving
   candidate already holds a sealed `E2E_Win` and skips a duplicate E2E sweep in Step 6. Otherwise
   (e.g., when narrowing to a `plan` subset of a larger protocol grid), release
   any held slots, then send {{agent:tpu-serving-bench}} `serving-bench-request`, `action: bench`,
   `label: serving-r<round>` (wave 2: `serving-r<round>-w2`), `engine`, `model`, `tpu`, `hardware`
   the stack key, the source's workload — passing `points` for the target cells instead of the full
   `shapes` grid and `profile: false` whenever no `plan` is passed (keeping the workload's
   `prompts_per_concurrency` so `arm_verdict verify` compares apples-to-apples against the
   full-count onboarding / Step 6 reference; `serving_benchmark.py --only-cells` keeps each target
   cell's exact seed from the full `--isl-osl` grid without running non-target cells; reduce
   `prompts_per_concurrency` only if both candidate and reference/stack arms run in the same
   request under the same plan) — and `plan` from the reference measurement's `replay` request file
   (in round 1, pass onboarding's `sweep_plan` when it has one, else no `plan` and the workload,
   `points`, and seed). A `plan` overrides `points` and `shapes`: pass it unchanged (never edit
   another measurement's plan) and compare only the target points' cells. There is no separate
   stack arm: the reference is the entry baseline's `summary.json` in round 1, else Step 6's
   latest measurement of `champion`.

   Because `candidate_id` arms materialize their own `flags.env` and `code_diff` via
   `hc_candidate_adapter.py`, candidates do not need separate env-only companion splits — **except**
   put `s-fast-stack-perf` first as `baseline: true` when it was proposed and is in the main
   request; otherwise, if `s-fast-stack-bundle` rides alongside another candidate, send
   `s-fast-stack-bundle` in its own single-arm request (`label` the wave's label plus `-<rank>`,
   `baseline: true`, same workload/plan) so a bundle failure cannot abort the other arms, and mark
   the first remaining arm `baseline: true` only because the request needs one. That single-arm
   request passes `profile: false` and, when run after the main wave, `plan` from the main wave's
   `replay` request file; if launched concurrently before `replay` exists, pass no `plan` and the
   main request's workload, `points`, and seed. Save every request and result as
   `<work>/bench/<label>.{request,result}.json`: every label is unique in the run, so no request
   overwrites another's result.

   **An arm the cluster did not run measured nothing.** The cluster did not run an arm only when
   the result is `blocked` for no free slot (not for a backend that lacks slot support or
   `isolated_container_jobs`), or the arm `failed` with the scheduler showing its job never ran
   (not admitted, deactivated, `JOB_NEVER_STARTED`, or preempted before the engine reported ready)
   and no server log shows an engine error. Check each arm, not only the request's `status`: a wave
   can come back `measured` with one arm never run. This includes the `baseline: true` arm, which
   does not trigger the stop rule for a `failed` baseline arm above. A missing log alone is not
   that evidence. An image pull failure (`ErrImagePull`, `ImagePullBackOff`) is neither the
   cluster's nor the arm's: every arm runs the same pinned image, so neither a re-send nor a knob
   bisection fixes it. Stop that wave as an image failure: record each arm it hit
   `blocked:image <reason>`, re-send nothing, follow no `bisection_plan`, record no member
   `not a win`, and start nothing more in the lane this round. Its job started no server, so it is
   not one of the lane's 3 starts. `OOMKilled` or `CrashLoopBackOff` is the arm's own startup
   failure (`on_startup_failure` below), not the cluster's, even with no traceback in its server
   log. An arm the cluster did not run did not fail: re-send only those arms (keep every arm that
   measured) when a slot is free, at most twice per wave and 4 times per session, and only while
   the session still covers a server start, the bench, and the Steps 5–7 reserve. Each re-send is
   its own request, labelled with the label of the request it re-sends plus `-retry<n>`
   (`serving-r<round>-retry1`, then `-retry2`), and saved as its own request and result files. Such
   a job is not one of the lane's 3 starts. Never follow `bisection_plan`, and never record a
   member `not a win` or `blocked:<check>`, on that result. When an arm still does not run, record
   it `not measured: cluster (<reason>)`; it stays eligible the next time the lane runs, except an
   arm recorded that way twice this session, which is dropped for the session.
4. **Judge each candidate** against that reference at every target point, reading each arm's
   `summary_json` from the result that measured it (a re-send's, for an arm the cluster did not run
   the first time):

   ```bash
   python3 {{script:close-gaps/arm_verdict/cli.py}} verify \
     --baseline <reference summary.json> --candidate <candidate summary.json> \
     --point <isl>:<osl>:<concurrency> --latency-cost tradeoff \
     [--ttft-limit-ms <limit>] [--itl-limit-ms <limit>] --json
   ```

   `KEEP` at every target point qualifies; `DISCARD` or `INCONCLUSIVE` does not. For any
   qualifying serving candidate that introduces precision/quantization changes (`classify` via
   {{script:accuracy-check/accuracy_gate.py}}), gate it before keeping under
   {{reference:common/accuracy-protocol.md}}: capture `<work>/serving/<cand_id>/needle_report.json`
   against a live server for that candidate (via {{agent:tpu-serving-bench}} `action: serve` with
   `candidate_id: <serving_cid>` + port-forward, then `action: stop` immediately after capture),
   run `python3 {{script:accuracy-check/accuracy_gate.py}} verdict --change-kind quantization --stage candidate --needle-report <work>/serving/<cand_id>/needle_report.json`,
   and disqualify it (abandon via `hc candidate abandon`) if the verdict is not `PASS` (never
   rejecting quantization on teacher-forced token-level parity). Keep `needle_report.json` for
   Step 7's final gate. The needle probe is part of the lane's one accuracy check: run it only for
   the candidate about to be kept (for the bundle, only after it beats the comparison in **The
   bundle** below), together with the accuracy eval below. Its brief `action: serve` is that
   check's start, not one of the lane's 3. Once the check is spent, a further quantized candidate
   is recorded `not measured: accuracy budget`.

   **The bundle.** When `s-fast-stack-bundle` has `quality_gate.required` (a member changes
   precision or decoding), it qualifies only when it also beats `s-fast-stack-perf` beyond the
   replicate noise (when that twin was benched and qualified; otherwise beating the wave's
   reference is enough, as with `max_candidates: 1`) and passes the accuracy gate above
   ({{reference:common/accuracy-protocol.md}} and the gate's `rule`). Only when it beats that
   comparison do you run the lane's one accuracy eval; otherwise `s-fast-stack-perf` stands in for
   it, with no eval, and the precision and decoding members are recorded `not a win` (the engine
   failed at startup, or no gain beyond the throughput levers), except as **MTP and precision in
   one failed bundle** and **Online FP8 out of HBM at warmup** below say. For the `mmlu_pro`
   accuracy eval (never via `tpu-serving-bench action: eval`, and with no separate baseline-only
   eval because `hc` already anchored baseline accuracy at `campaign set-baseline`), book a slot
   (`tpu_slots.py claim --holder hill-climb:accuracy-c<bundle_cid> --wait 600`), run sealed
   `{{runtime}} hc accuracy submit --run-id <run_id> --candidate <bundle_cid>`, bind with
   `tpu_slots.py set-job`, wait (`compute job wait --until done`), `release` the slot, and verify
   `accuracy_state == "Accuracy_Passed"` via `hc candidate search` (if `<bundle_cid>` reaches
   Step 7 without further code changes stacked on top, Step 7 reuses this settled `Accuracy_Passed`
   evaluation instead of running `mmlu_pro` a second time). Token-level or greedy parity is
   informational for these levers, never the gate. Only when neither qualifies, and only with starts
   left in the lane's budget (wave 2 in round 1), follow `bisection_plan`: the
   `on_startup_failure` (an engine that started and failed, with the error in its server log, or a
   container `OOMKilled` or in `CrashLoopBackOff` without one) or `on_accuracy_failure` steps in
   order, each materialized as an `hc` candidate (item 2) with its `keep_members` applied together,
   or for `on_throughput_loss` both halves. An `on_accuracy_failure` step that still keeps a
   precision or decoding member needs its own accuracy eval: with the lane's one eval spent on the
   bundle, skip it. The first step that qualifies stands in for the bundle in item 5, and dropped
   members are recorded `not a win` with the step's evidence. With no starts left, record the
   members `not measured: lane budget`.

   **MTP and precision in one failed bundle.** When the bundle failed at startup or failed the
   accuracy check, and its `bisection_plan.drop_speculative` is set (it has both a `speculative`
   and a `precision` member), the failure may be the speculative member's alone. While a lane start
   remains, wave 2 is that step, even when `s-fast-stack-perf` qualified, and before the
   `on_startup_failure` and `on_accuracy_failure` steps: one `hc` candidate arm with its
   `keep_members` applied together, in place of the composed layout arm, which waits for the next
   lane run. When the bundle ran out of HBM at warmup, **Online FP8 out of HBM at warmup** below
   says whether a retry of the bundle comes first. A later lane run benches its candidates in one
   wave, so there `drop_speculative` is the next start after that wave when one is left. It is
   judged like the bundle: it qualifies only when it beats `s-fast-stack-perf` (when that twin was
   benched and qualified; otherwise the wave's reference) beyond the replicate noise and passes the
   accuracy check. After a failed accuracy check, this step gets its own needle probe and eval, the
   one case where the lane runs a second accuracy check: the bundle's check could not tell which
   member failed. Keep them apart from the bundle's, which are the evidence for its speculative
   members: run sealed `hc accuracy submit --run-id <run_id> --candidate <drop_spec_cid>` under a
   booked slot (instead of `tpu-serving-bench action: eval`), and save its needle report as
   `<work>/serving/<rank>-drop-spec/needle_report.json`. When it qualifies it stands in for the
   bundle in item 5. Record the precision members `not a win` only after this step, with its
   evidence; the speculative members are recorded `not a win` with the bundle's. With no start
   left, record the precision members `not measured: lane budget`.

   **Online FP8 out of HBM at warmup.** When an arm that sets `--quantization fp8` (online
   quantization of BF16 weights) fails at startup or warmup with an HBM `RESOURCE_EXHAUSTED` (an
   HBM allocation failure, not a VMEM compile OOM) at a `--gpu-memory-utilization` above 0.80 (the
   default, or the arm's own), re-send that same arm with `--gpu-memory-utilization 0.85`, and when
   that fails the same way and a start remains, once more with `0.80`; skip a retry whose value is
   not below the arm's own. When the arm is a bundle whose `bisection_plan.drop_speculative` is set
   (MTP with online FP8), MTP's draft weights and KV may be what ran out. With one lane start left
   (round 1 after wave 1 when the capture reused the onboarding server: 0 + 2 starts, 1 left), skip
   the bundle's retry and spend that start on `drop_speculative` at `--gpu-memory-utilization 0.85`.
   With two or more left, retry the bundle once at 0.85, and when that fails the same way, the next
   start is `drop_speculative` at 0.85 instead of the 0.80 retry. The retries come before any other
   `bisection_plan` step and before FP8 is recorded `not a win`, even when `s-fast-stack-perf`
   qualified. Online quantization frees more HBM than the lower utilization gives up, so the arm
   still has more KV room than the BF16 baseline. Each retry is a new server start: count it before
   sending, like a bisection step, commit it as an `hc` candidate overriding
   `--gpu-memory-utilization` in `__flags.json` (item 2), and send it as its own request labelled
   with the retried request's label plus `-gmu085` or `-gmu080`. When the retried candidate is kept,
   its committed `__flags.json` automatically carries the lower `--gpu-memory-utilization` into
   Step 6, Step 7, and every later round. It is not a re-send of a job the cluster never ran. With
   no start left, record the arm `not measured: lane budget`, not `not a win`.
5. **Keep at most one winner.** Of qualifying candidates (the bundle, `s-fast-stack-perf`, or a
   qualifying bisection/retry step counting as one), advance `stack_cid` to the one with the
   largest gain at the target point (or largest minimum gain across target points). Abandon every
   non-winning serving candidate with `{{runtime}} hc candidate abandon --run-id <run_id> <cid> "<verdict + reason>"`
   (do **not** call `hc hypothesis refute` on a runner-up; runner-ups may be re-proposed when the
   lane next runs). After a layout win, re-send Step 0's `forward-bench-request` with a new `label`
   (e.g. `base-r<round>-layout`) and the `baseline: true` arm's `candidate_id` updated to
   `<stack_cid>` (`overrides: []`, `plan: {top_k: 5}`, `repeats: 2`, `profile: true`) so 4.1–4.4
   measure and profile against the updated layout.

**Budget.** The serving lane is counted on its own, not against a gap's 12: at most 3 server starts
per session (captures, candidate arms, bisection steps, and FP8 memory retries) and one accuracy
check (the needle probe's brief `action: serve` and the `mmlu_pro` eval, both for the arm about to
be kept; a second only for `drop_speculative` after the bundle failed its check, 4.6), as Step 1b
sets out, plus the layout win's forward-bench jobs. Count them from the results' job IDs against
the campaign's limit like every other launch. Count before every further lane start (wave 2, a
bisection step, an FP8 memory retry), not only after: a server the serving bench relaunched on its
own after that server had started (a stall or crash retry) is a start too; a resubmit of a job the
cluster never ran is not (step 4.6), nor is a job whose image never pulled. When the count reaches
3, start nothing more and record the rest `not measured: lane budget`.

### 4.1 Re-confirm on `stack_cid`

Read `before_ms` from the latest `stack_cid` microbenchmark, `floor_ms` from Step 1's roofline
result, and `gap = before - floor`. If an earlier win already closed the gap within noise, skip it
(do not refute).

### 4.2 Dig

Send {{agent:tpu-diagnostics}} one `profiling-request` per gap on the latest `stack_cid` traces:
op time per occurrence, 5 ops before/after with shapes, HLO producers/consumers, and LLO analysis
for Pallas/Mosaic kernels. Price any neighbour finding from Step 1's roofline ({{agent:tpu-roofline}}
for missing rows) and register any new actionable neighbour hypothesis via `hc hypothesis add`.
Write a 3-line diagnosis (where time goes, why, what removes it) in `<work>/gaps/<hid>-<slug>.md`.
If the diagnosis contradicts the reviewed claim, re-review via `tpu-critical-review` before A/B.
For a Pallas kernel reached through torch_tpu's `jax_op`, the diagnosis names the op
(`pallas::<name>`) and its `vllm_torchtpu` registration site (`vllm_torchtpu/...:<function>`,
relative to the package root) as `block`, never the `torch_tpu` bridge frame or a `site-packages`
path, and gives the per-call µs of each of its trace names.

### 4.3 Test

| lever | test |
| --- | --- |
| XLA / libtpu flag or `vllm_torchtpu` env var that Step 1b returned `not_a_serving_change` | `hc candidate prepare <stack_cid>` → write `env` in `<wt>/__flags.json` → `hc candidate propose --hypotheses <hid>` → 4.4 A/B (winning sweep setting gets a 2-boot confirmation A/B) |
| Pallas/Mosaic kernel (tile, block, buffering, new or fused kernel) | `hc candidate prepare <stack_cid>` → {{agent:tpu-pallas}} (`hc` mode) → 4.4 A/B with returned `candidate_id` |
| any other code change in `vllm_torchtpu/` | `hc candidate prepare <stack_cid>` → {{agent:tpu-code-arm}} (`hc` mode) → 4.4 A/B with returned `candidate_id` |
| serving config / layout (env, vLLM flag, TP / DP / EP / DCP / PCP) | Step 1b + 4.6 only (never written ad-hoc here) |
| fix outside `vllm_torchtpu/` | stop gap as `blocked`, naming what it needs |

For {{agent:tpu-pallas}} (`pallas-request`) or {{agent:tpu-code-arm}} (`code-arm-request`),
release any held slots, acquire a managed worktree:

```bash
{{runtime}} hc candidate prepare <stack_cid> --run-id <run_id> [--worktree <unused_wt> --discard]
```

and send the request in **`hc` mode**: `hc: {"parent_candidate_id": <stack_cid>, "worktree": {"id": <wt>, "path": <wt_path>}, "hypothesis_ids": [<hid>]}`,
`stack_head: {"image": <pinned_image>}` (omitting `checkout`, `repo`, and `stack_head.plugin`),
plus the schema-specific required fields:
- **`tpu-pallas` (`pallas-request`):** `block`, `model`, `cell`, `mesh`, `precisions`, `target`,
  `floor`, `diagnosis`, `budget`, and `run_id` (do **not** pass `noise_floor_pct`).
- **`tpu-code-arm` (`code-arm-request`):** `engine`, `model`, `gap` (with nested `diagnosis`),
  `hypothesis`, `target`, `budget`, `noise_floor_pct`, and `run_id`.

- If a writer exits before calling `propose` (`at_floor`, `blocked`, pre-commit `failed`), reuse
  `<wt>` on your next `hc candidate prepare` per **Worktree lifecycle** (`## The loop`).
- Register any `carried` items from `tpu-pallas` via `hc hypothesis add`.
- On `refuted`, abandon any returned `candidate_id` via `hc candidate abandon <cid> "<reason>"`,
  and call `hc hypothesis refute <hid> "<reason>"` only when the mechanism itself is disconfirmed.
- `failed` with `base_mismatch`: fix and re-send once, then block the gap.

You never hand-edit plugin source and never run raw `git` commands: plugin code changes come only
from `tpu-pallas` / `tpu-code-arm` (or shipped `vllm_patches/` applied via
`hc_candidate_adapter.py apply-candidate`), all committed through `hc candidate propose`.

### 4.4 Microbenchmark A/B against `stack_cid`

Release any held slots, then send {{agent:tpu-forward-bench}} one `forward-bench-request`,
`label: h<hid>-<slug>-r<round>`, on the current plan path, `hardware` the stack key, and
`noise_floor_pct` Step 0's spread: a `stack` baseline arm (`baseline: true`,
`candidate_id: <stack_cid>`, `overrides: []`) and one arm per ready candidate
(`candidate_id: <cand_cid>`, `overrides: []`).

1. Read each candidate arm's `speedup`, `significant`, `guardrails` (a regressed decode or mixed
   class is a loss), and `after_ms`. Compute `closed % = (before - after) / (before - floor)`.
2. **Win (`verdict: "win"`):**
   - First check whether `stack_cid` moved since this A/B started (compare the A/B's `stack` arm
     `candidate_id` with the current `stack_cid`).
   - If `stack_cid` did not move and `<cand_cid>` already descends from the current `stack_cid`,
     advance `stack_cid = <cand_cid>`.
   - If `stack_cid` moved while this A/B was running (or two independent candidates won in the same
     request), merge them cleanly using two-parent `hc candidate prepare` and re-confirm on the
     updated `stack_cid`:

     ```bash
     {{runtime}} hc candidate prepare <stack_cid> <cand_cid> --run-id <run_id>
     {{runtime}} hc candidate propose --run-id <run_id> --worktree <wt_id> \
       --hypotheses <hid> --innovation "Combine <stack_cid> and <cand_cid>" \
       --short-innovation "Stack <cand_cid> onto <stack_cid>"
     ```

     (On a two-parent merge conflict, reuse `<wt_id>` per **Worktree lifecycle** in `## The loop`
     and re-apply the hypothesis on the current `stack_cid`. When the A/B measured against an older
     `stack_cid`, redo 4.1 and re-run 4.4 against the current `stack_cid` before advancing
     `stack_cid`.)
3. **Not a win:** Call `{{runtime}} hc candidate abandon --run-id <run_id> <cand_cid> "<verdict + numbers>"`,
   record what was learned, and iterate (4.2) or stop the gap (4.5).

A schedule-altering lever (`mnbt`, chunk size, spec tokens, admission) cannot be decided by
`T_mix`: keep its `candidate_id` (`needs-e2e`) and test it in Step 6.

### 4.5 When a gap stops

| class | means | artifact |
| --- | --- | --- |
| `floor` | `after` within ~10% of floor, or remainder is inside noise | last A/B arm `cost_model` |
| `ceiling` | remaining headroom under 0.5% served `T_mix` | roofline ceiling |
| `refuted` | mechanism disconfirmed; time belongs to another op (add via `hc hypothesis add`) | A/B evidence or review |
| `budget` | gap's 12 launches spent (A/Bs and writer probes combined) | job history |
| `blocked` | external defect or subagent block | verbatim error + repro |

Any stop with class other than `floor` and `< 50%` closed goes to {{agent:tpu-critical-review}}
with `kind: stop`, `hc_target: {"hypothesis_id": <hid>}`, the A/B `artifacts`, `job_ids` /
`hc_job_ids`, `noise_floor`, `termination_class`, and `budget_left`. Run its priced continuations
as one 6-launch extension; a second stop is final.

**Refutation rule:** Only call `{{runtime}} hc hypothesis refute --run-id <run_id> <hid> "<reason>"`
for a confirmed `refuted` mechanism (`EXIT JUSTIFIED`). **Never** call `hc hypothesis refute` on
`budget`, `blocked`, `floor`, or `ceiling` stops.

## Step 5 — Combine

When every open row for the round has been tested or stopped, release all slots. If `stack_cid`
equals `champion` (nothing won this round) and no `needs-e2e` candidate is parked, skip Steps 5–7
and close the round as barren (`{{runtime}} hc round close --run-id <run_id>`).

Otherwise compare `stack_cid` against `champion`:
- Send {{agent:tpu-forward-bench}} `label: combine-r<round>` with `verified` (`baseline: true`,
  `candidate_id: <champion>`, `overrides: []`) and `stack` (`candidate_id: <stack_cid>`,
  `overrides: []`), `plan: {full: true}`,
  `repeats: 2`, `hardware` the stack key — or, when a matching microbenchmark protocol is sealed
  in `hc`, run `{{runtime}} hc microbenchmark submit --run-id <run_id> --candidate <stack_cid> --trial combine-r<round> --baseline-candidate <champion>`
  and monitor with `{{runtime}} compute job wait --job-id <job_id> --until done`.
- Write `<work>/COMBINED-r<round>.md` (per-gap ms, closed %, product of individual speedups vs.
  combined speedup, modelled served gain) and send {{agent:tpu-critical-review}} (`kind: claim`,
  `hc_target: {"candidate_id": <stack_cid>}`, `job_ids` or `hc_job_ids`). If the combined speedup
  is not significant, run a `kind: stop` review before closing the round barren.

## Step 6 — Sealed End-of-Round E2E Benchmark (`hc e2e-benchmark submit`)

Check `{{runtime}} hc candidate search --run-id <run_id> --id <stack_cid>` first and route directly
on `benchmark_state`:

- **`E2E_Win`:** if `benchmark_state` is already `"E2E_Win"` (e.g., Step 4.6 already ran sealed
  `hc e2e-benchmark submit` on `<stack_cid>` and no further changes were stacked on top), skip
  re-submitting E2E and proceed directly to Step 7.
- **`E2E_Viable` or `E2E_Regressed`:** `<stack_cid>` already has a settled sealed E2E decision
  this round (with `min_replicates` met) that is not a `Win`; do **not** run another E2E sweep —
  close the round barren via `{{runtime}} hc round close --run-id <run_id>` (which cancels any
  still-`Dispatched` parallel accuracy job of the closing round) and release any held
  `hill-climb:accuracy-*` slot.
- **`E2E_In_Flight`:** an authoritative sealed E2E sweep for `<stack_cid>` is already running —
  skip submission and wait for it to settle in item 1 below.
- **Anything else (`Unbenchmarked`, `Microbench_Passed`, etc.):** release any finished slots, then
  submit the authoritative sealed E2E sweep directly through `hc` (omit `--out-dir` so its live
  mirror lands under `<workspace>/sweeps/<sweep_id>/`, returned in the JSON output; any explicit
  `--out-dir` must be inside `<workspace>/` outside `worktrees/`):

```bash
{{runtime}} hc e2e-benchmark submit --run-id <run_id> \
  --candidate <stack_cid> --trial e2e-r<round>
```

(If any `needs-e2e` candidate is parked, submit `hc e2e-benchmark submit` for it under the same
trial as well and select the best qualifying `Win` candidate.)

- **Optional parallel accuracy dispatch (multi-slot pools only):** When the pool has free capacity
  beyond the E2E sweep (`slots >= shapes + 1`, or when you claim 1 slot *before*
  `hc e2e-benchmark submit` on `slots >= 2` — or earlier during Step 4 on a high-risk quantization
  candidate — so `serving_sweep.py` and delegates see the booked slot and never overbook), you may
  launch Step 7's `hc accuracy submit` on `<stack_cid>` concurrently under a booked slot:

  ```bash
  # Check `hc candidate search --run-id <run_id> --id <stack_cid>` first; skip if
  # `accuracy_state` is already `Accuracy_In_Flight` or `Accuracy_Passed`.
  python3 {{script:common/tpu_slots.py}} claim \
    --holder hill-climb:accuracy-c<stack_cid> --profile <profile> \
    --runtime "{{runtime}}" --package {{package_tag}} --run-id <run_id> --wait 0
  # If claim exits 3 (slot_busy), wait for E2E Win first and run Step 7 sequentially.
  {{runtime}} hc accuracy submit --run-id <run_id> --candidate <stack_cid>
  python3 {{script:common/tpu_slots.py}} set-job --resource <resource> \
    --holder hill-climb:accuracy-c<stack_cid> --job-id <acc_job_id> --run-id <run_id>
  ```

  When only one slot is available (`slots < 2`), wait for E2E `Win` first to avoid spending
  accuracy compute on non-winning candidates.

1. **Wait for settlement:** Monitor `<mirror_dir>/sweep_status.json` (or poll
   `{{runtime}} hc job search --run-id <run_id> --candidate <stack_cid> --kind E2E_Benchmark`)
   until `status` settles (`Succeeded` / `Failed`). Inspect failure logs with
   `{{runtime}} hc job logs --run-id <run_id> <sweep_job_id>`. If the sweep fails on
   infrastructure, retry once; a second failure calls `hc campaign block`.
2. **Read authoritative decision:**

   ```bash
   {{runtime}} hc decision search --run-id <run_id> --candidate <stack_cid> --round <round_id>
   ```

   Only a settled `Win` qualifies for champion promotion (`Loss`, `Neutral`, `Viable`, or `Invalid`
   does not qualify — close the round barren via `hc round close --run-id <run_id>`, which
   automatically cancels any still-`Dispatched` parallel accuracy job or sweep of the closing
   round; then release any held `hill-climb:accuracy-c<stack_cid>` slot).
   (`hc e2e-benchmark submit` measures throughput/latency only and does not capture XProf traces;
   the next round's Step 1b served capture on the promoted champion refreshes advisory `sol_gaps`.)

## Step 7 — Sealed Accuracy Gate (`hc accuracy submit`), Review & Round Close

Before submitting, check `{{runtime}} hc candidate search --run-id <run_id> --id <stack_cid>`
(`benchmark_state`, `accuracy_state`) and
`{{runtime}} hc job search --run-id <run_id> --candidate <stack_cid> --kind Accuracy`:

- **`Accuracy_Passed`:** Already settled and passed — skip submission and proceed to item 2.
- **`Accuracy_In_Flight`:** Already dispatched (e.g. in parallel with Step 6) — do **not**
  re-submit; wait on the existing `Dispatched` `<acc_job_id>` in item 1 below.
- **`Accuracy_Failed`:** Already settled and failed the accuracy gate — do **not** promote; close
  the round barren via `hc round close --run-id <run_id>` (which cancels any still-running round
  sweep) and release any held `hill-climb:accuracy-c<stack_cid>` slot.
- **`Accuracy_Unchecked`:** Book a slot, submit the authoritative sealed accuracy evaluation, and
  bind the job ID:

```bash
python3 {{script:common/tpu_slots.py}} claim \
  --holder hill-climb:accuracy-c<stack_cid> --profile <profile> \
  --runtime "{{runtime}}" --package {{package_tag}} --run-id <run_id> --wait 600
{{runtime}} hc accuracy submit --run-id <run_id> --candidate <stack_cid>
python3 {{script:common/tpu_slots.py}} set-job --resource <resource> \
  --holder hill-climb:accuracy-c<stack_cid> --job-id <acc_job_id> --run-id <run_id>
```

1. **Wait for settlement & release slot:** Monitor with
   `{{runtime}} compute job wait --job-id <acc_job_id> --until done`, release the booked slot
   (`python3 {{script:common/tpu_slots.py}} release --resource <resource> --holder hill-climb:accuracy-c<stack_cid> --run-id <run_id>`),
   and verify `Succeeded` + passed gate via
   `{{runtime}} hc job search --run-id <run_id> --candidate <stack_cid> --kind Accuracy` (or
   `accuracy_state == "Accuracy_Passed"` in `hc candidate search`). If the job fails on infra
   (`Failed` with `passed_accuracy: null`, staying `Accuracy_Unchecked`), retry once before calling
   `hc campaign block`.
2. **Deterministic quantization gate (`accuracy_gate.py`, when quantized):** If `<stack_cid>`
   introduces precision/quantization changes (`classify` via
   {{script:accuracy-check/accuracy_gate.py}}), run the machine-checked final gate before review
   and round close (passing `--change-kind quantization` because any plugin code patches in the
   stack are already parity-checked per arm in 4.4):
   `python3 {{script:accuracy-check/accuracy_gate.py}} verdict --change-kind quantization --stage final --needle-report <needle_report.json>`
   passing Step 7's candidate `mmlu_pro` artifact (`--candidate-task-file` from `eval_out.tar.gz`
   exported via `hc job artifacts --run-id <run_id> <acc_job_id> --export <work>/acc-r<round>`, or
   the extracted `.logs` text field from `hc job logs --run-id <run_id> <acc_job_id>` — which
   prints a `{"job_id", "logs"}` JSON object — containing `eval-summary:`) alongside either `--baseline-task-file` (when a live
   baseline accuracy job ran) or `--baseline-task-score <score> --baseline-sample-len <n>` (from
   the anchored baseline record) per {{reference:common/accuracy-protocol.md}}. If no
   `needle_report.json` was captured for the current `<stack_cid>` (including when round 2+ or
   Step 4 added plugin code patches after 4.6's capture), capture a fresh `needle_report.json`
   against `<stack_cid>` first via {{agent:tpu-serving-bench}} `action: serve`
   (`candidate_id: <stack_cid>`) + port-forward, then `action: stop`. Any verdict other than
   `PASS` fails the gate (do not promote `<stack_cid>`; close the round barren or block on
   `INCOMPLETE` infra errors).
3. **Adversarial review:** Send {{agent:tpu-critical-review}} (`kind: claim`,
   `hc_target: {"candidate_id": <stack_cid>}`, `hc_job_ids: [<baseline_e2e_id>, <e2e_sweep_id>, <acc_job_id>]`)
   to verify the sealed E2E `Win` and accuracy gate independently.
4. **Close the round:**
   - If E2E is `Win`, accuracy gate (including `accuracy_gate.py` when quantized) passed, and
     `tpu-critical-review` returned `pass: true`:

     ```bash
     {{runtime}} hc round close --run-id <run_id> <stack_cid>
     ```

     `hc round close` atomically verifies the E2E `Win` + accuracy pass, promotes `<stack_cid>` to
     `champion`, auto-promotes implemented hypotheses on its Git lineage, and evaluates stopping
     rules (`TargetMet`, `Plateau`, `MaxRounds`).
   - Otherwise (accuracy regression, failed review, or no E2E `Win`): close the round barren (which
     also cancels any remaining `Dispatched` jobs or sweeps of the closing round) and release any
     held `hill-climb:accuracy-*` slot:

     ```bash
     {{runtime}} hc round close --run-id <run_id>
     ```

     (Do **not** bisect automatically; record findings in the review and proceed per Step 8.)

## Step 8 — Stopping Rules, Next Round & Deliverables (`FINAL.md`)

Read the `hc round close` JSON output (`outcome`, `campaign_state`, `stopping_rule_triggered`):

- **If `campaign_state == "Active"`** and campaign budget still covers another round (keeping
  `sol_gaps.stopping_signal` as advisory input): open the next round (`hc round open`) and return
  to Step 0 (`tpu-forward-bench` baseline on the new `champion` with `profile: true`). If triage
  finds no gap above 0.5% ceiling, double `plan.top_k` and profile unmeasured shapes.
- **If `campaign_state == "Closed"`** (`TargetMet`, `Plateau`, `MaxRounds`), or if a bounded
  session reserve binds (close cleanly with `{{runtime}} hc campaign close --run-id <run_id>`; any
  final post-climb verification sweep referencing a `candidate_id` may run before closing or still
  resolve read-only from the `Closed` campaign):
  write `<work>/FINAL.md` and any required deliverables (`benchmark_results.json`,
  `experiment_log.md`, `job_log.md`) directly from authoritative `hc` queries (`hc status`,
  `hc {hypothesis,candidate,measurement,decision,job,review} search`, and `hc job artifacts`):
  - Champion candidate ID, pinned image digest, cumulative E2E gain vs. `entry_baseline`, accuracy
    score vs. gate, exported champion patch (`hc candidate search --id <champion> --diff-base initial`)
    and `__flags.json`, per-round decision summary, promoted/refuted/open hypotheses, and what
    remains open.
  - When writing `benchmark_results.json`, export the entry-baseline and champion E2E job artifacts
    into the run's artifact directory via
    `{{runtime}} hc job artifacts --run-id <run_id> <job_id> --export <dir>` so every flat
    `"baseline"` / `"optimized"` row sets `"raw_output_path"` to a single literal exported file
    relative to the artifact directory (never a `campaigns/` path, `#...` fragment, or multi-file
    string) matching that row's zero-failure `output_tps`.

## Rules

- Measured vs. modelled, always labelled. Only sealed `hc e2e-benchmark submit` (Step 6, or Step 4.6
  when targeting the sealed protocol grid) produces an authoritative measured E2E result.
- Every candidate is tracked in `runtime.py hc` (`candidate prepare` / `propose`) with locked
  `base_server_args` preserved in the sealed protocol and tunable flags in `__flags.json`. Never
  use `:latest`, never build an image, and never touch the protected `campaigns/` store directly.
- Serving configuration and layout proposals come only from {{agent:tpu-sharding}}: never invent a
  serving or mesh arm it did not return (4.6's `--gpu-memory-utilization` retry of an online FP8
  arm, wave-2 composed layout arm, and `bisection_plan` steps derive strictly from `tpu-sharding`'s
  returned candidates and `reported_only` members), and never re-rank its candidates.
- Mid-round microbenchmarks go through `tpu-forward-bench`, ad-hoc servers and unsealed subset
  serving benches through `tpu-serving-bench`, and authoritative E2E/accuracy gates (Step 6/Step 7
  as well as Step 4.6's full-grid E2E and bundle accuracy checks) through
  `hc e2e-benchmark submit` / `hc accuracy submit`.
- Never touch the benchmark harness, never hand-edit plugin source, and never run raw `git`:
  plugin code changes come only from `tpu-pallas` and `tpu-code-arm`, and serving candidates
  (flags + shipped `vllm_patches/`) via `hc_candidate_adapter.py apply-candidate`, all committed
  through `hc candidate propose`.
- Never call `hc hypothesis refute` on `budget`, `blocked`, `floor`, or `ceiling` stops.

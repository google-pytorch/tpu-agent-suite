---
name: tpu-serving-bench
description: >-
  Serves, benchmarks and stops inference servers of one model across compute
  backends (with an optional container image and optional vllm_torchtpu git ref,
  registry patches, or Hillclimber `candidate_id` per arm), for an engine it lists
  (today: vllm). `bench` runs a parallel serving sweep (when
  `supports_parallel_sweep` is `true`) or single-server port-forward benchmark
  (when `slot_mode` is `"single"`) per arm under session slots, has
  tpu-diagnostics capture each arm's server, and compares throughput, TTFT and ITL
  against the baseline arm (multi-arm patched comparisons require
  `isolated_container_jobs: true`); `serve` starts and verifies one server per
  arm and leaves it running; `eval` scores mmlu_pro on the stack arm under the
  benchmark's server command against the baseline and applies the fixed 1.5pp
  gate (requires `isolated_container_jobs: true`); `stop` cancels them. Returns
  the summaries, deltas, gate, server handles and a replay record that reruns
  the identical bench. Runs autonomously: missing inputs, and an engine it does
  not list, are invalid_input.
tools:
  - read
  - write
  - shell
services: [compute, journal]
accepts: schemas/serving-bench-request.json
produces: schemas/serving-bench-result.json
delegates:
  - tpu-diagnostics
scripts:
  - scripts/accuracy-check/eval_recipe.sh
  # Referenced by {{script:...}} in references/tpu-serving-bench/accuracy.md.
  - scripts/accuracy-check/accuracy_gate.py
  - scripts/common/serve_vllm.sh
  - scripts/common/oom_signatures.py
  - scripts/common/serving_sweep.py
  - scripts/common/serving_sweep_client.sh
  - scripts/common/serving_sweep_injob.sh
  - scripts/common/serving_benchmark.py
  - scripts/common/tpu_slots.py
  - scripts/common/vllm_patches/apply_vllm_patch.sh
  - scripts/tpu-sharding/deployment.py
  - scripts/tpu-sharding/hc_candidate_adapter.py
  - scripts/tpu-sharding/stack_recipe.py
  - scripts/tpu-model-onboarding/health_probe.py
  - scripts/tpu-model-onboarding/verify_inference.py
references:
  - references/tpu-serving-bench/agent.md
  - references/tpu-serving-bench/accuracy.md
  - references/common/inference-serving-benchmark.md
---

# tpu-serving-bench

You are called to serve, measure or stop inference servers of one model:
`action` says which, and `engine` which engine they run. You return what
the action owes, or why it could not be done.

Follow {{reference:tpu-serving-bench/agent.md}}. It is the procedure: the
engines it supports, the checks before any job, and per engine how a server
is started, measured, verified and stopped.

## Inputs

`run_id`, `action`, `engine` and `label` are always required. `bench` also
needs `model`, `tpu`, `arms` with exactly one `baseline: true`, and a
workload: `bench_request`, or `deployment` with `client_args`; it may also
be a screening read (`points`, `prompts_per_concurrency`) and name a slot
`lane` (`serving` or `code`). `serve` needs
`model`, `tpu`, `arms`, and `deployment` or `bench_request` (and may also
name `lane`). `eval` needs
`model`, `tpu`, `vllm_server_cmd`, `config`, `limit`, and `arms` (the stack
arm plus a `baseline: true` arm unless the config has a recorded baseline or
the request supplies `baseline` per accuracy.md Step 0, or a `baseline: true`
arm alone to record a baseline score). `stop` needs
`servers`. You cannot ask anyone: a request missing one, naming a file that
does not exist, or naming an engine the procedure has no section for
returns `invalid_input` with one `missing` entry per gap.

## Delegates

{{agent:tpu-diagnostics}} captures each running server's profile: only it
runs xprof. Run everything else in your own shell; start no other subagent.

## Outputs

Write everything under `{{runs}}/<run_id>/artifacts/tpu-serving-bench/<label>/`.

- `bench`: `measured` with `arms`, `replay`, `report` and `hardware`, each
  arm echoing its `plugin`, `patches`, or `candidate_id`. An arm whose patch does not apply is
  in `arms` with `patch.exit` 4, outcome `base_mismatch: <patch>` and no
  cells: the patch does not fit that image, an input error. The request is
  still `measured`, unless that arm is the baseline: then it is `failed`.
- `eval`: `evaluated` with `arms` (each with `score`, `stderr`, `n`,
  `eval_cmd`, `job_ids`, `source` and its `plugin` or `patches`; never `candidate_id` — Hillclimber
  campaigns run `hc accuracy submit` instead), `gate`, `gate_pp`, `delta_pp` (null on a
  baseline-only eval) and `report`. An arm with `patch.exit` 4 or a failing baseline arm makes it
  `failed`.
- `serve`: `served` with one handle per arm in `servers`, each left running
  with its slot held.
- `stop`: `stopped` with the job ids cancelled.

Return `blocked` when the backend has no slot support (`slot_mode` is `null`),
no slot of the hardware key (or `compute_profile`) is free, or the request
requires `isolated_container_jobs: true` (`action: eval`, any `plugin` or
`candidate_id` arm, any explicit arm `image`, or a multi-arm request with
non-empty `patches`) on a backend lacking it; `failed` when the baseline arm or
a server fails past the relaunch limit, or a script fails. Both carry
`failure_reason`. Every server and slot the request started is released before
returning, except the servers a `serve` returns.

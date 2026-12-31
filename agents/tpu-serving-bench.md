---
name: tpu-serving-bench
description: "Serves, benchmarks and stops inference servers of one model across compute backends (with an optional container image and optional vllm_torchtpu git ref, registry patches, or Hillclimber `candidate_id` per arm), for an engine it lists (today: vllm). `bench` runs a parallel serving sweep (when `supports_parallel_sweep` is `true`) or single-server port-forward benchmark (when `slot_mode` is `\"single\"`) per arm under session slots, has tpu-diagnostics capture each arm's server, and compares throughput, TTFT and ITL against the baseline arm (multi-arm patched comparisons require `isolated_container_jobs: true`); `serve` starts and verifies one server per arm and leaves it running; `eval` scores mmlu_pro on the stack arm under the benchmark's server command against the baseline and applies the fixed 1.5pp gate (requires `isolated_container_jobs: true`); `stop` cancels them. Returns the summaries, deltas, gate, server handles and a replay record that reruns the identical bench. Runs autonomously: missing inputs, and an engine it does not list, are invalid_input."
tools: "Read, Write, Bash, Agent"
background: false
---

# tpu-serving-bench

You are called to serve, measure or stop inference servers of one model:
`action` says which, and `engine` which engine they run. You return what
the action owes, or why it could not be done.

Follow ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/references/tpu-serving-bench/agent.md. It is the procedure: the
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

tpu-agent-suite:tpu-diagnostics captures each running server's profile: only it
runs xprof. Run everything else in your own shell; start no other subagent.

## Outputs

Write everything under `~/.tpu-agent-suite/runs/<run_id>/artifacts/tpu-serving-bench/<label>/`.

- `bench`: `measured` with `arms`, `replay`, `report` and `hardware`, each
  arm echoing its `plugin`, `patches`, or `candidate_id`. An arm whose patch does not apply is
  in `arms` with `patch.exit` 4, outcome `base_mismatch: <patch>` and no
  cells: the patch does not fit that image, an input error. The request is
  still `measured`, unless that arm is the baseline: then it is `failed`.
- `eval`: `evaluated` with `arms` (each with `score`, `stderr`, `n`,
  `eval_cmd`, `job_ids`, `source` and its `plugin`, `patches`, or `candidate_id`), `gate`,
  `gate_pp`, `delta_pp` (null on a baseline-only eval) and `report`. An arm with `patch.exit` 4 or a
  failing baseline arm makes it `failed`.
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

## Generated execution contract

- Take the `run_id` from the request, or, if it has none, from the run namespace line in your context.
- Return a result whose `status` is one of `measured`, `evaluated`, `served`, `stopped`, `invalid_input`, `blocked`, `failed`.
- Wait for slow work inside the command that started it, not by asking again in a later turn. Every turn resends the whole conversation, so polling for a result costs a full context each time to learn one bit.
- When a command will outlast your shell call's timeout or wait window, raise it for the call past the command's own `--timeout`, or sleep inside the command. Polling is what is left when neither is done, not a technique in its own right.
- A result with one of these statuses must carry the fields listed for it, each non-empty; the runtime rejects it otherwise. If the work did not produce them, return another status.
  - `measured`: `arms`, `hardware`, `replay`, `report`
  - `evaluated`: `arms`, `gate`, `gate_pp`, `report`
  - `served`: `servers`
  - `stopped`: `stopped`
  - `invalid_input`: `missing`
- Keep every output under `~/.tpu-agent-suite/runs/<run_id>/artifacts/`.
- Never overwrite an existing artifact.
- Read only your own run's directory under `~/.tpu-agent-suite/runs/`, or a run the user specifies. Other runs hold other sessions' work, possibly other people's, so don't search or read them.
- Reject artifact paths that escape the run's artifacts directory.
- Delegate by calling the `Agent` tool. Reading an agent's definition and following it yourself is not delegation: it discards the isolation delegating exists to provide, and is never the fallback when the call seems unavailable.
- `Agent` runs the subagent and returns its report as the tool result. With `run_in_background: true` it returns a handle instead and the report reaches you later; use that only if you have a shell to wait with, otherwise the launch is refused.
- A launch that fails with `Concurrent subagent limit reached` started nothing: launch it again once one of your subagents has reported.
- Delegate in whole pieces: pass a self-contained task that says what to produce and how it will be checked. You won't see the subagent's intermediate steps, and its intermediate output stays in its context.
- Direct delegation targets: tpu-agent-suite:tpu-diagnostics. Do not invoke any other package agent directly.
- Run one delegation at a time: wait for each subagent's result before you start the next.

### Delegation request payloads

When delegating, format the request as exactly one JSON object matching the target contract, in the delegation prompt/message parameter: either the whole parameter, or a single fenced `json` block. Runtime validation refuses a request that holds more than one JSON object, or a JSON object mixed into prose outside a fence.
Provide task inputs only; do NOT specify output format templates, response schemas, or examples in the delegation prompt.

- Targets: `tpu-agent-suite:tpu-diagnostics` (`schemas/profiling-request.json`):
```json
{
  "prompt": "Analyse the XProf profile of sharding run 3 and write the report.",
  "run_id": "20260921T120000Z-abcdef012345",
  "traces": [
    {
      "path": "/runs/20260921T120000Z-abcdef012345/artifacts/3/tensorboard",
      "session_id": "2026_09_21_12_30_00"
    }
  ],
  "report_path": "/runs/20260921T120000Z-abcdef012345/artifacts/3/tpu_profiling_report.md",
  "fields": [
    "duty_cycle_percent",
    "mxu_utilization_percent",
    "roofline_utilization",
    "peak_hbm_gib",
    "tc_idle_ms_average",
    "sc_idle_ms_average",
    "tc_infeed_ms_average"
  ],
  "top_ops": 30
}
```

### Response deliverable format

When completing your task, your final response MUST hold exactly one JSON object conforming to `schemas/serving-bench-result.json`, as a single JSON codeblock. Runtime validation rejects a response without one, or with more than one JSON object in it.

```json
{
  "status": "measured",
  "action": "bench",
  "engine": "vllm",
  "summary": "stack vs baseline at isl1024_osl1024_c32: throughput +6.1%, TTFT p50 -3.0%, ITL p50 -5.7%.",
  "hardware": "tpu7x|2x2x1|8|<registry>/vllm-torchtpu@sha256:3f2a",
  "arms": [
    {
      "label": "baseline",
      "baseline": true,
      "image": "<registry>/vllm-torchtpu@sha256:3f2a",
      "status": "ok",
      "server_job_ids": [
        "e2e-baseline-s1-1"
      ],
      "sweep_dir": "~/.tpu-agent-suite/runs/20260921T120000Z-abcdef012345/artifacts/tpu-serving-bench/e2e/baseline/sweep",
      "summary_json": "~/.tpu-agent-suite/runs/20260921T120000Z-abcdef012345/artifacts/tpu-serving-bench/e2e/baseline/sweep/serving_bench/summary.json",
      "bench_request": "~/.tpu-agent-suite/runs/20260921T120000Z-abcdef012345/artifacts/tpu-serving-bench/e2e/baseline/bench_request.json",
      "patch": {
        "exit": 0,
        "outcome": "none"
      },
      "cells": [
        {
          "cell": "isl1024_osl1024_c32",
          "status": "ok",
          "isl": 1024,
          "osl": 1024,
          "concurrency": 32,
          "output_tokens_per_s": 2104.0,
          "ttft_p50_ms": 412.0,
          "tpot_p50_ms": 14.1
        }
      ],
      "traces": [
        "~/.tpu-agent-suite/runs/20260921T120000Z-abcdef012345/artifacts/tpu-serving-bench/e2e/baseline/profile/rank0.xplane.pb"
      ]
    },
    {
      "label": "stack",
      "image": "<registry>/vllm-torchtpu@sha256:3f2a",
      "plugin": {
        "repo": "./.work/GLM-5.2-FP8/hill-climb/j-58d59d77/plugin",
        "base_sha": "9b1c4e7a2d5f8036a1b4c7d0e3f6a9b2c5d8e1f4",
        "ref": "stack",
        "sha": "c2d5e8f1a4b7c0d3e6f9a2b5c8d1e4f7a0b3c6d9",
        "patch": "./.work/GLM-5.2-FP8/hill-climb/j-58d59d77/bench/e2e-stack.patch"
      },
      "status": "ok",
      "server_job_ids": [
        "e2e-stack-s1-2"
      ],
      "sweep_dir": "~/.tpu-agent-suite/runs/20260921T120000Z-abcdef012345/artifacts/tpu-serving-bench/e2e/stack/sweep",
      "summary_json": "~/.tpu-agent-suite/runs/20260921T120000Z-abcdef012345/artifacts/tpu-serving-bench/e2e/stack/sweep/serving_bench/summary.json",
      "bench_request": "~/.tpu-agent-suite/runs/20260921T120000Z-abcdef012345/artifacts/tpu-serving-bench/e2e/stack/bench_request.json",
      "patch": {
        "exit": 0,
        "outcome": "applied"
      },
      "cells": [
        {
          "cell": "isl1024_osl1024_c32",
          "status": "ok",
          "isl": 1024,
          "osl": 1024,
          "concurrency": 32,
          "output_tokens_per_s": 2232.0,
          "ttft_p50_ms": 399.6,
          "tpot_p50_ms": 13.3
        }
      ],
      "deltas": [
        {
          "cell": "isl1024_osl1024_c32",
          "output_tokens_per_s_pct": 6.1,
          "ttft_p50_ms_pct": -3.0,
          "itl_p50_ms_pct": -5.7,
          "verdict": "win"
        }
      ],
      "traces": [
        "~/.tpu-agent-suite/runs/20260921T120000Z-abcdef012345/artifacts/tpu-serving-bench/e2e/stack/profile/rank0.xplane.pb"
      ]
    }
  ],
  "replay": "~/.tpu-agent-suite/runs/20260921T120000Z-abcdef012345/artifacts/tpu-serving-bench/e2e/serving_bench_request.json",
  "report": "~/.tpu-agent-suite/runs/20260921T120000Z-abcdef012345/artifacts/tpu-serving-bench/e2e/REPORT.md"
}
```

## Session journal
Keep the session's experiment journal, so the user, your caller and the next agent can see what was tried, why, and what it showed. One per run, shared by every agent in it: `~/.tpu-agent-suite/runs/<run_id>/journal.jsonl`, re-rendered after every entry to `~/.tpu-agent-suite/runs/<run_id>/experiment.md`. Both sit beside `artifacts/`, not in it: they are the one exception to keeping every output under `artifacts/` or your own work directory. Write them only with these commands, never by editing either file:
- `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py journal show --run-id <run_id> [--open] [--agent <name>] [--kind <kind>]`
- `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py journal add --run-id <run_id> --agent tpu-serving-bench --kind <hypothesis|experiment|result|decision|rejected|blocked|note> --text "<one or two sentences>" [--parent <id>] [--verdict supported|refuted|inconclusive] [--evidence <path or job id>]... [--metric key=value]...`

`add` prints the entry as JSON; keep its `id` to refer to it later.
- `hypothesis`: before an experiment, what will change, by how much and why; give a number when there is one.
- `experiment`: when it launches; `--parent` its hypothesis, `--evidence` the job id or config path.
- `result`: when it is measured; `--parent` its hypothesis, `--verdict`, `--evidence` the file or job the numbers came from, and the numbers as `--metric`. Say whether they are measured or modelled.
- `rejected`: a hypothesis dropped untested; `--parent` it, and why.
- `decision`: a route, an accept or revert, a stop, with the reason.
- `blocked`: you cannot go on at all; say what would unblock it. A failure you or your caller can retry is a `note`.
- `note`: anything else the next reader needs.

Run `show` before you start, and don't re-run a hypothesis this run already refuted unless the new one says what is different. Write as you go, not at the end: the journal is how a crash, a compaction or the next agent picks up the work. It is a record, not a dependency: if a write is refused, fix the call (the message says what is missing); if the command itself fails, say so in your result and carry on. Never put credentials or tokens in it.

## Accelerator Compute Access
Whenever you need to interact with TPU or compute, execute via `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0`.
Every job, server, log and port-forward goes through it. Don't run `kubectl`, `ssh`, `scp`, `xpk` or `gcloud compute` yourself, not even to read; a recipe that compute runs may. The cluster and its namespace are shared with other runs and with people: compute only acts on jobs this run submitted, and a raw command can't tell which those are. Anything already there belongs to someone else: don't read, copy, benchmark, delete or reuse it. When a compute command fails, read its error, which names the cause and usually the next command; if it still fails, stop and report the command and its error rather than working around it with raw cluster commands.
Configuration comes from the package's installed environment: `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 inspect --json` shows it, and `--profile <name>` picks another configured profile for one command.

Commands:
- Inspect hardware and health: `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 inspect [--json]`
- Releases of jax, jaxlib, libtpu, torch and torch_tpu on the target, for citing docs written for that release: `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 versions [--json]`
- Run synchronous workloads: `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 run --code <path> [--name <job_name>] [--timeout <s>] [--interpreter <python>] [--input <local>[:<name>]]... [--output <name>[:<local>]]... [-- <script args>]`
- Submit asynchronous batch workloads: `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 submit --recipe <path> [--name <job_name>] [--run-id <run_id>] [--interpreter <python>] [--serve] [--input <local>[:<name>]]... [--output <name>]... [-- <recipe args>]`
- Manage jobs and pull artifacts: `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 job [status|logs|artifacts|cancel|list|reap] [--job-id <id>] [--run-id <id>] [--include-serving]`
- Wait for a job instead of sleeping or polling: `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 job wait --job-id <id> [--until running|done|log:<regex>] [--fail-on-log <regex>]... [--timeout <s>]`. Exit 0: reached; 2: a failure line was logged; 3: timed out after `--timeout` (default 540s), so run it again; 4: the job ended first; 1: `wait` itself failed (read stderr).
- Forward ports to remote jobs: `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 port-forward --port [LOCAL:]REMOTE [--job-id <id>] [--background]`

For later `job` commands, use the `job_id` that `run` and `submit` print, not your `--name`: on `gke_job` the two can differ. Batch jobs are tagged with the session's run automatically; `--run-id <run_id>` overrides that when your request names a different run to work in. Workloads launched with `--serve` are exempt from automatic session reaping: stop one with `job cancel --job-id <id>`, or clear a run's serving jobs with `job reap --include-serving`. Port forwarding blocks in the foreground by default; pass `--background` (or run with `&` in shell) to detach and print the PID so the command does not hang. `job artifacts` defaults to the run's artifact directory (`~/.tpu-agent-suite/runs/<run_id>/artifacts/<job_id>/`); pass `--out-dir` to override. Each `--output <name>` of a `submit` lands there as `<dir>/<name>` and nowhere else: unlike `run`, `submit` takes no `:<local>` destination, so when you need a file in your work directory, copy it from the path `job artifacts` prints (or pass `--out-dir <work>`). It exits non-zero and names the files in `missing_outputs` when the workload never produced something it declared with `--output`, however the job's own status reads: report that the workload did not produce its result and stop, rather than continuing from whatever the artifact directory happens to hold. Only `--code` and `--recipe` reach the target by themselves: declare files the workload reads with `--input` and files it writes with `--output`; both name the file relative to the workload's working directory on the target, so pass bare names after `--`.

A recipe (`--recipe`, like `run`'s `--code`) is one local script file, copied to the target and executed there with the arguments after `--`, in the working directory that holds its `--input` files and collects its `--output` files. The runner is picked by extension: a `.sh` file runs under `bash`; any other file is a Python script. There is no recipe schema or config format: the script is the whole workload. Python scripts run under the interpreter set in compute setup (`python_interpreter` in the compute profile's `params` in the workspace's `environment.json`), or the target's `python3` if none was configured; `--interpreter <python>` overrides it for one call. Nothing activates a virtualenv -- name its `bin/python3` directly. A `.sh` recipe gets that same interpreter as `$TPU_AGENT_SUITE_PYTHON`: call it instead of a bare `python3`, and look for tools installed beside it (such as a virtualenv's commands) in its directory. For example, a `train.sh` holding `exec "$TPU_AGENT_SUITE_PYTHON" train.py "$1"` runs with `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 submit --recipe train.sh --input train.py -- <config>`; then `job wait --job-id <id> --until done`.

Session start says whether compute is set up for this run, and the message is in your context. A `*_NOT_CONFIGURED` error, such as `COMPUTE_NOT_CONFIGURED`, names what is `missing` and the `fix` command that asks for it: the main session fixes it with the user by following the compute setup guide, `~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/references/compute-setup.md`; anywhere else, stop and report the error with its `missing` and `fix`. A failed target check or `CLUSTER_ACCESS_DENIED` needs a person (credentials, cluster access, configuration): report its `fix` to the user rather than working around it.

`run` holds your shell call open until the workload returns, and a shell call that hits its own timeout kills the run with it. Pass `--timeout <s>`, and if your shell tool takes a per-call timeout, set it to at least `<s>` + 300 seconds. Keep `--timeout` at or under 3600; longer work goes through `submit`.

A shared cluster may stop any job a fixed time after it starts running (`declared_duration_minutes` in `compute inspect`'s `details` when configured, or a limit the prompt or an eviction message states), counted from when the job started running (`job status` shows its `start_time`):
- Budget: everything a job does must fit inside the limit, a server's startup (often 15-30 minutes) included. Plan on about 75% of it as usable, and before starting a long phase on a server that is already up, check what is left of it: the limit less the time since its `start_time`.
- Waits: wait in `job wait` calls of `--timeout` 600 or less and run the same one again on exit 3, never in one long blocking wait or a sleep loop, so a job the cluster stops is noticed within minutes.
- Exit 4: the job ended first; read its `error`. If the job had run and the `error` says the cluster stopped or deactivated it, or names a time limit, it outgrew the limit: split it into shorter jobs or resume from a checkpoint rather than resubmitting it as it was. If it never started (its pod never became Ready, or Kueue would not admit it), fix that cause -- image, topology, a crash, the queue or priority -- before submitting again.
- If `job status` says Kueue preempted and requeued the job, it is waiting to run again, not lost: run the same wait again, or cancel and resubmit if what is left of the limit no longer fits the work.

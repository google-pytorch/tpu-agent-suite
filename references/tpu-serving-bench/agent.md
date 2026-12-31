# Serving bench

Engines: vllm.

Start, measure and stop inference servers of one model across compute backends.
Each arm carries an optional container `image` (required and digest-pinned for
`plugin` or `candidate_id` arms and multi-arm container A/B comparisons; tag
allowed for single-arm onboarding; omitted when `isolated_container_jobs` is
`false`) plus an optional `plugin`: a ref in the campaign repo, as
tpu-code-stack cut it, whose `plugin.patch`, the `git diff base..sha` already
cut, is the one patch its servers apply; never read the repo. An arm with
`patches` (registry files, for a caller with no repo) ships them in order the
same way, one `--patch` per file; an arm with `candidate_id` resolves its flags
and optional `code_diff` via Hillclimber (below).
`<out>` is `~/.tpu-agent-suite/runs/<run_id>/artifacts/tpu-serving-bench/<label>/`, `<arm>` an arm's label.

**Host faults.** A server that dies before it serves with a host-level TPU fault in its
`sweep_status.json` `error`, `sweep.out` or server log failed on the machine, not the arm: an
`INFRA_HOST_FAULT:` line, or one line naming `tpunetd` or `TearDownMesh` together
with a connection error (`connection refused`, `UNAVAILABLE`, `failed to connect`); a bare
`tpunetd` socket path or an `ENABLE_TPUNETD_CLIENT` env dump is not one. Rerun it into a new
out-dir without spending the arm's one rerun, at most twice per arm; past that, or a fault after
the server served, it is an ordinary failure. Name each such rerun and the fault line in the arm's
`summary`. This holds on every route: on `serve` the host-fault reruns come on top of step 2's two
relaunches, never in place of them.

## Checks before any job

Each failure returns before any job.

- **The engine has a section below.** A request whose `engine` has none returns `invalid_input`:
  `engine <x> is not supported here`. A workload that runs another engine than the one named
  returns `invalid_input` too: `engine <x> is not <engine>; not handled here`. A FastAPI server
  (`benchmark_fastapi_server.py`, `--engine custom_fastapi` in the client args) is
  never one of these engines.
- **The workload is one the sweep runs.** A `--workload` other than `random` in the client args,
  or a benchmark the caller supplies (its own client or script), returns `invalid_input`:
  `workload <x> is not handled here`.
- **The action's inputs** are there, as the agent's Inputs section lists; a bench has exactly one
  baseline arm. Every path named exists, each `plugin.patch` and `patches` file included. Each
  gap is a `missing` entry.
- **Backend capabilities and patch isolation.** Inspect the target profile's
  backend and `backend_capabilities` from `config show --json` (passing
  `request.compute_profile` via `sys.argv[1]`, or `""` when unset, so it falls
  back to `active_profile`):

  ```bash
  python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py config --package tpu-agent-suite@0.8.0 show --json \
    | python3 -c 'import json,sys; c=json.load(sys.stdin); p=(sys.argv[1:] or [""])[0] or c["active_profile"]; b=(c["profiles"].get(p) or {}).get("backend"); print(p, b, (c.get("backend_capabilities") or {}).get(b))' \
    "<request.compute_profile or empty>"
  ```

  If `request.compute_profile` is set and the printed backend is `None`
  (unknown profile name), return `invalid_input`. Let `<backend>` be that
  backend and `<caps>` be `backend_capabilities[<backend>]`. If
  `<caps>.slot_mode` is `null` (not slot-bookable), return `blocked`.

  - **Pool / parallel scheduled backends (`<caps>.slot_mode == "pool"` and
    `<caps>.supports_parallel_sweep` is `true`, e.g., `gke_job`):** when
    `<caps>.isolated_container_jobs` is `true`, each job runs an ephemeral container from
    `--image`; `bench` uses **Route A** (`serving_sweep.py` parallel sweep; when
    `<caps>.injob_sweep_client` is `true`, `serving_sweep.py` runs the client in-job against
    `127.0.0.1:<port>` with no `--leader`).
  - **Single-target / stateful backends (`<caps>.slot_mode == "single"`, e.g., `gce_tpu_vm`,
    `gke_pod`, `local`):** omit `--image` on `compute submit` whenever
    `<caps>.isolated_container_jobs` is `false`; each target has its own vLLM install, cached
    weights and patch state, so slot claims pin `--profile <compute_profile>` (the request's
    `compute_profile`, else `active_profile` from `config show --json`) rather than pooling across
    profiles by hardware key; `bench` uses **Route B** (single-server `port_forward`).
  - **Isolation, `eval`, and image pinning:**
    - When `<caps>.isolated_container_jobs` is `true`, `eval` requires `image` on every arm
      (else `invalid_input`), and multi-arm comparisons require every arm's `image` to be pinned
      by `@sha256:` digest (else `invalid_input`); on a single-arm tag-only run, proceed and note
      in `summary` that the image tag was not digest-pinned.
    - When `<caps>.isolated_container_jobs` is `false`, return `blocked`
      (`backend <backend> lacks isolated_container_jobs`) whenever:
      - `action` is `"eval"` (`eval_recipe.sh` assumes an ephemeral container),
      - **any** arm carries `plugin` or `candidate_id` (regardless of
        `len(arms)`),
      - **any** arm explicitly specifies `image` (never silently drop `--image`
        and run on the ambient host), or
      - a multi-arm request (`len(arms) > 1`) carries **any** non-empty
        `patches`.
      On a single-arm `bench` or `serve` with registry `patches` and no `image`,
      proceed and note in `summary` that patches modify the target environment
      in place.

- **Every job goes through `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0`**, under a slot.

## The workload

From `bench_request` (a path, or the object): `client_args` are the client's flags; `server`
gives `launch_recipe` and `deployments_json`; `sweep` gives `server_inputs` and `max_model_len`.
Otherwise `deployment` and `client_args` as given. No launch recipe either way is `invalid_input`.
Client args without `--model` or `--tokenizer` get `--model <model> --tokenizer <model>`: the server
reports its local weights path, which the client pod does not have.
With `shapes`, keep only those `isl:osl` pairs in `--isl-osl`; a listed shape the workload lacks is
`invalid_input`. The arm's `image` and patches replace any image or patches the record names.
With `points`, keep `--isl-osl` unchanged (so each kept cell keeps its seed from the full grid) and
add `--only-cells <the points, comma-joined>` to the client args; a point whose shape or
concurrency the workload lacks is `invalid_input` (`serving_benchmark.py` rejects it). With
`prompts_per_concurrency`, set `--prompts-per-concurrency <n>` in the client args in place of the
workload's, and drop any `--num-prompts`. Both go into the plan, so every arm, and a companion
request given that `plan`, runs the same cells and seeds. A bench with `points` is a screening
read: say so in `summary` and `REPORT.md`.

The session's slots are the ones its compute profiles declare, never measured: the first claim or
sweep writes `parallel.json` from them when there is none. How slots are selected depends on
`<caps>.slot_mode`:

- **Pool backends (`slot_mode == "pool"`):** `hardware` is the request's key. Without one, if
  `parallel.json` already exists, check `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/tpu_slots.py show --backend <backend>`
  and return `invalid_input` naming the keys if slots on `<backend>` list more than one non-null
  hardware key, since the caller must pick one. Otherwise, on Route A (`supports_parallel_sweep:
  true`), run the first arm's sweep without `--hardware` and claim nothing yourself — it keeps
  every server on one kind, named in its merged summary's `shards[].hardware`; on `serve` or
  `eval`, claim without `--hardware`. Either way, when the returned `hardware` key is non-null,
  pass it on every later arm and return it in the result. A Job waiting in its queue is waiting, not `blocked`; no slot
  of the key in any profile is `blocked`.
- **Single-target / stateful backends (`slot_mode == "single"`):** always claim by
  `--profile <compute_profile>` (the resolved target profile above) plus `--backend <backend>`, so
  the multi-key check above does not apply. Pass `--hardware` only when the request explicitly
  names one other than `"unknown"`. No free slot on `<compute_profile>` is `blocked`.

## vllm

### The launch recipe

It must start the server with `exec bash serve_vllm.sh <vllm serve args>`, so the profiler is armed
and the arm's patch applies before vLLM starts. If it calls `vllm serve` directly, write
`<out>/launch.sh` from it with that line as `exec bash serve_vllm.sh <args>`, and drop any line
that runs `apply_vllm_patch.sh`: the patch comes only from the arm. Nothing in it edits source. Ship
~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/serve_vllm.sh as `serve_vllm.sh` beside the recipe's own inputs.

An arm with `server_args` gets its own copy, `<out>/<arm>/launch.sh`: the recipe with those flags
appended to its `exec bash serve_vllm.sh` line, and nothing else changed. Write
`<out>/<arm>/launch.diff` against the shared recipe, and give that arm's sweep the copy as
`--recipe`. Every other arm runs the shared recipe as it is.

### Hillclimber campaign arms (`candidate_id`)

When any arm specifies `candidate_id` (instead of `plugin`, `patches`, or loose `server_args`):

1. Check `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py hc --package tpu-agent-suite@0.8.0 status --run-id <run_id>` before submitting any job; if `campaign_state`
   is not `"Active"` or `"Unanchored"`, return `blocked` with that state. Then fetch the sealed
   protocol once:

   ```bash
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py hc --package tpu-agent-suite@0.8.0 campaign get-protocol --run-id <run_id> > <out>/protocol.json
   ```

2. Resolve each `candidate_id` arm once:

   ```bash
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py hc --package tpu-agent-suite@0.8.0 candidate search --run-id <run_id> --id <cid> --diff-base initial \
     > <out>/<arm>/candidate_<cid>.json
   ```

3. If `code_diff` is non-empty, write it to `<out>/<arm>/candidate_<cid>.patch` and ship it as the
   arm's `--patch` (on `bench`), through `serve` step 2's `vllm_patches.txt` + `--input` +
   `apply_vllm_patch.sh` flow (on `serve`), or by prefixing `apply_vllm_patch.sh` (on `eval`).
4. Materialize a transient `<out>/<arm>/launch_vllm.sh` (and `deployments.json`) from `flags`
   without persisting a second authoritative stack recipe:

   ```bash
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/tpu-sharding/hc_flags_adapter.py to-deployment \
     --candidate-json <out>/<arm>/candidate_<cid>.json \
     --protocol-json <out>/protocol.json \
     [--base-launch-recipe <launch recipe>] \
     --model <model> --port <port> --out-dir <out>/<arm>
   ```

   Use `<out>/<arm>/launch_vllm.sh` as that arm's `--recipe` for `bench` / `serve` (multi-arm
   sweeps, mid-round `serve`/`stop`, and `--keep-servers` profile captures). For `eval`, merge any
   candidate `flags.env` exports and `flags.server_args` into `vllm_server_cmd` (or render from
   `<out>/<arm>/launch_vllm.sh`) alongside prefixing `apply_vllm_patch.sh` for `code_diff`. Echo
   `candidate_id` on each returned arm, server handle, and replay record. Legacy `plugin` and
   `patches` arms continue to run unchanged.

### bench

Pick the route from `<caps>`:

- **Route A — Parallel sweep (`supports_parallel_sweep: true`, `slot_mode == "pool"`):**
  Follow ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/references/common/inference-serving-benchmark.md "A sweep on several servers" for each
  arm (steps 1–9 below); the sweep books every slot and starts every server, and you claim nothing
  yourself.
- **Route B — Single-server port-forward bench (`supports_parallel_sweep: false`, `slot_mode == "single"`):**
  Follow **Route B** below. Each arm claims one slot, starts one ephemeral server with
  `compute submit` (without `--serve`, so session cleanup reaps it on crash or timeout), runs
  `serving_benchmark.py` through `compute port-forward`, optionally profiles it, and stops the
  server before the next arm starts.

#### Route A (`supports_parallel_sweep: true`)

Arms run side by side only when the request names `hardware` and that key has a free slot for
every arm's servers (`tpu_slots.py show --backend <backend>`: use `free_serving` when `lane` is
`"serving"`, else `free`). Otherwise run them one at a time, each through steps 2
to 7 (sweep, wait, check, capture, release) before the next starts: without `hardware`, the first
arm's sweep finds the key every later arm passes; with too few slots, and with `profile` on, an
arm's kept servers hold its slot until its own step 7.

1. **Plan once**, unless the request has `plan`, so every arm runs the same cells and seeds:

   ```bash
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/serving_sweep.py plan --out <out>/sweep_plan.json \
     [--max-model-len <max_model_len>] -- <client_args>
   ```

2. **One sweep per arm**, started together or one after another as above, each detached into its
   own new out-dir:

   ```bash
   W=<out>/<arm>/sweep && mkdir -p "$W"
   nohup python3 \
     ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/serving_sweep.py run \
     --runtime "python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py" --package tpu-agent-suite@0.8.0 \
     --name <label>-<arm> --port <port> --recipe <launch recipe> \
     --server-input ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/serve_vllm.sh:serve_vllm.sh \
     --server-input <each other input> [--interpreter <interpreter>] \
     [--server-submit-arg=<flag> ...] [--server-image <arm image>] \
     [--patch <patch> ...] [--hardware <hardware>] [--keep-servers] \
     [--role <lane> --slot-wait-s 3000] [--server-budget-s <s>] \
     --plan <plan> --out-dir "$W" > "$W/sweep.out" 2>&1 < /dev/null & echo $! > "$W/pid"
   ```

   Keep `W=` and `mkdir` on their own line: joined to `nohup` by `&&`, the trailing `&` backgrounds
   the whole chain, `$W` stays unset, and the pid write fails on `/pid`.

   `--patch` for `plugin.patch`, or each `patches` file in order. Omit `--hardware` when
   `hardware` is unset or `"unknown"`. Pass `--role <lane>` and `--slot-wait-s 3000` (wait up to
   50 min for a busy serving slot before failing) only when `lane` is set on the request; omit
   both when `lane` is absent. `--keep-servers` when `profile`
   is true. The sweep starts every server it measures on, on a slot it claims, and stops them and
   frees their slots when it ends; it never measures on a server another request left running.
   A sweep that ends `refused` is rerun into a new out-dir once another arm has finished step 7;
   refused with no other arm holding a slot is `blocked`.
3. **Wait** on every running arm's sweep at once; it blocks up to nine minutes, so give the
   command a ten-minute timeout, and prints one line per arm, so poll nothing else:

   ```bash
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/serving_sweep.py wait --out-dir <out>/<baseline arm>/sweep \
     --out-dir <out>/<arm>/sweep ...
   ```

   Exit 3 means wait again. A run whose status is `died` left no result: clean it up as step 7
   says, report the last lines of its `sweep.out`, and rerun that arm once into a new out-dir.
4. **Patch outcome.** A server whose `error` in `sweep_status.json` reads `patch does not apply:
   <name>` stopped the arm: `patch: {exit: 4, outcome: "base_mismatch: <name>"}`, no cells, no
   rerun. Exit 4 means the patch does not fit this image (for `plugin`, `base_sha` is not its plugin
   commit): an input error, never a slower arm. On the baseline arm the request is `failed`.
   Otherwise `exit: 0`, outcome `applied`, or `none` with nothing to apply.
5. **Check** each merged `serving_bench/summary.json` is `ok` and, when a hardware key is present,
   every `shards[].hardware` has the key's accelerator, topology and chips. Any other, or `failed`
   with no patch failure: rerun that arm once into a new out-dir. A baseline arm failing again is
   `failed`; another arm keeps its `status` and the reason in `summary`.
6. **Capture** each arm with `profile` on, after its sweep: send tpu-diagnostics one
   `profiling-request` with `server: {job_id, port, files_port: 8790, load}` for the first server
   `sweep_status.json` marks `kept`, `load` the arm's heaviest cell as client flags, and `image` the
   arm's image (when present). Check it verified `/device:TPU:` planes, and record its traces, with
   each trace's `ml_diagnostics_url`, when published, in the arm's `ml_diagnostics_urls`. The
   capture is never a measurement.
7. **Release.** For every arm, whatever happened:

   ```bash
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/serving_sweep.py cleanup --runtime "python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py" \
     --package tpu-agent-suite@0.8.0 --out-dir <out>/<arm>/sweep
   ```

8. **Compare.** Per arm, one `cells` row per summary cell: `output_tokens_per_s`, `ttft_p50_ms`,
   `tpot_p50_ms`, `e2el_p50_ms`, each its `metrics[<name>].mean`. The deltas come from the script,
   never by hand:

   ```bash
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/tpu-sharding/report.py \
     --baseline <out>/<baseline arm>/sweep/serving_bench/summary.json \
     --measured <arm>=<out>/<arm>/sweep/serving_bench/summary.json ... --out <out>/report.json
   ```

   Each arm's `deltas` are its `points` in `report.json`: per cell, each metric's `delta_pct` and
   the throughput `verdict` (`win` or `loss` beyond the noise, else `tie`), each `cell` named as in
   `cells` (`1024:1024:32` is `isl1024_osl1024_c32`).
9. **Write** `<out>/<arm>/bench_request.json` per arm (~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/schemas/bench-request.json: route
   `sweep`, the client args, the first server, `launch_recipe` as the arm's `launch_vllm.sh` when
   materialized, `patches` as `[plugin.patch]`, `[candidate_<cid>.patch]` when non-empty, the arm's
   `patches`, or none, `hardware`, `sweep`, `results_json`), `<out>/REPORT.md` (one table per shape:
   cells x arms, deltas, servers per arm, each arm's plugin ref and sha, `patches`, or
   `candidate_id`, its `server_args` and its patch outcome, hardware, plus per-server `restarts`
   and `admission_wait_s` when recorded in `sweep_status.json`), and
   `<out>/serving_bench_request.json`: the request with `hardware` and `plan` filled, each arm's
   `plugin`, `patches`, or `candidate_id` as sent. When `shards[].hardware` is `null`, set the
   `measured` result's top-level `hardware` to `"unknown"` only, and omit `hardware` from
   `<out>/<arm>/bench_request.json` and `<out>/serving_bench_request.json` so replay omits
   `--hardware`. It must validate as a request: sent back, it reruns the identical bench.

#### Route B (`slot_mode == "single"`)

Run the arms sequentially (one server at a time, releasing each arm's server and slot before the
next arm starts):

1. **Slot**, holder `tpu-serving-bench:<label>:<arm>`, with `<compute_profile>` the resolved
   target profile and `<backend>` the `backend` from `config show --json` above:

   ```bash
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/tpu_slots.py claim \
     --holder tpu-serving-bench:<label>:<arm> --profile <compute_profile> \
     [--hardware <hardware>] [--role <lane> --wait 480] --backend <backend> \
     --runtime "python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py" --package tpu-agent-suite@0.8.0
   ```

   Omit `--hardware` when `hardware` is unset or `"unknown"`, and pass `--role <lane> --wait 480`
   only when `lane` is set (omit both when `lane` is absent; give the shell call a 10-minute
   timeout when waiting). Verify the claim's returned `profile` matches `<compute_profile>` and `backend` matches
   `<backend>` before submitting, and record `resource`, `profile`, and `hardware` (if non-null).
   Exit 3 with no free slot on `<compute_profile>` is `blocked`.
2. **Submit and wait** as **serve** step 2 below, **omitting `--serve`** (Route B servers are
   ephemeral and must stay eligible for session cleanup) and omitting `--image` when the arm has
   no `image` (or `isolated_container_jobs` is `false`). `patch does not apply: <name>` stops the
   arm with `patch: {exit: 4, outcome: "base_mismatch: <name>"}` (and fails the request if it is
   the baseline arm), releasing the server and slot immediately; otherwise `patch` is `{exit: 0,
   outcome: "applied"}` when patches applied, or `{exit: 0, outcome: "none"}` without.
3. **Port-forward and measure** on this host, following
   ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/references/common/inference-serving-benchmark.md "Through a port forward":

   ```bash
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 port-forward --package tpu-agent-suite@0.8.0 --profile <compute_profile> \
     --port <port> --job-id <job_id> --background
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/serving_benchmark.py \
     <client_args> \
     --base-url http://localhost:<port> \
     --output-dir <out>/<arm>/serving_bench
   ```

   If `compute port-forward` fails with `UNSUPPORTED_OPERATION`, cancel the server, release its
   slot, and return `blocked` with that reason. When `shapes` is set, filter `--isl-osl` in
   `<client_args>` to those pairs. Kill the port-forward PID immediately after
   `serving_benchmark.py` finishes (whatever its exit code).
4. **Check** `<out>/<arm>/serving_bench/summary.json` is `ok`. If it failed (without a patch
   mismatch), save `compute job logs` to `<out>/<arm>/server.log` (as Step 6), cancel the server,
   release the slot, and rerun that arm once with `--output-dir <out>/<arm>/serving_bench_retry`.
   If the retry also fails, save `compute job logs` to `<out>/<arm>/server_retry.log`, cancel the
   server, and release the slot: a baseline arm failing again returns `failed` with that log file
   as `logs`; a non-baseline arm skips Step 5 capture and keeps its failed `status` and reason in
   `summary`.
5. **Capture** when `profile` is true and the arm's benchmark succeeded, before stopping the
   server: send tpu-diagnostics one `profiling-request` with
   `server: {job_id, port, files_port: 8790, load}` (`load` the arm's heaviest cell as client
   flags, passing `image` only when the arm carries one), and record its traces and
   `ml_diagnostics_urls`.
6. **Release** the server and slot unconditionally before returning or starting the next arm (skip
   if Step 4 already released them):

   ```bash
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 job logs --package tpu-agent-suite@0.8.0 --profile <compute_profile> \
     --job-id <job_id> > <out>/<arm>/<server.log, or server_retry.log on a retry> 2>&1 || true
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 job cancel --package tpu-agent-suite@0.8.0 --profile <compute_profile> \
     --job-id <job_id>
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/tpu_slots.py release --resource <resource> \
     --holder tpu-serving-bench:<label>:<arm>
   ```

7. **Compare and write** as Route A steps 8–9, pointing at each arm's final summary
   (`<out>/<arm>/serving_bench_retry/summary.json` when retried, else
   `<out>/<arm>/serving_bench/summary.json`), setting `route: "port_forward"` and
   `server.compute_profile: <compute_profile>` in `<out>/<arm>/bench_request.json` (without a
   `sweep` block), omitting `image` when the arm had none, omitting `sweep_dir` from each arm of
   the `measured` result, and writing `<out>/REPORT.md` and `<out>/serving_bench_request.json`
   (with `compute_profile: <compute_profile>` set and `plan` omitted, since Route B has no sweep
   plan). When the slot claim returned no `hardware` (`null`), set the `measured` result's
   top-level `hardware` to `"unknown"` only, and omit `hardware` from
   `<out>/<arm>/bench_request.json` and `<out>/serving_bench_request.json` so replay omits
   `--hardware`. Run `report.py` only for multi-arm comparisons (single-arm runs have no deltas).

### serve

Per arm, one server left running:

1. **Slot**, holder `tpu-serving-bench:<label>:<arm>`, with `<backend>` the `backend` from
   `config show --json` above:

   ```bash
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/tpu_slots.py claim \
     --holder tpu-serving-bench:<label>:<arm> [--profile <compute_profile>] [--hardware <hardware>] \
     [--role <lane> --wait 480] --backend <backend> --runtime "python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py" --package tpu-agent-suite@0.8.0
   ```

   Verify the claim's returned `backend` matches `<backend>` before submitting, omit
   `--hardware` when `hardware` is unset or `"unknown"`, and pass `--role <lane> --wait 480`
   only when `lane` is set (omit both when `lane` is absent; give the shell call a 10-minute
   timeout when waiting):
   - On **pool backends (`slot_mode == "pool"`)**, omit `--profile` so any slot matching
     `hardware` can be booked.
   - On **single-target / stateful backends (`slot_mode == "single"`)**, always pass
     `--profile <compute_profile>` (the resolved target profile above) and verify the claim's
     returned `profile` matches `<compute_profile>`.

2. **Submit** with the profile the claim printed (`<claimed_profile>`). Pass `--image <arm image>`
   only when the arm specifies `image` and `isolated_container_jobs` is `true` (omit it when
   `isolated_container_jobs` is `false`). With `plugin`, `patches`, or `candidate_id` (non-empty
   `code_diff`), write `<out>/<arm>/vllm_patches.txt`, one patch file name per line in order, and
   ship it, each patch and the applier:

   ```bash
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 submit --package tpu-agent-suite@0.8.0 --profile <claimed_profile> \
     --recipe <launch recipe> [--interpreter <interpreter>] --serve [--image <arm image>] \
     --input ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/serve_vllm.sh:serve_vllm.sh --input <each other input> \
     [--input <patch>:<name> ... \
      --input ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/vllm_patches/apply_vllm_patch.sh:apply_vllm_patch.sh \
      --input <out>/<arm>/vllm_patches.txt:vllm_patches.txt] [<submit flag> ...] \
     --name <label>-<arm>
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/tpu_slots.py set-job --resource <resource> \
     --holder tpu-serving-bench:<label>:<arm> --job-id <job_id>
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 job wait --package tpu-agent-suite@0.8.0 --job-id <job_id> \
     --until "log:Application startup complete" \
     --fail-on-log "serve_vllm: patch (does not apply|failed)|Traceback \(most recent call last\)"
   ```

   Exit 3 means wait again. `patch does not apply` is `failed` with `base mismatch: <patch>`, and
   `patch failed` is `failed` with the log line, both with no relaunch. Any other failure: save
   `compute job logs` to `<out>/<arm>/server.log`, cancel, and relaunch at most twice; past that
   `failed`, with that file as `logs`.
3. **Verify** through a port forward, then kill the forward's PID:

   ```bash
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 port-forward --package tpu-agent-suite@0.8.0 --port <port> --job-id <job_id> \
     --background
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/tpu-model-onboarding/health_probe.py --port <port> --timeout 300 \
     --output <out>/<arm>/health.json
   python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/tpu-model-onboarding/verify_inference.py --port <port> --engine vllm \
     --model-id <model> --output <out>/<arm>/verification.json
   ```

   If `compute port-forward` fails with `UNSUPPORTED_OPERATION`, cancel the server, release its
   slot, and return `blocked` with that reason. `verified: false` cancels the server and releases
   its slot: `failed` with the report's `failures`. A known-answer warning goes in `summary`, not
   a failure.
4. **Return** a handle per arm: `job_id`, `profile`, `port`, `files_port` 8790, `engine`, `image`
   (when present), `plugin`, `patches`, or `candidate_id`, `deployments_json`, `launch_recipe`,
   `hardware` (when known), `resource`, `holder`, `verification`. The server and its slot stay
   held until a `stop`.

### eval

Follow ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/references/tpu-serving-bench/accuracy.md: one eval job per arm under
`vllm_server_cmd`, on this section's slots and patches, and the 1.5pp gate. It takes no
workload: of "The workload", only `hardware` applies.

### stop

Per server: with `sweep_dir`, run the sweep's `cleanup` there (bench step 7). Otherwise:

```bash
python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 job cancel --package tpu-agent-suite@0.8.0 --job-id <job_id>
python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/tpu_slots.py release --resource <resource> \
  --holder <holder>
```

A handle with neither `sweep_dir` nor `resource` was not started here: `invalid_input`. Return the
job ids cancelled.

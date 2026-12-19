---
description: The hill-climb on one served job whose engine both benches list (today vllm), run by tpu-agent. Microbenchmark the job, have its gaps ranked with hypotheses, review them, test each as a branch of the pinned image's plugin history, and confirm the stack with an end-to-end serving bench and an accuracy check, delegating every microbenchmark, serving bench, profile, floor, kernel, code change and review.
# The serving lane gates its arms with arm_preflight and judges them with
# arm_verdict, which import serving_analysis gates and limits.
scripts:
- scripts/common/oom_signatures.py
- scripts/common/tpu_slots.py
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
- scripts/tpu-sharding/serving_analysis/__init__.py
- scripts/tpu-sharding/serving_analysis/gates.py
- scripts/tpu-sharding/serving_analysis/limits.py
- scripts/tpu-sharding/stack_recipe.py
- scripts/accuracy-check/accuracy_gate.py
references:
- references/tpu-agent/hill-climb/LEDGER-TEMPLATE.md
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
- tpu-code-stack
- tpu-sharding
---

# Hill-climb

One served job in, one end-to-end-verified stack of wins out. Follow this when the user asks to
close the gaps on a job, once query understanding has confirmed the plan. From then on it is an
autonomous loop: it never asks the user and never ends on its own. Step 8 starts the next round;
only `blocked` stops it.

```
0. baseline      tpu-forward-bench: the job twice on the pinned image
1. triage        tpu-performance-optimization: floors, ranked gaps, hypotheses
1b. serving      tpu-sharding: up to 3 serving and layout candidates from served traces
                 and triage's flag-env hypotheses, vetted by the same rules
2. the list      the serving candidates, then the ranked gaps and their hypotheses → the ledger
3. review        the hypotheses → tpu-critical-review, before any TPU spend
4. each row      serving: gate all → one multi-arm serving bench → keep the best; gap: dig → test → A/B → stack or stop
5. combine       tpu-forward-bench: the stack vs the last verified stack → projected served gain
6. E2E           tpu-serving-bench: the stack alone, against the last verified stack's numbers
7. accuracy      tpu-serving-bench eval: the stack on mmlu_pro, against the recorded score
8. image         tpu-code-stack: push the stack as the next campaign's image
```

You run the shell steps below and write the ledger; everything else goes to a subagent. Every
microbenchmark goes to {{agent:tpu-forward-bench}}, every server and serving benchmark to
{{agent:tpu-serving-bench}}, the ranking and hypotheses to {{agent:tpu-performance-optimization}}, every serving-configuration
and layout candidate (env, vLLM flags, TP / DP / EP / DCP / PCP) to
{{agent:tpu-sharding}},
all XProf to {{agent:tpu-diagnostics}}, every later floor to {{agent:tpu-roofline}}, every kernel
to {{agent:tpu-pallas}}, every other plugin code change to {{agent:tpu-code-arm}}, every git action
on the campaign repo to {{agent:tpu-code-stack}} with `caller: hill-climb`.

## Start

Check these before step 0, in order; each failure stops `blocked` with the reason, before any job.

0. **The source is a finished job id**, or the server job of a baseline this session onboarded:
   its tpu-serving-bench baseline arm's server (`server_job_ids`, first entry) is the job id, its
   `summary_json` the entry baseline and `bench_request` the workload, and onboarding's
   `output_files` (`deployments_json`, `launch_recipe`) the recipe. tpu-forward-bench derives its
   plan from the job, so a local onboarding directory with no job id stops
   `blocked: the hill-climb needs a finished job id to start from`.
1. **The engine is explicit.** Read it from the source, never assume it: `deployments.json`
   `engine`, a `bench_request`'s `--engine`, the inventory's `engine`, else the recipe's server
   command (`vllm serve` is `vllm`). Record it in the ledger's setup block and pass it as `engine`
   on every tpu-forward-bench and tpu-serving-bench request. None found, or one either request
   schema's `engine` does not list (today both list only `vllm`), stops
   `blocked: engine <x> is not supported by the hill-climb's benches`.
2. **The backend has `isolated_container_jobs: true`.** Each job is a fresh container from the
   pinned image, so a patch in one arm never reaches the next. Read the active profile's `backend`
   and `backend_capabilities[backend]` from `config show`:

   ```bash
   {{runtime}} config --package {{package_tag}} show --json
   ```

   Require `backend_capabilities[<active backend>].isolated_container_jobs` to be `true`; otherwise
   stop `blocked` naming the backend and missing capability. Read only; it starts nothing. No source edits, no xprof CLI, no raw XPlane reads, no floors.
3. **An earlier ledger exists** at `./.work/<MODEL_DIR>/hill-climb/<job-id>/ledger.md`: go to
   **Resume**. Otherwise create it from {{reference:tpu-agent/hill-climb/LEDGER-TEMPLATE.md}}.
4. **A served baseline that holds its profile's only slot.** Run this before check 5 (`tpu-forward-bench`
   adapter validation) and before `tpu-code-stack` `init`, since both can claim a TPU slot. When the
   source is a baseline this session onboarded and its `serve` is still up, read the session's slots:

   ```bash
   python3 {{script:common/tpu_slots.py}} show --run-id <run_id>
   ```

   When **that serve's profile** has no free slot left (fewer than 2 slots on that profile, even if
   another profile in the workspace has slots), the running server holds the only slot on its
   hardware: adapter validation, `tpu-code-stack`'s probe, or step 0 would stop `blocked` (or claim
   a different profile's hardware) before step 1b ever stops the server. Take round 1's serving
   capture on that running server now (`tpu-diagnostics` attaches to the server without claiming a
   TPU slot): compute step 1b's target points (item 1) and run its round-1 capture (item 2). When
   `tpu-diagnostics` returns `reported` with `traces` (a capture), save `serving/capture-r1.result.json` with its capture key
   in the setup block. Whatever it returns (`reported`, `failed`, `needs_input` or `invalid_input`), **always
   stop the server** (`tpu-serving-bench` `action: stop` with the `servers` the serve returned)
   before check 5 so the profile's slot is free. Step 1b reuses a recorded capture (status `reported`, with `traces`) when
   its key matches the stack's after step 0, and serves and captures again otherwise. When that
   profile still has a free slot (`>= 2` slots on that profile), leave the server up for step 1b.
5. **The model has a microbenchmark adapter:** model-specific, else generic, else written per
   'When no adapter fits' ({{agent:tpu-forward-bench}} does this). Only an unreviewed adapter that
   fails validation stops a standalone climb, with the `blocked` reason tpu-forward-bench returns.
   When invoked for an onboard-and-optimize session and `tpu-forward-bench` returns
   `blocked` here, stay inside this climb with the same `LEDGER-TEMPLATE.md` ledger,
   `tpu-code-stack` init/branching, **Resume**, and review/accept rules, but run in **serving-bench
   fallback mode**: skip microbenchmark-only Steps 0, 1, 4.1, and 5, reuse the source job's saved
   served baseline numbers (`summary.json`) and `tpu-diagnostics` traces/`sol_gaps` (analyzing the
   saved traces with `sol_context` if `sol_gaps` is not yet present — no live baseline server is
   needed) (`>= 2%` E2E) to seed Step 2 (`## The list`) directly, and run each Step 4.4 A/B
   (`stack` vs `hyp/<rank>-<slug>`) as a served plugin-arm A/B via {{agent:tpu-serving-bench}}
   before Steps 6–7 (using Step 6's `sol_gaps` refresh to seed any next round). Serving-flag /
   precision arms never substitute for code/kernel gaps: once the winning serving flags settle,
   initialize `tpu-code-stack` and attack open `"code"` / `"kernel"` rows in `## The list` via
   `tpu-code-arm` / `tpu-pallas` before running Steps 6–7.

Record at start: the source job, the model, the engine, the session `run_id`, the pinned image
(from `profile_hardware` / `compute.params.image` or `docker_image`, by digest), and, for the vllm engine, the campaign repo: send
{{agent:tpu-code-stack}} `init` with `repo` `/workspace/vllm-torchtpu` when that directory is
on this host (a copy of the pinned image's plugin, edited and stacked in place), else
`./.work/<MODEL_DIR>/hill-climb/<job-id>/plugin`, the pinned image and the profile. Record its
`plugin` as the stack and its `worktree`. `blocked` stops `blocked: <reason>`.
Record the accuracy `config` too, `<model>-<quant>-<sharding>` from the source, and whether
{{agent:tpu-serving-bench}}'s `eval` has a baseline for it. None is not a stop: step 7 then sends
a baseline arm too, and its score becomes that config's baseline.

The session's TPU slots are the ones the pool-mode profile declares in its `slots` param (one when
unset); the first delegate to claim a slot opens them. After step 0, record their count in the
ledger's setup block:

```bash
python3 {{script:common/tpu_slots.py}} show --run-id <run_id>
```

## The loop

```
while ledger.step != blocked:
    read the ledger; re-read the section "Re-read next" names
    do the next action
    write the ledger: artifacts, job ids, slots, request and result paths, verdict, next action,
    section to re-read
```

- **The ledger is the state.** Never trust memory of earlier turns; the run will be compacted.
  Write it after every artifact: a job id, a slot, a digest, a verdict. A number goes in only with
  the job id behind it.
- **Microbenchmarks.** Each is one `forward-bench-request`; save it and its result beside the
  ledger as `bench/<label>.request.json` and `bench/<label>.result.json`, and record both paths
  and each arm's `ml_diagnostics_urls`, the links that open its captures.
  The result's `replay` is a complete request that reruns the identical test: to rerun or vary it,
  send that object itself, changing only `label` and `arms`; never nest it inside another request.
  An arm with verdict `base_mismatch` (applier
  exit 4) is not a loss: its ref is off the image's base; fix the ref and re-send. `failed` on a
  baseline arm: send it once more, then stop `blocked`.
- **Launches are the only budget.** Count every TPU job and server any delegate starts, from its
  result's job ids, against the gap and against the campaign: the user's limit when query
  understanding recorded one, else none. Nothing else is budgeted: not A/B rounds, candidates or
  time. Keep enough for steps 5–7 (combine: 4 jobs; E2E: 2 servers per shape; eval: 2 jobs); when
  only that is left, every open gap stops as `budget` and the climb goes to step 5. The serving
  lane (steps 1b and 4.6) is its own line in **Spend**, never charged to a gap.
- **Subagent answers.** `invalid_input` is your omission: re-send once with the missing fields,
  then block the gap. `needs_input` blocks only its gap and is never put to the user. This
  overrides **After a profile** and **If a specialist returns `needs_input`** while the loop runs.
- **The profiling gate.** Step 0's microbenchmark runs with `profile: true`, and its traces are the
  climb's profile: they meet SKILL.md's **Mandatory profiling gate**, so the climb asks
  tpu-diagnostics for no separate capture of the running server for the gaps. The one served
  capture it takes is step 1b's, for tpu-sharding, whose rules read a server under load at the
  target points, which the microbenchmark twin cannot show.
- **Stop.** Only `blocked` (auth or quota a human must fix, the baseline failing twice), written
  with the exact resume condition once you hold no slot. A queued job is waiting, not blocked.
  Every gap blocked or closed ends the round, not the climb: go to step 5. When invoked for a
  bounded onboard-and-optimize session, exit cleanly into final deliverables once
  `sol_gaps.stopping_signal.continue_recommended` is `false`, every ranked gap has a verified
  terminal class, or only the session's final-deliverables reserve remains (an explicit numeric
  launch or wall-clock limit stated in the ask or environment with `< 2h` left for steps 5–7 /
  final E2E sweep, accuracy gate, and deliverables — never guess or assume a wall-clock timeout
  when none was stated).

## Slots

You start no job and claim no slot: tpu-code-stack (its probe at start), tpu-forward-bench,
tpu-serving-bench, tpu-pallas and tpu-code-arm book their own from the session's slots.

- The stack hardware key is the `hardware` step 0's forward-bench result returns; record it in
  the ledger's stack block. Every later request uses it.
- **Before every delegation**, release any slot you hold so a child is never waiting on a slot its
  caller holds.

  ```bash
  python3 {{script:common/tpu_slots.py}} release --resource <resource> --holder <holder>
  ```

  Slot bookkeeping only. No source edits, no xprof CLI, no raw XPlane reads, no floors.

- **Slot lanes.** Pass `lane: serving` on a `tpu-serving-bench` request only when a `tpu-pallas`
  or `tpu-code-arm` delegate is running concurrently (on hardware keys with 2+ slots, this leaves
  one slot free for code/kernel work while `tpu-pallas`, `tpu-code-arm`, and `tpu-code-stack`
  claim with `--role code`). When no code/kernel delegate is active — including step 1b's
  `serve-r<round>`, step 4.6's serving waves, and steps 6 and 7 — omit `lane` so serving sweeps
  use all available slots (for example, running wave-1 candidates or companion requests
  side-by-side on 2-slot clusters).
- **At most 2 delegates at once**, counting every kind, not just TPU ones. This keeps token
  cost, slot contention and rebase churn low while parallel runs are validated on real TPUs, and
  keeps the whole tree, delegates' own subagents included, well under the harness's limit of 20
  running subagents.
- **Waiting for slots.** You don't count slots yourself: delegates book them with
  `tpu_slots.py`, and if all are taken, writers and `tpu-forward-bench` wait up to about an hour
  for one to free up. If none does, they return `blocked`. Treat that like any other `blocked`.

## Resume

Read the ledger. If its `run_id` is this session's, this is a compaction: continue at **Next
action**, re-sending a delegation the ledger shows waiting from its saved request. Otherwise the
old session's delegations ended with it:

1. A step-6 bench the ledger shows waiting may have left servers under the old run. Cancel them:

   ```bash
   {{runtime}} compute job reap --run-id <old run_id> --include-serving
   ```

   Only the old run's servers. No source edits, no xprof CLI, no raw XPlane reads, no floors.
2. Write the new `run_id` to the ledger. A delegation the ledger shows waiting is sent again from
   its saved request with this `run_id`: a microbenchmark from `bench/<label>.request.json`, the
   step-6 bench from `bench/e2e.request.json` (its result's `replay` when one came back).

## Baselines

Two references, never mixed:

- **The entry baseline** is where the climb starts: the source's served numbers per shape. A
  source that carries them (a serving-bench `summary.json` from the source job) is reused as is, never re-measured; a shape it lacks is measured once at entry
  (step 0). It is fixed for the whole climb and is only reported against: FINAL.md, the
  cumulative gain.
- **The last verified stack** is what each round is judged against: the stack whose step 6 and
  step 7 passed, with that step 6's numbers. Before any round passes, it is `base` with the entry
  baseline's numbers. Step 4's A/Bs use the stack head instead, measured in the same request.

The stack is two things, both recorded in the ledger's stack block: the plugin commits on `stack`,
and its **serving config**, the deployment it is served with. The serving config starts as the
source's (`deployments.json` and launch recipe) and changes only when a serving row wins (4.6):
then it is the pair `stack_recipe.py` writes beside the ledger (`serving/stack-r<round>/`
`deployments.json` and `launch_vllm.sh`, 4.6 step 4), the `server_args` that turn the source recipe
into it, and the forward-bench `overrides` that turn the source plan into it (`tp=2`, `dp=4`,
`env.NAME=value`). From then on that pair, not the source recipe, is the stack's
`deployments_json` and launch recipe wherever a step names them (step 1b's `serving_config`
included): the source recipe still carries the old flags, and read beside the new manifest its
flags would win and bring the old layout back. Every later request carries them: every forward-bench arm on the stack (and
every candidate cut from it) its `overrides`, every serving-bench arm on the stack its
`server_args`, and step 6 its recipe.

## Step 0 — Baseline

Send {{agent:tpu-forward-bench}} one `forward-bench-request`, `label: base`: the `engine`, the
source job, `model_dir`, `tpu` (`topology` the source job's, `accelerator_type` the TPU query
understanding's probe found with that topology's chip count: `tpu7x` on `2x2x2` → `tpu7x-8`),
the pinned image, one arm `baseline` with no `plugin` or overrides, `plan: {top_k: 5}`,
`repeats: 2` and `profile: true`. The two boots are the noise floor every A/B is judged against.

Record from the result: baseline `T_mix` (served, modelled), its `noise_spread_pct`,
`coverage_pct`, the plan path, both job ids, `hardware` as the stack hardware key, and the
result path step 1 sends. If the job's own projection disagrees with its measured busy time by
more than ~15%, say so: every gain is projected through that model.

Then the entry baseline: record each shape's source `summary.json` in the ledger. For a shape
with none, send {{agent:tpu-serving-bench}} `action: bench`, `label: entry-<shape>`, one arm on
the pinned image with no `plugin` marked baseline, the source's workload at that shape; its
`summary_json` is that shape's entry. This is the only served baseline the climb measures.

## Step 1 — Triage

Send {{agent:tpu-performance-optimization}} one `perf-triage-request`: `engine`, `model` (the
source job's model id), `tpu` as in step 0 with `topology` from the stack hardware key,
`baseline` as step 0's result path, `source_job`, `checkout` as the `worktree` `init` returned
(the campaign repo's own work dir, on `stack`; read only), and `tried`:
one entry per lever already tested on this job, from earlier `FINAL.md` files under
`./.work/<MODEL_DIR>/hill-climb/`, and this ledger. Save it and its result beside the ledger as
`triage.request.json` and `triage.result.json`.

Record the result's `roofline`, `decomposition` and `traces` paths in the setup block. Every
later step reads its floors from that roofline result. `failed`: send it once more, then stop
`blocked`.

## Step 1b — Serving candidates

For the vllm engine, after step 1, in round 1 and then only when the serving lane is due (below).
tpu-sharding runs the serving and
sharding rules on traces of the served stack and returns at most three gated changes (`max_candidates: 3`): env vars,
vLLM flags and TP / DP / EP / DCP / PCP layouts. Its traces are a served capture, not the
microbenchmark's: one per traffic regime, taken on a running server of the stack's serving config.
Triage's flag-env hypotheses go to the same request, this round, and come back vetted by the
same rules as tpu-sharding's own candidates: a serving change reaches a server only through
this step.

**The serving lane's budget: no more than the sharding round before #205.** That round
captured on the running baseline server, measured at most three candidates once each against the
baseline's own numbers, and ran once. The lane (steps 1b and 4.6) has the same budget for the
whole session: **3 server starts**, plus at most one accuracy check for a kept arm that changes
precision or decoding: the long-context needle probe and the `mmlu_pro` eval of
{{reference:common/accuracy-protocol.md}}, run once, for that arm (including a baseline-recording
eval when the config has no recorded score yet; that round gated FP8 the same
way; a second only in step 4.6's one case, a bundle with MTP and precision members that failed
its check). Every server the lane starts to explore counts against the 3 (a job the cluster never ran,
as step 4.6 defines it, started no server, so it does not count, nor does a job whose image never
pulled):
a capture server, a stack arm, a candidate arm, a bisection step, an FP8 memory retry. Record
`serving lane: <used>/3 server starts` in **Spend** after each.

- **Round 1** captures on the onboarding server when tpu-agent left it up (no start; otherwise
  the capture's serve is one of the 3), asks for `max_candidates: 3`, and runs no stack arm: it
  judges against the source baseline's `summary.json`, measured on the same image, serving config
  and points. It measures in two waves (4.6), so at most two server-start waits, where the round
  before #205 measured its three candidates one after another.
- **A later round** runs the lane only when at least 2 starts are left (a capture and one arm)
  and, since the lane last ran, the stack kept a code, kernel or layout change, or a layout is
  waiting for its one re-measure after a kept FP8 weights, FP8 KV cache or MTP change (step 5
  below). Its stack arm is step 6's latest measurement of the current stack (no start), and it
  asks for `max_candidates` equal to the starts left minus the capture.
- Otherwise skip steps 1b and 4.6 that round: no capture, no proposal, no bench. Record
  `serving lane: skipped (<reason>)`. Triage's flag-env hypotheses wait on their gaps. Never
  start the lane when what is left of the session would not cover a server start (as long as the
  stack's last server took to start), the bench, and the steps 5–7 reserve.

1. **Target points.** The points the round optimizes, `<isl>:<osl>:<concurrency>`: the user's,
   recorded by query understanding; else each regime's peak in the entry baseline (the
   concurrency where its output tokens/s peaked). Record them, and the user's TTFT and ITL limits
   when they stated any, in the setup block. The metric is output tokens/s unless the user asked
   for latency.
2. **The capture: reuse one, else take one.** A capture is one tpu-diagnostics
   `profiling-result` taken with `serving_capture` at the target points, stamped in the ledger
   with the **capture key** `<stack sha, or base>|<serving config deployments_json>|<hardware
   key>|<target points>` of the stack it was taken on. Use a capture only when its key is the
   current stack's: a win on `stack` or on the serving config, another hardware key, or other
   target points make every earlier capture stale. In this order:

   - **A recorded capture with the current key** (a resume, or a round that changed nothing):
     its `traces`, as recorded. Nothing runs.
   - **Round 1, from a baseline this session onboarded, with its server still up** (the
     tpu-serving-bench `serve` tpu-agent left running for the climb): capture on that server,
     as below, and do not start another. Its key is `base|<source deployments_json>|<the serve's
     hardware>|<target points>`; when that hardware key is not the stack key step 0 recorded,
     the capture is not the stack's: stop that server and take the next branch. When that
     profile had no free slot left, Start already stopped the server after running this capture:
     when Start recorded a `reported` capture (with `traces`) whose key is the stack's, it is the recorded
     capture of the branch above; otherwise take the next branch.
   - **Otherwise serve and capture.** Send {{agent:tpu-serving-bench}} `action: serve`,
     `label: serve-r<round>`, `hardware` the stack key, one arm on the pinned image with `plugin`
     from `stack` (none at `base`) and the stack's `server_args`, and `deployment` the stack's
     launch recipe, as step 6 builds it. Record the server it left running.

   To capture, send {{agent:tpu-diagnostics}} one `profiling-request`: `server` with the
   server's `job_id`, `port` and `files_port`, `serving_config` the stack's `deployments_json`
   and launch recipe, and `image` the pinned image; the `prompt` naming the metric; and
   `serving_capture` with `points`, every point of the entry baseline's summary, and
   `capture_points`, the target points. Save its result as
   `serving/capture-r<round>.result.json`. Then stop the server: tpu-serving-bench `action: stop`
   with the `servers` the serve returned (the onboarding serve's, on the round-1 branch).

   Step 6's profiles are not reused here: tpu-serving-bench captures each arm at its heaviest
   cell without `serving_capture` and returns only the `.xplane.pb` paths, while tpu-sharding
   needs the profiling-result's `traces` (each with `label`, `load` and the events parquets in
   `tool_outputs`) at the target points. Record in the setup block which branch each round's
   capture came from, with its key and result path.
3. **Triage's serving hypotheses.** From this round's `triage.result.json`, every `gaps[]`
   hypothesis with `route: flag-env` becomes one `hypotheses` entry, copied, never rewritten:
   `source: tpu-performance-optimization`, `id: g<gap rank>.h<n>` (`n` its 1-based place in that
   gap's `hypotheses`), `lever` its `lever` verbatim, `rationale` its `claim`, `evidence` its
   `evidence` and `expected_gain_pct` its value. Do not turn a lever into flags yourself and do
   not drop one you doubt: tpu-sharding reads the lever by fixed rules and says what it made of
   it. `kernel` and `code` hypotheses stay on their gaps.

   **The levers the serving round had before #205.** Before #205, tpu-agent's sharding round
   also acted on these; the climb sends them as hypotheses (`source: hill-climb`, `id: w.<n>`,
   each with its evidence) in the round the lane runs, for each one the stack does not run yet:
   - FP8 KV cache: `` `--kv-cache-dtype fp8` ``.
   - FP8 weights, when the checkpoint's weights are BF16: `` `--quantization fp8` `` (4.6
     retries it at a lower `--gpu-memory-utilization` when warmup runs out of HBM).
   - MTP, when `config.json` has next-token prediction layers, `num_nextn_predict_layers` > 0
     or `mtp_num_hidden_layers` > 0, at its top level or under `text_config` (where multimodal
     checkpoints such as Qwen3.5 and Qwen3.6 keep it):
     `` `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'` `` (the JSON in
     single quotes).
   - Capacity-frontier batching, when the session's `sol_e2e_sweep.json` has a `peak_capacity`
     `max_num_seqs_per_replica` above the stack's: `` `--max-num-seqs <that, capped by the KV fit>` ``.
   - EP overlap, when the stack runs expert parallelism and SOL reports `ep_overlap_gain_pct` of
     15% or more: `` `USE_MOE_FUSED_EP_KERNEL=1` ``.
   - Any other serving switch the session has evidence for (a knowledge-base page, arm_preflight's
     unused-switch scan, a SOL finding), as `NAME=value` or `--flag value`.
   tpu-sharding vets them like triage's hypotheses, and they compose with the round's other
   same-mesh levers in the bundle. Step 4.6 judges precision and decoding changes on task accuracy,
   not token parity. Record their outcomes under **Sent to 1b** only (they have no gap).
4. **Propose.** Send {{agent:tpu-sharding}} one `sharding-request`, `mode: optimize` and `workload: vllm`:
   `run_id`, the `prompt`, `traces` the capture's `traces` copied verbatim, the same
   `serving_config`, `points`, `target_points`, `target_phase` only when the user named a phase,
   `hf_config`, `hbm_gib_per_device`, `devices` (the devices the stack's serving config uses,
   TP x DP x PP x PCP from its `deployments_json`, not the slice's count: a layout that switches on
   idle chips is a device-count change, not a serving speedup, so a candidate whose layout uses
   another count is reported, never kept as a win on throughput alone), `accelerator` (the TPU
   type) and `image` (the pinned digest), `max_candidates` from the lane's budget (3 in round 1; see **The serving lane's budget**), `hypotheses` from item 3
   (omitted when there are none), and `ttft_sensitive: false`
   when the metric is throughput and the user stated no TTFT limit. Save three files beside each other: the request as `serving/propose-r<round>.request.json`, the sharding-result tpu-sharding returned, whole, as `serving/propose-r<round>.result.json`, and a copy of the `candidates.json` its `candidates_path` names as `serving/propose-r<round>.candidates.json` (its report beside it as `.report.md`). Later steps read the rows from the `.result.json`.
5. **Rows.** Each `candidates` entry is a row at the top of the list, in tpu-sharding's order:
   `route: mesh` for a layout (`serving_change` moves `tp`, `dp` or another parallel axis),
   `route: serving` otherwise, its file `gaps/s<round>.<n>-<slug>.md` with the candidate whole
   (`cand_id`, `serving_change`, `deployments_json`, `status`, `per_point_assessment`,
   `rationale`, `provenance`). A candidate whose `serving_change` was already measured on this
   same stack (the row's capture key is the current one) is recorded `closed-by:<rank>`, not
   re-run; a runner-up from an earlier round is measured again, on the new stack. A layout that
   lost by at most 5% on an earlier stack is measured once more after the stack's precision or
   decoding changes (FP8 weights, FP8 KV cache or MTP kept since): its ranking at the old
   precision does not carry over. When the first candidate is `s-fast-stack-bundle`, its
   `members` are in `reported_only` with `bundle_member_of`: write each as a row `parked:
   member of s-fast-stack-bundle`, measured only through the bundle's `bisection_plan` (4.6).
   `nothing_to_propose`, `needs_input`, `needs_profile`
   or `failed` add no row: record the status and its reasons (`rejected_meshes`,
   `not_argued_for`) in the setup block. None of these stops the climb.
6. **The hypotheses' outcomes.** For each `vetted_hypotheses` entry, write one line under the
   list's **Sent to 1b** and on its gap's hypothesis in `gaps/<rank>-<slug>.md`:
   - `candidate` or `merged`: `sent to 1b → s<round>.<n>` (the serving row of its `cand_id`;
     the row's file names the hypothesis in `provenance`). 4.6 measures it; the gap does not
     test it again.
   - `reported_only` (it passed and did not fit the round's `max_candidates`): `sent to 1b →
     not measured: <reason>`. Triage runs again next round and sends it again when it still holds.
   - `rejected` with `kind: not_a_serving_change`: tpu-sharding could not read the lever as
     settings. It stays on its gap and is tested there by 4.3 when it is an XLA / libtpu flag or
     vllm-torchtpu env var; otherwise it is parked with the reason.
   - any other `rejected`: `sent to 1b → refused <kind>: <rule> — <reason>`, class `blocked`,
     never launched. A recorded failure or a legality rule is not overridden from the ledger.

   A gap left with no hypothesis to test (all sent to 1b) is closed by its serving rows'
   outcome in 4.6 (`closed-by:s<round>.<n>`) or by the refusal; one with `kernel` or `code`
   hypotheses keeps them.

tpu-sharding proposes only. Every expectation in its result is a rule's; only 4.6 measures.

## Step 2 — The list

Below step 1b's serving rows, copy one row per `gaps` entry into the ledger in rank order (its
flag-env hypotheses as step 1b item 6 left them), and park the `no_floor` ops with
their reasons and the decomposition's "examined, not selected" ops. Write each row's hypotheses
in `gaps/<rank>-<slug>.md` beside the ledger, with its diagnosis, neighbours and evidence paths.
Drop a row only by rule (already accepted, or e2e ceiling under 0.5%) and write why. When
{{agent:tpu-diagnostics}} also produced `sol_gaps` (`sol_e2e_gaps.json`), carry its `artifact`
path and `stopping_signal` into the setup block and seed/cross-check every actionable E2E SoL gap
(`>= 2%` E2E from `sol_gaps.top_gaps` / `sol_gaps.artifact`, mapping `route` `"kernel"` to
`tpu-pallas` and `"code"` to `tpu-code-arm`) alongside the Step 1 gap list.

## Step 3 — Review

Send {{agent:tpu-critical-review}} one `review-request`, `kind: claim`, before any TPU spend: the
hypothesis list, step 1b's serving candidates included with their rationale, as `claim`, the gap files, the decomposition, the roofline result and the baseline REPORT as
`artifacts`, the baseline job ids as `job_ids` and their spread as `noise_floor`
(`{"spread_pct": <spread>, "source": <the result it came from>}`). Drop each hypothesis it
refutes (class `refuted`, the review as its artifact) and carry its corrections into the gap file.

## Step 4 — Test each row

Step 1b's serving rows first, all together, by 4.6; then the gaps by 4.1–4.5. You may test
several gaps in parallel, delegating for each at the same time, within the limits in **Slots** and
the one-at-a-time rule for tpu-code-stack below. The serving rows run on servers and are decided
at the target points; a gap runs on the microbenchmark and is decided by `T_mix`. Measure against
the stack head (the pinned image plus branch `stack`), not the original baseline. Each hypothesis
is branch `hyp/<rank>-<slug>` off `stack`,
cut by a tpu-code-stack `branch`, each test a commit on it. An arm's `plugin` is always
"`plugin` from <ref>": the `plugin` the last tpu-code-stack action on that ref returned (`init`
or `win` for `stack`, the writer's result for a branch), or a `ref` for it. The stack arm's ref is
`stack`, a candidate's its branch. An arm still at `base` (no win yet) omits `plugin`. Copy the
object whole; never type or shorten a sha. When you hold no current one, get it from a
tpu-code-stack `ref` action. A code arm's `checkout.revision` is the `sha` of the `stack` object,
all 40 characters.

### 4.1 Re-confirm on the stack head

Read `before_ms` from the latest stack microbenchmark, `floor_ms` from step 1's roofline result,
and
`gap = before − floor`. A gap an earlier win closed to within noise is `closed-by:<rank>`.

### 4.2 Dig

Send {{agent:tpu-diagnostics}} one `profiling-request` per gap, on the latest stack arm's
`traces`: the op's time per occurrence, the 5 ops before and after it with times and shapes, its
HLO producers and consumers, and for a Pallas or Mosaic kernel its LLO analysis, each named in
`fields`. Each neighbour finding is folded into
this gap or added as row `<rank>.n-<slug>`, priced from step 1's roofline result
({{agent:tpu-roofline}} with `rows` and `cells` for one it lacks). Write the diagnosis in three
lines: where the time goes, why, what would remove it. A diagnosis that contradicts the
reviewed claim rewrites it and goes back to tpu-critical-review before the A/B.
For a Pallas kernel reached through torch_tpu's `jax_op`, the diagnosis names the op
(`pallas::<name>`) and its `vllm_torchtpu` registration site (`vllm_torchtpu/...:<function>`,
relative to the package root) as `block`, never the `torch_tpu` bridge frame or a `site-packages`
path, and gives the per-call µs of each of its trace names.

### 4.3 Test

The levers are the vllm engine's, whose plugin is `vllm_torchtpu`.

| lever | test |
| --- | --- |
| XLA / libtpu flag, vllm-torchtpu env var that step 1b returned `not_a_serving_change` | one arm per setting with `overrides: ["env.NAME=value"]` on the stack head, in the 4.4 request |
| tile, block or buffering of a Pallas kernel; a new or fused kernel | {{agent:tpu-pallas}}, then the 4.4 A/B with `plugin` from the gap's branch |
| any other code change in `vllm_torchtpu/` | {{agent:tpu-code-arm}}, then the 4.4 A/B with `plugin` from the gap's branch |
| a serving-configuration or layout change (env, vLLM flag, TP / DP / EP / DCP / PCP) | a serving row: 4.6, from a tpu-sharding candidate. A triage `flag-env` hypothesis is one: step 1b item 3 sent it to tpu-sharding the same round, which vetted it and, when it passed, made it a candidate; only one whose lever it could not read (`not_a_serving_change`) is tested here, by the row above |
| a fix outside the `vllm_torchtpu` plugin | `blocked`, naming what it needs |

A flag sweep is a search, not a result: the winning setting gets its own 4.4 A/B at two boots.

For a kernel, release your slots, then send a `pallas-request` built from the gap: `block` from the
diagnosis; `checkout` from a tpu-code-stack `branch` with `name: hyp/<rank>-<slug>`: its
`worktree` as `path`, the branch, and `revision` the `stack` commit it starts from; `model`,
`cell` and `mesh` from the source job; `precisions` per operand; `target` with the chip and the
stack hardware key; `stack_head` as the image digest and `plugin` from `stack`; `floor` and
`diagnosis` as the result paths with one line each; `budget.jobs` (default 12); `run_id`. Copy
each `carried` item into the list as a row. tpu-pallas commits its kernel on the gap's branch
through tpu-code-stack; record its result's `plugin.sha`.
`failed` with a base mismatch is not a loss either: fix the request and re-send once, then block
the gap.

For any other code change, release your slots, then send a `code-arm-request`: `checkout` from a
`branch` as for a kernel; `gap` with its `op`, `layer_kind`, `floor_ms`, 4.1's `before_ms` as
`measured_ms`, the 4.2 diagnosis and the gap file as `evidence`; the `code` hypothesis; `engine`
and `model`; `stack_head` as the image digest and `plugin` from `stack`, omitted at `base`;
`target` as for a kernel; `budget.jobs` (default 8); `noise_floor_pct` step 0's spread; `repo` the
campaign repo; `run_id`. `changed` goes to the 4.4 A/B with its `plugin`; record its `plugin.sha`,
and on a loss there `discard` one test per entry of its `evidence.commits`. `refuted` is class
`refuted` with its `evidence`, and a `discard` with `what: hypothesis`. `blocked` blocks the gap
with its `reason`; `failed` with a base mismatch is handled as for a kernel.

You never edit source and never run git: every change to the repo is a tpu-code-stack action.
Send `branch`, `discard`, `win` and `stack` to tpu-code-stack one at a time, waiting for each to
finish before sending the next. They all change the same repo, so running them at once can break
it. Writers' `commit` actions don't count: each one only touches its own branch's worktree.

### 4.4 A/B against the stack head

Release your slots, then send {{agent:tpu-forward-bench}} one `forward-bench-request`,
`label: <rank>-<slug>-a<round>`, on step 0's plan path, `hardware` the stack key and
`noise_floor_pct` step 0's spread: a `stack` arm marked baseline (`plugin` from `stack`), and a
candidate arm per hypothesis (`plugin` from its branch, or from `stack` with the override).
Candidates of several gaps that are ready together may ride one request.

If `stack` moved after the branch was cut, send `branch` for it again first: an existing branch is
rebased onto `stack`. `conflict` is recorded and the hypothesis redone on the new stack.

1. Read each candidate arm's `speedup` and `significant`, its `guardrails` (a regressed decode or
   mixed class is a loss), and the op's `after_ms` from its evidence and traces.
2. Write `closed % = (before − after) / (before − floor)` and `gain % = speedup − 1` (served,
   modelled) with `noise_spread_pct` beside it, and the arm's `plugin.sha` and `patch` outcome
   under the stack block.
3. **Win** (verdict `win`): first make sure `stack` hasn't changed since the A/B started. Compare
   the A/B's `stack` arm `plugin.sha` with the current `stack` sha (at `base`, neither has one).
   If they differ, another gap won while this A/B was running, so this result is out of date.
   Send `branch` again to rebase onto the new `stack`, redo 4.1, and rerun the A/B. Only send
   `win` for a result measured on the current `stack`. Then send `win` with the branch, record its
   `plugin` as the new `stack`, the request, result and job ids and cumulative `T_mix`. The next
   A/B runs on the new head.
   `conflict`: record the files and redo the hypothesis on the new stack. **Not a win**: `discard`
   the test (`what: test`, tagged `tried/…` and reset), record what was learned, back to 4.2. A
   hypothesis given up is a `discard` with `what: hypothesis` (tagged `discarded/…`).

A change to the schedule (mnbt, chunk size, spec tokens, admission) cannot be decided by `T_mix`:
park it `needs-e2e` and carry it to step 6 as its own arm. A serving row never comes here: 4.6
measures it on servers.

### 4.5 When a gap is done

| class | means | artifact |
| --- | --- | --- |
| `floor` | `after` within ~10% of floor, or the rest is inside noise | the last A/B arm's `cost_model` |
| `ceiling` | what is left is worth under 0.5% served `T_mix` | the gap's e2e ceiling row |
| `refuted` | the hypothesis was wrong; the time belongs to another op, which becomes a row | the evidence or the review |
| `budget` | the gap's 12 launches spent: every TPU job and server started for it, A/B boots and writer probes alike | the spend row |
| `blocked` | the route above, or a subagent per **The loop** | what it needs |

A stop with a class other than `floor` and closed under 50% goes to {{agent:tpu-critical-review}}
with `kind: stop`, the claim, the A/B artifacts, job ids, noise floor, `termination_class` and
`budget_left`. Run its continuations as
one extension of 6 launches; a second stop on the gap is final. Then re-sort the open tail by e2e
ceiling and continue with the remaining open rows.

### 4.6 The serving rows, in one bench

Step 1b's candidates are measured together, one arm each and nothing else, and one is kept.
The first candidate is usually `s-fast-stack-bundle`: every compatible same-mesh serving change
in one arm (env switches, flags, batch sizing, FP8 KV, MTP), so one keep adopts several levers.
When the bundle has precision or decoding members, the second is `s-fast-stack-perf`, the same
bundle without them. Levers that only pay off together are measured together, and every server
start counts against the lane's budget of 3 (step 1b).

1. **Gate every candidate.** Write each candidate's knobs as `serving/<rank>.knobs.json`: its
   `serving_change` `env` (each variable as its own `NAME: value` key, or the `env` object as
   it came; arm_preflight reads both), and `tp`, `dp`, `max_num_seqs` and each vLLM flag as
   `KEY=value`; and the stack's serving config the same way as `serving/stack.knobs.json`. Then,
   per candidate:

   ```bash
   python3 {{script:close-gaps/arm_preflight/cli.py}} preflight \
     --config serving/<rank>.knobs.json --defaults serving/stack.knobs.json \
     --repo <worktree> --ledger <ledger dir>/ledger.md --json
   ```

   Pass `--plugin` only when arm_preflight's `model_plugins.py` has one for the model. CPU only.
   `passed: false` closes the row `blocked:<check>` with the finding and its `outcome:` line
   (below); it launches nothing. With no candidate left, the serving lane is done for the round.
2. **Two waves.** Wave 1 is one bench of the first two candidates: `s-fast-stack-bundle` and
   `s-fast-stack-perf` when both are there, else the first two. Wave 2 is one more start, chosen
   from wave 1's result. When a wave-1 arm qualified (item 3), it is the next candidate, usually
   tpu-sharding's top layout, with the qualifying arm's same-mesh levers applied: a layout is
   then measured at the settings the stack is about to keep, not at the old ones. Leave out a
   lever that needs expert parallelism when that layout has none. That composed arm is not a
   tpu-sharding candidate: run item 1's arm_preflight on it before you bench it. For a composed
   wave-2 layout arm, copy the layout candidate's `deployments_json` and apply the qualifying arm's
   same-mesh `serving_change` to each entry of its `deployments` list (saved as
   `serving/<rank>-w2.deployments.json`); for a `bisection_plan` step (including
   `drop_speculative`), copy the stack's current `deployments_json` (not the bundle's, so dropped
   members do not remain), apply only the merged `keep_members` changes (plus any retry
   `gpu_memory_utilization` on each `deployments` entry when the step runs at a retry value), and
   save each step to its own path `serving/<rank>-bisect-<step>.deployments.json` (e.g.
   `-drop-spec`, `-startup1`, `-tput-a`, `-tput-b`, appending `-gmu085` on retry). In either case,
   pass that copy as item 4's `--deployments` when kept. When no wave-1
   arm qualified,
   wave 2 is the first `bisection_plan` step. A lane run after round 1 benches its candidates in
   one wave. Within a wave, release your slots, then send {{agent:tpu-serving-bench}} one
   `serving-bench-request`, `action: bench`, `label: serving-r<round>` (wave 2:
   `serving-r<round>-w2`), with `engine`, `model`,
   `tpu`, `hardware` the stack key, the source's workload as step 6 sends it — passing `points`
   for the target cells instead of the full `shapes` grid and `profile: false` whenever no `plan`
   is passed (keeping the workload's `prompts_per_concurrency` so `arm_verdict verify` compares
   apples-to-apples against the full-count onboarding / step 6 reference; `serving_benchmark.py
   --only-cells` keeps each target cell's exact seed from the full `--isl-osl` grid without
   running non-target cells; reduce `prompts_per_concurrency` only if both candidate and
   reference/stack arms run in the same request under the same plan) — and arms on the pinned image with `plugin` from `stack`: one arm
   per gated candidate whose change is flags only, labelled by its rank (`server_args` the stack's plus the candidate's change:
   `--tensor-parallel-size`, `--data-parallel-size` and the other parallel sizes for a layout,
   its vLLM flags as written). A candidate that also changes `env` or `patches` cannot be one
   arm's `server_args`: put each in a **companion request**, `label` the wave's label plus
   `-<rank>`,
   one arm (`baseline: true`) with `deployment` the launch recipe built from its
   `deployments_json`, the same workload, and `profile: false`. Companion requests that run after
   the main wave pass `plan` from the main wave's `replay` request file (or from the reference
   measurement's `replay` / round-1 `sweep_plan` when replaying a full plan), so every arm runs the
   same cells and seeds; if launched concurrently before `replay` exists (or when the onboarding
   result has no `sweep_plan`), pass no `plan` and the main request's workload, `points` and seed.
   A `plan` overrides `points` and `shapes`: pass it unchanged
   (never edit another measurement's plan) and compare only the target points' cells. There is no stack
   arm: the reference is the onboarding baseline's `summary.json` in round 1, else step 6's latest
   measurement of the current stack. Put `s-fast-stack-perf` first as `baseline: true` when it was
   proposed and is in the main request; otherwise, if `s-fast-stack-bundle` is flags only alongside
   another flags-only candidate, send `s-fast-stack-bundle` in its own single-arm request (`label`
   the wave's label plus `-<rank>`, `baseline: true`, same `server_args` and workload) so a bundle
   failure cannot abort the other arms, and mark the first remaining flags-only arm `baseline: true`
   only because the request needs one; when no candidate is flags only, send only the companion
   requests. Save every request and result as `bench/<label>.request.json` and `.result.json`:
   every label is unique in the run, so no request overwrites another's result.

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
   `not a win`, and start nothing more in the lane this round. Its job started no server, so it
   is not one of the lane's 3 starts. `OOMKilled` or `CrashLoopBackOff` is the arm's own startup
   failure (`on_startup_failure` below), not the cluster's, even with no traceback in its server
   log. An arm the cluster did not run did not fail: re-send only those arms (keep every arm
   that measured) when a slot is free, at most twice per wave and 4 times per session, and only
   while the session still covers a server start, the bench and the steps 5–7 reserve. Each
   re-send is its own request, labelled with the label of the request it re-sends plus
   `-retry<n>` (`serving-r<round>-retry1`, then `-retry2`), and saved as its own request and
   result files, as step 6 does with `e2e-r2`. Such a job is not one of the lane's 3 starts.
   Never follow `bisection_plan`, and never record a member `not a win` or `blocked:<check>`, on
   that result. When an arm still does not run, record it
   `not measured: cluster (<reason>)`; it stays eligible the next time the lane runs, except an arm
   recorded that way twice this session, which is dropped for the session.
3. **Judge each candidate** against that reference, at each target point, with the reference's
   and the candidate's `summary_json`, each arm's read from the result that measured it (a
   re-send's, for an arm the cluster did not run the first time):

   ```bash
   python3 {{script:close-gaps/arm_verdict/cli.py}} verify \
     --baseline <reference summary.json> --candidate <candidate summary.json> \
     --point <isl>:<osl>:<concurrency> --latency-cost tradeoff \
     [--ttft-limit-ms <user's TTFT limit>] [--itl-limit-ms <user's ITL limit>] --json
   ```

   The rule is tpu-agent's sharding round's: a candidate qualifies on a gain in the metric at the
   target point beyond the replicate noise, with no failed request there and TTFT and ITL within
   any limit the user stated. With no limit stated a latency cost is a trade-off to report, not a
   veto, so `--latency-cost tradeoff`; pass each limit the user stated. Losses at other points
   do not disqualify it: copy each one, with the numbers, from the result's `deltas`. `KEEP` at
   every target point qualifies; `DISCARD` at one does not; `INCONCLUSIVE` (inside the replicate
   noise) does not qualify this round. For any qualifying serving candidate that introduces
   precision/quantization changes (`classify` via {{script:accuracy-check/accuracy_gate.py}}), gate
   it before keeping under {{reference:common/accuracy-protocol.md}}: capture
   `serving/<rank>/needle_report.json` against a live server for that candidate (via
   {{agent:tpu-serving-bench}} `action: serve` + port-forward, then `action: stop`), run
   `accuracy_gate.py verdict --change-kind quantization --stage candidate --needle-report serving/<rank>/needle_report.json`,
   and disqualify the candidate if the verdict is not `PASS` (never rejecting quantization on
   teacher-forced token-level parity). Keep `needle_report.json` for Step 7's final gate. The
   needle probe is part of the lane's one accuracy check: run it only for the candidate about to
   be kept (for the bundle, only after it beats the comparison in **The bundle** below), together
   with the accuracy
   eval below. Its brief `action: serve` is that check's start, not one of the lane's 3. Once the
   check is spent, a further quantized candidate is recorded `not measured: accuracy budget`.

   **The bundle.** When `s-fast-stack-bundle` has `quality_gate.required` (a member changes
   precision or decoding), it qualifies only when it also beats `s-fast-stack-perf` beyond the
   replicate noise (when that twin was benched and qualified; otherwise beating the wave's
   reference is enough, as with `max_candidates: 1`) and passes the accuracy gate above
   ({{reference:common/accuracy-protocol.md}} and the gate's `rule`). Only when it beats that
   comparison do you run the lane's one accuracy eval; otherwise `s-fast-stack-perf` stands in for
   it, with no eval, and the precision and decoding members are recorded `not a win` (the engine
   failed at startup, or no gain beyond the throughput levers), except as **MTP and precision in
   one failed bundle** and **Online FP8 out of HBM at warmup** below say. For the accuracy eval,
   send {{agent:tpu-serving-bench}} `action: eval`, `label: serving-r<round>-bundle-accuracy`,
   with step 7's other fields but the bundle's arm, `limit: 100`, and `vllm_server_cmd` the full
   command the bundle was benched with (not `e2e/launch.sh`, which step 6 writes later): for a
   flags-only bundle, the reference launch recipe's serve command with the bundle's `server_args`
   appended; for a companion request, its `deployment` recipe's `env` as `export A=1 B=2 && `
   before its serve command (matching `accuracy.md` Step 2), keeping any weight-staging step (such
   as `fetch_weights.py`) and staging helper scripts with `--input` when the launch recipe uses
   them, and save it as `bench/serving-r<round>-bundle-accuracy.*.json`. With no recorded `mmlu_pro`
   score yet, both arms of one eval would share `vllm_server_cmd`, so first send a baseline-only
   eval (`label: serving-r<round>-baseline-accuracy`, only the `baseline: true` arm,
   `vllm_server_cmd` the reference launch recipe's full serve command with its `env` as
   `export ... && ` as above, saved as `bench/serving-r<round>-baseline-accuracy.*.json`), and
   pass that baseline arm's `{score, stderr, n, eval_cmd, source}` as the `baseline` object in
   `serving-r<round>-bundle-accuracy` (so the bundle eval runs only the bundle arm).
   Token-level or greedy
   parity is informational for these levers, never the gate. Only when neither qualifies, and
   only with starts left in the lane's budget (wave 2 in round 1), follow `bisection_plan`: the
   `on_startup_failure` (an engine that started and failed, with the error in its server log, or
   a container `OOMKilled` or in `CrashLoopBackOff` without one) or
   `on_accuracy_failure` steps in order, each one arm with its `keep_members` applied together
   (their `serving_change` from `reported_only`, merged), or for `on_throughput_loss` both
   halves. An `on_accuracy_failure` step that still keeps a precision or decoding member needs
   its own accuracy eval: with the lane's one eval spent on the bundle, skip it. The first step
   that qualifies stands in for the bundle in item 4, and the dropped members are recorded
   `not a win` with the step's evidence. With no starts left, record the members
   `not measured: lane budget`.

   **MTP and precision in one failed bundle.** When the bundle failed at startup or failed the
   accuracy check, and its `bisection_plan.drop_speculative` is set (it has both a `speculative`
   and a `precision` member), the failure may be the speculative member's alone. While a lane
   start remains, wave 2 is that step, even when `s-fast-stack-perf` qualified, and before the
   `on_startup_failure` and `on_accuracy_failure` steps: one arm with its `keep_members` applied
   together (their `serving_change` from `reported_only`, merged), in place of the composed
   layout arm, which waits for the next lane run. When the bundle ran out of HBM at warmup,
   **Online FP8 out of HBM at warmup** below says whether a retry of the bundle comes first. A
   later lane run benches its candidates in one wave, so there `drop_speculative` is the next
   start after that wave when one is left. It is judged like the bundle: it qualifies
   only when it beats `s-fast-stack-perf` (when that twin was benched and qualified; otherwise
   the wave's reference) beyond the replicate noise and passes the accuracy check. After a failed
   accuracy check, this step gets its own needle probe and eval, the one case where the lane runs
   a second accuracy check: the bundle's check could not tell which member failed. Keep them
   apart from the bundle's, which are the evidence for its speculative members: the eval as
   `label: serving-r<round>-drop-spec-accuracy`, saved as
   `bench/serving-r<round>-drop-spec-accuracy.*.json`, and the needle report as
   `serving/<rank>-drop-spec/needle_report.json`. When it qualifies it stands in for the bundle in item 4. Record the precision
   members `not a win` only after this step, with its evidence; the speculative members are
   recorded `not a win` with the bundle's. With no start left, record the precision members
   `not measured: lane budget`.

   **Online FP8 out of HBM at warmup.** When an arm that sets `--quantization fp8` (online
   quantization of BF16 weights) fails at startup or warmup with an HBM `RESOURCE_EXHAUSTED` (an
   HBM allocation failure, not a VMEM compile OOM) at a `--gpu-memory-utilization` above 0.80
   (the default, or the arm's own), re-send that same arm with `--gpu-memory-utilization 0.85`,
   and when that fails the same way and a start remains, once more with `0.80`; skip a retry
   whose value is not below the arm's own. When the arm is a bundle whose
   `bisection_plan.drop_speculative` is set (MTP with online FP8), MTP's draft weights and KV may
   be what ran out. With one lane start left (round 1 after wave 1 when the capture reused the
   onboarding server: 0 + 2 starts, 1 left), skip the bundle's retry and spend that start on
   `drop_speculative` at `--gpu-memory-utilization 0.85`. With two or more left, retry the bundle
   once at 0.85, and when that fails the same way, the next start is `drop_speculative` at 0.85
   instead of the 0.80 retry. The retries
   come before any other `bisection_plan` step and before FP8 is recorded `not a win`, even when
   `s-fast-stack-perf` qualified. Online quantization frees more HBM than the lower utilization
   gives up, so the arm still has more KV room than the BF16 baseline. Each retry is a new server
   start: count it before sending, like a bisection step, and send it as its own request,
   labelled with the retried request's label plus `-gmu085` or `-gmu080`. Launch it from a copy of
   the arm's `deployments_json` with `gpu_memory_utilization` set to the retry's value in each
   entry of its `deployments` list, saved as
   `serving/<rank>-gmu085.deployments.json` (or `-gmu080`): a flags-only arm also adds the flag to
   its `server_args`, and a companion request builds its `deployment` from that copy. When the
   retried arm is kept, that copy is item 4's `--deployments`, so the stack's recipe, step 6 and
   every later round keep the lower value. It is not a re-send of a job the cluster never ran. With no start left, record the arm `not measured: lane budget`,
   not `not a win`.
4. **Keep the best one.** Of the qualifying candidates (the bundle, `s-fast-stack-perf`
   or a qualifying bisection step counting as one), keep only the one with the largest gain
   in the metric at the target point (with several target points, the largest smallest gain
   across them). It becomes the stack's serving config (**Baselines**). Write the stack's own pair
   first, so no later round's `changes/<cand_id>/deployments.json` or the source recipe can
   stand in for it (for an arm kept after an FP8 memory retry, the winner's `deployments_json` is
   the retry's copy):

   ```bash
   python3 {{script:tpu-sharding/stack_recipe.py}} \
     --deployments <the winner's deployments_json> \
     --launch-recipe <the stack's current launch recipe> \
     --out-dir <ledger dir>/serving/stack-r<round>
   ```

   Then record that pair, the stack's new `server_args` and forward-bench `overrides`, its
   verdicts, its trade-offs and the job ids. Every later arm carries them. After a layout win,
   send {{agent:tpu-forward-bench}} one `forward-bench-request`, `label: stack-r<round>-s<rank>`,
   the stack arm alone with its new `overrides`, `plan: {top_k: 5}`, `repeats: 2`: its result is
   the stack microbenchmark 4.1 reads from, and the base of every later 4.4 A/B this round.
5. **The rest.** Every other qualifying candidate is recorded `runner-up`, with its verdicts:
   not stacked, and re-proposed when the lane next runs, if it runs and the rules still argue
   for it.
   The rest are `not a win`, with the reason. Nothing else changes on the stack.

Either way, write one line in each row's file for arm_preflight's prior-outcome check:
`- outcome: <win | runner-up | not a win | blocked:<check>> \`KEY=value\` …`, one backticked
setting per changed knob, always `key=value`: `NAME=value` for an env var, `--flag=value` for a
vLLM flag (`--flag=true` for a bare one), `tp=2` / `dp=4` for a layout, so `ledger.py` matches a
later arm that sets the same flag to the same value.

**Budget.** The serving lane is counted on its own, not against a gap's 12: at most 3 server
starts per session (captures, candidate arms, bisection steps and FP8 memory retries, companion
requests included) and one accuracy check (the needle probe's brief `action: serve` and the
`mmlu_pro` eval, both for the arm about to be kept; a second only for `drop_speculative` after
the bundle failed its check, 4.6), as step 1b sets out, plus the layout win's forward-bench jobs.
Count them, from the results' job ids, in **Spend** and against the campaign's limit like every
other launch. Count before every further lane start (wave 2, a bisection step, an FP8 memory
retry), not only after: a server the serving bench relaunched on its own after that server had
started (a stall or crash retry) is a start too; a resubmit of a job the cluster never ran is not
(step 4.6), nor is a job whose image never pulled. When the count reaches 3, start nothing more
and record the rest `not measured: lane budget`.

## Step 5 — Combine

When every row has a class, release your slots and send {{agent:tpu-forward-bench}} one
`forward-bench-request`, `label: combine`: a `verified` arm marked baseline (the pinned image with
the last verified stack's `plugin`, none in round 1), and a `stack` arm with `plugin` from `stack` and the stack's `overrides`, `plan: {full: true}`,
`repeats: 2`, `hardware` the stack key. Write `COMBINED.md`: per gap its ms, closed % and own
gain; the product of individual speedups beside the measured combined speedup (a shortfall means
wins overlap; name which); and the served gain, modelled, as
`(busy + idle) / (busy / speedup + idle)` with coverage and noise.

Send {{agent:tpu-critical-review}} `COMBINED.md` (`kind: claim`) with the job ids, the image digest,
the `stack` commit and the result's `replay`. A combined speedup that is not significant is a stop:
review it with `kind: stop` before skipping step 6.

## Step 6 — End-to-end serving bench

Read the source job's recipe back from `{{runs}}/<run_id>/artifacts/<job-id>/recipe.yaml`, fetching
it with `{{runtime}} compute job artifacts --job-id <job-id>` when absent. Write `e2e/launch.sh` beside the ledger: its server env, pre-steps and
server command, unchanged; tpu-serving-bench arms the profiler and applies each arm's
`plugin.patch`. When a serving row won (4.6), the recipe is the stack's serving config:
`serving/stack-r<round>/launch_vllm.sh` from the latest win, which already carries its flags,
env and patches.

Then send {{agent:tpu-serving-bench}} one `serving-bench-request`, `action: bench`, `label: e2e`,
with only the `plugin` changed between arms, and save it and its result as
`bench/e2e.request.json` and `bench/e2e.result.json`:

- `engine` as recorded, `model` the source job's model id, `tpu` as in step 0, `hardware` the
  stack key, `profile: true`;
- `arms`: `stack` (marked baseline: the pinned image, `plugin` from `stack`) and one arm per
  `needs-e2e` row. No baseline arm: the last verified stack was measured when it passed;
- the workload: the source's `bench_request` (one request per shape when it has one per shape,
  `label: e2e-<shape>`), else `deployment` (`e2e/launch.sh`, the recipe's port and inputs) and
  `client_args`: recipe.yaml's lengths as `--isl-osl`, its concurrency as `--concurrency`,
  `--engine <engine>`, `--model` and `--tokenizer` as the model id; no exploratory flags.

1. **Check** the result is `measured` and each arm's `status` is `ok`. A stack arm with
   `patch.exit` 4 (`base_mismatch`) means the repo's `base` is not the pinned image's: stop
   `blocked` with its outcome. `failed`: re-send its `replay` (or the request) once as `e2e-r2`,
   then stop `blocked`.
2. **Profiles** came back as each arm's `traces`, captured by tpu-diagnostics in the delegate, with
   their `ml_diagnostics_urls`; record the links. For Hugging Face decoder LLMs, also delegate a
   `tpu-diagnostics` read of Step 6's captured served prefill/decode traces with `sol_context` so
   `sol_gaps` (`sol_e2e_gaps.json` and `stopping_signal`) refreshes after each kept E2E stack. The
   capture is never a measurement.
3. **Compare** the stack per cell against the last verified stack's step-6 `summary_json` (round 1:
   the entry baseline): `output_tokens_per_s`, `ttft_p50_ms` and `tpot_p50_ms`, beside the step-5
   projection. A miss over ~30% names what the microbenchmark missed. Report the same cells against
   the entry baseline as the cumulative gain. At each target point, read the verdict:

   ```bash
   python3 {{script:close-gaps/arm_verdict/cli.py}} verify \
     --baseline <last verified stack summary.json> --candidate <stack summary.json> \
     --point <isl>:<osl>:<concurrency> --latency-cost tradeoff \
     [--ttft-limit-ms <limit>] [--itl-limit-ms <limit>] --json
   ```

   A stack that reads `DISCARD` at a target point loses to the last verified stack, and one that
   reads `INCONCLUSIVE` there has not shown it wins: neither is verified. The round's wins are kept
   on `stack` (plugin and serving config) for the next round, and the last verified stack stays.
4. {{agent:tpu-critical-review}} the E2E A/B (`kind: claim`) with the result, its `report`, each arm's
   `summary_json` and `bench_request`, and the `replay`.

## Step 7 — Accuracy

Send {{agent:tpu-serving-bench}} `action: eval`, `engine` as recorded, `label: accuracy`, `model`
the source job's model id, `tpu` as in step 0, `hardware` the stack key, `config` as recorded at
start, `arms` the `stack` arm (the pinned image, `plugin` from `stack`) plus, when the config has
no recorded baseline, a `baseline: true` arm on the unpatched image, `vllm_server_cmd` the
`vllm serve` command in `e2e/launch.sh`, `limit: 100`, and `run_id`. It gates against the
config's recorded score; with none, the baseline arm runs first and its score is recorded as the
config's baseline for every later round. Save both as `bench/accuracy.request.json` and
`bench/accuracy.result.json`.

1. A regression, a failed review, a `gate` other than `pass`, or an arm with `patch.exit` 4 stops
   `blocked` with the evidence; the stack is kept, and nothing is bisected.
2. When the stack introduces quantization changes (`classify` via
   {{script:accuracy-check/accuracy_gate.py}}), run the machine-checked final gate before
   accepting the round (passing `--change-kind quantization` because any plugin code patches in the
   stack are already parity-checked per arm in 4.4):
   `python3 {{script:accuracy-check/accuracy_gate.py}} verdict --change-kind quantization --stage final --needle-report <needle_report.json>`
   passing Step 7's `mmlu_pro` candidate file (`--candidate-task-file`) alongside either Step 7's
   `--baseline-task-file` (when Step 7 ran a live baseline arm) or the recorded baseline
   (`--baseline-task-score <score> --baseline-sample-len <n>` from the Step 7 result's recorded
   baseline arm when no live baseline arm ran) per {{reference:common/accuracy-protocol.md}}. If no
   `needle_report.json` was captured for the current stack (including when round 2+ or Step 4 added
   plugin code patches after 4.6's capture), capture a fresh `needle_report.json` against the
   current stack first via {{agent:tpu-serving-bench}} `action: serve` + port-forward (then
   `action: stop`). Any verdict other than `PASS` stops `blocked` with the gate report.
3. Otherwise record the result under `{{runs}}/<run_id>/artifacts/hill-climb/<job-id>/` and write
   `FINAL.md` beside the ledger: each row's class and closed %, projected vs measured gain, the image
   digest, the `base` and `stack` commits, and what is still open. When `sol_e2e_gaps*.json` passes
   exist under `{{runs}}/<run_id>/artifacts/`, `e2e_gap_closure.{json,md}` is refreshed there
   automatically (and preserves any `--action <op_key>="<note>"` annotations passed via
   `sol_analyzer --gap_ledger`).

## Step 8 — Image

After step 7 passes, send {{agent:tpu-code-stack}} `push` with `name: <model-slug>-hill-climb`.
`recorded` puts its `image` digest in `FINAL.md` as the next campaign's image. `skipped` is recorded
with its reason (a runtime with no `compute image` command, or no registry on the profile, is
`skipped`). If query understanding recorded docker unavailable or no registry, record the skip
without delegating.

Then start the next round: when steps 6 and 7 passed, the stack and its step-6 result become the
last verified stack. Increment `Round` in the ledger. Before triage, profile the stack itself: send
tpu-forward-bench step 0's request with its one `baseline: true` arm's `plugin` set to `stack`,
`profile: true` and `label: base-r<round>`, and go to step 1 with that result as `baseline` and
every row so far in `tried`. The stack keeps growing on
the same `base`; the entry baseline never changes. A round
whose triage finds no gap above its 0.5% ceiling still runs: ask for the next ranks
(`plan: {top_k}` doubled) and the shapes no round has profiled yet.

## Rules

- Measured vs modelled, always labelled. Only step 6 is a measured served result.
- Every arm is the pinned image digest plus one patch from `base`, served with the stack's serving
  config. Never `:latest`, never a build.
- Serving configuration and layout come only from {{agent:tpu-sharding}}: never
  write a serving or mesh arm it did not return (4.6's `--gpu-memory-utilization` retry of an
  online FP8 arm, wave-2 composed layout arm, and `bisection_plan` steps derive strictly from
  tpu-sharding's returned candidates and `reported_only` members), and never re-rank its candidates.
- Every TPU job goes through a delegate: microbenchmark jobs only through tpu-forward-bench, servers
  and serving benchmarks only through tpu-serving-bench.
- Never touch the benchmark harness, never edit source and never run git: commits come only from
  tpu-pallas and tpu-code-arm, through tpu-code-stack.
- A gap file with no neighbour section is unfinished. No stop without a class and an artifact.

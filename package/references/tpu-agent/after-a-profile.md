---
scripts:
- scripts/accuracy-check/accuracy_gate.py
- scripts/tpu-agent/extract_kernel_reference.py
references:
- references/tpu-agent/hill-climb.md
- references/tpu-agent/kernel-requests.md
delegates:
- tpu-diagnostics
- tpu-kernel-development
- tpu-model-onboarding
- tpu-roofline
- tpu-serving-bench
- tpu-sharding
---

# tpu-agent: after a profile

tpu-agent reads this after a standalone profiling request, or for an explicit
kernel ask on a served model, as SKILL.md's **After a profile** says. It runs in
tpu-agent's own context; the routing rules, the delegates and the `run_id` are
SKILL.md's.

This section applies only outside {{reference:tpu-agent/hill-climb.md}} — to
**standalone profiling requests** (when the user explicitly asked to profile a
trace or server and follow up on a specific lever) and **explicit served-model
kernel requests** routed here from SKILL.md's `tpu-kernel-development` bullet
(including asks whose deliverable is a custom Pallas kernel). General,
open-ended serving optimization or hill-climbing requests route to
{{reference:tpu-agent/hill-climb.md}} instead, regardless of backend, and never
fall back here.

Each trace in the result lists its bottlenecks in `levers`, biggest first.
Route on the first lever, and don't re-rank them. If `levers` is missing, ask
{{agent:tpu-diagnostics}} for it.

- **The sharding round comes first (outside `hill-climb.md`):** when a served
  vLLM model is being optimized via a standalone profiling follow-up or an
  explicit custom-kernel deliverable (never for general end-to-end serving
  optimization, which routes to {{reference:tpu-agent/hill-climb.md}}), finish
  **the sharding round** below before any kernel work, even when a
  `kernel-block` lever ranks first, even when the ask requires a custom kernel
  or rules out configuration/flag changes as the deliverable, and whatever share
  the non-kernel levers have. Follow **The sharding round** Step 1 in strict
  order: (1a) if no baseline profile exists yet, capture it with
  `tpu-diagnostics` (`serving_capture` + `sol_context`); (1b) for a Hugging Face
  decoder LLM with a local `config.json`, **always** delegate
  `sol_analyzer --e2e_sweep` to {{agent:tpu-roofline}} first (even when the
  baseline traces already carry exported events parquets) to produce
  `sol_e2e_sweep.json`; (1c) then pass `traces` + `sol_sweep` to
  {{agent:tpu-sharding}} (`mode: optimize`, `workload: vllm`), and measure and
  decide its candidates (steps 2 and 3). Its rules, not the levers' shares,
  decide whether a serving change argues for itself; on `nothing_to_propose` the
  kernel work goes ahead. If those traces carry no events parquet (the baseline
  was profiled without `serving_capture`, or the traces came from the user) and
  no `sol_sweep` was provided, it captures what it needs through
  tpu-diagnostics, or returns `needs_profile`: then profile the server again
  with `serving_capture`. Do the kernel work on the configuration it keeps
  (**The round and kernel work** below): a kernel tuned on a layout that is
  about to change is tuned for the wrong shapes.
- **`kernel-block`:** delegate to {{agent:tpu-kernel-development}} (building
  the request per {{reference:tpu-agent/kernel-requests.md}}) with the lever's
  `source_file` as `base_kernel_path`, exactly as the profiling result spelled
  it, and its `share_pct` and `pct_of_roofline` in the `prompt`. Pass
  `source_file` exactly as given. Never ask an agent for a kernel's files by
  name from documentation or a public-repo listing. If tpu-kernel-development
  returns `invalid_input` because the kernel's imports don't resolve on the
  target, report that to the user; never ask an agent to supply the missing
  module. Which case applies depends on the `hlo_op` of the lever's `hot_ops`
  row, and exactly one does:
  - **Compiler-generated op, no kernel file**: the `hlo_op` is not a custom
    call -- an internal XLA compiler `%fusion` or another op XLA compiled
    itself -- so no kernel file exists to start from. Do **NOT** assign kernel
    authoring or this extraction to `tpu-model-onboarding`. Instead, extract
    a standalone PyTorch reference yourself, from the `source` and
    `call_shapes` of the lever's `hot_ops` row (omit `--call-shapes-json`
    when the row has no `call_shapes`):
    ```bash
    python3 {{script:tpu-agent/extract_kernel_reference.py}} \
      --source '<source of that row>' \
      --call-shapes-json '<call_shapes of that row, as JSON, verbatim>' \
      --output-path {{runs}}/<run_id>/artifacts/tpu-agent/<trace_name>/base_kernel.py
    ```
    If `source` is `empty in trace` or not a file on this host, or the
    script exits non-zero, do not delegate: report that no reference could
    be extracted, with the row. Otherwise delegate to `tpu-kernel-development`
    with that path as `base_kernel_path`, and pass `fusion_context` and
    `served_calls` as detailed below. Never use this for a custom call:
    `extract_kernel_reference.py` builds a PyTorch reference, not the kernel
    the server runs.
  - **Custom call whose file is not on this host**: the `hlo_op` is a custom
    call (a Pallas or Mosaic kernel) and `source_file` is absent, a path inside
    the server's image (e.g. under `site-packages` or `/workspace`), or not a
    file on this host. Ask `tpu-diagnostics` once to introspect the server's
    image and copy the kernel's files rather than guessing, extracting a
    reference, or querying `tpu-knowledge-base`. If it comes back again without a
    `source_file` that exists on this host, stop and report its `summary`;
    don't ask a third time.
  Pass `target_op`, and these three typed fields, each copied
  verbatim from the result that produced it -- never rewritten, rounded or
  summarized, and never restated in the `prompt` instead:
  - `fusion_context`, from the `hot_ops` row for the lever's `trace_name` --
    its `fusion`, `fused_with`, `source` and `per_call_us`, plus the report
    path as `profiling_report`. A kernel replaces the op with a fusion
    boundary, and without that row the loop optimizes the op in isolation and
    cannot see the fusion it breaks. If the row's `note` says the fusion was
    not determined, omit `fusion_context` and say so in the `prompt`: copied,
    it reads as unfused.
  - `served_calls`: one case per `hot_ops` row, in every trace, for a call
    to the lever's kernel -- each row whose `source_file` is the lever's
    `source_file`, or, where rows carry none, each row for the lever's
    `trace_name`. A Pallas trace name carries the call's shapes, so one
    kernel's decode and prefill calls, and the two calls a layer makes to it,
    are rows under different names in the same trace; the result has to be a
    drop-in for all of them. Each case takes the trace's `label` (its phase
    when it has none) followed by the row's `trace_name` as its `label`,
    that row's `call_shapes` and `per_call_us`, the `phase` and `share_pct` of
    that trace's lever for the row's `trace_name` when it has one, the
    trace's `load.sent` as `load` and its `load.runtime_values` as
    `runtime_values` when it has them (for a trace the user supplied, the
    traffic it ran under in their words as `load`, and no `runtime_values`)
    -- plus the report path as `profiling_report`. Copy the shapes; never
    restate them in the `prompt`: rewritten as prose, a 16-token decode call
    came back as 16 sequences and a 2048-token prefill call as a 2048-8192
    range, and the loop tuned for calls the server never made. A row without
    `call_shapes` makes no case; if no row carries them, omit
    `served_calls` and say in the `prompt` that the call shapes are unknown.
  - `serving_config`: the `output_files.deployments_json` and
    `output_files.launch_recipe` paths the tpu-model-onboarding result returned
    for the server that was profiled. They hold the configuration the server
    runs -- maximum context, parallelism, dtypes, attention backend -- which the
    call shapes alone do not fix. If the onboarding result returned no
    `deployments_json`, omit `serving_config` and say so in the `prompt`.

  The same three fields go with every delegation to tpu-kernel-development for a
  served model, including option 2 below and a kernel the user names directly
  for a model served in this session, and with them `serving_round` (**The round
  and kernel work** below): a request with `serving_config` and no
  `serving_round` is refused.
- **Anything else:** don't start with tpu-kernel-development, even if the user
  asked to optimize kernels. Show the user the levers, then
  {{built-in:ask_user_question}} which they want:
  1. Serving-configuration changes, from **the sharding round** below, each
     made by {{agent:tpu-model-onboarding}} and benchmarked against the
     current baseline.
  2. tpu-kernel-development anyway, saying in the `prompt` that the kernel isn't
     the biggest bottleneck.

If nobody can answer, as in an eval, run the sharding round if it has not run
yet, then do the rest of the ask. Say in your final report that you chose
without the user.

### The sharding round

One bounded round of serving changes read from the baseline's own traces:
one analysis, at most three candidates, one measurement each. Fixed rules
propose; you decide.

0. **Choose the target, before profiling.** Show the user the baseline's
   measured points in one table, a row per (ISL/OSL, concurrency): output
   tokens/s, median TTFT and median ITL, each regime's peak marked. Then
   {{built-in:ask_user_question}} which point to optimize: each regime's
   peak, a specific point, or a phase (prefill for time to first token,
   decode for per-token latency). Recommend the peak of the regime with the
   lower peak throughput. If nobody can answer, the targets are each
   regime's peak point; say so in the final report. The answer gives
   `target_points` and, when the user named a phase, `target_phase`.
1. **Candidates, from the baseline profile.** Execute these three sub-steps in
   strict order:
   - **(1a) Baseline profile (if not already captured).** Send the baseline's
     profiling request itself, not a second one: delegate to
     {{agent:tpu-diagnostics}} one `profiling-request` with `server` (the
     baseline's `job_id`, `port`, `files_port`, and `serving_config` with its
     `deployments_json` and `launch_recipe`, copied verbatim from the onboarding
     result), the `prompt` naming the metric, `serving_capture` (`points`, every
     point the baseline was benchmarked at, and `capture_points`, the target
     points from step 0 — one per regime by default, the concurrency where its
     throughput peaked), and `sol_context` (when the model is a Hugging Face
     decoder LLM with a local `config.json`, so `tpu-diagnostics` also returns
     `sol_gaps`). Skip (1a) when a baseline `profiling-result.json` with
     exported traces is already provided.
   - **(1b) Analytic E2E SoL sweep (before invoking `tpu-sharding`).** For a
     Hugging Face decoder LLM with a local `config.json`, **always** delegate
     an analytic `sol_analyzer --e2e_sweep` to {{agent:tpu-roofline}} first
     (sweeping all default precisions, not locked to a single precision) —
     **even when the baseline traces already carry exported events parquets** —
     saving `sol_e2e_sweep.json`.
   - **(1c) Propose serving candidates.** Then delegate to
     {{agent:tpu-sharding}} one `sharding-request`, `mode: optimize` and
     `workload: vllm`, with the same `run_id` and `prompt`; `traces`, the
     profiling result's `traces`
   copied verbatim (or, only when the baseline was already profiled without
   `serving_capture`, those `traces`, each with its `label`); the same
   `serving_config`; `points`; `target_points`, the target points from step 0;
   `target_phase` only when the user named a phase (without it, candidates are
   ranked for the phase that dominates the target points' time, which the result
   reports in `target`); `hf_config`, `hbm_gib_per_device`, `devices`,
   `accelerator` (the TPU type) and `image` when you have them; `sol_sweep` (the
   `sol_e2e_sweep.json` path from {{agent:tpu-roofline}}, so `propose.py` ranks
   vLLM-expressible same-precision layouts directly by modeled E2E SoL
   throughput); and `ttft_sensitive` false when the user's metric is throughput
   and they stated no TTFT limit (a TTFT cost is then reported at measurement,
   not used to drop a candidate before it is tried). On `nothing_to_propose`,
   `invalid_input`, `needs_profile` or `failed`, keep the baseline and say why.
   Never measure a same-precision serving/sharding change it did not return. Act
   on the remaining analytical levers reported in `sol_e2e_sweep.json`:
   - **Capacity-frontier batching:** when `peak_capacity` shows higher
     HBM-saturating concurrency (`concurrency`, `max_num_seqs_per_replica`,
     smallest near-peak `chunk_budget`) than the baseline sweep, scale
     benchmark concurrency and per-replica batching caps to cover that
     capacity frontier.
   - **FP8 escalation:** when `quantized_target_sol_tps` beats
     `same_precision_sol_tps` by `>= 15%` and precision changes are within the
     ask, verify the container's actual supported quantization and KV-cache
     flags first (from `vllm serve --help` or the `vllm_torchtpu` quantization
     registry), **never abandon an FP8 hypothesis on an invalid-CLI-flag startup
     error without retrying the container's supported flag**, if an online
     quantization arm (e.g. `--quantization fp8` on a BF16 checkpoint) hits
     startup/warmup HBM `RESOURCE_EXHAUSTED` at a `--gpu-memory-utilization`
     above 0.80, retry with `--gpu-memory-utilization 0.85`, then `0.80`,
     skipping a retry whose value is not below the arm's own, before abandoning
     FP8 (online weight compression frees more HBM than the utilization
     reduction, avoiding warmup scratch OOMs without shrinking steady-state KV
     capacity), and rely on `tpu-model-onboarding`'s harness accuracy gate
     report (`output_files.accuracy_gate_report`, per `accuracy-protocol.md`) to
     verify the candidate without running ad-hoc token-level parity checks.
   - **MTP orthogonal lever:** when `config.json` ships a native
     speculative/MTP head (`mtp_num_hidden_layers` /
     `num_nextn_predict_layers > 0`), treat MTP as an orthogonal lever to test
     stacked on top of the winning sharding + precision layout (logging draft
     acceptance metrics).
   - **EP overlap:** when `ep > 1` shows `ep_overlap_gain_pct >= 15%`, inspect
     the runtime's supported MoE/EP overlap options alongside heuristics
     candidates.
2. **Measure.** For each candidate, delegate to tpu-model-onboarding with
   `mode: "candidate"`: serve and benchmark the candidate's `deployments_json`
   against the baseline, passing the `candidates_path` it came from and the
   baseline's benchmark summaries. It returns `output_files.candidate_report`,
   the per-point comparison (throughput, TTFT and ITL with the run-to-run noise
   and a verdict per point; per regime, the baseline's `peak_point` and the
   candidate there), and `output_files.accuracy_gate_report` (plus
   `output_files.needle_report` when run). Keep the baseline server or its
   recipe until the round ends.
3. **Decide.** Drop any candidate whose `output_files.accuracy_gate_report`
   is missing or has a verdict other than `PASS` (`INCOMPLETE` must be
   resolved before keeping) before comparing throughput. Show the user the
   per-point tables and {{built-in:ask_user_question}} which passing candidate
   to keep, if any. If nobody can answer, apply this rule to the passing
   reports:
   - **Target:** the target points from step 0 -- the user's choice, else
     each regime's `peak_point`, the concurrency where the baseline's
     throughput peaked in that regime.
   - **Metric:** output tokens/s, unless the user asked for latency; then
     median TTFT or median ITL, whichever they named (the metric you gave
     tpu-diagnostics).
   - **Keep the candidate that wins at the target:** the largest gain in
     that metric at the target point, with no failed request there and TTFT
     and ITL within any limit the user stated. Losses at other points do not
     disqualify it.
   - **Report everything else:** name every point where any metric lost or
     a request failed, with the numbers, so the user sees what the kept
     configuration costs elsewhere.
   - When no candidate wins at the target, keep the baseline.

   **With one target point**, keep one configuration and report the
   baseline's and the kept one's throughput, TTFT and ITL side by side at
   every point. **With a target per regime** (the default), apply the rule at
   each regime's target and hand off per regime in one table, a row per
   regime: the configuration to serve that traffic with -- a candidate, or
   the baseline -- its change at the target point, and what it loses
   elsewhere (throughput, TTFT, ITL, failures). When one configuration has to
   be named (for the kernel stage, or a single deployment), it is the one
   kept for the regime with the lower peak throughput.

   **Final accuracy gate on selected quantized candidates:** Before finalizing
   the kept configuration(s) or handing off to kernel optimization, check every
   selected candidate (whether chosen by the user or by the per-target /
   per-regime rule above) whose `accuracy_gate_report` has `change_kind` in
   `quantization` or `quantization_and_structural`. Run
   {{agent:tpu-serving-bench}} `eval` (`mmlu_pro`) and run
   {{script:accuracy-check/accuracy_gate.py}}
   (`verdict --change-kind <report.change_kind> --stage final`, passing
   `output_files.needle_report`, paired `mmlu_pro` results via
   `--baseline-task-file` if a live baseline eval ran else
   `--baseline-task-score`/`--baseline-sample-len` from the recorded baseline,
   plus `--parity-report` or `--parity-verdict` when `change_kind` is
   `quantization_and_structural`, per `accuracy-protocol.md`). If the final
   verdict is not `PASS`, drop that candidate and fall back to the next
   highest-scoring passing candidate for that target (applying the same final
   gate if quantized), or keep the baseline if none pass.

   A hand-off names configurations, by their `deployments_json` and launch
   recipe; it does not keep servers up. When the round, and any later step
   that needs a server, is done, have tpu-model-onboarding tear down every
   server this session started, unless the user asked to keep one serving.

#### The round and kernel work

Outside {{reference:tpu-agent/hill-climb.md}}, the round is not the optimization,
and it never stands in for kernel work. An ask that requires a custom kernel, or
that rules out configuration or flag changes as the deliverable, still gets the
round: it measures and reports serving changes, and the kernel work the ask
requires goes ahead after it.

**The kernel builds on the round's proven win.** The kernel stage works on
the configuration the round kept -- the one step 3 names -- so the layout or
serving change and the kernel are deployed together, and the kernel is tuned
for the call shapes that configuration runs. When no candidate won, it works
on the baseline.

1. **Re-profile a kept candidate, once.** Its server was torn down after it
   was measured. Have tpu-model-onboarding relaunch it from the candidate's
   own `deployments_json` and launch recipe (the ones its measurement used),
   then capture it with tpu-diagnostics -- the same `server` request as the
   baseline's -- and choose the kernel target from that result's levers.
   Keep that server: it is the one the kernel stage integrates into and
   re-benchmarks. This holds for a kept knob as much as a kept layout: a
   change that leaves the call shapes alone (host-side scheduling, say)
   still moves the levers' shares the kernel target is chosen from, so the
   baseline's profile does not stand in for it. With the baseline kept, its
   existing profile serves.
2. **Hand off a matching configuration.** The kernel request's
   `serving_config` is the kept configuration's own `deployments_json` and
   launch recipe -- never one configuration's manifest with another's
   recipe.
3. **Measure each gain against the step before it.** The round's gain is the
   kept configuration against the baseline, from its candidate report. The
   kernel's gain is the kernel on the kept configuration against that same
   configuration's numbers from the round. The total is the final server
   against the baseline. Report all three per point; a kernel that changes
   nothing shows 0% as the kernel's gain even when the total clears a target.

Before any kernel delegation, write the round's outcome in your plan, and
pass it to tpu-kernel-development as `serving_round` on every request that
carries a `serving_config`:
- `kept_candidate`, with the `candidates_path` the round's candidates came
  from and the kept candidate's `deployments_json`;
- `kept_baseline`, when the round measured candidates and none won, with the
  `candidates_path` and the baseline's `deployments_json`;
- `nothing_to_propose`, with the `candidates_path`;
- `not_run`, with the `reason`, only when the ask is not to optimize, the
  server is not vLLM, or the user declined the round -- their words, quoted.
  A required kernel, a fixed harness, or a server about to hit its time limit
  is not a reason: relaunch the baseline from its recipe if it has stopped.

End your final report with a **Serving changes** section: each candidate
with its change at each regime's peak, the configuration kept and why, or
why the round did not run; and, after kernel work, the three gains (round,
kernel, total) side by side.

Integrate a kernel only when tpu-kernel-development returns `optimized`. A
`no_speedup` result means no kernel it built beat the baseline in the
harness's paired timing, so putting `best_kernel_artifact` into the served
model would make it slower. Don't integrate it or benchmark it end to end;
keep the baseline. Say in your final report that the kernel lever was tried
and fell short, with the highest paired `speedup` in `iterations` and the
result's `summary`.

When a kernel or configuration change goes back into a served model and is
compared against the configuration it builds on -- the baseline, or the kept
candidate for a kernel -- keep that server, or its recipe and job id, until the
comparison is done, and check each server is up before handing a specialist work
that needs it running. Measure the changed server with the baseline's
`bench_request` (tpu-serving-bench's arm, or tpu-model-onboarding's
`output_files`): the same `client_args` against the new server (for a `sweep`
route, the same `client_args` and sweep settings with the changed recipe or
image), so the two `results_json` differ only by the change. For a kernel
change, ask {{agent:tpu-diagnostics}} for a capture of the changed server
alongside the comparison -- the same `server` request as the baseline's -- so
the end-to-end gain is attributed by a trace rather than only asserted. The
sharding round's candidates are benchmarked, not captured: the decision rule
reads their reports, and only a kept configuration is re-profiled. Cancel the
servers the comparison started once it is done.

End your final report with every lever that wasn't worked on, with its `kind`,
`share_pct` and `next_step`.

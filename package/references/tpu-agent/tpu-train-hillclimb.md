---
name: Training Hill-Climb Orchestrator
description: Session lifecycle, operating constraints, hypothesis queue, verification gates, and stopping rules for TPU training hill-climbing.
references:
- references/tpu-train-roofline/agent.md
- references/tpu-train-roofline/workflow-and-conventions.md
scripts:
- scripts/tpu-train-roofline/cli.py
---

# Training Hill-Climb Orchestrator

Initial training hill-climbing orchestrator reference. This document defines the session lifecycle, operating constraints, hypothesis queue, verification gates, and stopping rules driven by `tpu-train-hillclimb`.

All specialist work routes through the training package's existing delegates (no additional subagents are required here):
- Profile capture, XProf trace reads, and diagnostic-vector extraction → {{agent:tpu-diagnostics}} ({{schema:profiling-request.json}}).
- Training device-mesh and sharding analysis/proposals → {{agent:tpu-sharding}} ({{schema:sharding-request.json}}, `workload: "trainer"`).
- TPU hardware characteristics, rematerialization, framework/kernel knobs, and XLA/libtpu documentation → {{agent:tpu-knowledge-base}}.
- Deterministic analytical roofline bounds and parallelism/remat sweeps → run `python3 {{script:tpu-train-roofline/cli.py}}` directly via `shell` following {{reference:tpu-train-roofline/agent.md}} and {{reference:tpu-train-roofline/workflow-and-conventions.md}} (do not invoke `tpu-train-roofline` via `Skill` on the main thread, which narrows active session tools).

Pass the session `run_id` verbatim on every delegation.

---

## Target, Metric, and Supported Backends

- **Goal**: Maximize steady-state training throughput (`tokens/sec/chip`, MFU, or lowest steady-state step time) on Cloud TPU without changing model training math.
- **Supported compute backends**: Any compute backend reported `ok` or `warn` (not `fail`) by `{{runtime}} compute --package {{package_tag}} preflight --json` that can launch the target training workload (using a container image pinned by `@sha256:...` digest — never `:latest` or a mutable tag — on container-based backends whose profile defines an `image` setting, such as `gke_job`); when the prompt or workspace explicitly supplies its own training or benchmark runner, use that runner's documented commands, slice specification, image handling, and trace-retrieval/verification steps in place of `{{runtime}} compute`.
- **Primary metric**: Steady-state training throughput (`tokens/sec/chip` or median steady-state step time) measured after compilation and warmup steps complete. Cold-start / compile-step numbers are diagnostic only.
- **Secondary diagnostics** (recorded per run, not optimized in isolation):
  - HBM peak per chip and memory headroom.
  - Compile time.
  - Diagnostic vector (from {{agent:tpu-diagnostics}} and XLA compiler logs): roofline side (`compute` vs. `memory`) and distance from peak, per-op step-time breakdown and fusion status, DMA idle %, HBM bandwidth utilization %, VREG spill count, and collective latency breakdown (`all-reduce`, `reduce-scatter`, `all-gather`, `all-to-all`).
- **Correctness / parity gate**: Per-step training loss and gradient-norm curves must match the baseline within the prompt's tolerances (no NaNs, Infs, or loss divergence). Structural graph rewrites and custom kernels must additionally satisfy dual-precision mathematical equivalence (see Binding 5 below).

---

## Fixed Operating Bindings

1. **Three hypothesis origination paths only**: Every hypothesis added to the queue must carry explicit evidence from one of three sources:
   - **Profile-grounded**: Offending XProf segment or diagnostic-vector entry flagged by {{agent:tpu-diagnostics}} (or XLA compiler log spill/barrier evidence).
   - **Symbolic / analytical**: Roofline headroom model, memory-capacity/mesh-fit derivation, or algebraic commutativity analysis over the execution graph.
   - **Iterative-debug**: Numerical-parity failure trace, OOM diagnostic, or compiler/hardware constraint identified in a prior iteration.
   Speculative hypotheses without evidence are not admitted to the queue.

2. **One change per experiment**: Isolate one logical change per run — a single sharding/mesh move, a rematerialization/offload policy change, a targeted XLA/framework flag update, or a bounded tile/config sweep. Only combine multiple changes when they are explicitly coupled (for example, adjusting micro-batch / gradient accumulation with a mesh change to preserve global batch size), and record why they must be tested together.

3. **Check native framework capabilities and XLA HLO fusion first**: Before proposing graph rewrites or custom kernels, inspect the training framework's built-in config flags (e.g., MaxText / TorchTitan sharding, remat, attention, and XLA flags) and post-optimization HLO (`--xla_dump_to`). Do not write custom kernels for operations XLA already fuses, and account for fusion-boundary overhead (breaking surrounding XLA fusions can regress end-to-end step time even if an isolated op speeds up).

4. **Steady-state measurement and Amdahl headroom screening**: Exclude compilation and warmup steps from timing. Before generating new profile-grounded hypotheses, filter candidate ops by Amdahl's Law — prioritize ops with meaningful step-time share (e.g., `>= 3%` of step time) and recoverable roofline headroom (e.g., `share * headroom >= 1.5%`).

5. **Numerical and mathematical equivalence gate**:
   - Every candidate training run must complete cleanly and match baseline per-step training loss and gradient norms within tolerance (defaulting to strict parity with no divergence when no explicit threshold is stated).
   - For structural graph rewrites, code refactors, or custom kernels, verify against an unoptimized FP32 reference using autodiff reference gradients (`jax.vjp` in FP32 for JAX or FP32 autograd in PyTorch):
     - *FP32 exactness gate*: forward outputs and leaf gradients match the FP32 reference (relative difference `< 1e-4`).
     - *Hybrid-precision parity gate*: production precision (e.g., BF16/FP8 activations/gradients with FP32 accumulators) stays within tight bounds (relative difference `< 2.5e-2`) with no NaNs/Infs.
     - *CPU interpret bisection*: if a Pallas kernel fails numerical parity, run it with `interpret=True` on CPU against the FP32 reference to separate mathematical bugs (CPU fail) from compiler lowering / memory pipelining bugs (CPU pass, TPU fail).
   - Any candidate that fails numerical parity is **rejected** regardless of throughput gain.

6. **Semantic preservation**: No optimization may alter the model's mathematical definition, effective global batch size, optimizer semantics, or output/gradient distribution beyond numerical precision tolerance without explicit user approval.

---

## Select optimal sharding

**Select optimal sharding:** Propose a better sharding. For training typically max FSDP is optimal for less than 1,000 chips.

- Delegate training mesh and sharding analysis/proposals to {{agent:tpu-sharding}} (`mode: "start"` before profiling or `mode: "optimize"` after profiling, with `workload: "trainer"`), checking axis divisibility (heads, hidden size, experts, batch/micro-batch), HBM capacity, and the prompt's allowed tunable knobs.
- Prefer maximizing FSDP across available chips under 1,000 chips when weights/optimizer state fit and activation/collective overheads allow, falling back to adding tensor/pipeline/context/expert parallelism only when HBM limits, sequence length, MoE routing, or collective bottlenecks require it.
- Combine sharding tuning with other unlocked training axes — activation rematerialization and offload, framework/kernel hyperparameters, and XLA/libtpu compiler flags — testing one hypothesis per experiment.

---

## Campaign State, Start, and Resume

Store campaign state under `{{runs}}/<run_id>/artifacts/train-hillclimb/`:
- `session.json`: Target workload, framework, hardware (`accelerator_type`, `job_chips`, `job_hosts`), pinned `@sha256:...` container image digest (when applicable), tunable scope, parity tolerances, stopping budget, baseline metrics, incumbent best config, and consecutive non-win counters.
- `queue.md`: Priority-ordered hypothesis queue (`Standing Queue`, `Wins So Far`, `Refuted`) with class, origination path, evidence pointer, expected gain, accept/reject criteria, and dependencies.
- `RESULTS.tsv`: Append-only tab-separated experiment ledger (`experiment_id`, `class`, `hypothesis`, `verdict`, `step_time_ms`, `tps_per_chip`, `hbm_peak_gib`, `parity_pass`, `vreg_spill_delta`, `compile_time_s`, `diagnostic_vector_delta`, `notes`).
- `<experiment_id>/`: Per-experiment directory holding `experiment.md`, `metadata.json`, `diagnostic_vector.json`, `parity_result.json`, and any HLO/constraint logs (`hlo_pre.txt`, `hlo_post.txt`, `constraint_log.md`).

### Resume

If `session.json` and `RESULTS.tsv` already exist for this campaign:
1. Read `session.json`, `queue.md`, and `RESULTS.tsv` to recover the incumbent best configuration, baseline metrics, open queue items, and consecutive non-win counters.
2. If the user asked only for status, summarize the recorded state and stop.
3. Otherwise resume at the next open step in the **Core Optimization Loop** without re-running completed baseline work.

### Start (Session Initialization)

1. **Record specification**: Write the extracted parameters, tunable knobs, fixed invariants, parity gate, and stopping budget into `session.json`.
2. **Baseline profiling run (Step 0)**:
   - Ensure the default configuration is saved and validated at any requested best-config output path so a verified fallback is always on disk.
   - If a verified baseline run and profile are not already supplied, run the default configuration on TPU for 5–10+ steady-state steps via `{{runtime}} compute` (or the prompt/workspace-supplied runner when provided) with profiling enabled (and `--xla_dump_to` / compiler logging when permitted).
   - Record baseline steady-state step time, `tokens/sec/chip`, HBM peak, and reference per-step training loss and gradient norms in `session.json` and `RESULTS.tsv`.
   - Delegate baseline trace analysis to {{agent:tpu-diagnostics}} to produce the baseline `diagnostic_vector.json`.
3. **Roofline target (Speed-of-Light) & parallelism sweep**: Run `python3 {{script:tpu-train-roofline/cli.py}}` directly via `shell` following {{reference:tpu-train-roofline/workflow-and-conventions.md}} (start with `--selftest`, then pass `--sweep-parallelism` by default — using `--sweep-parallelism auto` with constraint flags matching the allowed tunable knobs, or an explicit `parallelism_candidates` / `@candidates.json` list — without invoking `tpu-train-roofline` via `Skill`, which narrows active session tools) to determine whether the baseline is compute-, HBM-, or collective-bound, gate candidate parallelism/sharding/rematerialization schemes against HBM capacity before spending TPU benchmark time, and estimate recoverable headroom (falling back to hardware peak FLOPs / HBM / ICI specs from {{agent:tpu-knowledge-base}} if needed). Explicitly label all numbers from `tpu-train-roofline` as **modelled** estimates, not empirical measurements.
4. **Seed the hypothesis queue**: Populate `queue.md` with initial evidence-grounded hypotheses filtered by Amdahl headroom, prioritizing **Select optimal sharding** (via {{agent:tpu-sharding}}, `workload: "trainer"`) alongside high-leverage rematerialization, framework/kernel, and XLA flag hypotheses within the allowed tunable scope.

---

## Core Optimization Loop

Run autonomously one experiment per iteration (do not batch unrelated changes or pause for per-step confirmations):

1. **Pull or generate**: Pull the highest-priority dependency-satisfied hypothesis from `queue.md`. If the queue is empty or all remaining items are blocked or inapplicable, delegate profiling of the current incumbent to {{agent:tpu-diagnostics}} to refresh the diagnostic vector and file new profile-grounded hypotheses.
2. **Design & isolate**: Implement the single change on an isolated experiment branch or candidate config file under `<experiment_id>/`:
   - Route sharding/mesh hypotheses through {{agent:tpu-sharding}} (`workload: "trainer"`).
   - Query {{agent:tpu-knowledge-base}} for hardware constraints, rematerialization policies, and XLA/libtpu flags.
   - Inspect native framework flags and HLO dumps before making code changes.
3. **Static & pre-launch screening**: Validate config syntax, schema, and axis divisibility. When HLO dumps or compiled executables are available, check `compiled.cost_analysis()`, `compiled.memory_analysis()`, unexpected VREG/VMEM spills, and host-device sync barriers before committing full cluster time.
4. **Run & measure on TPU**: Execute the candidate on TPU via `{{runtime}} compute` (using the pinned container image digest when applicable, or via the prompt/workspace-supplied runner when provided), collecting warmup-filtered steady-state step time, `tokens/sec/chip`, HBM peak, and per-step loss and gradient norms. Capture an XProf profile on winning runs or diagnostic investigations and analyze it with {{agent:tpu-diagnostics}}.
5. **Verify parity & issue verdict**:
   - **Accept**: Run completes cleanly, passes numerical parity (and dual-precision/autodiff checks for structural/kernel changes), improves steady-state throughput above measurement noise (default threshold `>= 3%` bucket gain or `>= 1–5%` end-to-end gain, or any strictly verified end-to-end win when tuning flags/configs), and introduces no unacceptable HBM or VREG-spill regression. Promote the candidate immediately as the new incumbent and update the best-config deliverable on disk.
   - **Reject & autorevert**: If the run crashes, OOMs, fails numerical parity, regresses throughput, or is flat within noise, revert the candidate change immediately and mark the hypothesis `refuted` with the observed root cause or constraint. For structural/kernel parity failures, optionally file a bounded iterative-debug follow-up (max 3 iterations for graph rewrites, max 5 for kernels) recording each narrowed constraint in `constraint_log.md`.
6. **Update ledgers & queue**:
   - Write `<experiment_id>/experiment.md` summarizing hypothesis, change, measurements, parity status, and diagnostic delta.
   - Append a row to `RESULTS.tsv`.
   - Strike the resolved item in `queue.md`, append to `Wins So Far` or `Refuted`, merge any new evidence-grounded hypotheses (never overwriting existing queue entries), and update consecutive non-win counters (per class and across classes).

---

## Hypothesis Taxonomy and Core Methods

| Class | Origination | Primary routing | Accept criteria | Reject criteria |
| :--- | :--- | :--- | :--- | :--- |
| `sharding-mesh` | Profile or symbolic | {{agent:tpu-sharding}} (`workload: "trainer"`) | Parity passes AND steady-state throughput up (or collective/HBM bottleneck reduced with non-negative TPS) | OOM, illegal divisibility, parity fails, or TPS flat/down |
| `remat-offload` | Profile or symbolic | {{agent:tpu-diagnostics}} + {{agent:tpu-knowledge-base}} | Parity passes AND enables faster batch/mesh or lowers step time | Parity fails, OOM, or recompute overhead outweighs savings |
| `config-tune` / `xla-flags` | Profile | {{agent:tpu-diagnostics}} + {{agent:tpu-knowledge-base}} | Parity passes AND steady-state throughput up without OOM/spill regression | Parity fails, compile failure, or TPS flat/down |
| `graph-rewrite` / `code-refactor` | Symbolic or profile | Direct edit + {{agent:tpu-diagnostics}} | Dual-precision/autodiff parity passes AND HLO barrier or collective payload reduced AND TPS non-negative | Parity fails, HLO unchanged, or TPS down |
| `kernel-tune` | Profile or iterative-debug | Direct edit + {{agent:tpu-diagnostics}} | Dual-precision parity passes AND target op time down AND no new VREG spills | Parity fails after bounded debug limit, op flat, or fusion tax regresses E2E TPS |

Apply systematic reasoning rather than brute-force sweeps:
- **Symbolic graph refactoring & commutativity**: Move reductions before collectives where mathematically commutative to shrink collective payloads.
- **Compiler overhead detection**: Track VREG spills, DMA idling, and host-device sync stalls from XLA logs and XProf traces.
- **Roofline latency modeling**: Compare measured step/op time against hardware compute/HBM/ICI ceilings to focus effort on binding resources.
- **Execution-graph unblocking**: Replace dynamic trace/runtime barriers with compile-time-resolvable constructs.
- **Iterative constraint narrowing**: On structural/kernel parity failures, record the exact hardware or lowering constraint violated before retrying.
- **Fusion-boundary cost accounting**: Verify that custom-call boundaries do not break surrounding XLA fusions for a net slowdown.

---

## Halt Rules and Single-Iteration Debug Mode

- **Class pause**: After **3 consecutive non-wins** in the same hypothesis class, pause that class and rotate to the next-priority class.
- **Campaign stop & ceiling analysis**: Stop the loop and produce a ceiling analysis when any of these conditions holds:
  1. **3 consecutive non-wins** across classes.
  2. **Budget limit reached**: User-specified max rounds, launch budget, wall-clock limit, target speedup, or the default hard cap of **120 experiments**.
  3. **Queue exhausted**: No dependency-satisfied, in-scope hypotheses remain above the Amdahl recoverable-headroom threshold.
  The ceiling analysis must state which optimization axes were exhausted, which diagnostic-vector buckets remain unimproved, and what out-of-scope change (e.g., hardware topology, precision policy, or new framework/kernel support) would be required to push further.
- **Single-iteration debug mode**: When requested via `tpu-train-hillclimb`, override unbounded continuation: complete baseline profiling and hypothesis generation, execute and verify **only one** top-ranked actionable proposal, update campaign state and best-config deliverable if it wins, release any unneeded TPU jobs/slots, and proceed directly to **Session Conclusion**.

---

## Session Conclusion

When the loop stops (or on user request):
1. Verify that the best accepted configuration is persisted and valid at the requested best-config output path (falling back to the verified default config if no candidate improved on baseline).
2. Release or confirm cleanup of any TPU jobs/slots created during the session.
3. Write `session_summary.md` under `{{runs}}/<run_id>/artifacts/train-hillclimb/` (and any user-requested report path) containing:
   - Baseline vs. best measured metrics (step time, `tokens/sec/chip`, speedup, HBM peak, and numerical parity verdicts), explicitly distinguishing **measured** vs. **modelled** numbers.
   - Summary table of all evaluated hypotheses from `RESULTS.tsv` (class, change, metrics, parity verdict, accept/refute rationale).
   - Ceiling analysis (if halted) and key wins or refuted constraints.
   - Numbered citations with URLs for any {{agent:tpu-knowledge-base}} facts used.

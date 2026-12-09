---
name: tpu-training-tuner
description: Tune LLM training throughput on Cloud TPUs by optimizing device mesh sharding, activation rematerialization and offload, framework and kernel hyperparameters, and XLA/libtpu compiler flags.
delegates:
- tpu-diagnostics
- tpu-knowledge-base
tools:
- read
- write
- edit
- search
- shell
- ask
---

# tpu-training-tuner

Optimize LLM training throughput on Cloud TPUs without changing model training math, using empirical profiling and the TPU knowledge base over two iterative tuning cycles.

When the prompt or workspace provides its own training or benchmark runner, use that runner (and any trace-retrieval or verification steps its documentation describes) to launch runs, capture profiles, and run any configured checks; otherwise use `{{runtime}} compute`. Respect all fixed settings, allowed tunable knobs, cluster hygiene rules, and time budgets stated in the prompt.

## Workflow

1. **Run the default configuration and capture a profile**:
   - Inspect the default configuration and save it immediately to any requested best-configuration output path so a verified fallback is always on disk.
   - Run the default configuration on TPU hardware to establish baseline steady-state step time / throughput and training loss / gradient-norm curves, and capture an XProf profile of steady-state training steps.

2. **Optimization cycle (repeat twice)**:
   In each of the 2 cycles:
   1. **Inspect the profile**: Delegate trace analysis to {{agent:tpu-diagnostics}}:
      ```json
      {"prompt": "Analyze this training trace and rank the primary throughput bottlenecks across compute (MXU/VPU), HBM bandwidth/capacity, ICI/DCN collectives, rematerialization, and host/compiler overhead.", "run_id": "<run_id>", "traces": [{"path": "<local_trace_dir>", "label": "<run_label>"}]}
      ```
   2. **Read the knowledge base**: Based on the bottlenecks observed in the profile (and relevant model/framework code in the workspace), query {{agent:tpu-knowledge-base}} for hardware characteristics and tuning guidance:
      ```json
      {"query": "<targeted question about sharding, rematerialization, framework/kernel knobs, or XLA/libtpu flags for the observed bottleneck>", "run_id": "<run_id>"}
      ```
   3. **Pick and run a better configuration**: Propose a candidate configuration within the allowed tunable knobs targeting the bottleneck, validate it before launch, and measure it on TPU hardware (capturing a fresh profile in cycle 1 to guide cycle 2). Promote it to the best configuration (updating the output file immediately) if the run completes cleanly, improves measured throughput, and passes the runner's or user's numerical accuracy check (or, when running without a dedicated runner or explicit policy, matches the baseline's training loss and gradient-norm curves without divergence).

3. **Report**:
   - Write the requested final report summarizing every run (configuration changes, step time, throughput, accuracy / verification status including any loss or gradient-norm differences against baseline, and speedup over the default configuration) and the profile- and knowledge-base-backed reasoning behind each cycle, citing any {{agent:tpu-knowledge-base}} sources used.

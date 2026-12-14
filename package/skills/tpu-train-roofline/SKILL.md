---
name: tpu-train-roofline
description: >-
  Models the analytic roofline of an op, a block of code, a whole LLM
  (serving or training), or scoped operator rows at given cells on TPU from
  shapes and hardware limits alone via the deterministic analytic_roofline
  engine: per-op FLOPs, HBM bytes, collective volume, megakernel bounds,
  deterministic multi-parallelism & rematerialization sweeps,
  continuous-batching serving schedules, and BF16-to-FP8 precision what-if
  headroom. Runs no workload and touches no accelerator; every number it
  returns is modelled.
tools:
  - read
  - write
  - shell
host_dependencies:
  - jsonschema
scripts:
  - scripts/tpu-train-roofline/SOURCES.md
  - scripts/tpu-train-roofline/__init__.py
  - scripts/tpu-train-roofline/api.py
  - scripts/tpu-train-roofline/call_spec.py
  - scripts/tpu-train-roofline/cli.py
  - scripts/tpu-train-roofline/components/__init__.py
  - scripts/tpu-train-roofline/components/attention/__init__.py
  - scripts/tpu-train-roofline/components/attention/dsa_indexer.py
  - scripts/tpu-train-roofline/components/attention/gdn.py
  - scripts/tpu-train-roofline/components/attention/gqa.py
  - scripts/tpu-train-roofline/components/attention/mla.py
  - scripts/tpu-train-roofline/components/attention/swa.py
  - scripts/tpu-train-roofline/components/embedding/__init__.py
  - scripts/tpu-train-roofline/components/embedding/token_embedding.py
  - scripts/tpu-train-roofline/components/ffn/__init__.py
  - scripts/tpu-train-roofline/components/ffn/dense_ffn.py
  - scripts/tpu-train-roofline/components/ffn/moe.py
  - scripts/tpu-train-roofline/components/head/__init__.py
  - scripts/tpu-train-roofline/components/head/lm_head.py
  - scripts/tpu-train-roofline/components/norm/__init__.py
  - scripts/tpu-train-roofline/components/norm/rmsnorm.py
  - scripts/tpu-train-roofline/components/primitives/__init__.py
  - scripts/tpu-train-roofline/components/primitives/collective_op.py
  - scripts/tpu-train-roofline/components/primitives/custom_kernel.py
  - scripts/tpu-train-roofline/components/primitives/hbm_dma.py
  - scripts/tpu-train-roofline/components/primitives/matmul.py
  - scripts/tpu-train-roofline/components/primitives/vpu_elementwise.py
  - scripts/tpu-train-roofline/core/__init__.py
  - scripts/tpu-train-roofline/core/aggregator.py
  - scripts/tpu-train-roofline/core/collective.py
  - scripts/tpu-train-roofline/core/conventions.py
  - scripts/tpu-train-roofline/core/efficiency.py
  - scripts/tpu-train-roofline/core/evaluator.py
  - scripts/tpu-train-roofline/core/fusion.py
  - scripts/tpu-train-roofline/core/megakernel.py
  - scripts/tpu-train-roofline/core/registry.py
  - scripts/tpu-train-roofline/core/resolver.py
  - scripts/tpu-train-roofline/core/types.py
  - scripts/tpu-train-roofline/formatter.py
  - scripts/tpu-train-roofline/hardware/tpu_v5e.json
  - scripts/tpu-train-roofline/hardware/tpu_v5p.json
  - scripts/tpu-train-roofline/hardware/tpu_v6e.json
  - scripts/tpu-train-roofline/hardware/tpu_v7x.json
  - scripts/tpu-train-roofline/ir_validation.py
  - scripts/tpu-train-roofline/op_table.py
  - scripts/tpu-train-roofline/parallelism_sweep.py
  - scripts/tpu-train-roofline/presets.py
  - scripts/tpu-train-roofline/schemas/roofline-call-spec.json
  - scripts/tpu-train-roofline/schemas/roofline-output.json
  - scripts/tpu-train-roofline/serving_scheduler.py
  - scripts/tpu-train-roofline/translator.py
references:
  - references/tpu-train-roofline/agent.md
  - references/tpu-train-roofline/workflow-and-conventions.md
  - references/tpu-train-roofline/TYPE_PROMOTION.md
  - references/tpu-train-roofline/model/common/attention/dsa/dsa.md
  - references/tpu-train-roofline/parallelism/pp/pp.md
---

# tpu-train-roofline

Compute a deterministic analytical TPU roofline via
`{{script:tpu-train-roofline/cli.py}}` without running any workload or touching
any accelerator. Every number returned is **modelled**.

Follow {{reference:tpu-train-roofline/agent.md}} and
{{reference:tpu-train-roofline/workflow-and-conventions.md}}. `agent.md` selects
between Path A (one op, custom kernel, or fused code block) and Path B (a whole
serving or training model, continuous-batching serving schedule, or scoped
`rows` at `cells`).

## Inputs

Confirm what the user wants to model before running `cli.py`:

- **Target**: an op / kernel block (Path A) or a whole model architecture
  (Path B, e.g. from `config.json` or explicit `model_overrides` +
  `components`).
- **Hardware**: TPU generation and slice topology (`tpu7x`, `tpu6e`, `tpu5p`,
  `tpu5e`), cross-checked against the bundled `tpu_v7x.json`, `tpu_v6e.json`,
  `tpu_v5p.json`, `tpu_v5e.json`, and `SOURCES.md` citations (or passed via
  `hw_overrides` when the user supplies custom rates).
- **Sharding & workload** (for Path B): parallelism (`tp`, `dp`, `pp`, `pcp`,
  `dcp`, `ep`, or training meshes) and workload (`batch_size` / `context_len` /
  `prompt_len`, `isl` / `osl` / `concurrency`, or `cells`). If a required
  choice is missing, ask the user for it and explain why it matters rather than
  guessing a default.

## Execution & Outputs

Write all artifacts into the user-specified output directory, or into
`{{runs}}/<run_id>/artifacts/roofline/` when none is named.

Always run `python3 {{script:tpu-train-roofline/cli.py}} --selftest` first. If
the selftest fails or `cli.py` exits non-zero, stop and report the error.

Then run `cli.py` with `--spec`, `--output`, and `--render-md` (plus
`--sweep-parallelism`, `--serving-workload`, `--cells`, `--rows`,
`--fusion-mode {unfused,megakernel,both,custom}`, `--fusion-groups`,
`--fusion-policy`, or `--export-op-graph <path>` as needed):

```bash
python3 {{script:tpu-train-roofline/cli.py}} --selftest
python3 {{script:tpu-train-roofline/cli.py}} \
  --spec <output_dir>/roofline_call_spec.json \
  --output <output_dir>/roofline_data.json \
  --render-md <output_dir>/roofline_report.md
```

For multi-parallelism & rematerialization ranking (**training specs only**;
`regime: "training"`, cannot be combined with `--cells` or `--compare-specs`),
pass `--sweep-parallelism`:

```bash
python3 {{script:tpu-train-roofline/cli.py}} \
  --spec <output_dir>/roofline_call_spec.json \
  --output <output_dir>/roofline_data.json \
  --render-md <output_dir>/roofline_report.md \
  --sweep-parallelism auto
```

Pass `--sweep-parallelism` bare to use embedded `parallelism_candidates` when
present or auto-enumerate otherwise; `auto` to force auto-enumeration of valid
slice meshes satisfying architectural divisibility, optionally bounded by
`--sweep-max-tp`, `--sweep-allow-pp`, `--sweep-allow-ep`, `--sweep-allow-cp`,
`--sweep-remat-modes`, `--sweep-max-candidates` (default `256`),
`--sweep-hbm-margin`, and `--sweep-top-k`; or pass
`@candidates.json` / `candidates.json` or embed `parallelism_candidates` in the
call spec. `cli.py` gates every candidate against `HBM_capacity * hbm_margin`,
ranks feasible candidates by lowest modelled `step_time_ms` (breaking ties by
largest HBM headroom), preserves rejected OOM candidates with their
`hbm_deficit_gib`, and renders the `## Parallelism Scheme Sweep` table in
`roofline_report.md`.

For BF16 serving workloads (`weight_dtype: "bf16"`), `cli.py` automatically
emits both `fp8_kv` (`bf16w + fp8kv`, when baseline KV is 16-bit and
`base_kv_gib > 0`) and `fp8_full` (`fp8w + fp8a + fp8kv`, W8A8 FP8 GEMM +
FP8 KV) precision what-if rows in `roofline_data.json` (`what_if_scenarios`)
and `roofline_report.md` in single-regime runs (and in `--cells` / `--rows`
runs when `--serving-workload` is also supplied) so optimization loops see both
KV-only and full-W8A8 FP8 headroom (pass `--no-what-if` to disable).

Summarize the modelled headline numbers, what binds them (`HBM`, `MXU`, `VPU`,
or `collective`), any precision what-if headroom, hardware sources / modelling
assumptions, and the written artifact paths.

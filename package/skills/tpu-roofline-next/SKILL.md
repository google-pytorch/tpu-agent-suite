---
name: tpu-roofline-next
description: >-
  Models the analytic roofline of an op, a block of code, a whole LLM
  (serving or training), or scoped operator rows at given cells on TPU from
  shapes and hardware limits alone via the deterministic analytic_roofline
  engine: per-op FLOPs, HBM bytes, collective volume, megakernel bounds,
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
  - scripts/tpu-roofline-next/SOURCES.md
  - scripts/tpu-roofline-next/__init__.py
  - scripts/tpu-roofline-next/api.py
  - scripts/tpu-roofline-next/call_spec.py
  - scripts/tpu-roofline-next/cli.py
  - scripts/tpu-roofline-next/components/__init__.py
  - scripts/tpu-roofline-next/components/attention/__init__.py
  - scripts/tpu-roofline-next/components/attention/dsa_indexer.py
  - scripts/tpu-roofline-next/components/attention/gdn.py
  - scripts/tpu-roofline-next/components/attention/gqa.py
  - scripts/tpu-roofline-next/components/attention/mla.py
  - scripts/tpu-roofline-next/components/attention/swa.py
  - scripts/tpu-roofline-next/components/embedding/__init__.py
  - scripts/tpu-roofline-next/components/embedding/token_embedding.py
  - scripts/tpu-roofline-next/components/ffn/__init__.py
  - scripts/tpu-roofline-next/components/ffn/dense_ffn.py
  - scripts/tpu-roofline-next/components/ffn/moe.py
  - scripts/tpu-roofline-next/components/head/__init__.py
  - scripts/tpu-roofline-next/components/head/lm_head.py
  - scripts/tpu-roofline-next/components/norm/__init__.py
  - scripts/tpu-roofline-next/components/norm/rmsnorm.py
  - scripts/tpu-roofline-next/components/primitives/__init__.py
  - scripts/tpu-roofline-next/components/primitives/collective_op.py
  - scripts/tpu-roofline-next/components/primitives/custom_kernel.py
  - scripts/tpu-roofline-next/components/primitives/hbm_dma.py
  - scripts/tpu-roofline-next/components/primitives/matmul.py
  - scripts/tpu-roofline-next/components/primitives/vpu_elementwise.py
  - scripts/tpu-roofline-next/core/__init__.py
  - scripts/tpu-roofline-next/core/aggregator.py
  - scripts/tpu-roofline-next/core/collective.py
  - scripts/tpu-roofline-next/core/conventions.py
  - scripts/tpu-roofline-next/core/efficiency.py
  - scripts/tpu-roofline-next/core/evaluator.py
  - scripts/tpu-roofline-next/core/fusion.py
  - scripts/tpu-roofline-next/core/megakernel.py
  - scripts/tpu-roofline-next/core/registry.py
  - scripts/tpu-roofline-next/core/resolver.py
  - scripts/tpu-roofline-next/core/types.py
  - scripts/tpu-roofline-next/formatter.py
  - scripts/tpu-roofline-next/hardware/tpu_v5e.json
  - scripts/tpu-roofline-next/hardware/tpu_v5p.json
  - scripts/tpu-roofline-next/hardware/tpu_v6e.json
  - scripts/tpu-roofline-next/hardware/tpu_v7x.json
  - scripts/tpu-roofline-next/ir_validation.py
  - scripts/tpu-roofline-next/op_table.py
  - scripts/tpu-roofline-next/presets.py
  - scripts/tpu-roofline-next/schemas/roofline-call-spec.json
  - scripts/tpu-roofline-next/schemas/roofline-output.json
  - scripts/tpu-roofline-next/serving_scheduler.py
  - scripts/tpu-roofline-next/translator.py
references:
  - references/tpu-roofline-next/agent.md
  - references/tpu-roofline-next/workflow-and-conventions.md
  - references/tpu-roofline-next/TYPE_PROMOTION.md
  - references/tpu-roofline-next/model/common/attention/dsa/dsa.md
  - references/tpu-roofline-next/parallelism/pp/pp.md
---

# tpu-roofline-next

Compute a deterministic analytical TPU roofline via
`{{script:tpu-roofline-next/cli.py}}` without running any workload or touching
any accelerator. Every number returned is **modelled**.

Follow {{reference:tpu-roofline-next/agent.md}} and
{{reference:tpu-roofline-next/workflow-and-conventions.md}}. `agent.md` selects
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

Always run `python3 {{script:tpu-roofline-next/cli.py}} --selftest` first. If
the selftest fails or `cli.py` exits non-zero, stop and report the error.

Then run `cli.py` with `--spec`, `--output`, and `--render-md` (plus
`--serving-workload`, `--cells`, `--rows`, `--fusion-mode {unfused,megakernel,both,custom}`,
`--fusion-groups`, `--fusion-policy`, or `--export-op-graph <path>` as needed):

```bash
python3 {{script:tpu-roofline-next/cli.py}} --selftest
python3 {{script:tpu-roofline-next/cli.py}} \
  --spec <output_dir>/roofline_call_spec.json \
  --output <output_dir>/roofline_data.json \
  --render-md <output_dir>/roofline_report.md
```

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

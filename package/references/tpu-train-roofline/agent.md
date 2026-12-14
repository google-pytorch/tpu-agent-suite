---
references:
  - references/tpu-train-roofline/workflow-and-conventions.md
  - references/tpu-train-roofline/TYPE_PROMOTION.md
  - references/tpu-train-roofline/model/common/attention/dsa/dsa.md
  - references/tpu-train-roofline/parallelism/pp/pp.md
scripts:
  - scripts/tpu-train-roofline/cli.py
  - scripts/tpu-train-roofline/SOURCES.md
  - scripts/tpu-train-roofline/hardware/tpu_v5e.json
  - scripts/tpu-train-roofline/hardware/tpu_v5p.json
  - scripts/tpu-train-roofline/hardware/tpu_v6e.json
  - scripts/tpu-train-roofline/hardware/tpu_v7x.json
  - scripts/tpu-train-roofline/schemas/roofline-call-spec.json
  - scripts/tpu-train-roofline/schemas/roofline-output.json
---

# Roofline Procedure

Work out how fast an op, custom kernel, serving deployment, or training step
*could* run on a TPU from tensor shapes, dtypes, sharding, and hardware limits
alone:

```text
time = max(HBM time, compute time) + collective time
```

Every number you produce is **modelled**. Never compute FLOPs, HBM bytes, ICI
collectives, KV capacity, or step latencies mentally: build a validated
`roofline_call_spec.json` (`roofline-call-spec.json`) and run
`{{script:tpu-train-roofline/cli.py}}`. Write every output into the request's
`output_dir`, or `{{runs}}/<run_id>/artifacts/roofline/` when it names none.

## 1. Choose Path A vs. Path B

| Ask | Path |
| :--- | :--- |
| One named op, a custom Pallas/Mosaic kernel, or a fused code block | **Path A** (`primitives/*` or single component, single-core or slice) |
| A whole LLM on a TPU slice (`decode`, `prefill`, `training`, or continuous-batching serving) | **Path B** (`"model": "custom"` + explicit `"components"` array) |
| `rows` at `cells` — only the operators a gap affects at specific cells | **Path B, rows only** (`--cells` + `--rows`) |

Read {{reference:tpu-train-roofline/workflow-and-conventions.md}} for full component
composition rules, schema discovery flags, and `modeling_conventions`
mappings.

---

## 2. Hardware Grounding (`tpu` + Bundled Presets)

1. **Inspect `tpu` and workspace inputs.** Extract `tpu.accelerator_type` and
   `tpu.topology`. If the caller provided explicit hardware JSON/Markdown files
   in `context` (for example offline benchmark inputs), read all hardware rates
   and conventions directly from those files and pass them via `hw_overrides`.
2. **Cross-check against bundled hardware presets.** Inspect
   `cli.py --list-presets` / `--inspect-preset` (`tpu_v7x.json`, `tpu_v6e.json`,
   `tpu_v5p.json`, `tpu_v5e.json`, and `SOURCES.md`). Pass any verified
   hardware values that differ from the bundled preset through `hw_overrides` so
   `cli.py` credits them to caller overrides rather than `hardware.assumed`. If
   a required hardware specification is neither provided by the user nor present
   in a bundled preset, ask for the missing hardware parameter rather than
   inventing a value.
3. **Granularity (`device_granularity`).**
   - Single-TensorCore Path A kernels (`tp=1` on one core) or per-TensorCore
     slice topologies (`tpu7x-8` `2x2x1` = 8 TensorCores, 4 chips) use per-core
     rates (`"device_granularity": "core"` or
     `"tpu": {"accelerator_type": ..., "topology": ...}`).
   - Whole-chip training meshes (`v7x_64`, `v7x_4x8x8`) aggregate both
     TensorCores per dual-core package (`"device_granularity": "chip"`).
   - Record any modelling assumptions (`memory_utilization`,
     `resident_overhead_gb`, `ici_latency_us`) in `hardware.assumed`.

---

## 3. Path A — Single Op, Kernel Block, or Fused Region

1. **Read shapes and dtypes.** Inspect the target code or caller specification
   for input/output shapes, weight shapes, storage vs. accumulation dtypes
   ({{reference:tpu-train-roofline/TYPE_PROMOTION.md}}), MXU contraction dimensions
   (`128` on `v5e`/`v5p`, `256` on `v6e`/`v7x`), and call count per step.
2. **Compose a minimal call spec.** Use the matching component (`attention/mla`,
   `attention/dsa_indexer`, `attention/gqa`, `attention/swa`, `attention/gdn`,
   `ffn/dense_ffn`, `ffn/moe`, `norm/rmsnorm`) or `primitives/matmul`,
   `primitives/vpu_elementwise`, `primitives/hbm_dma`,
   `primitives/collective_op`, and `primitives/custom_kernel`.
3. **Evaluate unfused (F1) and fused megakernel (F2) bounds when relevant:**
   ```bash
   python3 {{script:tpu-train-roofline/cli.py}} --selftest
   python3 {{script:tpu-train-roofline/cli.py}} \
     --spec <output_dir>/roofline_call_spec.json \
     --fusion-mode both \
     --output <output_dir>/roofline_data.json \
     --render-md <output_dir>/roofline_report.md \
     --emit-result-json <output_dir>/roofline_result.json
   ```

---

## 4. Path B — Whole Model (Serving, Training, or `rows` at `cells`)

1. **Verify required choices.** Sharding (`tp`, `dp`, `pp`, `pcp`, `dcp`, `ep`,
   or training meshes) and workload (`batch_size` / `context_len` / `prompt_len`,
   `isl` / `osl` / `concurrency`, or `cells`) must come from the request or its
   referenced config files. If any required choice is missing, ask the user in
   plain text for the missing fields and why they matter (or return
   `invalid_input` when invoked under an automated `--emit-result-json`
   result-JSON contract).
2. **Check sparse attention & pipeline rules when applicable:**
   - For DeepSeek Sparse Attention (`K_idx > 0`, `attention/dsa_indexer` +
     `attention/mla`), see
     {{reference:tpu-train-roofline/model/common/attention/dsa/dsa.md}} for Lightning
     Indexer `132 B/tok` cache residency, `indexer_layers` subset rules, and
     long-context score materialization (`indexer_fused_scores`).
   - For Pipeline Parallelism (`pp > 1`), see
     {{reference:tpu-train-roofline/parallelism/pp/pp.md}} for lockstep wave cycle
     time, uneven `pp_layers` / `first_k_dense_replace` stage memory sizing, and
     padded activation + top-k index handoff.
3. **Run `cli.py` deterministically:**
   - **Single regime (training, prefill, or decode — produces `roofline-output.json` IR + `rows` table):**
     ```bash
     python3 {{script:tpu-train-roofline/cli.py}} --selftest
     python3 {{script:tpu-train-roofline/cli.py}} \
       --spec <output_dir>/roofline_call_spec.json \
       --output <output_dir>/roofline_data.json \
       --render-md <output_dir>/roofline_report.md \
       --emit-result-json <output_dir>/roofline_result.json
     ```
   - **Multi-cell / scoped `rows` join (`tpu-performance-optimization`, `decompose-optimization`):**
     ```bash
     python3 {{script:tpu-train-roofline/cli.py}} --selftest
     python3 {{script:tpu-train-roofline/cli.py}} \
       --spec <output_dir>/roofline_call_spec.json \
       --cells <output_dir>/cells.json \
       --rows <output_dir>/rows.json \
       --output <output_dir>/roofline_data.json \
       --render-md <output_dir>/roofline_report.md \
       --emit-result-json <output_dir>/roofline_result.json
     ```
     (`--rows` accepts a JSON array file path, `@path`, an inline JSON array, or a comma-separated list of operator names.)
   - **Continuous-batching serving throughput & latency (`TTFT`, `TPOT`, `output_tok_s`, Model 1 & Model 2):**
     ```bash
     python3 {{script:tpu-train-roofline/cli.py}} --selftest
     python3 {{script:tpu-train-roofline/cli.py}} \
       --spec <output_dir>/roofline_call_spec.json \
       --serving-workload '{"isl": 8192, "osl": 1024, "concurrency": 256, "max_num_batched_tokens": 1024, "max_num_seqs": 256}' \
       --roofline-model both \
       --output <output_dir>/roofline_data.json \
       --render-md <output_dir>/roofline_report.md \
       --emit-result-json <output_dir>/roofline_result.json
     ```

## 5. Reading `roofline_data.json` Rows & Returning `roofline-result`

- **Leaf vs. fused rows:** A `sub` row is already included inside its `fused`
  parent. Sum `role IN ('op', 'fused')`, never `sub` + `fused` together.
- **Occupancy vs. traffic:** `act_mib` peaks across sequential ops and passes,
  whereas `weight_mib` and `kv_mib` accumulate persistent per-core residency.
- **Chunked prefill (`S_q != S_kv`):** Each chunk prices active query tokens
  `S_q` attending over `kv_prefix + 0.5 * S_q` while reading `kv_prefix` cached
  KV bytes from HBM; `floor_ms` sums across all passes in the cell and
  `floor_ms_per_pass = floor_ms / passes`.
- **Precision what-if headroom (`what_if_scenarios`):** For BF16 serving specs
  (`weight_dtype: "bf16"`), `cli.py` automatically emits both `fp8_kv`
  (`bf16w + fp8kv`, when baseline KV is 16-bit and `base_kv_gib > 0`) and
  `fp8_full` (`fp8w + fp8a + fp8kv`, W8A8 FP8 GEMM + FP8 KV) what-if scenarios
  in `roofline_data.json` and `roofline_report.md` in single-regime runs (and
  in `--cells` / `--rows` runs when `--serving-workload` is also supplied) so
  optimization loops see both KV-only and full W8A8 FP8 headroom (pass
  `--no-what-if` to disable).
- Read `<output_dir>/roofline_result.json` (and `<output_dir>/roofline_data.json`),
  ensure `hardware.sources` cites the preset or input spec sources used,
  and summarize the headline numbers and artifacts clearly.

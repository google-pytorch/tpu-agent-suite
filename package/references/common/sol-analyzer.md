---
scripts:
  - scripts/sol_analyzer/__init__.py
  - scripts/sol_analyzer/cli.py
  - scripts/sol_analyzer/collective_cost.py
  - scripts/sol_analyzer/dtypes.py
  - scripts/sol_analyzer/e2e_format.py
  - scripts/sol_analyzer/e2e_gaps.py
  - scripts/sol_analyzer/e2e_sweep.py
  - scripts/sol_analyzer/expr.py
  - scripts/sol_analyzer/gap_ledger.py
  - scripts/sol_analyzer/hf_blocks.py
  - scripts/sol_analyzer/hf_model.py
  - scripts/sol_analyzer/hlo_collectives.py
  - scripts/sol_analyzer/hw_config.py
  - scripts/sol_analyzer/program.py
  - scripts/sol_analyzer/roofline_model.py
  - scripts/sol_analyzer/tpu_attribution.py
  - scripts/sol_analyzer/tpu_hlo_dag.py
  - scripts/sol_analyzer/tpu_op_match.py
  - scripts/sol_analyzer/wire_proto.py
  - scripts/sol_analyzer/xprof_reader.py
  - scripts/tpu-agent/_hook_utils.py
---

# Deterministic Roofline & Attribution Contract (`sol_analyzer`)

`sol_analyzer` runs on CPU (no TPU or protobuf wheel required) for Hugging Face
decoder LLMs (dense or MoE; GQA, SWA, GDN, KDA, MLA, DSA, mHC). If a model
config raises `UnsupportedModelFamilyError`, skip `sol_analyzer` and fall back
to the agent's standard path.

## 1. Steady-State Sharding × Precision Sweep (`--e2e_sweep`)

Owned by `tpu-roofline` (analytic modeling) and `tpu-model-onboarding` (pre-launch
sizing via `engine-compatibility.md`).

```bash
python3 {{script:sol_analyzer/cli.py}} --e2e_sweep \
  --hf_config <config.json> \
  --hardware <tpu7x=1x1x1|tpu7x=2x2x1|tpu7x=2x2x4|...> \
  --min_tp <1 for MoE with EP | 2 for dense> \
  --gpu_memory_utilization 0.90 \
  [--allowed_precisions <comma-separated presets>] \
  [--max_num_seqs <per_replica_cap>] \
  --concurrency <slice_wide_c> --isl <isl> --osl <osl> --chunk_budget <mnbt> \
  --json_out <out_dir>/sol_e2e_sweep.json
```

Key flags & outputs:
- Omit `--allowed_precisions` on analytic sweeps so the default ladder runs
  (`bf16,bf16_fp8kv,fp8_online_unfused,fp8_selective,fp8_full` on BF16
  checkpoints; `current,fp8_full` on native FP8; `current` on MXFP4/FP4).
  Pass `--allowed_precisions current` only when sizing a fixed-precision baseline
  deployment.
- `--concurrency` is **slice-wide across all DP replicas** (e.g. `256` on
  `TP4xDP2` = `128/replica`). When feeding `sol_e2e_sweep.json` into
  `tpu-optimization-proposer`, sweep at the target (or peak baseline)
  `--concurrency` for the workload's `(isl, osl)`. If the requested
  `--concurrency` returns no feasible layout (`peak_capacity: null`), re-run at
  a lower `--concurrency` (e.g. baseline or half) and read `peak_capacity`.
- Pass `--max_num_seqs` **only when the user explicitly fixed a per-replica
  cap** — omitting it lets the sweep size each DP layout freely (passing an
  arbitrary cap can skew the recommended layout).
- For online quantization arms on BF16 checkpoints (e.g. `--quantization fp8`),
  if server startup/warmup hits HBM `RESOURCE_EXHAUSTED` at default
  `--gpu-memory-utilization` (`0.90`–`0.92`), retry at `0.80`–`0.85` rather
  than discarding FP8 — weight compression frees more HBM than the `0.10`
  reserve, avoiding warmup scratch OOMs without shrinking steady-state KV
  capacity.
- JSON fields consumed downstream:
  - `recommended_sharding.{baseline,target}` and `sharding_changes_with_precision`
  - `ceilings.{same_precision_sol_tps,quantized_target_sol_tps}`
  - `peak_capacity` and `capacity_frontier` (HBM-saturating concurrency,
    `max_num_seqs_per_replica`, smallest near-peak `chunk_budget`, and
    `ep_overlap_gain_pct` for EP comm/compute overlap upside)
  - Pass `sol_e2e_sweep.json` to `tpu-optimization-proposer` via
    `proposer-request.sol_sweep`.

## 2. Multi-Phase XProf Gap Attribution (`--e2e_gaps`)

Owned strictly by `tpu-diagnostics` (the sole reader of `.xplane.pb` traces).

```bash
python3 {{script:sol_analyzer/cli.py}} --e2e_gaps \
  --hf_config <config.json> --hardware <tpu7x=...> \
  --tp <tp> --dp <dp> [--ep <ep>] \
  [--weight_dtype <bf16|fp8>] [--act_dtype <bf16|fp8>] [--kv_cache_dtype <bf16|fp8>] \
  [--min_tp <n>] [--gpu_memory_utilization 0.90] [--max_num_seqs <n>] \
  --concurrency <slice_wide_c> --isl <isl> --osl <osl> --chunk_budget <mnbt> \
  --xprof_prefill_session <prefill_only> \
  --xprof_decode_session <decode_only> \
  [--xprof_mixed_session <prefill_heavy>] \
  [--allow_hlo_mismatch] \
  --json_out <out_dir>/sol_e2e_gaps.json
```

Key flags & outputs:
- Pass `--act_dtype fp8` alongside `--weight_dtype fp8` for W8A8 online FP8 runs
  (or omit `--act_dtype` to auto-detect W8A8 from the trace; pass
  `--act_dtype bf16` explicitly for W8A16).
- `e2e_biggest_gaps`: modeled operators ranked by recoverable E2E headroom
  (`measured - SoL`), weighted by steady-state `f_mix` (with ragged decode-state
  ops weighted at 100%).
- `stopping_signal`:
  - `continue_recommended`: `true` when `top_gap_pct >= 8%`, or when
    `top_gap_pct >= 4%` while `achieved_pct_current_sol < 85%` or
    `achieved_pct_target_sol < 75%` (or under severe coverage collapse).
  - `low_coverage_guard`: `true` when modeled `coverage_pct < 70%` or HLO check
    fails — inspect `unmodeled_upper_bound` and raw XProf ops before concluding
    SoL is reached.
  - `recommended_route`: generic route kind (`"kernel"`, `"code"`, or `"config"`).
    Callers map `"kernel"` to `tpu-pallas` (or `tpu-kernel-development`) and
    `"code"` to `tpu-code-arm`.

## 3. Campaign Gap Closure Ledger (`--gap_ledger`)

Every `--e2e_gaps --json_out` run refreshes `e2e_gap_closure.{json,md}` in the
enclosing `artifacts/` directory (preserving any prior `--action` notes). To
regenerate explicitly or attach op-level action notes:

```bash
python3 {{script:sol_analyzer/cli.py}} --gap_ledger \
  --scan_dir <run_artifacts_dir> \
  [--gap_pass baseline=<path1.json> --gap_pass post_hc=<path2.json>] \
  [--action <op_key>="<short note of what attacked/closed this op>"] \
  --out_dir <run_artifacts_dir>
```

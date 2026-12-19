---
name: Analytic Roofline Workflow, Component Composition, and Modeling Conventions
description: Analytic roofline hardware spec & modular component discovery, architecture/kernel composition, and modeling_conventions translation tables.
scripts:
- scripts/tpu-train-roofline/cli.py
---

# Analytic Roofline Workflow, Component Composition, and Modeling Conventions

This reference defines the deterministic execution contract, hardware and modular
component discovery commands, `"model": "custom"` composition rules, and
`modeling_conventions` translation tables for
`{{script:tpu-train-roofline/cli.py}}`.

## 1. Mandatory Deterministic Roofline Evaluation Rule

Never compute FLOPs, HBM byte traffic, ICI collective latencies, HBM capacity
budgets, or step times mentally or via ad-hoc Python arithmetic one-liners.
Always construct a schema-valid `roofline_call_spec.json` and run the `analytic_roofline`
engine:

```bash
python3 {{script:tpu-train-roofline/cli.py}} \
  --spec <work>/roofline_call_spec.json \
  --output <work>/roofline_data.json \
  --render-md <work>/roofline_report.md
```

### Downstream Adapter CLI Flags (`op_table`, Serving Scheduler, Result Contract)

- `--cells <JSON|@file>`: Evaluate an array of microbenchmark cells
  `[{name, tokens, kv_len, batch, mnbt}, ...]` and emit structured per-operator
  rows (`layers`, `layer_types`, `regimes`, `rows`) for DuckDB / SQL joins.
- `--rows <op1,op2|JSON>`: Filter and aggregate `layer_total_ms` per
  `(operator, cell)` into `filtered_rows_summary` (and `rows` in result JSON).
- `--fusion-mode {unfused,megakernel,both,custom}`: Intra-layer activation
  fusion mode — `unfused` (F1), `megakernel` (F2 unavoidable-memory VMEM
  fusion), `both` (emits per-cell `fusion_comparison.by_cell`), or `custom`
  (evaluates declarative `fusion_groups` alongside F1/F2 baselines; see §5).
- `--fusion-groups <JSON|@file>`: Declarative custom fusion groups array
  (overrides/supplies `fusion_groups`; see §5).
- `--fusion-policy <JSON|@file>`: Global fusion policy overrides
  (`mxu_vpu_overlap`, `deduplicate_shared_inputs`, `allow_comm_fusion`,
  `barrier_policy`, etc.; see §5).
- `--export-op-graph <path>`: Export the pre-indexed per-layer op-DAG (nodes,
  `tensors` hyperedges, and `edges`) to JSON for external fusion-boundary
  optimizers (see §5).
- `--serving-workload <JSON|@file>`: Run closed-loop serving admission gates
  (offered, slots, KV) and Little's Law queueing for
  `{isl, osl, max_num_batched_tokens, max_num_seqs, concurrency}`.
- `--roofline-model {1,2,both,model1,model2}`: Select Model 1 (separate
  prefill/decode), Model 2 (mixed continuous-batching shared weight read), or
  `both` when `--serving-workload` is supplied.
- `--sweep-parallelism [auto|JSON|@file]`: Run deterministic training
  parallelism & rematerialization sweep (`regime: "training"` only; cannot be
  combined with `--cells` or `--compare-specs`). Optional bounds for `auto`
  mode: `--sweep-max-tp`, `--sweep-allow-pp`, `--sweep-allow-ep`,
  `--sweep-allow-cp`, `--sweep-remat-modes`, `--sweep-max-candidates` (default
  `256`); ranking/budget flags: `--sweep-hbm-margin` (default `0.90`),
  `--sweep-top-k` (default `10`).
- `--emit-result-json <path>`: Emit a schema-validated `roofline-result.json`
  conforming to `roofline-result.json`.
- `--selftest`: Run built-in deterministic engine, `op_table`, and
  `serving_scheduler` verification checks.

## 2. Hardware Spec, Component, and Schema Discovery

Never guess hardware slice names, component parameter names, or schema fields.
Query them directly:

```bash
# List and inspect available TPU hardware slice specs (v7x_*, v6e_*, v5p_*, v5e_*):
python3 {{script:tpu-train-roofline/cli.py}} --list-presets
python3 {{script:tpu-train-roofline/cli.py}} --inspect-preset <HW_SLICE_NAME>

# List and inspect modular analytic_roofline building-block components & custom primitives:
python3 {{script:tpu-train-roofline/cli.py}} --list-components
python3 {{script:tpu-train-roofline/cli.py}} --inspect-component attention/mla
python3 {{script:tpu-train-roofline/cli.py}} --inspect-component primitives/custom_kernel

# Print input call-spec JSON schema or output roofline_data.json schema:
python3 {{script:tpu-train-roofline/cli.py}} --show-call-spec-schema
python3 {{script:tpu-train-roofline/cli.py}} --show-output-schema
```

## 3. Modular Component Composition (`"model": "custom"`) & Custom Kernels

Compose every workload from `analytic_roofline`'s modular building-block components:
1. Set `"model": "custom"` in `roofline_call_spec.json` and specify the TPU
   target via either:
   - `"hardware"` from `--list-presets` `hw_presets` (e.g. `"v7x_2x2x1"`,
     `"v7x_4x8x8"`, `"v7x_64"`, `"v6e_8"`, `"v5p_64"`, `"v5e_16"` — internal
     underscore keys count physical chips), **or**
   - `"tpu": {"accelerator_type": "<GCP_TYPE>", "topology": "<AxBxC>"}` (e.g.
     `"tpu7x-8"` / `"2x2x1"`, `"v5p-128"` / `"4x4x4"`, `"v6e-8"` / `"2x4"`;
     hyphenated GCP `v5p-N` and `tpu7x-N` names count TensorCores = 2 per chip
     when `topology` is omitted).
   - Optional `"device_granularity"`: `"core"` (per-TensorCore rank budget;
     default in serving), `"chip"` (full physical chip budget), or `"auto"`.
     On dual-core TPU7x (`cores_per_chip=2`), **omit `device_granularity` or
     use `"core"` whenever in-slice ranks exceed physical chips** (including
     `parallelism.fsdp_cross_cores: true`, non-DP `tp*ep*fsdp*cp*pp > slice_chips`,
     or intra-chip 2-core `dp_mesh: [2]`); combining those per-TensorCore layouts
     with `device_granularity: "chip"` would double-count `cores_per_chip` and
     is rejected with an error.
2. Populate **every** architecture dimension in `"model_overrides"` directly from
   the staged input specification:
   - Common fields: `"name"`, `"num_layers"` (`L`), `"hidden_dim"` (`D`),
     `"vocab_size"` (`V`), `"untied_embeddings"` (`true` when input/output
     embeddings are untied; `false` when tied).
   - Standard / GQA / SWA attention: `"num_q_heads"` (`H_q`), `"num_kv_heads"`
     (`H_kv`), `"head_dim"` (`D_h`), `"v_head_dim"` (`D_v`, if distinct from
     `head_dim`), `"sliding_window_size"` (`W_swa`), `"num_swa_layers"`
     (`L_swa`), `"num_global_layers"` (`L_global`), `"global_num_kv_heads"`
     (`H_kv_global`), `"global_head_dim"` (`D_h_global`).
   - Multi-Head Latent Attention (MLA) & DeepSeek Sparse Attention (DSA):
     `"num_q_heads"` (`H_q`), `"q_lora_rank"` (`D_cq`), `"kv_compressed_dim"`
     (`D_c`), `"qk_nope_head_dim"` (`D_nope`), `"qk_rope_head_dim"` (`D_rope`),
     `"v_head_dim"` (`D_v`); and for DSA sparse indexing: `"indexer_layers"`
     (`L_dsa`), `"indexer_heads"` (`H_idx`), `"indexer_head_dim"` (`D_idx`),
     `"indexer_topk"` (`K_idx`), `"indexer_freq"`, `"indexer_offset"`,
     `"indexer_cache_bytes_per_token"` (default `132.0`),
     `"use_dsa_sparse_attention"`.
   - Hybrid Gated DeltaNet (GDN) linear + full GQA attention:
     `"num_gdn_layers"` (`L_gdn`), `"num_gqa_layers"` (`L_gqa`),
     `"linear_num_key_heads"` (`H_k_lin`), `"linear_num_value_heads"`
     (`H_v_lin`), `"linear_key_head_dim"` (`D_k_lin`),
     `"linear_value_head_dim"` (`D_v_lin`), `"linear_conv_kernel_dim"`
     (`K_conv`).
   - Dense & MoE FFNs: `"dense_ffn_hidden_dim"` (`F`), `"num_dense_layers"`
     (`L_dense`), `"num_moe_layers"` (`L_moe`), `"num_experts"` (`E`),
     `"top_k"` (`K`), `"expert_hidden_dim"` (`F_expert`),
     `"num_shared_experts"` (`E_shared`, set `0` if no shared expert),
     `"shared_expert_hidden_dim"` (`F_shared`).
   - Serving chunked prefill & parallelism fields:
     - `serving_config.kv_prefix` (cached prefix tokens already in HBM) and
       `serving_config.active_tokens` (`S_q` active query tokens in the current
       chunk or decode step).
     - `parallelism.pcp` (prefill context parallelism), `parallelism.dcp`
       (decode context parallelism), `parallelism.pp_layers` (explicit per-stage
       layer counts summing to `L`), and `parallelism.ep: true` (spans
       `TP * PCP * DP`).
3. Declare an explicit `"components"` array in execution order using `analytic_roofline`'s
   modular components (inspect exact `params` with `--inspect-component <ID>`):
   - **Embeddings & Output Head**:
     - `{"id": "tok_embed", "component": "embedding/token_embedding", "layer_count": "1"}`
     - `{"id": "lm_head", "component": "head/lm_head", "layer_count": "1"}`
       (add `"params": {"tied_embeddings": true}` when input and LM-head weights
       are tied!).
   - **Attention Blocks**:
     - Standard GQA (`attention/gqa`): `{"id": "gqa_attn", "component": "attention/gqa", "layer_count": "L"}`.
       - If full-attention layers include a sigmoid/multiplicative output gate
         projection (e.g., gated Q projection / output gate doubling Q proj or
         gating attn output), pass `"params": {"attn_output_gate": true}`.
       - On hybrid SWA + Global models where global attention layers have
         different `H_kv` / `D_h` or tie `K=V` (`k_eq_v` / shared KV projection),
         use two components:
         `{"id": "swa_attn", "component": "attention/swa", "layer_count": "L_swa"}`
         and
         `{"id": "global_gqa_attn", "component": "attention/gqa", "layer_count": "L_global", "params": {"h_kv_sym": "H_kv_global", "d_h_sym": "D_h_global", "attention_k_eq_v": true}}`
         (omit `"h_kv_sym"`/`"d_h_sym"`/`"attention_k_eq_v"` when global layers
         share the same `H_kv`, `D_h`, and separate K/V projections as SWA).
     - Multi-Head Latent Attention (`attention/mla`) & DSA Lightning Indexer
       (`attention/dsa_indexer`):
       `{"id": "dsa_indexer", "component": "attention/dsa_indexer", "layer_count": "L_dsa"}`
       (auto-inserted before MLA when `indexer_layers > 0`) followed by
       `{"id": "mla_attn", "component": "attention/mla", "layer_count": "L"}`.
     - Hybrid Gated DeltaNet + Full GQA (`attention/gdn` + `attention/gqa`):
       `{"id": "gdn_linear_attn", "component": "attention/gdn", "layer_count": "L_gdn"}`
       followed by `attention/gqa` with `"layer_count": "L_gqa"`.
   - **FFN & Normalization Blocks**:
     - Pure dense FFN: `{"id": "dense_ffn", "component": "ffn/dense_ffn", "layer_count": "L"}`.
     - Pure MoE FFN (`L_dense = 0`): `{"id": "moe_ffn", "component": "ffn/moe", "layer_count": "L"}`.
     - Hybrid leading dense layers + MoE layers (`L_dense > 0`): include **both**
       `{"id": "dense_ffn_first", "component": "ffn/dense_ffn", "layer_count": "L_dense"}`
       and `{"id": "moe_ffn", "component": "ffn/moe", "layer_count": "L_moe"}`.
     - Normalization: `{"id": "rmsnorm_blocks", "component": "norm/rmsnorm", "layer_count": "L"}`
       (the engine automatically handles per-sublayer norms and `count_norm_ops`).
   - **Novel / Unimplemented Kernels (`primitives/*`)**:
     - Use `"component": "primitives/custom_kernel"` with inline algebraic
       `compute_terms`, `memory_terms`, `comm_terms`, and `weight_bytes_formula`
       (or `primitives/{matmul,vpu_elementwise,hbm_dma,collective_op}`).

### Extracting Hyperparameters from Code + Config (`modeling_*.py` + `config.yaml`)

When input specifications provide PyTorch/HuggingFace model source code
(`modeling_*.py`) and `config.yaml` rather than a Markdown card, map config
keys to `model_overrides`:
- `num_hidden_layers` -> `num_layers`
- `first_k_dense_replace` -> `num_dense_layers`
- `hidden_size` -> `hidden_dim`
- `intermediate_size` (dense) -> `dense_ffn_hidden_dim`; `moe_intermediate_size` -> `expert_hidden_dim`
- `n_routed_experts` / `num_local_experts` -> `num_experts`
- `num_experts_per_tok` -> `top_k`
- `n_shared_experts` -> `num_shared_experts`
- `num_attention_heads` -> `num_q_heads`
- `num_key_value_heads` -> `num_kv_heads`
- `head_dim` -> `head_dim`
- `vocab_size` -> `vocab_size`
- `tie_word_embeddings: false` -> `untied_embeddings: true`

## 4. `modeling_conventions` Translation Tables (JSON & Plaintext Prose)

Input hardware or execution specs may specify modeling conventions either as a
structured `"modeling_conventions"` JSON object (`"<key>": {"value": <v>, "rationale": "..."}`)
or as natural-language prose in a Markdown document:

1. **Absent convention -> `analytic_roofline` defaults apply.** Never invent conventions not stated in the inputs.
2. **Conventions take precedence** over conflicting defaults or sibling fields in the same file.
3. **Training parallelism meshes**: For `"regime": "training"`, pass mesh axes (`ep_mesh`, `fsdp_mesh`, `dp_mesh`, `cp_mesh`, `pp_mesh`) as JSON integer arrays (for example `[4, 4, 4]`).

### Hardware Convention Keys -> `hw_overrides`

| Convention Key | Value | `roofline_call_spec.json` Field(s) |
| :--- | :--- | :--- |
| `peak_bf16_tflops_per_chip` | number | `hw_overrides.bf16_tflops_per_chip` |
| `peak_fp8_tflops_per_chip` | number | `hw_overrides.fp8_tflops_per_chip` |
| `peak_vpu_bf16_tflops_per_chip` | number | `hw_overrides.vpu_bf16_tflops_per_chip` |
| `peak_vpu_fp32_tflops_per_chip` | number | `hw_overrides.vpu_fp32_tflops_per_chip` |
| `hbm_bw_gbs_per_chip` | number | `hw_overrides.hbm_bw_gbs_per_chip` |
| `ici_link_bw_gbs_per_direction` | number (with `per_link`) | `hw_overrides.ici_bw_gbs_per_link` |
| `ici_flat_bw_gbs_per_device` | number (with `flat_per_device`) | `hw_overrides.ici_flat_bw_gbs_per_device` |
| `core_to_core_bw_gbs` | number | `hw_overrides.d2d_bw_gbs` |
| `ici_latency_us_per_hop` | number | `hw_overrides.ici_latency_us` |
| `efficiency_derates` | `"none"` | retired in engine; omit (no field needed) |
| `mxu_contraction_padding` | bool | `hw_overrides.mxu_contraction_padding = <bool>` (and `serving_config.mxu_contraction_padding = <bool>` for `decode`/`prefill`; or `hw_overrides.skip_mxu_pad_in_roofline = true` when `false`) |
| `attention_low_contraction_half_rate` | `true` | `hw_overrides.flash_systolic_underfill = true` **and** `training_config.flash_systolic_underfill = true` |

### Execution-Config Convention Keys -> Call-Spec Fields

| Convention Key | Value | `roofline_call_spec.json` Field(s) |
| :--- | :--- | :--- |
| `pricing_model` | `"first_principles_roofline"` | default in `analytic_roofline` (no field needed) |
| `pricing_model` | `"roofline_with_link_latency"` | combine with hardware `ici_latency_us_per_hop` |
| `step_scope` | `"matmul_attention_collectives"` | `training_config.roofline_scope = "matmul_attention_collectives"` (`"full"` -> omit) |
| `include_lm_head` | `false` | `training_config.include_vocab_head = false` (for `training`); omit `head/lm_head` from `components` or set `backend_options.analytic_roofline.conventions.include_lm_head = false` (for `decode` / `prefill`) |
| `count_norm_ops` | `false` | `model_overrides.norms_per_layer = 0` |
| `shared_experts_in_step` | `false` | `model_overrides.num_shared_experts = 0` |
| `separate_master_weight_copy` | bool | `model_overrides.master_weights = <value>` |
| `model_dtypes` | object | `model_overrides.<each key> = <each value>` |
| `tied_embeddings` | `false` | `model_overrides.untied_embeddings = true` |
| `causal_attention` | `false` | `model_overrides.causal_attention = false` **and** `training_config.causal_attention = false` |
| `linear_attention_state_dtype` | dtype | `model_overrides.linear_state_dtype` |
| `linear_attention_output_gate` | `false` | `model_overrides.linear_use_gate = false` |
| `gdn_non_chunked_prefill` | bool | `serving_config.gdn_non_chunked_prefill` (or `backend_options.analytic_roofline.conventions.gdn_non_chunked_prefill`; defaults to `false` chunked `4x` MXU scan, `true` opts into non-chunked per-token `6x` MXU + VPU recurrence) |
| `recompute` | `{"policy": "custom", "saved_on_device": [...], "offloaded_to_host": [...]}` | `training_config.remat_policy = "custom"`, `training_config.tensors_on_device = saved_on_device`, `training_config.tensors_to_offload = offloaded_to_host` |
| `recompute` | `{"policy": "<named>"}` | `training_config.remat_policy = "<named>"` |
| `recompute_ffn_down_projection` | bool | `training_config.remat_full_ffn = <bool>` |
| `recompute_lm_head` | bool | `training_config.remat_lm_head = <bool>` |
| `input_embedding_as_matmul` | `true` | `training_config.include_input_embedding_matmul = true` |
| `flash_attention_bwd_matmuls` | integer | `training_config.flash_bwd_matmuls` |
| `causal_sliding_window` | bool | `training_config.causal_swa = <bool>` |
| `comm_compute_overlap` | `"none"` | `training_config.separate_fsdp_comm_blocks = true` |
| `comm_compute_overlap` | `"per_module"` | `training_config.fsdp_comm_overlap_window = "module"` |
| `comm_compute_overlap` | `"per_pass_module"` | `training_config.fsdp_comm_overlap_window = "per_pass_module"` |
| `comm_compute_overlap` | `"default"` | `training_config.fsdp_comm_overlap_window = "default"` |
| `fsdp_weight_gather` | `"once_per_layer_backward"` / `"forward_gather_only"` / `"regather_for_recompute"` | `training_config.fsdp_weight_gather = "<value>"` |
| `fsdp_shards_vocab_tables` | bool | `training_config.lm_head_fsdp = <bool>` |
| `vocab_table_regather_in_backward` | bool | `training_config.lm_head_fsdp_regather_bwd = <bool>` |
| `fsdp_core_to_core_phase` | bool | `training_config.fsdp_include_d2d_phase = <bool>` |
| `gradient_dtype` | dtype | `training_config.wgrad_dtype` |
| `fsdp_all_gather_dtype` | dtype | `training_config.fsdp_ag_dtype` |
| `fsdp_reduce_scatter_dtype` | dtype | `training_config.fsdp_rs_dtype` |
| `weight_read_dtype` | dtype | `training_config.weight_read_dtype` (training) / `serving_config.weight_read_dtype` (decode, prefill) |
| `swiglu_fused_in_vmem` | bool | `training_config.fuse_swiglu_vmem = <bool>` (training) / `serving_config.fuse_swiglu_vmem = <bool>` (decode, prefill) |
| `moe_permute_fused_in_vmem` | bool | `training_config.vmem_fused_moe_roofline = <bool>` (training) / `serving_config.vmem_fused_moe_roofline = <bool>` (decode, prefill) |
| `prompt_len` | integer | `serving_config.prompt_len` (workload input, not `conventions`) |
| `kv_page_block_tokens` | integer | retired in engine; omit (no field needed) |
| `mla_weight_absorption` | bool | `serving_config.mla_absorb_decode = <bool>` (decode, default `true`) |
| `mla_prefill_weight_absorption` | bool | `serving_config.mla_absorb_prefill = <bool>` (prefill, default `false`) |
| `attention_av_dtype` | dtype | `serving_config.attn_av_dtype` |
| `attention_matmul_dtype` | `"activation"` or dtype | `serving_config.attn_matmul_dtype = "activation"` (or specified dtype) |
| `tp_logits_all_gather` | bool | `serving_config.lmhead_logits_allgather = <bool>` |
| `kv_head_dim_sharded_over_tp` | bool | `serving_config.kv_head_dim_sharded = <bool>` |
| `tp_activation_sharding` | `"sequence_parallel"` | `parallelism.activation_partitioned = true` |
| `ep_dispatch_collective` | `"all_gather"` / `"all_to_all"` / `"hierarchical_ag"` | `parallelism.ep_comm = "ag"` / `"a2a"` / `"hierarchical_ag"` |
| `ep_hierarchical_order` | `"ici_first"` (default) / `"d2d_first"` (opt-in) | `backend_options.analytic_roofline.conventions.ep_hierarchical_order` |
| `pcp_kv_strategy` | `"ring"` / `"allgather"` | `serving_config.pcp_kv_strategy` (or `parallelism.pcp_kv_strategy`) |
| `dcp_indexer_gather` | `"two_ag"` / `"single_ag"` | `serving_config.dcp_indexer_gather` |
| `sparse_attention_strategy` | `"gathered"` / `"masked_dense"` | `serving_config.sparse_attention_strategy` |
| `indexer_fused_scores` | bool | `serving_config.indexer_fused_scores` |
| `moe_unfused_routing_passes` | bool | `serving_config.moe_unfused_routing_passes` |
| `moe_router_allgather` | bool | `serving_config.moe_router_allgather` |
| `moe_read_all_experts_in_decode` | bool | `serving_config.moe_read_all_experts_in_decode` (also accepted via `model_overrides` / `parallelism`; default `false`; set `true` to charge all `E / EP` local routed experts, i.e. `active_e = E`, in decode weight reads instead of `min(E, max(K, (B/DP)*S_q*K))`) |
| `router_dtype` | dtype | `serving_config.router_dtype` (defaults to `"bf16"` MXU pipe) |

- **ASSUMPTION (`ep_hierarchical_order` on multi-core chips, e.g. TPU7x `c_share = 2`)**:
  - `"ici_first"` (**default**): Dual-core packages have separate per-core HBM stacks, so each core moves `(n_chips - 1) / EP` over shared per-core ICI (equivalently one consolidated chip-copy `(n_chips - 1) / n_chips` over unshared `chip_ici_bw`) plus `(c_share - 1) / c_share` D2D fan-out, consistent with `fsdp_core_to_core_phase` and matching benchmarks that state an ICI-then-D2D schedule.
  - `"d2d_first"` (**opt-in**): Idealized model where intra-chip D2D gathers `1 / EP` shards across cores (`(c_share - 1) / EP`) and inter-chip ICI delivers `(n_chips - 1) / n_chips` over unshared `chip_ici_bw` with zero post-ICI D2D broadcast (assumes hardware/ICI multicast into both HBM stacks).

## 5. Declarative `fusion_groups`, `fusion_policy` & MIP Op-DAG Export

For `prefill` and `decode` workloads, `analytic_roofline` supports evaluating arbitrary
hypothetical kernel fusions (e.g., `RMSNorm + QKV Proj`, `Gate+Up + SwiGLU + Down`,
`MLA Q-Down + Q-Up + Q-Absorb`) via `fusion_groups` and `fusion_policy` in
`roofline_call_spec.json` or via CLI flags (`--fusion-groups`, `--fusion-policy`,
`--fusion-mode custom`, `--export-op-graph <path>`).

- **`fusion_groups`**: Array of `{id, ops, layer_kinds?, allow_comm_fusion?, mxu_vpu_overlap?}`.
  Ops may be addressed by canonical `op_id` (e.g., `"norm/rmsnorm::pre_attn_norm"`),
  exact `operator` name, or `{"component": "<id>"}`. Unlisted ops remain unfused
  singletons. Addressing a `role="sub"` child, duplicating an op across groups,
  or creating a non-convex cycle raises `FusionValidationError`; crossing a
  collective barrier (when `allow_comm_fusion=false`) raises
  `FusionValidationError` under `barrier_policy: "reject"` (default) and splits
  the group with a warning under `barrier_policy: "split"`.
- **`mxu_vpu_overlap`** (`"parallel"` default, or `"serial"`):
  - `"parallel"` models concurrent TPU MXU and VPU pipelines inside a fused kernel
    (`max(T_mxu, T_vpu)`). This is also the default for whole-model
    `core/megakernel.py`.
  - `"serial"` sums `T_mxu + T_vpu` for conservative / legacy parity.
  - Note: `fusion_policy` applies to `fusion_groups` evaluation; `summary.megakernel`
    uses its own `mxu_vpu_overlap` default of `"parallel"`.
- **`deduplicate_shared_inputs`** (`true` default, or `false`):
  - When `true`, multiple ops inside the same fused group that read the same
    external activation tensor (e.g., fused `Q/K/V Proj` reading `attn_in_norm`)
    pay its HBM read once. This holds when a single Pallas kernel shares the
    tiled input buffer in VMEM across horizontal projections.
  - Set `deduplicate_shared_inputs: false` when VMEM spills, incompatible tile
    layouts, or register-pressure constraints force each consumer to re-read the
    shared input independently from HBM.
- **VMEM feasibility reporting** (`vmem_feasible`, `vmem_requires_tiling`, `vmem_tiled_mib`):
  Each fused group reports both its untiled live activation footprint and its
  double-buffered TPU-tiled working set (`M_tile = min(tokens_loc, MXU_DIM)`)
  against `vmem_usable_frac * VMEM_CAPACITY_MB` (default `0.85`). Set
  `enforce_vmem_feasibility: true` to fail fast on VMEM-infeasible groups during
  automated search.
- **Two-stage MIP-optimizer API & `--export-op-graph`**:
  Use `--export-op-graph <path>` (or `api.build_op_graph(spec, cells=...).to_mip_json()`)
  to export the pre-indexed op-DAG (including both exact `tensors` hyperedges and
  directed `edges`), and `api.evaluate_fusion_groups(op_graph, partition, policy=...)`
  for sub-100-microsecond partition re-pricing without re-running spec resolution.

## Bundled Hardware Specifications & Citations

- TPU7x (`tpu_v7x.json`), TPU v6e (`tpu_v6e.json`), TPU v5p (`tpu_v5p.json`), and TPU v5e (`tpu_v5e.json`) hardware specifications and public citations (`SOURCES.md`) ship alongside `cli.py` (`__init__.py`, `api.py`, `presets.py`, `parallelism_sweep.py`, `op_table.py`, `serving_scheduler.py`, `translator.py`, `formatter.py`, `call_spec.py`, `ir_validation.py`, `roofline-call-spec.json`, `roofline-output.json`) and modular component definitions (`token_embedding.py`, `gqa.py`, `mla.py`, `dsa_indexer.py`, `swa.py`, `gdn.py`, `dense_ffn.py`, `moe.py`, `rmsnorm.py`, `lm_head.py`, `matmul.py`, `vpu_elementwise.py`, `hbm_dma.py`, `collective_op.py`, `custom_kernel.py`).

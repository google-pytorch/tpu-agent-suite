# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Composable semantic blocks for arbitrary Hugging Face LLM architectures.

Models decoder-only and multimodal-text Hugging Face Transformers served on TPU
by composing orthogonal architectural primitives inferred from `config.json`:

  - **Token mixers (global / local layers):**
    - `GqaAttentionBlock`: unified full-context or sliding-window GQA/MHA/MQA
      with optional output gate (`attn_output_gate`), shared K=V
      (`attention_k_eq_v`), asymmetric global head dims, and sandwich RMSNorms.
    - `GatedDeltaNetBlock`: Gated DeltaNet linear attention.
    - `KdaAttentionBlock`: Kimi Delta Attention linear attention.
    - `MlaAttentionBlock`: absorbed Multi-Head Latent Attention (MLA) with
      optional low-rank Q (`q_lora_rank`) and sparse Lightning Indexer (DSA).
  - **Residual stream extensions:**
    - `MhcStreamBlock`: Manifold-Constrained Hyper-Connections (`hc_mult > 1`).
  - **Feed-forward sublayers:**
    - `FfnBlock`: gated (3-proj) or ungated (2-proj) dense MLP, mutually-
      exclusive sparse MoE with optional shared expert(s), or parallel dense
      MLP + routed MoE per layer.
  - **Outer spine:**
    - `VocabParallelEmbedHeadBlock` and `GreedySamplingBlock`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import collective_cost
import program

OpSpec = program.OpSpec
ParamSpec = program.ParamSpec
SemanticBlock = program.SemanticBlock

PARAM_SPECS: tuple[ParamSpec, ...] = (
    # Attention geometry & options.
    ParamSpec('n_kv_global', 'model', 'Global-attention KV heads'),
    ParamSpec('global_head_dim', 'model', 'Global-attention head dim'),
    ParamSpec(
        'attn_k_eq_v',
        'model',
        'Global attention shares K and V weights/cache (1/0)',
    ),
    ParamSpec(
        'k_eq_v_kv_dedup',
        'serving',
        'Global KV cache deduplicates K=V into 1x tensor (1=SoL, 0=2x K+V)',
    ),
    ParamSpec('attn_out_gate', 'model', 'Full attention output gate (1/0)'),
    ParamSpec('rope_dim_local', 'model', 'Local attention rotary dims/head'),
    ParamSpec('rope_dim_global', 'model', 'Global attention rotary dims/head'),
    # MLA + DSA Lightning Indexer parameters (0 when inactive).
    ParamSpec('q_lora_rank', 'model', 'MLA query LoRA rank (0 = direct Q)'),
    ParamSpec('kv_lora_rank', 'model',
              'MLA compressed KV latent rank (0=off)'),
    ParamSpec('qk_nope_head_dim', 'model', 'MLA non-RoPE Q/K head dim'),
    ParamSpec('qk_rope_head_dim', 'model',
              'MLA RoPE Q/K head dim (0 for NoPE)'),
    ParamSpec('v_head_dim', 'model', 'MLA value head dim'),
    ParamSpec(
        'mla_kv_rope_pad',
        'model',
        'MLA KV-cache RoPE width stored in HBM (qk_rope or 64 TPU pad)',
    ),
    ParamSpec(
        'n_full_indexer',
        'model',
        'Layers running a full sparse attention indexer (0 = off)',
    ),
    ParamSpec('index_n_heads', 'model', 'Sparse indexer query/weight heads'),
    ParamSpec('index_head_dim', 'model', 'Sparse indexer key/query head dim'),
    ParamSpec(
        'index_topk',
        'model',
        'Sparse attention top-k tokens selected per query (0 = dense)',
    ),
    ParamSpec(
        'index_kpool',
        'model',
        'Sparse indexer key pooling factor (1 = per-token)',
    ),
    ParamSpec(
        'idx_cache_b_tok',
        'dtype',
        'Sparse indexer K-cache bytes per token per full-indexer layer',
        'B',
    ),
    # Gated DeltaNet (GDN) linear-attention parameters (0 when inactive).
    ParamSpec('gdn_k_heads', 'model', 'Gated DeltaNet key heads'),
    ParamSpec('gdn_v_heads', 'model', 'Gated DeltaNet value heads'),
    ParamSpec('gdn_k_dim', 'model', 'Gated DeltaNet key head dim'),
    ParamSpec('gdn_v_dim', 'model', 'Gated DeltaNet value head dim'),
    ParamSpec('gdn_conv_k', 'model', 'Gated DeltaNet conv kernel size'),
    ParamSpec('gdn_chunk_size', 'serving',
              'Gated DeltaNet prefill chunk size'),
    # Kimi Delta Attention (KDA) linear-attention parameters (0 when inactive).
    ParamSpec('kda_heads', 'model', 'Kimi Delta Attention heads'),
    ParamSpec('kda_head_dim', 'model', 'Kimi Delta Attention head dim'),
    ParamSpec('kda_conv_k', 'model', 'KDA short causal conv kernel size'),
    ParamSpec('kda_chunk_size', 'serving', 'KDA prefill chunked WY size'),
    # mHC hyper-connection parameters (hc_mult=1 disables mHC).
    ParamSpec('hc_mult', 'model', 'mHC residual stream multiplicity (1=off)'),
    ParamSpec('hc_sinkhorn_iters', 'model', 'mHC Sinkhorn-Knopp iterations'),
    # FFN / MoE / shared-expert parameters.
    ParamSpec('n_dense_mlp', 'model', 'Layers with a dense MLP sublayer'),
    ParamSpec('n_moe_layers', 'model', 'Layers with a sparse MoE sublayer'),
    ParamSpec(
        'n_ffn_projs',
        'model',
        'Linear projections per FFN (3=gated SwiGLU/GeGLU, 2=ungated)',
    ),
    ParamSpec('d_ff_dense', 'model', 'Dense MLP intermediate size'),
    ParamSpec('d_ff_moe', 'model', 'Routed MoE expert intermediate size'),
    ParamSpec('d_ff_shared', 'model',
              'Shared expert total intermediate size (0=none)'),
    # Serving & phase parameters.
    ParamSpec(
        'active_seqs',
        'serving',
        'Active decode seqs on the slice (0 = batch; ragged kernels only)',
    ),
    ParamSpec('prefill_tokens', 'serving',
              'Prefill tokens per step (per copy)'),
    ParamSpec('decode_seqs', 'serving', 'Mixed decode seqs per prefill step'),
    ParamSpec(
        'decode_tokens',
        'serving',
        'Active decode tokens per replica for steady-state GEMMs (0 ='
        ' batch/dp)',
    ),
    ParamSpec('decode_kv', 'serving', 'Mixed decode KV context length'),
    ParamSpec('head_seqs', 'serving', 'LM-head / sampling sequence bucket'),
    # Per-module weight & activation dtypes.
    ParamSpec('attn_act_b', 'dtype', 'Attention GEMM input bytes', 'B'),
    ParamSpec('mla_w_b', 'dtype', 'MLA projection weight bytes', 'B'),
    ParamSpec('mla_act_b', 'dtype', 'MLA GEMM input activation bytes', 'B'),
    ParamSpec('mla_kvb_b', 'dtype', 'MLA absorbed W_UK/W_UV weight bytes',
              'B'),
    ParamSpec('dsa_wq_w_b', 'dtype', 'DSA indexer wq_b weight bytes', 'B'),
    ParamSpec('dsa_wq_act_b', 'dtype', 'DSA indexer wq_b input bytes', 'B'),
    ParamSpec('dsa_wk_w_b', 'dtype', 'DSA indexer wk/gate weight bytes', 'B'),
    ParamSpec('gdn_w_b', 'dtype', 'GDN in_proj_qkvz weight bytes', 'B'),
    ParamSpec('gdn_ba_w_b', 'dtype', 'GDN in_proj_ba weight bytes', 'B'),
    ParamSpec('gdn_out_w_b', 'dtype', 'GDN out_proj weight bytes', 'B'),
    ParamSpec('gdn_act_b', 'dtype', 'GDN in_proj_qkvz input bytes', 'B'),
    ParamSpec('gdn_ba_act_b', 'dtype', 'GDN in_proj_ba input bytes', 'B'),
    ParamSpec('gdn_out_act_b', 'dtype', 'GDN out_proj input bytes', 'B'),
    ParamSpec('gdn_state_b', 'dtype', 'Gated DeltaNet recurrent state bytes',
              'B'),
    ParamSpec('gdn_conv_state_b', 'dtype', 'Gated DeltaNet conv state bytes',
              'B'),
    ParamSpec('kda_w_b', 'dtype', 'KDA projection weight bytes', 'B'),
    ParamSpec('kda_act_b', 'dtype', 'KDA projection input bytes', 'B'),
    ParamSpec('kda_state_b', 'dtype', 'KDA recurrent state bytes', 'B'),
    ParamSpec('kda_conv_state_b', 'dtype', 'KDA conv state bytes', 'B'),
    ParamSpec('mlp_w_b', 'dtype', 'Dense MLP weight bytes', 'B'),
    ParamSpec('mlp_act_b', 'dtype', 'Dense MLP GEMM input bytes', 'B'),
    ParamSpec('shared_w_b', 'dtype', 'Shared expert weight bytes', 'B'),
    ParamSpec('shared_act_b', 'dtype', 'Shared expert GEMM input bytes', 'B'),
    ParamSpec('moe_act_b', 'dtype', 'Routed MoE GEMM input bytes', 'B'),
    ParamSpec('embed_act_b', 'dtype', 'LM head GEMM input bytes', 'B'),
)

DERIVED: tuple[tuple[str, str], ...] = (
    # Per-device token counts (replicated residual stream across attn_tp).
    (
        'hf_tok',
        ('IF(prefill_tokens + decode_seqs > 0, prefill_tokens + decode_seqs,'
         ' IF(decode_tokens > 0, decode_tokens, attn_tok_gpu))'),
    ),
    ('hf_active_seqs', 'IF(active_seqs > 0, active_seqs / attn_dp, seqs_gpu)'),
    ('hf_head_tok', 'IF(head_seqs > 0, head_seqs, hf_tok)'),
    # Standard local SWA and global GQA/MHA/MQA attention geometry.
    ('hf_q_heads', 'n_q / attn_tp'),
    ('hf_kv_local_heads', 'MAX(n_kv / attn_tp, 1)'),
    ('hf_kv_global_heads', 'MAX(n_kv_global / attn_tp, 1)'),
    ('hf_global_kv_proj_mult', 'IF(attn_k_eq_v > 0, 1, 2)'),
    (
        'hf_global_kv_cache_mult',
        'IF(attn_k_eq_v > 0, IF(k_eq_v_kv_dedup > 0, 1, 2), 2)',
    ),
    (
        'hf_local_qkv_cols',
        'hf_q_heads * head_dim + 2 * hf_kv_local_heads * head_dim',
    ),
    ('hf_local_o_rows', 'hf_q_heads * head_dim'),
    (
        'hf_global_qkv_cols',
        ('hf_q_heads * global_head_dim * (1 + attn_out_gate)'
         ' + hf_global_kv_proj_mult * hf_kv_global_heads * global_head_dim'),
    ),
    ('hf_global_o_rows', 'hf_q_heads * global_head_dim'),
    (
        'hf_kv_tok_local_b',
        '2 * hf_kv_local_heads * (head_dim * kv_b_local + kv_scale_b)',
    ),
    (
        'hf_kv_tok_global_std_b',
        ('hf_global_kv_cache_mult * hf_kv_global_heads'
         ' * (global_head_dim * kv_b_global + kv_scale_b)'),
    ),
    (
        'hf_local_attn_p_dev',
        'd_model * hf_local_qkv_cols + hf_local_o_rows * d_model',
    ),
    (
        'hf_global_attn_p_dev',
        'd_model * hf_global_qkv_cols + hf_global_o_rows * d_model',
    ),
    # MLA + optional sparse DSA Lightning Indexer geometry.
    ('hf_qk_hd', 'qk_nope_head_dim + qk_rope_head_dim'),
    ('hf_qkv_a_cols', 'q_lora_rank + kv_lora_rank + qk_rope_head_dim'),
    ('hf_q_b_in', 'IF(q_lora_rank > 0, q_lora_rank, d_model)'),
    ('hf_q_b_cols', 'hf_q_heads * hf_qk_hd'),
    ('hf_mla_o_rows', 'hf_q_heads * v_head_dim'),
    (
        'hf_mla_kv_tok_b',
        '(kv_lora_rank + mla_kv_rope_pad) * kv_b_global + kv_scale_b',
    ),
    ('hf_dsa_q_cols', 'index_n_heads * index_head_dim'),
    ('hf_dsa_wk_cols', 'index_head_dim + index_n_heads'),
    ('hf_dsa_has_kpool', 'IF(index_kpool > 1, 1, 0)'),
    (
        'hf_mla_w_bytes_dev',
        ('IF(kv_lora_rank > 0,'
         ' (d_model * hf_qkv_a_cols + hf_q_b_in * hf_q_b_cols'
         ' + hf_mla_o_rows * d_model) * mla_w_b'
         ' + hf_q_heads * kv_lora_rank * (qk_nope_head_dim + v_head_dim)'
         ' * mla_kvb_b, 0)'),
    ),
    (
        'hf_dsa_w_bytes_dev',
        ('IF(n_full_indexer > 0,'
         ' hf_q_b_in * hf_dsa_q_cols * dsa_wq_w_b'
         ' + d_model * (hf_dsa_wk_cols + hf_dsa_has_kpool * index_head_dim)'
         ' * dsa_wk_w_b, 0)'),
    ),
    # Gated DeltaNet (GDN) linear-attention geometry.
    ('hf_gdn_k_heads', 'IF(gdn_k_heads > 0, gdn_k_heads / attn_tp, 0)'),
    ('hf_gdn_v_heads', 'IF(gdn_v_heads > 0, gdn_v_heads / attn_tp, 0)'),
    ('hf_gdn_key_dim', 'hf_gdn_k_heads * gdn_k_dim'),
    ('hf_gdn_val_dim', 'hf_gdn_v_heads * gdn_v_dim'),
    ('hf_gdn_qkvz_cols', '2 * hf_gdn_key_dim + 2 * hf_gdn_val_dim'),
    ('hf_gdn_ba_cols', '2 * hf_gdn_v_heads'),
    ('hf_gdn_conv_dim', '2 * hf_gdn_key_dim + hf_gdn_val_dim'),
    (
        'hf_gdn_q_elems',
        ('IF(gdn_act_b < resid_b, d_model, 0)'
         ' + IF(gdn_ba_act_b < resid_b, d_model, 0)'
         ' + IF(gdn_out_act_b < resid_b, hf_gdn_val_dim, 0)'),
    ),
    (
        'hf_gdn_q_bytes_tok',
        ('IF(gdn_act_b < resid_b, d_model * (resid_b + gdn_act_b) + 4, 0)'
         ' + IF(gdn_ba_act_b < resid_b,'
         ' d_model * (resid_b + gdn_ba_act_b) + 4, 0)'
         ' + IF(gdn_out_act_b < resid_b,'
         ' hf_gdn_val_dim * (resid_b + gdn_out_act_b) + 4, 0)'),
    ),
    (
        'hf_gdn_state_seq_b',
        ('IF(gdn_v_heads > 0,'
         ' hf_gdn_v_heads * gdn_k_dim * gdn_v_dim * gdn_state_b'
         ' + hf_gdn_conv_dim * MAX(gdn_conv_k - 1, 0) * gdn_conv_state_b,'
         ' 0)'),
    ),
    # Kimi Delta Attention (KDA) linear-attention geometry.
    ('hf_kda_heads', 'IF(kda_heads > 0, kda_heads / attn_tp, 0)'),
    ('hf_kda_dim', 'hf_kda_heads * kda_head_dim'),
    ('hf_kda_qkvb_cols', '3 * hf_kda_dim + hf_kda_heads'),
    ('hf_kda_conv_dim', '3 * hf_kda_dim'),
    (
        'hf_kda_state_seq_b',
        ('IF(kda_heads > 0,'
         ' hf_kda_heads * kda_head_dim * kda_head_dim * kda_state_b'
         ' + hf_kda_conv_dim * MAX(kda_conv_k - 1, 0) * kda_conv_state_b,'
         ' 0)'),
    ),
    (
        'hf_kda_w_bytes_dev',
        ('IF(kda_heads > 0,'
         ' (d_model * hf_kda_qkvb_cols + d_model * 2 * kda_head_dim'
         ' + 2 * kda_head_dim * hf_kda_dim + hf_kda_dim * d_model) * kda_w_b'
         ' + hf_kda_conv_dim * kda_conv_k * resid_b, 0)'),
    ),
    # mHC hyper-connection geometry.
    ('hf_mhc_mix', '(2 + hc_mult) * hc_mult'),
    ('hf_mhc_in', 'hc_mult * d_model'),
    # Dense MLP, shared expert, and routed MoE geometry per device.
    ('hf_ffn_up_mult', 'MAX(n_ffn_projs - 1, 1)'),
    ('hf_dense_cols', 'IF(n_dense_mlp > 0, d_ff_dense / attn_tp, 0)'),
    ('hf_shared_cols', 'IF(d_ff_shared > 0, d_ff_shared / attn_tp, 0)'),
    ('hf_exp_per_dev', 'IF(n_experts > 0, n_experts / ep, 0)'),
    ('hf_moe_cols', 'IF(n_experts > 0, d_ff_moe / expert_tp, 0)'),
    ('hf_ep_dp', 'MAX(1, ep / attn_tp)'),
    ('hf_ep_unique_tok', 'hf_tok * hf_ep_dp'),
    (
        'hf_moe_rows_dev',
        'IF(n_experts > 0, (hf_ep_unique_tok * top_k / ep) * imbalance, 0)',
    ),
    (
        'hf_moe_occ_x',
        'IF(hf_exp_per_dev > 0, hf_moe_rows_dev / MAX(hf_exp_per_dev, 1), 0)',
    ),
    # Smooth 1 - exp(-x) via 3rd-order Taylor denominator for expected distinct
    # local experts touched per step under uniform routing.
    (
        'hf_exp_hit_dev',
        ('IF(hf_exp_per_dev > 0,'
         ' MIN(hf_exp_per_dev, MIN(hf_moe_rows_dev,'
         ' hf_exp_per_dev * (1 - 1 / (1 + hf_moe_occ_x'
         ' + 0.5 * hf_moe_occ_x * hf_moe_occ_x'
         ' + 0.1667 * hf_moe_occ_x * hf_moe_occ_x * hf_moe_occ_x)))), 0)'),
    ),
    # Memory per device (GB).
    (
        'mem_attn',
        ('(IF(kv_lora_rank > 0,'
         ' n_global * hf_mla_w_bytes_dev'
         ' + n_full_indexer * hf_dsa_w_bytes_dev,'
         ' n_global * hf_global_attn_p_dev * attn_w_b)'
         ' + IF(window > 0, n_local * hf_local_attn_p_dev * attn_w_b, 0))'
         ' / 1e9'),
    ),
    (
        'mem_gdn',
        ('IF(gdn_v_heads > 0,'
         ' n_local * (d_model * hf_gdn_qkvz_cols * gdn_w_b'
         ' + d_model * hf_gdn_ba_cols * gdn_ba_w_b'
         ' + hf_gdn_conv_dim * gdn_conv_k * resid_b'
         ' + hf_gdn_val_dim * d_model * gdn_out_w_b) / 1e9, 0)'),
    ),
    ('mem_kda', 'IF(kda_heads > 0, n_local * hf_kda_w_bytes_dev / 1e9, 0)'),
    (
        'mem_mhc',
        'IF(hc_mult > 1, n_layers * 2 * hf_mhc_mix * hf_mhc_in * 4 / 1e9, 0)',
    ),
    (
        'mem_experts',
        ('(n_dense_mlp * n_ffn_projs * d_model * hf_dense_cols * mlp_w_b'
         ' + n_moe_layers * (n_ffn_projs * d_model * hf_shared_cols'
         ' * shared_w_b + hf_exp_per_dev * n_ffn_projs * d_model'
         ' * hf_moe_cols * exp_bytes_per_p)) / 1e9'),
    ),
    (
        'mem_router',
        ('IF(n_experts > 0,'
         ' n_moe_layers * d_model * n_experts * router_w_b / 1e9, 0)'),
    ),
    (
        'mem_kv_local',
        ('IF(window > 0,'
         ' seqs_gpu * n_local * kv_cap_local * hf_kv_tok_local_b / 1e9, 0)'),
    ),
    (
        'mem_kv_global',
        ('IF(kv_lora_rank > 0,'
         ' seqs_gpu * kv_cap_global * (n_global * hf_mla_kv_tok_b'
         ' + n_full_indexer * idx_cache_b_tok) / 1e9,'
         ' seqs_gpu * n_global * kv_cap_global * hf_kv_tok_global_std_b'
         ' / 1e9)'),
    ),
    (
        'mem_gdn_state',
        'IF(gdn_v_heads > 0, seqs_gpu * n_local * hf_gdn_state_seq_b / 1e9, 0)',
    ),
    (
        'mem_kda_state',
        'IF(kda_heads > 0, seqs_gpu * n_local * hf_kda_state_seq_b / 1e9, 0)',
    ),
    (
        'mem_act',
        ('MAX(hf_tok * (hc_mult * d_model'
         ' + hf_ffn_up_mult * MAX(hf_dense_cols, hf_shared_cols)) * resid_b,'
         ' MAX(hf_moe_rows_dev * (d_model + hf_ffn_up_mult * hf_moe_cols)'
         ' * resid_b, hf_head_tok * vocab_text * coll_b)) / 1e9'),
    ),
    (
        'mem_total',
        ('mem_attn + mem_gdn + mem_kda + mem_mhc + mem_experts + mem_router'
         ' + mem_embed + mem_kv_local + mem_kv_global + mem_gdn_state'
         ' + mem_kda_state + mem_act'),
    ),
    # Whole-model parameter counts (all devices).
    (
        'hf_local_attn_full_p',
        ('d_model * (n_q * head_dim + 2 * n_kv * head_dim)'
         ' + n_q * head_dim * d_model'),
    ),
    (
        'hf_global_attn_full_p',
        ('d_model * (n_q * global_head_dim * (1 + attn_out_gate)'
         ' + hf_global_kv_proj_mult * n_kv_global * global_head_dim)'
         ' + n_q * global_head_dim * d_model'),
    ),
    (
        'hf_mla_full_p',
        ('IF(kv_lora_rank > 0,'
         ' d_model * hf_qkv_a_cols + hf_q_b_in * n_q * hf_qk_hd'
         ' + kv_lora_rank * n_q * (qk_nope_head_dim + v_head_dim)'
         ' + n_q * v_head_dim * d_model, 0)'),
    ),
    (
        'hf_dsa_full_p',
        ('IF(n_full_indexer > 0,'
         ' hf_q_b_in * hf_dsa_q_cols'
         ' + d_model * (hf_dsa_wk_cols + hf_dsa_has_kpool * index_head_dim),'
         ' 0)'),
    ),
    (
        'hf_gdn_full_p',
        ('IF(gdn_v_heads > 0,'
         ' d_model * (2 * gdn_k_heads * gdn_k_dim'
         ' + 2 * gdn_v_heads * gdn_v_dim + 2 * gdn_v_heads)'
         ' + (2 * gdn_k_heads * gdn_k_dim + gdn_v_heads * gdn_v_dim)'
         ' * gdn_conv_k + gdn_v_heads * gdn_v_dim * d_model, 0)'),
    ),
    (
        'hf_kda_full_p',
        ('IF(kda_heads > 0,'
         ' d_model * (3 * kda_heads * kda_head_dim + kda_heads)'
         ' + d_model * 2 * kda_head_dim'
         ' + 2 * kda_head_dim * kda_heads * kda_head_dim'
         ' + 3 * kda_heads * kda_head_dim * kda_conv_k'
         ' + kda_heads * kda_head_dim * d_model, 0)'),
    ),
    (
        'hf_mhc_full_p',
        'IF(hc_mult > 1, 2 * hf_mhc_mix * hf_mhc_in, 0)',
    ),
    (
        'hf_local_full_p',
        ('IF(window > 0, hf_local_attn_full_p, 0) + hf_gdn_full_p +'
         ' hf_kda_full_p'),
    ),
    (
        'hf_global_full_p',
        'IF(kv_lora_rank > 0, hf_mla_full_p, hf_global_attn_full_p)',
    ),
    (
        'act_p',
        ('n_global * hf_global_full_p + n_full_indexer * hf_dsa_full_p'
         ' + n_local * hf_local_full_p + n_layers * hf_mhc_full_p'
         ' + n_dense_mlp * n_ffn_projs * d_model * d_ff_dense'
         ' + IF(n_experts > 0, n_moe_layers * (d_model * n_experts'
         ' + n_ffn_projs * d_model * d_ff_shared'
         ' + top_k * n_ffn_projs * d_model * d_ff_moe), 0)'),
    ),
    (
        'total_p',
        ('n_global * hf_global_full_p + n_full_indexer * hf_dsa_full_p'
         ' + n_local * hf_local_full_p + n_layers * hf_mhc_full_p'
         ' + n_dense_mlp * n_ffn_projs * d_model * d_ff_dense'
         ' + IF(n_experts > 0, n_moe_layers * (d_model * n_experts'
         ' + n_ffn_projs * d_model * d_ff_shared'
         ' + n_experts * n_ffn_projs * d_model * d_ff_moe), 0)'
         ' + (IF(embed_in_b > 0, vocab_in, 0) + vocab_text) * d_model'),
    ),
)

_LOCAL = ('local', )
_GLOBAL = ('global', )
_ALL = ('local', 'global')


def _op(
    key: str,
    category: str,
    label: str,
    *,
    count: str,
    block_key: str,
    layer_kinds: tuple[str, ...] = (),
    flops: str = '0',
    nbytes: str = '0',
    pipe: str = 'tf_matrix',
    mode: str = 'bw',
    compute_label: str = 'compute',
    transfers: str = '2',
    kv_dependent: bool = False,
    segment: str = 'layer',
) -> OpSpec:
    """Constructs one roofline `OpSpec` row."""
    return OpSpec(
        key,
        category,
        label,
        count=count,
        flops=flops,
        nbytes=nbytes,
        pipe=pipe,
        bw='hbm_bw',
        mode=mode,
        compute_label=compute_label,
        kv_dependent=kv_dependent,
        transfers=transfers,
        segment=segment,
        block_key=block_key,
        layer_kinds=layer_kinds,
    )


def _gemm_bytes(
    k: str,
    n: str,
    w_b: str,
    in_b: str = 'resid_b',
    tok: str = 'hf_tok',
) -> str:
    """Returns HBM bytes expression for one GEMM with a `[k, n]` weight."""
    return f'{k} * {n} * {w_b} + {tok} * ({k} * {in_b} + {n} * resid_b)'


def _eltwise(
        key: str,
        category: str,
        label: str,
        *,
        count: str,
        block_key: str,
        flops: str,
        nbytes: str,
        layer_kinds: tuple[str, ...] = (),
        segment: str = 'layer',
) -> OpSpec:
    """Constructs a vector-unit elementwise or normalization row."""
    return _op(
        key,
        category,
        label,
        count=count,
        block_key=block_key,
        layer_kinds=layer_kinds,
        flops=flops,
        nbytes=nbytes,
        pipe='tf_alu_fp32',
        mode='floor',
        compute_label='ALU',
        segment=segment,
    )


def _add_norm(
        key: str,
        category: str,
        label: str,
        *,
        count: str,
        block_key: str,
        layer_kinds: tuple[str, ...] = (),
        segment: str = 'layer',
) -> OpSpec:
    """Constructs a fused residual-add + RMSNorm row."""
    return _eltwise(
        key,
        category,
        label,
        count=count,
        block_key=block_key,
        layer_kinds=layer_kinds,
        flops='hf_tok * d_model * 6',
        nbytes='hf_tok * d_model * (4 * resid_b) + d_model * resid_b',
        segment=segment,
    )


def _rmsnorm(
        key: str,
        category: str,
        label: str,
        *,
        count: str,
        block_key: str,
        n_norms: int = 1,
        width: str = 'd_model',
        layer_kinds: tuple[str, ...] = (),
        segment: str = 'layer',
) -> OpSpec:
    """Constructs one or more standalone RMSNorm rows."""
    if n_norms == 1:
        return _eltwise(
            key,
            category,
            label,
            count=count,
            block_key=block_key,
            layer_kinds=layer_kinds,
            flops=f'hf_tok * {width} * 6',
            nbytes=f'hf_tok * {width} * 2 * resid_b + {width} * resid_b',
            segment=segment,
        )
    return _eltwise(
        key,
        category,
        label,
        count=count,
        block_key=block_key,
        layer_kinds=layer_kinds,
        flops=f'{n_norms} * hf_tok * {width} * 6',
        nbytes=(
            f'{n_norms} * (hf_tok * {width} * 2 * resid_b + {width} * resid_b)'
        ),
        segment=segment,
    )


def _comm(
        key: str,
        category: str,
        label: str,
        *,
        block_key: str,
        layer_kinds: tuple[str, ...] = (),
        segment: str = 'layer',
) -> OpSpec:
    """Constructs a collective communication row."""
    return OpSpec(
        key,
        category,
        label,
        bw='comm_bw',
        mode='comm',
        segment=segment,
        block_key=block_key,
        layer_kinds=layer_kinds,
    )


def _mixed_or_decode(
    phase: program.PhaseKind,
    *,
    prefix: str,
    category: str,
    block_key: str,
    layer_kinds: tuple[str, ...],
    count: str,
    prefill_label: str,
    prefill_flops: str,
    prefill_nbytes: str,
    prefill_pipe: str,
    mixed_decode_label: str,
    decode_label: str,
    decode_flops: Callable[[str, str], str],
    decode_nbytes: Callable[[str, str], str],
    decode_pipe: str,
    decode_key_suffix: str = 'core',
    decode_compute_label: str = 'compute',
    kv_dependent: bool = False,
) -> tuple[OpSpec, ...]:
    """Emits `(prefill, mixed_decode)` in prefill phase or `(decode,)` in decode."""
    if phase == 'prefill':
        return (
            _op(
                f'{prefix}_prefill',
                category,
                prefill_label,
                count=f'IF(prefill_tokens > 0, {count}, 0)',
                block_key=block_key,
                layer_kinds=layer_kinds,
                flops=prefill_flops,
                nbytes=prefill_nbytes,
                pipe=prefill_pipe,
                kv_dependent=kv_dependent,
            ),
            _op(
                f'{prefix}_decode',
                category,
                mixed_decode_label,
                count=f'IF(decode_seqs > 0, {count}, 0)',
                block_key=block_key,
                layer_kinds=layer_kinds,
                flops=decode_flops('decode_seqs', 'decode_kv'),
                nbytes=decode_nbytes('decode_seqs', 'decode_kv'),
                pipe=decode_pipe,
                compute_label=decode_compute_label,
            ),
        )
    return (_op(
        f'{prefix}_{decode_key_suffix}',
        category,
        decode_label,
        count=count,
        block_key=block_key,
        layer_kinds=layer_kinds,
        flops=decode_flops('hf_active_seqs', 'kv'),
        nbytes=decode_nbytes('hf_active_seqs', 'kv'),
        pipe=decode_pipe,
        compute_label=decode_compute_label,
        kv_dependent=kv_dependent,
    ), )


def _gated_ffn_ops(
    prefix: str,
    category: str,
    title: str,
    *,
    count: str,
    cols: str,
    w_b: str,
    act_b: str,
    pipe: str,
    block_key: str,
) -> list[OpSpec]:
    """Emits the 3-op gated/ungated FFN sequence (gate+up, act, down)."""
    return [
        _op(
            f'{prefix}_gate_up',
            category,
            f'{title} gate+up ({{d_model:.0f}} -> {{hf_ffn_up_mult:.0f}} x {{{cols}:.0f}})',
            count=count,
            block_key=block_key,
            layer_kinds=_ALL,
            flops=f'2 * hf_tok * d_model * hf_ffn_up_mult * {cols}',
            nbytes=_gemm_bytes('d_model', f'hf_ffn_up_mult * {cols}', w_b,
                               act_b),
            pipe=pipe,
            transfers='3',
        ),
        _eltwise(
            f'{prefix}_act',
            category,
            f'{title} activation',
            count=count,
            block_key=block_key,
            layer_kinds=_ALL,
            flops=f'hf_tok * {cols} * 6',
            nbytes=f'hf_tok * {cols} * (hf_ffn_up_mult + 1) * resid_b',
        ),
        _op(
            f'{prefix}_down',
            category,
            f'{title} down ({{{cols}:.0f}} -> {{d_model:.0f}})',
            count=count,
            block_key=block_key,
            layer_kinds=_ALL,
            flops=f'2 * hf_tok * {cols} * d_model',
            nbytes=_gemm_bytes(cols, 'd_model', w_b, act_b),
            pipe=pipe,
            transfers='3',
        ),
    ]


class GqaAttentionBlock(SemanticBlock):
    """Unified sliding-window (local) or full-context (global) GQA block."""

    stage = 'backbone'

    def __init__(
        self,
        *,
        is_local: bool = False,
        pipe: str = 'tf_matrix',
        kernel_pipe: str = 'tf_matrix',
        has_out_gate: bool = False,
        has_act_quant: bool = False,
        sandwich_norms: bool = False,
        owns_mem_attn: bool = True,
        phase: program.PhaseKind = 'decode',
    ) -> None:
        self.is_local = is_local
        self.key = 'swa_attn' if is_local else 'full_attn'
        self.label = ('Sliding-window attention'
                      if is_local else 'Full attention')
        self.pipe = pipe
        self.kernel_pipe = kernel_pipe
        self.has_out_gate = has_out_gate and not is_local
        self.has_act_quant = has_act_quant
        self.sandwich_norms = sandwich_norms
        self.owns_mem_attn = owns_mem_attn
        self.phase = phase

    def param_names(self) -> tuple[str, ...]:
        if self.is_local:
            return ('rope_dim_local', 'attn_act_b')
        return (
            'n_kv_global',
            'global_head_dim',
            'attn_k_eq_v',
            'k_eq_v_kv_dedup',
            'attn_out_gate',
            'rope_dim_global',
            'attn_act_b',
        )

    def memory_rows(self) -> tuple[tuple[str, str], ...]:
        rows: list[tuple[str, str]] = []
        if self.owns_mem_attn:
            rows.append((
                'mem_attn',
                'Attention weights (SWA + global)'
                if self.is_local else 'Full-attention weights (QKV, O)',
            ))
        if self.is_local:
            rows.append(('mem_kv_local', 'KV cache, sliding-window layers'))
        else:
            rows.append(('mem_kv_global', 'KV cache, full-attention layers'))
        return tuple(rows)

    def op_specs(self) -> tuple[OpSpec, ...]:
        if self.is_local:
            p, n, lk = 'swa', 'n_local', _LOCAL
            kv_h, hd = 'hf_kv_local_heads', 'head_dim'
            qkv_cols, o_rows = 'hf_local_qkv_cols', 'hf_local_o_rows'
            kv_tok_b, rope = 'hf_kv_tok_local_b', 'rope_dim_local'
            pf_kv = 'MIN(kv, window)'
            pf_kv_b = 'MIN(kv + prefill_tokens / 2, prefill_tokens + window)'

            def dec_kv_fn(k_expr: str) -> str:
                return f'MIN({k_expr}, window)'

            pf_lbl = ('SWA prefill paged attention ({hf_q_heads:.0f} Q /'
                      ' {hf_kv_local_heads:.0f} KV, window {window:.0f})')
            mdec_lbl = ('SWA mixed decode attention ({decode_seqs:.0f} seqs'
                        ' @ window {window:.0f})')
            dec_lbl = ('SWA decode paged attention ({hf_q_heads:.0f} Q /'
                       ' {hf_kv_local_heads:.0f} KV, window {window:.0f})')
            qkv_lbl = 'SWA QKV GEMM ({d_model:.0f} -> {hf_local_qkv_cols:.0f})'
            o_lbl = 'SWA O GEMM ({hf_local_o_rows:.0f} -> {d_model:.0f})'
            rope_lbl = 'SWA Q/K RMSNorm + RoPE (d={head_dim:.0f})'
            kv_w_lbl = 'SWA KV-cache write'
            comm_lbl = 'SWA output all-reduce (TP={attn_tp:.0f})'
            norm_lbl = ('SWA pre + post attention RMSNorms',
                        'SWA input RMSNorm (fused residual add)')
            quant_lbl = 'SWA dynamic activation quantization'
        else:
            p, n, lk = 'attn', 'n_global', _GLOBAL
            kv_h, hd = 'hf_kv_global_heads', 'global_head_dim'
            qkv_cols, o_rows = 'hf_global_qkv_cols', 'hf_global_o_rows'
            kv_tok_b, rope = 'hf_kv_tok_global_std_b', 'rope_dim_global'
            pf_kv = 'kv'
            pf_kv_b = '(kv + prefill_tokens / 2)'

            def dec_kv_fn(k_expr: str) -> str:
                return k_expr

            pf_lbl = ('Prefill paged attention ({hf_q_heads:.0f} Q /'
                      ' {hf_kv_global_heads:.0f} KV, d={global_head_dim:.0f},'
                      ' eff. KV {kv:.0f})')
            mdec_lbl = ('Mixed decode attention ({decode_seqs:.0f} seqs'
                        ' @ KV {decode_kv:.0f})')
            dec_lbl = ('Paged attention ({hf_q_heads:.0f} Q /'
                       ' {hf_kv_global_heads:.0f} KV, d={global_head_dim:.0f},'
                       ' KV {kv:.0f})')
            qkv_lbl = (
                'QKV + output-gate GEMM ({d_model:.0f} -> {hf_global_qkv_cols:.0f})'
                if self.has_out_gate else
                'QKV GEMM ({d_model:.0f} -> {hf_global_qkv_cols:.0f})')
            o_lbl = 'O GEMM ({hf_global_o_rows:.0f} -> {d_model:.0f})'
            rope_lbl = ('Q/K RMSNorm + RoPE ({rope_dim_global:.0f} of'
                        ' {global_head_dim:.0f})')
            kv_w_lbl = 'KV-cache write'
            comm_lbl = 'Attention output all-reduce (TP={attn_tp:.0f})'
            norm_lbl = ('Global pre + post attention RMSNorms',
                        'Input RMSNorm (fused residual add)')
            quant_lbl = 'Dynamic activation quantization (QKV + O GEMMs)'

        k = self.key
        core_ops = _mixed_or_decode(
            self.phase,
            prefix=p,
            category='attn',
            block_key=k,
            layer_kinds=lk,
            count=n,
            prefill_label=pf_lbl,
            prefill_flops=f'4 * prefill_tokens * hf_q_heads * {pf_kv} * {hd}',
            prefill_nbytes=(
                f'{pf_kv_b} * {kv_tok_b}'
                f' + prefill_tokens * hf_q_heads * {hd} * 2 * resid_b'),
            prefill_pipe=self.kernel_pipe,
            mixed_decode_label=mdec_lbl,
            decode_label=dec_lbl,
            decode_flops=lambda tok, kv:
            f'4 * {tok} * hf_q_heads * {dec_kv_fn(kv)} * {hd}',
            decode_nbytes=lambda tok, kv:
            (f'{tok} * {dec_kv_fn(kv)} * {kv_tok_b}'
             f' + {tok} * hf_q_heads * {hd} * 2 * resid_b'),
            decode_pipe=self.kernel_pipe,
            kv_dependent=True,
        )
        gate_ops: tuple[OpSpec, ...] = ()
        if self.has_out_gate:
            gate_ops = (_eltwise(
                'attn_out_gate',
                'attn',
                'Output gate (sigmoid(gate) x attention)',
                count=n,
                block_key=k,
                layer_kinds=lk,
                flops=f'hf_tok * {o_rows} * 5 * attn_out_gate',
                nbytes=f'hf_tok * {o_rows} * 3 * resid_b * attn_out_gate',
            ), )
        quant_ops: tuple[OpSpec, ...] = ()
        if self.has_act_quant:
            quant_ops = (_eltwise(
                f'{p}_act_quant',
                'attn',
                quant_lbl,
                count=f'IF(attn_act_b < resid_b, {n}, 0)',
                block_key=k,
                layer_kinds=lk,
                flops=f'hf_tok * (d_model + {o_rows}) * 4',
                nbytes=(f'hf_tok * ((d_model + {o_rows})'
                        ' * (resid_b + attn_act_b) + 8)'),
            ), )
        norm_op = (_rmsnorm(
            f'{p}_norms',
            'attn',
            norm_lbl[0],
            count=n,
            block_key=k,
            n_norms=2,
            layer_kinds=lk,
        ) if self.sandwich_norms else _add_norm(
            f'{p}_in_norm',
            'attn',
            norm_lbl[1],
            count=n,
            block_key=k,
            layer_kinds=lk,
        ))
        return (
            norm_op,
            _op(
                f'{p}_qkv_proj',
                'attn',
                qkv_lbl,
                count=n,
                block_key=k,
                layer_kinds=lk,
                flops=f'2 * hf_tok * d_model * {qkv_cols}',
                nbytes=_gemm_bytes('d_model', qkv_cols, 'attn_w_b',
                                   'attn_act_b'),
                pipe=self.pipe,
                transfers='3',
            ),
            _eltwise(
                f'{p}_qk_norm_rope',
                'attn',
                rope_lbl,
                count=n,
                block_key=k,
                layer_kinds=lk,
                flops=
                f'hf_tok * (hf_q_heads + {kv_h}) * ({hd} * 6 + {rope} * 3)',
                nbytes=f'hf_tok * (hf_q_heads + {kv_h}) * {hd} * 2 * resid_b',
            ),
            _eltwise(
                f'{p}_kv_write',
                'attn',
                kv_w_lbl,
                count=n,
                block_key=k,
                layer_kinds=lk,
                flops='0',
                nbytes=f'hf_tok * {kv_tok_b}',
            ),
            *core_ops,
            *gate_ops,
            _op(
                f'{p}_o_proj',
                'attn',
                o_lbl,
                count=n,
                block_key=k,
                layer_kinds=lk,
                flops=f'2 * hf_tok * {o_rows} * d_model',
                nbytes=_gemm_bytes(o_rows, 'd_model', 'attn_w_b',
                                   'attn_act_b'),
                pipe=self.pipe,
                transfers='3',
            ),
            *quant_ops,
            _comm(
                f'{p}_out_comm',
                'attn',
                comm_lbl,
                block_key=k,
                layer_kinds=lk,
            ),
        )


class GatedDeltaNetBlock(SemanticBlock):
    """Gated DeltaNet linear attention on local hybrid layers."""

    key = 'gdn'
    stage = 'backbone'
    label = 'Gated DeltaNet'

    def __init__(
        self,
        *,
        pipe: str = 'tf_matrix',
        ba_pipe: str | None = None,
        out_pipe: str | None = None,
        kernel_pipe: str = 'tf_matrix',
        has_act_quant: bool = False,
        phase: program.PhaseKind = 'decode',
    ) -> None:
        self.pipe = pipe
        self.ba_pipe = ba_pipe or pipe
        self.out_pipe = out_pipe or pipe
        self.kernel_pipe = kernel_pipe
        self.has_act_quant = has_act_quant
        self.phase = phase

    def param_names(self) -> tuple[str, ...]:
        return (
            'gdn_k_heads',
            'gdn_v_heads',
            'gdn_k_dim',
            'gdn_v_dim',
            'gdn_conv_k',
            'gdn_chunk_size',
            'gdn_w_b',
            'gdn_ba_w_b',
            'gdn_out_w_b',
            'gdn_act_b',
            'gdn_ba_act_b',
            'gdn_out_act_b',
            'gdn_state_b',
            'gdn_conv_state_b',
        )

    def memory_rows(self) -> tuple[tuple[str, str], ...]:
        return (
            ('mem_gdn', 'Gated DeltaNet weights (in_proj, conv, out_proj)'),
            ('mem_gdn_state', 'Gated DeltaNet state (recurrent + conv)'),
        )

    def op_specs(self) -> tuple[OpSpec, ...]:
        n, k = 'n_local', self.key
        core_ops = _mixed_or_decode(
            self.phase,
            prefix='gdn',
            category='gdn',
            block_key=k,
            layer_kinds=_LOCAL,
            count=n,
            prefill_label=(
                'Prefill conv1d + chunked delta rule'
                ' (C={gdn_chunk_size:.0f}, {hf_gdn_v_heads:.0f} heads)'),
            prefill_flops=(
                'prefill_tokens * (2 * gdn_conv_k * hf_gdn_conv_dim'
                ' + 6 * hf_gdn_v_heads * gdn_k_dim * gdn_v_dim'
                ' + 2 * gdn_chunk_size * (hf_gdn_v_heads * (2 * gdn_k_dim'
                ' + 2 * gdn_v_dim) + hf_gdn_k_heads * gdn_k_dim))'),
            prefill_nbytes=(
                '2 * hf_gdn_state_seq_b + prefill_tokens *'
                ' (hf_gdn_conv_dim + hf_gdn_val_dim + 2 * hf_gdn_v_heads) *'
                ' resid_b'),
            prefill_pipe=self.kernel_pipe,
            mixed_decode_label=('Mixed decode conv1d + delta rule'
                                ' ({decode_seqs:.0f} seqs; state r+w)'),
            decode_label=('Causal conv1d + gated delta rule'
                          ' ({hf_gdn_v_heads:.0f} heads; state read + write)'),
            decode_flops=lambda tok, _kv:
            (f'{tok} * (2 * gdn_conv_k * hf_gdn_conv_dim'
             ' + 7 * hf_gdn_v_heads * gdn_k_dim * gdn_v_dim)'),
            decode_nbytes=lambda tok, _kv:
            (f'{tok} * 2 * hf_gdn_state_seq_b + {tok} *'
             ' (hf_gdn_conv_dim + hf_gdn_val_dim + 2 * hf_gdn_v_heads) *'
             ' resid_b'),
            decode_pipe='tf_alu_fp32',
            decode_key_suffix='recurrence',
            decode_compute_label='ALU',
        )
        quant_ops: tuple[OpSpec, ...] = ()
        if self.has_act_quant:
            quant_ops = (_eltwise(
                'gdn_act_quant',
                'gdn',
                'Dynamic activation quantization (GDN GEMMs)',
                count='IF(hf_gdn_q_elems > 0, n_local, 0)',
                block_key=k,
                layer_kinds=_LOCAL,
                flops='hf_tok * hf_gdn_q_elems * 4',
                nbytes='hf_tok * hf_gdn_q_bytes_tok',
            ), )
        return (
            _add_norm(
                'gdn_in_norm',
                'gdn',
                'Input RMSNorm (fused residual add)',
                count=n,
                block_key=k,
                layer_kinds=_LOCAL,
            ),
            _op(
                'gdn_in_proj',
                'gdn',
                'in_proj qkvz GEMM ({d_model:.0f} -> {hf_gdn_qkvz_cols:.0f})',
                count=n,
                block_key=k,
                layer_kinds=_LOCAL,
                flops='2 * hf_tok * d_model * hf_gdn_qkvz_cols',
                nbytes=_gemm_bytes('d_model', 'hf_gdn_qkvz_cols', 'gdn_w_b',
                                   'gdn_act_b'),
                pipe=self.pipe,
                transfers='3',
            ),
            _op(
                'gdn_in_proj_ba',
                'gdn',
                'in_proj ba GEMM ({d_model:.0f} -> {hf_gdn_ba_cols:.0f})',
                count=n,
                block_key=k,
                layer_kinds=_LOCAL,
                flops='2 * hf_tok * d_model * hf_gdn_ba_cols',
                nbytes=_gemm_bytes('d_model', 'hf_gdn_ba_cols', 'gdn_ba_w_b',
                                   'gdn_ba_act_b'),
                pipe=self.ba_pipe,
                transfers='3',
            ),
            *core_ops,
            _eltwise(
                'gdn_out_norm',
                'gdn',
                'Gated RMSNorm (norm(o) x SiLU(z))',
                count=n,
                block_key=k,
                layer_kinds=_LOCAL,
                flops='hf_tok * hf_gdn_val_dim * 8',
                nbytes='hf_tok * hf_gdn_val_dim * 3 * resid_b',
            ),
            _op(
                'gdn_out_proj',
                'gdn',
                'out_proj GEMM ({hf_gdn_val_dim:.0f} -> {d_model:.0f})',
                count=n,
                block_key=k,
                layer_kinds=_LOCAL,
                flops='2 * hf_tok * hf_gdn_val_dim * d_model',
                nbytes=_gemm_bytes('hf_gdn_val_dim', 'd_model', 'gdn_out_w_b',
                                   'gdn_out_act_b'),
                pipe=self.out_pipe,
                transfers='3',
            ),
            *quant_ops,
            _comm(
                'gdn_out_comm',
                'gdn',
                'GDN output all-reduce (TP={attn_tp:.0f})',
                block_key=k,
                layer_kinds=_LOCAL,
            ),
        )


class KdaAttentionBlock(SemanticBlock):
    """Kimi Delta Attention (KDA) linear-attention block."""

    key = 'kda'
    stage = 'backbone'
    label = 'Kimi Delta Attention (KDA)'

    def __init__(
        self,
        *,
        pipe: str = 'tf_matrix',
        kernel_pipe: str = 'tf_matrix',
        phase: program.PhaseKind = 'decode',
    ) -> None:
        self.pipe = pipe
        self.kernel_pipe = kernel_pipe
        self.phase = phase

    def memory_rows(self) -> tuple[tuple[str, str], ...]:
        return (
            ('mem_kda', 'KDA linear-attention weights'),
            ('mem_kda_state', 'KDA recurrent + conv1d state'),
        )

    def op_specs(self) -> tuple[OpSpec, ...]:
        n, k = 'n_local', self.key
        core_ops = _mixed_or_decode(
            self.phase,
            prefix='kda',
            category='gdn',
            block_key=k,
            layer_kinds=_LOCAL,
            count=n,
            prefill_label=(
                'KDA prefill conv1d + chunked WY'
                ' (C={kda_chunk_size:.0f}, {hf_kda_heads:.0f} heads)'),
            prefill_flops=(
                'prefill_tokens * (2 * kda_conv_k * hf_kda_conv_dim'
                ' + 6 * hf_kda_heads * kda_head_dim * kda_head_dim'
                ' + 2 * kda_chunk_size * hf_kda_heads * 5 * kda_head_dim)'),
            prefill_nbytes=(
                '2 * hf_kda_state_seq_b'
                ' + prefill_tokens * (4 * hf_kda_dim + hf_kda_heads)'
                ' * resid_b'),
            prefill_pipe=self.kernel_pipe,
            mixed_decode_label=(
                'KDA mixed decode conv1d + recurrence ({decode_seqs:.0f} seqs)'
            ),
            decode_label=(
                'KDA decode conv1d + delta rule'
                ' ({hf_kda_heads:.0f} heads x {kda_head_dim:.0f}^2)'),
            decode_flops=lambda tok, _kv:
            (f'{tok} * (2 * kda_conv_k * hf_kda_conv_dim'
             ' + 6 * hf_kda_heads * kda_head_dim * kda_head_dim)'),
            decode_nbytes=lambda tok, _kv:
            (f'{tok} * 2 * hf_kda_state_seq_b'
             f' + {tok} * (4 * hf_kda_dim + hf_kda_heads) * resid_b'),
            decode_pipe=self.kernel_pipe,
            decode_key_suffix='recurrence',
        )
        return (
            _rmsnorm(
                'kda_in_norm',
                'gdn',
                'KDA input RMSNorm',
                count=n,
                block_key=k,
                layer_kinds=_LOCAL,
            ),
            _op(
                'kda_qkvb_proj',
                'gdn',
                'KDA fused_qkvb_proj ({d_model:.0f} -> {hf_kda_qkvb_cols:.0f})',
                count=n,
                block_key=k,
                layer_kinds=_LOCAL,
                flops='2 * hf_tok * d_model * hf_kda_qkvb_cols',
                nbytes=_gemm_bytes('d_model', 'hf_kda_qkvb_cols', 'kda_w_b',
                                   'kda_act_b'),
                pipe=self.pipe,
                transfers='3',
            ),
            _op(
                'kda_gate_a_proj',
                'gdn',
                'KDA fused_fa_ga_proj ({d_model:.0f} -> 2 x {kda_head_dim:.0f})',
                count=n,
                block_key=k,
                layer_kinds=_LOCAL,
                flops='2 * hf_tok * d_model * 2 * kda_head_dim',
                nbytes=_gemm_bytes('d_model', '2 * kda_head_dim', 'kda_w_b',
                                   'kda_act_b'),
                pipe=self.pipe,
                transfers='3',
            ),
            _op(
                'kda_gate_b_proj',
                'gdn',
                'KDA f_b + g_b low-rank projections (2 x {kda_head_dim:.0f} ->'
                ' {hf_kda_dim:.0f})',
                count=n,
                block_key=k,
                layer_kinds=_LOCAL,
                flops='4 * hf_tok * kda_head_dim * hf_kda_dim',
                nbytes=('2 * (kda_head_dim * hf_kda_dim * kda_w_b'
                        ' + hf_tok * (kda_head_dim * kda_act_b'
                        ' + hf_kda_dim * resid_b))'),
                pipe=self.pipe,
                transfers='3',
            ),
            *core_ops,
            _eltwise(
                'kda_out_norm',
                'gdn',
                'KDA gated output RMSNorm',
                count=n,
                block_key=k,
                layer_kinds=_LOCAL,
                flops='hf_tok * hf_kda_dim * 10',
                nbytes=
                'hf_tok * hf_kda_dim * 3 * resid_b + hf_kda_dim * resid_b',
            ),
            _op(
                'kda_o_proj',
                'gdn',
                'KDA o_proj ({hf_kda_dim:.0f} -> {d_model:.0f})',
                count=n,
                block_key=k,
                layer_kinds=_LOCAL,
                flops='2 * hf_tok * hf_kda_dim * d_model',
                nbytes=_gemm_bytes('hf_kda_dim', 'd_model', 'kda_w_b',
                                   'kda_act_b'),
                pipe=self.pipe,
                transfers='3',
            ),
            _comm(
                'kda_out_comm',
                'gdn',
                'KDA output all-reduce (TP={attn_tp:.0f})',
                block_key=k,
                layer_kinds=_LOCAL,
            ),
        )


class MlaAttentionBlock(SemanticBlock):
    """Absorbed Multi-Head Latent Attention (MLA) + optional DSA indexer."""

    key = 'mla_attn'
    stage = 'backbone'
    label = 'MLA Attention'

    def __init__(
        self,
        *,
        mla_pipe: str = 'tf_matrix',
        kvb_pipe: str = 'tf_matrix',
        dsa_wq_pipe: str = 'tf_matrix',
        dsa_wk_pipe: str = 'tf_matrix',
        kernel_pipe: str = 'tf_matrix',
        has_dsa: bool = False,
        has_act_quant: bool = False,
        owns_mem_attn: bool = True,
        phase: program.PhaseKind = 'decode',
    ) -> None:
        self.mla_pipe = mla_pipe
        self.kvb_pipe = kvb_pipe
        self.dsa_wq_pipe = dsa_wq_pipe
        self.dsa_wk_pipe = dsa_wk_pipe
        self.kernel_pipe = kernel_pipe
        self.has_dsa = has_dsa
        self.has_act_quant = has_act_quant
        self.owns_mem_attn = owns_mem_attn
        self.phase = phase

    def memory_rows(self) -> tuple[tuple[str, str], ...]:
        rows: list[tuple[str, str]] = []
        if self.owns_mem_attn:
            lbl = 'MLA + DSA indexer weights' if self.has_dsa else 'MLA weights'
            rows.append(('mem_attn', lbl))
        kv_lbl = ('MLA latent KV cache (+ DSA indexer K cache)'
                  if self.has_dsa else 'MLA latent KV cache')
        rows.append(('mem_kv_global', kv_lbl))
        return tuple(rows)

    def op_specs(self) -> tuple[OpSpec, ...]:
        n, k = 'n_global', self.key
        ops: list[OpSpec] = [
            _rmsnorm(
                'mla_in_norm',
                'attn',
                'MLA input RMSNorm',
                count=n,
                block_key=k,
                layer_kinds=_GLOBAL,
            ),
            _op(
                'mla_qkv_a_proj',
                'attn',
                'MLA fused qkv_a_proj ({d_model:.0f} -> {hf_qkv_a_cols:.0f})',
                count=n,
                block_key=k,
                layer_kinds=_GLOBAL,
                flops='2 * hf_tok * d_model * hf_qkv_a_cols',
                nbytes=_gemm_bytes('d_model', 'hf_qkv_a_cols', 'mla_w_b',
                                   'mla_act_b'),
                pipe=self.mla_pipe,
                transfers='3',
            ),
            _eltwise(
                'mla_a_norms',
                'attn',
                'MLA q_a/kv_a RMSNorm + RoPE',
                count=n,
                block_key=k,
                layer_kinds=_GLOBAL,
                flops=('hf_tok * ((q_lora_rank + kv_lora_rank) * 6'
                       ' + (hf_q_heads + 1) * qk_rope_head_dim * 6)'),
                nbytes=(
                    'hf_tok * (q_lora_rank + kv_lora_rank + (hf_q_heads + 1)'
                    ' * qk_rope_head_dim) * 2 * resid_b'),
            ),
            _op(
                'mla_q_b_proj',
                'attn',
                'MLA q_b_proj ({hf_q_b_in:.0f} -> {hf_q_b_cols:.0f})',
                count=n,
                block_key=k,
                layer_kinds=_GLOBAL,
                flops='2 * hf_tok * hf_q_b_in * hf_q_b_cols',
                nbytes=_gemm_bytes('hf_q_b_in', 'hf_q_b_cols', 'mla_w_b',
                                   'mla_act_b'),
                pipe=self.mla_pipe,
                transfers='3',
            ),
            _op(
                'mla_q_absorb',
                'attn',
                'MLA absorbed Q BMM ({hf_q_heads:.0f}h: {qk_nope_head_dim:.0f}'
                ' -> {kv_lora_rank:.0f})',
                count=n,
                block_key=k,
                layer_kinds=_GLOBAL,
                flops=
                '2 * hf_tok * hf_q_heads * qk_nope_head_dim * kv_lora_rank',
                nbytes=(
                    'hf_q_heads * qk_nope_head_dim * kv_lora_rank * mla_kvb_b'
                    ' + hf_tok * hf_q_heads * (qk_nope_head_dim + kv_lora_rank)'
                    ' * resid_b'),
                pipe=self.kvb_pipe,
                transfers='3',
            ),
            _eltwise(
                'mla_kv_write',
                'attn',
                'MLA latent KV cache scatter (nope + rope)',
                count=n,
                block_key=k,
                layer_kinds=_GLOBAL,
                flops='hf_tok * (kv_lora_rank + mla_kv_rope_pad) * 2',
                nbytes=('hf_tok * ((kv_lora_rank + mla_kv_rope_pad) * resid_b'
                        ' + hf_mla_kv_tok_b)'),
            ),
        ]

        if self.has_dsa:
            idx_flops = ('2 * (prefill_tokens * (kv / MAX(index_kpool, 1))'
                         ' + decode_seqs * (decode_kv / MAX(index_kpool, 1)))'
                         ' * index_n_heads * (index_head_dim + 1)'
                         if self.phase == 'prefill' else
                         '2 * hf_active_seqs * (kv / MAX(index_kpool, 1))'
                         ' * index_n_heads * (index_head_dim + 1)')
            idx_nbytes = (
                '(MIN(kv + prefill_tokens / 2, kv_init) / MAX(index_kpool, 1)'
                ' + decode_seqs * (decode_kv / MAX(index_kpool, 1)))'
                ' * idx_cache_b_tok + hf_tok * (index_n_heads * index_head_dim'
                ' * resid_b + index_topk * 4)' if self.phase == 'prefill' else
                'hf_active_seqs * (kv / MAX(index_kpool, 1)) * idx_cache_b_tok'
                ' + hf_active_seqs * (index_n_heads * index_head_dim * resid_b'
                ' + index_topk * 4)')
            ops.extend([
                _op(
                    'dsa_wq_b',
                    'attn',
                    'DSA indexer wq_b ({hf_q_b_in:.0f} -> {hf_dsa_q_cols:.0f})',
                    count='n_full_indexer',
                    block_key=k,
                    layer_kinds=_GLOBAL,
                    flops='2 * hf_tok * hf_q_b_in * hf_dsa_q_cols',
                    nbytes=_gemm_bytes('hf_q_b_in', 'hf_dsa_q_cols',
                                       'dsa_wq_w_b', 'dsa_wq_act_b'),
                    pipe=self.dsa_wq_pipe,
                    transfers='3',
                ),
                _op(
                    'dsa_wk_proj',
                    'attn',
                    'DSA indexer wk + weights (+ kpool gate) proj',
                    count='n_full_indexer',
                    block_key=k,
                    layer_kinds=_GLOBAL,
                    flops=('2 * hf_tok * d_model * (hf_dsa_wk_cols'
                           ' + hf_dsa_has_kpool * index_head_dim)'),
                    nbytes=_gemm_bytes(
                        'd_model',
                        '(hf_dsa_wk_cols + hf_dsa_has_kpool * index_head_dim)',
                        'dsa_wk_w_b',
                        'resid_b',
                    ),
                    pipe=self.dsa_wk_pipe,
                    transfers='3',
                ),
                _eltwise(
                    'dsa_k_cache_write',
                    'attn',
                    'DSA indexer K cache scatter (+ kpool compress)',
                    count='n_full_indexer',
                    block_key=k,
                    layer_kinds=_GLOBAL,
                    flops=
                    'hf_tok * index_head_dim * (6 + 4 * hf_dsa_has_kpool)',
                    nbytes=('hf_tok * (index_head_dim * (1 + hf_dsa_has_kpool)'
                            ' * resid_b + idx_cache_b_tok)'),
                ),
                _op(
                    'dsa_indexer_score',
                    'attn',
                    ('DSA indexer scoring + top-{index_topk:.0f}'
                     ' (kpool={index_kpool:.0f}, {n_full_indexer:.0f} layers)'
                     ),
                    count='n_full_indexer',
                    block_key=k,
                    layer_kinds=_GLOBAL,
                    flops=idx_flops,
                    nbytes=idx_nbytes,
                    pipe=self.kernel_pipe,
                    kv_dependent=True,
                ),
            ])

        def eff_kv(kv_expr: str) -> str:
            return f'IF(index_topk > 0, MIN({kv_expr}, index_topk), {kv_expr})'

        ops.extend(
            _mixed_or_decode(
                self.phase,
                prefix='mla',
                category='attn',
                block_key=k,
                layer_kinds=_GLOBAL,
                count=n,
                prefill_label=(
                    'MLA absorbed prefill attention ({hf_q_heads:.0f} Q,'
                    ' latent={kv_lora_rank:.0f}, topk={index_topk:.0f})'),
                prefill_flops=(
                    f'2 * prefill_tokens * hf_q_heads * {eff_kv("kv")}'
                    ' * (2 * kv_lora_rank + qk_rope_head_dim)'),
                prefill_nbytes=(
                    'MIN(kv + prefill_tokens / 2, kv_init) * hf_mla_kv_tok_b'
                    ' + prefill_tokens * hf_q_heads'
                    ' * (2 * kv_lora_rank + qk_rope_head_dim) * resid_b'),
                prefill_pipe=self.kernel_pipe,
                mixed_decode_label=(
                    'MLA mixed decode attention ({decode_seqs:.0f} seqs)'),
                decode_label=(
                    'MLA absorbed decode attention ({hf_q_heads:.0f} Q,'
                    ' latent={kv_lora_rank:.0f}, topk={index_topk:.0f})'),
                decode_flops=lambda tok, kv:
                (f'2 * {tok} * hf_q_heads * {eff_kv(kv)}'
                 ' * (2 * kv_lora_rank + qk_rope_head_dim)'),
                decode_nbytes=lambda tok, kv:
                (f'{tok} * {eff_kv(kv)} * hf_mla_kv_tok_b'
                 f' + {tok} * hf_q_heads'
                 ' * (2 * kv_lora_rank + qk_rope_head_dim) * resid_b'),
                decode_pipe=self.kernel_pipe,
                kv_dependent=True,
            ))

        ops.extend([
            _op(
                'mla_v_unabsorb',
                'attn',
                'MLA absorbed V BMM ({hf_q_heads:.0f}h: {kv_lora_rank:.0f} ->'
                ' {v_head_dim:.0f})',
                count=n,
                block_key=k,
                layer_kinds=_GLOBAL,
                flops='2 * hf_tok * hf_q_heads * kv_lora_rank * v_head_dim',
                nbytes=('hf_q_heads * kv_lora_rank * v_head_dim * mla_kvb_b'
                        ' + hf_tok * hf_q_heads * (kv_lora_rank + v_head_dim)'
                        ' * resid_b'),
                pipe=self.kvb_pipe,
                transfers='3',
            ),
            _op(
                'mla_o_proj',
                'attn',
                'MLA O projection ({hf_mla_o_rows:.0f} -> {d_model:.0f})',
                count=n,
                block_key=k,
                layer_kinds=_GLOBAL,
                flops='2 * hf_tok * hf_mla_o_rows * d_model',
                nbytes=_gemm_bytes('hf_mla_o_rows', 'd_model', 'mla_w_b',
                                   'mla_act_b'),
                pipe=self.mla_pipe,
                transfers='3',
            ),
        ])

        if self.has_act_quant:
            ops.append(
                _eltwise(
                    'mla_act_quant',
                    'attn',
                    'MLA dynamic activation quantization',
                    count='IF(mla_act_b < resid_b, n_global, 0)',
                    block_key=k,
                    layer_kinds=_GLOBAL,
                    flops='hf_tok * (d_model + hf_q_b_in + hf_mla_o_rows) * 4',
                    nbytes=('hf_tok * ((d_model + hf_q_b_in + hf_mla_o_rows)'
                            ' * (resid_b + mla_act_b) + 12)'),
                ))

        ops.append(
            _comm(
                'attn_out_comm',
                'attn',
                'MLA output all-reduce (TP={attn_tp:.0f})',
                block_key=k,
                layer_kinds=_GLOBAL,
            ))
        return tuple(ops)


class MhcStreamBlock(SemanticBlock):
    """Manifold-Constrained Hyper-Connections (mHC) multi-stream residual."""

    key = 'mhc'
    stage = 'backbone'
    label = 'Hyper-Connections (mHC)'

    def memory_rows(self) -> tuple[tuple[str, str], ...]:
        return (('mem_mhc', 'mHC hyper-connection weights (FP32)'), )

    def op_specs(self) -> tuple[OpSpec, ...]:
        k = self.key
        return (
            _op(
                'mhc_pre_proj',
                'mhc',
                'mHC pre RMSNorm + mix proj ({hf_mhc_in:.0f} -> {hf_mhc_mix:.0f})',
                count='2 * n_layers',
                block_key=k,
                layer_kinds=_ALL,
                flops=('2 * hf_tok * hf_mhc_in * hf_mhc_mix'
                       ' + hf_tok * hf_mhc_in * 6'),
                nbytes=('hf_mhc_in * hf_mhc_mix * 4'
                        ' + hf_tok * (hf_mhc_in * resid_b + hf_mhc_mix * 4)'),
                pipe='tf_alu_fp32',
                transfers='3',
            ),
            _eltwise(
                'mhc_sinkhorn',
                'mhc',
                'mHC Sinkhorn-Knopp ({hc_sinkhorn_iters:.0f} iters,'
                ' {hc_mult:.0f}x{hc_mult:.0f}) + collapse',
                count='2 * n_layers',
                block_key=k,
                layer_kinds=_ALL,
                flops=('hf_tok * (hc_sinkhorn_iters * 6 * hc_mult * hc_mult'
                       ' + 2 * hc_mult * d_model)'),
                nbytes=('hf_tok * ((hc_mult + 1) * d_model * resid_b'
                        ' + (2 * hc_mult + hc_mult * hc_mult) * 8)'),
            ),
            _op(
                'mhc_post_mix',
                'mhc',
                'mHC post-mix BMM ([{hc_mult:.0f},{hc_mult:.0f}] x'
                ' [{hc_mult:.0f},{d_model:.0f}])',
                count='2 * n_layers',
                block_key=k,
                layer_kinds=_ALL,
                flops=('2 * hf_tok * hc_mult * hc_mult * d_model'
                       ' + 2 * hf_tok * hc_mult * d_model'),
                nbytes=('hf_tok * (2 * hc_mult * d_model + d_model) * resid_b'
                        ' + hf_tok * (hc_mult * hc_mult + hc_mult) * resid_b'),
                pipe='tf_matrix',
                transfers='3',
            ),
        )


class FfnBlock(SemanticBlock):
    """Composable Dense MLP / Shared Expert / Routed MoE feed-forward block."""

    key = 'ffn'
    stage = 'backbone'
    label = 'Feed-Forward / MoE'

    def __init__(
        self,
        *,
        mlp_pipe: str = 'tf_matrix',
        shared_pipe: str | None = None,
        moe_pipe: str | None = None,
        router_pipe: str = 'tf_matrix',
        has_dense: bool = True,
        has_moe: bool = False,
        has_shared: bool = False,
        parallel_dense_moe: bool = False,
        sandwich_norms: bool = False,
        fused_add_norm: bool = True,
        mlp_act_quant: bool = False,
        moe_act_quant: bool = False,
    ) -> None:
        self.mlp_pipe = mlp_pipe
        self.shared_pipe = shared_pipe or mlp_pipe
        self.moe_pipe = moe_pipe or mlp_pipe
        self.router_pipe = router_pipe
        self.has_dense = has_dense
        self.has_moe = has_moe
        self.has_shared = has_shared
        self.parallel_dense_moe = parallel_dense_moe
        self.sandwich_norms = sandwich_norms
        self.fused_add_norm = fused_add_norm
        self.mlp_act_quant = mlp_act_quant
        self.moe_act_quant = moe_act_quant

    def param_names(self) -> tuple[str, ...]:
        return (
            'n_dense_mlp',
            'n_moe_layers',
            'n_ffn_projs',
            'd_ff_dense',
            'd_ff_moe',
            'd_ff_shared',
            'mlp_w_b',
            'mlp_act_b',
            'shared_w_b',
            'shared_act_b',
            'moe_act_b',
        )

    def memory_rows(self) -> tuple[tuple[str, str], ...]:
        if self.has_moe and self.has_dense:
            lbl = 'Dense MLP + routed MoE weights'
        elif self.has_moe:
            lbl = 'MoE (+ shared) expert weights'
        else:
            lbl = 'Dense MLP weights'
        rows = [('mem_experts', lbl)]
        if self.has_moe:
            rows.append(('mem_router', 'MoE router weights'))
        return tuple(rows)

    def op_specs(self) -> tuple[OpSpec, ...]:
        k = self.key
        ops: list[OpSpec] = []

        if self.sandwich_norms:
            ops.append(
                _rmsnorm(
                    'mlp_norms',
                    'mlp',
                    'Dense MLP pre + post RMSNorms',
                    count='n_dense_mlp' if self.has_dense else 'n_layers',
                    block_key=k,
                    n_norms=2,
                    layer_kinds=_ALL,
                ))
        elif self.fused_add_norm:
            ops.append(
                _add_norm(
                    'mlp_in_norm',
                    'mlp',
                    'Post-attention RMSNorm (fused residual add)',
                    count='n_layers',
                    block_key=k,
                    layer_kinds=_ALL,
                ))
        else:
            ops.append(
                _rmsnorm(
                    'mlp_in_norm',
                    'mlp',
                    'Post-attention RMSNorm',
                    count='n_layers',
                    block_key=k,
                    layer_kinds=_ALL,
                ))

        if self.has_dense:
            ops.extend(
                _gated_ffn_ops(
                    'mlp',
                    'mlp',
                    'Dense MLP',
                    count='n_dense_mlp',
                    cols='hf_dense_cols',
                    w_b='mlp_w_b',
                    act_b='mlp_act_b',
                    pipe=self.mlp_pipe,
                    block_key=k,
                ))
            if not self.parallel_dense_moe:
                ops.append(
                    _comm(
                        'mlp_out_comm',
                        'mlp',
                        'Dense MLP output all-reduce (TP={attn_tp:.0f})',
                        block_key=k,
                        layer_kinds=_ALL,
                    ))

        if self.has_moe:
            if self.parallel_dense_moe and self.sandwich_norms:
                ops.append(
                    _rmsnorm(
                        'moe_norms',
                        'moe',
                        'MoE pre + post RMSNorms',
                        count='n_moe_layers',
                        block_key=k,
                        n_norms=2,
                        layer_kinds=_ALL,
                    ))
            if self.has_shared:
                ops.extend(
                    _gated_ffn_ops(
                        'shared',
                        'moe',
                        'Shared expert',
                        count='n_moe_layers',
                        cols='hf_shared_cols',
                        w_b='shared_w_b',
                        act_b='shared_act_b',
                        pipe=self.shared_pipe,
                        block_key=k,
                    ))

            route_tok = ('hf_tok'
                         if self.parallel_dense_moe else 'hf_ep_unique_tok')
            comm_in_lbl = ('MoE dispatch RaggedAllToAll (EP={ep:.0f})'
                           if self.parallel_dense_moe else
                           'MoE cross-DP EP AllGather (EP={ep:.0f})')
            comm_out_lbl = ('MoE combine RaggedAllToAll (EP={ep:.0f})'
                            if self.parallel_dense_moe else
                            'MoE cross-DP EP ReduceScatter (EP={ep:.0f})')
            ops.append(
                _op(
                    'moe_router',
                    'moe',
                    'MoE router GEMM ({d_model:.0f} -> {n_experts:.0f})',
                    count='n_moe_layers',
                    block_key=k,
                    layer_kinds=_ALL,
                    flops='2 * hf_tok * d_model * n_experts',
                    nbytes=_gemm_bytes('d_model', 'n_experts', 'router_w_b'),
                    pipe=self.router_pipe,
                    transfers='3',
                ))
            topk_op = _eltwise(
                'moe_router_topk',
                'moe',
                ('MoE softmax + top-{top_k:.0f} routing'
                 if self.parallel_dense_moe else
                 'MoE softmax/sigmoid + top-{top_k:.0f} routing'),
                count='n_moe_layers',
                block_key=k,
                layer_kinds=_ALL,
                flops=f'{route_tok} * n_experts * 8',
                nbytes=f'{route_tok} * (n_experts * 4 + top_k * 8)',
            )
            comm_in_op = _comm(
                'moe_comm_in',
                'moe',
                comm_in_lbl,
                block_key=k,
                layer_kinds=_ALL,
            )
            ops.extend((topk_op, comm_in_op) if self.parallel_dense_moe else (
                comm_in_op, topk_op))

            ops.extend([
                _eltwise(
                    'moe_permute',
                    'moe',
                    'MoE token permute/gather (local rows)',
                    count='n_moe_layers',
                    block_key=k,
                    layer_kinds=_ALL,
                    flops='0',
                    nbytes='hf_moe_rows_dev * d_model * (resid_b + moe_act_b)',
                ),
                _op(
                    'moe_gate_up',
                    'moe',
                    ('MoE gate+up GMM ({hf_exp_per_dev:.0f} exp/dev,'
                     ' {d_model:.0f} -> {hf_ffn_up_mult:.0f} x {hf_moe_cols:.0f})'
                     ),
                    count='n_moe_layers',
                    block_key=k,
                    layer_kinds=_ALL,
                    flops=('2 * hf_moe_rows_dev * d_model'
                           ' * hf_ffn_up_mult * hf_moe_cols'),
                    nbytes=
                    ('hf_exp_hit_dev * d_model * hf_ffn_up_mult * hf_moe_cols'
                     ' * exp_bytes_per_p'
                     ' + hf_moe_rows_dev * (d_model * moe_act_b'
                     ' + hf_moe_cols * resid_b)'),
                    pipe=self.moe_pipe,
                    transfers='3',
                ),
                _op(
                    'moe_down',
                    'moe',
                    ('MoE down GMM ({hf_exp_per_dev:.0f} exp/dev,'
                     ' {hf_moe_cols:.0f} -> {d_model:.0f})'),
                    count='n_moe_layers',
                    block_key=k,
                    layer_kinds=_ALL,
                    flops='2 * hf_moe_rows_dev * hf_moe_cols * d_model',
                    nbytes=('hf_exp_hit_dev * hf_moe_cols * d_model'
                            ' * exp_bytes_per_p'
                            ' + hf_moe_rows_dev * (hf_moe_cols * moe_act_b'
                            ' + d_model * resid_b)'),
                    pipe=self.moe_pipe,
                    transfers='3',
                ),
                _eltwise(
                    'moe_combine',
                    'moe',
                    'MoE unpermute + weighted top-{top_k:.0f} combine',
                    count='n_moe_layers',
                    block_key=k,
                    layer_kinds=_ALL,
                    flops='hf_moe_rows_dev * d_model * 2',
                    nbytes=('hf_moe_rows_dev * d_model * resid_b'
                            f' + {route_tok} * d_model * resid_b'),
                ),
                _comm(
                    'moe_comm_out',
                    'moe',
                    comm_out_lbl,
                    block_key=k,
                    layer_kinds=_ALL,
                ),
            ])
            if self.parallel_dense_moe:
                ops.append(
                    _comm(
                        'moe_tp_ag',
                        'moe',
                        'MoE post-EP AllGather across TP={attn_tp:.0f}',
                        block_key=k,
                        layer_kinds=_ALL,
                    ))
            else:
                ops.append(
                    _comm(
                        'moe_out_comm',
                        'moe',
                        'MoE (+ shared) output all-reduce (TP={attn_tp:.0f})',
                        block_key=k,
                        layer_kinds=_ALL,
                    ))
            if self.moe_act_quant:
                ops.append(
                    _eltwise(
                        'moe_act_quant',
                        'moe',
                        'MoE dynamic activation quantization (gate+up and down inputs)',
                        count='IF(moe_act_b < resid_b, n_moe_layers, 0)',
                        block_key=k,
                        layer_kinds=_ALL,
                        flops='hf_moe_rows_dev * (d_model + hf_moe_cols) * 4',
                        nbytes=('hf_moe_rows_dev * ((d_model + hf_moe_cols)'
                                ' * (resid_b + moe_act_b) + 8)'),
                    ))

        if self.parallel_dense_moe:
            ops.append(
                _comm(
                    'ffn_out_comm',
                    'mlp',
                    'FFN+MoE output all-reduce (TP={attn_tp:.0f})',
                    block_key=k,
                    layer_kinds=_ALL,
                ))
        if self.mlp_act_quant:
            if self.parallel_dense_moe:
                active_mlp_layers = 'n_dense_mlp'
                avg_cols = 'hf_dense_cols'
                q_lbl = 'Dense MLP dynamic activation quantization'
            else:
                active_mlp_layers = (
                    'n_dense_mlp + IF(d_ff_shared > 0, n_moe_layers, 0)')
                avg_cols = (
                    '(n_dense_mlp * hf_dense_cols'
                    f' + n_moe_layers * hf_shared_cols) / MAX({active_mlp_layers}, 1)'
                )
                q_lbl = 'Dynamic activation quantization (Dense/Shared MLP GEMMs)'
            ops.append(
                _eltwise(
                    'mlp_act_quant',
                    'mlp',
                    q_lbl,
                    count=f'IF(mlp_act_b < resid_b, {active_mlp_layers}, 0)',
                    block_key=k,
                    layer_kinds=_ALL,
                    flops=f'hf_tok * (d_model + {avg_cols}) * 4',
                    nbytes=(f'hf_tok * ((d_model + {avg_cols})'
                            ' * (resid_b + mlp_act_b) + 8)'),
                ))
        return tuple(ops)


class VocabParallelEmbedHeadBlock(SemanticBlock):
    """Vocab-parallel embedding (+ all-reduce), final norm, LM head, gather."""

    key = 'embed_head'
    stage = 'embed'
    label = 'Embed & head'

    def __init__(
        self,
        *,
        pipe: str = 'tf_matrix',
        has_act_quant: bool = False,
        fused_add_norm: bool = True,
    ) -> None:
        self.pipe = pipe
        self.has_act_quant = has_act_quant
        self.fused_add_norm = fused_add_norm

    def param_names(self) -> tuple[str, ...]:
        return ('embed_act_b', )

    def memory_rows(self) -> tuple[tuple[str, str], ...]:
        return (('mem_embed', 'Embedding + LM head (vocab-parallel)'), )

    def op_specs(self) -> tuple[OpSpec, ...]:
        k = self.key
        quant_ops: tuple[OpSpec, ...] = ()
        if self.has_act_quant:
            quant_ops = (_eltwise(
                'unembed_act_quant',
                'once',
                'Dynamic activation quantization (LM head)',
                count='IF(embed_act_b < resid_b, head_ops, 0)',
                block_key=k,
                flops='hf_head_tok * d_model * 4',
                nbytes='hf_head_tok * (d_model * (resid_b + embed_act_b) + 4)',
                segment='head',
            ), )
        final_norm = (_add_norm(
            'final_norm',
            'once',
            'Final RMSNorm (fused residual add)',
            count='head_ops',
            block_key=k,
            segment='head',
        ) if self.fused_add_norm else _rmsnorm(
            'final_norm',
            'once',
            'Final RMSNorm',
            count='head_ops',
            block_key=k,
            segment='head',
        ))
        return (
            _eltwise(
                'emb',
                'once',
                'Token embedding lookup (vocab-TP={vocab_tp:.0f})',
                count='1',
                block_key=k,
                flops='0',
                nbytes=
                ('hf_tok * d_model * (IF(embed_in_b > 0, embed_in_b, embed_b)'
                 ' + resid_b)'),
                segment='embed',
            ),
            _comm(
                'emb_comm',
                'once',
                'Embedding all-reduce (vocab-TP={vocab_tp:.0f})',
                block_key=k,
                segment='embed',
            ),
            final_norm,
            *quant_ops,
            _op(
                'unembed',
                'once',
                'LM head GEMM ({d_model:.0f} -> {vocab_text:.0f} / {vocab_tp:.0f})',
                count='head_ops',
                block_key=k,
                flops='2 * hf_head_tok * d_model * vocab_text / vocab_tp',
                nbytes=_gemm_bytes(
                    'd_model',
                    'vocab_text / vocab_tp',
                    'embed_b',
                    'embed_act_b',
                    tok='hf_head_tok',
                ),
                pipe=self.pipe,
                transfers='3',
                segment='head',
            ),
            _comm(
                'logits_comm',
                'once',
                'Logits all-gather (vocab-TP={vocab_tp:.0f})',
                block_key=k,
                segment='head',
            ),
        )


class GreedySamplingBlock(SemanticBlock):
    """Greedy decoding: argmax over gathered full-vocabulary logits."""

    key = 'sampling'
    stage = 'sampling'
    label = 'Sampling'

    def op_specs(self) -> tuple[OpSpec, ...]:
        return (_eltwise(
            'sample_argmax',
            'samp',
            'Greedy argmax over vocabulary ({vocab_text:.0f})',
            count='head_ops',
            block_key=self.key,
            flops='hf_head_tok * vocab_text',
            nbytes='hf_head_tok * vocab_text * resid_b',
            segment='head',
        ), )


def mount_blocks(
    *,
    local_mixer: str | None = None,
    global_mixer: str | None = 'full_attn',
    has_dsa: bool = False,
    has_out_gate: bool = False,
    has_mhc: bool = False,
    has_dense: bool = True,
    has_moe: bool = False,
    has_shared: bool = False,
    parallel_dense_moe: bool = False,
    sandwich_norms: bool = False,
    fused_add_norm: bool = True,
    pipes: Mapping[str, str] | None = None,
    act_quant: Mapping[str, bool] | None = None,
    phase: program.PhaseKind = 'decode',
) -> tuple[SemanticBlock, ...]:
    """Composes only the `SemanticBlock`s active in the model architecture."""
    p = dict(pipes or {})
    q = dict(act_quant or {})
    gemm = p.get('gemm', 'tf_matrix')
    blocks: list[SemanticBlock] = []
    owns_mem_attn = True

    if local_mixer == 'swa':
        blocks.append(
            GqaAttentionBlock(
                is_local=True,
                pipe=p.get('attn', gemm),
                kernel_pipe=p.get('attn_kernel', 'tf_matrix'),
                has_act_quant=q.get('attn', False),
                sandwich_norms=sandwich_norms,
                owns_mem_attn=owns_mem_attn,
                phase=phase,
            ))
        owns_mem_attn = False
    elif local_mixer == 'kda':
        blocks.append(
            KdaAttentionBlock(
                pipe=p.get('kda', 'tf_matrix'),
                kernel_pipe=p.get('attn_kernel', 'tf_matrix'),
                phase=phase,
            ))

    if global_mixer == 'mla':
        blocks.append(
            MlaAttentionBlock(
                mla_pipe=p.get('mla', gemm),
                kvb_pipe=p.get('kvb', 'tf_matrix'),
                dsa_wq_pipe=p.get('dsa_wq', gemm),
                dsa_wk_pipe=p.get('dsa_wk', 'tf_matrix'),
                kernel_pipe=p.get('attn_kernel', 'tf_matrix'),
                has_dsa=has_dsa,
                has_act_quant=q.get('mla', False),
                owns_mem_attn=owns_mem_attn,
                phase=phase,
            ))
        owns_mem_attn = False
    elif global_mixer == 'full_attn':
        blocks.append(
            GqaAttentionBlock(
                is_local=False,
                pipe=p.get('attn', gemm),
                kernel_pipe=p.get('attn_kernel', 'tf_matrix'),
                has_out_gate=has_out_gate,
                has_act_quant=q.get('attn', False),
                sandwich_norms=sandwich_norms,
                owns_mem_attn=owns_mem_attn,
                phase=phase,
            ))
        owns_mem_attn = False

    if local_mixer == 'gdn':
        blocks.append(
            GatedDeltaNetBlock(
                pipe=p.get('gdn', gemm),
                ba_pipe=p.get('gdn_ba', gemm),
                out_pipe=p.get('gdn_out', gemm),
                kernel_pipe=p.get('gdn_kernel', 'tf_matrix'),
                has_act_quant=q.get('gdn', False),
                phase=phase,
            ))

    if has_mhc:
        blocks.append(MhcStreamBlock())

    mlp_pipe = p.get('mlp', gemm)
    blocks.append(
        FfnBlock(
            mlp_pipe=mlp_pipe,
            shared_pipe=p.get('shared', mlp_pipe),
            moe_pipe=p.get('moe', gemm),
            router_pipe=p.get('router', 'tf_matrix'),
            has_dense=has_dense,
            has_moe=has_moe,
            has_shared=has_shared,
            parallel_dense_moe=parallel_dense_moe,
            sandwich_norms=sandwich_norms,
            fused_add_norm=fused_add_norm,
            mlp_act_quant=q.get('mlp', False),
            moe_act_quant=q.get('moe', False),
        ))
    blocks.append(
        VocabParallelEmbedHeadBlock(
            pipe=p.get('embed', gemm),
            has_act_quant=q.get('embed', False),
            fused_add_norm=fused_add_norm and not sandwich_norms,
        ))
    blocks.append(GreedySamplingBlock())
    return tuple(blocks)


def _tp_all_reduce(key: str, row: str, count: str, edge: str,
                   tp: int) -> collective_cost.CollectiveSpec:
    """Constructs a TP row-parallel output AllReduce spec."""
    return collective_cost.CollectiveSpec(
        key=key,
        row=row,
        kind='AllReduce',
        phase='backbone',
        edge=edge,
        rule=
        'TP row-parallel output all-reduce into replicated residual stream',
        axes=('tp', ),
        group_size=tp,
        count=f'IF(attn_tp > 1, {count}, 0)',
        payload='hf_tok * d_model * coll_b',
        payload_desc='[tokens x d_model] partial sums',
        basis='sharding',
        group_expr='attn_tp',
    )


def collectives(
    tp: int,
    ep: int,
    vocab_tp: int,
    *,
    local_mixer: str | None = None,
    has_global: bool = True,
    has_dense: bool = True,
    has_moe: bool = False,
    parallel_dense_moe: bool = False,
) -> tuple[collective_cost.CollectiveSpec, ...]:
    """Builds the collective specs for active blocks under `(TP x DP x EP)`."""
    ep_dp = max(1, ep // max(tp, 1))
    colls: list[collective_cost.CollectiveSpec] = []

    if local_mixer == 'swa':
        colls.append(
            _tp_all_reduce(
                'swa_out_allreduce',
                'swa_out_comm',
                'n_local',
                'SWA O projection -> residual',
                tp,
            ))
    elif local_mixer == 'gdn':
        colls.append(
            _tp_all_reduce(
                'gdn_out_allreduce',
                'gdn_out_comm',
                'n_local',
                'Gated DeltaNet out_proj -> residual',
                tp,
            ))
    elif local_mixer == 'kda':
        colls.append(
            _tp_all_reduce(
                'kda_out_allreduce',
                'kda_out_comm',
                'n_local',
                'KDA O projection -> residual',
                tp,
            ))

    if has_global:
        colls.append(
            _tp_all_reduce(
                'attn_out_allreduce',
                'attn_out_comm',
                'n_global',
                'Global attention O projection -> residual',
                tp,
            ))

    if parallel_dense_moe:
        colls.append(
            _tp_all_reduce(
                'ffn_out_allreduce',
                'ffn_out_comm',
                'n_layers',
                'Parallel dense MLP (+ intra-replica MoE) -> residual',
                tp,
            ))
        if has_moe:
            colls.extend([
                collective_cost.CollectiveSpec(
                    key='moe_ep_dispatch',
                    row='moe_comm_in',
                    kind='RaggedAllToAll',
                    phase='backbone',
                    edge='cross-DP EP token dispatch',
                    rule=
                    ('When ep > attn_tp, each rank dispatches its DP share of'
                     ' tokens to peer expert owners across ep'),
                    axes=('ep', ),
                    group_size=ep,
                    count=
                    'IF(n_experts > 0, IF(ep > attn_tp, n_moe_layers, 0), 0)',
                    payload=('(hf_tok / attn_tp) * MIN(top_k, ep) * d_model'
                             ' * dispatch_b'),
                    payload_desc='cross-DP routed token dispatch buffer',
                    basis='sharding',
                    group_expr='ep',
                ),
                collective_cost.CollectiveSpec(
                    key='moe_ep_combine',
                    row='moe_comm_out',
                    kind='RaggedAllToAll',
                    phase='backbone',
                    edge='cross-DP EP token combine',
                    rule='Return routed expert outputs to originating DP ranks',
                    axes=('ep', ),
                    group_size=ep,
                    count=
                    'IF(n_experts > 0, IF(ep > attn_tp, n_moe_layers, 0), 0)',
                    payload=('(hf_tok / attn_tp) * MIN(top_k, ep) * d_model'
                             ' * coll_b'),
                    payload_desc='cross-DP routed token combine buffer',
                    basis='sharding',
                    group_expr='ep',
                ),
                collective_cost.CollectiveSpec(
                    key='moe_post_ep_allgather',
                    row='moe_tp_ag',
                    kind='AllGather',
                    phase='backbone',
                    edge=(
                        're-replicate MoE outputs across attn_tp after cross-DP'
                        ' EP'),
                    rule=
                    'Gather DP-rank-local MoE outputs back to replicated resid',
                    axes=('tp', ),
                    group_size=tp,
                    count=(
                        'IF(n_experts > 0,'
                        ' IF(ep > attn_tp, IF(attn_tp > 1, n_moe_layers, 0), 0)'
                        ', 0)'),
                    payload='hf_tok * d_model * coll_b',
                    payload_desc='[tokens x d_model] MoE output gather',
                    basis='sharding',
                    group_expr='attn_tp',
                ),
            ])
    else:
        if has_dense:
            colls.append(
                _tp_all_reduce(
                    'mlp_out_allreduce',
                    'mlp_out_comm',
                    'n_dense_mlp',
                    'Dense MLP down -> residual',
                    tp,
                ))
        if has_moe:
            colls.extend([
                _tp_all_reduce(
                    'moe_out_allreduce',
                    'moe_out_comm',
                    'n_moe_layers',
                    'MoE (+ shared expert) output all-reduce across TP -> residual',
                    tp,
                ),
                collective_cost.CollectiveSpec(
                    key='moe_hidden_allgather',
                    row='moe_comm_in',
                    kind='AllGather',
                    phase='backbone',
                    edge='cross-DP EP hidden AllGather',
                    rule='Gather tokens across DP replicas in the EP group',
                    axes=('ep', ),
                    group_size=ep_dp,
                    count=(
                        'IF(n_moe_layers > 0, IF(ep > attn_tp, n_moe_layers, 0)'
                        ', 0)'),
                    payload='hf_ep_unique_tok * d_model * coll_b',
                    payload_desc='[ep_unique_tok x d_model] AllGather',
                    basis='sharding',
                    group_expr='hf_ep_dp',
                ),
                collective_cost.CollectiveSpec(
                    key='moe_router_allgather',
                    row='moe_comm_in',
                    kind='AllGather',
                    phase='backbone',
                    edge='cross-DP EP router logits AllGather',
                    rule=('Gather FP32 router logits across DP replicas in EP'
                          ' group'),
                    axes=('ep', ),
                    group_size=ep_dp,
                    count=(
                        'IF(n_moe_layers > 0, IF(ep > attn_tp, n_moe_layers, 0)'
                        ', 0)'),
                    payload='hf_ep_unique_tok * n_experts * 4',
                    payload_desc=(
                        '[ep_unique_tok x n_experts] FP32 router logits'),
                    basis='sharding',
                    group_expr='hf_ep_dp',
                ),
                collective_cost.CollectiveSpec(
                    key='moe_output_reducescatter',
                    row='moe_comm_out',
                    kind='ReduceScatter',
                    phase='backbone',
                    edge='cross-DP EP output ReduceScatter',
                    rule='Reduce-scatter routed MoE outputs back to DP ranks',
                    axes=('ep', ),
                    group_size=ep_dp,
                    count=(
                        'IF(n_moe_layers > 0, IF(ep > attn_tp, n_moe_layers, 0)'
                        ', 0)'),
                    payload='hf_ep_unique_tok * d_model * coll_b',
                    payload_desc=(
                        '[ep_unique_tok x d_model] -> [tok x d_model]'
                        ' ReduceScatter'),
                    basis='sharding',
                    group_expr='hf_ep_dp',
                ),
            ])

    colls.extend([
        collective_cost.CollectiveSpec(
            key='emb_allreduce',
            row='emb_comm',
            kind='AllReduce',
            phase='once_per_step',
            edge='vocab-parallel embedding lookup -> residual',
            rule='Sum vocab-parallel embedding shards',
            axes=('tp', ),
            group_size=vocab_tp,
            count='IF(vocab_tp > 1, 1, 0)',
            payload='hf_tok * d_model * coll_b',
            payload_desc='[tokens x d_model]',
            basis='sharding',
            group_expr='vocab_tp',
        ),
        collective_cost.CollectiveSpec(
            key='logits_allgather',
            row='logits_comm',
            kind='AllGather',
            phase='once_per_step',
            edge='vocab-parallel LM head -> full logits',
            rule='Gather vocab shards of logits',
            axes=('tp', ),
            group_size=vocab_tp,
            count='IF(vocab_tp > 1, head_ops, 0)',
            payload='hf_head_tok * vocab_text * coll_b',
            payload_desc='[head_seqs x vocab]',
            basis='sharding',
            group_expr='vocab_tp',
        ),
    ])
    return tuple(colls)

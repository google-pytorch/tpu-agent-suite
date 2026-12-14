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
"""Multi-Head Latent Attention (MLA) component supporting prefill, decode, and training."""

from __future__ import annotations

from core.types import (CommTerm, ComponentContext, ComponentOutput,
                        ComputeTerm, MemoryTerm, OpDescriptor, TensorRef,
                        chain_comm_ops, make_comm_ops_from_terms,
                        make_fused_op, make_mxu_op, make_vpu_op)

COMPONENT_ID = "attention/mla"
DEFAULT_CATEGORY = "Attention"


def _mla_cp_collectives(ctx: ComponentContext) -> list[CommTerm]:
    """Builds DCP and PCP collectives specific to MLA's compressed latent KV cache."""
    tok_sym = ctx.active_tok_sym()
    tok_expr = ctx.active_tok_expr()
    dcp = float(ctx.sym("DCP", 1.0))
    pcp = float(ctx.sym("PCP", 1.0)) if ctx.regime == "prefill" else 1.0
    ring_pcp = pcp > 1.0 and ctx.conventions.pcp_kv_strategy == "ring"

    cp_comms: list[CommTerm] = []
    dcp_pipe = str(ctx.param("dcp_comm_pipe", "BW_ICI"))
    pcp_pipe = str(ctx.param("pcp_comm_pipe", "BW_ICI"))
    if dcp > 1.0:
        cp_comms.extend([
            CommTerm(
                name="MLA DCP Query Head AllGather",
                collective_type="AllGather",
                axis="DCP",
                volume_formula=(
                    f"(B / Attn_DP) * {tok_expr} * (H_q / TP * DCP) *"
                    " (D_c + D_rope) * bytes_attn_qk"),
                pipe=dcp_pipe,
                comm_group="cp",
                dtype=ctx.act_dtype,
            ),
            CommTerm(
                name="MLA DCP LSE AllGather",
                collective_type="AllGather",
                axis="DCP",
                volume_formula=(
                    f"(B / Attn_DP) * {tok_expr} * (H_q / TP * DCP) *"
                    " DCP * 4"),
                pipe=dcp_pipe,
                comm_group="cp",
                dtype="fp32",
            ),
            CommTerm(
                name="MLA DCP Partial Output ReduceScatter",
                collective_type="ReduceScatter",
                axis="DCP",
                volume_formula=(
                    f"(B / Attn_DP) * {tok_expr} * (H_q / TP * DCP) *"
                    " D_c * 4"),
                pipe=dcp_pipe,
                comm_group="cp",
                dtype="fp32",
            ),
        ])
    if pcp > 1.0:
        sparse_g = (ctx.has_sparse_mla and
                    ctx.conventions.sparse_attention_strategy == "gathered")
        s_ring = (f"min(S, {tok_sym} * K_idx)" if sparse_g else "S")
        if ring_pcp:
            cp_comms.append(
                CommTerm(
                    name="MLA PCP KV Ring",
                    collective_type="AllGather",
                    axis="PCP",
                    volume_formula=(
                        f"(B / Attn_DP) * {s_ring} * (D_c + D_rope) * bytes_kv"
                    ),
                    pipe=pcp_pipe,
                    comm_group="cp",
                    dtype=ctx.kv_dtype,
                ))
        else:
            cp_comms.append(
                CommTerm(
                    name="MLA PCP KV AllGather",
                    collective_type="AllGather",
                    axis="PCP",
                    volume_formula=(
                        f"(B / Attn_DP) * {tok_sym} * (D_c + D_rope) * bytes_kv"
                    ),
                    pipe=pcp_pipe,
                    comm_group="cp",
                    dtype=ctx.kv_dtype,
                ))
    return cp_comms


def compute_prefill(ctx: ComponentContext) -> ComponentOutput:
    """Prefill: Supports S_q != S_kv chunked prefill, sparse K_idx, PCP, and DCP."""
    tok_sym = ctx.active_tok_sym()
    tok_expr = ctx.active_tok_expr()
    kv_res_div = ctx.cp_kv_res_div()
    cp_comms = _mla_cp_collectives(ctx)
    kv_pref = float(ctx.sym("kv_prefix", 0.0))
    sparse_gathered = (ctx.has_sparse_mla and
                       ctx.conventions.sparse_attention_strategy == "gathered")

    # Standard unchunked prefill preserves exact legacy formula string
    is_standard_unchunked = (tok_sym == "S" and kv_pref == 0.0
                             and not sparse_gathered
                             and float(ctx.sym("PCP", 1.0)) <= 1.0)
    if is_standard_unchunked:
        causal_mult = "0.5 * " if ctx.conventions.causal_attention else ""
        s_attn_expr = "S"
        c_dim_av = "S"
    else:
        causal_mult = ""
        if ctx.conventions.causal_attention:
            base_attn = ("(kv_prefix + 0.5 * S_q)" if
                         (kv_pref > 0.0 or tok_sym == "S_q") else "(0.5 * S)")
        else:
            base_attn = "S"
        s_attn_expr = (f"min({base_attn}, K_idx)"
                       if sparse_gathered else base_attn)
        c_dim_av = (f"{s_attn_expr} / DCP"
                    if float(ctx.sym("DCP", 1.0)) > 1.0 else s_attn_expr)

    has_q_lora = float(ctx.sym("D_cq", 0.0)) > 0.0
    if has_q_lora:
        param_elems = (
            "(D * (D_cq + D_c + D_rope) + (D_cq * H_q * (D_nope + D_rope) +"
            " D_c * H_q * (D_nope + D_v) + H_q * D_v * D) / TP)")
        down_proj_term = ComputeTerm(
            name="MLA Q & KV Down-Projections (W_DQ, W_DKV, W_KR)",
            formula=(
                f"2 * (B / Attn_DP) * {tok_expr} * D * (D_cq + D_c + D_rope)"),
            pipe=ctx.proj_compute_pipe,
            op_kind="matmul",
            contraction_dim_formula="D",
        )
        up_proj_terms = [
            ComputeTerm(
                name="MLA Q & KV Up-Projections (W_UQ, W_QR, W_UK, W_UV)",
                formula=(
                    f"2 * (B / Attn_DP) * {tok_expr} * (D_cq * H_q * (D_nope +"
                    " D_rope) + D_c * H_q * (D_nope + D_v)) / TP"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="D_c",
            ),
        ]
    else:
        param_elems = (
            "(D * (D_c + D_rope) + (D * H_q * (D_nope + D_rope) + D_c * H_q *"
            " (D_nope + D_v) + H_q * D_v * D) / TP)")
        down_proj_term = ComputeTerm(
            name="MLA KV Down-Projections (W_DKV, W_KR)",
            formula=f"2 * (B / Attn_DP) * {tok_expr} * D * (D_c + D_rope)",
            pipe=ctx.proj_compute_pipe,
            op_kind="matmul",
            contraction_dim_formula="D",
        )
        up_proj_terms = [
            ComputeTerm(
                name="MLA Query Projection (W_Q)",
                formula=(
                    f"2 * (B / Attn_DP) * {tok_expr} * D * H_q * (D_nope +"
                    " D_rope) / TP"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="D",
            ),
            ComputeTerm(
                name="MLA KV Up-Projections (W_UK, W_UV)",
                formula=(
                    f"2 * (B / Attn_DP) * {tok_expr} * D_c * H_q * (D_nope +"
                    " D_v) / TP"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="D_c",
            ),
        ]

    mem_terms = [
        MemoryTerm(
            name="MLA Projection Weights Read",
            formula=f"{param_elems} * bytes_weight_read",
            dtype=ctx.weight_read_dtype,
            tensor_class="weight",
            op_kind="matmul",
        ),
        *ctx.kv_write_memory_terms(
            "MLA Compressed Latent KV Cache Write (c_kv, k_r)",
            f"(B / Attn_DP) * {tok_expr} * (D_c + D_rope)",
        ),
    ]
    if kv_pref > 0.0 or (not ctx.conventions.causal_attention
                         and tok_sym == "S_q"):
        pref_src = "kv_prefix" if kv_pref > 0.0 else "S"
        pref_read = (f"min({pref_src}, {tok_sym} * K_idx)"
                     if sparse_gathered else pref_src)
        mem_terms.append(
            MemoryTerm(
                name="MLA Cached Prefix KV Read (c_kv, k_r)",
                formula=(
                    f"(B / Attn_DP) * {pref_read} * (D_c + D_rope) * bytes_kv"
                    f"{kv_res_div}"),
                dtype=ctx.kv_dtype,
                tensor_class="kv_cache",
                op_kind="attention",
            ))

    mem_terms.append(
        MemoryTerm(
            name="MLA Per-Kernel Intermediate Activations Read/Write",
            formula=
            (f"2 * (B / Attn_DP) * {tok_expr} * (D + D_cq + D_c + H_q * (D_nope +"
             " D_rope + D_v) / TP) * bytes_act"),
            dtype=ctx.act_dtype,
            tensor_class="activation",
            op_kind="matmul",
        ))

    comm_terms = list(cp_comms)
    comm_terms.extend(
        ctx.tp_collectives("MLA Output", f"(B / Attn_DP) * {tok_expr} * D"))

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Multi-Head Latent Attention (Prefill)",
        category=DEFAULT_CATEGORY,
        regime="prefill",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            down_proj_term,
            *up_proj_terms,
            ComputeTerm(
                name="MLA FlashAttention Score Matmul (Q @ K^T)",
                formula=
                (f"{causal_mult}2 * (B / Attn_DP) * {tok_expr} * {s_attn_expr} * H_q * (D_nope +"
                 " D_rope) / TP"),
                pipe=ctx.attn_compute_pipe,
                op_kind="attention",
                contraction_dim_formula="D_nope + D_rope",
            ),
            ComputeTerm(
                name="MLA FlashAttention Value Matmul (A @ V)",
                formula=
                (f"{causal_mult}2 * (B / Attn_DP) * {tok_expr} * {s_attn_expr} * H_q * D_v / TP"
                 ),
                pipe=ctx.av_compute_pipe,
                op_kind="attention",
                contraction_dim_formula=c_dim_av,
            ),
            ComputeTerm(
                name="MLA Output Projection (W_O)",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * H_q * D_v * D / TP",
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="H_q * D_v / TP",
            ),
        ],
        memory_terms=mem_terms,
        comm_terms=comm_terms,
        weight_bytes_formula=f"{param_elems} * bytes_weight / FSDP",
        kv_cache_bytes_formula=(
            f"(B / Attn_DP) * S * (D_c + D_rope) * bytes_kv{kv_res_div}"),
    )
    if ctx.conventions.activation_hbm_granularity == "per_gemm_launch":
        out.memory_terms.append(
            MemoryTerm(
                name="Unfused Per-GEMM Launch Activation Round-Trips",
                formula=
                (f"2 * (B / Attn_DP) * {tok_expr} * (D + H_q * D_v / TP) * bytes_act"
                 ),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ))
    if (ctx.conventions.kv_page_block_tokens is not None
            and int(ctx.conventions.kv_page_block_tokens) > 0):
        blk = int(ctx.conventions.kv_page_block_tokens)
        # ASSUMPTION: 4-byte (int32) block-table entry per KV page block in QK+AV.
        out.memory_terms.append(
            MemoryTerm(
                name="Paged KV Block-Table Metadata Read",
                formula=f"2 * ceil(S / {blk}) * 4",
                dtype="fp32",
                tensor_class="kv_cache",
                op_kind="attention",
                note="4-byte (int32) block-table index entry per KV page block",
            ))
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_mla_op_descriptors(
        ctx, evaluated, "prefill")
    return evaluated


def compute_decode(ctx: ComponentContext) -> ComponentOutput:
    """Decode (S_q = 1): Honors mla_weight_absorption, sparse K_idx, DCP, and attention_av_dtype."""
    tok_expr = ctx.active_tok_expr()
    kv_res_div = ctx.cp_kv_res_div()
    cp_comms = _mla_cp_collectives(ctx)
    dcp_div = " / DCP" if float(ctx.sym("DCP", 1.0)) > 1.0 else ""
    sparse_gathered = (ctx.has_sparse_mla and
                       ctx.conventions.sparse_attention_strategy == "gathered")
    s_scan = "min(S, K_idx)" if sparse_gathered else "S"
    s_fetch = "min(S, S_q * K_idx)" if sparse_gathered else "S"
    c_dim_av = f"({s_scan}){dcp_div}" if dcp_div else s_scan

    has_q_lora = float(ctx.sym("D_cq", 0.0)) > 0.0
    if has_q_lora:
        param_elems = (
            "(D * (D_cq + D_c + D_rope) + (D_cq * H_q * (D_nope + D_rope) +"
            " D_c * H_q * (D_nope + D_v) + H_q * D_v * D) / TP)")
        decode_down_term = ComputeTerm(
            name="MLA Q & KV Down-Projections (W_DQ, W_DKV, W_KR)",
            formula=(
                f"2 * (B / Attn_DP) * {tok_expr} * D * (D_cq + D_c + D_rope)"),
            pipe=ctx.proj_compute_pipe,
            op_kind="matmul",
            contraction_dim_formula="D",
        )
        decode_q_term = ComputeTerm(
            name="MLA Q Up-Projection (W_UQ, W_QR)",
            formula=(f"2 * (B / Attn_DP) * {tok_expr} * D_cq * H_q * (D_nope +"
                     " D_rope) / TP"),
            pipe=ctx.proj_compute_pipe,
            op_kind="matmul",
            contraction_dim_formula="D_cq",
        )
    else:
        param_elems = (
            "(D * (D_c + D_rope) + (D * H_q * (D_nope + D_rope) + D_c * H_q *"
            " (D_nope + D_v) + H_q * D_v * D) / TP)")
        decode_down_term = ComputeTerm(
            name="MLA KV Down-Projections (W_DKV, W_KR)",
            formula=f"2 * (B / Attn_DP) * {tok_expr} * D * (D_c + D_rope)",
            pipe=ctx.proj_compute_pipe,
            op_kind="matmul",
            contraction_dim_formula="D",
        )
        decode_q_term = ComputeTerm(
            name="MLA Query Projection (W_Q)",
            formula=(
                f"2 * (B / Attn_DP) * {tok_expr} * D * H_q * (D_nope + D_rope)"
                " / TP"),
            pipe=ctx.proj_compute_pipe,
            op_kind="matmul",
            contraction_dim_formula="D",
        )

    if ctx.conventions.mla_weight_absorption:
        compute_terms = [
            decode_down_term,
            decode_q_term,
            ComputeTerm(
                name="MLA Weight Absorption (Q_nope @ W_UK^T)",
                formula=(
                    f"2 * (B / Attn_DP) * {tok_expr} * H_q * D_c * D_nope / TP"
                ),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="D_nope",
            ),
            ComputeTerm(
                name="MLA Weight Absorption (Context_c @ W_UV)",
                formula=(
                    f"2 * (B / Attn_DP) * {tok_expr} * H_q * D_c * D_v / TP"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="D_c",
            ),
            ComputeTerm(
                name="MLA Absorbed Latent Score Matmul (Q_absorbed @ C_KV^T)",
                formula=
                (f"2 * (B / Attn_DP) * {tok_expr} * {s_scan} * H_q * D_c / TP"
                 ),
                pipe=ctx.attn_compute_pipe,
                op_kind="attention",
                contraction_dim_formula="D_c",
            ),
            ComputeTerm(
                name="MLA Decoupled RoPE Score Matmul (Q_rope @ K_rope^T)",
                formula=
                (f"2 * (B / Attn_DP) * {tok_expr} * {s_scan} * H_q * D_rope / TP"
                 ),
                pipe=ctx.attn_compute_pipe,
                op_kind="attention",
                contraction_dim_formula="D_rope",
            ),
            ComputeTerm(
                name="MLA Absorbed Latent Value Matmul (A @ C_KV)",
                formula=
                (f"2 * (B / Attn_DP) * {tok_expr} * {s_scan} * H_q * D_c / TP"
                 ),
                pipe=ctx.av_compute_pipe,
                op_kind="attention",
                contraction_dim_formula=c_dim_av,
            ),
            ComputeTerm(
                name="MLA Output Projection (W_O)",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * H_q * D_v * D / TP",
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="H_q * D_v / TP",
            ),
        ]
    else:
        compute_terms = [
            ComputeTerm(
                name="MLA Unabsorbed Projections",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * {param_elems}",
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
            ComputeTerm(
                name="MLA Unabsorbed Score & Value Matmuls",
                formula=
                (f"2 * (B / Attn_DP) * {tok_expr} * {s_scan} * H_q * (D_nope + D_rope + D_v) /"
                 " TP"),
                pipe=ctx.attn_compute_pipe,
                op_kind="attention",
            ),
        ]

    if (not sparse_gathered and not kv_res_div
            and ctx.kv_write_dtype == ctx.kv_dtype and tok_expr == "S_q"):
        kv_mem_formula = "(B / Attn_DP) * (S + S_q) * (D_c + D_rope) * bytes_kv"
    else:
        kv_write_sym = ("bytes_kv_write"
                        if ctx.kv_write_dtype != ctx.kv_dtype else "bytes_kv")
        kv_mem_formula = (
            f"(B / Attn_DP) * (({s_fetch}{kv_res_div}) * bytes_kv +"
            f" {tok_expr} * {kv_write_sym}) * (D_c + D_rope)")

    comm_terms = list(cp_comms)
    comm_terms.extend(
        ctx.tp_collectives("MLA Output", f"(B / Attn_DP) * {tok_expr} * D"))

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Multi-Head Latent Attention (Decode)",
        category=DEFAULT_CATEGORY,
        regime="decode",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=compute_terms,
        memory_terms=[
            MemoryTerm(
                name="MLA Projection & Absorption Weights Read",
                formula=f"{param_elems} * bytes_weight_read",
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="MLA Compressed Latent KV Cache Read & Update",
                formula=kv_mem_formula,
                dtype=ctx.kv_dtype,
                tensor_class="kv_cache",
                op_kind="attention",
            ),
            MemoryTerm(
                name="MLA Per-Kernel Intermediate Activations Read/Write",
                formula=
                (f"2 * (B / Attn_DP) * {tok_expr} * (D + D_cq + H_q * (D_c + D_v) /"
                 " TP) * bytes_act"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ),
        ],
        comm_terms=comm_terms,
        weight_bytes_formula=f"{param_elems} * bytes_weight / FSDP",
        kv_cache_bytes_formula=(
            f"(B / Attn_DP) * S * (D_c + D_rope) * bytes_kv{kv_res_div}"),
    )
    if ctx.conventions.activation_hbm_granularity == "per_gemm_launch":
        out.memory_terms.append(
            MemoryTerm(
                name="Unfused Per-GEMM Launch Activation Round-Trips",
                formula=
                (f"2 * (B / Attn_DP) * {tok_expr} * (D + H_q * D_v / TP) * bytes_act"
                 ),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ))
    if (ctx.conventions.kv_page_block_tokens is not None
            and int(ctx.conventions.kv_page_block_tokens) > 0):
        blk = int(ctx.conventions.kv_page_block_tokens)
        # ASSUMPTION: 4-byte (int32) block-table entry per KV page block in QK+AV.
        out.memory_terms.append(
            MemoryTerm(
                name="Paged KV Block-Table Metadata Read",
                formula=f"2 * ceil({s_fetch} / {blk}) * 4",
                dtype="fp32",
                tensor_class="kv_cache",
                op_kind="attention",
                note="4-byte (int32) block-table index entry per KV page block",
            ))
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_mla_op_descriptors(
        ctx, evaluated, "decode")
    return evaluated


def _build_mla_op_descriptors(
    ctx: ComponentContext,
    evaluated: ComponentOutput,
    regime: str,
) -> list[OpDescriptor]:
    """Builds structured per-layer MLA OpDescriptors with fused FlashAttention sub-ops."""
    b_loc = float(ctx.sym("B", 1.0)) / max(float(ctx.sym("Attn_DP", 1.0)), 1.0)
    pcp = max(float(ctx.sym("PCP", 1.0)), 1.0)
    dcp = max(float(ctx.sym("DCP", 1.0)), 1.0)
    tp = max(float(ctx.sym("TP", 1.0)), 1.0)
    s_total = float(ctx.sym("S", 1.0))
    s_q = float(ctx.sym("S_q", s_total if regime == "prefill" else 1.0))
    kv_p = float(ctx.sym("kv_prefix", 0.0)) if regime == "prefill" else 0.0
    t_loc = b_loc * (s_q / pcp)

    d_dim = float(ctx.sym("D", 4096.0))
    d_cq = float(ctx.sym("D_cq", 0.0))
    d_c = float(ctx.sym("D_c", 512.0))
    d_nope = float(ctx.sym("D_nope", 128.0))
    d_rope = float(ctx.sym("D_rope", 64.0))
    d_v = float(ctx.sym("D_v", 128.0))
    h_q = float(ctx.sym("H_q", 32.0))
    h_loc = (h_q / tp) * (dcp if dcp > 1.0 else 1.0)
    k_idx = float(ctx.sym("K_idx", 2048.0))

    b_act = float(ctx.sym("bytes_act", 2.0))
    b_w_read = float(ctx.sym("bytes_weight_read", 2.0))
    b_w_res = float(ctx.sym("bytes_weight", 2.0)) / max(
        float(ctx.sym("FSDP", 1.0)), 1.0)
    b_kv = float(ctx.sym("bytes_kv", 2.0))
    b_kv_w = float(ctx.sym("bytes_kv_write", b_kv))

    sparse_gathered = (ctx.has_sparse_mla and
                       ctx.conventions.sparse_attention_strategy == "gathered")
    if regime == "prefill":
        s_mid = (kv_p +
                 0.5 * s_q) if ctx.conventions.causal_attention else s_total
        s_scan_raw = min(s_mid, k_idx) if sparse_gathered else s_mid
        pref_src_val = (kv_p if kv_p > 0.0 else (s_total if (
            not ctx.conventions.causal_attention and s_q != s_total) else 0.0))
        kv_fetch_tok = (min(pref_src_val, s_q *
                            k_idx) if sparse_gathered else pref_src_val)
    else:
        s_scan_raw = min(s_total, k_idx) if sparse_gathered else s_total
        kv_fetch_tok = min(s_total, s_q *
                           k_idx) if sparse_gathered else s_total
    s_scan = max(1.0, s_scan_raw / (dcp if dcp > 1.0 else 1.0))

    absorbed = regime == "decode" and bool(
        ctx.conventions.mla_weight_absorption)
    comm_ops = make_comm_ops_from_terms(evaluated.comm_terms,
                                        component_id=COMPONENT_ID)
    post_flash_tokens = ("Merge", "LSE", "Partial Output", "ReduceScatter")
    post_flash_comms = [
        op for op in comm_ops
        if op.comm_axis in ("DCP", "PCP") and any(tok in op.operator
                                                  for tok in post_flash_tokens)
    ]
    pre_flash_comms = [
        op for op in comm_ops
        if op.comm_axis in ("DCP", "PCP") and op not in post_flash_comms
    ]
    tp_comms = [op for op in comm_ops if op.comm_axis == "TP"]
    has_tp_comm = bool(tp_comms)
    has_dcp_merge = regime == "decode" and dcp > 1.0

    q_nope_in_name = "mla_q_abs" if absorbed else "mla_q"
    q_pre_dim = d_c if absorbed else (d_nope + d_rope)
    flash_q_nope_in = chain_comm_ops(
        pre_flash_comms,
        start_name=q_nope_in_name,
        mid_prefix="mla_q_cp",
        size_bytes=t_loc * h_loc * q_pre_dim * b_act,
        in_size_bytes=t_loc * (h_q / tp) * q_pre_dim * b_act,
        dtype=ctx.act_dtype,
        extra_inputs=(TensorRef("mla_kv_written",
                                0.0,
                                ctx.kv_dtype,
                                tensor_class="kv_cache"), ),
    )

    av_out_name = "mla_av_out" if absorbed else "mla_ctx"
    post_comm_out_name = (f"{av_out_name}_pre_lse"
                          if has_dcp_merge else av_out_name)
    flash_out_name = (f"{av_out_name}_partial"
                      if post_flash_comms else post_comm_out_name)
    av_dim_comm = d_c if absorbed else d_v
    chain_comm_ops(
        post_flash_comms,
        start_name=flash_out_name,
        end_name=post_comm_out_name,
        mid_prefix="mla_av_cp",
        size_bytes=t_loc * (h_loc if has_dcp_merge else
                            (h_q / tp)) * av_dim_comm * b_act,
        in_size_bytes=t_loc * h_loc * av_dim_comm * b_act,
        dtype=ctx.act_dtype,
    )

    out_proj_out_name = "attn_out_partial" if has_tp_comm else "attn_out"
    chain_comm_ops(
        tp_comms,
        start_name="attn_out_partial",
        end_name="attn_out",
        mid_prefix="attn_out_tp",
        size_bytes=t_loc * d_dim * b_act,
        dtype=ctx.act_dtype,
        end_is_residual=True,
    )

    mxu_dim = float(ctx.sym("MXU_DIM", 128.0))
    tile_m = min(t_loc, mxu_dim) if t_loc > 0 else mxu_dim
    flash_vmem_tile = (4.0 * tile_m * (d_c + d_rope) * b_act +
                       tile_m * mxu_dim * 4.0)

    ops: list[OpDescriptor] = []

    q_outputs = ((
        TensorRef("mla_q_nope",
                  t_loc * (h_q / tp) * d_nope * b_act, ctx.act_dtype),
        TensorRef("mla_q_rope",
                  t_loc * (h_q / tp) * d_rope * b_act, ctx.act_dtype),
    ) if absorbed else (TensorRef(
        "mla_q",
        t_loc * (h_q / tp) * (d_nope + d_rope) * b_act,
        ctx.act_dtype,
    ), ))

    if d_cq > 0:
        ops.append(
            make_mxu_op(
                ctx,
                "MLA: Query Down Proj",
                m=t_loc,
                k=d_dim,
                n=d_cq,
                act_bytes=t_loc * (d_dim + d_cq) * b_act,
                weight_read_bytes=d_dim * d_cq * b_w_read,
                weight_resident_bytes=d_dim * d_cq * b_w_res,
                op_id=f"{COMPONENT_ID}::q_down_proj",
                component_id=COMPONENT_ID,
                inputs=(TensorRef("attn_in_norm", t_loc * d_dim * b_act,
                                  ctx.act_dtype), ),
                outputs=(TensorRef("mla_c_q", t_loc * d_cq * b_act,
                                   ctx.act_dtype), ),
            ))
        ops.append(
            make_mxu_op(
                ctx,
                "MLA: Query Up Proj",
                m=t_loc,
                k=d_cq,
                n=(h_q / tp) * (d_nope + d_rope),
                act_bytes=t_loc * (d_cq + (h_q / tp) *
                                   (d_nope + d_rope)) * b_act,
                weight_read_bytes=d_cq * (h_q / tp) * (d_nope + d_rope) *
                b_w_read,
                weight_resident_bytes=d_cq * (h_q / tp) * (d_nope + d_rope) *
                b_w_res,
                vmem_fusible=True,
                op_id=f"{COMPONENT_ID}::q_up_proj",
                component_id=COMPONENT_ID,
                inputs=(TensorRef("mla_c_q", t_loc * d_cq * b_act,
                                  ctx.act_dtype), ),
                outputs=q_outputs,
            ))
    else:
        ops.append(
            make_mxu_op(
                ctx,
                "MLA: Query Proj",
                m=t_loc,
                k=d_dim,
                n=(h_q / tp) * (d_nope + d_rope),
                act_bytes=t_loc * (d_dim + (h_q / tp) *
                                   (d_nope + d_rope)) * b_act,
                weight_read_bytes=d_dim * (h_q / tp) * (d_nope + d_rope) *
                b_w_read,
                weight_resident_bytes=d_dim * (h_q / tp) * (d_nope + d_rope) *
                b_w_res,
                op_id=f"{COMPONENT_ID}::q_proj",
                component_id=COMPONENT_ID,
                inputs=(TensorRef("attn_in_norm", t_loc * d_dim * b_act,
                                  ctx.act_dtype), ),
                outputs=q_outputs,
            ))

    ops.append(
        make_mxu_op(
            ctx,
            "MLA: KV Down Proj",
            m=t_loc,
            k=d_dim,
            n=d_c + d_rope,
            act_bytes=t_loc * (d_dim + d_c + d_rope) * b_act,
            weight_read_bytes=d_dim * (d_c + d_rope) * b_w_read,
            weight_resident_bytes=d_dim * (d_c + d_rope) * b_w_res,
            op_id=f"{COMPONENT_ID}::kv_down_proj",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("attn_in_norm", t_loc * d_dim * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef("mla_c_kv",
                               t_loc * (d_c + d_rope) * b_act,
                               ctx.act_dtype), ),
        ))
    ops.append(
        make_vpu_op(
            ctx,
            "MLA: KV Cache Write",
            elems=t_loc * (d_c + d_rope),
            flops=0.0,
            dtype_a=ctx.kv_write_dtype,
            dtype_b=ctx.kv_dtype,
            act_bytes=t_loc * (d_c + d_rope) * max(0.0, b_kv_w - b_kv),
            kv_read_bytes=t_loc * (d_c + d_rope) * min(b_kv_w, b_kv),
            op_id=f"{COMPONENT_ID}::kv_cache_write",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("mla_c_kv", 0.0, ctx.act_dtype), ),
            outputs=(TensorRef("mla_kv_written",
                               0.0,
                               ctx.kv_dtype,
                               tensor_class="kv_cache"), ),
        ))

    if absorbed:
        ops.append(
            make_mxu_op(
                ctx,
                "MLA: Q Absorb W_UK",
                batch=h_q / tp,
                m=t_loc,
                k=d_nope,
                n=d_c,
                act_bytes=t_loc * (h_q / tp) * (d_nope + d_c) * b_act,
                weight_read_bytes=(h_q / tp) * d_nope * d_c * b_w_read,
                weight_resident_bytes=(h_q / tp) * d_nope * d_c * b_w_res,
                vmem_fusible=True,
                op_id=f"{COMPONENT_ID}::q_absorb_w_uk",
                component_id=COMPONENT_ID,
                inputs=(TensorRef("mla_q_nope",
                                  t_loc * (h_q / tp) * d_nope * b_act,
                                  ctx.act_dtype), ),
                outputs=(TensorRef("mla_q_abs",
                                   t_loc * (h_q / tp) * d_c * b_act,
                                   ctx.act_dtype), ),
            ))
        k_nope_dim = d_c
        av_out_dim = d_c
    else:
        ops.append(
            make_mxu_op(
                ctx,
                "MLA: KV Up Proj",
                m=t_loc,
                k=d_c,
                n=(h_q / tp) * (d_nope + d_v),
                act_bytes=t_loc * (d_c + (h_q / tp) * (d_nope + d_v)) * b_act,
                weight_read_bytes=d_c * (h_q / tp) * (d_nope + d_v) * b_w_read,
                weight_resident_bytes=d_c * (h_q / tp) * (d_nope + d_v) *
                b_w_res,
                vmem_fusible=True,
                op_id=f"{COMPONENT_ID}::kv_up_proj",
                component_id=COMPONENT_ID,
                inputs=(TensorRef("mla_c_kv", t_loc * d_c * b_act,
                                  ctx.act_dtype), ),
                outputs=(TensorRef(
                    "mla_kv_up",
                    t_loc * (h_q / tp) * (d_nope + d_v) * b_act,
                    ctx.act_dtype,
                ), ),
            ))
        k_nope_dim = d_nope
        av_out_dim = d_v

    cp_div = (dcp if dcp > 1.0 else
              1.0) * (pcp if pcp > 1.0
                      and ctx.conventions.pcp_kv_strategy == "ring" else 1.0)
    kv_read_bytes_flash = (b_loc * kv_fetch_tok * (d_c + d_rope) * b_kv /
                           cp_div if kv_fetch_tok > 0 else 0.0)
    attn_dt = "fp8" if ctx.attn_compute_pipe == "Peak_MXU_FP8" else "bf16"
    av_dt = "fp8" if ctx.av_compute_pipe == "Peak_MXU_FP8" else "bf16"

    sub_qk_nope = make_mxu_op(
        ctx,
        "MLA: QK Nope",
        batch=h_loc,
        m=t_loc,
        k=k_nope_dim,
        n=s_scan,
        pipe=ctx.attn_compute_pipe,
        op_kind="attention",
        dtype_a=attn_dt,
        dtype_b=ctx.kv_dtype if absorbed else attn_dt,
        act_bytes=t_loc * h_loc * k_nope_dim * b_act,
        kv_read_bytes=kv_read_bytes_flash * (d_c / (d_c + d_rope)),
        role="sub",
    )
    sub_qk_rope = make_mxu_op(
        ctx,
        "MLA: QK Rope",
        batch=h_loc,
        m=t_loc,
        k=d_rope,
        n=s_scan,
        pipe=ctx.attn_compute_pipe,
        op_kind="attention",
        dtype_a=attn_dt,
        dtype_b=ctx.kv_dtype,
        act_bytes=t_loc * h_loc * d_rope * b_act,
        kv_read_bytes=kv_read_bytes_flash * (d_rope / (d_c + d_rope)),
        role="sub",
    )
    sm_elems = t_loc * h_loc * s_scan
    sub_softmax = make_vpu_op(
        ctx,
        "Attn: softmax",
        elems=sm_elems,
        flops=3.0 * sm_elems,
        pipe=ctx.vpu_pipe("fp32"),
        dtype_a="fp32",
        dtype_b="fp32",
        act_bytes=0.0,
        role="sub",
    )
    sub_av = make_mxu_op(
        ctx,
        "MLA: AV",
        batch=h_loc,
        m=t_loc,
        k=s_scan,
        n=av_out_dim,
        pipe=ctx.av_compute_pipe,
        op_kind="attention",
        dtype_a=av_dt,
        dtype_b=ctx.kv_dtype if absorbed else av_dt,
        act_bytes=t_loc * h_loc * av_out_dim * b_act,
        role="sub",
    )
    if absorbed:
        flash_inputs: list[TensorRef] = [
            TensorRef(flash_q_nope_in, t_loc * h_loc * k_nope_dim * b_act,
                      ctx.act_dtype),
            TensorRef("mla_q_rope", t_loc * h_loc * d_rope * b_act,
                      ctx.act_dtype),
        ]
    else:
        flash_inputs = [
            TensorRef(flash_q_nope_in,
                      t_loc * h_loc * (k_nope_dim + d_rope) * b_act,
                      ctx.act_dtype),
            TensorRef("mla_kv_up", 0.0, ctx.act_dtype),
        ]
    if not pre_flash_comms:
        flash_inputs.append(
            TensorRef("mla_kv_written",
                      0.0,
                      ctx.kv_dtype,
                      tensor_class="kv_cache"))
    if ctx.has_sparse_mla:
        # 0.0 bytes preserves covered_act <= unfused_act_bytes on flash_attn
        # while wiring dsa_indexer::topk -> mla::flash_attn and eliminating
        # topk's dsa_topk_indices write (t_loc * k_idx * 4 bytes) when fused.
        flash_inputs.append(TensorRef("dsa_topk_indices", 0.0, "int32"))
    ops.extend(
        make_fused_op(
            "MLA: Flash Attention QK+AV",
            [sub_qk_nope, sub_qk_rope, sub_softmax, sub_av],
            kv_resident_bytes=evaluated.kv_cache_bytes,
            op_id=f"{COMPONENT_ID}::flash_attn",
            component_id=COMPONENT_ID,
            inputs=tuple(flash_inputs),
            outputs=(TensorRef(flash_out_name,
                               t_loc * h_loc * av_out_dim * b_act,
                               ctx.act_dtype), ),
            vmem_tile_bytes=flash_vmem_tile,
        ))

    if absorbed:
        ops.append(
            make_mxu_op(
                ctx,
                "MLA: Absorbed V Up Proj",
                batch=h_q / tp,
                m=t_loc,
                k=d_c,
                n=d_v,
                act_bytes=t_loc * (h_q / tp) * (d_c + d_v) * b_act,
                weight_read_bytes=(h_q / tp) * d_c * d_v * b_w_read,
                weight_resident_bytes=(h_q / tp) * d_c * d_v * b_w_res,
                vmem_fusible=True,
                op_id=f"{COMPONENT_ID}::absorbed_v_up_proj",
                component_id=COMPONENT_ID,
                inputs=(TensorRef("mla_av_out",
                                  t_loc * (h_q / tp) * d_c * b_act,
                                  ctx.act_dtype), ),
                outputs=(TensorRef("mla_ctx",
                                   t_loc * (h_q / tp) * d_v * b_act,
                                   ctx.act_dtype), ),
            ))

    ops.append(
        make_mxu_op(
            ctx,
            "MLA: Out Proj",
            m=t_loc,
            k=(h_q / tp) * d_v,
            n=d_dim,
            act_bytes=t_loc * ((h_q / tp) * d_v + d_dim) * b_act,
            weight_read_bytes=(h_q / tp) * d_v * d_dim * b_w_read,
            weight_resident_bytes=(h_q / tp) * d_v * d_dim * b_w_res,
            op_id=f"{COMPONENT_ID}::out_proj",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("mla_ctx",
                              t_loc * (h_q / tp) * d_v * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef(
                out_proj_out_name,
                t_loc * d_dim * b_act,
                ctx.act_dtype,
                is_residual=(not has_tp_comm),
            ), ),
        ))

    if has_dcp_merge:
        lse_elems = t_loc * (h_q / tp) * dcp
        lse_act_dim = d_c if absorbed else d_v
        lse_total_act = lse_elems * lse_act_dim * b_act
        lse_out_bytes = min(lse_total_act,
                            t_loc * (h_q / tp) * lse_act_dim * b_act)
        lse_in_bytes = max(0.0, lse_total_act - lse_out_bytes)
        ops.append(
            make_vpu_op(
                ctx,
                "DCP: LSE Merge",
                elems=lse_elems,
                flops=5.0 * lse_elems * lse_act_dim,
                pipe=ctx.vpu_pipe("fp32"),
                dtype_a="fp32",
                dtype_b="fp32",
                act_bytes=lse_total_act,
                vmem_fusible=True,
                op_id=f"{COMPONENT_ID}::dcp_lse_merge",
                component_id=COMPONENT_ID,
                inputs=(TensorRef(post_comm_out_name, lse_in_bytes,
                                  ctx.act_dtype), ),
                outputs=(TensorRef(av_out_name, lse_out_bytes,
                                   ctx.act_dtype), ),
            ))

    ops.extend(comm_ops)
    return ops


def compute_training(ctx: ComponentContext) -> ComponentOutput:
    """Training: Honors tp_activation_sharding, flash_attention_bwd_matmuls, recompute, and FSDP."""
    sp = ctx.conventions.tp_activation_sharding == "sequence_parallel"
    dp_batch_div = "(DP * EP * FSDP * CP)"
    sp_batch_div = "(DP * EP * FSDP * CP * TP)" if sp else dp_batch_div

    causal_mult = "0.5 * " if ctx.conventions.causal_attention else ""
    bwd_matmuls = ctx.conventions.flash_attention_bwd_matmuls
    q_remat = 1 if ctx.is_recomputed("q_proj", default_recompute=True) else 0
    kv_remat = 1 if ctx.is_recomputed("mla_kv", default_recompute=False) else 0
    kv_wa_remat = (1 if ctx.is_recomputed("kv_wa_proj",
                                          default_recompute=False) else 0)
    out_remat = 1 if ctx.is_recomputed("out_proj",
                                       default_recompute=True) else 0

    q_mult = 3 + q_remat
    kv_down_mult = 3 + kv_remat
    kv_up_mult = 3 + kv_wa_remat
    out_mult = 3 + out_remat

    # In training (MaxText/TorchTitan FSDP+TP), MLA down-projection weights are
    # sharded across TP alongside the rest of P_attn_layer (unlike serving where
    # W_DQ/W_DKV/W_KR are replicated per TP rank).
    has_q_lora = float(ctx.sym("D_cq", 0.0)) > 0.0
    kv_down_params = "D * (D_c + D_rope) / TP"
    kv_up_params = "D_c * H_q * (D_nope + D_v) / TP"
    out_params = "H_q * D_v * D / TP"
    if has_q_lora:
        q_params = "(D * D_cq + D_cq * H_q * (D_nope + D_rope)) / TP"
        param_elems = (
            "(D * (D_cq + D_c + D_rope) + D_cq * H_q * (D_nope + D_rope) +"
            " D_c * H_q * (D_nope + D_v) + H_q * D_v * D) / TP")
        q_train_compute_formula = (
            f"{q_mult} * 2 * ((B / {sp_batch_div}) * S * D * D_cq + (B /"
            f" {dp_batch_div}) * S * D_cq * H_q * (D_nope + D_rope) / TP)")
        q_stash_expr = (
            f"(B / {sp_batch_div}) * S * D_cq + (B / {dp_batch_div}) * S *"
            " H_q * (D_nope + D_rope) / TP")
    else:
        q_params = "D * H_q * (D_nope + D_rope) / TP"
        param_elems = (
            "(D * (D_c + D_rope) + D * H_q * (D_nope + D_rope) + D_c * H_q *"
            " (D_nope + D_v) + H_q * D_v * D) / TP")
        q_train_compute_formula = (
            f"{q_mult} * 2 * (B / {dp_batch_div}) * S * D * H_q * (D_nope +"
            " D_rope) / TP")
        q_stash_expr = (
            f"(B / {dp_batch_div}) * S * H_q * (D_nope + D_rope) / TP")
    ag_calls = ctx.fsdp_ag_calls()

    stash_parts: list[str] = []
    if "layer_inputs" not in ctx.conventions.recompute_offloaded_to_host:
        stash_parts.append(f"(B / {sp_batch_div}) * S * D")
    if ctx.conventions.recompute_policy != "full":
        if ctx.is_stashed_on_device("mla_kv", default_recompute=False):
            stash_parts.append(f"(B / {sp_batch_div}) * S * (D_c + D_rope)")
        if ctx.is_stashed_on_device("kv_wa_proj", default_recompute=False):
            stash_parts.append(
                f"(B / {dp_batch_div}) * S * H_q * (D_nope + D_v) / TP")
        if ctx.is_stashed_on_device("q_proj", default_recompute=True):
            stash_parts.append(q_stash_expr)
        if ctx.is_stashed_on_device("context", default_recompute=False):
            stash_parts.append(f"(B / {dp_batch_div}) * S * H_q * D_v / TP")
    stash_elems_expr = " + ".join(stash_parts) if stash_parts else "0"
    stash_bytes_formula = (f"({stash_elems_expr}) * bytes_act"
                           if stash_parts else "0")

    tp_ar_mult = "1.5" if sp else "2"
    comm_terms: list[CommTerm] = [
        CommTerm(
            name="MLA TP Collectives (Fwd + Bwd)",
            collective_type="AllReduce",
            axis="TP",
            volume_formula=(
                f"{tp_ar_mult} * (B / {dp_batch_div}) * S * D * bytes_act"),
            pipe=ctx.tp_comm_pipe,
            comm_group="tp_ep",
            dtype=ctx.act_dtype,
        ),
        CommTerm(
            name="MLA Weights FSDP AllGather",
            collective_type="AllGather",
            axis="FSDP",
            volume_formula=f"({param_elems}) * bytes_fsdp_ag",
            comm_group="fsdp",
            dtype=ctx.fsdp_ag_dtype,
            num_calls=ag_calls,
        ),
        CommTerm(
            name="MLA Weight Gradients FSDP ReduceScatter",
            collective_type="ReduceScatter",
            axis="FSDP",
            volume_formula=f"({param_elems}) * bytes_fsdp_rs",
            comm_group="fsdp",
            dtype=ctx.fsdp_rs_dtype,
            num_calls=1.0,
        ),
    ]
    comm_terms.extend(
        ctx.dp_grad_allreduce("MLA Weight Gradients DP AllReduce",
                              f"({param_elems}) / FSDP"))

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Multi-Head Latent Attention (Training)",
        category=DEFAULT_CATEGORY,
        regime="training",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name=f"MLA Q Projections Fwd + Bwd ({q_mult}x)",
                formula=q_train_compute_formula,
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
            ComputeTerm(
                name=(f"MLA KV Projections Fwd + Bwd ({kv_down_mult}x /"
                      f" {kv_up_mult}x)"),
                formula=
                (f"2 * ({kv_down_mult} * (B / {sp_batch_div}) * S * D * (D_c +"
                 f" D_rope) + {kv_up_mult} * (B / {dp_batch_div}) * S * D_c *"
                 " H_q * (D_nope + D_v) / TP)"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
            ComputeTerm(
                name=("MLA FlashAttention Score & Value Fwd + Bwd (1 +"
                      f" {bwd_matmuls / 2:g}x)"),
                formula=
                (f"{causal_mult}(1 + {bwd_matmuls} / 2) * 2 * (B /"
                 f" {dp_batch_div}) * S * S * H_q * (D_nope + D_rope + D_v) /"
                 " TP"),
                pipe=ctx.attn_compute_pipe,
                op_kind="attention",
            ),
            ComputeTerm(
                name=f"MLA Output Projection Fwd + Bwd ({out_mult}x)",
                formula=
                (f"{out_mult} * 2 * (B / {dp_batch_div}) * S * H_q * D_v * D /"
                 " TP"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="MLA Weights Read (Fwd + Bwd)",
                formula=(
                    f"((2 + {q_remat}) * ({q_params}) + (2 + {kv_remat}) *"
                    f" ({kv_down_params}) + (2 + {kv_wa_remat}) *"
                    f" ({kv_up_params}) + (2 + {out_remat}) * ({out_params})) *"
                    " bytes_weight_read"),
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="MLA Weight Gradients Write",
                formula=f"({param_elems}) * bytes_grad",
                dtype=ctx.grad_dtype,
                tensor_class="gradient",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="MLA Stashed Activations (Fwd Write + Bwd Read)",
                formula=(f"2 * ({stash_elems_expr}) * bytes_act"
                         if stash_parts else "0"),
                dtype=ctx.act_dtype,
                tensor_class="activation_stash",
                op_kind="attention",
            ),
            MemoryTerm(
                name="MLA Per-Kernel Intermediate Activations Read/Write",
                formula=
                (f"4 * ((B / {sp_batch_div}) * S * D + (B / {dp_batch_div}) *"
                 " S * H_q * (D_nope + D_rope + D_v) / TP) * bytes_act"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ),
        ],
        comm_terms=comm_terms,
        weight_bytes_formula=f"({param_elems}) * bytes_weight / FSDP",
        activation_stash_bytes_formula=stash_bytes_formula,
    )
    if ctx.conventions.activation_hbm_granularity == "per_gemm_launch":
        out.memory_terms.append(
            MemoryTerm(
                name="Unfused Per-GEMM Launch Activation Round-Trips",
                formula=
                (f"4 * (B / {dp_batch_div}) * S * (D_cq + D_c + H_q * D_v / TP)"
                 " * bytes_act"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ))
    if (ctx.conventions.kv_page_block_tokens is not None
            and int(ctx.conventions.kv_page_block_tokens) > 0):
        blk = int(ctx.conventions.kv_page_block_tokens)
        # ASSUMPTION: 4-byte (int32) block-index entry per attention block in QK+AV.
        out.memory_terms.append(
            MemoryTerm(
                name="Splash Attention Block-Index Metadata Read",
                formula=f"4 * ceil(S / {blk}) * 4",
                dtype="fp32",
                tensor_class="io",
                op_kind="attention",
                note="4-byte (int32) block-index entry per attention block",
            ))
    return ctx.evaluate(out)


def compute_component(ctx: ComponentContext) -> ComponentOutput:
    if ctx.regime == "decode":
        return compute_decode(ctx)
    if ctx.regime == "training":
        return compute_training(ctx)
    return compute_prefill(ctx)

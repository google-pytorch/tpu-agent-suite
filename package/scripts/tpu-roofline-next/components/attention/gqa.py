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
"""Grouped-Query Attention (GQA / MHA / MQA) component for prefill, decode, and training."""

from __future__ import annotations

from core.types import (CommTerm, ComponentContext, ComponentOutput,
                        ComputeTerm, MemoryTerm, OpDescriptor, TensorRef,
                        chain_comm_ops, make_comm_ops_from_terms,
                        make_fused_op, make_mxu_op, make_vpu_op)

COMPONENT_ID = "attention/gqa"
DEFAULT_CATEGORY = "Attention"


def compute_prefill(ctx: ComponentContext) -> ComponentOutput:
    """Prefill: Supports S_q != S_kv chunked prefill, causal midpoint, PCP, and DCP."""
    h_kv = str(ctx.param("h_kv_sym", "H_kv"))
    d_h = str(ctx.param("d_h_sym", "D_h"))
    gated_q = bool(
        ctx.param("attn_output_gate", ctx.param("use_output_gate", False)))
    q_mult = "2" if gated_q else "1"
    q_out_mult = "3" if gated_q else "2"
    kv_mult = "1" if bool(ctx.param("attention_k_eq_v", False)) else "2"
    kv_tp = (f"{h_kv} / TP" if ctx.conventions.kv_head_dim_sharded_over_tp else
             f"max({h_kv} / TP, 1)")

    tok_sym = ctx.active_tok_sym()
    tok_expr = ctx.active_tok_expr()
    kv_res_div = ctx.cp_kv_res_div()
    cp_comms = ctx.attention_cp_collectives("GQA", kv_mult, kv_tp, d_h)
    kv_pref = float(ctx.sym("kv_prefix", 0.0))
    is_standard_unchunked = (tok_sym == "S" and kv_pref == 0.0
                             and float(ctx.sym("PCP", 1.0)) <= 1.0)
    if is_standard_unchunked:
        causal_mult = "0.5 * " if ctx.conventions.causal_attention else ""
        s_attn_expr = "S"
        c_dim_av = "S"
    else:
        causal_mult = ""
        if ctx.conventions.causal_attention:
            s_attn_expr = ("(kv_prefix + 0.5 * S_q)" if
                           (kv_pref > 0.0
                            or tok_sym == "S_q") else "(0.5 * S)")
        else:
            s_attn_expr = "S"
        c_dim_av = (f"{s_attn_expr} / DCP"
                    if float(ctx.sym("DCP", 1.0)) > 1.0 else s_attn_expr)

    comm_terms: list[CommTerm] = list(cp_comms)
    if ctx.conventions.kv_head_dim_sharded_over_tp:
        comm_terms.append(
            CommTerm(
                name="KV Head-Dim TP AllGather",
                collective_type="AllGather",
                axis="TP",
                volume_formula=
                (f"(B / Attn_DP) * {tok_expr} * {kv_mult} * {h_kv} * {d_h} * bytes_act"
                 ),
                pipe=ctx.tp_comm_pipe,
                comm_group="tp_ep",
                dtype=ctx.act_dtype,
            ))
    comm_terms.extend(
        ctx.tp_collectives("Attention Output",
                           f"(B / Attn_DP) * {tok_expr} * D"))

    mem_terms = [
        MemoryTerm(
            name="QKV & Output Projection Weights Read",
            formula=(f"D * ({q_out_mult} * H_q / TP + {kv_mult} * ({kv_tp})) *"
                     f" {d_h} * bytes_weight_read"),
            dtype=ctx.weight_read_dtype,
            tensor_class="weight",
            op_kind="matmul",
        ),
        *ctx.kv_write_memory_terms(
            "KV Cache Write to HBM",
            f"{kv_mult} * (B / Attn_DP) * {tok_expr} * ({kv_tp}) * {d_h}",
        ),
    ]
    if kv_pref > 0.0 or (not ctx.conventions.causal_attention
                         and tok_sym == "S_q"):
        pref_src = "kv_prefix" if kv_pref > 0.0 else "S"
        mem_terms.append(
            MemoryTerm(
                name="Cached Prefix KV Read from HBM",
                formula=
                (f"{kv_mult} * (B / Attn_DP) * {pref_src} * ({kv_tp}) * {d_h} *"
                 f" bytes_kv{kv_res_div}"),
                dtype=ctx.kv_dtype,
                tensor_class="kv_cache",
                op_kind="attention",
            ))
    mem_terms.append(
        MemoryTerm(
            name=("Intermediate Activations Read/Write (X, QKV, Context,"
                  " Output)"),
            formula=
            (f"2 * (B / Attn_DP) * {tok_expr} * (2 * D + ({q_out_mult} * H_q / TP"
             f" + {kv_mult} * ({kv_tp})) * {d_h}) * bytes_act"),
            dtype=ctx.act_dtype,
            tensor_class="activation",
            op_kind="matmul",
        ))

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Grouped-Query Attention (Prefill)",
        category=DEFAULT_CATEGORY,
        regime="prefill",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name="QKV Linear Projections",
                formula=
                (f"2 * (B / Attn_DP) * {tok_expr} * D * ({q_mult} * H_q / TP +"
                 f" {kv_mult} * ({kv_tp})) * {d_h}"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
            ComputeTerm(
                name="FlashAttention Score Matmul (Q @ K^T)",
                formula=
                (f"{causal_mult}2 * (B / Attn_DP) * {tok_expr} * {s_attn_expr} * H_q * {d_h} / TP"
                 ),
                pipe=ctx.attn_compute_pipe,
                op_kind="attention",
                contraction_dim_formula=d_h,
            ),
            ComputeTerm(
                name="FlashAttention Value Aggregation (A @ V)",
                formula=
                (f"{causal_mult}2 * (B / Attn_DP) * {tok_expr} * {s_attn_expr} * H_q * {d_h} / TP"
                 ),
                pipe=ctx.av_compute_pipe,
                op_kind="attention",
                contraction_dim_formula=c_dim_av,
            ),
            ComputeTerm(
                name="Attention Output Projection",
                formula=(
                    f"2 * (B / Attn_DP) * {tok_expr} * H_q * {d_h} * D / TP"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
        ],
        memory_terms=mem_terms,
        comm_terms=comm_terms,
        weight_bytes_formula=(
            f"D * ({q_out_mult} * H_q / TP + {kv_mult} * ({kv_tp})) * {d_h} *"
            " bytes_weight / FSDP"),
        kv_cache_bytes_formula=(
            f"{kv_mult} * (B / Attn_DP) * S * ({kv_tp}) * {d_h} * bytes_kv"
            f"{kv_res_div}"),
        # ASSUMPTION: FlashAttention VMEM tile (128 query x 128 KV tokens,
        # double-buffered Q/K/V/O);
        # illustrative tile size, not taken from a published source.
        vmem_peak_bytes_formula=f"4 * 128 * 128 * {d_h} * bytes_act",
    )
    if ctx.conventions.activation_hbm_granularity == "per_gemm_launch":
        out.memory_terms.append(
            MemoryTerm(
                name="Unfused Per-GEMM Launch Activation Round-Trips",
                formula=
                (f"2 * (B / Attn_DP) * {tok_expr} * (D + H_q * {d_h} / TP) * bytes_act"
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
                formula=f"2 * ({kv_tp}) * ceil(S / {blk}) * 4",
                dtype="fp32",
                tensor_class="kv_cache",
                op_kind="attention",
                note="4-byte (int32) block-table index entry per KV page block",
            ))
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_gqa_op_descriptors(
        ctx, evaluated, evaluated.regime, h_kv, d_h, gated_q, kv_mult == "1")
    return evaluated


def compute_decode(ctx: ComponentContext) -> ComponentOutput:
    """Decode (S_q = 1): QKV projection, KV-cache scan over S tokens, and Output projection."""
    h_kv = str(ctx.param("h_kv_sym", "H_kv"))
    d_h = str(ctx.param("d_h_sym", "D_h"))
    gated_q = bool(
        ctx.param("attn_output_gate", ctx.param("use_output_gate", False)))
    q_mult = "2" if gated_q else "1"
    q_out_mult = "3" if gated_q else "2"
    kv_mult = "1" if bool(ctx.param("attention_k_eq_v", False)) else "2"
    kv_tp = (f"{h_kv} / TP" if ctx.conventions.kv_head_dim_sharded_over_tp else
             f"max({h_kv} / TP, 1)")

    tok_expr = ctx.active_tok_expr()
    kv_res_div = ctx.cp_kv_res_div()
    cp_comms = ctx.attention_cp_collectives("GQA", kv_mult, kv_tp, d_h)
    c_dim_av = "S / DCP" if float(ctx.sym("DCP", 1.0)) > 1.0 else "S"

    comm_terms: list[CommTerm] = list(cp_comms)
    if ctx.conventions.kv_head_dim_sharded_over_tp:
        comm_terms.append(
            CommTerm(
                name="KV Head-Dim TP AllGather (S_q = 1)",
                collective_type="AllGather",
                axis="TP",
                volume_formula=
                (f"(B / Attn_DP) * {tok_expr} * {kv_mult} * {h_kv} * {d_h} * bytes_act"
                 ),
                pipe=ctx.tp_comm_pipe,
                comm_group="tp_ep",
                dtype=ctx.act_dtype,
            ))
    comm_terms.extend(
        ctx.tp_collectives("Attention Output",
                           f"(B / Attn_DP) * {tok_expr} * D"))

    if not kv_res_div and ctx.kv_write_dtype == ctx.kv_dtype and tok_expr == "S_q":
        kv_mem_formula = (
            f"{kv_mult} * (B / Attn_DP) * (S + S_q) * ({kv_tp}) * {d_h} *"
            " bytes_kv")
    else:
        kv_write_sym = ("bytes_kv_write"
                        if ctx.kv_write_dtype != ctx.kv_dtype else "bytes_kv")
        kv_mem_formula = (
            f"{kv_mult} * (B / Attn_DP) * ((S{kv_res_div}) * bytes_kv +"
            f" {tok_expr} * {kv_write_sym}) * ({kv_tp}) * {d_h}")

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Grouped-Query Attention (Decode)",
        category=DEFAULT_CATEGORY,
        regime="decode",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name="QKV Linear Projections (S_q = 1)",
                formula=
                (f"2 * (B / Attn_DP) * {tok_expr} * D * ({q_mult} * H_q / TP +"
                 f" {kv_mult} * ({kv_tp})) * {d_h}"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
            ComputeTerm(
                name="Decode Attention Score Matmul (Q @ K_cache^T)",
                formula=(
                    f"2 * (B / Attn_DP) * {tok_expr} * S * H_q * {d_h} / TP"),
                pipe=ctx.attn_compute_pipe,
                op_kind="attention",
                contraction_dim_formula=d_h,
            ),
            ComputeTerm(
                name="Decode Attention Value Matmul (A @ V_cache)",
                formula=(
                    f"2 * (B / Attn_DP) * {tok_expr} * S * H_q * {d_h} / TP"),
                pipe=ctx.av_compute_pipe,
                op_kind="attention",
                contraction_dim_formula=c_dim_av,
            ),
            ComputeTerm(
                name="Attention Output Projection (S_q = 1)",
                formula=(
                    f"2 * (B / Attn_DP) * {tok_expr} * H_q * {d_h} * D / TP"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="QKV & Output Projection Weights Read",
                formula=(
                    f"D * ({q_out_mult} * H_q / TP + {kv_mult} * ({kv_tp})) *"
                    f" {d_h} * bytes_weight_read"),
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="KV Cache Read (S tokens) & New Token Write",
                formula=kv_mem_formula,
                dtype=ctx.kv_dtype,
                tensor_class="kv_cache",
                op_kind="attention",
            ),
            MemoryTerm(
                name="Intermediate Activations Read/Write",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * 2 * D * bytes_act",
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ),
        ],
        comm_terms=comm_terms,
        weight_bytes_formula=(
            f"D * ({q_out_mult} * H_q / TP + {kv_mult} * ({kv_tp})) * {d_h} *"
            " bytes_weight / FSDP"),
        kv_cache_bytes_formula=(
            f"{kv_mult} * (B / Attn_DP) * S * ({kv_tp}) * {d_h} * bytes_kv"
            f"{kv_res_div}"),
        # ASSUMPTION: Decode KV tile (256 KV tokens for K and V in VMEM);
        # illustrative tile
        # size, not taken from a published source.
        vmem_peak_bytes_formula=f"{kv_mult} * 256 * {d_h} * bytes_kv",
    )
    if ctx.conventions.activation_hbm_granularity == "per_gemm_launch":
        out.memory_terms.append(
            MemoryTerm(
                name="Unfused Per-GEMM Launch Activation Round-Trips",
                formula=
                (f"2 * (B / Attn_DP) * {tok_expr} * (D + H_q * {d_h} / TP) * bytes_act"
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
                formula=f"2 * ({kv_tp}) * ceil(S / {blk}) * 4",
                dtype="fp32",
                tensor_class="kv_cache",
                op_kind="attention",
                note="4-byte (int32) block-table index entry per KV page block",
            ))
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_gqa_op_descriptors(
        ctx, evaluated, evaluated.regime, h_kv, d_h, gated_q, kv_mult == "1")
    return evaluated


def _build_gqa_op_descriptors(
    ctx: ComponentContext,
    evaluated: ComponentOutput,
    regime: str,
    h_kv_sym: str,
    d_h_sym: str,
    gated_q: bool,
    k_eq_v: bool,
) -> list[OpDescriptor]:
    """Builds structured per-layer GQA OpDescriptors with fused FlashAttention sub-ops."""
    b_loc = float(ctx.sym("B", 1.0)) / max(float(ctx.sym("Attn_DP", 1.0)), 1.0)
    pcp = max(float(ctx.sym("PCP", 1.0)), 1.0)
    dcp = max(float(ctx.sym("DCP", 1.0)), 1.0)
    tp = max(float(ctx.sym("TP", 1.0)), 1.0)
    s_total = float(ctx.sym("S", 1.0))
    s_q = float(ctx.sym("S_q", s_total if regime == "prefill" else 1.0))
    kv_p = float(ctx.sym("kv_prefix", 0.0)) if regime == "prefill" else 0.0
    t_loc = b_loc * (s_q / pcp)

    d_dim = float(ctx.sym("D", 4096.0))
    h_q = float(ctx.sym("H_q", 32.0))
    h_kv = float(ctx.sym(h_kv_sym, 8.0))
    d_h = float(ctx.sym(d_h_sym, 128.0))
    kv_heads_loc = (h_kv / tp if ctx.conventions.kv_head_dim_sharded_over_tp
                    else max(h_kv / tp, 1.0))
    h_loc = (h_q / tp) * (dcp if dcp > 1.0 else 1.0)

    b_act = float(ctx.sym("bytes_act", 2.0))
    b_w_read = float(ctx.sym("bytes_weight_read", 2.0))
    b_w_res = float(ctx.sym("bytes_weight", 2.0)) / max(
        float(ctx.sym("FSDP", 1.0)), 1.0)
    b_kv = float(ctx.sym("bytes_kv", 2.0))
    b_kv_w = float(ctx.sym("bytes_kv_write", b_kv))

    s_mid = ((kv_p + 0.5 * s_q) if
             (regime == "prefill"
              and ctx.conventions.causal_attention) else s_total)
    s_scan = max(1.0, s_mid / (dcp if dcp > 1.0 else 1.0))
    cp_div = (dcp if dcp > 1.0 else
              1.0) * (pcp if pcp > 1.0
                      and ctx.conventions.pcp_kv_strategy == "ring" else 1.0)
    if regime == "prefill":
        kv_fetch_tok = (kv_p if kv_p > 0.0 else (s_total if (
            not ctx.conventions.causal_attention and s_q < s_total) else 0.0))
    else:
        kv_fetch_tok = s_total
    kv_mult_num = 1.0 if k_eq_v else 2.0

    comm_ops = make_comm_ops_from_terms(evaluated.comm_terms,
                                        component_id=COMPONENT_ID)
    post_flash_comms = [
        op for op in comm_ops
        if op.comm_axis in ("DCP", "PCP") and "Merge" in op.operator
    ]
    pre_flash_comms = [
        op for op in comm_ops
        if (op.comm_axis in ("DCP", "PCP") and op not in post_flash_comms) or (
            op.comm_axis == "TP" and "KV Head-Dim" in op.operator)
    ]
    tp_comms = [
        op for op in comm_ops
        if op.comm_axis == "TP" and op not in pre_flash_comms
    ]
    has_tp_comm = bool(tp_comms)

    q_in_name = chain_comm_ops(
        pre_flash_comms,
        start_name="attn_q",
        mid_prefix="attn_q_cp",
        size_bytes=t_loc * h_loc * d_h * b_act,
        in_size_bytes=t_loc * (h_q / tp) * d_h * b_act,
        dtype=ctx.act_dtype,
        extra_inputs=(TensorRef("attn_kv_written",
                                0.0,
                                ctx.kv_dtype,
                                tensor_class="kv_cache"), ),
    )

    ctx_out_name = "attn_ctx_partial" if post_flash_comms else "attn_ctx"
    chain_comm_ops(
        post_flash_comms,
        start_name=ctx_out_name,
        end_name="attn_ctx",
        mid_prefix="attn_ctx_cp",
        size_bytes=t_loc * (h_q / tp) * d_h * b_act,
        in_size_bytes=t_loc * h_loc * d_h * b_act,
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
    flash_vmem_tile = 4.0 * tile_m * d_h * b_act + tile_m * mxu_dim * 4.0

    ops: list[OpDescriptor] = [
        make_mxu_op(
            ctx,
            "Attn: Q Proj",
            m=t_loc,
            k=d_dim,
            n=(h_q / tp) * d_h,
            act_bytes=t_loc * (d_dim + (h_q / tp) * d_h) * b_act,
            weight_read_bytes=d_dim * (h_q / tp) * d_h * b_w_read,
            weight_resident_bytes=d_dim * (h_q / tp) * d_h * b_w_res,
            op_id=f"{COMPONENT_ID}::q_proj",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("attn_in_norm", t_loc * d_dim * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef("attn_q",
                               t_loc * (h_q / tp) * d_h * b_act,
                               ctx.act_dtype), ),
        ),
        make_mxu_op(
            ctx,
            "Attn: K Proj",
            m=t_loc,
            k=d_dim,
            n=kv_heads_loc * d_h,
            act_bytes=t_loc * (d_dim + kv_heads_loc * d_h) * b_act,
            weight_read_bytes=d_dim * kv_heads_loc * d_h * b_w_read,
            weight_resident_bytes=d_dim * kv_heads_loc * d_h * b_w_res,
            op_id=f"{COMPONENT_ID}::k_proj",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("attn_in_norm", t_loc * d_dim * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef("attn_k", t_loc * kv_heads_loc * d_h * b_act,
                               ctx.act_dtype), ),
        ),
    ]
    if not k_eq_v:
        ops.append(
            make_mxu_op(
                ctx,
                "Attn: V Proj",
                m=t_loc,
                k=d_dim,
                n=kv_heads_loc * d_h,
                act_bytes=t_loc * (d_dim + kv_heads_loc * d_h) * b_act,
                weight_read_bytes=d_dim * kv_heads_loc * d_h * b_w_read,
                weight_resident_bytes=d_dim * kv_heads_loc * d_h * b_w_res,
                op_id=f"{COMPONENT_ID}::v_proj",
                component_id=COMPONENT_ID,
                inputs=(TensorRef("attn_in_norm", t_loc * d_dim * b_act,
                                  ctx.act_dtype), ),
                outputs=(TensorRef("attn_v",
                                   t_loc * kv_heads_loc * d_h * b_act,
                                   ctx.act_dtype), ),
            ))
    if gated_q:
        ops.append(
            make_mxu_op(
                ctx,
                "Attn: Output Gate Proj",
                m=t_loc,
                k=d_dim,
                n=(h_q / tp) * d_h,
                act_bytes=t_loc * (d_dim + (h_q / tp) * d_h) * b_act,
                weight_read_bytes=d_dim * (h_q / tp) * d_h * b_w_read,
                weight_resident_bytes=d_dim * (h_q / tp) * d_h * b_w_res,
                vmem_fusible=True,
                op_id=f"{COMPONENT_ID}::output_gate_proj",
                component_id=COMPONENT_ID,
                inputs=(TensorRef("attn_in_norm", t_loc * d_dim * b_act,
                                  ctx.act_dtype), ),
                outputs=(TensorRef("attn_gate",
                                   t_loc * (h_q / tp) * d_h * b_act,
                                   ctx.act_dtype), ),
            ))

    kv_write_inputs = [TensorRef("attn_k", 0.0, ctx.act_dtype)]
    if not k_eq_v:
        kv_write_inputs.append(TensorRef("attn_v", 0.0, ctx.act_dtype))
    ops.append(
        make_vpu_op(
            ctx,
            "Attn: KV Cache Write",
            elems=kv_mult_num * t_loc * kv_heads_loc * d_h,
            flops=0.0,
            dtype_a=ctx.kv_write_dtype,
            dtype_b=ctx.kv_dtype,
            act_bytes=kv_mult_num * t_loc * kv_heads_loc * d_h *
            max(0.0, b_kv_w - b_kv),
            kv_read_bytes=kv_mult_num * t_loc * kv_heads_loc * d_h *
            min(b_kv_w, b_kv),
            op_id=f"{COMPONENT_ID}::kv_cache_write",
            component_id=COMPONENT_ID,
            inputs=tuple(kv_write_inputs),
            outputs=(TensorRef("attn_kv_written",
                               0.0,
                               ctx.kv_dtype,
                               tensor_class="kv_cache"), ),
        ))

    kv_read_total = (kv_mult_num * b_loc * kv_fetch_tok * kv_heads_loc * d_h *
                     b_kv / cp_div if kv_fetch_tok > 0 else 0.0)
    attn_dt = "fp8" if ctx.attn_compute_pipe == "Peak_MXU_FP8" else "bf16"
    av_dt = "fp8" if ctx.av_compute_pipe == "Peak_MXU_FP8" else "bf16"
    sub_qk = make_mxu_op(
        ctx,
        "Attn: QK",
        batch=h_loc,
        m=t_loc,
        k=d_h,
        n=s_scan,
        pipe=ctx.attn_compute_pipe,
        op_kind="attention",
        dtype_a=attn_dt,
        dtype_b=ctx.kv_dtype,
        act_bytes=t_loc * h_loc * d_h * b_act,
        kv_read_bytes=kv_read_total * (1.0 if k_eq_v else 0.5),
        role="sub",
    )
    sm_elems = t_loc * h_loc * s_scan
    sub_sm = make_vpu_op(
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
        "Attn: AV",
        batch=h_loc,
        m=t_loc,
        k=s_scan,
        n=d_h,
        pipe=ctx.av_compute_pipe,
        op_kind="attention",
        dtype_a=av_dt,
        dtype_b=ctx.kv_dtype,
        act_bytes=t_loc * h_loc * d_h * b_act,
        kv_read_bytes=0.0 if k_eq_v else kv_read_total * 0.5,
        role="sub",
    )
    flash_inputs = [
        TensorRef(q_in_name, t_loc * h_loc * d_h * b_act, ctx.act_dtype),
    ]
    if not pre_flash_comms:
        flash_inputs.append(
            TensorRef("attn_kv_written",
                      0.0,
                      ctx.kv_dtype,
                      tensor_class="kv_cache"))
    ops.extend(
        make_fused_op(
            "Attn: Flash Attention QK+AV",
            [sub_qk, sub_sm, sub_av],
            kv_resident_bytes=evaluated.kv_cache_bytes,
            op_id=f"{COMPONENT_ID}::flash_attn",
            component_id=COMPONENT_ID,
            inputs=tuple(flash_inputs),
            outputs=(TensorRef(ctx_out_name, t_loc * h_loc * d_h * b_act,
                               ctx.act_dtype), ),
            vmem_tile_bytes=flash_vmem_tile,
        ))
    out_inputs = [
        TensorRef("attn_ctx",
                  t_loc * (h_q / tp) * d_h * b_act, ctx.act_dtype),
    ]
    if gated_q:
        out_inputs.append(TensorRef("attn_gate", 0.0, ctx.act_dtype))
    ops.append(
        make_mxu_op(
            ctx,
            "Attn: Out Proj",
            m=t_loc,
            k=(h_q / tp) * d_h,
            n=d_dim,
            act_bytes=t_loc * ((h_q / tp) * d_h + d_dim) * b_act,
            weight_read_bytes=(h_q / tp) * d_h * d_dim * b_w_read,
            weight_resident_bytes=(h_q / tp) * d_h * d_dim * b_w_res,
            op_id=f"{COMPONENT_ID}::out_proj",
            component_id=COMPONENT_ID,
            inputs=tuple(out_inputs),
            outputs=(TensorRef(
                out_proj_out_name,
                t_loc * d_dim * b_act,
                ctx.act_dtype,
                is_residual=(not has_tp_comm),
            ), ),
        ))
    ops.extend(comm_ops)
    return ops


def compute_training(ctx: ComponentContext) -> ComponentOutput:
    """Training: Fwd + Bwd (4 or 5 FlashAttention backward matmuls) + Remat + FSDP collectives."""
    h_kv = str(ctx.param("h_kv_sym", "H_kv"))
    d_h = str(ctx.param("d_h_sym", "D_h"))
    gated_q = bool(
        ctx.param("attn_output_gate", ctx.param("use_output_gate", False)))
    q_mult = "2" if gated_q else "1"
    q_out_mult = "3" if gated_q else "2"
    kv_mult = "1" if bool(ctx.param("attention_k_eq_v", False)) else "2"
    sp = ctx.conventions.tp_activation_sharding == "sequence_parallel"
    dp_batch_div = "(DP * EP * FSDP * CP)"
    sp_batch_div = "(DP * EP * FSDP * CP * TP)" if sp else dp_batch_div

    causal_mult = "0.5 * " if ctx.conventions.causal_attention else ""
    bwd_matmuls = ctx.conventions.flash_attention_bwd_matmuls
    total_attn_matmuls = 2 + bwd_matmuls

    qkv_remat = 1 if ctx.is_recomputed("qkv_proj",
                                       default_recompute=False) else 0
    out_remat = 1 if ctx.is_recomputed("out_proj",
                                       default_recompute=False) else 0
    qkv_mult = 3 + qkv_remat
    out_mult = 3 + out_remat

    ag_calls = ctx.fsdp_ag_calls()
    param_elems = f"D * ({q_out_mult} * H_q + {kv_mult} * {h_kv}) * {d_h} / TP"

    stash_parts: list[str] = []
    if "layer_inputs" not in ctx.conventions.recompute_offloaded_to_host:
        stash_parts.append(f"(B / {sp_batch_div}) * S * D")
    if ctx.conventions.recompute_policy != "full":
        if ctx.is_stashed_on_device("qkv_proj", default_recompute=False):
            stash_parts.append(
                f"(B / {dp_batch_div}) * S * ({q_mult} * H_q + {kv_mult} * {h_kv}) *"
                f" {d_h} / TP")
        if ctx.is_stashed_on_device("context", default_recompute=False):
            stash_parts.append(f"(B / {dp_batch_div}) * S * H_q * {d_h} / TP")
        if ctx.is_stashed_on_device("out_proj", default_recompute=False):
            stash_parts.append(f"(B / {sp_batch_div}) * S * D")
    stash_elems_expr = " + ".join(stash_parts) if stash_parts else "0"
    stash_bytes_formula = (f"({stash_elems_expr}) * bytes_act"
                           if stash_parts else "0")

    comm_terms: list[CommTerm] = [
        CommTerm(
            name="Attention TP Collectives (Fwd + Bwd)",
            collective_type="AllReduce",
            axis="TP",
            volume_formula=f"2 * (B / {dp_batch_div}) * S * D * bytes_act",
            pipe=ctx.tp_comm_pipe,
            comm_group="tp_ep",
            dtype=ctx.act_dtype,
        ),
        CommTerm(
            name="Attention Weights FSDP AllGather",
            collective_type="AllGather",
            axis="FSDP",
            volume_formula=f"({param_elems}) * bytes_fsdp_ag",
            comm_group="fsdp",
            dtype=ctx.fsdp_ag_dtype,
            num_calls=ag_calls,
        ),
        CommTerm(
            name="Attention Weight Gradients FSDP ReduceScatter",
            collective_type="ReduceScatter",
            axis="FSDP",
            volume_formula=f"({param_elems}) * bytes_fsdp_rs",
            comm_group="fsdp",
            dtype=ctx.fsdp_rs_dtype,
            num_calls=1.0,
        ),
    ]
    comm_terms.extend(
        ctx.dp_grad_allreduce("Attention Weight Gradients DP AllReduce",
                              f"({param_elems}) / FSDP"))

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Grouped-Query Attention (Training)",
        category=DEFAULT_CATEGORY,
        regime="training",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name=f"QKV Linear Projections (Fwd + Bwd, {qkv_mult}x)",
                formula=
                (f"{qkv_mult} * 2 * (B / {dp_batch_div}) * S * D * ({q_mult} *"
                 f" H_q + {kv_mult} * {h_kv}) * {d_h} / TP"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
            ComputeTerm(
                name=
                f"FlashAttention Core Fwd (2) + Bwd ({bwd_matmuls}) Matmuls",
                formula=(f"{causal_mult}{total_attn_matmuls} * 2 * (B /"
                         f" {dp_batch_div}) * S * S * H_q * {d_h} / TP"),
                pipe=ctx.attn_compute_pipe,
                op_kind="attention",
                contraction_dim_formula=d_h,
            ),
            ComputeTerm(
                name=f"Attention Output Projection (Fwd + Bwd, {out_mult}x)",
                formula=(
                    f"{out_mult} * 2 * (B / {dp_batch_div}) * S * H_q * {d_h} *"
                    " D / TP"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="Projection Weights Read (Fwd + Bwd)",
                formula=(
                    f"D * ((2 + {qkv_remat}) * ({q_mult} * H_q + {kv_mult} *"
                    f" {h_kv}) + (2 + {out_remat}) * H_q) * {d_h} *"
                    " bytes_weight_read / TP"),
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="Projection Weight Gradients Write",
                formula=f"({param_elems}) * bytes_grad",
                dtype=ctx.grad_dtype,
                tensor_class="gradient",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="Saved Activations Stash (Fwd Write + Bwd Read)",
                formula=(f"2 * ({stash_elems_expr}) * bytes_act"
                         if stash_parts else "0"),
                dtype=ctx.act_dtype,
                tensor_class="activation_stash",
                op_kind="attention",
            ),
            MemoryTerm(
                name="Per-Kernel Intermediate Activations Read/Write",
                formula=
                (f"4 * ((B / {sp_batch_div}) * S * D + (B / {dp_batch_div}) *"
                 f" S * ({q_mult} * H_q + {kv_mult} * {h_kv}) * {d_h} / TP) *"
                 " bytes_act"),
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
                formula=(
                    f"4 * (B / {dp_batch_div}) * S * (D + (H_q + {kv_mult} *"
                    f" {h_kv}) * {d_h} / TP) * bytes_act"),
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
                formula=f"4 * ({h_kv} / TP) * ceil(S / {blk}) * 4",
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

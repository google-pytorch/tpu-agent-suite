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
"""DeepSeek Sparse Attention (DSA) Lightning Indexer component."""

from __future__ import annotations

from core.types import (CommTerm, ComponentContext, ComponentOutput,
                        ComputeTerm, MemoryTerm, OpDescriptor, TensorRef,
                        chain_comm_ops, dtype_to_bytes,
                        make_comm_ops_from_terms, make_mxu_op, make_vpu_op)

COMPONENT_ID = "attention/dsa_indexer"
DEFAULT_CATEGORY = "Attention"


def _indexer_proj_pipe(ctx: ComponentContext) -> str:
    """Resolves MXU pipe for W_q_idx and W_k_idx (default BF16 MXU unless w8a8 fp8 requested)."""
    explicit = ctx.param("indexer_proj_dtype")
    if explicit is not None:
        if (str(explicit).strip().lower() == "fp8"
                and dtype_to_bytes(ctx.act_dtype) <= 1.0):
            return "Peak_MXU_FP8"
        return "Peak_MXU_BF16"
    return "Peak_MXU_BF16"


def _indexer_qk_pipe(ctx: ComponentContext) -> str:
    """Resolves MXU pipe for Q_idx @ K_idx^T (default FP8 MXU)."""
    qk_dt = str(ctx.param("indexer_qk_dtype", "fp8")).strip().lower()
    return "Peak_MXU_FP8" if qk_dt == "fp8" else "Peak_MXU_BF16"


def _cp_comm_terms(
    ctx: ComponentContext,
    t_local_expr: str,
    tok_sym: str,
    idx_cache_bytes_expr: str,
) -> list[CommTerm]:
    """Builds DCP candidate-gather and PCP K-cache collectives when active."""
    terms: list[CommTerm] = []
    dcp = float(ctx.sym("DCP", 1))
    pcp = float(ctx.sym("PCP", 1)) if ctx.regime == "prefill" else 1.0
    dcp_pipe = str(ctx.param("dcp_comm_pipe", "BW_ICI"))
    pcp_pipe = str(ctx.param("pcp_comm_pipe", "BW_ICI"))
    if dcp > 1.0:
        if ctx.conventions.dcp_indexer_gather == "single_ag":
            terms.append(
                CommTerm(
                    name="DCP Indexer Candidate Gather (single_ag)",
                    collective_type="AllGather",
                    axis="DCP",
                    volume_formula=f"({t_local_expr}) * (K_idx + 1) * DCP * 4",
                    pipe=dcp_pipe,
                    comm_group="cp",
                    dtype="fp32",
                    num_calls=1.0,
                ))
        else:
            terms.append(
                CommTerm(
                    name="DCP Indexer Candidate Gather (two_ag)",
                    collective_type="AllGather",
                    axis="DCP",
                    volume_formula=f"({t_local_expr}) * K_idx * DCP * 4",
                    pipe=dcp_pipe,
                    comm_group="cp",
                    dtype="fp32",
                    num_calls=2.0,
                ))
    if pcp > 1.0:
        if ctx.conventions.pcp_kv_strategy == "ring":
            terms.append(
                CommTerm(
                    name="PCP Indexer K Ring",
                    collective_type="AllGather",
                    axis="PCP",
                    volume_formula=(
                        f"(B / Attn_DP) * S * {idx_cache_bytes_expr}"),
                    pipe=pcp_pipe,
                    comm_group="cp",
                    dtype="fp8",
                ))
        else:
            terms.append(
                CommTerm(
                    name="PCP Indexer K AllGather",
                    collective_type="AllGather",
                    axis="PCP",
                    volume_formula=(
                        f"(B / Attn_DP) * {tok_sym} * {idx_cache_bytes_expr}"),
                    pipe=pcp_pipe,
                    comm_group="cp",
                    dtype="fp8",
                ))
    return terms


def _build_forward_indexer(
    ctx: ComponentContext,
    regime: str,
) -> ComponentOutput:
    """Builds prefill or decode DSA Lightning Indexer terms."""
    q_src = "D_cq" if float(ctx.sym("D_cq", 0)) > 0.0 else "D"
    proj_pipe = _indexer_proj_pipe(ctx)
    qk_pipe = _indexer_qk_pipe(ctx)
    idx_cache_bpt = float(ctx.param("indexer_cache_bytes_per_token", 132.0))
    idx_qk_bpt = float(
        ctx.param("indexer_qk_bytes_per_token", float(ctx.sym("D_idx", 128))))
    idx_write_dt = str(ctx.param("indexer_write_dtype", "fp8")).strip().lower()
    idx_write_bytes = dtype_to_bytes(idx_write_dt)
    proj_w_bytes = (1.0 if proj_pipe == "Peak_MXU_FP8" else dtype_to_bytes(
        str(ctx.param("indexer_proj_weight_dtype", ctx.weight_read_dtype))))
    w_proj_bytes = dtype_to_bytes(
        str(ctx.param("indexer_w_proj_dtype", "bf16")))

    dcp = float(ctx.sym("DCP", 1))
    tok_sym = ctx.active_tok_sym()
    tok_expr = ctx.active_tok_expr()
    t_local = f"(B / Attn_DP) * {tok_expr}"
    kv_res_div = ctx.cp_kv_res_div()

    if regime == "prefill":
        kv_prefix_val = float(ctx.sym("kv_prefix", 0.0))
        if ctx.conventions.causal_attention:
            if kv_prefix_val > 0.0 or tok_sym == "S_q":
                s_scan_base = "(kv_prefix + 0.5 * S_q)"
            else:
                s_scan_base = "(0.5 * S)"
        else:
            s_scan_base = "S"
        # Prefill reads existing prefix cache + writes S_q new entries
        if kv_prefix_val > 0.0:
            s_read_base = "kv_prefix"
        elif not ctx.conventions.causal_attention and tok_sym == "S_q":
            s_read_base = "S"
        else:
            s_read_base = "0"
    else:
        s_scan_base = "S"
        s_read_base = "S"

    s_scan = f"{s_scan_base} / DCP" if dcp > 1.0 else s_scan_base

    fused_scores = bool(
        ctx.param("indexer_fused_scores",
                  ctx.conventions.indexer_fused_scores))
    dcp_merge_flops = f" + ({t_local}) * DCP * K_idx" if dcp > 1.0 else ""

    compute_terms = [
        ComputeTerm(
            name="DSA Indexer Q Projection (W_q_idx)",
            formula=f"2 * ({t_local}) * {q_src} * H_idx * D_idx",
            pipe=proj_pipe,
            op_kind="matmul",
            contraction_dim_formula=q_src,
        ),
        ComputeTerm(
            name="DSA Indexer K Projection (W_k_idx)",
            formula=f"2 * ({t_local}) * D * D_idx",
            pipe=proj_pipe,
            op_kind="matmul",
            contraction_dim_formula="D",
        ),
        ComputeTerm(
            name="DSA Indexer Head Weights Projection (w_proj)",
            formula=f"2 * ({t_local}) * D * H_idx",
            pipe="Peak_MXU_BF16",
            op_kind="matmul",
            contraction_dim_formula="D",
        ),
        ComputeTerm(
            name="DSA Indexer FP8 Logits Matmul (Q_idx @ K_idx^T)",
            formula=(
                f"2 * ({t_local}) * H_idx * max(D_idx, MXU_DIM) * ({s_scan})"),
            pipe=qk_pipe,
            op_kind="attention",
            contraction_dim_formula="max(D_idx, MXU_DIM)",
        ),
        ComputeTerm(
            name="DSA Indexer Head-Weighted Score Aggregation",
            formula=f"2 * ({t_local}) * ({s_scan}) * max(H_idx, MXU_DIM)",
            pipe="Peak_MXU_BF16",
            op_kind="attention",
            contraction_dim_formula="max(H_idx, MXU_DIM)",
        ),
        ComputeTerm(
            name="DSA Indexer Top-K Selection",
            formula=f"({t_local}) * ({s_scan}){dcp_merge_flops}",
            pipe=ctx.vpu_pipe("bf16"),
            op_kind="router",
        ),
    ]

    qk_w_formula = (
        f"(({q_src} * H_idx * D_idx + D * D_idx) * {proj_w_bytes:g}"
        f" + D * H_idx * {w_proj_bytes:g})")
    mem_terms = [
        MemoryTerm(
            name=
            "DSA Indexer Projection Weights Read (W_q_idx, W_k_idx, w_proj)",
            formula=qk_w_formula,
            dtype="bf16" if proj_w_bytes >= 2.0 else "fp8",
            tensor_class="weight",
            op_kind="matmul",
        ),
    ]
    if idx_write_bytes > 1.0:
        mem_terms.extend([
            MemoryTerm(
                name="DSA Indexer K Cache Write",
                formula=f"({t_local}) * D_idx * 1",
                dtype="fp8",
                tensor_class="kv_cache",
                op_kind="attention",
            ),
            MemoryTerm(
                name="DSA Indexer K Cache Write (Cast/Write Excess)",
                formula=f"({t_local}) * D_idx * {idx_write_bytes - 1.0:g}",
                dtype=idx_write_dt,
                tensor_class="activation",
                op_kind="attention",
            ),
        ])
    else:
        mem_terms.append(
            MemoryTerm(
                name="DSA Indexer K Cache Write",
                formula=f"({t_local}) * D_idx * {idx_write_bytes:g}",
                dtype=idx_write_dt,
                tensor_class="kv_cache",
                op_kind="attention",
            ))
    if s_read_base != "0":
        mem_terms.append(
            MemoryTerm(
                name="DSA Indexer K Cache Read (Full Context)",
                formula=(f"(B / Attn_DP) * ({s_read_base}) *"
                         f" {idx_qk_bpt:g}{kv_res_div}"),
                dtype="fp8",
                tensor_class="kv_cache",
                op_kind="attention",
            ))

    score_spill_expr = ("" if fused_scores else f" + 2 * ({s_scan}) * 2")
    mem_terms.append(
        MemoryTerm(
            name="DSA Indexer Intermediates, Score Spill & Top-K Indices",
            formula=
            (f"({t_local}) * ((({q_src} + 2 * D + H_idx * D_idx) * bytes_act)"
             f" + H_idx * 2 + K_idx * 4{score_spill_expr})"),
            dtype=ctx.act_dtype,
            tensor_class="activation",
            op_kind="attention",
        ))

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or f"DSA Lightning Indexer ({regime.title()})",
        category=DEFAULT_CATEGORY,
        regime="decode" if regime == "decode" else "prefill",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=compute_terms,
        memory_terms=mem_terms,
        comm_terms=_cp_comm_terms(ctx, t_local, tok_sym, f"{idx_qk_bpt:g}"),
        weight_bytes_formula=qk_w_formula,
        kv_cache_bytes_formula=(
            f"(B / Attn_DP) * S * {idx_cache_bpt:g}{kv_res_div}"),
    )
    evaluated = ctx.evaluate(out)

    b_loc = float(ctx.sym("B", 1.0)) / max(float(ctx.sym("Attn_DP", 1.0)), 1.0)
    s_total = float(ctx.sym("S", 1.0))
    s_q_val = float(ctx.sym("S_q", s_total if regime == "prefill" else 1.0))
    kv_p_val = float(ctx.sym("kv_prefix", 0.0)) if regime == "prefill" else 0.0
    pcp = float(ctx.sym("PCP", 1.0)) if regime == "prefill" else 1.0
    ring_pcp = pcp > 1.0 and ctx.conventions.pcp_kv_strategy == "ring"
    t_val = b_loc * (s_q_val / max(pcp, 1.0))
    q_dim = float(ctx.sym(q_src, 2048.0))
    d_dim = float(ctx.sym("D", 6144.0))
    h_idx = float(ctx.sym("H_idx", 32.0))
    d_idx = float(ctx.sym("D_idx", 128.0))
    k_idx = float(ctx.sym("K_idx", 2048.0))
    b_act = float(ctx.sym("bytes_act", 2.0))
    s_scan_val = ((kv_p_val + 0.5 * s_q_val) if
                  (regime == "prefill" and ctx.conventions.causal_attention)
                  else s_total) / (dcp if dcp > 1.0 else 1.0)
    s_scan_val = max(1.0, s_scan_val)
    cp_div_val = (dcp if dcp > 1.0 else 1.0) * (pcp if ring_pcp else 1.0)
    if regime == "decode":
        s_read_val = s_total
    elif kv_p_val > 0.0:
        s_read_val = kv_p_val
    elif not ctx.conventions.causal_attention and s_q_val != s_total:
        s_read_val = s_total
    else:
        s_read_val = 0.0

    mxu_dim = float(ctx.sym("MXU_DIM", 128.0))
    comm_ops = make_comm_ops_from_terms(evaluated.comm_terms,
                                        component_id=COMPONENT_ID)
    pcp_comms = [op for op in comm_ops if op.comm_axis == "PCP"]
    dcp_comms = [op for op in comm_ops if op.comm_axis == "DCP"]

    proj_dt = "fp8" if proj_pipe == "Peak_MXU_FP8" else "bf16"
    q_in_tensor = "mla_c_q" if q_src == "D_cq" else "attn_in_norm"
    score_bytes = 0.0 if fused_scores else t_val * s_scan_val * 2.0

    qk_k_in_name = chain_comm_ops(
        pcp_comms,
        start_name="dsa_k_written",
        mid_prefix="dsa_k_pcp",
        size_bytes=t_val * d_idx * 1.0,
        dtype="fp8",
        tensor_class="kv_cache",
    )

    topk_in_name = chain_comm_ops(
        dcp_comms,
        start_name="dsa_scores",
        mid_prefix="dsa_scores_dcp",
        size_bytes=score_bytes,
        dtype="bf16",
    )
    ops: list[OpDescriptor] = [
        make_mxu_op(
            ctx,
            "DSA Indexer: Q Proj",
            m=t_val,
            k=q_dim,
            n=h_idx * d_idx,
            pipe=proj_pipe,
            dtype_a=proj_dt,
            dtype_b=proj_dt,
            act_bytes=t_val * (q_dim + h_idx * d_idx) * b_act,
            weight_read_bytes=q_dim * h_idx * d_idx * proj_w_bytes,
            weight_resident_bytes=q_dim * h_idx * d_idx * proj_w_bytes,
            op_id=f"{COMPONENT_ID}::q_proj",
            component_id=COMPONENT_ID,
            inputs=(TensorRef(q_in_tensor, t_val * q_dim * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef("dsa_q", t_val * h_idx * d_idx * b_act,
                               ctx.act_dtype), ),
        ),
        make_mxu_op(
            ctx,
            "DSA Indexer: K Proj",
            m=t_val,
            k=d_dim,
            n=d_idx,
            pipe=proj_pipe,
            dtype_a=proj_dt,
            dtype_b=proj_dt,
            act_bytes=t_val * (d_dim + d_idx) * b_act,
            weight_read_bytes=d_dim * d_idx * proj_w_bytes,
            weight_resident_bytes=d_dim * d_idx * proj_w_bytes,
            op_id=f"{COMPONENT_ID}::k_proj",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("attn_in_norm", t_val * d_dim * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef("dsa_k", t_val * d_idx * b_act,
                               ctx.act_dtype), ),
        ),
        make_mxu_op(
            ctx,
            "DSA Indexer: Weights Proj",
            m=t_val,
            k=d_dim,
            n=h_idx,
            pipe="Peak_MXU_BF16",
            dtype_a="bf16",
            dtype_b="bf16",
            act_bytes=t_val * d_dim * b_act + t_val * h_idx * 2.0,
            weight_read_bytes=d_dim * h_idx * w_proj_bytes,
            weight_resident_bytes=d_dim * h_idx * w_proj_bytes,
            op_id=f"{COMPONENT_ID}::weights_proj",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("attn_in_norm", t_val * d_dim * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef("dsa_weights", t_val * h_idx * 2.0, "bf16"), ),
        ),
        make_vpu_op(
            ctx,
            "DSA Indexer: K Cache Write",
            elems=t_val * d_idx,
            flops=0.0,
            dtype_a=str(ctx.param("indexer_write_dtype", ctx.kv_write_dtype)),
            dtype_b="fp8",
            act_bytes=t_val * d_idx * max(0.0, idx_write_bytes - 1.0),
            kv_read_bytes=t_val * d_idx * min(idx_write_bytes, 1.0),
            op_id=f"{COMPONENT_ID}::k_cache_write",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("dsa_k", 0.0, ctx.act_dtype), ),
            outputs=(TensorRef("dsa_k_written",
                               0.0,
                               "fp8",
                               tensor_class="kv_cache"), ),
        ),
        make_mxu_op(
            ctx,
            "DSA Indexer: QK",
            batch=h_idx,
            m=t_val,
            k=max(d_idx, mxu_dim),
            n=s_scan_val,
            pipe=qk_pipe,
            op_kind="attention",
            dtype_a="fp8" if qk_pipe == "Peak_MXU_FP8" else "bf16",
            dtype_b="fp8",
            act_bytes=t_val * h_idx * d_idx * 1.0,
            kv_read_bytes=(b_loc * s_read_val * idx_qk_bpt /
                           cp_div_val) if s_read_val > 0 else 0.0,
            kv_resident_bytes=evaluated.kv_cache_bytes,
            op_id=f"{COMPONENT_ID}::qk",
            component_id=COMPONENT_ID,
            inputs=(
                TensorRef("dsa_q", t_val * h_idx * d_idx * 1.0, "fp8"),
                TensorRef(qk_k_in_name, 0.0, "fp8", tensor_class="kv_cache"),
            ),
            outputs=(TensorRef("dsa_logits", 0.0, "bf16"), ),
        ),
        make_mxu_op(
            ctx,
            "DSA Indexer: Weighted Sum",
            batch=1.0,
            m=t_val,
            k=max(h_idx, mxu_dim),
            n=s_scan_val,
            pipe="Peak_MXU_BF16",
            op_kind="attention",
            dtype_a="bf16",
            dtype_b="bf16",
            act_bytes=score_bytes,
            vmem_fusible=True,
            op_id=f"{COMPONENT_ID}::weighted_sum",
            component_id=COMPONENT_ID,
            inputs=(
                TensorRef("dsa_logits", 0.0, "bf16"),
                TensorRef("dsa_weights", 0.0, "bf16"),
            ),
            outputs=(TensorRef("dsa_scores", score_bytes, "bf16"), ),
        ),
        make_vpu_op(
            ctx,
            "DSA Indexer: TopK",
            elems=t_val * s_scan_val,
            flops=t_val * (s_scan_val + (dcp * k_idx if dcp > 1.0 else 0.0)),
            pipe=ctx.vpu_pipe("bf16"),
            dtype_a="bf16",
            dtype_b="int32",
            act_bytes=t_val * k_idx * 4.0 + score_bytes,
            op_id=f"{COMPONENT_ID}::topk",
            component_id=COMPONENT_ID,
            inputs=(TensorRef(topk_in_name, score_bytes, "bf16"), ),
            outputs=(TensorRef("dsa_topk_indices", t_val * k_idx * 4.0,
                               "int32"), ),
        ),
    ]
    ops.extend(comm_ops)
    evaluated.op_descriptors = ops
    return evaluated


def compute_prefill(ctx: ComponentContext) -> ComponentOutput:
    """Prefill DSA Lightning Indexer."""
    return _build_forward_indexer(ctx, "prefill")


def compute_decode(ctx: ComponentContext) -> ComponentOutput:
    """Decode DSA Lightning Indexer."""
    return _build_forward_indexer(ctx, "decode")


def compute_training(ctx: ComponentContext) -> ComponentOutput:
    """Training DSA Lightning Indexer (detached index selection forward pass + proj bwd)."""
    q_src = "D_cq" if float(ctx.sym("D_cq", 0)) > 0.0 else "D"
    dp_batch_div = "(DP * EP * FSDP * CP)"
    param_elems = f"({q_src} * H_idx * D_idx + D * D_idx + D * H_idx) / TP"
    ag_calls = ctx.fsdp_ag_calls()
    causal_mult = "0.5 * " if ctx.conventions.causal_attention else ""

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "DSA Lightning Indexer (Training)",
        category=DEFAULT_CATEGORY,
        regime="training",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name="DSA Indexer Projections Fwd + Bwd (3x)",
                formula=(
                    f"6 * (B / {dp_batch_div}) * S *"
                    f" ({q_src} * H_idx * D_idx + D * (D_idx + H_idx)) / TP"),
                pipe="Peak_MXU_BF16",
                op_kind="matmul",
            ),
            ComputeTerm(
                name="DSA Indexer Logits & Weighted Aggregation",
                formula=(
                    f"{causal_mult}4 * (B / {dp_batch_div}) * S * S *"
                    " (H_idx * max(D_idx, MXU_DIM) + max(H_idx, MXU_DIM)) / TP"
                ),
                pipe="Peak_MXU_FP8",
                op_kind="attention",
                contraction_dim_formula="MXU_DIM",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="DSA Indexer Weights Read & Gradients Write",
                formula=
                f"({param_elems}) * (2 * bytes_weight_read + bytes_grad)",
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="DSA Indexer Activations & Top-K Indices",
                formula=(
                    f"2 * (B / {dp_batch_div}) * S * (D + H_idx * D_idx / TP"
                    " + K_idx) * bytes_act"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="attention",
            ),
        ],
        comm_terms=[
            CommTerm(
                name="DSA Indexer Weights FSDP AllGather",
                collective_type="AllGather",
                axis="FSDP",
                volume_formula=f"({param_elems}) * bytes_fsdp_ag",
                comm_group="fsdp",
                dtype=ctx.fsdp_ag_dtype,
                num_calls=ag_calls,
            ),
            CommTerm(
                name="DSA Indexer Weight Gradients FSDP ReduceScatter",
                collective_type="ReduceScatter",
                axis="FSDP",
                volume_formula=f"({param_elems}) * bytes_fsdp_rs",
                comm_group="fsdp",
                dtype=ctx.fsdp_rs_dtype,
                num_calls=1.0,
            ),
            *ctx.dp_grad_allreduce(
                "DSA Indexer Weight Gradients DP AllReduce",
                f"({param_elems}) / FSDP",
            ),
        ],
        weight_bytes_formula=f"({param_elems}) * bytes_weight / FSDP",
    )
    return ctx.evaluate(out)


def compute_component(ctx: ComponentContext) -> ComponentOutput:
    """Dispatches DSA Lightning Indexer evaluation by execution regime."""
    if ctx.regime == "decode":
        return compute_decode(ctx)
    if ctx.regime == "training":
        return compute_training(ctx)
    return compute_prefill(ctx)

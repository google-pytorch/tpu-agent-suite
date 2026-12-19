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
"""Gated DeltaNet (GDN) Linear Attention component (QKV+ZBA proj, Conv1D, Recurrent Scan, O proj)."""

from __future__ import annotations

from core.types import (CommTerm, ComponentContext, ComponentOutput,
                        ComputeTerm, MemoryTerm, OpDescriptor, TensorRef,
                        chain_comm_ops, dtype_to_bytes,
                        make_comm_ops_from_terms, make_fused_op, make_mxu_op,
                        make_vpu_op)

COMPONENT_ID = "attention/gdn"
DEFAULT_CATEGORY = "Attention"


# First-principles Gated DeltaNet per-token VPU FLOPs (per sequence, before TP):
#   - State decay (g_t * S_{t-1}):             H_v_lin * D_k_lin * D_v_lin
#   - State add (S_{t-1} + state_update):      H_v_lin * D_k_lin * D_v_lin
#   - Delta (v_t - kv_mem_t):                  H_v_lin * D_v_lin
#   - Scaled delta (delta_t * beta_t):         H_v_lin * D_v_lin
#   - L2 norm Q and K (2 * 3 FLOPs/elem):      6 * H_k_lin * D_k_lin
#   - Sigmoid beta gate:                       H_v_lin
def _recurrence_vpu_per_tok_expr(hk_loc: str, hv_loc: str) -> str:
    """Returns per-token VPU FLOPs expression for GDN core recurrence."""
    return (f"(2 * {hv_loc} * D_k_lin * D_v_lin"
            f" + 2 * {hv_loc} * D_v_lin"
            f" + 6 * {hk_loc} * D_k_lin"
            f" + {hv_loc})")


_RECURRENCE_VPU_PER_TOK = _recurrence_vpu_per_tok_expr("H_k_lin", "H_v_lin")


def _recurrence_pipes(ctx: ComponentContext) -> tuple[str, str]:
    """Returns (mxu_pipe, vpu_pipe) for GDN core recurrent state ops."""
    state_dt = ctx.conventions.linear_attention_state_dtype
    mxu_pipe = ("Peak_MXU_FP8"
                if dtype_to_bytes(state_dt) <= 1.0 else "Peak_MXU_BF16")
    vpu_pipe = ctx.vpu_pipe(state_dt)
    return mxu_pipe, vpu_pipe


def _proj_dim_expr(ctx: ComponentContext) -> str:
    # Q, K: 2 * H_k_lin * D_k_lin; V: H_v_lin * D_v_lin; Output O: H_v_lin * D_v_lin
    # Optional Output Gate Z: H_v_lin * D_v_lin when linear_attention_output_gate is True
    # Beta & Alpha scalar-per-value-head gates: 2 * H_v_lin
    # (https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json)
    gate_mul = "3" if ctx.conventions.linear_attention_output_gate else "2"
    return (
        f"(2 * H_k_lin * D_k_lin + {gate_mul} * H_v_lin * D_v_lin + 2 * H_v_lin)"
    )


def _local_dim_exprs(
    ctx: ComponentContext,
    head_div: str,
) -> tuple[str, str, str, str]:
    """Returns per-rank (hk_loc, hv_loc, local_proj_dim, local_conv_dim) formulas.

    When ``head_div`` (e.g., ``TP * PCP`` under ``PCP > 1``) exceeds ``H_k_lin``
    or ``H_v_lin``, heads are replicated across ranks so each rank retains at
    least one full head rather than creating fractional sub-1 head counts
    (mirroring GQA's ``max(H_kv / TP, 1)`` KV-head replication pattern).
    """
    hk_loc = f"max(H_k_lin / {head_div}, 1)"
    hv_loc = f"max(H_v_lin / {head_div}, 1)"
    gate_mul = "3" if ctx.conventions.linear_attention_output_gate else "2"
    local_proj_dim = (
        f"(2 * {hk_loc} * D_k_lin + {gate_mul} * {hv_loc} * D_v_lin"
        f" + 2 * {hv_loc})")
    local_conv_dim = f"(2 * {hk_loc} * D_k_lin + {hv_loc} * D_v_lin)"
    return hk_loc, hv_loc, local_proj_dim, local_conv_dim


def _gdn_cp_collectives(ctx: ComponentContext) -> list[CommTerm]:
    """Builds PCP collectives for GDN linear attention during prefill.

    GDN's recurrent state scan is sequential along the sequence dimension, so
    under prefill context parallelism (PCP > 1) each rank gathers the full
    sequence activations across PCP to execute head/channel-parallel over
    ``TP * PCP`` inside GDN, then reduces and re-scatters the output projection
    back along the sequence dimension across PCP.
    """
    pcp = float(ctx.sym("PCP", 1.0)) if ctx.regime == "prefill" else 1.0
    if pcp <= 1.0:
        return []
    tok_sym = ctx.active_tok_sym()
    pcp_pipe = str(ctx.param("pcp_comm_pipe", "BW_ICI"))
    # Partial-sum output reduction accumulates in at least bf16 (2 bytes) even
    # when forward activations are fp8, while never narrowing wider dtypes.
    rs_uses_act = dtype_to_bytes(ctx.act_dtype) >= 2.0
    rs_dtype = ctx.act_dtype if rs_uses_act else "bf16"
    rs_bytes = "bytes_act" if rs_uses_act else "2"
    return [
        CommTerm(
            name="GDN PCP Activation AllGather",
            collective_type="AllGather",
            axis="PCP",
            volume_formula=f"(B / Attn_DP) * {tok_sym} * D * bytes_act",
            pipe=pcp_pipe,
            comm_group="cp",
            dtype=ctx.act_dtype,
        ),
        CommTerm(
            name="GDN PCP Output ReduceScatter",
            collective_type="ReduceScatter",
            axis="PCP",
            volume_formula=f"(B / Attn_DP) * {tok_sym} * D * {rs_bytes}",
            pipe=pcp_pipe,
            comm_group="cp",
            dtype=rs_dtype,
        ),
    ]


def compute_prefill(ctx: ComponentContext) -> ComponentOutput:
    """Prefill: Linear projections + Short Conv1D + Chunked Scan (or opt-in non-chunked kernel).

    By default (``gdn_non_chunked_prefill=False``), models the chunked
    WY-representation parallel scan (``4 *`` MXU FLOPs per state element,
    matching ``gdn.md`` and ``compute_training``). When
    ``gdn_non_chunked_prefill=True``, models the non-chunked per-token core
    recurrent kernel (3 state matmuls on MXU + per-token state
    decay/add/delta/beta/norm on VPU).
    """
    kv_pref = float(ctx.sym("kv_prefix", 0.0))
    pcp = float(ctx.sym("PCP", 1.0)) if ctx.regime == "prefill" else 1.0
    tok_sym = ctx.active_tok_sym()
    tok_expr = ctx.active_tok_expr()
    # Under PCP > 1, PCP Activation AllGather + Output ReduceScatter convert
    # sequence sharding into head/channel sharding (TP * PCP) over full tok_sym.
    gdn_tok_expr = tok_sym if pcp > 1.0 else tok_expr
    head_div = "(TP * PCP)" if pcp > 1.0 else "TP"
    hk_loc, hv_loc, local_proj_dim, local_conv_dim = _local_dim_exprs(
        ctx, head_div)
    rec_vpu_per_tok = _recurrence_vpu_per_tok_expr(hk_loc, hv_loc)
    state_mult = "2 * " if kv_pref > 0.0 else ""
    rec_mxu_pipe, rec_vpu_pipe = _recurrence_pipes(ctx)
    conv_vpu_pipe = ctx.vpu_pipe(ctx.act_dtype)
    non_chunked = bool(ctx.conventions.gdn_non_chunked_prefill)
    comm_terms = _gdn_cp_collectives(ctx)
    comm_terms.extend(
        ctx.tp_collectives("GDN Output", f"(B / Attn_DP) * {tok_expr} * D"))

    compute_terms = [
        ComputeTerm(
            name="GDN Linear Projections (Q, K, V, Gate, Output)",
            formula=(
                f"2 * (B / Attn_DP) * {gdn_tok_expr} * D * {local_proj_dim}"),
            pipe=ctx.proj_compute_pipe,
            op_kind="matmul",
        ),
        # D: depthwise conv = 1 multiply-accumulate (2 FLOPs) per channel per
        # tap.
        ComputeTerm(
            name="GDN Causal Depthwise Short Conv1D",
            formula=
            (f"2 * (B / Attn_DP) * {gdn_tok_expr} * {local_conv_dim} * K_conv"
             ),
            pipe=conv_vpu_pipe,
            op_kind="elementwise",
        ),
    ]
    if non_chunked:
        # ASSUMPTION: Opt-in non-chunked per-token serving prefill applies the
        # decode core recurrent kernel across every active prefill token.
        # Because MM2 (k @ delta^T, a rank-1 outer product update) is batched
        # with MM1 (k @ S) and MM3 (q @ S) inside the fused state-update kernel,
        # all three matmuls are grouped as n_mat=3 with
        # contraction_dim_formula="D_k_lin" rather than priced as an independent
        # k=1 GEMM under MXU contraction-padding / half-rate rules.
        compute_terms.extend([
            ComputeTerm(
                name=
                "GDN Core Recurrent Kernel MXU (MM1: k@S, MM2: k@delta^T, MM3: q@S)",
                formula=(
                    f"6 * (B / Attn_DP) * {gdn_tok_expr} * {hv_loc} * D_k_lin *"
                    " D_v_lin"),
                pipe=rec_mxu_pipe,
                op_kind="attention",
                contraction_dim_formula="D_k_lin",
            ),
            # Non-chunked per-token VPU recurrence: state decay, state add,
            # delta, beta scale, sigmoid beta gate, and L2 norm on Q/K.
            ComputeTerm(
                name=
                "GDN Core Recurrent Kernel VPU (Decay, Add, Delta, Beta, L2 Norm)",
                formula=(
                    f"(B / Attn_DP) * {gdn_tok_expr} * {rec_vpu_per_tok}"),
                pipe=rec_vpu_pipe,
                op_kind="elementwise",
            ),
        ])
    else:
        compute_terms.append(
            ComputeTerm(
                name="GDN Chunked Recurrent State Scan (Chunk Matmuls)",
                formula=(
                    f"4 * (B / Attn_DP) * {gdn_tok_expr} * {hv_loc} * D_k_lin *"
                    " D_v_lin"),
                pipe=rec_mxu_pipe,
                op_kind="attention",
                contraction_dim_formula="D_k_lin",
            ))

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Gated DeltaNet Linear Attention (Prefill)",
        category=DEFAULT_CATEGORY,
        regime="prefill",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=compute_terms,
        memory_terms=[
            MemoryTerm(
                name="GDN Projection & Conv Weights Read",
                formula=(f"(D * {local_proj_dim} + {local_conv_dim} * K_conv)"
                         " * bytes_weight_read"),
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="GDN Recurrent State & Conv State Write to HBM",
                formula=(f"{state_mult}(B / Attn_DP) * ({hv_loc} * D_k_lin *"
                         f" D_v_lin + {local_conv_dim} * max(0, K_conv - 1)) *"
                         " bytes_linear_state"),
                dtype=ctx.conventions.linear_attention_state_dtype,
                tensor_class="kv_cache",
                op_kind="attention",
            ),
            MemoryTerm(
                name="GDN Per-Kernel Intermediate Activations Read/Write",
                formula=(f"2 * (B / Attn_DP) * {gdn_tok_expr} *"
                         f" (D + {local_proj_dim}) * bytes_act"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ),
        ],
        comm_terms=comm_terms,
        weight_bytes_formula=f"D * {local_proj_dim} * bytes_weight / FSDP",
        kv_cache_bytes_formula=(
            f"(B / Attn_DP) * ({hv_loc} * D_k_lin * D_v_lin +"
            f" {local_conv_dim} * max(0, K_conv - 1)) * bytes_linear_state"),
    )
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_gdn_op_descriptors(ctx, evaluated)
    return evaluated


def compute_decode(ctx: ComponentContext) -> ComponentOutput:
    """Decode (S_q = 1): O(1) recurrent state [H_v_lin, D_k_lin, D_v_lin] read & rank-1 update."""
    hk_loc, hv_loc, local_proj_dim, local_conv_dim = _local_dim_exprs(
        ctx, "TP")
    rec_vpu_per_tok = _recurrence_vpu_per_tok_expr(hk_loc, hv_loc)
    rec_mxu_pipe, rec_vpu_pipe = _recurrence_pipes(ctx)
    conv_vpu_pipe = ctx.vpu_pipe(ctx.act_dtype)
    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Gated DeltaNet Linear Attention (Decode)",
        category=DEFAULT_CATEGORY,
        regime="decode",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name="GDN Linear Projections (S_q = 1)",
                formula=f"2 * (B / Attn_DP) * S_q * D * {local_proj_dim}",
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
            ComputeTerm(
                name="GDN Causal Depthwise Short Conv1D",
                formula=(
                    f"2 * (B / Attn_DP) * S_q * {local_conv_dim} * K_conv"),
                pipe=conv_vpu_pipe,
                op_kind="elementwise",
            ),
            # ASSUMPTION: MM2 (k @ delta^T, a rank-1 outer product update) is
            # batched with MM1 (k @ S) and MM3 (q @ S) at
            # contraction_dim_formula="D_k_lin" inside the fused recurrent kernel
            # rather than priced as an independent k=1 GEMM under MXU
            # contraction-padding / half-rate rules.
            ComputeTerm(
                name=
                "GDN Core Recurrent Kernel MXU (MM1: k@S, MM2: k@delta^T, MM3: q@S)",
                formula=(
                    f"6 * (B / Attn_DP) * S_q * {hv_loc} * D_k_lin * D_v_lin"),
                pipe=rec_mxu_pipe,
                op_kind="attention",
                contraction_dim_formula="D_k_lin",
            ),
            ComputeTerm(
                name=
                "GDN Core Recurrent Kernel VPU (Decay, Add, Delta, Beta, L2 Norm)",
                formula=f"(B / Attn_DP) * S_q * {rec_vpu_per_tok}",
                pipe=rec_vpu_pipe,
                op_kind="elementwise",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="GDN Projection & Conv Weights Read",
                formula=(f"(D * {local_proj_dim} + {local_conv_dim} * K_conv)"
                         " * bytes_weight_read"),
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="GDN Recurrent State & Conv State Read + Write",
                formula=(f"2 * (B / Attn_DP) * ({hv_loc} * D_k_lin * D_v_lin +"
                         f" {local_conv_dim} * max(0, K_conv - 1)) *"
                         " bytes_linear_state"),
                dtype=ctx.conventions.linear_attention_state_dtype,
                tensor_class="kv_cache",
                op_kind="attention",
            ),
            MemoryTerm(
                name="GDN Intermediate Activations Read/Write",
                formula="2 * (B / Attn_DP) * S_q * 2 * D * bytes_act",
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ),
        ],
        comm_terms=ctx.tp_collectives("GDN Output", "(B / Attn_DP) * S_q * D"),
        weight_bytes_formula=f"D * {local_proj_dim} * bytes_weight / FSDP",
        kv_cache_bytes_formula=(
            f"(B / Attn_DP) * ({hv_loc} * D_k_lin * D_v_lin +"
            f" {local_conv_dim} * max(0, K_conv - 1)) * bytes_linear_state"),
    )
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_gdn_op_descriptors(ctx, evaluated)
    return evaluated


def _build_gdn_op_descriptors(
    ctx: ComponentContext,
    evaluated: ComponentOutput,
) -> list[OpDescriptor]:
    """Builds structured per-layer GDN OpDescriptors."""
    b_loc = float(ctx.sym("B", 1.0)) / max(float(ctx.sym("Attn_DP", 1.0)), 1.0)
    pcp = (max(float(ctx.sym("PCP", 1.0)), 1.0)
           if evaluated.regime == "prefill" else 1.0)
    tp = max(float(ctx.sym("TP", 1.0)), 1.0)
    head_sharding = tp * pcp
    s_total = float(ctx.sym("S", 1.0))
    s_q = float(
        ctx.sym("S_q", s_total if evaluated.regime == "prefill" else 1.0))
    t_loc = b_loc * (s_q / pcp)
    t_gdn = b_loc * s_q
    rec_mxu_pipe, rec_vpu_pipe = _recurrence_pipes(ctx)
    conv_vpu_pipe = ctx.vpu_pipe(ctx.act_dtype)
    state_dt = ctx.conventions.linear_attention_state_dtype

    d_dim = float(ctx.sym("D", 4096.0))
    hk = float(ctx.sym("H_k_lin", 16.0))
    hv = float(ctx.sym("H_v_lin", 32.0))
    # Replicate K/Q or V heads across ranks whenever (TP * PCP) exceeds the
    # head count rather than creating fractional sub-1 head counts per rank
    # (e.g., H_k_lin=16 with TP=4, PCP=8 yields 1 replicated K/Q head/rank).
    hk_loc = max(hk / head_sharding, 1.0)
    hv_loc = max(hv / head_sharding, 1.0)
    dk = float(ctx.sym("D_k_lin", 128.0))
    dv = float(ctx.sym("D_v_lin", 128.0))
    k_conv = float(ctx.sym("K_conv", 4.0))
    gate_mult = 2.0 if ctx.conventions.linear_attention_output_gate else 1.0
    in_cols = 2.0 * hk_loc * dk + gate_mult * hv_loc * dv + 2.0 * hv_loc
    out_cols = hv_loc * dv

    b_act = float(ctx.sym("bytes_act", 2.0))
    b_w_read = float(ctx.sym("bytes_weight_read", 2.0))
    b_w_res = float(ctx.sym("bytes_weight", 2.0)) / max(
        float(ctx.sym("FSDP", 1.0)), 1.0)
    b_state = float(ctx.sym("bytes_linear_state", 2.0))
    conv_ch = 2.0 * hk_loc * dk + hv_loc * dv
    state_bytes = b_loc * (hv_loc * dk * dv +
                           conv_ch * max(0.0, k_conv - 1.0)) * b_state

    kv_pref = float(ctx.sym("kv_prefix",
                            0.0)) if evaluated.regime == "prefill" else 0.0
    state_rw_mult = 2.0 if (evaluated.regime == "decode"
                            or kv_pref > 0.0) else 1.0
    comm_ops = make_comm_ops_from_terms(evaluated.comm_terms,
                                        component_id=COMPONENT_ID)
    pre_pcp_comms = [
        op for op in comm_ops
        if op.comm_axis == "PCP" and "AllGather" in op.operator
    ]
    post_pcp_comms = [
        op for op in comm_ops
        if op.comm_axis == "PCP" and op not in pre_pcp_comms
    ]
    tp_comms = [op for op in comm_ops if op.comm_axis == "TP"]
    post_out_comms = [*post_pcp_comms, *tp_comms]
    has_post_out_comm = bool(post_out_comms)

    in_proj_in_name = chain_comm_ops(
        pre_pcp_comms,
        start_name="attn_in_norm",
        mid_prefix="gdn_in_pcp",
        size_bytes=t_gdn * d_dim * b_act,
        in_size_bytes=t_loc * d_dim * b_act,
        dtype=ctx.act_dtype,
    )
    out_proj_out_name = "attn_out_partial" if has_post_out_comm else "attn_out"
    chain_comm_ops(
        post_out_comms,
        start_name="attn_out_partial",
        end_name="attn_out",
        mid_prefix="attn_out_comm",
        size_bytes=t_loc * d_dim * b_act,
        in_size_bytes=(t_gdn if post_pcp_comms else t_loc) * d_dim * b_act,
        dtype=ctx.act_dtype,
        end_is_residual=True,
    )

    non_chunked = (evaluated.regime == "decode"
                   or bool(ctx.conventions.gdn_non_chunked_prefill))
    if non_chunked:
        rec_vpu_flops = t_gdn * (2.0 * hv_loc * dk * dv + 2.0 * hv_loc * dv +
                                 6.0 * hk_loc * dk + hv_loc)
        # ASSUMPTION: MM2 (k @ delta^T, a rank-1 outer product update) is
        # batched with MM1 (k @ S) and MM3 (q @ S) as n_mat=3.0 with k=dk
        # (D_k_lin) inside the fused recurrent kernel rather than treated as
        # a separate k=1 matmul under MXU padding / half-rate rules.
        sub_rec_mxu = make_mxu_op(
            ctx,
            "GDN: Recurrence MXU (MM1+MM2+MM3)",
            batch=hv_loc,
            m=t_gdn,
            k=dk,
            n=dv,
            n_mat=3.0,
            pipe=rec_mxu_pipe,
            op_kind="attention",
            dtype_a=state_dt,
            dtype_b=state_dt,
            act_bytes=2.0 * t_gdn * out_cols * b_act,
            kv_read_bytes=state_rw_mult * state_bytes,
            role="sub",
        )
        sub_rec_vpu = make_vpu_op(
            ctx,
            "GDN: Recurrence VPU (Decay+Add+Delta+Beta+Norm)",
            elems=rec_vpu_flops,
            flops=rec_vpu_flops,
            pipe=rec_vpu_pipe,
            dtype_a=state_dt,
            dtype_b=state_dt,
            act_bytes=0.0,
            role="sub",
        )
        state_rec_ops = make_fused_op(
            "GDN: State Recurrence",
            [sub_rec_mxu, sub_rec_vpu],
            kv_resident_bytes=evaluated.kv_cache_bytes,
            op_id=f"{COMPONENT_ID}::state_recurrence",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("gdn_conv_out", t_gdn * out_cols * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef("gdn_state_out", t_gdn * out_cols * b_act,
                               ctx.act_dtype), ),
        )
    else:
        state_rec_ops = [
            make_mxu_op(
                ctx,
                "GDN: State Recurrence",
                batch=hv_loc,
                m=t_gdn,
                k=dk,
                n=dv,
                n_mat=2.0,
                pipe=rec_mxu_pipe,
                op_kind="attention",
                dtype_a=state_dt,
                dtype_b=state_dt,
                act_bytes=2.0 * t_gdn * out_cols * b_act,
                kv_read_bytes=state_rw_mult * state_bytes,
                kv_resident_bytes=evaluated.kv_cache_bytes,
                op_id=f"{COMPONENT_ID}::state_recurrence",
                component_id=COMPONENT_ID,
                inputs=(TensorRef("gdn_conv_out", t_gdn * out_cols * b_act,
                                  ctx.act_dtype), ),
                outputs=(TensorRef("gdn_state_out", t_gdn * out_cols * b_act,
                                   ctx.act_dtype), ),
            )
        ]

    ops: list[OpDescriptor] = [
        *pre_pcp_comms,
        make_mxu_op(
            ctx,
            "GDN: Input Proj",
            m=t_gdn,
            k=d_dim,
            n=in_cols,
            act_bytes=t_gdn * (d_dim + in_cols) * b_act,
            weight_read_bytes=d_dim * in_cols * b_w_read,
            weight_resident_bytes=d_dim * in_cols * b_w_res,
            op_id=f"{COMPONENT_ID}::in_proj",
            component_id=COMPONENT_ID,
            inputs=(TensorRef(in_proj_in_name, t_gdn * d_dim * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef("gdn_in_proj_out", t_gdn * in_cols * b_act,
                               ctx.act_dtype), ),
        ),
        # short_conv1d has act_bytes=0.0 in the unfused F1 model (folded into
        # adjacent projections), so its TensorRef byte counts mirror the
        # downstream read (out_cols) on input and upstream write (in_cols) on
        # output. This preserves exact unfused F1 parity while ensuring partial
        # fusions ({in_proj, short_conv1d} or {short_conv1d, state_recurrence})
        # still pay the boundary HBM transfer to/from the unfused neighbor.
        make_vpu_op(
            ctx,
            "GDN: Short Conv1D",
            elems=t_gdn * conv_ch,
            flops=2.0 * t_gdn * conv_ch * k_conv,
            pipe=conv_vpu_pipe,
            dtype_a=ctx.act_dtype,
            weight_read_bytes=conv_ch * k_conv * b_w_read,
            act_bytes=0.0,
            op_id=f"{COMPONENT_ID}::short_conv1d",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("gdn_in_proj_out", t_gdn * out_cols * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef("gdn_conv_out", t_gdn * in_cols * b_act,
                               ctx.act_dtype), ),
        ),
        *state_rec_ops,
        make_mxu_op(
            ctx,
            "GDN: Out Proj",
            m=t_gdn,
            k=out_cols,
            n=d_dim,
            act_bytes=t_gdn * (out_cols + d_dim) * b_act,
            weight_read_bytes=out_cols * d_dim * b_w_read,
            weight_resident_bytes=out_cols * d_dim * b_w_res,
            op_id=f"{COMPONENT_ID}::out_proj",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("gdn_state_out", t_gdn * out_cols * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef(
                out_proj_out_name,
                t_gdn * d_dim * b_act,
                ctx.act_dtype,
                is_residual=(not has_post_out_comm),
            ), ),
        ),
    ]
    ops.extend(post_out_comms)
    return ops


def compute_training(ctx: ComponentContext) -> ComponentOutput:
    """Training: Fwd + Bwd projections & chunked scan + FSDP collectives."""
    sp = ctx.conventions.tp_activation_sharding == "sequence_parallel"
    dp_batch_div = "(DP * EP * FSDP * CP)"
    sp_batch_div = "(DP * EP * FSDP * CP * TP)" if sp else dp_batch_div

    proj_dim = _proj_dim_expr(ctx)
    param_elems = f"D * {proj_dim} / TP"
    gdn_remat = 1 if ctx.is_recomputed("gdn_proj",
                                       default_recompute=False) else 0
    gdn_mult = 3 + gdn_remat
    ag_calls = ctx.fsdp_ag_calls()

    stash_parts: list[str] = []
    stash_d = 0
    stash_proj = 0
    if "layer_inputs" not in ctx.conventions.recompute_offloaded_to_host:
        stash_parts.append(f"(B / {sp_batch_div}) * S * D")
        stash_d = 2
    if ctx.conventions.recompute_policy != "full" and ctx.is_stashed_on_device(
            "gdn_proj", default_recompute=False):
        stash_parts.append(f"(B / {dp_batch_div}) * S * {proj_dim} / TP")
        stash_proj = 2
    stash_elems_expr = " + ".join(stash_parts) if stash_parts else "0"
    stash_bytes_formula = (f"({stash_elems_expr}) * bytes_act"
                           if stash_parts else "0")

    d_trans = max(0, 2 * gdn_mult - stash_d)
    proj_trans = max(0, gdn_mult - stash_proj)

    comm_terms: list[CommTerm] = [
        CommTerm(
            name="GDN TP Collectives (Fwd + Bwd)",
            collective_type="AllReduce",
            axis="TP",
            volume_formula=f"2 * (B / {sp_batch_div}) * S * D * bytes_act",
            pipe=ctx.tp_comm_pipe,
            comm_group="tp_ep",
            dtype=ctx.act_dtype,
        ),
        CommTerm(
            name="GDN Weights FSDP AllGather",
            collective_type="AllGather",
            axis="FSDP",
            volume_formula=f"({param_elems}) * bytes_fsdp_ag",
            comm_group="fsdp",
            dtype=ctx.fsdp_ag_dtype,
            num_calls=ag_calls,
        ),
        CommTerm(
            name="GDN Weight Gradients FSDP ReduceScatter",
            collective_type="ReduceScatter",
            axis="FSDP",
            volume_formula=f"({param_elems}) * bytes_fsdp_rs",
            comm_group="fsdp",
            dtype=ctx.fsdp_rs_dtype,
            num_calls=1.0,
        ),
    ]
    comm_terms.extend(
        ctx.dp_grad_allreduce("GDN Weight Gradients DP AllReduce",
                              f"({param_elems}) / FSDP"))

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Gated DeltaNet Linear Attention (Training)",
        category=DEFAULT_CATEGORY,
        regime="training",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name=f"GDN Linear Projections Fwd + Bwd ({gdn_mult}x)",
                formula=
                (f"{gdn_mult} * 2 * (B / {dp_batch_div}) * S * D * {proj_dim}"
                 " / TP"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
            # ASSUMPTION: ~4 FLOPs per (token, value head, D_k, D_v) element for
            # forward chunked delta-rule state update, scaled by gdn_mult (3x or
            # 4x with remat) for forward + backward.
            ComputeTerm(
                name=f"GDN Chunked Scan Fwd + Bwd ({gdn_mult}x)",
                formula=(
                    f"{gdn_mult} * 4 * (B / {dp_batch_div}) * S * H_v_lin *"
                    " D_k_lin * D_v_lin / TP"),
                pipe=ctx.attn_compute_pipe,
                op_kind="attention",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="GDN Weights Read (Fwd + Bwd)",
                formula=(
                    f"(2 + {gdn_remat}) * ({param_elems}) * bytes_weight_read"
                ),
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="GDN Weight Gradients Write",
                formula=f"({param_elems}) * bytes_grad",
                dtype=ctx.grad_dtype,
                tensor_class="gradient",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="GDN Saved Activations Stash (Fwd Write + Bwd Read)",
                formula=(f"2 * ({stash_elems_expr}) * bytes_act"
                         if stash_parts else "0"),
                dtype=ctx.act_dtype,
                tensor_class="activation_stash",
                op_kind="attention",
            ),
            MemoryTerm(
                name="GDN Intermediate Activations Read/Write",
                formula=(
                    f"({d_trans} * (B / {sp_batch_div}) * S * D + {proj_trans}"
                    f" * (B / {dp_batch_div}) * S * {proj_dim} / TP) *"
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
    return ctx.evaluate(out)


def compute_component(ctx: ComponentContext) -> ComponentOutput:
    if ctx.regime == "decode":
        return compute_decode(ctx)
    if ctx.regime == "training":
        return compute_training(ctx)
    return compute_prefill(ctx)

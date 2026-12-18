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
"""Dense Feed-Forward Network (SwiGLU / GeGLU / MLP) component."""

from __future__ import annotations

from core.types import (CommTerm, ComponentContext, ComponentOutput,
                        ComputeTerm, MemoryTerm, OpDescriptor, TensorRef,
                        chain_comm_ops, make_comm_ops_from_terms, make_mxu_op,
                        make_vpu_op)

COMPONENT_ID = "ffn/dense_ffn"
DEFAULT_CATEGORY = "FFN"


def compute_prefill(ctx: ComponentContext) -> ComponentOutput:
    """Prefill: Gate+Up projections (2*D*F), SwiGLU VPU, and Down projection (F*D)."""
    tok_expr = ctx.active_tok_expr()
    gated = bool(ctx.param("gated", True))
    up_cols = "2 * F" if gated else "F"
    param_elems = f"({up_cols} + F) * D / TP"
    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Dense SwiGLU FFN (Prefill)",
        category=DEFAULT_CATEGORY,
        regime="prefill",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name="FFN Gate & Up Linear Projections (W_gate, W_up)",
                formula=
                f"2 * (B / Attn_DP) * {tok_expr} * D * ({up_cols}) / TP",
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="D",
            ),
            # ASSUMPTION: ~4 VPU ops per FFN hidden element for the gated
            # activation
            # (sigmoid/tanh-based activation ~3 ops + gate multiply).
            ComputeTerm(
                name="SwiGLU / GeGLU Activation Elementwise Ops",
                formula=f"4 * (B / Attn_DP) * {tok_expr} * F / TP",
                pipe=ctx.vpu_pipe(),
                op_kind="elementwise",
            ),
            ComputeTerm(
                name="FFN Down Linear Projection (W_down)",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * F * D / TP",
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="F / TP",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="FFN Gate, Up & Down Weights Read",
                formula=f"{param_elems} * bytes_weight_read",
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="FFN Input Read & Output Write",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * D * bytes_act",
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="SwiGLU Intermediate Activation HBM Round-Trip",
                formula=(
                    f"(B / Attn_DP) * {tok_expr} * ({up_cols} + F) * bytes_act"
                    " / TP"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="elementwise",
                vmem_fusible_group="swiglu",
            ),
        ],
        comm_terms=ctx.tp_collectives("FFN Output",
                                      f"(B / Attn_DP) * {tok_expr} * D"),
        weight_bytes_formula=f"{param_elems} * bytes_weight / FSDP",
    )
    # Extra unfused launch overhead on top of baseline per-GEMM traffic.
    if ctx.conventions.activation_hbm_granularity == "per_gemm_launch":
        out.memory_terms.append(
            MemoryTerm(
                name="Unfused Per-GEMM Launch Activation Round-Trips",
                formula=f"(B / Attn_DP) * {tok_expr} * (F / TP) * bytes_act",
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ))
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_dense_ffn_op_descriptors(
        ctx, evaluated, gated)
    return evaluated


def compute_decode(ctx: ComponentContext) -> ComponentOutput:
    """Decode (S_q = 1): Gate+Up projections, SwiGLU VPU, and Down projection."""
    tok_expr = ctx.active_tok_expr()
    gated = bool(ctx.param("gated", True))
    up_cols = "2 * F" if gated else "F"
    param_elems = f"({up_cols} + F) * D / TP"
    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Dense SwiGLU FFN (Decode)",
        category=DEFAULT_CATEGORY,
        regime="decode",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name="FFN Gate & Up Linear Projections (S_q = 1)",
                formula=
                f"2 * (B / Attn_DP) * {tok_expr} * D * ({up_cols}) / TP",
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="D",
            ),
            # ASSUMPTION: ~4 VPU ops per FFN hidden element for the gated
            # activation
            # (activation ~3 ops + gate multiply).
            ComputeTerm(
                name="SwiGLU Activation Elementwise Ops (S_q = 1)",
                formula=f"4 * (B / Attn_DP) * {tok_expr} * F / TP",
                pipe=ctx.vpu_pipe(),
                op_kind="elementwise",
            ),
            ComputeTerm(
                name="FFN Down Linear Projection (S_q = 1)",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * F * D / TP",
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="F / TP",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="FFN Gate, Up & Down Weights Read",
                formula=f"{param_elems} * bytes_weight_read",
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="FFN Input Read & Output Write",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * D * bytes_act",
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="SwiGLU Intermediate Activation HBM Round-Trip",
                formula=
                f"(B / Attn_DP) * {tok_expr} * ({up_cols} + F) * bytes_act / TP",
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="elementwise",
                vmem_fusible_group="swiglu",
            ),
        ],
        comm_terms=ctx.tp_collectives("FFN Output",
                                      f"(B / Attn_DP) * {tok_expr} * D"),
        weight_bytes_formula=f"{param_elems} * bytes_weight / FSDP",
    )
    # Extra unfused launch overhead on top of baseline per-GEMM traffic.
    if ctx.conventions.activation_hbm_granularity == "per_gemm_launch":
        out.memory_terms.append(
            MemoryTerm(
                name="Unfused Per-GEMM Launch Activation Round-Trips",
                formula=f"(B / Attn_DP) * {tok_expr} * (F / TP) * bytes_act",
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ))
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_dense_ffn_op_descriptors(
        ctx, evaluated, gated)
    return evaluated


def _build_dense_ffn_op_descriptors(
    ctx: ComponentContext,
    evaluated: ComponentOutput,
    gated: bool,
) -> list[OpDescriptor]:
    """Builds structured per-layer Dense FFN OpDescriptors."""
    b_loc = float(ctx.sym("B", 1.0)) / max(float(ctx.sym("Attn_DP", 1.0)), 1.0)
    pcp = max(float(ctx.sym("PCP", 1.0)), 1.0)
    tp = max(float(ctx.sym("TP", 1.0)), 1.0)
    s_total = float(ctx.sym("S", 1.0))
    s_q = float(
        ctx.sym("S_q", s_total if evaluated.regime == "prefill" else 1.0))
    t_loc = b_loc * (s_q / pcp)

    d_dim = float(ctx.sym("D", 4096.0))
    f_dim = float(ctx.sym("F", 14336.0))
    f_loc = f_dim / tp
    up_mat = 2.0 if gated else 1.0

    b_act = float(ctx.sym("bytes_act", 2.0))
    b_w_read = float(ctx.sym("bytes_weight_read", 2.0))
    b_w_res = float(ctx.sym("bytes_weight", 2.0)) / max(
        float(ctx.sym("FSDP", 1.0)), 1.0)
    fused_act = bool(ctx.conventions.swiglu_fused_in_vmem)
    up_out_elems = t_loc * f_loc * (1.0 if fused_act else up_mat)

    comm_ops = make_comm_ops_from_terms(evaluated.comm_terms,
                                        component_id=COMPONENT_ID)
    has_tp_comm = any(op.comm_axis == "TP" for op in comm_ops)
    down_out_name = "ffn_out_partial" if has_tp_comm else "layer_out"

    ops: list[OpDescriptor] = [
        make_mxu_op(
            ctx,
            "Dense FFN: Gate & Up Proj",
            m=t_loc,
            k=d_dim,
            n=f_loc,
            n_mat=up_mat,
            act_bytes=(t_loc * d_dim + up_out_elems) * b_act,
            weight_read_bytes=up_mat * d_dim * f_loc * b_w_read,
            weight_resident_bytes=up_mat * d_dim * f_loc * b_w_res,
            op_id=f"{COMPONENT_ID}::gate_up",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("ffn_in_norm", t_loc * d_dim * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef(
                "ffn_act" if fused_act else "ffn_gate_up",
                up_out_elems * b_act,
                ctx.act_dtype,
            ), ),
        ),
    ]
    if not fused_act:
        ops.append(
            make_vpu_op(
                ctx,
                "Dense FFN: SwiGLU",
                elems=t_loc * f_loc,
                flops=4.0 * t_loc * f_loc,
                act_bytes=t_loc * (up_mat + 1.0) * f_loc * b_act,
                vmem_fusible=True,
                op_id=f"{COMPONENT_ID}::swiglu",
                component_id=COMPONENT_ID,
                inputs=(TensorRef("ffn_gate_up",
                                  t_loc * up_mat * f_loc * b_act,
                                  ctx.act_dtype), ),
                outputs=(TensorRef("ffn_act", t_loc * f_loc * b_act,
                                   ctx.act_dtype), ),
            ))
    ops.append(
        make_mxu_op(
            ctx,
            "Dense FFN: Down Proj",
            m=t_loc,
            k=f_loc,
            n=d_dim,
            act_bytes=t_loc * (f_loc + d_dim) * b_act,
            weight_read_bytes=f_loc * d_dim * b_w_read,
            weight_resident_bytes=f_loc * d_dim * b_w_res,
            op_id=f"{COMPONENT_ID}::down",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("ffn_act", t_loc * f_loc * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef(
                down_out_name,
                t_loc * d_dim * b_act,
                ctx.act_dtype,
                is_residual=(not has_tp_comm),
            ), ),
        ))
    tp_comms = [op for op in comm_ops if op.comm_axis == "TP"]
    chain_comm_ops(
        tp_comms,
        start_name="ffn_out_partial",
        end_name="layer_out",
        mid_prefix="ffn_out_tp",
        size_bytes=t_loc * d_dim * b_act,
        dtype=ctx.act_dtype,
        end_is_residual=True,
    )
    ops.extend(comm_ops)
    return ops


def compute_training(ctx: ComponentContext) -> ComponentOutput:
    """Training: Fwd + Bwd + optional mlpwi/mlpwo remat + FSDP/DP collectives."""
    sp = ctx.conventions.tp_activation_sharding == "sequence_parallel"
    dp_batch_div = "(DP * EP * FSDP * CP)"
    sp_batch_div = "(DP * EP * FSDP * CP * TP)" if sp else dp_batch_div
    gated = bool(ctx.param("gated", True))
    up_cols = "2 * F" if gated else "F"
    param_elems = f"({up_cols} + F) * D / TP"

    up_remat = 1 if ctx.is_recomputed("mlpwi", default_recompute=False) else 0
    down_remat = 1 if ctx.is_recomputed("mlpwo",
                                        default_recompute=False) else 0
    up_mult = 3 + up_remat
    down_mult = 3 + down_remat
    w_read_expr = (
        f"((2 + {up_remat}) * ({up_cols}) + (2 + {down_remat}) * F) * D / TP")
    ag_calls = ctx.fsdp_ag_calls()

    stash_mlpwo = ctx.is_stashed_on_device("mlpwo", default_recompute=False)
    stash_mlpwi = ctx.is_stashed_on_device("mlpwi", default_recompute=False)
    stash_terms: list[str] = []
    if stash_mlpwo:
        stash_terms.append(f"2 * (B / {sp_batch_div}) * S * D")
    if stash_mlpwi:
        stash_terms.append(f"(B / {dp_batch_div}) * S * ({up_cols} + F) / TP")
    stash_elems = " + ".join(stash_terms) if stash_terms else "0"
    stash_bytes_formula = f"({stash_elems}) * bytes_act" if stash_terms else "0"

    # Per-GEMM transient activation & gradient HBM traffic (X, Y, dY, dX) across
    # Fwd + Bwd + optional Remat: Gate+Up runs up_mult passes of (D + up_cols/TP)
    # and Down runs down_mult passes of (F/TP + D). Subtract 2 * stash already
    # accounted for in activation_stash so total HBM has zero double-counting
    # while activation_stash remains unavoidable for the megakernel roofline.
    d_trans = max(0, (up_mult + down_mult) - (4 if stash_mlpwo else 0))
    up_trans = max(0, up_mult - (2 if stash_mlpwi else 0))
    down_trans = max(0, down_mult - (2 if stash_mlpwi else 0))

    comm_terms: list[CommTerm] = [
        CommTerm(
            name="FFN TP Collectives (Fwd + Bwd)",
            collective_type="AllReduce",
            axis="TP",
            volume_formula=f"2 * (B / {dp_batch_div}) * S * D * bytes_act",
            pipe=ctx.tp_comm_pipe,
            comm_group="tp_ep",
            dtype=ctx.act_dtype,
        ),
        CommTerm(
            name="FFN Weights FSDP AllGather",
            collective_type="AllGather",
            axis="FSDP",
            volume_formula=f"({param_elems}) * bytes_fsdp_ag",
            comm_group="fsdp",
            dtype=ctx.fsdp_ag_dtype,
            num_calls=ag_calls,
        ),
        CommTerm(
            name="FFN Weight Gradients FSDP ReduceScatter",
            collective_type="ReduceScatter",
            axis="FSDP",
            volume_formula=f"({param_elems}) * bytes_fsdp_rs",
            comm_group="fsdp",
            dtype=ctx.fsdp_rs_dtype,
            num_calls=1.0,
        ),
    ]
    comm_terms.extend(
        ctx.dp_grad_allreduce("FFN Weight Gradients DP AllReduce",
                              f"({param_elems}) / FSDP"))

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Dense SwiGLU FFN (Training)",
        category=DEFAULT_CATEGORY,
        regime="training",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name=f"FFN Gate & Up Projections Fwd + Bwd ({up_mult}x)",
                formula=
                (f"{up_mult} * 2 * (B / {dp_batch_div}) * S * D * ({up_cols})"
                 " / TP"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
            # ASSUMPTION: ~12 VPU ops per FFN hidden element for the gated
            # activation fwd
            # + bwd (4 forward + ~8 backward).
            ComputeTerm(
                name="SwiGLU Activation Fwd + Bwd Vector Ops",
                formula=f"12 * (B / {dp_batch_div}) * S * F / TP",
                pipe="Peak_VPU",
                op_kind="elementwise",
            ),
            ComputeTerm(
                name=f"FFN Down Projection Fwd + Bwd ({down_mult}x)",
                formula=(
                    f"{down_mult} * 2 * (B / {dp_batch_div}) * S * F * D / TP"
                ),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="FFN Weights Read (Fwd + Bwd)",
                formula=f"({w_read_expr}) * bytes_weight_read",
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="FFN Weight Gradients Write",
                formula=f"({param_elems}) * bytes_grad",
                dtype=ctx.grad_dtype,
                tensor_class="gradient",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="FFN Stashed Input & Intermediate Activations",
                formula=f"2 * ({stash_bytes_formula})",
                dtype=ctx.act_dtype,
                tensor_class="activation_stash",
                op_kind="matmul",
            ),
            MemoryTerm(
                name=
                "FFN Per-GEMM Transient Activations & Gradients Read/Write",
                formula=(f"({d_trans} * (B / {sp_batch_div}) * S * D + (B /"
                         f" {dp_batch_div}) * S * ({up_trans} * ({up_cols}) +"
                         f" {down_trans} * F) / TP) * bytes_act"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="SwiGLU Intermediate Activation HBM Round-Trip",
                formula=
                (f"2 * (B / {dp_batch_div}) * S * ({up_cols} + F) * bytes_act"
                 " / TP"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="elementwise",
                vmem_fusible_group="swiglu",
            ),
        ],
        comm_terms=comm_terms,
        weight_bytes_formula=f"({param_elems}) * bytes_weight / FSDP",
        activation_stash_bytes_formula=stash_bytes_formula,
    )
    # Extra unfused launch overhead on top of baseline per-GEMM traffic.
    if ctx.conventions.activation_hbm_granularity == "per_gemm_launch":
        out.memory_terms.append(
            MemoryTerm(
                name="Unfused Per-GEMM Launch Activation Round-Trips",
                formula=
                f"4 * (B / {dp_batch_div}) * S * (D + F / TP) * bytes_act",
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ))
    return ctx.evaluate(out)


def compute_component(ctx: ComponentContext) -> ComponentOutput:
    if ctx.regime == "decode":
        return compute_decode(ctx)
    if ctx.regime == "training":
        return compute_training(ctx)
    return compute_prefill(ctx)

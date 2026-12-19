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
"""Mixture-of-Experts (MoE) FFN component with routed and shared experts."""

from __future__ import annotations

import math

from core.types import (CommTerm, ComponentContext, ComponentOutput,
                        ComputeTerm, MemoryTerm, OpDescriptor, TensorRef,
                        chain_comm_ops, make_comm_ops_from_terms, make_mxu_op,
                        make_vpu_op)

COMPONENT_ID = "ffn/moe"
DEFAULT_CATEGORY = "MoE"


def _ep_collectives(
    ctx: ComponentContext,
    unrouted_token_elems_expr: str,
    routed_token_elems_expr: str,
    mult: float = 1.0,
    unrouted_router_elems_expr: str | None = None,
) -> list[CommTerm]:
    disp_dt = str(ctx.param("ep_dispatch_dtype", ctx.act_dtype))
    comb_dt = str(ctx.param("ep_combine_dtype", ctx.act_dtype))
    if ctx.conventions.ep_dispatch_collective in ("all_gather",
                                                  "hierarchical_ag"):
        # In AllGather + ReduceScatter EP (including 2-level hierarchical_ag),
        # each rank gathers unrouted token hidden states across EP before local
        # expert routing, then reduce-scatters combined expert outputs back.
        is_hier = ctx.conventions.ep_dispatch_collective == "hierarchical_ag"
        disp_name = ("MoE EP Dispatch Hierarchical AllGather"
                     if is_hier else "MoE EP Dispatch AllGather")
        terms: list[CommTerm] = []
        if ctx.conventions.moe_router_allgather and unrouted_router_elems_expr:
            terms.append(
                CommTerm(
                    name="MoE Router Logits AllGather",
                    collective_type="AllGather",
                    axis="EP",
                    volume_formula=f"({unrouted_router_elems_expr}) * 4",
                    comm_group="tp_ep",
                    dtype="fp32",
                    num_calls=mult,
                ))
        terms.extend([
            CommTerm(
                name=disp_name,
                collective_type="AllGather",
                axis="EP",
                volume_formula=
                f"({unrouted_token_elems_expr}) * bytes_ep_dispatch",
                comm_group="tp_ep",
                dtype=disp_dt,
                num_calls=mult,
            ),
            CommTerm(
                name="MoE EP Combine ReduceScatter",
                collective_type="ReduceScatter",
                axis="EP",
                volume_formula=
                f"({unrouted_token_elems_expr}) * bytes_ep_combine",
                comm_group="tp_ep",
                dtype=comb_dt,
                num_calls=mult,
            ),
        ])
        return terms
    return [
        CommTerm(
            name="MoE EP Dispatch & Combine AllToAll",
            collective_type="AllToAll",
            axis="EP",
            volume_formula=(
                f"({routed_token_elems_expr}) * (bytes_ep_dispatch +"
                " bytes_ep_combine)"),
            comm_group="tp_ep",
            dtype=ctx.act_dtype,
            num_calls=mult,
        )
    ]


def compute_prefill(ctx: ComponentContext) -> ComponentOutput:
    """Prefill: Router + Routed Experts (K active of E) + Shared Experts (E_shared)."""
    tok_expr = ctx.active_tok_expr()
    routed_params = "(3 * E * D * F_expert / (EP * Expert_TP))"
    shared_params = "(3 * E_shared * D * F_shared / TP)"
    router_params = "(D * E / TP)"
    router_w_read = ("bytes_router_weight_read" if float(
        ctx.sym("bytes_router_weight_read", ctx.sym(
            "bytes_weight_read", 2.0))) != float(
                ctx.sym("bytes_weight_read", 2.0)) else "bytes_weight_read")
    router_w_res = ("bytes_router_weight" if float(
        ctx.sym("bytes_router_weight", ctx.sym("bytes_weight", 2.0))) != float(
            ctx.sym("bytes_weight", 2.0)) else "bytes_weight")

    comm_terms = _ep_collectives(
        ctx,
        unrouted_token_elems_expr=f"(B / DP) * {tok_expr} * D / Expert_TP",
        routed_token_elems_expr=(
            f"(B / DP) * {tok_expr} * K * D / (EP * Expert_TP)"),
        unrouted_router_elems_expr=f"(B / DP) * {tok_expr} * E / Expert_TP",
    )
    comm_terms.extend(
        ctx.tp_collectives("MoE Output",
                           f"(B / Attn_DP) * {tok_expr} * D",
                           axis="Expert_TP"))

    if (ctx.conventions.moe_gmm_tile_m is not None
            and int(ctx.conventions.moe_gmm_tile_m) > 1):
        tm = int(ctx.conventions.moe_gmm_tile_m)
        routed_tok_expr = f"(ceil(((B / DP) * {tok_expr} * K / EP) / {tm}) * {tm})"
    else:
        routed_tok_expr = f"(B / DP) * {tok_expr} * K / EP"
    routed_gate_up_formula = (
        f"2 * {routed_tok_expr} * 2 * D * F_expert / Expert_TP")
    routed_down_formula = (f"2 * {routed_tok_expr} * D * F_expert / Expert_TP")

    perm_formula = (f"(4 * K + 2) * (B / DP) * {tok_expr} * D * bytes_act / EP"
                    if ctx.conventions.moe_unfused_routing_passes else
                    f"2 * (B / DP) * {tok_expr} * K * D * bytes_act / EP")
    weight_read_formula = (
        f"({routed_params} * bytes_routed_weight_read +"
        f" {shared_params} * bytes_weight_read + {router_params} * {router_w_read})"
        if router_w_read != "bytes_weight_read" else
        f"({routed_params} * bytes_routed_weight_read +"
        f" ({shared_params} + {router_params}) * bytes_weight_read)")
    weight_res_formula = (
        f"({routed_params} * bytes_routed_weight + ({shared_params} *"
        f" bytes_weight + {router_params} * {router_w_res}) / FSDP)"
        if router_w_res != "bytes_weight" else
        f"({routed_params} * bytes_routed_weight + ({shared_params} +"
        f" {router_params}) * bytes_weight / FSDP)")

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Mixture-of-Experts FFN (Prefill)",
        category=DEFAULT_CATEGORY,
        regime="prefill",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name="MoE Router Gate GEMM",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * D * E / TP",
                pipe=ctx.router_compute_pipe,
                op_kind="router",
                contraction_dim_formula="D",
            ),
            ComputeTerm(
                name="Routed Experts Gate & Up Grouped GEMMs",
                formula=routed_gate_up_formula,
                pipe=ctx.routed_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="D",
            ),
            ComputeTerm(
                name="Routed Experts Down Grouped GEMM",
                formula=routed_down_formula,
                pipe=ctx.routed_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="F_expert / Expert_TP",
            ),
            ComputeTerm(
                name="Shared Experts Gate & Up GEMMs",
                formula=(f"2 * (B / Attn_DP) * {tok_expr} * E_shared * 2 * D *"
                         " F_shared / TP"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="D",
            ),
            ComputeTerm(
                name="Shared Experts Down GEMM",
                formula=
                (f"2 * (B / Attn_DP) * {tok_expr} * E_shared * D * F_shared /"
                 " TP"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="F_shared / TP",
            ),
            # ASSUMPTION: ~4 VPU ops per expert hidden element for the gated
            # activation
            # (activation ~3 ops + gate multiply).
            ComputeTerm(
                name="MoE SwiGLU & Top-K Softmax Vector Ops",
                formula=
                (f"4 * {tok_expr} * ((B / DP) * K * F_expert / (EP * Expert_TP)"
                 " + (B / Attn_DP) * E_shared * F_shared / TP)"),
                pipe=ctx.vpu_pipe(),
                op_kind="elementwise",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="MoE Routed & Shared Expert Weights Read",
                formula=weight_read_formula,
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="MoE Input & Output Activations Read/Write",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * D * bytes_act",
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="MoE Token Permute / Unpermute HBM Traffic",
                formula=perm_formula,
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="elementwise",
                vmem_fusible_group="moe_permute",
            ),
            MemoryTerm(
                name="MoE SwiGLU Intermediate Activation HBM Round-Trip",
                formula=
                (f"3 * {tok_expr} * ((B / DP) * K * F_expert / (EP * Expert_TP)"
                 " + (B / Attn_DP) * E_shared * F_shared / TP) * bytes_act"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="elementwise",
                vmem_fusible_group="swiglu",
            ),
        ],
        comm_terms=comm_terms,
        weight_bytes_formula=weight_res_formula,
    )
    # Extra unfused launch overhead on top of baseline per-GEMM traffic.
    if ctx.conventions.activation_hbm_granularity == "per_gemm_launch":
        out.memory_terms.append(
            MemoryTerm(
                name="Unfused Per-GEMM Launch Activation Round-Trips",
                formula=
                (f"{tok_expr} * ((B / DP) * K * F_expert / (EP * Expert_TP) +"
                 " (B / Attn_DP) * E_shared * F_shared / TP) * bytes_act"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ))
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_moe_op_descriptors(ctx, evaluated)
    return evaluated


def compute_decode(ctx: ComponentContext) -> ComponentOutput:
    """Decode (S_q = 1): Active routed experts min(E, max(K, (B/DP)*S_q*K)) read from HBM (or all E when moe_read_all_experts_in_decode=True)."""
    tok_expr = ctx.active_tok_expr()
    active_e = ("E" if ctx.conventions.moe_read_all_experts_in_decode else
                f"min(E, max(K, (B / DP) * {tok_expr} * K))")
    active_routed_params = f"(3 * {active_e} * D * F_expert / (EP * Expert_TP))"
    all_routed_params = "(3 * E * D * F_expert / (EP * Expert_TP))"
    shared_params = "(3 * E_shared * D * F_shared / TP)"
    router_params = "(D * E / TP)"
    router_w_read = ("bytes_router_weight_read" if float(
        ctx.sym("bytes_router_weight_read", ctx.sym(
            "bytes_weight_read", 2.0))) != float(
                ctx.sym("bytes_weight_read", 2.0)) else "bytes_weight_read")
    router_w_res = ("bytes_router_weight" if float(
        ctx.sym("bytes_router_weight", ctx.sym("bytes_weight", 2.0))) != float(
            ctx.sym("bytes_weight", 2.0)) else "bytes_weight")

    comm_terms = _ep_collectives(
        ctx,
        unrouted_token_elems_expr=f"(B / DP) * {tok_expr} * D / Expert_TP",
        routed_token_elems_expr=(
            f"(B / DP) * {tok_expr} * K * D / (EP * Expert_TP)"),
        unrouted_router_elems_expr=f"(B / DP) * {tok_expr} * E / Expert_TP",
    )
    comm_terms.extend(
        ctx.tp_collectives("MoE Output",
                           f"(B / Attn_DP) * {tok_expr} * D",
                           axis="Expert_TP"))

    if (ctx.conventions.moe_gmm_tile_m is not None
            and int(ctx.conventions.moe_gmm_tile_m) > 1):
        tm = int(ctx.conventions.moe_gmm_tile_m)
        routed_tok_expr = f"(ceil(((B / DP) * {tok_expr} * K / EP) / {tm}) * {tm})"
    else:
        routed_tok_expr = f"(B / DP) * {tok_expr} * K / EP"
    routed_gate_up_formula = (
        f"2 * {routed_tok_expr} * 2 * D * F_expert / Expert_TP")
    routed_down_formula = (f"2 * {routed_tok_expr} * D * F_expert / Expert_TP")

    perm_formula = (f"(4 * K + 2) * (B / DP) * {tok_expr} * D * bytes_act / EP"
                    if ctx.conventions.moe_unfused_routing_passes else
                    f"2 * (B / DP) * {tok_expr} * K * D * bytes_act / EP")
    weight_read_formula = (
        f"({active_routed_params} * bytes_routed_weight_read +"
        f" {shared_params} * bytes_weight_read + {router_params} * {router_w_read})"
        if router_w_read != "bytes_weight_read" else
        f"({active_routed_params} * bytes_routed_weight_read +"
        f" ({shared_params} + {router_params}) * bytes_weight_read)")
    weight_res_formula = (
        f"({all_routed_params} * bytes_routed_weight + ({shared_params} *"
        f" bytes_weight + {router_params} * {router_w_res}) / FSDP)"
        if router_w_res != "bytes_weight" else
        f"({all_routed_params} * bytes_routed_weight + ({shared_params} +"
        f" {router_params}) * bytes_weight / FSDP)")

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Mixture-of-Experts FFN (Decode)",
        category=DEFAULT_CATEGORY,
        regime="decode",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name="MoE Router Gate GEMM (S_q = 1)",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * D * E / TP",
                pipe=ctx.router_compute_pipe,
                op_kind="router",
                contraction_dim_formula="D",
            ),
            ComputeTerm(
                name="Routed Experts Gate & Up GEMMs (S_q = 1)",
                formula=routed_gate_up_formula,
                pipe=ctx.routed_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="D",
            ),
            ComputeTerm(
                name="Routed Experts Down GEMM (S_q = 1)",
                formula=routed_down_formula,
                pipe=ctx.routed_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="F_expert / Expert_TP",
            ),
            ComputeTerm(
                name="Shared Experts Gate & Up GEMMs (S_q = 1)",
                formula=(f"2 * (B / Attn_DP) * {tok_expr} * E_shared * 2 * D *"
                         " F_shared / TP"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="D",
            ),
            ComputeTerm(
                name="Shared Experts Down GEMM (S_q = 1)",
                formula=
                (f"2 * (B / Attn_DP) * {tok_expr} * E_shared * D * F_shared /"
                 " TP"),
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
                contraction_dim_formula="F_shared / TP",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="MoE Active Routed & Shared Expert Weights Read",
                formula=weight_read_formula,
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="MoE Input & Output Activations Read/Write",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * D * bytes_act",
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="MoE Token Permute / Unpermute HBM Traffic",
                formula=perm_formula,
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="elementwise",
                vmem_fusible_group="moe_permute",
            ),
            MemoryTerm(
                name="MoE SwiGLU Intermediate Activation HBM Round-Trip",
                formula=
                (f"3 * {tok_expr} * ((B / DP) * K * F_expert / (EP * Expert_TP)"
                 " + (B / Attn_DP) * E_shared * F_shared / TP) * bytes_act"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="elementwise",
                vmem_fusible_group="swiglu",
            ),
        ],
        comm_terms=comm_terms,
        weight_bytes_formula=weight_res_formula,
    )
    # Extra unfused launch overhead on top of baseline per-GEMM traffic.
    if ctx.conventions.activation_hbm_granularity == "per_gemm_launch":
        out.memory_terms.append(
            MemoryTerm(
                name="Unfused Per-GEMM Launch Activation Round-Trips",
                formula=
                (f"{tok_expr} * ((B / DP) * K * F_expert / (EP * Expert_TP) +"
                 " (B / Attn_DP) * E_shared * F_shared / TP) * bytes_act"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ))
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_moe_op_descriptors(ctx, evaluated)
    return evaluated


def _build_moe_op_descriptors(
    ctx: ComponentContext,
    evaluated: ComponentOutput,
) -> list[OpDescriptor]:
    """Builds structured per-layer MoE OpDescriptors (router, routed, shared, EP/TP)."""
    b_global = float(ctx.sym("B", 1.0))
    attn_dp = max(float(ctx.sym("Attn_DP", 1.0)), 1.0)
    dp = max(float(ctx.sym("DP", 1.0)), 1.0)
    ep = max(float(ctx.sym("EP", 1.0)), 1.0)
    tp = max(float(ctx.sym("TP", 1.0)), 1.0)
    expert_tp = max(float(ctx.sym("Expert_TP", tp)), 1.0)
    pcp = max(float(ctx.sym("PCP", 1.0)), 1.0)
    s_total = float(ctx.sym("S", 1.0))
    s_q = float(
        ctx.sym("S_q", s_total if evaluated.regime == "prefill" else 1.0))
    s_act = s_q / pcp

    t_attn = (b_global / attn_dp) * s_act
    d_dim = float(ctx.sym("D", 6144.0))
    e_num = float(ctx.sym("E", 256.0))
    k_top = float(ctx.sym("K", 8.0))
    f_exp = float(ctx.sym("F_expert", 2048.0))
    e_sh = float(ctx.sym("E_shared", 0.0))
    f_sh = float(ctx.sym("F_shared", f_exp))

    t_routed_raw = (b_global / dp) * s_act * k_top / ep
    tm = int(ctx.conventions.moe_gmm_tile_m or 0)
    t_routed = (float(math.ceil(t_routed_raw / tm) *
                      tm) if tm > 1 and t_routed_raw > 0 else t_routed_raw)

    fsdp = max(float(ctx.sym("FSDP", 1.0)), 1.0)
    b_act = float(ctx.sym("bytes_act", 2.0))
    b_w_read = float(ctx.sym("bytes_weight_read", 2.0))
    b_w_base = float(ctx.sym("bytes_weight", 2.0))
    b_w_res = b_w_base / fsdp
    b_rw_read = float(ctx.sym("bytes_routed_weight_read", b_w_read))
    b_rw_res = float(ctx.sym("bytes_routed_weight", b_w_base))
    b_rtr_read = float(ctx.sym("bytes_router_weight_read", b_w_read))
    b_rtr_res = float(ctx.sym("bytes_router_weight", b_w_base)) / fsdp

    if evaluated.regime == "decode":
        if ctx.conventions.moe_read_all_experts_in_decode:
            active_e = e_num
        else:
            active_e = min(e_num, max(k_top, (b_global / dp) * s_act * k_top))
    else:
        active_e = e_num

    routed_dt = ("fp4" if b_rw_read <= 0.5 else
                 ("fp8" if b_rw_read <= 1.0 else "bf16"))
    router_dt = "fp8" if ctx.router_compute_pipe == "Peak_MXU_FP8" else "bf16"
    fused_swiglu = bool(ctx.conventions.swiglu_fused_in_vmem)
    fused_perm = bool(ctx.conventions.moe_permute_fused_in_vmem)

    comm_ops = make_comm_ops_from_terms(evaluated.comm_terms,
                                        component_id=COMPONENT_ID)
    ep_dispatch_comms = [
        op for op in comm_ops if op.comm_axis == "EP" and (
            "Dispatch" in op.operator or "Router" in op.operator)
    ]
    ep_combine_comms = [
        op for op in comm_ops if op.comm_axis == "EP"
        and "Combine" in op.operator and "Dispatch" not in op.operator
    ]
    tp_comms = [op for op in comm_ops if op.comm_axis in ("TP", "Expert_TP")]
    has_tp_comm = bool(tp_comms)

    prev_rtr = chain_comm_ops(
        ep_dispatch_comms,
        start_name="moe_router_logits",
        mid_prefix="moe_ep_disp",
        size_bytes=t_routed * d_dim * b_act,
        in_size_bytes=t_attn * (e_num / tp) * 4.0,
        dtype=ctx.act_dtype,
        extra_inputs=(TensorRef("ffn_in_norm", t_attn * d_dim * b_act,
                                ctx.act_dtype), ),
    )

    routed_in_name = "moe_routed_in" if not fused_perm else prev_rtr
    routed_down_out = "moe_routed_out"
    prev_comb = chain_comm_ops(
        ep_combine_comms,
        start_name=routed_down_out,
        mid_prefix="moe_ep_comb",
        size_bytes=t_routed * d_dim * b_act,
        dtype=ctx.act_dtype,
    )

    shared_down_out = "moe_shared_out"
    if has_tp_comm:
        tp_extra = ((TensorRef(shared_down_out, t_attn * d_dim *
                               b_act, ctx.act_dtype), ) if e_sh > 0.0 else ())
        chain_comm_ops(
            tp_comms,
            start_name=prev_comb,
            end_name="layer_out",
            mid_prefix="moe_tp",
            size_bytes=t_attn * d_dim * b_act,
            in_size_bytes=t_routed * d_dim * b_act,
            dtype=ctx.act_dtype,
            end_is_residual=True,
            extra_inputs=tp_extra,
        )

    ops: list[OpDescriptor] = [
        make_mxu_op(
            ctx,
            "MoE: Router Gate",
            m=t_attn,
            k=d_dim,
            n=e_num / tp,
            pipe=ctx.router_compute_pipe,
            dtype_a=router_dt,
            dtype_b=router_dt,
            act_bytes=t_attn * (d_dim * b_act + (e_num / tp) * 4.0),
            weight_read_bytes=d_dim * (e_num / tp) * b_rtr_read,
            weight_resident_bytes=d_dim * (e_num / tp) * b_rtr_res,
            op_id=f"{COMPONENT_ID}::router_gate",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("ffn_in_norm", t_attn * d_dim * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef("moe_router_logits",
                               t_attn * (e_num / tp) * 4.0, "fp32"), ),
        ),
    ]
    if not fused_perm:
        perm_mult = ((4.0 * k_top +
                      2.0) if ctx.conventions.moe_unfused_routing_passes else
                     (2.0 * k_top))
        perm_elems = (b_global / dp) * s_act * k_top * d_dim / ep
        perm_act_bytes = (perm_mult * (b_global / dp) * s_act * d_dim * b_act /
                          ep)
        perm_out_bytes = min(perm_act_bytes, t_routed_raw * d_dim * b_act)
        ops.append(
            make_vpu_op(
                ctx,
                "MoE: Permute & Combine",
                elems=perm_elems,
                flops=2.0 * perm_elems,
                act_bytes=perm_act_bytes,
                vmem_fusible=True,
                op_id=f"{COMPONENT_ID}::permute_combine",
                component_id=COMPONENT_ID,
                inputs=(TensorRef(prev_rtr, 0.0, ctx.act_dtype), ),
                outputs=(TensorRef("moe_routed_in", perm_out_bytes,
                                   ctx.act_dtype), ),
            ))

    f_exp_loc = f_exp / expert_tp
    routed_up_w_read = 2.0 * (active_e / ep) * d_dim * f_exp_loc * b_rw_read
    routed_dn_w_read = 1.0 * (active_e / ep) * f_exp_loc * d_dim * b_rw_read
    routed_up_w_res = 2.0 * (e_num / ep) * d_dim * f_exp_loc * b_rw_res
    routed_dn_w_res = 1.0 * (e_num / ep) * f_exp_loc * d_dim * b_rw_res

    routed_gate_up_inputs = ((
        TensorRef("ffn_in_norm", t_routed * d_dim * b_act, ctx.act_dtype),
        TensorRef("moe_router_logits", 0.0, "fp32"),
    ) if routed_in_name == "moe_router_logits" else
                             (TensorRef(routed_in_name, t_routed * d_dim *
                                        b_act, ctx.act_dtype), ))
    ops.append(
        make_mxu_op(
            ctx,
            "MoE: Routed Gate & Up",
            m=t_routed,
            k=d_dim,
            n=f_exp_loc,
            n_mat=2.0,
            pipe=ctx.routed_compute_pipe,
            dtype_a=ctx.act_dtype,
            dtype_b=routed_dt,
            act_bytes=t_routed *
            (d_dim + (1.0 if fused_swiglu else 2.0) * f_exp_loc) * b_act,
            weight_read_bytes=routed_up_w_read,
            weight_resident_bytes=routed_up_w_res,
            op_id=f"{COMPONENT_ID}::routed_gate_up",
            component_id=COMPONENT_ID,
            inputs=routed_gate_up_inputs,
            outputs=(TensorRef(
                "moe_routed_act" if fused_swiglu else "moe_routed_gate_up",
                t_routed * (1.0 if fused_swiglu else 2.0) * f_exp_loc * b_act,
                ctx.act_dtype,
            ), ),
        ))
    if not fused_swiglu:
        ops.append(
            make_vpu_op(
                ctx,
                "MoE: Routed SwiGLU",
                elems=t_routed * f_exp_loc,
                flops=4.0 * t_routed * f_exp_loc,
                act_bytes=3.0 * t_routed * f_exp_loc * b_act,
                vmem_fusible=True,
                op_id=f"{COMPONENT_ID}::routed_swiglu",
                component_id=COMPONENT_ID,
                inputs=(TensorRef("moe_routed_gate_up",
                                  2.0 * t_routed * f_exp_loc * b_act,
                                  ctx.act_dtype), ),
                outputs=(TensorRef("moe_routed_act",
                                   t_routed * f_exp_loc * b_act,
                                   ctx.act_dtype), ),
            ))
    ops.append(
        make_mxu_op(
            ctx,
            "MoE: Routed Down",
            m=t_routed,
            k=f_exp_loc,
            n=d_dim,
            pipe=ctx.routed_compute_pipe,
            dtype_a=ctx.act_dtype,
            dtype_b=routed_dt,
            act_bytes=t_routed * (f_exp_loc + d_dim) * b_act,
            weight_read_bytes=routed_dn_w_read,
            weight_resident_bytes=routed_dn_w_res,
            op_id=f"{COMPONENT_ID}::routed_down",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("moe_routed_act", t_routed * f_exp_loc * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef(routed_down_out, t_routed * d_dim * b_act,
                               ctx.act_dtype), ),
        ))

    if e_sh > 0.0:
        f_sh_loc = (e_sh * f_sh) / tp
        ops.append(
            make_mxu_op(
                ctx,
                "MoE: Shared Gate & Up",
                m=t_attn,
                k=d_dim,
                n=f_sh_loc,
                n_mat=2.0,
                act_bytes=t_attn *
                (d_dim + (1.0 if fused_swiglu else 2.0) * f_sh_loc) * b_act,
                weight_read_bytes=2.0 * d_dim * f_sh_loc * b_w_read,
                weight_resident_bytes=2.0 * d_dim * f_sh_loc * b_w_res,
                op_id=f"{COMPONENT_ID}::shared_gate_up",
                component_id=COMPONENT_ID,
                inputs=(TensorRef("ffn_in_norm", t_attn * d_dim * b_act,
                                  ctx.act_dtype), ),
                outputs=(TensorRef(
                    "moe_shared_act" if fused_swiglu else "moe_shared_gate_up",
                    t_attn * (1.0 if fused_swiglu else 2.0) * f_sh_loc * b_act,
                    ctx.act_dtype,
                ), ),
            ))
        if not fused_swiglu:
            ops.append(
                make_vpu_op(
                    ctx,
                    "MoE: Shared SwiGLU",
                    elems=t_attn * f_sh_loc,
                    flops=4.0 * t_attn * f_sh_loc,
                    act_bytes=3.0 * t_attn * f_sh_loc * b_act,
                    vmem_fusible=True,
                    op_id=f"{COMPONENT_ID}::shared_swiglu",
                    component_id=COMPONENT_ID,
                    inputs=(TensorRef("moe_shared_gate_up",
                                      2.0 * t_attn * f_sh_loc * b_act,
                                      ctx.act_dtype), ),
                    outputs=(TensorRef("moe_shared_act",
                                       t_attn * f_sh_loc * b_act,
                                       ctx.act_dtype), ),
                ))
        ops.append(
            make_mxu_op(
                ctx,
                "MoE: Shared Down",
                m=t_attn,
                k=f_sh_loc,
                n=d_dim,
                act_bytes=t_attn * (f_sh_loc + d_dim) * b_act,
                weight_read_bytes=f_sh_loc * d_dim * b_w_read,
                weight_resident_bytes=f_sh_loc * d_dim * b_w_res,
                op_id=f"{COMPONENT_ID}::shared_down",
                component_id=COMPONENT_ID,
                inputs=(TensorRef("moe_shared_act", t_attn * f_sh_loc * b_act,
                                  ctx.act_dtype), ),
                outputs=(TensorRef(shared_down_out, t_attn * d_dim * b_act,
                                   ctx.act_dtype), ),
            ))

    ops.extend(comm_ops)
    return ops


def compute_training(ctx: ComponentContext) -> ComponentOutput:
    """Training: Fwd + Bwd + optional remat + EP collectives + FSDP/DP collectives."""
    sp = ctx.conventions.tp_activation_sharding == "sequence_parallel"
    dp_batch_div = "(DP * EP * FSDP * CP)"
    routed_batch_div = "(DP * FSDP * CP)"
    sp_batch_div = "(DP * EP * FSDP * CP * TP)" if sp else dp_batch_div

    routed_params = "(3 * E * D * F_expert / (EP * TP))"
    shared_params = "(3 * E_shared * D * F_shared / TP)"
    router_params = "(D * E / TP)"
    param_elems = f"({routed_params} + {shared_params} + {router_params})"

    up_remat = 1 if ctx.is_recomputed("moe_mlpwi",
                                      default_recompute=False) else 0
    down_remat = (1 if ctx.is_recomputed("moe_mlpwo", default_recompute=False)
                  else 0)
    up_mult = 3 + up_remat
    down_mult = 3 + down_remat
    w_read_mult = f"((2 * (2 + {up_remat}) + (2 + {down_remat})) / 3)"
    ag_calls = ctx.fsdp_ag_calls()

    # In sequence-parallel mode with full MoE remat, TP collectives run in fwd
    # (2x) plus remat + bwd (4x -> 3 AllReduces of [B / sp_batch_div, S, D]).
    tp_ar_mult = 3 if (sp and down_remat == 1) else 2

    comm_terms = _ep_collectives(
        ctx,
        unrouted_token_elems_expr=f"(B / {routed_batch_div}) * S * D / TP",
        routed_token_elems_expr=f"(B / {dp_batch_div}) * S * K * D / TP",
        mult=2.0 + float(down_remat),
    )
    comm_terms.extend([
        CommTerm(
            name="MoE TP Collectives (Fwd + Bwd)",
            collective_type="AllReduce",
            axis="TP",
            volume_formula=(
                f"{tp_ar_mult} * (B / {dp_batch_div}) * S * D * bytes_act"),
            pipe=ctx.tp_comm_pipe,
            comm_group="tp_ep",
            dtype=ctx.act_dtype,
        ),
        CommTerm(
            name="MoE Weights FSDP AllGather",
            collective_type="AllGather",
            axis="FSDP",
            volume_formula=f"({param_elems}) * bytes_fsdp_ag",
            comm_group="fsdp",
            dtype=ctx.fsdp_ag_dtype,
            num_calls=ag_calls,
        ),
        CommTerm(
            name="MoE Weight Gradients FSDP ReduceScatter",
            collective_type="ReduceScatter",
            axis="FSDP",
            volume_formula=f"({param_elems}) * bytes_fsdp_rs",
            comm_group="fsdp",
            dtype=ctx.fsdp_rs_dtype,
            num_calls=1.0,
        ),
    ])
    comm_terms.extend(
        ctx.dp_grad_allreduce("MoE Weight Gradients DP AllReduce",
                              f"({param_elems}) / FSDP"))

    stash_mlpwo = ctx.is_stashed_on_device("moe_mlpwo",
                                           default_recompute=False)
    stash_mlpwi = ctx.is_stashed_on_device("moe_mlpwi",
                                           default_recompute=False)
    stash_terms: list[str] = []
    if stash_mlpwo:
        stash_terms.append(f"(B / {sp_batch_div}) * S * D")
        stash_terms.append(f"(B / {routed_batch_div}) * S * K * D / (EP * TP)")
    if stash_mlpwi:
        stash_terms.append(
            f"3 * S * ((B / {routed_batch_div}) * K * F_expert / (EP * TP) +"
            f" (B / {dp_batch_div}) * E_shared * F_shared / TP)")
    stash_elems = " + ".join(stash_terms) if stash_terms else "0"
    stash_bytes_formula = f"({stash_elems}) * bytes_act" if stash_terms else "0"

    # Per-GEMM transient activation & gradient HBM traffic (X, Y, dY, dX) across
    # Fwd + Bwd + optional Remat, minus 2 * stash already counted in
    # activation_stash so total HBM has zero double-counting while
    # activation_stash remains unavoidable for the megakernel roofline.
    d_unrouted_trans = max(0, (2 * down_mult) - (2 if stash_mlpwo else 0))
    d_routed_trans = max(0, up_mult - (2 if stash_mlpwo else 0))
    f_trans = max(0, (2 * up_mult + down_mult) - (6 if stash_mlpwi else 0))

    if (ctx.conventions.moe_gmm_tile_m is not None
            and int(ctx.conventions.moe_gmm_tile_m) > 1):
        tm = int(ctx.conventions.moe_gmm_tile_m)
        routed_tok = f"ceil(((B / {routed_batch_div}) * S * K / EP) / {tm}) * {tm}"
        gate_up_formula = (
            f"{up_mult} * 2 * (({routed_tok}) * 2 * D * F_expert / TP +"
            f" (B / {dp_batch_div}) * S * 2 * E_shared * D * F_shared / TP)")
        down_formula = (
            f"{down_mult} * 2 * (({routed_tok}) * D * F_expert / TP +"
            f" (B / {dp_batch_div}) * S * E_shared * D * F_shared / TP)")
    else:
        gate_up_formula = (
            f"{up_mult} * 2 * S * ((B / {routed_batch_div}) * 2 * K * D * F_expert"
            f" / (EP * TP) + (B / {dp_batch_div}) * 2 * E_shared * D * F_shared /"
            " TP)")
        down_formula = (
            f"{down_mult} * 2 * S * ((B / {routed_batch_div}) * K * D * F_expert /"
            f" (EP * TP) + (B / {dp_batch_div}) * E_shared * D * F_shared / TP)"
        )

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Mixture-of-Experts FFN (Training)",
        category=DEFAULT_CATEGORY,
        regime="training",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name=f"MoE Router Gate Fwd + Bwd ({down_mult}x)",
                formula=(
                    f"{down_mult} * 2 * (B / {dp_batch_div}) * S * D * E / TP"
                ),
                pipe=ctx.router_compute_pipe,
                op_kind="router",
            ),
            ComputeTerm(
                name=f"Routed & Shared Experts Gate+Up Fwd + Bwd ({up_mult}x)",
                formula=gate_up_formula,
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
            ComputeTerm(
                name=
                (f"Routed & Shared Experts Down Proj Fwd + Bwd ({down_mult}x)"
                 ),
                formula=down_formula,
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="MoE Weights Read (Fwd + Bwd)",
                formula=f"{w_read_mult} * ({param_elems}) * bytes_weight_read",
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="MoE Weight Gradients Write",
                formula=f"({param_elems}) * bytes_grad",
                dtype=ctx.grad_dtype,
                tensor_class="gradient",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="MoE Stashed Activations",
                formula=f"2 * ({stash_bytes_formula})",
                dtype=ctx.act_dtype,
                tensor_class="activation_stash",
                op_kind="matmul",
            ),
            MemoryTerm(
                name=
                "MoE Per-GEMM Transient Activations & Gradients Read/Write",
                formula=(
                    f"({d_unrouted_trans} * (B / {sp_batch_div}) * S * D"
                    f" + {down_mult} * (B / {dp_batch_div}) * S * E / TP"
                    f" + {d_routed_trans} * (B / {routed_batch_div}) * S * K *"
                    " D / (EP * TP)"
                    f" + {up_mult + down_mult} * (B / {dp_batch_div}) * S *"
                    " E_shared * D"
                    f" + {f_trans} * S * ((B / {routed_batch_div}) * K *"
                    f" F_expert / (EP * TP) + (B / {dp_batch_div}) * E_shared *"
                    " F_shared / TP)) * bytes_act"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="MoE Token Permute / Unpermute HBM Traffic",
                formula=(
                    f"4 * (B / {routed_batch_div}) * S * K * D * bytes_act / EP"
                ),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="elementwise",
                vmem_fusible_group="moe_permute",
            ),
            MemoryTerm(
                name="MoE SwiGLU Intermediate Activation HBM Round-Trip",
                formula=(
                    f"6 * S * ((B / {routed_batch_div}) * K * F_expert / (EP *"
                    f" TP) + (B / {dp_batch_div}) * E_shared * F_shared / TP) *"
                    " bytes_act"),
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
                (f"4 * S * ((B / {routed_batch_div}) * K * (D + F_expert / TP)"
                 f" / EP + (B / {dp_batch_div}) * E_shared * (D + F_shared /"
                 " TP)) * bytes_act"),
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

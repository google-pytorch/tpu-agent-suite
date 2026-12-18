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
                        chain_comm_ops, make_comm_ops_from_terms, make_mxu_op,
                        make_vpu_op)

COMPONENT_ID = "attention/gdn"
DEFAULT_CATEGORY = "Attention"


def _proj_dim_expr(ctx: ComponentContext) -> str:
    # Q, K: 2 * H_k_lin * D_k_lin; V: H_v_lin * D_v_lin; Output O: H_v_lin * D_v_lin
    # Optional Output Gate Z: H_v_lin * D_v_lin when linear_attention_output_gate is True
    # Beta & Alpha scalar-per-value-head gates: 2 * H_v_lin
    # (https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json)
    gate_mul = "3" if ctx.conventions.linear_attention_output_gate else "2"
    return (
        f"(2 * H_k_lin * D_k_lin + {gate_mul} * H_v_lin * D_v_lin + 2 * H_v_lin)"
    )


def compute_prefill(ctx: ComponentContext) -> ComponentOutput:
    """Prefill: Linear projections + Short Conv1D + Chunked WY/Delta Recurrent Scan."""
    proj_dim = _proj_dim_expr(ctx)
    conv_dim = "(2 * H_k_lin * D_k_lin + H_v_lin * D_v_lin)"
    kv_pref = float(ctx.sym("kv_prefix", 0.0))
    tok_expr = ctx.active_tok_expr()
    state_mult = "2 * " if kv_pref > 0.0 else ""

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Gated DeltaNet Linear Attention (Prefill)",
        category=DEFAULT_CATEGORY,
        regime="prefill",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name="GDN Linear Projections (Q, K, V, Gate, Output)",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * D * {proj_dim} / TP",
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
            # D: depthwise conv = 1 multiply-accumulate (2 FLOPs) per channel per
            # tap.
            ComputeTerm(
                name="GDN Causal Depthwise Short Conv1D",
                formula=(
                    f"2 * (B / Attn_DP) * {tok_expr} * {conv_dim} * K_conv / TP"
                ),
                pipe="Peak_VPU",
                op_kind="elementwise",
            ),
            ComputeTerm(
                name="GDN Chunked Recurrent State Scan (Chunk Matmuls)",
                formula=
                (f"4 * (B / Attn_DP) * {tok_expr} * H_v_lin * D_k_lin * D_v_lin / TP"
                 ),
                pipe=ctx.attn_compute_pipe,
                op_kind="attention",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="GDN Projection & Conv Weights Read",
                formula=
                (f"(D * {proj_dim} + {conv_dim} * K_conv) * bytes_weight_read"
                 " / TP"),
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="GDN Recurrent State & Conv State Write to HBM",
                formula=
                (f"{state_mult}(B / Attn_DP) * (H_v_lin * D_k_lin * D_v_lin +"
                 f" {conv_dim} * (K_conv - 1)) * bytes_linear_state / TP"),
                dtype=ctx.conventions.linear_attention_state_dtype,
                tensor_class="kv_cache",
                op_kind="attention",
            ),
            MemoryTerm(
                name="GDN Per-Kernel Intermediate Activations Read/Write",
                formula=
                (f"2 * (B / Attn_DP) * {tok_expr} * (D + {proj_dim} / TP) * bytes_act"
                 ),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ),
        ],
        comm_terms=ctx.tp_collectives("GDN Output",
                                      f"(B / Attn_DP) * {tok_expr} * D"),
        weight_bytes_formula=f"D * {proj_dim} * bytes_weight / (TP * FSDP)",
        kv_cache_bytes_formula=(
            "(B / Attn_DP) * (H_v_lin * D_k_lin * D_v_lin +"
            f" {conv_dim} * (K_conv - 1)) * bytes_linear_state / TP"),
    )
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_gdn_op_descriptors(ctx, evaluated)
    return evaluated


def compute_decode(ctx: ComponentContext) -> ComponentOutput:
    """Decode (S_q = 1): O(1) recurrent state [H_v_lin, D_k_lin, D_v_lin] read & rank-1 update."""
    proj_dim = _proj_dim_expr(ctx)
    conv_dim = "(2 * H_k_lin * D_k_lin + H_v_lin * D_v_lin)"
    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Gated DeltaNet Linear Attention (Decode)",
        category=DEFAULT_CATEGORY,
        regime="decode",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name="GDN Linear Projections (S_q = 1)",
                formula=f"2 * (B / Attn_DP) * S_q * D * {proj_dim} / TP",
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
            ComputeTerm(
                name="GDN Recurrent State Update & Query Readout",
                formula=(
                    "4 * (B / Attn_DP) * S_q * H_v_lin * D_k_lin * D_v_lin / TP"
                ),
                pipe=ctx.attn_compute_pipe,
                op_kind="attention",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="GDN Projection Weights Read",
                formula=f"D * {proj_dim} * bytes_weight_read / TP",
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="GDN Recurrent State & Conv State Read + Write",
                formula=(
                    "2 * (B / Attn_DP) * (H_v_lin * D_k_lin * D_v_lin +"
                    f" {conv_dim} * (K_conv - 1)) * bytes_linear_state / TP"),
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
        weight_bytes_formula=f"D * {proj_dim} * bytes_weight / (TP * FSDP)",
        kv_cache_bytes_formula=(
            "(B / Attn_DP) * (H_v_lin * D_k_lin * D_v_lin +"
            f" {conv_dim} * (K_conv - 1)) * bytes_linear_state / TP"),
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
    pcp = max(float(ctx.sym("PCP", 1.0)), 1.0)
    tp = max(float(ctx.sym("TP", 1.0)), 1.0)
    s_total = float(ctx.sym("S", 1.0))
    s_q = float(
        ctx.sym("S_q", s_total if evaluated.regime == "prefill" else 1.0))
    t_loc = b_loc * (s_q / pcp)

    d_dim = float(ctx.sym("D", 4096.0))
    hk = float(ctx.sym("H_k_lin", 16.0))
    hv = float(ctx.sym("H_v_lin", 32.0))
    dk = float(ctx.sym("D_k_lin", 128.0))
    dv = float(ctx.sym("D_v_lin", 128.0))
    k_conv = float(ctx.sym("K_conv", 4.0))
    gate_mult = 2.0 if ctx.conventions.linear_attention_output_gate else 1.0
    in_cols = (2.0 * hk * dk + gate_mult * hv * dv + 2.0 * hv) / tp
    out_cols = (hv * dv) / tp

    b_act = float(ctx.sym("bytes_act", 2.0))
    b_w_read = float(ctx.sym("bytes_weight_read", 2.0))
    b_w_res = float(ctx.sym("bytes_weight", 2.0)) / max(
        float(ctx.sym("FSDP", 1.0)), 1.0)
    b_state = float(ctx.sym("bytes_linear_state", 2.0))
    conv_ch = (2.0 * hk * dk + hv * dv) / tp
    state_bytes = b_loc * (
        (hv / tp) * dk * dv + conv_ch * max(0.0, k_conv - 1.0)) * b_state

    kv_pref = float(ctx.sym("kv_prefix",
                            0.0)) if evaluated.regime == "prefill" else 0.0
    state_rw_mult = 2.0 if (evaluated.regime == "decode"
                            or kv_pref > 0.0) else 1.0
    comm_ops = make_comm_ops_from_terms(evaluated.comm_terms,
                                        component_id=COMPONENT_ID)
    tp_comms = [op for op in comm_ops if op.comm_axis == "TP"]
    has_tp_comm = bool(tp_comms)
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

    state_in_name = ("gdn_conv_out"
                     if evaluated.regime == "prefill" else "gdn_in_proj_out")
    ops: list[OpDescriptor] = [
        make_mxu_op(
            ctx,
            "GDN: Input Proj",
            m=t_loc,
            k=d_dim,
            n=in_cols,
            act_bytes=t_loc * (d_dim + in_cols) * b_act,
            weight_read_bytes=d_dim * in_cols * b_w_read,
            weight_resident_bytes=d_dim * in_cols * b_w_res,
            op_id=f"{COMPONENT_ID}::in_proj",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("attn_in_norm", t_loc * d_dim * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef("gdn_in_proj_out", t_loc * in_cols * b_act,
                               ctx.act_dtype), ),
        ),
    ]
    if evaluated.regime == "prefill":
        # short_conv1d has act_bytes=0.0 in the unfused F1 model (folded into
        # adjacent projections), so its TensorRef byte counts mirror the
        # downstream read (out_cols) on input and upstream write (in_cols) on
        # output. This preserves exact unfused F1 parity while ensuring partial
        # fusions ({in_proj, short_conv1d} or {short_conv1d, state_recurrence})
        # still pay the boundary HBM transfer to/from the unfused neighbor.
        ops.append(
            make_vpu_op(
                ctx,
                "GDN: Short Conv1D",
                elems=t_loc * conv_ch,
                flops=2.0 * t_loc * conv_ch * k_conv,
                pipe="Peak_VPU",
                dtype_a=ctx.act_dtype,
                weight_read_bytes=conv_ch * k_conv * b_w_read,
                act_bytes=0.0,
                op_id=f"{COMPONENT_ID}::short_conv1d",
                component_id=COMPONENT_ID,
                inputs=(TensorRef("gdn_in_proj_out", t_loc * out_cols * b_act,
                                  ctx.act_dtype), ),
                outputs=(TensorRef("gdn_conv_out", t_loc * in_cols * b_act,
                                   ctx.act_dtype), ),
            ))
    ops.extend([
        make_mxu_op(
            ctx,
            "GDN: State Recurrence",
            batch=hv / tp,
            m=t_loc,
            k=dk,
            n=dv,
            n_mat=2.0,
            pipe=ctx.attn_compute_pipe,
            op_kind="attention",
            dtype_a=ctx.conventions.linear_attention_state_dtype,
            dtype_b=ctx.conventions.linear_attention_state_dtype,
            act_bytes=2.0 * t_loc * out_cols * b_act,
            kv_read_bytes=state_rw_mult * state_bytes,
            kv_resident_bytes=evaluated.kv_cache_bytes,
            op_id=f"{COMPONENT_ID}::state_recurrence",
            component_id=COMPONENT_ID,
            inputs=(TensorRef(state_in_name, t_loc * out_cols * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef("gdn_state_out", t_loc * out_cols * b_act,
                               ctx.act_dtype), ),
        ),
        make_mxu_op(
            ctx,
            "GDN: Out Proj",
            m=t_loc,
            k=out_cols,
            n=d_dim,
            act_bytes=t_loc * (out_cols + d_dim) * b_act,
            weight_read_bytes=out_cols * d_dim * b_w_read,
            weight_resident_bytes=out_cols * d_dim * b_w_res,
            op_id=f"{COMPONENT_ID}::out_proj",
            component_id=COMPONENT_ID,
            inputs=(TensorRef("gdn_state_out", t_loc * out_cols * b_act,
                              ctx.act_dtype), ),
            outputs=(TensorRef(
                out_proj_out_name,
                t_loc * d_dim * b_act,
                ctx.act_dtype,
                is_residual=(not has_tp_comm),
            ), ),
        ),
    ])
    ops.extend(comm_ops)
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

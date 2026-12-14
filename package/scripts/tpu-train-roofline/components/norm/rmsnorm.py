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
"""RMSNorm component supporting prefill, decode, and training."""

from __future__ import annotations

from core.types import (ComponentContext, ComponentOutput, ComputeTerm,
                        MemoryTerm, OpDescriptor, TensorRef, make_vpu_op)

COMPONENT_ID = "norm/rmsnorm"
DEFAULT_CATEGORY = "Normalization"


def compute_prefill(ctx: ComponentContext) -> ComponentOutput:
    """Prefill: RMSNorm over [B, S_q, D] (square, mean, rsqrt, scale)."""
    tok_expr = ctx.active_tok_expr()
    num_norms = str(ctx.param("norms_per_block", 2))
    tp_div = (" / TP" if ctx.conventions.tp_activation_sharding
              == "sequence_parallel" else "")
    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "RMSNorm (Prefill)",
        category=DEFAULT_CATEGORY,
        regime="prefill",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            # ASSUMPTION: ~4 VPU ops per element for RMSNorm (square, accumulate,
            # normalize multiply, gain multiply) in FP32.
            ComputeTerm(
                name="RMSNorm Vector Reduction & Scale",
                formula=
                f"{num_norms} * 4 * (B / Attn_DP) * {tok_expr} * D{tp_div}",
                pipe=ctx.vpu_pipe("fp32"),
                op_kind="norm",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="RMSNorm Scale Weights Read",
                formula=f"{num_norms} * D * bytes_weight_read",
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="norm",
            ),
            MemoryTerm(
                name="RMSNorm Activation Read & Write",
                formula=(f"{num_norms} * 2 * (B / Attn_DP) * {tok_expr} * D *"
                         f" bytes_act{tp_div}"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="norm",
            ),
        ],
        weight_bytes_formula=f"{num_norms} * D * bytes_weight",
    )
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_rmsnorm_op_descriptors(ctx, evaluated)
    return evaluated


def compute_decode(ctx: ComponentContext) -> ComponentOutput:
    """Decode (S_q = 1): RMSNorm over [B, 1, D]."""
    tok_expr = ctx.active_tok_expr()
    num_norms = str(ctx.param("norms_per_block", 2))
    tp_div = (" / TP" if ctx.conventions.tp_activation_sharding
              == "sequence_parallel" else "")
    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "RMSNorm (Decode)",
        category=DEFAULT_CATEGORY,
        regime="decode",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            # ASSUMPTION: ~4 VPU ops per element for RMSNorm (square, accumulate,
            # normalize multiply, gain multiply) in FP32.
            ComputeTerm(
                name="RMSNorm Vector Reduction & Scale (S_q = 1)",
                formula=
                f"{num_norms} * 4 * (B / Attn_DP) * {tok_expr} * D{tp_div}",
                pipe=ctx.vpu_pipe("fp32"),
                op_kind="norm",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="RMSNorm Scale Weights Read",
                formula=f"{num_norms} * D * bytes_weight_read",
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="norm",
            ),
            MemoryTerm(
                name="RMSNorm Activation Read & Write",
                formula=(f"{num_norms} * 2 * (B / Attn_DP) * {tok_expr} * D *"
                         f" bytes_act{tp_div}"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="norm",
            ),
        ],
        weight_bytes_formula=f"{num_norms} * D * bytes_weight",
    )
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_rmsnorm_op_descriptors(ctx, evaluated)
    return evaluated


def _build_rmsnorm_op_descriptors(
    ctx: ComponentContext,
    evaluated: ComponentOutput,
) -> list[OpDescriptor]:
    """Builds structured per-layer RMSNorm OpDescriptors."""
    n_norms = max(0, int(round(float(ctx.param("norms_per_block", 2)))))
    if n_norms <= 0:
        return []
    b_loc = float(ctx.sym("B", 1.0)) / max(float(ctx.sym("Attn_DP", 1.0)), 1.0)
    pcp = max(float(ctx.sym("PCP", 1.0)), 1.0)
    tp = (max(float(ctx.sym("TP", 1.0)), 1.0)
          if ctx.conventions.tp_activation_sharding == "sequence_parallel" else
          1.0)
    s_total = float(ctx.sym("S", 1.0))
    s_q = float(
        ctx.sym("S_q", s_total if evaluated.regime == "prefill" else 1.0))
    t_loc = b_loc * (s_q / pcp)
    d_dim = float(ctx.sym("D", 4096.0))
    b_act = float(ctx.sym("bytes_act", 2.0))
    b_w_read = float(ctx.sym("bytes_weight_read", 2.0))
    b_w_res = float(ctx.sym("bytes_weight", 2.0))

    elems = t_loc * (d_dim / tp)
    act_one_side = elems * b_act
    if n_norms == 2:
        specs = [
            (
                "Norm: Pre-Attention RMSNorm",
                f"{COMPONENT_ID}::pre_attn_norm",
                TensorRef("layer_in",
                          act_one_side,
                          ctx.act_dtype,
                          is_residual=True),
                TensorRef("attn_in_norm", act_one_side, ctx.act_dtype),
            ),
            (
                "Norm: Pre-FFN RMSNorm",
                f"{COMPONENT_ID}::pre_ffn_norm",
                TensorRef("attn_out",
                          act_one_side,
                          ctx.act_dtype,
                          is_residual=True),
                TensorRef("ffn_in_norm", act_one_side, ctx.act_dtype),
            ),
        ]
    else:
        specs = [(
            f"Norm: RMSNorm {i + 1}",
            f"{COMPONENT_ID}::rmsnorm_{i + 1}",
            TensorRef(f"norm_{i + 1}_in", act_one_side, ctx.act_dtype),
            TensorRef(f"norm_{i + 1}_out", act_one_side, ctx.act_dtype),
        ) for i in range(n_norms)]
    return [
        make_vpu_op(
            ctx,
            lbl,
            elems=elems,
            flops=4.0 * elems,
            pipe=ctx.vpu_pipe("fp32"),
            act_bytes=2.0 * act_one_side,
            weight_read_bytes=d_dim * b_w_read,
            weight_resident_bytes=d_dim * b_w_res,
            vmem_fusible=True,
            op_id=oid,
            component_id=COMPONENT_ID,
            inputs=(in_ref, ),
            outputs=(out_ref, ),
        ) for lbl, oid, in_ref, out_ref in specs
    ]


def compute_training(ctx: ComponentContext) -> ComponentOutput:
    """Training: Forward + Backward RMSNorm."""
    num_norms = str(ctx.param("norms_per_block", 2))
    sp = ctx.conventions.tp_activation_sharding == "sequence_parallel"
    batch_div = "(DP * EP * FSDP * CP * TP)" if sp else "(DP * EP * FSDP * CP)"
    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "RMSNorm (Training)",
        category=DEFAULT_CATEGORY,
        regime="training",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            # ASSUMPTION: ~12 VPU ops per element for RMSNorm fwd + bwd (4 forward
            # + ~8
            # backward, i.e. bwd ~= 2x fwd).
            ComputeTerm(
                name="RMSNorm Fwd + Bwd Vector Ops",
                formula=f"{num_norms} * 12 * (B / {batch_div}) * S * D",
                pipe="Peak_VPU",
                op_kind="norm",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="RMSNorm Scale Weights & Gradients",
                formula=f"{num_norms} * 2 * D * bytes_weight_read",
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="norm",
            ),
            MemoryTerm(
                name="RMSNorm Fwd & Bwd Activation Read/Write",
                formula=(
                    f"{num_norms} * 4 * (B / {batch_div}) * S * D * bytes_act"
                ),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="norm",
            ),
        ],
        weight_bytes_formula=f"{num_norms} * D * bytes_weight",
    )
    return ctx.evaluate(out)


def compute_component(ctx: ComponentContext) -> ComponentOutput:
    if ctx.regime == "decode":
        return compute_decode(ctx)
    if ctx.regime == "training":
        return compute_training(ctx)
    return compute_prefill(ctx)

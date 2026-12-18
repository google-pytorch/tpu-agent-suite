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
"""Language Model Vocabulary Projection Head (LM Head) component."""

from __future__ import annotations

from core.types import (CommTerm, ComponentContext, ComponentOutput,
                        ComputeTerm, MemoryTerm, OpDescriptor,
                        make_comm_ops_from_terms, make_mxu_op)

COMPONENT_ID = "head/lm_head"
DEFAULT_CATEGORY = "Head"


def _build_lm_head_op_descriptors(
    ctx: ComponentContext,
    evaluated: ComponentOutput,
) -> list[OpDescriptor]:
    """Builds per-step OpDescriptors for prefill or decode LM Head projection."""
    b_loc = float(ctx.sym("B", 1.0)) / max(float(ctx.sym("Attn_DP", 1.0)), 1.0)
    pcp = max(float(ctx.sym("PCP", 1.0)), 1.0)
    tp = max(float(ctx.sym("TP", 1.0)), 1.0)
    s_total = float(ctx.sym("S", 1.0))
    s_q = float(
        ctx.sym("S_q", s_total if evaluated.regime == "prefill" else 1.0))
    t_loc = b_loc * (s_q / pcp)
    d_dim = float(ctx.sym("D", 4096.0))
    v_dim = float(ctx.sym("V", 128256.0))
    b_act = float(ctx.sym("bytes_act", 2.0))
    b_w_read = float(ctx.sym("bytes_weight_read", 2.0))
    return [
        make_mxu_op(
            ctx,
            "LM Head: Logits GEMM",
            m=t_loc,
            k=d_dim,
            n=v_dim / tp,
            act_bytes=t_loc * (d_dim + v_dim / tp) * b_act,
            weight_read_bytes=d_dim * (v_dim / tp) * b_w_read,
            weight_resident_bytes=evaluated.weight_bytes,
            is_per_step=True,
        ),
        *make_comm_ops_from_terms(evaluated.comm_terms, is_per_step=True),
    ]


def _is_tied(ctx: ComponentContext) -> bool:
    if ctx.conventions.tied_embeddings is not None:
        return bool(ctx.conventions.tied_embeddings)
    return bool(ctx.param("tied_embeddings", False))


def compute_prefill(ctx: ComponentContext) -> ComponentOutput:
    tok_expr = ctx.active_tok_expr()
    tied = _is_tied(ctx)
    weight_formula = "0" if tied else "D * V * bytes_weight / (TP * FSDP)"
    comm_terms: list[CommTerm] = []
    if ctx.conventions.tp_logits_all_gather:
        comm_terms.append(
            CommTerm(
                name="LM Head Logits TP AllGather",
                collective_type="AllGather",
                axis="TP",
                volume_formula=f"(B / Attn_DP) * {tok_expr} * V * bytes_act",
                pipe=ctx.tp_comm_pipe,
                comm_group="tp_ep",
                dtype=ctx.act_dtype,
            ))

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "LM Vocabulary Head (Prefill)",
        category=DEFAULT_CATEGORY,
        regime="prefill",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name="LM Head Vocabulary Projection GEMM",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * D * V / TP",
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="LM Head Vocabulary Weights Read",
                formula="D * V * bytes_weight_read / TP",
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="Final Hidden State Read & Logits Write",
                formula=
                f"(B / Attn_DP) * {tok_expr} * (D + V / TP) * bytes_act",
                dtype=ctx.act_dtype,
                tensor_class="io",
                op_kind="matmul",
            ),
        ],
        comm_terms=comm_terms,
        weight_bytes_formula=weight_formula,
    )
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_lm_head_op_descriptors(ctx, evaluated)
    return evaluated


def compute_decode(ctx: ComponentContext) -> ComponentOutput:
    tok_expr = ctx.active_tok_expr()
    tied = _is_tied(ctx)
    weight_formula = "0" if tied else "D * V * bytes_weight / (TP * FSDP)"
    comm_terms: list[CommTerm] = []
    if ctx.conventions.tp_logits_all_gather:
        comm_terms.append(
            CommTerm(
                name="LM Head Logits TP AllGather (S_q = 1)",
                collective_type="AllGather",
                axis="TP",
                volume_formula=f"(B / Attn_DP) * {tok_expr} * V * bytes_act",
                pipe=ctx.tp_comm_pipe,
                comm_group="tp_ep",
                dtype=ctx.act_dtype,
            ))

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "LM Vocabulary Head (Decode)",
        category=DEFAULT_CATEGORY,
        regime="decode",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name="LM Head Vocabulary Projection GEMM (S_q = 1)",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * D * V / TP",
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="LM Head Vocabulary Weights Read",
                formula="D * V * bytes_weight_read / TP",
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="Final Hidden State Read & Logits Write",
                formula=
                f"(B / Attn_DP) * {tok_expr} * (D + V / TP) * bytes_act",
                dtype=ctx.act_dtype,
                tensor_class="io",
                op_kind="matmul",
            ),
        ],
        comm_terms=comm_terms,
        weight_bytes_formula=weight_formula,
    )
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_lm_head_op_descriptors(ctx, evaluated)
    return evaluated


def compute_training(ctx: ComponentContext) -> ComponentOutput:
    sp = ctx.conventions.tp_activation_sharding == "sequence_parallel"
    dp_batch_div = "(DP * EP * FSDP * CP)"
    sp_batch_div = "(DP * EP * FSDP * CP * TP)" if sp else dp_batch_div
    tied = _is_tied(ctx)
    remat = 1 if ctx.is_recomputed("lm_head", default_recompute=False) else 0
    mult = 3 + remat
    fsdp_div = "(TP * FSDP)" if ctx.conventions.fsdp_shards_vocab_tables else "TP"
    weight_formula = "0" if tied else f"D * V * bytes_weight / {fsdp_div}"

    comm_terms: list[CommTerm] = [
        CommTerm(
            name="LM Head TP Collectives (Fwd + Bwd)",
            collective_type="AllReduce",
            axis="TP",
            volume_formula=f"2 * (B / {dp_batch_div}) * S * D * bytes_act",
            pipe=ctx.tp_comm_pipe,
            comm_group="tp_ep",
            dtype=ctx.act_dtype,
        )
    ]
    if ctx.conventions.fsdp_shards_vocab_tables and not tied:
        ag_calls = ctx.fsdp_ag_calls(is_vocab=True)
        comm_terms.extend([
            CommTerm(
                name="LM Head Vocabulary FSDP AllGather",
                collective_type="AllGather",
                axis="FSDP",
                volume_formula="D * V * bytes_fsdp_ag / TP",
                comm_group="fsdp",
                dtype=ctx.fsdp_ag_dtype,
                num_calls=ag_calls,
            ),
            CommTerm(
                name="LM Head Vocabulary Gradients FSDP ReduceScatter",
                collective_type="ReduceScatter",
                axis="FSDP",
                volume_formula="D * V * bytes_fsdp_rs / TP",
                comm_group="fsdp",
                dtype=ctx.fsdp_rs_dtype,
                num_calls=1.0,
            ),
        ])
    if not tied:
        comm_terms.extend(
            ctx.dp_grad_allreduce(
                "LM Head Vocabulary Gradients DP AllReduce",
                f"D * V / {fsdp_div}",
            ))

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name
        or "LM Vocabulary Head + Cross-Entropy (Training)",
        category=DEFAULT_CATEGORY,
        regime="training",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name=f"LM Head Projection Fwd + Bwd ({mult}x)",
                formula=f"{mult} * 2 * (B / {dp_batch_div}) * S * D * V / TP",
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ),
            # ASSUMPTION: ~10 VPU ops per vocabulary logit for forward + backward
            # cross-entropy softmax loss.
            ComputeTerm(
                name="Cross-Entropy Softmax Loss Fwd + Bwd",
                formula=f"10 * (B / {dp_batch_div}) * S * V / TP",
                pipe="Peak_VPU",
                op_kind="elementwise",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="LM Head Weights Read (Fwd + Bwd)",
                formula=f"(2 + {remat}) * D * V * bytes_weight_read / TP",
                dtype=ctx.weight_read_dtype,
                tensor_class="weight",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="LM Head Weight Gradients Write",
                formula="D * V * bytes_grad / TP",
                dtype=ctx.grad_dtype,
                tensor_class="gradient",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="Hidden States & Logits Read/Write",
                formula=(f"2 * ((B / {sp_batch_div}) * S * D + (B /"
                         f" {dp_batch_div}) * S * V / TP) * bytes_act"),
                dtype=ctx.act_dtype,
                tensor_class="io",
                op_kind="matmul",
            ),
            MemoryTerm(
                name=
                "LM Head Per-GEMM Transient Activations & Gradients Read/Write",
                formula=(f"{mult - 2} * ((B / {sp_batch_div}) * S * D + (B /"
                         f" {dp_batch_div}) * S * V / TP) * bytes_act"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ),
        ],
        comm_terms=comm_terms,
        weight_bytes_formula=weight_formula,
    )
    return ctx.evaluate(out)


def compute_component(ctx: ComponentContext) -> ComponentOutput:
    if ctx.regime == "decode":
        return compute_decode(ctx)
    if ctx.regime == "training":
        return compute_training(ctx)
    return compute_prefill(ctx)

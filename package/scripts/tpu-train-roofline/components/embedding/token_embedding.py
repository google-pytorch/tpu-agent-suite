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
"""Token vocabulary embedding component supporting prefill, decode, and training."""

from __future__ import annotations

from core.types import (CommTerm, ComponentContext, ComponentOutput,
                        ComputeTerm, MemoryTerm, OpDescriptor,
                        make_comm_ops_from_terms, make_mxu_op, make_vpu_op)

COMPONENT_ID = "embedding/token_embedding"
DEFAULT_CATEGORY = "Embedding"


def _build_embedding_op_descriptors(
    ctx: ComponentContext,
    evaluated: ComponentOutput,
    *,
    as_matmul: bool = False,
) -> list[OpDescriptor]:
    """Builds per-step OpDescriptors for prefill or decode token embedding."""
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
    if as_matmul:
        op = make_mxu_op(
            ctx,
            "Embedding: Token Table GEMM",
            m=t_loc,
            k=v_dim,
            n=d_dim / tp,
            act_bytes=2.0 * t_loc * (d_dim / tp) * b_act,
            weight_resident_bytes=evaluated.weight_bytes,
            is_per_step=True,
        )
    else:
        op = make_vpu_op(
            ctx,
            "Embedding: Token Lookup",
            elems=t_loc * (d_dim / tp),
            flops=0.0,
            act_bytes=2.0 * t_loc * (d_dim / tp) * b_act,
            weight_resident_bytes=evaluated.weight_bytes,
            is_per_step=True,
        )
    return [
        op,
        *make_comm_ops_from_terms(evaluated.comm_terms, is_per_step=True),
    ]


def compute_prefill(ctx: ComponentContext) -> ComponentOutput:
    """Prefill: Token table gather (or full GEMM when input_embedding_as_matmul is True)."""
    tok_expr = ctx.active_tok_expr()
    compute_terms: list[ComputeTerm] = []
    if ctx.conventions.input_embedding_as_matmul:
        compute_terms.append(
            ComputeTerm(
                name="Input Embedding Vocabulary GEMM",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * V * D / TP",
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ))
    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Token Embedding (Prefill)",
        category=DEFAULT_CATEGORY,
        regime="prefill",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=compute_terms,
        memory_terms=[
            MemoryTerm(
                name="Token Embedding Table Gather & Output Write",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * D * bytes_act / TP",
                dtype=ctx.act_dtype,
                tensor_class="io",
                op_kind="matmul" if ctx.conventions.input_embedding_as_matmul
                else "elementwise",
            ),
        ],
        comm_terms=[
            CommTerm(
                name="Embedding TP AllGather / AllReduce",
                collective_type="AllGather",
                axis="TP",
                volume_formula=f"(B / Attn_DP) * {tok_expr} * D * bytes_act",
                pipe=ctx.tp_comm_pipe,
                comm_group="tp_ep",
                dtype=ctx.act_dtype,
            )
        ],
        weight_bytes_formula="V * D * bytes_weight / TP",
    )
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_embedding_op_descriptors(
        ctx,
        evaluated,
        as_matmul=bool(ctx.conventions.input_embedding_as_matmul),
    )
    return evaluated


def compute_decode(ctx: ComponentContext) -> ComponentOutput:
    """Decode (S_q = 1): Single-token embedding lookup per sequence."""
    tok_expr = ctx.active_tok_expr()
    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Token Embedding (Decode)",
        category=DEFAULT_CATEGORY,
        regime="decode",
        layer_count_formula=ctx.layer_count_formula,
        memory_terms=[
            MemoryTerm(
                name="Token Embedding Lookup & Activation Write",
                formula=f"2 * (B / Attn_DP) * {tok_expr} * D * bytes_act / TP",
                dtype=ctx.act_dtype,
                tensor_class="io",
                op_kind="elementwise",
            ),
        ],
        comm_terms=[
            CommTerm(
                name="Embedding TP AllGather",
                collective_type="AllGather",
                axis="TP",
                volume_formula=f"(B / Attn_DP) * {tok_expr} * D * bytes_act",
                pipe=ctx.tp_comm_pipe,
                comm_group="tp_ep",
                dtype=ctx.act_dtype,
            )
        ],
        weight_bytes_formula="V * D * bytes_weight / TP",
    )
    evaluated = ctx.evaluate(out)
    evaluated.op_descriptors = _build_embedding_op_descriptors(ctx,
                                                               evaluated,
                                                               as_matmul=False)
    return evaluated


def compute_training(ctx: ComponentContext) -> ComponentOutput:
    """Training: Forward lookup/GEMM + backward weight gradient scatter/GEMM + FSDP."""
    batch_div = "(DP * EP * FSDP * CP * TP)"
    compute_terms: list[ComputeTerm] = []
    if ctx.conventions.input_embedding_as_matmul:
        compute_terms.append(
            ComputeTerm(
                name="Input Embedding Forward & Backward GEMMs",
                formula=f"4 * (B / {batch_div}) * S * V * D",
                pipe=ctx.proj_compute_pipe,
                op_kind="matmul",
            ))

    fsdp_div = "(TP * FSDP)" if ctx.conventions.fsdp_shards_vocab_tables else "TP"
    comm_terms: list[CommTerm] = []
    if ctx.conventions.fsdp_shards_vocab_tables:
        ag_calls = ctx.fsdp_ag_calls(is_vocab=True)
        comm_terms.extend([
            CommTerm(
                name="Embedding Table FSDP AllGather",
                collective_type="AllGather",
                axis="FSDP",
                volume_formula="V * D * bytes_fsdp_ag / TP",
                comm_group="fsdp",
                dtype=ctx.fsdp_ag_dtype,
                num_calls=ag_calls,
            ),
            CommTerm(
                name="Embedding Table FSDP ReduceScatter",
                collective_type="ReduceScatter",
                axis="FSDP",
                volume_formula="V * D * bytes_fsdp_rs / TP",
                comm_group="fsdp",
                dtype=ctx.fsdp_rs_dtype,
                num_calls=1.0,
            ),
        ])
    comm_terms.extend(
        ctx.dp_grad_allreduce("Embedding Table Gradients DP AllReduce",
                              f"V * D / {fsdp_div}"))

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Token Embedding (Training)",
        category=DEFAULT_CATEGORY,
        regime="training",
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=compute_terms,
        memory_terms=[
            MemoryTerm(
                name="Embedding Table Read & Gradient Scatter",
                formula=(f"2 * (B / {batch_div}) * S * D * bytes_act + V * D *"
                         " (bytes_weight_read + bytes_grad) / TP"),
                dtype=ctx.act_dtype,
                tensor_class="io",
                op_kind="matmul" if ctx.conventions.input_embedding_as_matmul
                else "elementwise",
            ),
        ],
        comm_terms=comm_terms,
        weight_bytes_formula=f"V * D * bytes_weight / {fsdp_div}",
    )
    return ctx.evaluate(out)


def compute_component(ctx: ComponentContext) -> ComponentOutput:
    if ctx.regime == "decode":
        return compute_decode(ctx)
    if ctx.regime == "training":
        return compute_training(ctx)
    return compute_prefill(ctx)

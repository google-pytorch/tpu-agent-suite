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
"""General / Batched / Grouped Matrix Multiplication (GEMM) primitive component."""

from __future__ import annotations

from core.types import (ComponentContext, ComponentOutput, ComputeTerm,
                        MemoryTerm)

COMPONENT_ID = "primitives/matmul"
DEFAULT_CATEGORY = "Primitive"


def _compute(ctx: ComponentContext) -> ComponentOutput:
    g_expr = str(ctx.param("batch_groups", 1))
    m_expr = str(ctx.params.get("M", 1024))
    n_expr = str(ctx.params.get("N", 1024))
    k_expr = str(ctx.params.get("K", 1024))
    rhs_class = str(ctx.param("rhs_tensor_class", "weight"))
    pipe = str(ctx.param("pipe", ctx.proj_compute_pipe))

    if ctx.conventions.mxu_contraction_padding:
        # D: Pad only the contraction dimension K up to MXU_DIM (256 on TPU)
        # when K < MXU_DIM, matching make_mxu_op and core/evaluator.py [CT-arch].
        k_eff = f"max({k_expr}, MXU_DIM)"
    else:
        k_eff = k_expr

    if rhs_class == "activation":
        rhs_bytes_sym = "bytes_act"
        rhs_dtype = ctx.act_dtype
    elif rhs_class == "kv_cache":
        rhs_bytes_sym = "bytes_kv"
        rhs_dtype = ctx.kv_dtype
    else:
        rhs_bytes_sym = "bytes_weight_read"
        rhs_dtype = ctx.weight_read_dtype

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Matrix Multiplication (GEMM) Primitive",
        category=DEFAULT_CATEGORY,
        regime=ctx.regime,
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name="Batched / Grouped Matrix Contraction",
                formula=f"2 * ({g_expr}) * ({m_expr}) * ({n_expr}) * ({k_eff})",
                pipe=pipe,
                op_kind="matmul",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="LHS Activation Read & Output Write",
                formula=(
                    f"({g_expr}) * (({m_expr}) * ({k_expr}) + ({m_expr}) *"
                    f" ({n_expr})) * bytes_act"),
                dtype=ctx.act_dtype,
                tensor_class="activation",
                op_kind="matmul",
            ),
            MemoryTerm(
                name="RHS Matrix Read",
                formula=(
                    f"({g_expr}) * ({k_expr}) * ({n_expr}) * {rhs_bytes_sym}"),
                dtype=rhs_dtype,
                tensor_class=rhs_class,  # type: ignore[arg-type]
                op_kind="matmul",
            ),
        ],
        weight_bytes_formula=(
            f"({g_expr}) * ({k_expr}) * ({n_expr}) * bytes_weight"
            if rhs_class == "weight" else "0"),
    )
    return ctx.evaluate(out)


def compute_prefill(ctx: ComponentContext) -> ComponentOutput:
    return _compute(ctx)


def compute_decode(ctx: ComponentContext) -> ComponentOutput:
    return _compute(ctx)


def compute_training(ctx: ComponentContext) -> ComponentOutput:
    return _compute(ctx)


def compute_component(ctx: ComponentContext) -> ComponentOutput:
    return _compute(ctx)

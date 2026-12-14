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
"""Declarative custom fused kernel / novel block primitive for analytic_roofline.

Prices unimplemented or novel Pallas/Tokamak/custom blocks inside a single
`max(T_mxu + T_vpu, T_hbm, T_comm)` roofline bound from inline algebraic
`compute_terms`, `memory_terms`, `comm_terms`, and static footprint formulas.
"""

from __future__ import annotations

from typing import Any

from core.types import (CommTerm, ComponentContext, ComponentOutput,
                        ComputeTerm, MemoryTerm)

COMPONENT_ID = "primitives/custom_kernel"
DEFAULT_CATEGORY = "Custom Kernel"


def _compute(ctx: ComponentContext) -> ComponentOutput:
    raw_compute = ctx.param("compute_terms", []) or []
    raw_memory = ctx.param("memory_terms", []) or []
    raw_comm = ctx.param("comm_terms", []) or []
    category = str(ctx.param("category", DEFAULT_CATEGORY))
    weight_bytes = str(ctx.param("weight_bytes_formula", "0"))
    kv_bytes = str(ctx.param("kv_cache_bytes_formula", "0"))
    act_stash_bytes = str(ctx.param("activation_stash_bytes_formula", "0"))
    vmem_peak_bytes = str(ctx.param("vmem_peak_bytes_formula", "0"))

    compute_terms: list[ComputeTerm] = []
    for idx, item in enumerate(raw_compute):
        if not isinstance(item, dict):
            continue
        compute_terms.append(
            ComputeTerm(
                name=str(item.get("name", f"Custom Compute Term {idx + 1}")),
                formula=str(item.get("formula", "0")),
                pipe=str(item.get("pipe", ctx.proj_compute_pipe)),
                op_kind=str(item.get("op_kind",
                                     "matmul")),  # type: ignore[arg-type]
                contraction_dim_formula=str(
                    item.get("contraction_dim_formula", "")),
                note=str(item.get("note", "")),
            ))

    memory_terms: list[MemoryTerm] = []
    for idx, item in enumerate(raw_memory):
        if not isinstance(item, dict):
            continue
        vmem_grp: Any = item.get("vmem_fusible_group", None)
        memory_terms.append(
            MemoryTerm(
                name=str(item.get("name", f"Custom Memory Term {idx + 1}")),
                formula=str(item.get("formula", "0")),
                pipe=str(item.get("pipe", "BW_HBM")),
                dtype=str(item.get("dtype", ctx.act_dtype)),
                tensor_class=str(item.get(
                    "tensor_class", "activation")),  # type: ignore[arg-type]
                op_kind=str(item.get("op_kind",
                                     "matmul")),  # type: ignore[arg-type]
                vmem_fusible_group=vmem_grp,
                note=str(item.get("note", "")),
            ))

    comm_terms: list[CommTerm] = []
    for idx, item in enumerate(raw_comm):
        if not isinstance(item, dict):
            continue
        vol = str(
            item.get("volume_formula") or item.get("payload_bytes") or "0")
        comm_terms.append(
            CommTerm(
                name=str(item.get("name", f"Custom Collective {idx + 1}")),
                collective_type=str(item.get(
                    "collective_type", "AllReduce")),  # type: ignore[arg-type]
                axis=str(item.get("axis", "TP")),
                volume_formula=vol,
                pipe=str(item.get("pipe", ctx.tp_comm_pipe)),
                comm_group=str(item.get("comm_group",
                                        "tp_ep")),  # type: ignore[arg-type]
                dtype=str(item.get("dtype", ctx.act_dtype)),
                num_calls=float(item.get("num_calls", 1.0)),
                note=str(item.get("note", "")),
            ))

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Custom Fused Kernel",
        category=category,
        regime=ctx.regime,
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=compute_terms,
        memory_terms=memory_terms,
        comm_terms=comm_terms,
        weight_bytes_formula=weight_bytes,
        kv_cache_bytes_formula=kv_bytes,
        activation_stash_bytes_formula=act_stash_bytes,
        vmem_peak_bytes_formula=vmem_peak_bytes,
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

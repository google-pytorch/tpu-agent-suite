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
"""Explicit HBM <-> VMEM DMA transfer primitive component."""

from __future__ import annotations

from core.types import ComponentContext, ComponentOutput, MemoryTerm

COMPONENT_ID = "primitives/hbm_dma"
DEFAULT_CATEGORY = "Primitive"


def _compute(ctx: ComponentContext) -> ComponentOutput:
    bytes_formula = str(ctx.param("bytes_transferred", "0"))
    tensor_class = str(ctx.param("tensor_class", "io"))
    vmem_group = ctx.param("vmem_fusible_group", None)

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "Explicit HBM <-> VMEM DMA Transfer",
        category=DEFAULT_CATEGORY,
        regime=ctx.regime,
        layer_count_formula=ctx.layer_count_formula,
        memory_terms=[
            MemoryTerm(
                name="HBM <-> VMEM DMA Transfer",
                formula=bytes_formula,
                tensor_class=tensor_class,  # type: ignore[arg-type]
                op_kind="elementwise",
                vmem_fusible_group=vmem_group,
            ),
        ],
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

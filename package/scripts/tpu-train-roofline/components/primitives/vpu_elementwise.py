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
"""Vector Processing Unit (VPU) elementwise / SFU / reduction primitive component."""

from __future__ import annotations

from core.types import (ComponentContext, ComponentOutput, ComputeTerm,
                        MemoryTerm)

COMPONENT_ID = "primitives/vpu_elementwise"
DEFAULT_CATEGORY = "Primitive"


def _compute(ctx: ComponentContext) -> ComponentOutput:
    num_elements = str(ctx.param("num_elements", "1048576"))
    ops_per_elem = str(ctx.param("ops_per_element", "1"))
    bytes_read = str(ctx.param("bytes_read", "0"))
    bytes_written = str(ctx.param("bytes_written", "0"))
    tensor_class = str(ctx.param("tensor_class", "activation"))
    vmem_group = ctx.param("vmem_fusible_group", None)

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name or "VPU Elementwise / Reduction Primitive",
        category=DEFAULT_CATEGORY,
        regime=ctx.regime,
        layer_count_formula=ctx.layer_count_formula,
        compute_terms=[
            ComputeTerm(
                name="VPU Vector / SFU / Reduction Ops",
                formula=f"({num_elements}) * ({ops_per_elem})",
                pipe="Peak_VPU",
                op_kind="elementwise",
            ),
        ],
        memory_terms=[
            MemoryTerm(
                name="VPU HBM Read & Write",
                formula=f"({bytes_read}) + ({bytes_written})",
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

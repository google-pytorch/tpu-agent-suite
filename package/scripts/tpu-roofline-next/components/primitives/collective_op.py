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
"""Standalone collective communication primitive component."""

from __future__ import annotations

from core.types import CommTerm, ComponentContext, ComponentOutput

COMPONENT_ID = "primitives/collective_op"
DEFAULT_CATEGORY = "Primitive"


def _compute(ctx: ComponentContext) -> ComponentOutput:
    ctype_raw = str(ctx.param("collective_type", "AllReduce"))
    vol_formula = str(ctx.param("payload_bytes", "1048576"))
    axis = str(ctx.param("axis", "TP"))
    comm_group = str(ctx.param("comm_group", "tp_ep"))

    out = ComponentOutput(
        component_id=COMPONENT_ID,
        name=ctx.instance_name
        or f"Standalone {ctype_raw} Collective ({axis})",
        category=DEFAULT_CATEGORY,
        regime=ctx.regime,
        layer_count_formula=ctx.layer_count_formula,
        comm_terms=[
            CommTerm(
                name=f"{ctype_raw} over {axis}",
                collective_type=ctype_raw,  # type: ignore[arg-type]
                axis=axis,
                volume_formula=vol_formula,
                comm_group=comm_group,  # type: ignore[arg-type]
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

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
"""Analytic Roofline Engine: Public Python API."""

from __future__ import annotations

import copy
import dataclasses
import os
from typing import Any

from core.aggregator import assemble_results
from core.fusion import (FusionEvalResult, FusionPolicy, FusionValidationError,
                         OpGraph, build_op_graph, evaluate_fusion_groups,
                         maximal_non_barrier_groups)
from core.registry import (inspect_component_metadata, invoke_component,
                           list_available_components, list_components_catalog)
from core.resolver import list_presets, load_preset_file, resolve_input_spec
from core.types import ComponentContext, ComponentOutput

__version__ = "0.1.0"
DEFAULT_SKILL_FILE = "skills/tpu-train-roofline/SKILL.md"


@dataclasses.dataclass
class RooflineRunResult:
    """Structured result returned by a deterministic analytic_roofline evaluation."""

    engine_id: str = "analytic_roofline"
    citation_prefix: str = "analytic_roofline "
    regime: str = "decode"
    call_spec: dict[str, Any] = dataclasses.field(default_factory=dict)
    native_result: dict[str, Any] = dataclasses.field(default_factory=dict)
    engine_spec: dict[str, Any] = dataclasses.field(default_factory=dict)
    resolved_model_info: dict[str,
                              Any] = dataclasses.field(default_factory=dict)
    resolved_hw_info: dict[str, Any] = dataclasses.field(default_factory=dict)
    hbm_budget: dict[str, Any] | None = None
    raw_outputs: list[tuple[ComponentOutput,
                            ComponentContext]] = (dataclasses.field(
                                default_factory=list))
    symbols: dict[str, float | int] = dataclasses.field(default_factory=dict)


def evaluate_roofline_spec(
    spec_dict: dict[str, Any] | Any, ) -> RooflineRunResult:
    """Normalizes `spec_dict`, runs `evaluate_roofline`, and returns `RooflineRunResult`."""
    import call_spec
    import presets

    if isinstance(spec_dict, (str, os.PathLike)):
        loaded = call_spec.load_and_validate_call_spec(spec_dict)
        raw_spec = dict(loaded)
    elif isinstance(spec_dict, call_spec.RooflineCallSpec):
        raw_spec = spec_dict.to_dict()
    else:
        raw_spec = copy.deepcopy(dict(spec_dict))

    engine_input = presets.normalize_to_engine_spec(raw_spec)
    meta = dict(engine_input.get("_meta", {}))
    clean_input = {k: v for k, v in engine_input.items() if k != "_meta"}

    workload = resolve_input_spec(clean_input)
    raw_outputs: list[tuple[ComponentOutput, ComponentContext]] = []
    for cspec, ctx in workload.component_contexts:
        comp_id = str(cspec["component"])
        out = invoke_component(comp_id, ctx)
        raw_outputs.append((out, ctx))
    native_res = assemble_results(workload, raw_outputs)
    hbm = dict(native_res.get("hbm_budget") or {})

    return RooflineRunResult(
        engine_id="analytic_roofline",
        citation_prefix="analytic_roofline ",
        regime=str(clean_input.get("regime", "decode")),
        call_spec=raw_spec,
        native_result=native_res,
        engine_spec=engine_input,
        resolved_model_info={
            "name": meta.get("resolved_model_name", "custom"),
            "parameters": dict(native_res.get("parameters", {})),
        },
        resolved_hw_info={
            "name":
            meta.get("requested_hardware",
                     clean_input.get("hardware_preset", "")),
            "base_hardware":
            clean_input.get("hardware_preset", ""),
            "description":
            meta.get("hardware_description", ""),
            "parameters":
            dict(native_res.get("parameters", {})),
        },
        hbm_budget=hbm if hbm else None,
        raw_outputs=raw_outputs,
        symbols=dict(workload.symbols),
    )


def evaluate_to_roofline_ir(
    spec_dict: dict[str, Any] | Any,
    *,
    skill_file: str = DEFAULT_SKILL_FILE,
) -> dict[str, Any]:
    """Evaluates `spec_dict` with `analytic_roofline` and translates into `schemas/roofline-output.json` IR."""
    import translator

    run_res = evaluate_roofline_spec(spec_dict)
    return translator.translate_to_roofline_ir(run_res, skill_file=skill_file)


__all__ = [
    "RooflineRunResult",
    "evaluate_roofline_spec",
    "evaluate_to_roofline_ir",
    "__version__",
    "evaluate_roofline",
    "list_presets",
    "load_preset_file",
    "list_available_components",
    "list_components_catalog",
    "inspect_component_metadata",
    "OpGraph",
    "FusionPolicy",
    "FusionEvalResult",
    "FusionValidationError",
    "build_op_graph",
    "evaluate_fusion_groups",
    "maximal_non_barrier_groups",
]


def evaluate_roofline(input_spec: dict[str, Any]) -> dict[str, Any]:
    """Executes a deterministic analytic_roofline evaluation from an input JSON dictionary."""
    workload = resolve_input_spec(input_spec)
    raw_outputs: list[tuple[ComponentOutput, ComponentContext]] = []

    for cspec, ctx in workload.component_contexts:
        comp_id = str(cspec["component"])
        out = invoke_component(comp_id, ctx)
        raw_outputs.append((out, ctx))

    return assemble_results(workload, raw_outputs)

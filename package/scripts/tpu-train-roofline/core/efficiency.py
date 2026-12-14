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
"""Hardware capability and convention resolution for analytic_roofline."""

from __future__ import annotations

from typing import Any

from core.conventions import ModelingConventions

REQUIRED_HW_KEYS: tuple[str, ...] = (
    "Peak_MXU_BF16",
    "Peak_MXU_FP8",
    "Peak_VPU",
    "BW_HBM",
    "BW_ICI",
    "BW_DCN",
    "HBM_CAPACITY_GB",
    "VMEM_CAPACITY_MB",
    "ICI_AXES",
    "ICI_DIRECTIONS_PER_AXIS",
    "MXU_DIM",
)


def resolve_hardware_symbols(
    hw_preset_data: dict[str, Any],
    hw_overrides: dict[str, Any],
    conventions: ModelingConventions,
) -> dict[str, float | int]:
    """Resolves hardware capability symbols from preset, overrides, and conventions."""
    raw_params = dict(hw_preset_data.get("parameters", {}))
    raw_params.update(hw_overrides)

    symbols: dict[str, float | int] = {}
    for k, v in raw_params.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            symbols[k] = v

    # A (assumption): neutral defaults for single-device / single-TensorCore
    # presets when omitted.
    symbols.setdefault("devices_per_chip", 1)
    symbols.setdefault("tensor_cores_per_chip", 1)

    missing = [k for k in REQUIRED_HW_KEYS if k not in symbols]
    if (int(symbols.get("tensor_cores_per_chip", 1)) > 1
            and "BW_D2D" not in symbols
            and conventions.core_to_core_bw_gbs is None):
        missing.append("BW_D2D")
    if (conventions.pricing_model == "roofline_with_link_latency"
            and "ICI_LATENCY_US" not in symbols
            and conventions.ici_latency_us_per_hop is None):
        missing.append("ICI_LATENCY_US")
    if missing:
        raise ValueError(
            "Hardware specification is missing required parameters:"
            f" {', '.join(missing)}")

    symbols.setdefault("Peak_VPU_BF16", float(symbols["Peak_VPU"]))
    symbols.setdefault("Peak_VPU_FP32", float(symbols["Peak_VPU"]) / 2.0)

    units_per_chip = max(
        float(symbols.get("devices_per_chip", 1)),
        float(symbols.get("tensor_cores_per_chip", 1)),
    )
    # Per-device / per-TensorCore vs per-chip scaling: if preset defines
    # per-device or per-TensorCore rates and convention gives per-chip rates,
    # convert per-chip convention to the working unit unless rates_are_per_chip is
    # explicitly set.
    if raw_params.get("rates_are_per_chip", False):
        chip_divisor = 1.0
    elif raw_params.get("rates_are_per_device", False) or units_per_chip > 1.0:
        chip_divisor = units_per_chip
    else:
        chip_divisor = 1.0

    base_bf16 = float(symbols["Peak_MXU_BF16"])
    base_fp8 = float(symbols["Peak_MXU_FP8"])
    fp8_bf16_ratio = (base_fp8 / base_bf16) if base_bf16 > 0 else 1.0

    # Apply Hardware ModelingConventions ("Conventions Win")
    if conventions.peak_bf16_tflops_per_chip is not None:
        symbols["Peak_MXU_BF16"] = (conventions.peak_bf16_tflops_per_chip /
                                    chip_divisor)
        if conventions.peak_fp8_tflops_per_chip is None:
            symbols["Peak_MXU_FP8"] = fp8_bf16_ratio * float(
                symbols["Peak_MXU_BF16"])

    if conventions.peak_fp8_tflops_per_chip is not None:
        symbols["Peak_MXU_FP8"] = (conventions.peak_fp8_tflops_per_chip /
                                   chip_divisor)

    if conventions.peak_vpu_bf16_tflops_per_chip is not None:
        symbols["Peak_VPU_BF16"] = (conventions.peak_vpu_bf16_tflops_per_chip /
                                    chip_divisor)
        symbols["Peak_VPU"] = symbols["Peak_VPU_BF16"]

    if conventions.peak_vpu_fp32_tflops_per_chip is not None:
        symbols["Peak_VPU_FP32"] = (conventions.peak_vpu_fp32_tflops_per_chip /
                                    chip_divisor)

    if conventions.hbm_bw_gbs_per_chip is not None:
        symbols["BW_HBM"] = conventions.hbm_bw_gbs_per_chip / chip_divisor

    if conventions.ici_link_bw_gbs_per_direction is not None:
        symbols["BW_ICI"] = conventions.ici_link_bw_gbs_per_direction

    if conventions.ici_flat_bw_gbs_per_device is not None:
        symbols["BW_ICI_FLAT"] = conventions.ici_flat_bw_gbs_per_device

    if conventions.core_to_core_bw_gbs is not None:
        symbols["BW_D2D"] = conventions.core_to_core_bw_gbs

    if conventions.ici_latency_us_per_hop is not None:
        symbols["ICI_LATENCY_US"] = conventions.ici_latency_us_per_hop

    return symbols

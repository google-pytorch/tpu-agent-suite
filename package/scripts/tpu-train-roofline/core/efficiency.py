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

import math
from collections.abc import Iterable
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

DIRECT_HW_SYMBOL_KEYS: frozenset[str] = frozenset({
    *REQUIRED_HW_KEYS,
    "Peak_VPU_BF16",
    "Peak_VPU_FP32",
    "BW_VMEM",
    "BW_D2D",
    "BW_ICI_FLAT",
    "ICI_LATENCY_US",
    "DCN_LATENCY_US",
    "ICI_LINK_SHARING",
    "ICI_TORUS_MIN_AXIS",
    "ICI_SLICE_CHIPS",
    "devices_per_chip",
    "tensor_cores_per_chip",
})

_NON_NEGATIVE_HW_SYMBOLS: frozenset[str] = frozenset({
    "Peak_MXU_FP8",
    "ICI_LATENCY_US",
    "DCN_LATENCY_US",
})


def _validate_direct_hw_symbol(key: str, val: Any) -> int | float:
    """Validates a direct hardware symbol override, raising ValueError on invalid values."""
    allow_zero = key in _NON_NEGATIVE_HW_SYMBOLS
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"Invalid hardware override {key!r}={val!r}; expected a number.")
    fval = float(val)
    too_small = (fval < 0.0) if allow_zero else (fval <= 0.0)
    if math.isnan(fval) or math.isinf(fval) or too_small:
        cmp_desc = "non-negative" if allow_zero else "positive"
        raise ValueError(
            f"Invalid hardware override {key!r}={val!r}; expected a {cmp_desc} number."
        )
    return val


HW_OVERRIDE_TO_SYMBOLS: dict[str, tuple[str, ...]] = {
    "bf16_tflops_per_chip": ("Peak_MXU_BF16", "Peak_MXU_FP8"),
    "peak_bf16_tflops_per_chip": ("Peak_MXU_BF16", "Peak_MXU_FP8"),
    "fp8_tflops_per_chip": ("Peak_MXU_FP8", ),
    "peak_fp8_tflops_per_chip": ("Peak_MXU_FP8", ),
    "vpu_bf16_tflops_per_chip": ("Peak_VPU", "Peak_VPU_BF16"),
    "peak_vpu_bf16_tflops_per_chip": ("Peak_VPU", "Peak_VPU_BF16"),
    "vpu_fp32_tflops_per_chip": ("Peak_VPU_FP32", ),
    "peak_vpu_fp32_tflops_per_chip": ("Peak_VPU_FP32", ),
    "hbm_bw_gbs_per_chip": ("BW_HBM", ),
    "hbm_capacity_gib_per_chip": ("HBM_CAPACITY_GB", ),
    "ici_bw_gbs_per_link": ("BW_ICI", ),
    "ici_link_bw_gbs_per_direction": ("BW_ICI", ),
    "ici_flat_bw_gbs_per_device": ("BW_ICI_FLAT", ),
    "d2d_bw_gbs": ("BW_D2D", ),
    "core_to_core_bw_gbs": ("BW_D2D", ),
    "ici_latency_us": ("ICI_LATENCY_US", ),
    "ici_latency_us_per_hop": ("ICI_LATENCY_US", ),
}

_LEGACY_HW_OVERRIDE_ALIASES: frozenset[str] = frozenset({
    "peak_bf16_tflops_per_chip",
    "peak_fp8_tflops_per_chip",
    "peak_vpu_bf16_tflops_per_chip",
    "peak_vpu_fp32_tflops_per_chip",
    "ici_link_bw_gbs_per_direction",
    "core_to_core_bw_gbs",
    "ici_latency_us_per_hop",
})

_HW_OVERRIDE_ALIAS_TO_CANONICAL: dict[str, str] = {
    "peak_bf16_tflops_per_chip": "bf16_tflops_per_chip",
    "peak_fp8_tflops_per_chip": "fp8_tflops_per_chip",
    "peak_vpu_bf16_tflops_per_chip": "vpu_bf16_tflops_per_chip",
    "peak_vpu_fp32_tflops_per_chip": "vpu_fp32_tflops_per_chip",
    "ici_link_bw_gbs_per_direction": "ici_bw_gbs_per_link",
    "core_to_core_bw_gbs": "d2d_bw_gbs",
    "ici_latency_us_per_hop": "ici_latency_us",
}

_DIRECT_HW_OVERRIDE_TO_SYMBOLS: dict[str, tuple[str, ...]] = {
    **HW_OVERRIDE_TO_SYMBOLS,
    "bf16_tflops_per_chip": ("Peak_MXU_BF16", ),
    "peak_bf16_tflops_per_chip": ("Peak_MXU_BF16", ),
}


def merge_hw_override_layers(
    *layers: dict[str, Any] | None, ) -> dict[str, Any]:
    """Merges hardware override layers from lowest to highest precedence under canonical keys."""
    merged: dict[str, Any] = {}
    for layer in layers:
        if not isinstance(layer, dict):
            continue
        # Within a layer, apply legacy aliases first so canonical keys win.
        for is_legacy in (True, False):
            for k, v in layer.items():
                if v is None or (k
                                 in _LEGACY_HW_OVERRIDE_ALIASES) != is_legacy:
                    continue
                canonical_k = _HW_OVERRIDE_ALIAS_TO_CANONICAL.get(k, k)
                merged[canonical_k] = v
    return merged


def _override_key_tier(key: str) -> int:
    """Returns precedence tier within a layer: legacy alias < canonical rate < direct symbol."""
    if key in _LEGACY_HW_OVERRIDE_ALIASES:
        return 0
    if key in HW_OVERRIDE_TO_SYMBOLS:
        return 1
    return 2


def resolve_hw_override_attribution(
    *raw_hw_override_layers: dict[str, Any] | None,
) -> dict[str, tuple[str, Any]]:
    """Maps canonical and alias hardware override keys to affected symbol provenance."""
    out: dict[str, tuple[str, Any]] = {}
    latest_bf16: tuple[str, Any] | None = None
    for raw_hw_overrides in raw_hw_override_layers:
        if not isinstance(raw_hw_overrides, dict):
            continue
        # Within each layer, apply legacy rate aliases (tier 0) < canonical rate
        # keys (tier 1) < direct canonical symbol keys (tier 2) regardless of
        # dict insertion order, matching apply_hw_override_layers precedence.
        for tier in (0, 1, 2):
            for ok, ov in raw_hw_overrides.items():
                if _override_key_tier(ok) != tier:
                    continue
                if ov is None:
                    continue
                if ok in HW_OVERRIDE_TO_SYMBOLS or ok in DIRECT_HW_SYMBOL_KEYS:
                    if isinstance(ov,
                                  bool) or not isinstance(ov, (int, float)):
                        continue
                    fval = float(ov)
                    if math.isnan(fval) or math.isinf(fval):
                        continue
                out[ok] = (ok, ov)
                for mapped_k in _DIRECT_HW_OVERRIDE_TO_SYMBOLS.get(ok, ()):
                    out[mapped_k] = (ok, ov)
                if ok in ("bf16_tflops_per_chip", "peak_bf16_tflops_per_chip"):
                    latest_bf16 = (ok, ov)
    if "Peak_MXU_FP8" not in out and latest_bf16 is not None:
        out["Peak_MXU_FP8"] = latest_bf16
    return out


def apply_hw_override_layers(
    layers: Iterable[dict[str, Any] | None],
    base_hw_params: dict[str, Any],
    *,
    chip_divisor: float = 1.0,
    extra_passthrough_last_layer: bool = False,
) -> dict[str, Any]:
    """Resolves layered hardware overrides into canonical hardware symbol overrides."""
    layer_list = list(layers)
    out: dict[str, Any] = {}
    explicit_fp8 = False
    for idx, layer in enumerate(layer_list):
        if not isinstance(layer, dict):
            continue
        clean = {k: v for k, v in layer.items() if v is not None}
        if not clean:
            continue
        is_last = idx == len(layer_list) - 1
        layer_has_explicit_fp8 = any(k in clean
                                     for k in ("fp8_tflops_per_chip",
                                               "peak_fp8_tflops_per_chip",
                                               "Peak_MXU_FP8"))
        explicit_fp8 = explicit_fp8 or layer_has_explicit_fp8
        rate_ov = extract_hw_rate_symbol_overrides(clean,
                                                   base_hw_params,
                                                   chip_divisor=chip_divisor)
        if explicit_fp8 and not layer_has_explicit_fp8:
            rate_ov.pop("Peak_MXU_FP8", None)
        out.update(rate_ov)
        for k, v in clean.items():
            if k in DIRECT_HW_SYMBOL_KEYS:
                out[k] = _validate_direct_hw_symbol(k, v)
            elif (extra_passthrough_last_layer and is_last
                  and k not in HW_OVERRIDE_TO_SYMBOLS):
                out[k] = v
    return out


def _first_numeric_override(
    hw_overrides: dict[str, Any],
    *keys: str,
    allow_zero: bool = False,
) -> float | None:
    """Returns the first valid finite numeric value among alias keys, or None."""
    for key in keys:
        if key in hw_overrides and hw_overrides[key] is not None:
            val = hw_overrides[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(
                    f"Invalid hardware override {key!r}={val!r}; expected a number."
                )
            fval = float(val)
            too_small = (fval < 0.0) if allow_zero else (fval <= 0.0)
            if math.isnan(fval) or math.isinf(fval) or too_small:
                cmp_desc = "non-negative" if allow_zero else "positive"
                raise ValueError(
                    f"Invalid hardware override {key!r}={val!r}; expected a {cmp_desc} number."
                )
            return fval
    return None


def extract_hw_rate_symbol_overrides(
    hw_overrides: dict[str, Any],
    base_hw_params: dict[str, Any],
    *,
    chip_divisor: float = 1.0,
) -> dict[str, float]:
    """Converts per-chip/link hardware override keys into canonical symbol overrides."""
    out: dict[str, float] = {}
    divisor = float(chip_divisor) if chip_divisor > 0 else 1.0

    bf16_chip = _first_numeric_override(hw_overrides, "bf16_tflops_per_chip",
                                        "peak_bf16_tflops_per_chip")
    fp8_chip = _first_numeric_override(hw_overrides,
                                       "fp8_tflops_per_chip",
                                       "peak_fp8_tflops_per_chip",
                                       allow_zero=True)
    if bf16_chip is not None:
        bf16_dev = bf16_chip / divisor
        out["Peak_MXU_BF16"] = bf16_dev
        if fp8_chip is None and hw_overrides.get("Peak_MXU_FP8") is None:
            base_bf16 = float(base_hw_params.get("Peak_MXU_BF16", 0.0) or 0.0)
            base_fp8 = float(base_hw_params.get("Peak_MXU_FP8", 0.0) or 0.0)
            fp8_bf16_ratio = (base_fp8 / base_bf16) if base_bf16 > 0 else 1.0
            out["Peak_MXU_FP8"] = bf16_dev * fp8_bf16_ratio

    if fp8_chip is not None:
        out["Peak_MXU_FP8"] = fp8_chip / divisor

    vpu_bf16_chip = _first_numeric_override(hw_overrides,
                                            "vpu_bf16_tflops_per_chip",
                                            "peak_vpu_bf16_tflops_per_chip")
    if vpu_bf16_chip is not None:
        vpu_bf16_dev = vpu_bf16_chip / divisor
        out["Peak_VPU_BF16"] = vpu_bf16_dev
        out["Peak_VPU"] = vpu_bf16_dev

    vpu_fp32_chip = _first_numeric_override(hw_overrides,
                                            "vpu_fp32_tflops_per_chip",
                                            "peak_vpu_fp32_tflops_per_chip")
    if vpu_fp32_chip is not None:
        out["Peak_VPU_FP32"] = vpu_fp32_chip / divisor

    hbm_bw_chip = _first_numeric_override(hw_overrides, "hbm_bw_gbs_per_chip")
    if hbm_bw_chip is not None:
        out["BW_HBM"] = hbm_bw_chip / divisor

    hbm_cap_chip = _first_numeric_override(hw_overrides,
                                           "hbm_capacity_gib_per_chip")
    if hbm_cap_chip is not None:
        out["HBM_CAPACITY_GB"] = hbm_cap_chip / divisor

    ici_bw = _first_numeric_override(hw_overrides, "ici_bw_gbs_per_link",
                                     "ici_link_bw_gbs_per_direction")
    if ici_bw is not None:
        out["BW_ICI"] = ici_bw

    d2d_bw = _first_numeric_override(hw_overrides, "d2d_bw_gbs",
                                     "core_to_core_bw_gbs")
    if d2d_bw is not None:
        out["BW_D2D"] = d2d_bw

    ici_lat = _first_numeric_override(hw_overrides,
                                      "ici_latency_us",
                                      "ici_latency_us_per_hop",
                                      allow_zero=True)
    if ici_lat is not None:
        out["ICI_LATENCY_US"] = ici_lat

    ici_flat_bw = _first_numeric_override(hw_overrides,
                                          "ici_flat_bw_gbs_per_device")
    if ici_flat_bw is not None:
        out["BW_ICI_FLAT"] = ici_flat_bw

    return out


def resolve_hardware_symbols(
    hw_preset_data: dict[str, Any],
    hw_overrides: dict[str, Any],
    conventions: ModelingConventions,
) -> dict[str, float | int]:
    """Resolves hardware capability symbols from preset, overrides, and conventions."""
    clean_overrides = {k: v for k, v in hw_overrides.items() if v is not None}
    for k, v in clean_overrides.items():
        if k in DIRECT_HW_SYMBOL_KEYS:
            _validate_direct_hw_symbol(k, v)
    base_params = dict(hw_preset_data.get("parameters", {}))
    raw_params = dict(base_params)
    raw_params.update(clean_overrides)

    symbols: dict[str, float | int] = {}
    for k, v in raw_params.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            symbols[k] = v

    # A (assumption): neutral defaults for single-device / single-TensorCore
    # presets when omitted.
    symbols.setdefault("devices_per_chip", 1)
    symbols.setdefault("tensor_cores_per_chip", 1)

    units_per_chip = max(
        float(symbols.get("devices_per_chip", 1)),
        float(symbols.get("tensor_cores_per_chip", 1)),
    )
    # Per-device / per-TensorCore vs per-chip scaling: if preset defines
    # per-device or per-TensorCore rates and overrides give per-chip rates,
    # convert per-chip rates to the working unit unless rates_are_per_chip is
    # explicitly set.
    if raw_params.get("rates_are_per_chip", False):
        chip_divisor = 1.0
    elif raw_params.get("rates_are_per_device", False) or units_per_chip > 1.0:
        chip_divisor = units_per_chip
    else:
        chip_divisor = 1.0

    # Apply per-chip/link hw_overrides aliases for symbols not already passed
    # directly as canonical symbol keys (e.g. by presets.py).
    rate_symbol_overrides = extract_hw_rate_symbol_overrides(
        clean_overrides, base_params, chip_divisor=chip_divisor)
    for sym_key, sym_val in rate_symbol_overrides.items():
        if sym_key not in clean_overrides:
            symbols[sym_key] = sym_val

    missing = [k for k in REQUIRED_HW_KEYS if k not in symbols]
    if (int(symbols.get("tensor_cores_per_chip", 1)) > 1
            and "BW_D2D" not in symbols):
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

    if conventions.ici_flat_bw_gbs_per_device is not None:
        symbols["BW_ICI_FLAT"] = conventions.ici_flat_bw_gbs_per_device

    if conventions.ici_latency_us_per_hop is not None:
        symbols["ICI_LATENCY_US"] = conventions.ici_latency_us_per_hop

    return symbols

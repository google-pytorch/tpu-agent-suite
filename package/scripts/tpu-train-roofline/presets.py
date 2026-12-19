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
"""Preset catalog and RooflineCallSpec normalizer for the analytic_roofline engine."""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Sequence
from typing import Any

from core import resolver as hw_resolver
from core.aggregator import indexer_layer_ids, spread_layer_ids
from core.conventions import unwrap_convention_entry
from core.efficiency import (_first_numeric_override, apply_hw_override_layers,
                             merge_hw_override_layers)
from core.types import dtype_to_bytes

# Hardware catalog built programmatically from per-family topology tables.
# TPU7x 3D torus slice shapes follow [CT-7x] (multiples of 4 along A x B x C up
# to 9,216 chips per pod, plus small sub-slices); TPU v6e 2D torus slice shapes
# follow [CT-v6e] (up to 16x16 = 256 chips per pod); TPU v5p 3D torus slice
# shapes follow [CT-v5p]; TPU v5e 2D torus slice shapes follow [CT-v5e].
_HW_FAMILY_SPECS: tuple[tuple[str, str, str, str, tuple[int, ...],
                              tuple[tuple[int, ...], ...]], ...] = (
                                  (
                                      "tpu_v7x",
                                      "v7x",
                                      "TPU7x (Ironwood)",
                                      "[CT-7x]",
                                      (4, 4, 4),
                                      (
                                          (1, 1, 1),
                                          (2, 2, 1),
                                          (2, 2, 2),
                                          (2, 2, 4),
                                          (2, 4, 4),
                                          (4, 4, 4),
                                          (4, 4, 8),
                                          (4, 8, 8),
                                          (8, 8, 8),
                                          (8, 8, 16),
                                          (8, 16, 16),
                                          (16, 16, 16),
                                          (8, 16, 64),
                                      ),
                                  ),
                                  (
                                      "tpu_v6e",
                                      "v6e",
                                      "TPU v6e (Trillium)",
                                      "[CT-v6e]",
                                      (2, 4),
                                      (
                                          (1, 1),
                                          (2, 2),
                                          (2, 4),
                                          (4, 4),
                                          (4, 8),
                                          (8, 8),
                                          (8, 16),
                                          (16, 16),
                                      ),
                                  ),
                                  (
                                      "tpu_v5p",
                                      "v5p",
                                      "TPU v5p",
                                      "[CT-v5p]",
                                      (4, 4, 4),
                                      (
                                          (1, 1, 1),
                                          (2, 2, 1),
                                          (2, 2, 2),
                                          (2, 2, 4),
                                          (2, 4, 4),
                                          (4, 4, 4),
                                          (4, 4, 8),
                                          (4, 8, 8),
                                          (8, 8, 8),
                                          (8, 8, 16),
                                          (8, 16, 16),
                                          (16, 16, 16),
                                          (16, 16, 24),
                                      ),
                                  ),
                                  (
                                      "tpu_v5e",
                                      "v5e",
                                      "TPU v5e (v5litepod)",
                                      "[CT-v5e]",
                                      (2, 4),
                                      (
                                          (1, 1),
                                          (2, 2),
                                          (2, 4),
                                          (4, 4),
                                          (4, 8),
                                          (8, 8),
                                          (8, 16),
                                          (16, 16),
                                      ),
                                  ),
                              )


def _build_hw_catalog() -> dict[str, tuple[str, tuple[int, ...], str]]:
    catalog: dict[str, tuple[str, tuple[int, ...], str]] = {}
    for hw_id, prefix, label, cite, default_topo, topos in _HW_FAMILY_SPECS:
        catalog[hw_id] = (hw_id, default_topo, f"{label} {cite}")
        for topo in topos:
            chips = int(math.prod(topo))
            topo_str = "x".join(str(d) for d in topo)
            desc = f"{label} {chips}-chip ({topo_str}) slice {cite}"
            catalog[f"{prefix}_{chips}"] = (hw_id, topo, desc)
            if len(topo) == 3 and chips < 8192:
                catalog[f"{prefix}_{topo_str}"] = (hw_id, topo, desc)
    catalog["v7x_2pods_16K"] = (
        "tpu_v7x",
        (2, 8, 16, 64),
        ("TPU7x (Ironwood) 16384-chip multi-slice (2 x 8x16x64 slices over"
         " DCN) [CT-7x]"),
    )
    catalog["v7x_4pods_32K"] = (
        "tpu_v7x",
        (4, 8, 16, 64),
        ("TPU7x (Ironwood) 32768-chip multi-slice (4 x 8x16x64 slices over"
         " DCN) [CT-7x]"),
    )
    return catalog


HW_CATALOG: dict[str, tuple[str, tuple[int, ...], str]] = _build_hw_catalog()

# GCP hyphenated ACCELERATOR_TYPE strings for dual-TensorCore-per-chip
# generations count TensorCores (2 per chip), e.g. v5p-8 = 4 chips (2x2x1),
# tpu7x-8 = 4 chips (2x2x1). Internal underscore catalog keys (v5p_8, v7x_8)
# count physical chips.
_GCP_TENSORCORE_COUNT_FAMILIES: frozenset[str] = frozenset(
    {"tpu_v5p", "tpu_v7x"})

_FULL_AXIS_BY_HW: dict[str, int] = {
    "tpu_v7x": 4,
    "tpu_v5p": 4,
    "tpu_v6e": 16,
    "tpu_v5e": 16,
}

_MAX_ICI_AXES_BY_HW: dict[str, int] = {
    "tpu_v7x": 3,
    "tpu_v5p": 3,
    "tpu_v6e": 2,
    "tpu_v5e": 2,
}

_GEN_TO_HW_PRESET: dict[str, tuple[str, str]] = {
    "tpu7x": ("tpu_v7x", "v7x"),
    "v7x": ("tpu_v7x", "v7x"),
    "tpu_v7x": ("tpu_v7x", "v7x"),
    "ironwood": ("tpu_v7x", "v7x"),
    "tpu6e": ("tpu_v6e", "v6e"),
    "v6e": ("tpu_v6e", "v6e"),
    "tpu_v6e": ("tpu_v6e", "v6e"),
    "trillium": ("tpu_v6e", "v6e"),
    "tpu5p": ("tpu_v5p", "v5p"),
    "v5p": ("tpu_v5p", "v5p"),
    "tpu_v5p": ("tpu_v5p", "v5p"),
    "tpu5e": ("tpu_v5e", "v5e"),
    "v5e": ("tpu_v5e", "v5e"),
    "tpu_v5e": ("tpu_v5e", "v5e"),
    "v5litepod": ("tpu_v5e", "v5e"),
}


def _parse_topology(
    topology: str | Sequence[int] | None, ) -> tuple[int, ...] | None:
    if topology is None:
        return None
    if isinstance(topology, str):
        s = topology.strip().lower()
        if not s:
            return None
        parts = [int(p) for p in s.split("x") if p.strip()]
        return tuple(p for p in parts if p > 0) or None
    if isinstance(topology, Sequence):
        parts = [int(p) for p in topology if int(p) > 0]
        return tuple(parts) or None
    return None


def _factor_default_slice(hw_preset_id: str, chips: int) -> tuple[int, ...]:
    n = max(1, int(chips))
    is_3d = hw_preset_id in ("tpu_v7x", "tpu_v5p")
    if is_3d:
        a = round(n**(1.0 / 3.0))
        while a > 1 and n % a != 0:
            a -= 1
        rem = n // max(1, a)
        b = int(math.isqrt(rem))
        while b > 1 and rem % b != 0:
            b -= 1
        c = rem // max(1, b)
        return tuple(sorted((a, b, c)))
    a = int(math.isqrt(n))
    while a > 1 and n % a != 0:
        a -= 1
    return (a, n // max(1, a))


def _load_hw_preset_and_cores(
    hw_preset_id: str, ) -> tuple[dict[str, Any], dict[str, Any], int]:
    """Loads hardware preset data, parameters dict, and tensor_cores_per_chip."""
    hw_data = hw_resolver.load_preset_file(hw_preset_id, category="hardware")
    hw_params = dict(hw_data.get("parameters", {}))
    cores = int(
        hw_params.get(
            "tensor_cores_per_chip",
            hw_params.get("devices_per_chip", 1),
        ) or 1)
    return hw_data, hw_params, cores


def _resolve_ici_topology_overrides(
    hw_preset_id: str,
    topo: Sequence[int],
    base_hw_params: dict[str, Any],
) -> tuple[tuple[int, ...], int, int, dict[str, float]]:
    """Resolves single-pod ICI topology axes, chip count, and ICI_* overrides."""
    # Multi-slice 4-tuples (e.g. v7x_2pods_16K = (2, 8, 16, 64) or 2x2x2x1)
    # encode the DCN pod count as topo[0]; strip it before filtering size-1 axes
    # so trailing/unit dims or custom hardware never count the pod dim as ICI.
    max_ici_axes = _MAX_ICI_AXES_BY_HW.get(hw_preset_id)
    slice_topo = topo[1:] if len(topo) == 4 else topo
    active = tuple(int(d) for d in slice_topo if int(d) > 1)
    ici_topo = (active[-max_ici_axes:]
                if max_ici_axes and len(active) > max_ici_axes else active)
    pod_chips = max(1, int(math.prod(ici_topo)))
    active_axes = max(1, len(ici_topo))
    overrides: dict[str, float] = {
        "ICI_AXES": float(active_axes),
    }
    if pod_chips > 1:
        overrides["ICI_SLICE_CHIPS"] = float(pod_chips)
    full_axis = _FULL_AXIS_BY_HW.get(hw_preset_id)
    default_ici_dirs = float(base_hw_params.get("ICI_DIRECTIONS_PER_AXIS",
                                                2.0))
    if full_axis is not None:
        overrides["ICI_TORUS_MIN_AXIS"] = float(full_axis)
        if any(1 < d < full_axis for d in ici_topo):
            # Open-mesh non-wraparound sub-torus axes (1 < d < full_axis) have 1
            # directional link per axis vs 2 on wraparound torus axes (d >= full_axis).
            overrides["ICI_DIRECTIONS_PER_AXIS"] = _ici_directions_per_axis(
                ici_topo,
                float(full_axis),
                default=default_ici_dirs,
            )
        else:
            overrides["ICI_DIRECTIONS_PER_AXIS"] = default_ici_dirs
    return ici_topo, pod_chips, active_axes, overrides


def parse_tpu_target(
    accelerator_type: str,
    topology: str | Sequence[int] | None = None,
) -> dict[str, Any]:
    """Resolves a GCP ``TPU_ACCELERATOR_TYPE`` or catalog key and optional ``topology``."""
    raw = str(accelerator_type or "").strip()
    if not raw:
        raise ValueError("accelerator_type must be a non-empty string.")
    parsed_topo = _parse_topology(topology)

    # Direct lookup only for exact / lowercase internal catalog keys (e.g. v5p_8,
    # v7x_2pods_16K). Hyphenated GCP accelerator_type strings (e.g. v5p-8,
    # tpu7x-8) are parsed below because GCP counts TensorCores (2/chip) on
    # v5p and TPU7x, whereas catalog keys count physical chips.
    direct = HW_CATALOG.get(raw) or HW_CATALOG.get(raw.lower())
    desc: str | None = None
    if direct is not None:
        hw_preset_id, cat_topo, cat_desc = direct
        final_topo = parsed_topo or cat_topo
        if parsed_topo is None or parsed_topo == cat_topo:
            desc = cat_desc
    else:
        m = re.match(r"^([a-zA-Z0-9_]+?)(?:([-_])(\d+(?:x\d+)*))?$",
                     raw.lower())
        if not m:
            raise ValueError(
                f"Unrecognized TPU accelerator_type {accelerator_type!r}. Supported"
                f" families: {sorted(_GEN_TO_HW_PRESET.keys())}.")
        gen_key, sep, suffix = m.group(1), m.group(2), m.group(3)
        if gen_key not in _GEN_TO_HW_PRESET:
            raise ValueError(
                f"Unknown TPU generation {gen_key!r} in {accelerator_type!r}."
                f" Supported presets: {sorted(HW_CATALOG.keys())}.")
        hw_preset_id, short_prefix = _GEN_TO_HW_PRESET[gen_key]

        if parsed_topo is not None:
            final_topo = parsed_topo
        elif suffix and "x" in suffix:
            final_topo = _parse_topology(suffix) or (1, )
        elif suffix and suffix.isdigit():
            count = int(suffix)
            if sep == "-" and hw_preset_id in _GCP_TENSORCORE_COUNT_FAMILIES:
                chips_count = max(1, count // 2)
            else:
                chips_count = count
            cat_lookup = HW_CATALOG.get(f"{short_prefix}_{chips_count}")
            if cat_lookup is not None:
                final_topo = cat_lookup[1]
            else:
                final_topo = _factor_default_slice(hw_preset_id, chips_count)
        else:
            final_topo = HW_CATALOG[hw_preset_id][1]

    hw_data, hw_params, cores = _load_hw_preset_and_cores(hw_preset_id)
    chips = max(1, int(math.prod(final_topo)))
    if desc is None:
        topo_str = "x".join(str(d) for d in final_topo)
        desc = (f"{hw_data.get('name', hw_preset_id)} {chips}-chip"
                f" ({topo_str}) slice")
    _, _, _, ici_overrides = _resolve_ici_topology_overrides(
        hw_preset_id, final_topo, hw_params)
    hw_params.update(ici_overrides)
    return {
        "hw_preset_id": hw_preset_id,
        "slice_shape": final_topo,
        "slice_chips": chips,
        "cores_per_chip": cores,
        "description": desc,
        "hw_params": hw_params,
    }


def _build_hw_presets_dict() -> dict[str, dict[str, Any]]:
    """Builds the dictionary of supported hardware presets."""
    installed_hw = set(hw_resolver.list_presets().get("hardware", []))
    out: dict[str, dict[str, Any]] = {}
    for hw_key, (base_hw, topo, desc) in sorted(HW_CATALOG.items()):
        if base_hw not in installed_hw:
            continue
        data = hw_resolver.load_preset_file(base_hw, category="hardware")
        params = dict(data.get("parameters", {}))
        out[hw_key] = {
            "name": hw_key,
            "base_hardware": base_hw,
            "description": desc,
            "slice_shape": list(topo),
            "slice_size": int(math.prod(topo)),
            "parameters": params,
        }
    return out


def get_hw_presets() -> dict[str, dict[str, Any]]:
    """Returns supported hardware presets discovered on disk."""
    return _build_hw_presets_dict()


def _prod(val: Any) -> int:
    if isinstance(val, (list, tuple)):
        return max(1, int(math.prod(int(x) for x in val if int(x) > 0)))
    if val is None:
        return 1
    return max(1, int(val))


def _first_non_none(
    mapping: dict[str, Any],
    *keys: str,
    default: Any = 1,
) -> Any:
    for key in keys:
        val = mapping.get(key)
        if val is not None:
            return val
    return default


def resolve_layer_types_schedule(
    params: dict[str, Any],
    model_overrides: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Partitions 0..L-1 into disjoint 0-based layer kinds with exact indices & counts."""
    mo = model_overrides or {}
    n_layers = max(1, int(round(float(params.get("L", 1)))))
    l_dense = max(0, int(round(float(params.get("L_dense", 0)))))
    e_routed = int(round(float(params.get("E", 1))))
    l_moe_raw = params.get("L_moe")
    if l_moe_raw is not None:
        l_moe = max(0, int(round(float(l_moe_raw))))
    else:
        l_moe = max(0, n_layers - l_dense) if e_routed > 1 else 0

    l_dsa = max(0, int(round(float(params.get("L_dsa", 0)))))
    idx_freq = int(params.get("indexer_freq", mo.get("indexer_freq", 0)) or 0)
    idx_offset = int(
        params.get("indexer_offset", mo.get("indexer_offset", 0)) or 0)
    idx_set = indexer_layer_ids(n_layers, l_dsa, idx_freq, idx_offset)

    l_swa = max(0, int(round(float(params.get("L_swa", 0)))))
    l_global = max(0, int(round(float(params.get("L_global", 0)))))
    swa_pattern = mo.get("sliding_window_pattern") or params.get(
        "sliding_window_pattern")
    global_ids = (spread_layer_ids(n_layers, l_global)
                  if l_swa > 0 and l_global > 0 and
                  (l_swa + l_global) == n_layers else set())

    l_gdn = max(0, int(round(float(params.get("L_gdn", 0)))))
    l_gqa = max(0, int(round(float(params.get("L_gqa", 0)))))
    full_attn_interval = int(
        mo.get("full_attention_interval",
               params.get("full_attention_interval", 0)) or 0)
    gqa_ids = (spread_layer_ids(n_layers, l_gqa) if l_gdn > 0 and l_gqa > 0 and
               (l_gdn + l_gqa) == n_layers else set())

    kinds: dict[str, list[int]] = {}
    for i in range(n_layers):
        if l_dense > 0 and l_moe > 0:
            base = "dense" if i < l_dense else "moe"
        elif l_moe > 0 and e_routed > 1:
            base = "moe"
        else:
            base = "dense"

        suffix = ""
        if l_dsa > 0 and i in idx_set:
            suffix += "_idx"
        if l_swa > 0 and l_global > 0 and (l_swa + l_global) == n_layers:
            if isinstance(swa_pattern, (list, tuple)) and swa_pattern:
                pat_entry = str(swa_pattern[i % len(swa_pattern)]).lower()
                is_global = "global" in pat_entry or "full" in pat_entry
            elif (isinstance(swa_pattern, int) and swa_pattern > 1
                  and n_layers // swa_pattern == l_global):
                is_global = (i + 1) % swa_pattern == 0
            else:
                is_global = i in global_ids
            suffix += "_global" if is_global else "_swa"
        elif l_gdn > 0 and l_gqa > 0 and (l_gdn + l_gqa) == n_layers:
            if full_attn_interval > 1 and n_layers // full_attn_interval == l_gqa:
                is_full = (i + 1) % full_attn_interval == 0
            else:
                is_full = i in gqa_ids
            suffix += "_gqa" if is_full else "_gdn"

        kind_key = f"{base}{suffix}"
        kinds.setdefault(kind_key, []).append(i)

    return {k: {"count": len(v), "layers": v} for k, v in kinds.items()}


_DIRECT_MODEL_SYMBOL_KEYS = frozenset({
    "D",
    "V",
    "L",
    "L_dense",
    "L_moe",
    "L_swa",
    "L_global",
    "L_gdn",
    "L_gqa",
    "L_dsa",
    "L_mla",
    "H_q",
    "H_kv",
    "H_kv_global",
    "D_h",
    "D_h_global",
    "D_v",
    "D_cq",
    "D_c",
    "D_nope",
    "D_rope",
    "F",
    "E",
    "K",
    "E_shared",
    "F_expert",
    "F_shared",
    "W_swa",
    "W_csa",
    "r_csa",
    "r_hca",
    "H_idx",
    "D_idx",
    "K_idx",
    "H_k_lin",
    "H_v_lin",
    "D_k_lin",
    "D_v_lin",
    "K_conv",
    "D_latent",
})


def _ici_directions_per_axis(
    ici_topo: Sequence[int],
    torus_min_axis: float,
    default: float = 2.0,
) -> float:
    """Computes effective bidirectional links per active axis for ``ici_topo``."""
    active_dims = [int(d) for d in ici_topo if int(d) > 1]
    if not active_dims:
        return default
    total_links = sum(2 if (d > 2 and d >= torus_min_axis) else 1
                      for d in active_dims)
    return float(total_links) / float(len(active_dims))


def _match_ep_mesh_to_topo(
    ep_dims: Sequence[int],
    topo: Sequence[int],
    full_axis: float | None,
) -> tuple[tuple[int, ...], tuple[bool, ...]] | None:
    """Fits chip-level EP mesh dims onto physical slice ``topo``.

    Returns ``(matched_dims, torus_axes)`` where an axis is a wraparound torus
    only if it spans a full physical slice axis whose length is ``>= full_axis``
    (or any full slice axis when ``full_axis is None``). Returns ``None`` when
    ``ep_dims`` cannot fit inside ``topo`` (e.g. a logical 1D ``ep_mesh=[16]``
    on a ``4x4x4`` slice), signaling callers to use the symmetric fallback.
    """
    active_ep = [int(d) for d in ep_dims if int(d) > 1]
    active_topo = [int(d) for d in topo if int(d) > 1]
    if not active_ep or len(active_ep) > len(active_topo):
        return None

    remaining_topo = list(active_topo)
    unmatched_ep: list[int] = []
    matched_dims: list[int] = []
    torus_flags: list[bool] = []

    # Match exact full-slice axes first so full-axis wraparound is preserved.
    for side in active_ep:
        if side in remaining_topo:
            remaining_topo.remove(side)
            matched_dims.append(side)
            torus_flags.append(side > 2
                               and (full_axis is None or side >= full_axis))
        else:
            unmatched_ep.append(side)

    # Fit remaining sub-axis segments into remaining physical axes (open mesh).
    unmatched_ep.sort(reverse=True)
    remaining_topo.sort(reverse=True)
    for side, phys in zip(unmatched_ep, remaining_topo):
        if side > phys:
            return None
        matched_dims.append(side)
        torus_flags.append(False)

    return tuple(matched_dims), tuple(torus_flags)


def _parse_positive_int_opt(cfg: dict[str, Any], key: str) -> int | None:
    """Returns a validated positive integer option from cfg[key], or None if unset."""
    val = cfg.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"Invalid serving_config.{key}={val!r}; expected a positive integer."
        )
    if isinstance(val, int):
        if val <= 0:
            raise ValueError(
                f"Invalid serving_config.{key}={val!r}; expected a positive integer."
            )
        return val
    if math.isnan(val) or math.isinf(
            val) or not val.is_integer() or val <= 0.0:
        raise ValueError(
            f"Invalid serving_config.{key}={val!r}; expected a positive integer."
        )
    return int(val)


def normalize_to_engine_spec(spec_dict: dict[str, Any]) -> dict[str, Any]:
    """Translates a canonical RooflineCallSpec dict into an `evaluate_roofline` input dict."""
    spec = copy.deepcopy(spec_dict)
    regime = str(spec.get("regime", "decode")).strip().lower()
    if regime not in ("decode", "prefill", "training"):
        regime = "decode"

    raw_model = str(spec.get("model", "")).strip()
    model_overrides = dict(spec.get("model_overrides") or {})
    override_name = str(model_overrides.get("name", "")).strip()
    backend_opts = dict(
        (spec.get("backend_options") or {}).get("analytic_roofline") or {})
    if raw_model.lower() not in ("custom", "none", ""):
        raise ValueError(
            f"Unsupported model value {raw_model!r}; pass model='custom' with"
            " explicit 'components' and 'model_overrides'.")

    hw_overrides = dict(spec.get("hw_overrides") or {})
    hw_overrides.update(dict(spec.get("hardware_overrides") or {}))
    serving_cfg = dict(spec.get("serving_config") or {})
    training_cfg = dict(spec.get("training_config") or {})
    par = dict(spec.get("parallelism") or {})
    tpu_obj = dict(spec.get("tpu") or {})

    raw_hw = str(
        spec.get("hardware") or tpu_obj.get("accelerator_type") or "").strip()
    raw_topo = hw_overrides.get("topology") or tpu_obj.get("topology")
    if raw_hw.lower() in ("custom", "none", ""):
        hw_preset_id = "custom"
        default_topo: tuple[int, ...] = _parse_topology(raw_topo) or (1, )
        hw_desc = "Custom accelerator configuration"
        base_hw_params = dict(backend_opts.get("hardware_overrides") or {})
        cores_per_chip = int(
            base_hw_params.get(
                "tensor_cores_per_chip",
                base_hw_params.get("devices_per_chip", 1),
            ) or 1)
    else:
        target_info = parse_tpu_target(raw_hw, topology=raw_topo)
        hw_preset_id = target_info["hw_preset_id"]
        default_topo = target_info["slice_shape"]
        hw_desc = target_info["description"]
        base_hw_params = dict(target_info["hw_params"])
        cores_per_chip = int(target_info["cores_per_chip"])

    if isinstance(hw_overrides.get("slice_shape"), (list, tuple)):
        topo = tuple(int(x) for x in hw_overrides["slice_shape"] if int(x) > 0)
    elif isinstance(hw_overrides.get("slice_dims"), (list, tuple)):
        topo = tuple(int(x) for x in hw_overrides["slice_dims"] if int(x) > 0)
    else:
        topo = default_topo
    if hw_preset_id != "custom" and topo != default_topo:
        _, base_hw_params, _ = _load_hw_preset_and_cores(hw_preset_id)
    slice_chips = max(1, int(math.prod(topo)))

    # Each physical chip has `tensor_cores_per_chip` TensorCore devices (e.g., 2
    # TensorCores per chip on TPU7x [CT-7x], 1 Megacore device per chip on v5p).
    is_multi_core_chip = cores_per_chip > 1

    # Parallelism extraction
    tp = _prod(_first_non_none(par, "tp_mesh", "tp", default=1))
    raw_dp = _prod(_first_non_none(par, "dp_mesh", "dp", default=1))
    cp = _prod(_first_non_none(par, "cp_mesh", "cp", default=1))
    pcp = (_prod(_first_non_none(par, "pcp", default=cp))
           if regime == "prefill" else 1)
    dcp = _prod(
        _first_non_none(par, "dcp", default=cp if regime == "decode" else 1))
    pp = _prod(_first_non_none(par, "pp_mesh", "pp", default=1))
    raw_ep = _first_non_none(par, "ep_mesh", "ep", default=1)
    ep_is_vllm_bool = isinstance(raw_ep, bool)

    # Determine whether each parallelism rank is a single TensorCore (core_divisor = 2)
    # or a full physical chip (core_divisor = 1), honoring explicit device_granularity.
    granularity = str(
        hw_overrides.get("device_granularity") or par.get("device_granularity")
        or spec.get("device_granularity") or "auto").strip().lower()
    if granularity not in ("core", "chip", "auto"):
        raise ValueError(
            f"Invalid device_granularity {granularity!r}; expected 'core',"
            " 'chip', or 'auto'.")

    if ep_is_vllm_bool:
        dp = 1 if raw_ep else raw_dp
        ep = (tp * pcp * raw_dp) if raw_ep else 1
        expert_tp = 1 if raw_ep else tp
        attn_dp = _prod(_first_non_none(par, "attn_dp", default=raw_dp))
        has_explicit_attn_dp = True
    else:
        dp = raw_dp
        ep = _prod(raw_ep)
        attn_dp = _prod(_first_non_none(par, "attn_dp", default=dp))
        has_explicit_attn_dp = par.get("attn_dp") is not None
        has_explicit_expert_tp = par.get("expert_tp") is not None
        expert_tp = _prod(_first_non_none(par, "expert_tp", default=tp))
        if (not has_explicit_expert_tp and regime in ("decode", "prefill")
                and ep > 1 and tp > 1):
            ctx_p = pcp if regime == "prefill" else dcp
            serving_attn_ranks = tp * attn_dp * ctx_p * pp
            effective_slice_ranks = slice_chips * (cores_per_chip if (
                is_multi_core_chip and granularity != "chip") else 1)
            # Detect serving rank overlap where experts are not TP-sharded:
            # 1) vLLM-style EP = TP * attn_dp * ctx * PP across all serving ranks,
            # 2) vLLM-style EP = TP * attn_dp * ctx per pipeline stage, or
            # 3) over-packed single-slice serving (ep * tp * pp > slice_ranks).
            if (ep <= serving_attn_ranks and
                (ep == serving_attn_ranks or ep == tp * attn_dp * ctx_p or
                 (serving_attn_ranks <= effective_slice_ranks
                  and ep * tp * pp > effective_slice_ranks))):
                expert_tp = 1
    fsdp_raw = _prod(_first_non_none(par, "fsdp_mesh", "fsdp", default=1))
    fsdp_cross_cores = bool(par["fsdp_cross_cores"] if "fsdp_cross_cores" in
                            par and par["fsdp_cross_cores"] is not None else
                            par.get("fsdp_uses_cores", False))

    if regime == "training":
        fsdp = fsdp_raw * (cores_per_chip if fsdp_cross_cores else 1)
    else:
        fsdp = 1

    in_slice_non_dp = ((ep * fsdp * pp) if (ep_is_vllm_bool and raw_ep) else
                       (tp * ep * fsdp * cp * pp))
    total_train_ranks = in_slice_non_dp * dp
    if regime == "training" and is_multi_core_chip and granularity == "chip":
        if fsdp_cross_cores:
            raise ValueError(
                "Conflicting parallelism configuration: fsdp_cross_cores=True "
                f"shards FSDP across TensorCores (cores_per_chip={cores_per_chip}) "
                "and cannot be combined with device_granularity='chip' (which "
                "prices each rank at full-chip TFLOPS, double-counting "
                "cores_per_chip). Set device_granularity='core' (or omit it) when "
                "fsdp_cross_cores=True, or set fsdp_cross_cores=False when using "
                "device_granularity='chip'.")
        if in_slice_non_dp > slice_chips:
            raise ValueError(
                "Conflicting parallelism configuration: in-slice non-DP ranks "
                f"(tp*ep*fsdp*cp*pp={in_slice_non_dp}) exceed physical slice "
                f"chips ({slice_chips}) on a multi-core chip "
                f"(cores_per_chip={cores_per_chip}), so each rank is a "
                "TensorCore rather than a full chip. Omit device_granularity "
                "or set device_granularity='core' instead of 'chip'.")
        dp_mesh_raw = par.get("dp_mesh")
        has_intra_chip_dp = (dp == cores_per_chip
                             and in_slice_non_dp <= slice_chips
                             and total_train_ranks > slice_chips
                             and isinstance(dp_mesh_raw, (list, tuple))
                             and list(dp_mesh_raw) == [cores_per_chip])
        if has_intra_chip_dp:
            raise ValueError(
                "Conflicting parallelism configuration: intra-chip dual-core "
                f"DP (dp={dp}, in-slice non-DP={in_slice_non_dp}, total="
                f"{total_train_ranks} > slice_chips={slice_chips}) uses "
                f"per-TensorCore ranks (cores_per_chip={cores_per_chip}) and "
                "cannot be combined with device_granularity='chip'. Omit "
                "device_granularity or set device_granularity='core'.")
    if not is_multi_core_chip:
        is_core_rank = False
    elif granularity == "core":
        is_core_rank = True
    elif granularity == "chip":
        is_core_rank = False
    elif regime in ("decode", "prefill"):
        # In serving / Path A kernel floors on dual-chiplet TPU7x, default to
        # per-TensorCore ranks so tp=1 or 4-chip 2x2x1 configs never silently 2x
        # double MXU/HBM rates unless device_granularity='chip' is requested.
        is_core_rank = True
    else:
        is_core_rank = bool(fsdp_cross_cores or total_train_ranks > slice_chips
                            or total_train_ranks == 1)

    core_divisor = float(cores_per_chip) if is_core_rank else 1.0
    # Note: tpu_v7x.json already stores per-TensorCore rates (1153.5 BF16,
    # 2307 FP8, 3690 GB/s HBM, 96 GiB HBM [CT-7x]). If a rank is a full 2-core
    # chip (core_divisor == 1.0), scale the base preset rates by cores_per_chip
    # unless overridden by hw_overrides.
    scale_from_base_preset = ((float(cores_per_chip) /
                               core_divisor) if is_multi_core_chip else 1.0)

    hw_preset_overrides: dict[str, Any] = {}
    if scale_from_base_preset != 1.0:
        hw_preset_overrides["rates_are_per_chip"] = True
        for k in (
                "Peak_MXU_BF16",
                "Peak_MXU_FP8",
                "Peak_VPU",
                "Peak_VPU_BF16",
                "Peak_VPU_FP32",
                "BW_HBM",
                "BW_DCN",
                "HBM_CAPACITY_GB",
        ):
            if k in base_hw_params:
                hw_preset_overrides[k] = (float(base_hw_params[k]) *
                                          scale_from_base_preset)

    # ICI link sharing: BW_ICI is one physical link's bandwidth. When each rank is
    # a single TensorCore, the chip's TensorCores share the chip's ICI links
    # (TPU7x: 6 x 100 GB/s one-way / 2 TensorCores = 300 GB/s per TensorCore
    # [CT-7x]). When a rank is a full chip, or FSDP is hierarchical across the
    # chip's cores (fsdp_cross_cores: one copy per chip over ICI, then fanned out
    # over D2D), the rank owns all of the chip's links.
    if is_multi_core_chip:
        hw_preset_overrides["ICI_LINK_SHARING"] = (float(cores_per_chip) if (
            is_core_rank and not fsdp_cross_cores) else 1.0)

    ici_topo, pod_chips, active_axes, ici_overrides = (
        _resolve_ici_topology_overrides(hw_preset_id, topo, base_hw_params))
    hw_preset_overrides.update(ici_overrides)
    full_axis = _FULL_AXIS_BY_HW.get(hw_preset_id)
    default_ici_dirs = float(base_hw_params.get("ICI_DIRECTIONS_PER_AXIS",
                                                2.0))

    merged_hw_overrides = merge_hw_override_layers(
        spec.get("hw_overrides"),
        spec.get("hardware_overrides"),
        backend_opts.get("hardware_overrides"),
    )
    hw_preset_overrides.update(
        apply_hw_override_layers(
            (
                spec.get("hw_overrides"),
                spec.get("hardware_overrides"),
                backend_opts.get("hardware_overrides"),
            ),
            base_hw_params,
            chip_divisor=core_divisor,
            extra_passthrough_last_layer=True,
        ))
    if (hw_preset_id != "custom"
            and "ICI_TORUS_MIN_AXIS" in merged_hw_overrides
            and "ICI_DIRECTIONS_PER_AXIS" not in merged_hw_overrides):
        hw_preset_overrides["ICI_DIRECTIONS_PER_AXIS"] = (
            _ici_directions_per_axis(
                ici_topo,
                float(hw_preset_overrides["ICI_TORUS_MIN_AXIS"]),
                default=default_ici_dirs,
            ))

    # Model & workload parameters
    params: dict[str, Any] = {}
    for sym_key in _DIRECT_MODEL_SYMBOL_KEYS:
        if sym_key in model_overrides and isinstance(
                model_overrides[sym_key],
            (int, float)) and not isinstance(model_overrides[sym_key], bool):
            val = model_overrides[sym_key]
            params[sym_key] = int(val) if float(val).is_integer() else float(
                val)

    if "num_layers" in model_overrides:
        params["L"] = int(model_overrides["num_layers"])
    if "num_dense_layers" in model_overrides:
        params["L_dense"] = int(model_overrides["num_dense_layers"])
    elif "first_k_dense_replace" in model_overrides:
        params["L_dense"] = int(model_overrides["first_k_dense_replace"])
    if "num_moe_layers" in model_overrides:
        params["L_moe"] = int(model_overrides["num_moe_layers"])
    if "num_swa_layers" in model_overrides:
        params["L_swa"] = int(model_overrides["num_swa_layers"])
    if "num_global_layers" in model_overrides:
        params["L_global"] = int(model_overrides["num_global_layers"])
    if "num_gdn_layers" in model_overrides:
        params["L_gdn"] = int(model_overrides["num_gdn_layers"])
    elif "num_linear_layers" in model_overrides:
        params["L_gdn"] = int(model_overrides["num_linear_layers"])
    if "num_gqa_layers" in model_overrides:
        params["L_gqa"] = int(model_overrides["num_gqa_layers"])
    elif "num_full_attn_layers" in model_overrides:
        params["L_gqa"] = int(model_overrides["num_full_attn_layers"])

    if "hidden_dim" in model_overrides:
        params["D"] = int(model_overrides["hidden_dim"])
    if "vocab_size" in model_overrides:
        params["V"] = int(model_overrides["vocab_size"])
    if "num_q_heads" in model_overrides:
        params["H_q"] = int(model_overrides["num_q_heads"])
    if "num_kv_heads" in model_overrides:
        params["H_kv"] = int(model_overrides["num_kv_heads"])
    if "global_num_kv_heads" in model_overrides:
        params["H_kv_global"] = int(model_overrides["global_num_kv_heads"])
    if "head_dim" in model_overrides:
        params["D_h"] = int(model_overrides["head_dim"])
    if "global_head_dim" in model_overrides:
        params["D_h_global"] = int(model_overrides["global_head_dim"])
    if "v_head_dim" in model_overrides:
        params["D_v"] = int(model_overrides["v_head_dim"])

    if "q_lora_rank" in model_overrides:
        params["D_cq"] = int(model_overrides["q_lora_rank"])
    if "kv_compressed_dim" in model_overrides:
        params["D_c"] = int(model_overrides["kv_compressed_dim"])
    if "qk_rope_head_dim" in model_overrides:
        params["D_rope"] = int(model_overrides["qk_rope_head_dim"])
    if "qk_nope_head_dim" in model_overrides:
        params["D_nope"] = int(model_overrides["qk_nope_head_dim"])
    elif ("head_dim" in model_overrides
          or "qk_rope_head_dim" in model_overrides) and "D_nope" in params:
        d_h_val = int(params.get("D_h", 192))
        d_rope_val = int(params.get("D_rope", 64))
        if d_h_val > d_rope_val:
            params["D_nope"] = d_h_val - d_rope_val
    if "D_nope" in params and "D_rope" in params and "D_h" not in params:
        params["D_h"] = int(params["D_nope"]) + int(params["D_rope"])

    if "dense_ffn_hidden_dim" in model_overrides:
        params["F"] = int(model_overrides["dense_ffn_hidden_dim"])
    if "expert_hidden_dim" in model_overrides:
        params["F_expert"] = int(model_overrides["expert_hidden_dim"])
        if ("dense_ffn_hidden_dim" not in model_overrides
                and "F" not in model_overrides
                and int(params.get("L_dense", 0)) == 0):
            params["F"] = int(model_overrides["expert_hidden_dim"])
    if "num_experts" in model_overrides:
        params["E"] = int(model_overrides["num_experts"])
    if "top_k" in model_overrides:
        params["K"] = int(model_overrides["top_k"])
    if "num_shared_experts" in model_overrides:
        params["E_shared"] = int(model_overrides["num_shared_experts"])
    if "shared_expert_hidden_dim" in model_overrides:
        params["F_shared"] = int(model_overrides["shared_expert_hidden_dim"])
    elif ("expert_hidden_dim" in model_overrides
          and "F_shared" not in model_overrides
          and ("F_shared" in params or int(params.get("E_shared", 0)) > 0)):
        params["F_shared"] = int(model_overrides["expert_hidden_dim"])

    if "sliding_window_size" in model_overrides:
        params["W_swa"] = int(model_overrides["sliding_window_size"])
    if "csa_window_size" in model_overrides:
        params["W_csa"] = int(model_overrides["csa_window_size"])
        if "sliding_window_size" not in model_overrides:
            params["W_swa"] = int(model_overrides["csa_window_size"])
    if "csa_kv_compress_ratio" in model_overrides:
        params["r_csa"] = int(model_overrides["csa_kv_compress_ratio"])
    if "hca_kv_compress_ratio" in model_overrides:
        params["r_hca"] = int(model_overrides["hca_kv_compress_ratio"])

    if "index_n_heads" in model_overrides:
        params["H_idx"] = int(model_overrides["index_n_heads"])
    elif "indexer_heads" in model_overrides:
        params["H_idx"] = int(model_overrides["indexer_heads"])
    if "index_head_dim" in model_overrides:
        params["D_idx"] = int(model_overrides["index_head_dim"])
    elif "indexer_head_dim" in model_overrides:
        params["D_idx"] = int(model_overrides["indexer_head_dim"])
    if "index_topk" in model_overrides:
        params["K_idx"] = int(model_overrides["index_topk"])
    elif "indexer_topk" in model_overrides:
        params["K_idx"] = int(model_overrides["indexer_topk"])
    if "indexer_layers" in model_overrides:
        params["L_dsa"] = int(model_overrides["indexer_layers"])
    elif "num_dsa_layers" in model_overrides:
        params["L_dsa"] = int(model_overrides["num_dsa_layers"])
    if "indexer_freq" in model_overrides:
        params["indexer_freq"] = int(model_overrides["indexer_freq"])
    if "indexer_offset" in model_overrides:
        params["indexer_offset"] = int(model_overrides["indexer_offset"])
    if "indexer_cache_bytes_per_token" in model_overrides:
        params["indexer_cache_bytes_per_token"] = float(
            model_overrides["indexer_cache_bytes_per_token"])
    if "use_dsa_sparse_attention" in model_overrides:
        params["use_dsa_sparse_attention"] = bool(
            model_overrides["use_dsa_sparse_attention"])

    if "linear_num_key_heads" in model_overrides:
        params["H_k_lin"] = int(model_overrides["linear_num_key_heads"])
    if "linear_num_value_heads" in model_overrides:
        params["H_v_lin"] = int(model_overrides["linear_num_value_heads"])
    if "linear_key_head_dim" in model_overrides:
        params["D_k_lin"] = int(model_overrides["linear_key_head_dim"])
    if "linear_value_head_dim" in model_overrides:
        params["D_v_lin"] = int(model_overrides["linear_value_head_dim"])
    if "linear_conv_kernel_dim" in model_overrides:
        params["K_conv"] = int(model_overrides["linear_conv_kernel_dim"])

    moe_bottleneck = float(
        model_overrides.get("moe_input_bottleneck", 1.0) or 1.0)
    if moe_bottleneck > 1.0 and "D" in params:
        params["D_latent"] = max(
            1, int(round(float(params["D"]) / moe_bottleneck)))

    # Reconcile derived layer counts when L or L_dense or hybrid intervals change
    total_l = int(params.get("L", 1))
    l_dense = int(params.get("L_dense", 0))
    explicit_l_moe = ("num_moe_layers" in model_overrides
                      or "L_moe" in model_overrides)
    if not explicit_l_moe and ("L_moe" in params
                               or int(params.get("E", 1)) > 1):
        params["L_moe"] = max(0, total_l - l_dense)

    explicit_gdn = any(k in model_overrides
                       for k in ("num_gdn_layers", "num_linear_layers",
                                 "L_gdn", "num_gqa_layers",
                                 "num_full_attn_layers", "L_gqa"))
    if not explicit_gdn and "full_attention_interval" in model_overrides:
        interval = int(model_overrides.get("full_attention_interval", 4) or 4)
        if interval > 1:
            gqa_count = total_l // interval
            params["L_gqa"] = gqa_count
            params["L_gdn"] = max(0, total_l - gqa_count)

    # Batch, sequence length, and sharding parameters
    if isinstance(par.get("pp_layers"), (list, tuple)):
        params["pp_layers"] = [int(x) for x in par["pp_layers"]]
    if par.get("pp_stage_index") is not None:
        params["pp_stage_index"] = int(par["pp_stage_index"])
    if serving_cfg.get("max_num_batched_tokens") and pp > 1:
        params["pp_bucket_tokens"] = int(serving_cfg["max_num_batched_tokens"])

    if regime == "decode":
        b_global = int(serving_cfg.get("batch_size", 1) or 1)
        s_kv = int(
            serving_cfg.get("context_len") if serving_cfg.
            get("context_len") is not None else 4096)
        s_q = int(serving_cfg.get("active_tokens") or 1)
        prompt_len = _parse_positive_int_opt(serving_cfg, "prompt_len")
        eff_attn_dp = (attn_dp if has_explicit_attn_dp else
                       (dp * ep if (ep > 1 and dp == 1 and tp == 1) else dp))
        params["B"] = b_global
        params["S"] = max(0, s_kv)
        params["S_q"] = s_q
        if prompt_len is not None:
            params["ISL"] = prompt_len
        params["TP"] = tp
        params["Expert_TP"] = expert_tp
        params["EP"] = ep
        params["DP"] = dp
        params["Attn_DP"] = eff_attn_dp
        params["FSDP"] = 1
        params["CP"] = dcp
        params["PCP"] = 1
        params["DCP"] = dcp
        params["PP"] = pp
        if (is_multi_core_chip and is_core_rank and tp == cores_per_chip
                and ep == 1 and dcp == 1):
            params["tp_comm_pipe"] = "BW_D2D"
    elif regime == "prefill":
        b_global = int(serving_cfg.get("batch_size", 1) or 1)
        prompt_len = _parse_positive_int_opt(serving_cfg, "prompt_len")
        has_kv_prefix = serving_cfg.get("kv_prefix") is not None
        has_chunk_tok = (serving_cfg.get("active_tokens") is not None
                         or serving_cfg.get("chunk_tokens") is not None
                         or serving_cfg.get("S_q") is not None)
        if has_kv_prefix:
            kv_prefix = max(0, int(serving_cfg["kv_prefix"]))
            s_q = int(
                serving_cfg.get("active_tokens")
                or serving_cfg.get("chunk_tokens") or serving_cfg.get("S_q")
                or prompt_len or 4096)
            s_total = int(
                serving_cfg.get("context_len") if serving_cfg.
                get("context_len") is not None else (kv_prefix + s_q))
            if s_total < kv_prefix + s_q and serving_cfg.get(
                    "context_len") == kv_prefix:
                s_total = kv_prefix + s_q
        elif has_chunk_tok:
            s_q = int(
                serving_cfg.get("active_tokens")
                or serving_cfg.get("chunk_tokens") or serving_cfg["S_q"])
            s_total = int(
                serving_cfg.get("context_len") if serving_cfg.
                get("context_len") is not None else (prompt_len or s_q))
            kv_prefix = max(0, s_total - s_q)
        else:
            s_prompt = int(prompt_len or serving_cfg.get("context_len")
                           or 4096)
            s_q = s_prompt
            s_total = s_prompt
            kv_prefix = 0
        eff_attn_dp = (attn_dp if has_explicit_attn_dp else
                       (dp * ep if (ep > 1 and dp == 1 and tp == 1) else dp))
        params["B"] = b_global
        params["S"] = s_total
        params["S_q"] = s_q
        if prompt_len is not None:
            params["ISL"] = prompt_len
        if kv_prefix > 0 or s_q != s_total:
            params["kv_prefix"] = kv_prefix
        params["TP"] = tp
        params["Expert_TP"] = expert_tp
        params["EP"] = ep
        params["DP"] = dp
        params["Attn_DP"] = eff_attn_dp
        params["FSDP"] = 1
        params["CP"] = pcp
        params["PCP"] = pcp
        params["DCP"] = dcp
        params["PP"] = pp
        if (is_multi_core_chip and is_core_rank and tp == cores_per_chip
                and ep == 1 and pcp == 1):
            params["tp_comm_pipe"] = "BW_D2D"
    else:
        b_global = int(training_cfg.get("global_batch_size", 1024) or 1024)
        s_train = int(training_cfg.get("seq_len", 4096) or 4096)
        params["B"] = b_global
        params["S"] = s_train
        params["S_q"] = s_train
        params["TP"] = tp
        params["Expert_TP"] = expert_tp
        params["EP"] = ep
        params["DP"] = dp
        params["Attn_DP"] = dp
        params["FSDP"] = fsdp
        params["CP"] = cp
        params["PP"] = pp
        ga_steps = max(
            1, int(training_cfg.get("gradient_accumulation_steps", 1) or 1))
        if ga_steps > 1:
            params["num_microbatches"] = ga_steps
        if dp > 1:
            max_slice_ranks = slice_chips * (cores_per_chip
                                             if is_core_rank else 1)
            if total_train_ranks > max_slice_ranks:
                params["dp_comm_pipe"] = "BW_DCN"
            elif (is_multi_core_chip and is_core_rank and not fsdp_cross_cores
                  and (tp * ep * fsdp * cp * pp <= slice_chips)
                  and dp == cores_per_chip):
                params["dp_comm_pipe"] = "BW_D2D"

    # Precision dtypes
    if regime in ("decode", "prefill"):
        w_dt = str(
            serving_cfg.get("weight_dtype")
            or model_overrides.get("param_dtype") or "bf16").lower()
        w_read_dt = str(serving_cfg.get("weight_read_dtype") or w_dt).lower()
        kv_dt = str(
            serving_cfg.get("kv_dtype") or model_overrides.get("kv_dtype")
            or w_dt).lower()
        explicit_act = (serving_cfg.get("act_dtype")
                        or model_overrides.get("act_dtype"))
        if explicit_act is not None:
            a_dt = str(explicit_act).lower()
            widest_b = max(dtype_to_bytes(w_read_dt), dtype_to_bytes(a_dt))
            use_fp8 = bool(serving_cfg.get("use_fp8_gemm", widest_b <= 1.0))
        else:
            use_fp8 = bool(serving_cfg.get("use_fp8_gemm", w_dt == "fp8"))
            a_dt = "fp8" if use_fp8 else "bf16"
        g_dt = "bf16"
        params["weight_dtype"] = w_dt
        params["weight_read_dtype"] = w_read_dt
        params["act_dtype"] = a_dt
        params["kv_dtype"] = kv_dt
        params["use_fp8_gemm"] = use_fp8
        for extra_dt_key in (
                "kv_write_dtype",
                "attn_qk_dtype",
                "router_dtype",
                "routed_weight_dtype",
                "routed_weight_read_dtype",
        ):
            val_dt = serving_cfg.get(extra_dt_key) or model_overrides.get(
                extra_dt_key)
            if val_dt:
                params[extra_dt_key] = str(val_dt).lower()
        for comm_dt_key in (
                "ep_dispatch_dtype",
                "ep_combine_dtype",
                "tp_rs_dtype",
                "tp_ag_dtype",
        ):
            if serving_cfg.get(comm_dt_key):
                params[comm_dt_key] = str(serving_cfg[comm_dt_key]).lower()
    else:
        w_dt = str(
            training_cfg.get("weights_dtype")
            or model_overrides.get("param_dtype") or "bf16").lower()
        use_fp8 = bool(training_cfg.get("use_fp8_gemm", False))
        a_dt = ("fp8" if use_fp8 else str(
            model_overrides.get("act_dtype", "bf16")).lower())
        w_read_dt = str(
            training_cfg.get("weight_read_dtype")
            or ("fp8" if use_fp8 else w_dt)).lower()
        g_dt = str(training_cfg.get("wgrad_dtype", w_dt)).lower()
        params["weight_dtype"] = w_dt
        params["weight_read_dtype"] = w_read_dt
        params["act_dtype"] = a_dt
        params["kv_dtype"] = a_dt
        params["grad_dtype"] = g_dt
        params["use_fp8_gemm"] = use_fp8

    # Dynamic component list customization using analytic_roofline's {"id", "component", "layer_count"} format
    explicit_components = (spec["components"] if isinstance(
        spec.get("components"), list) else
                           backend_opts.get("components") if isinstance(
                               backend_opts.get("components"), list) else None)
    extra_components = (spec["additional_components"] if isinstance(
        spec.get("additional_components"),
        list) else backend_opts.get("additional_components") if isinstance(
            backend_opts.get("additional_components"), list) else None)

    components = (copy.deepcopy(explicit_components)
                  if explicit_components is not None else [])

    if not components and not extra_components:
        raise ValueError(
            "When model='custom', 'components' (top-level or under"
            " backend_options.analytic_roofline.components) must be a non-empty list of"
            " analytic_roofline component entries.")

    # Handle dense_layers == 0 on MoE models (avoid 0-repeat dense_ffn module)
    if l_dense == 0:
        components = [
            c for c in components
            if not (c.get("component") == "ffn/dense_ffn"
                    and c.get("layer_count") == "L_dense")
        ]

    # Auto-insert attention/dsa_indexer before MLA when L_dsa > 0 is configured
    if int(params.get("L_dsa", 0)) > 0 and not any(
            c.get("component") == "attention/dsa_indexer" for c in components):
        mla_idx = next(
            (i for i, c in enumerate(components)
             if c.get("component") in ("attention/mla",
                                       "attention/gated_mla")),
            None,
        )
        dsa_entry = {
            "id": "dsa_indexer",
            "component": "attention/dsa_indexer",
            "layer_count": "L_dsa",
        }
        if mla_idx is not None:
            components.insert(mla_idx, dsa_entry)
        else:
            components.append(dsa_entry)

    if "attn_output_gate" in model_overrides:
        for comp in components:
            if comp.get("component") == "attention/gqa":
                comp_params = dict(comp.get("params") or {})
                comp_params["attn_output_gate"] = bool(
                    model_overrides["attn_output_gate"])
                comp["params"] = comp_params

    # Modeling conventions mapping
    conv: dict[str, Any] = {
        "pricing_model": "first_principles_roofline",
    }
    has_ici_flat_ov = "ici_flat_bw_gbs_per_device" in merged_hw_overrides
    if has_ici_flat_ov and "BW_ICI_FLAT" in hw_preset_overrides:
        ici_flat_bw = _first_numeric_override(hw_preset_overrides,
                                              "BW_ICI_FLAT")
        if ici_flat_bw is not None:
            conv["ici_bandwidth_model"] = "flat_per_device"
            conv["ici_flat_bw_gbs_per_device"] = ici_flat_bw
    has_ici_lat_ov = "ici_latency_us" in merged_hw_overrides
    if has_ici_lat_ov and "ICI_LATENCY_US" in hw_preset_overrides:
        ici_lat = _first_numeric_override(hw_preset_overrides,
                                          "ICI_LATENCY_US",
                                          allow_zero=True)
        if ici_lat is not None:
            if ici_lat > 0.0:
                conv["pricing_model"] = "roofline_with_link_latency"
            conv["ici_latency_us_per_hop"] = ici_lat
    if merged_hw_overrides.get("flash_systolic_underfill"):
        conv["attention_low_contraction_half_rate"] = True
    if "mxu_contraction_padding" in merged_hw_overrides:
        conv["mxu_contraction_padding"] = bool(
            merged_hw_overrides["mxu_contraction_padding"])
    elif "skip_mxu_pad_in_roofline" in merged_hw_overrides:
        conv["mxu_contraction_padding"] = not bool(
            merged_hw_overrides["skip_mxu_pad_in_roofline"])

    ep_comm = str(
        par.get("ep_comm") or model_overrides.get("moe_dispatch_strategy")
        or serving_cfg.get("moe_dispatch_strategy") or "").strip().lower()
    if ep_comm == "hierarchical_ag":
        conv["ep_dispatch_collective"] = "hierarchical_ag"
    elif ep_comm in ("ag", "all_gather", "allgather"):
        conv["ep_dispatch_collective"] = "all_gather"
    elif ep_comm in ("a2a", "all_to_all", "alltoall"):
        conv["ep_dispatch_collective"] = "all_to_all"

    for conv_key in (
            "pcp_kv_strategy",
            "dcp_indexer_gather",
            "sparse_attention_strategy",
            "indexer_fused_scores",
            "moe_unfused_routing_passes",
            "moe_router_allgather",
            "moe_read_all_experts_in_decode",
            "gdn_non_chunked_prefill",
    ):
        if conv_key in serving_cfg:
            conv[conv_key] = serving_cfg[conv_key]
        elif conv_key in model_overrides:
            conv[conv_key] = model_overrides[conv_key]
        elif conv_key in par:
            conv[conv_key] = par[conv_key]

    if par.get("activation_partitioned"):
        conv["tp_activation_sharding"] = "sequence_parallel"

    if "untied_embeddings" in model_overrides:
        conv["tied_embeddings"] = not bool(
            model_overrides["untied_embeddings"])
    if "master_weights" in model_overrides:
        conv["separate_master_weight_copy"] = bool(
            model_overrides["master_weights"])
    if "causal_attention" in model_overrides:
        conv["causal_attention"] = bool(model_overrides["causal_attention"])
    if "linear_use_gate" in model_overrides:
        conv["linear_attention_output_gate"] = bool(
            model_overrides["linear_use_gate"])
    if "linear_state_dtype" in model_overrides:
        conv["linear_attention_state_dtype"] = str(
            model_overrides["linear_state_dtype"]).lower()

    norms_per_layer = model_overrides.get("norms_per_layer")
    roofline_scope = str(training_cfg.get("roofline_scope", "")).lower()
    if norms_per_layer == 0:
        conv["count_norm_ops"] = False
    if roofline_scope in (
            "matmul_attention_only",
            "matmul_attention_collectives",
    ):
        conv["step_scope"] = "matmul_attention_collectives"
        conv["count_norm_ops"] = False

    comp_overrides: dict[str, Any] = {}
    if regime in ("decode", "prefill"):
        if "mla_absorb_decode" in serving_cfg:
            conv["mla_weight_absorption"] = bool(
                serving_cfg["mla_absorb_decode"])
        if "mla_absorb_prefill" in serving_cfg:
            conv["mla_prefill_weight_absorption"] = bool(
                serving_cfg["mla_absorb_prefill"])
        if serving_cfg.get("attn_matmul_dtype"):
            conv["attention_matmul_dtype"] = str(
                serving_cfg["attn_matmul_dtype"]).lower()
        if serving_cfg.get("attn_av_dtype"):
            conv["attention_av_dtype"] = str(
                serving_cfg["attn_av_dtype"]).lower()
        if "kv_head_dim_sharded" in serving_cfg:
            conv["kv_head_dim_sharded_over_tp"] = bool(
                serving_cfg["kv_head_dim_sharded"])
        if "lmhead_logits_allgather" in serving_cfg:
            conv["tp_logits_all_gather"] = bool(
                serving_cfg["lmhead_logits_allgather"])
        if "ping_pong_microbatches" in serving_cfg:
            conv["ping_pong_microbatches"] = int(
                serving_cfg["ping_pong_microbatches"])
        if serving_cfg.get("ep_comm_compute_overlap"):
            conv["ep_comm_compute_overlap"] = str(
                serving_cfg["ep_comm_compute_overlap"]).lower()
        if serving_cfg.get("moe_gmm_tile_m"):
            conv["moe_gmm_tile_m"] = int(serving_cfg["moe_gmm_tile_m"])
        if serving_cfg.get("activation_hbm_granularity"):
            conv["activation_hbm_granularity"] = str(
                serving_cfg["activation_hbm_granularity"]).lower()
        if "fuse_swiglu_vmem" in serving_cfg:
            conv["swiglu_fused_in_vmem"] = bool(
                serving_cfg["fuse_swiglu_vmem"])
        if "vmem_fused_moe_roofline" in serving_cfg:
            conv["moe_permute_fused_in_vmem"] = bool(
                serving_cfg["vmem_fused_moe_roofline"])
        if "mxu_contraction_padding" in serving_cfg:
            conv["mxu_contraction_padding"] = bool(
                serving_cfg["mxu_contraction_padding"])
        expert_recipe = str(serving_cfg.get("expert_recipe", "")).upper()
        if "W4" in expert_recipe:
            params["routed_weight_dtype"] = "fp4"
            params["routed_weight_read_dtype"] = "fp4"
            comp_overrides["ffn/moe"] = {
                "bytes_routed_weight": 0.5,
                "bytes_routed_weight_read": 0.5,
            }
            comp_overrides["ffn/latent_moe"] = {
                "bytes_routed_weight": 0.5,
                "bytes_routed_weight_read": 0.5,
            }

    if regime == "training":
        if training_cfg.get(
                "include_vocab_head"
        ) is not None and not training_cfg.get("include_vocab_head"):
            conv["include_lm_head"] = False
        if training_cfg.get("moe_gmm_tile_m"):
            conv["moe_gmm_tile_m"] = int(training_cfg["moe_gmm_tile_m"])
        if training_cfg.get("activation_hbm_granularity"):
            conv["activation_hbm_granularity"] = str(
                training_cfg["activation_hbm_granularity"]).lower()
        if ("fsdp_prefetch_buffers" in training_cfg
                and training_cfg["fsdp_prefetch_buffers"] is not None):
            conv["fsdp_prefetch_buffers"] = int(
                training_cfg["fsdp_prefetch_buffers"])
        if "fuse_swiglu_vmem" in training_cfg:
            conv["swiglu_fused_in_vmem"] = bool(
                training_cfg["fuse_swiglu_vmem"])
        if "vmem_fused_moe_roofline" in training_cfg:
            conv["moe_permute_fused_in_vmem"] = bool(
                training_cfg["vmem_fused_moe_roofline"])
        if "causal_attention" in training_cfg:
            conv["causal_attention"] = bool(training_cfg["causal_attention"])
        if "causal_swa" in training_cfg:
            conv["causal_sliding_window"] = bool(training_cfg["causal_swa"])
        if training_cfg.get("flash_systolic_underfill"):
            conv["attention_low_contraction_half_rate"] = True
        if "flash_bwd_matmuls" in training_cfg:
            conv["flash_attention_bwd_matmuls"] = int(
                training_cfg["flash_bwd_matmuls"])
        if "remat_full_ffn" in training_cfg and str(
                training_cfg.get(
                    "remat_policy",
                    "default")).lower() not in ("none", "minimal"):
            conv["recompute_ffn_down_projection"] = bool(
                training_cfg["remat_full_ffn"])
        if "remat_lm_head" in training_cfg:
            conv["recompute_lm_head"] = bool(training_cfg["remat_lm_head"])
        if "include_input_embedding_matmul" in training_cfg:
            conv["input_embedding_as_matmul"] = bool(
                training_cfg["include_input_embedding_matmul"])
        if "lm_head_fsdp" in training_cfg:
            conv["fsdp_shards_vocab_tables"] = bool(
                training_cfg["lm_head_fsdp"])
        if "lm_head_fsdp_regather_bwd" in training_cfg:
            conv["vocab_table_regather_in_backward"] = bool(
                training_cfg["lm_head_fsdp_regather_bwd"])
        if training_cfg.get("fsdp_weight_gather"):
            conv["fsdp_weight_gather"] = str(
                training_cfg["fsdp_weight_gather"]).lower()
        elif training_cfg.get("retain_fsdp_ag_in_bwd") is True:
            conv["fsdp_weight_gather"] = "forward_gather_only"
        elif training_cfg.get("retain_fsdp_ag_in_bwd") is False:
            conv["fsdp_weight_gather"] = "regather_for_recompute"
        if training_cfg.get("fsdp_ag_dtype"):
            conv["fsdp_all_gather_dtype"] = str(
                training_cfg["fsdp_ag_dtype"]).lower()
        if training_cfg.get("fsdp_rs_dtype"):
            conv["fsdp_reduce_scatter_dtype"] = str(
                training_cfg["fsdp_rs_dtype"]).lower()
        if training_cfg.get("wgrad_dtype"):
            conv["gradient_dtype"] = str(training_cfg["wgrad_dtype"]).lower()
        if (training_cfg.get("separate_fsdp_comm_blocks")
                or str(training_cfg.get("fsdp_overlap_mode",
                                        "")).lower() == "serialize"):
            conv["comm_compute_overlap"] = "none"
        elif (str(training_cfg.get("fsdp_comm_overlap_window",
                                   "")).lower() == "module"):
            conv["comm_compute_overlap"] = "per_module"
        elif str(training_cfg.get("fsdp_comm_overlap_window", "")).lower() in (
                "layer",
                "step",
                "default",
        ):
            conv["comm_compute_overlap"] = "default"
        else:
            conv["comm_compute_overlap"] = "per_pass_module"

        remat = str(training_cfg.get("remat_policy", "default")).lower()
        if remat == "full":
            conv["recompute_policy"] = "full"
        elif remat in ("none", "minimal"):
            conv["recompute_policy"] = "none"
        elif remat in ("save_dot_except_mlpwi", "selective"):
            conv["recompute_policy"] = "custom"
            conv["recompute_saved_on_device"] = [
                "qkv_proj",
                "query_proj",
                "key_proj",
                "value_proj",
                "q_proj",
                "mla_kv",
                "kv_wa_proj",
                "gdn_proj",
                "context",
                "out_proj",
                "mlpwo",
                "moe_mlpwo",
                "lm_head",
            ]
        elif remat == "custom":
            conv["recompute_policy"] = "custom"
            if isinstance(training_cfg.get("remat_Block"), dict):
                rb = training_cfg["remat_Block"]
                conv["recompute_saved_on_device"] = list(
                    rb.get("device") or [])
                conv["recompute_offloaded_to_host"] = list(
                    rb.get("offload") or [])
            else:
                conv["recompute_saved_on_device"] = list(
                    training_cfg.get("tensors_on_device") or [])
                conv["recompute_offloaded_to_host"] = list(
                    training_cfg.get("tensors_to_offload") or [])

        if "fsdp_include_d2d_phase" in training_cfg:
            conv["fsdp_core_to_core_phase"] = bool(
                training_cfg["fsdp_include_d2d_phase"])

    for overlay in (
            dict(backend_opts.get("modeling_conventions") or {}),
            dict(backend_opts.get("conventions") or {}),
    ):
        if "recompute_policy" in overlay and "recompute" not in overlay:
            conv.pop("recompute", None)
        elif "recompute" in overlay and "recompute_policy" not in overlay:
            conv.pop("recompute_policy", None)
            conv.pop("recompute_saved_on_device", None)
            conv.pop("recompute_offloaded_to_host", None)
        elif "recompute" in overlay and "recompute_policy" in overlay:
            conv.pop("recompute", None)
            conv.pop("recompute_policy", None)
        conv.update(overlay)
    if isinstance(backend_opts.get("component_overrides"), dict):
        comp_overrides.update(backend_opts["component_overrides"])

    if isinstance(backend_opts.get("parameters"), dict):
        params.update(backend_opts["parameters"])
    params.pop("_ep_alltoall_mesh_dims", None)
    params.pop("_ep_alltoall_torus_axes", None)
    if ("D_nope" in params and "D_rope" in params and "D_h" not in params):
        params["D_h"] = int(params["D_nope"]) + int(params["D_rope"])

    eff_ep = int(round(float(params.get("EP", ep))))
    raw_ep_disp, _ = unwrap_convention_entry(
        conv.get("ep_dispatch_collective"))
    is_all_to_all_ep = (raw_ep_disp is None
                        or str(raw_ep_disp).strip().lower() == "all_to_all")
    if eff_ep > 1 and is_all_to_all_ep:
        use_exact_dims = True
        eff_full_axis_raw = hw_preset_overrides.get(
            "ICI_TORUS_MIN_AXIS", base_hw_params.get("ICI_TORUS_MIN_AXIS"))
        eff_full_axis: float | None = (float(eff_full_axis_raw)
                                       if eff_full_axis_raw is not None else
                                       full_axis)
        force_open_mesh = False
        if "ICI_DIRECTIONS_PER_AXIS" in merged_hw_overrides:
            ici_dirs_ov = float(hw_preset_overrides["ICI_DIRECTIONS_PER_AXIS"])
            preset_ici_dirs = float(
                ici_overrides.get("ICI_DIRECTIONS_PER_AXIS", default_ici_dirs))
            # Echoing a preset's own ICI_DIRECTIONS_PER_AXIS (e.g. 5/3 on
            # v7x_2x4x4) is an idempotent no-op.
            if hw_preset_id == "custom" or not math.isclose(
                    ici_dirs_ov, preset_ici_dirs, rel_tol=0.0, abs_tol=1e-9):
                if ici_dirs_ov <= 1.0:
                    force_open_mesh = True
                elif ici_dirs_ov >= 2.0:
                    if "ICI_TORUS_MIN_AXIS" not in merged_hw_overrides:
                        eff_full_axis = None
                else:
                    use_exact_dims = False

        eff_ici_axes = float(
            hw_preset_overrides.get(
                "ICI_AXES", base_hw_params.get("ICI_AXES", active_axes)))
        if abs(eff_ici_axes - float(active_axes)) > 1e-6:
            use_exact_dims = False
        eff_slice_chips_raw = hw_preset_overrides.get(
            "ICI_SLICE_CHIPS", base_hw_params.get("ICI_SLICE_CHIPS"))
        if (eff_slice_chips_raw is not None
                and abs(float(eff_slice_chips_raw) - float(pod_chips)) > 1e-6):
            use_exact_dims = False

        if use_exact_dims:
            c_share_eff = max(
                float(
                    hw_preset_overrides.get(
                        "ICI_LINK_SHARING",
                        base_hw_params.get("ICI_LINK_SHARING", 1.0),
                    )),
                1.0,
            )
            eff_expert_tp = max(1,
                                int(round(float(params.get("Expert_TP", tp)))))
            ep_chip_share = max(1.0, c_share_eff / float(eff_expert_tp))
            n_ep_chips = float(eff_ep) / ep_chip_share
            has_explicit_ep_mesh = (ep_chip_share <= 1.0 + 1e-9
                                    and eff_ep == ep
                                    and isinstance(raw_ep, (list, tuple)))
            active_ep = ([int(d) for d in raw_ep
                          if int(d) > 1] if has_explicit_ep_mesh else [])
            matched: tuple[tuple[int, ...], tuple[bool, ...]] | None = None
            if abs(n_ep_chips - float(pod_chips)) < 1e-6:
                ep_shape = raw_ep if has_explicit_ep_mesh else ici_topo
                matched = _match_ep_mesh_to_topo(ep_shape, ici_topo,
                                                 eff_full_axis)
                if (matched is None and has_explicit_ep_mesh
                        and len(active_ep) <= len(ici_topo)):
                    matched = _match_ep_mesh_to_topo(ici_topo, ici_topo,
                                                     eff_full_axis)
            elif pod_chips > 1 and n_ep_chips > float(pod_chips) + 1e-6:
                # Multi-pod EP: when EP spans an integer multiple of pods,
                # intra-pod ICI AllToAll runs over each pod's slice.
                k_pods = round(n_ep_chips / float(pod_chips))
                if (k_pods >= 2 and abs(n_ep_chips - float(k_pods * pod_chips))
                        < 1e-6):
                    if has_explicit_ep_mesh:
                        if k_pods in active_ep:
                            intra_ep = list(active_ep)
                            intra_ep.remove(k_pods)
                            matched = _match_ep_mesh_to_topo(
                                intra_ep, ici_topo, eff_full_axis)
                            if (matched is None
                                    and len(intra_ep) <= len(ici_topo)):
                                matched = _match_ep_mesh_to_topo(
                                    ici_topo, ici_topo, eff_full_axis)
                        elif len(active_ep) <= len(ici_topo):
                            matched = _match_ep_mesh_to_topo(
                                ici_topo, ici_topo, eff_full_axis)
                    else:
                        matched = _match_ep_mesh_to_topo(
                            ici_topo, ici_topo, eff_full_axis)
            elif has_explicit_ep_mesh:
                matched = _match_ep_mesh_to_topo(raw_ep, ici_topo,
                                                 eff_full_axis)
            if matched is not None:
                ep_chip_dims, ep_torus_axes = matched
                if force_open_mesh:
                    ep_torus_axes = tuple(False for _ in ep_chip_dims)
                # Internal non-numeric metadata only; core/resolver.py excludes
                # non-numeric entries from public symbols and parameters.execution.
                params["_ep_alltoall_mesh_dims"] = [
                    int(d) for d in ep_chip_dims
                ]
                params["_ep_alltoall_torus_axes"] = [
                    bool(t) for t in ep_torus_axes
                ]

    resolved_model_name = override_name or (raw_model or "custom")
    out_spec: dict[str, Any] = {
        "regime": regime,
        "hardware_preset": hw_preset_id,
        "hardware_overrides": hw_preset_overrides,
        "parameters": params,
        "components": components,
        "component_overrides": comp_overrides,
        "modeling_conventions": conv,
        "_meta": {
            "requested_model": raw_model,
            "resolved_model_name": resolved_model_name,
            "requested_hardware": raw_hw,
            "hardware_description": hw_desc,
            "slice_shape": list(topo),
            "slice_chips": slice_chips,
            "cores_per_chip": cores_per_chip,
            "core_divisor": core_divisor,
            "attn_dp": attn_dp,
            "dp": dp,
            "tp": tp,
            "expert_tp": expert_tp,
            "ep": ep,
            "fsdp": fsdp,
            "cp": cp,
            "pp": pp,
        },
    }
    if extra_components:
        out_spec["additional_components"] = copy.deepcopy(extra_components)
    return out_spec

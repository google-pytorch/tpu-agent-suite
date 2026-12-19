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
"""Translates analytic_roofline results into the canonical RooflineIR schema (v2.0.0)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import ir_validation
from api import DEFAULT_SKILL_FILE

if TYPE_CHECKING:
    from api import RooflineRunResult


def map_bound(
    raw_bound: Any,
    comp_ms: float = 0.0,
    mem_ms: float = 0.0,
    comm_ms: float = 0.0,
) -> str:
    """Normalizes a bottleneck string to schema enum ('Compute', 'Memory', 'Communication')."""
    b = str(raw_bound or "").strip().lower()
    if "compute" in b:
        return "Compute"
    if "mem" in b:
        return "Memory"
    if "comm" in b or "ici" in b or "net" in b:
        return "Communication"
    if comp_ms >= mem_ms and comp_ms >= comm_ms and comp_ms > 0:
        return "Compute"
    if mem_ms >= comm_ms and mem_ms > 0:
        return "Memory"
    if comm_ms > 0:
        return "Communication"
    return "Memory"


_VALID_TENSOR_CLASSES = frozenset({
    "weight",
    "kv_cache",
    "gradient",
    "optimizer_state",
    "io",
    "activation",
    "unknown",
})

_HARDWARE_SYMBOLS: dict[str, tuple[str, str]] = {
    "Peak_MXU_BF16": (
        "Peak BF16 Matrix Compute Throughput per Device",
        "TFLOPS",
    ),
    "Peak_MXU_FP8": (
        "Peak FP8 Matrix Compute Throughput per Device",
        "TFLOPS",
    ),
    "Peak_VPU": ("Peak Vector/VPU Throughput per Device", "TFLOPS"),
    "Peak_VPU_BF16": ("Peak BF16 Vector/VPU Throughput per Device", "TFLOPS"),
    "Peak_VPU_FP32": ("Peak FP32 Vector/VPU Throughput per Device", "TFLOPS"),
    "BW_HBM": ("HBM Memory Bandwidth per Device", "GB/s"),
    "BW_VMEM": ("On-Chip VMEM Bandwidth per Device", "GB/s"),
    "BW_ICI": ("Interconnect Link Bandwidth per Direction", "GB/s"),
    "BW_ICI_FLAT": ("Flat Interconnect Bandwidth per Device", "GB/s"),
    "BW_D2D": ("Intra-Chip Core-to-Core Bandwidth", "GB/s"),
    "BW_DCN": ("Data Center Network Bandwidth", "GB/s"),
    "HBM_CAPACITY_GB": ("HBM Capacity per Device", "GiB"),
    "VMEM_CAPACITY_MB": ("On-Chip VMEM Capacity per Device", "MiB"),
    "devices_per_chip": (
        "Devices (TensorCores) per Physical Chip",
        "devices/chip",
    ),
    "ICI_AXES": ("Active Torus Interconnect Axes", "axes"),
    "ICI_DIRECTIONS_PER_AXIS": ("Bidirectional Links per Axis", "links"),
    "ICI_LINK_SHARING": (
        "Devices Sharing One Chip's ICI Links",
        "devices",
    ),
    "ICI_TORUS_MIN_AXIS": (
        "Minimum Axis Length for Torus Wraparound",
        "chips",
    ),
    "ICI_SLICE_CHIPS": (
        "ICI Pod Physical Chip Count",
        "chips",
    ),
    "DCN_LATENCY_US": (
        "Data Center Network Per-Hop Latency",
        "us",
    ),
}

_PRECISION_SYMBOLS: dict[str, tuple[str, str]] = {
    "bytes_weight": ("Weight Precision Byte Width", "bytes/element"),
    "bytes_weight_read": ("Active Weight Read Byte Width", "bytes/element"),
    "bytes_routed_weight": (
        "Routed Expert Weight Precision Byte Width",
        "bytes/element",
    ),
    "bytes_routed_weight_read": (
        "Routed Expert Weight Read Byte Width",
        "bytes/element",
    ),
    "bytes_act": ("Activation Precision Byte Width", "bytes/element"),
    "bytes_kv": ("KV Cache Precision Byte Width", "bytes/element"),
    "bytes_kv_write": ("KV Cache Write Precision Byte Width", "bytes/element"),
    "bytes_attn_qk": ("Attention QK Precision Byte Width", "bytes/element"),
    "bytes_router_weight":
    ("Router Weight Precision Byte Width", "bytes/element"),
    "bytes_router_weight_read": (
        "Router Weight Read Byte Width",
        "bytes/element",
    ),
    "bytes_grad": ("Gradient Precision Byte Width", "bytes/element"),
    "bytes_fsdp_ag": ("FSDP AllGather Byte Width", "bytes/element"),
    "bytes_fsdp_rs": ("FSDP ReduceScatter Byte Width", "bytes/element"),
    "bytes_ep_dispatch": ("EP Dispatch Byte Width", "bytes/element"),
    "bytes_ep_combine": ("EP Combine Byte Width", "bytes/element"),
    "bytes_tp_rs": ("TP ReduceScatter Byte Width", "bytes/element"),
    "bytes_tp_ag": ("TP AllGather Byte Width", "bytes/element"),
    "bytes_linear_state": (
        "Linear Attention Recurrent State Byte Width",
        "bytes/element",
    ),
}

_SHARDED_SYMBOLS: dict[str, tuple[str, str]] = {
    "B": ("Batch Size", "sequences"),
    "S": ("Sequence / Context Length", "tokens"),
    "S_q": ("Query Sequence Length", "tokens"),
    "ISL": ("Input Prompt Sequence Length", "tokens"),
    "TP": ("Tensor Parallelism Degree", "devices"),
    "EP": ("Expert Parallelism Degree", "devices"),
    "DP": ("Data Parallelism Degree", "devices"),
    "Attn_DP": ("Attention Data Parallelism Degree", "devices"),
    "FSDP": ("Fully Sharded Data Parallelism Degree", "devices"),
    "CP": ("Context Parallelism Degree", "devices"),
    "PCP": ("Prefill Context Parallelism Degree", "devices"),
    "DCP": ("Decode Context Parallelism Degree", "devices"),
    "PP": ("Pipeline Parallelism Degree", "stages"),
    "kv_prefix": ("Cached KV Prefix Length", "tokens"),
    "N_devices": ("Total Active Parallel Devices", "devices"),
    "num_denoising_steps": ("Diffusion Denoising Steps", "steps"),
}

_MODEL_SYMBOLS: dict[str, tuple[str, str]] = {
    "L": ("Total Transformer Layers", "layers"),
    "L_dense": ("Dense FFN Layers", "layers"),
    "L_moe": ("MoE Layers", "layers"),
    "L_swa": ("Sliding Window Attention Layers", "layers"),
    "L_global": ("Global Full Attention Layers", "layers"),
    "L_gdn": ("Gated DeltaNet Linear Attention Layers", "layers"),
    "L_gqa": ("Full GQA Attention Layers", "layers"),
    "L_dsa": ("DeepSeek Sparse Attention Indexer Layers", "layers"),
    "L_mla": ("Standard MLA Attention Layers", "layers"),
    "D": ("Model Hidden Dimension", "dim"),
    "F": ("Dense FFN Intermediate Dimension", "dim"),
    "F_expert": ("Routed Expert Intermediate Dimension", "dim"),
    "F_shared": ("Shared Expert Intermediate Dimension", "dim"),
    "E": ("Total Routed Experts per MoE Layer", "experts"),
    "K": ("Activated Routed Experts per Token", "experts"),
    "E_shared": ("Shared Experts per MoE Layer", "experts"),
    "H_q": ("Query Attention Heads", "heads"),
    "H_kv": ("Key/Value Attention Heads", "heads"),
    "H_kv_global": ("Global Attention Key/Value Heads", "heads"),
    "D_h": ("Attention Head Dimension", "dim"),
    "D_h_global": ("Global Attention Head Dimension", "dim"),
    "D_v": ("Value Head Dimension", "dim"),
    "D_cq": ("Query LoRA Compression Dimension", "dim"),
    "D_c": ("KV Latent Compression Dimension", "dim"),
    "D_rope": ("Decoupled RoPE Head Dimension", "dim"),
    "D_nope": ("Non-RoPE Head Dimension", "dim"),
    "V": ("Vocabulary Size", "tokens"),
    "W_swa": ("Sliding Window Size", "tokens"),
    "W_csa": ("CSA Sliding Window Size", "tokens"),
    "r_csa": ("CSA KV Compression Stride", "ratio"),
    "r_hca": ("HCA KV Compression Stride", "ratio"),
    "H_idx": ("DSA Indexer Heads", "heads"),
    "D_idx": ("DSA Indexer Head Dimension", "dim"),
    "K_idx": ("DSA Indexer Top-K Tokens", "tokens"),
    "H_k_lin": ("Linear Attention Key Heads", "heads"),
    "H_v_lin": ("Linear Attention Value Heads", "heads"),
    "D_k_lin": ("Linear Attention Key Head Dimension", "dim"),
    "D_v_lin": ("Linear Attention Value Head Dimension", "dim"),
    "K_conv": ("Linear Attention Short Conv Kernel Size", "tokens"),
    "D_latent": ("LatentMoE Bottleneck Dimension", "dim"),
}


def _extract_symbols_from_expression(formula_str: Any) -> list[str]:
    if not formula_str or not isinstance(formula_str, str):
        return []
    cleaned = formula_str.strip()
    if cleaned in ("0", "None", "null", ""):
        return []
    tokens = re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", cleaned)
    return [
        t for t in tokens
        if t not in ir_validation.BUILTIN_MATH_FUNCTIONS and t not in (
            "ceil_div", "pad_to", "int", "float")
    ]


def _normalize_tensor_class(raw_tc: Any) -> str | None:
    if raw_tc is None:
        return None
    tc = str(raw_tc).strip().lower()
    if tc == "activation_stash":
        return "activation"
    if tc in _VALID_TENSOR_CLASSES:
        return tc
    return "unknown"


def _translate_compute_term(
    raw_term: dict[str, Any],
    group_name: str,
    default_dtype: str,
) -> dict[str, Any]:
    name = str(raw_term.get("name", "compute_term"))
    formula = str(raw_term.get("formula", "0") or "0")
    sub_formula = str(raw_term.get("substituted_formula", formula) or formula)
    value = float(raw_term.get("value", 0.0) or 0.0)
    pipe = str(raw_term.get("pipe", "Peak_MXU_BF16") or "Peak_MXU_BF16")
    dtype = "fp8" if "FP8" in pipe else default_dtype
    return {
        "name": name,
        "formula": formula,
        "substituted_formula": sub_formula,
        "group": group_name,
        "value": value,
        "dtype": dtype,
        "throughput_symbol": pipe,
        "citation": f"analytic_roofline {group_name}.{name}",
    }


def _translate_memory_term(
    raw_term: dict[str, Any],
    group_name: str,
) -> dict[str, Any]:
    name = str(raw_term.get("name", "memory_term"))
    formula = str(raw_term.get("formula", "0") or "0")
    sub_formula = str(raw_term.get("substituted_formula", formula) or formula)
    value = float(raw_term.get("value", 0.0) or 0.0)
    pipe = str(raw_term.get("pipe", "BW_HBM") or "BW_HBM")
    dtype = str(raw_term.get("dtype", "bf16") or "bf16")
    item: dict[str, Any] = {
        "name": name,
        "formula": formula,
        "substituted_formula": sub_formula,
        "group": group_name,
        "value": value,
        "dtype": dtype,
        "throughput_symbol": pipe,
        "citation": f"analytic_roofline {group_name}.{name}",
    }
    tc = _normalize_tensor_class(raw_term.get("tensor_class"))
    if tc is not None:
        item["tensor_class"] = tc
    return item


def _translate_comm_term(
    raw_term: dict[str, Any],
    group_name: str,
) -> dict[str, Any]:
    name = str(raw_term.get("name", "comm_term"))
    formula = str(raw_term.get("volume_formula", "0") or "0")
    sub_formula = str(raw_term.get("substituted_formula", formula) or formula)
    value = float(raw_term.get("value", 0.0) or 0.0)
    pipe = str(raw_term.get("pipe", "BW_ICI") or "BW_ICI")
    dtype = str(raw_term.get("dtype", "bf16") or "bf16")
    return {
        "name": name,
        "formula": formula,
        "substituted_formula": sub_formula,
        "group": group_name,
        "value": value,
        "dtype": dtype,
        "throughput_symbol": pipe,
        "citation": f"analytic_roofline {group_name}.{name}",
    }


def _join_formulas(terms: list[dict[str, Any]]) -> str:
    parts = [
        f"({t['formula']})" for t in terms
        if t.get("formula") and str(t["formula"]).strip() not in ("0", "")
    ]
    return " + ".join(parts) if parts else "0"


def translate_to_roofline_data(
    run_result: RooflineRunResult,
    spec: dict[str, Any] | None = None,
    *,
    skill_file: str = DEFAULT_SKILL_FILE,
) -> dict[str, Any]:
    """Translates a `RooflineRunResult` into a schema-valid `schemas/roofline-output.json` dict."""
    native = run_result.native_result
    call_spec = spec if isinstance(spec, dict) else run_result.call_spec
    regime = run_result.regime
    phase_map = {
        "decode": "Decode",
        "prefill": "Prefill",
        "training": "Training",
    }
    execution_phase = phase_map.get(regime, "Decode")

    model_name = str(
        run_result.resolved_model_info.get("name") or call_spec.get("model")
        or native.get("metadata", {}).get("model_name")
        or "analytic_roofline_model")
    hw_name = str(
        run_result.resolved_hw_info.get("name") or call_spec.get("hardware")
        or native.get("metadata", {}).get("hardware_name") or "tpu_v7x")

    spec_meta = dict(call_spec.get("metadata") or {})
    evidence_files = list(spec_meta.get("evidence_files") or [])

    metadata: dict[str, Any] = {
        "model_name": model_name,
        "execution_phase": execution_phase,
        "hardware": hw_name,
        "roofline_engine": "analytic_roofline",
        "source_files": {
            "model_blocks":
            spec_meta.get("model_blocks"),
            "exec_config": (spec_meta.get("exec_config_path")
                            or spec_meta.get("exec_config")),
            "hardware_config": (spec_meta.get("hardware_config_path")
                                or spec_meta.get("hardware_config")),
            "evidence_files": [str(f) for f in evidence_files],
        },
    }
    applied_conventions = (native.get("metadata")
                           or {}).get("applied_conventions")
    if isinstance(applied_conventions, dict) and applied_conventions:
        metadata["applied_conventions"] = dict(applied_conventions)

    # Flatten engine parameters dict (which has lists under 'model', 'execution', 'hardware')
    raw_params_sec = dict(native.get("parameters") or {})
    flat_params: dict[str, float | int] = {}
    for sec_list in raw_params_sec.values():
        if isinstance(sec_list, list):
            for item in sec_list:
                if isinstance(item, dict) and "symbol" in item:
                    val = item.get("value")
                    if isinstance(val,
                                  (int, float)) and not isinstance(val, bool):
                        flat_params[str(item["symbol"])] = val
    # Also include any input parameters from engine_spec
    for k, v in (run_result.engine_spec.get("parameters") or {}).items():
        if (isinstance(v, (int, float)) and not isinstance(v, bool)
                and k not in flat_params):
            flat_params[str(k)] = v

    default_dtype = ("fp8" if flat_params.get("bytes_weight_read", 2.0) <= 1.0
                     else "bf16")

    raw_modules = list(native.get("modules") or [])
    modules: list[dict[str, Any]] = []
    referenced_symbols: set[str] = set()

    total_comp_ms = 0.0
    total_mem_ms = 0.0
    total_comm_ms = 0.0
    best_mod_id = 1
    best_mod_name = "None"
    best_mod_step_ms = -1.0
    cat_breakdown: dict[str, dict[str, Any]] = {}

    for idx, raw_mod in enumerate(raw_modules, start=1):
        mod_id = idx
        mod_name = str(
            raw_mod.get("name") or raw_mod.get("id") or f"Module_{idx}")
        num_layers = max(1, int(raw_mod.get("layer_count", 1) or 1))
        layer_range = (f"All {num_layers} layers"
                       if num_layers > 1 else "Single layer / global")

        flop_terms = [
            _translate_compute_term(t, mod_name, default_dtype)
            for t in raw_mod.get("compute_terms") or []
        ]
        mem_terms = [
            _translate_memory_term(t, mod_name)
            for t in raw_mod.get("memory_terms") or []
        ]
        comm_terms = [
            _translate_comm_term(t, mod_name)
            for t in raw_mod.get("comm_terms") or []
        ]

        flop_formula = _join_formulas(flop_terms)
        mem_formula = _join_formulas(mem_terms)
        comm_formula = _join_formulas(comm_terms)

        for expr in (flop_formula, mem_formula, comm_formula):
            referenced_symbols.update(_extract_symbols_from_expression(expr))
        for term_list in (flop_terms, mem_terms, comm_terms):
            for t in term_list:
                referenced_symbols.update(
                    _extract_symbols_from_expression(t["formula"]))
                if t.get("throughput_symbol"):
                    referenced_symbols.add(str(t["throughput_symbol"]))

        unit_flops = float(raw_mod.get("total_flops", 0.0) or 0.0)
        unit_bytes = float(raw_mod.get("total_bytes", 0.0) or 0.0)
        unit_comm_bytes = float(raw_mod.get("total_comm_bytes", 0.0) or 0.0)
        comp_ms = float(raw_mod.get("compute_time_ns", 0.0) or 0.0) / 1e6
        mem_ms = float(raw_mod.get("memory_time_ns", 0.0) or 0.0) / 1e6
        comm_ms = float(raw_mod.get("communication_time_ns", 0.0) or 0.0) / 1e6
        step_ms = float(raw_mod.get("roofline_time_ns", 0.0) or 0.0) / 1e6

        denom_bytes = unit_bytes if unit_bytes > 0.0 else unit_comm_bytes
        ai = unit_flops / denom_bytes if denom_bytes > 0.0 else 0.0
        bound_str = map_bound(raw_mod.get("bottleneck"), comp_ms, mem_ms,
                              comm_ms)

        mod_comp_ms = comp_ms * num_layers
        mod_mem_ms = mem_ms * num_layers
        mod_comm_ms = comm_ms * num_layers
        mod_step_ms = step_ms * num_layers

        total_comp_ms += mod_comp_ms
        total_mem_ms += mod_mem_ms
        total_comm_ms += mod_comm_ms

        if mod_step_ms > best_mod_step_ms:
            best_mod_step_ms = mod_step_ms
            best_mod_id = mod_id
            best_mod_name = mod_name

        cat_key = f"{mod_name} (Blk {mod_id})"
        cat_breakdown[cat_key] = {
            "layer_count": num_layers,
            "compute_ms": mod_comp_ms,
            "memory_ms": mod_mem_ms,
            "comm_ms": mod_comm_ms,
            "step_ms": mod_step_ms,
        }

        mod_item: dict[str, Any] = {
            "id":
            mod_id,
            "name":
            mod_name,
            "layer_range":
            layer_range,
            "num_layers":
            num_layers,
            "options": [{
                "name":
                f"analytic_roofline {execution_phase} Roofline ({mod_name})",
                "status":
                "[YES]",
                "citation":
                (f"analytic_roofline component {raw_mod.get('component_id', mod_name)}"
                 ),
            }],
            "skill_reference": {
                "skill_file": skill_file,
                "error_message": None,
            },
            "flop_terms":
            flop_terms,
            "mem_bytes_terms":
            mem_terms,
            "comm_bytes_terms":
            comm_terms,
            "flop_formula":
            flop_formula,
            "mem_bytes_formula":
            mem_formula,
            "comm_bytes_formula":
            comm_formula,
            "unit_flops":
            unit_flops,
            "unit_bytes":
            unit_bytes,
            "unit_step_time_us":
            step_ms * 1000.0,
            "metrics": {
                "arithmetic_intensity": ai,
                "total_flops": unit_flops,
                "total_bytes": unit_bytes,
                "comm_payload_bytes": unit_comm_bytes,
                "compute_time_ms": comp_ms,
                "memory_time_ms": mem_ms,
                "comm_time_ms": comm_ms,
                "overall_step_time_ms": step_ms,
                "bound": bound_str,
            },
        }
        modules.append(mod_item)

    # Build parameters section
    hw_list: list[dict[str, Any]] = []
    prec_list: list[dict[str, Any]] = []
    model_list: list[dict[str, Any]] = []
    sharded_list: list[dict[str, Any]] = []
    emitted_symbols: set[str] = set()

    def _make_param_item(sym: str, val: Any, label: str, unit: str,
                         section_tag: str) -> dict[str, Any]:
        emitted_symbols.add(sym)
        is_int_unit = unit in (
            "layers",
            "heads",
            "dim",
            "experts",
            "tokens",
            "sequences",
            "devices",
            "stages",
            "steps",
            "devices/chip",
            "axes",
            "links",
        )
        num_val: int | float = (int(val) if isinstance(val, (int, float))
                                and float(val).is_integer() and is_int_unit
                                else float(val))
        return {
            "symbol": sym,
            "name": label,
            "value": num_val,
            "unit": unit,
            "formula": None,
            "citation": f"analytic_roofline {section_tag}.{sym}",
        }

    for sym, (label, unit) in _HARDWARE_SYMBOLS.items():
        if sym in flat_params:
            hw_list.append(
                _make_param_item(sym, flat_params[sym], label, unit,
                                 "Hardware"))

    for sym, (label, unit) in _PRECISION_SYMBOLS.items():
        if sym in flat_params:
            prec_list.append(
                _make_param_item(sym, flat_params[sym], label, unit,
                                 "Precision"))

    for sym, (label, unit) in _SHARDED_SYMBOLS.items():
        if sym in flat_params:
            sharded_list.append(
                _make_param_item(sym, flat_params[sym], label, unit,
                                 "Workload"))

    for sym, (label, unit) in _MODEL_SYMBOLS.items():
        if sym in flat_params:
            model_list.append(
                _make_param_item(sym, flat_params[sym], label, unit, "Model"))

    # Emit any remaining numeric parameters from flat_params or referenced_symbols
    all_candidate_syms = sorted(set(flat_params.keys()) | referenced_symbols)
    for sym in all_candidate_syms:
        if sym in emitted_symbols:
            continue
        val = flat_params.get(sym, 1.0 if sym in referenced_symbols else None)
        if not isinstance(val, (int, float)):
            continue
        if sym.startswith(("Peak_", "BW_", "HBM_", "VMEM_", "ICI_", "MXU_")):
            hw_list.append(
                _make_param_item(sym, val, f"Hardware Parameter {sym}", "unit",
                                 "Hardware"))
        elif sym.startswith("bytes_"):
            prec_list.append(
                _make_param_item(
                    sym,
                    val,
                    f"Precision Byte Width {sym}",
                    "bytes/element",
                    "Precision",
                ))
        else:
            model_list.append(
                _make_param_item(sym, val, f"Model Parameter {sym}", "dim",
                                 "Model"))

    parameters: dict[str, Any] = {
        "hardware": hw_list,
        "precision": prec_list,
        "model": model_list,
        "sharded": sharded_list,
    }

    # HBM Budget. The engine's hbm_budget *_gb fields and HBM_CAPACITY_GB are already
    # in GiB (2^30 bytes); see SOURCES.md. No conversion needed.
    raw_hbm = dict(native.get("hbm_budget") or {})
    gradients_gib = float(raw_hbm.get("gradients_gb", 0.0) or 0.0)
    transient_buffers_gib = float(
        raw_hbm.get("transient_buffers_gb", 0.0) or 0.0)
    if "weights_only_gb" in raw_hbm or "optimizer_states_gb" in raw_hbm:
        weights_gib = float(raw_hbm.get("weights_only_gb", 0.0) or 0.0)
        opt_gib = float(raw_hbm.get("optimizer_states_gb", 0.0) or
                        0.0) + float(raw_hbm.get("gradients_gb", 0.0) or 0.0)
    else:
        weights_gib = float(raw_hbm.get("model_weights_gb", 0.0) or 0.0)
        opt_gib = 0.0
    kv_gib = float(raw_hbm.get("kv_cache_gb", 0.0) or 0.0)
    act_gib = float(raw_hbm.get("activations_peak_gb", 0.0) or 0.0)
    total_req_gib = float(
        raw_hbm.get("total_required_gb",
                    weights_gib + opt_gib + kv_gib + act_gib))
    if ("hardware_capacity_gb" in raw_hbm
            and raw_hbm["hardware_capacity_gb"] is not None):
        cap_gib = float(raw_hbm["hardware_capacity_gb"])
    elif ("HBM_CAPACITY_GB" in flat_params
          and flat_params["HBM_CAPACITY_GB"] is not None):
        cap_gib = float(flat_params["HBM_CAPACITY_GB"])
    else:
        raise KeyError(
            "Missing 'hardware_capacity_gb' in hbm_budget and 'HBM_CAPACITY_GB' in"
            " parameters")
    free_gib = cap_gib - total_req_gib
    feasible = bool(total_req_gib <= cap_gib)

    b_val = float(flat_params.get("B", 1.0) or 1.0)
    dp_val = float(flat_params.get("DP", 1.0) or 1.0)
    b_per_dp = max(1.0, b_val / max(1.0, dp_val))
    kv_per_seq_gib = kv_gib / b_per_dp if b_per_dp > 0 else 0.0
    avail_for_kv = max(0.0, cap_gib - weights_gib)
    if kv_per_seq_gib > 0:
        max_batch = int(
            max(0.0, avail_for_kv / kv_per_seq_gib) * max(1.0, dp_val))
    else:
        max_batch = int(b_val) if feasible else 0

    hbm_budget: dict[str, Any] = {
        "weights_gib": round(weights_gib, 6),
        "kv_cache_gib": round(kv_gib, 6),
        "activations_gib": round(act_gib, 6),
        "optimizer_gib": round(opt_gib, 6),
        "gradients_gib": round(gradients_gib, 6),
        "transient_buffers_gib": round(transient_buffers_gib, 6),
        "total_required_gib": round(total_req_gib, 6),
        "capacity_gib": round(cap_gib, 6),
        "free_gib": round(free_gib, 6),
        "feasible": feasible,
        "max_batch_at_context": max_batch,
    }

    raw_sum = dict(native.get("summary") or {})
    total_step_ms = float(
        raw_sum.get(
            "total_step_time_ms",
            raw_sum.get(
                "single_step_time_ms",
                sum(c["step_ms"] for c in cat_breakdown.values()),
            ),
        ) or 0.0)
    overall_bound = map_bound(
        raw_sum.get("overall_bottleneck"),
        total_comp_ms,
        total_mem_ms,
        total_comm_ms,
    )
    denom_step = max(total_step_ms,
                     sum(c["step_ms"] for c in cat_breakdown.values()))
    primary_pct = (min(100.0, max(0.0,
                                  (best_mod_step_ms / denom_step) * 100.0))
                   if denom_step > 0.0 and best_mod_step_ms >= 0.0 else 100.0)

    summary: dict[str, Any] = {
        "total_step_time_ms": total_step_ms,
        "total_compute_time_ms": total_comp_ms,
        "total_memory_time_ms": total_mem_ms,
        "total_comm_time_ms": total_comm_ms,
        "primary_bottleneck_module_id": best_mod_id,
        "primary_bottleneck_name": best_mod_name,
        "primary_bottleneck_percentage": primary_pct,
        "overall_bound": overall_bound,
        "category_breakdown": cat_breakdown,
    }

    raw_mk = raw_sum.get("megakernel") or native.get("megakernel")
    if isinstance(raw_mk, dict):
        mk_comp_ms = float(raw_mk.get("compute_time_ms", total_comp_ms) or 0.0)
        mk_comm_ms = float(
            raw_mk.get("communication_time_ms", total_comm_ms) or 0.0)
        raw_naive = dict(raw_mk.get("naive") or {})
        raw_unavoid = dict(raw_mk.get("unavoidable_memory") or {})
        naive_mem_ms = float(
            raw_naive.get("memory_time_ms", total_mem_ms) or 0.0)
        naive_step_ms = float(
            raw_naive.get("step_time_ms",
                          max(mk_comp_ms, naive_mem_ms, mk_comm_ms)) or 0.0)
        unavoid_mem_ms = float(raw_unavoid.get("memory_time_ms", 0.0) or 0.0)
        unavoid_step_ms = float(
            raw_unavoid.get("step_time_ms",
                            max(mk_comp_ms, unavoid_mem_ms, mk_comm_ms))
            or 0.0)
        bytes_by_class: dict[str, float] = {}
        for raw_mod in raw_modules:
            nl = max(1, int(raw_mod.get("layer_count", 1) or 1))
            for raw_mt in raw_mod.get("memory_terms") or []:
                if str(raw_mt.get("pipe", "BW_HBM") or "BW_HBM") != "BW_HBM":
                    continue
                tc_raw = str(raw_mt.get("tensor_class")
                             or "unknown").strip().lower()
                if tc_raw == "activation":
                    continue
                bytes_by_class[tc_raw] = bytes_by_class.get(tc_raw, 0.0) + (
                    nl * float(raw_mt.get("value", 0.0) or 0.0))
        naive_bytes = float(raw_naive.get("memory_bytes", 0.0) or 0.0)
        unavoid_bytes = float(raw_unavoid.get("memory_bytes", 0.0) or 0.0)
        raw_mk_per_kernel = raw_mk.get("per_kernel_step_time_ms")
        mk_per_kernel_ms = (float(raw_mk_per_kernel) if raw_mk_per_kernel
                            is not None else total_step_ms)
        summary["megakernel"] = {
            "per_kernel_step_time_ms":
            mk_per_kernel_ms,
            "mxu_time_ms":
            float(raw_mk.get("mxu_time_ms", mk_comp_ms) or 0.0),
            "vpu_time_ms":
            float(raw_mk.get("vpu_time_ms", 0.0) or 0.0),
            "mxu_vpu_overlap":
            str(raw_mk.get("mxu_vpu_overlap", "parallel") or "parallel"),
            "naive": {
                "step_time_ms":
                naive_step_ms,
                "compute_time_ms":
                mk_comp_ms,
                "memory_time_ms":
                naive_mem_ms,
                "comm_time_ms":
                mk_comm_ms,
                "bound":
                map_bound(
                    raw_naive.get("bottleneck"),
                    mk_comp_ms,
                    naive_mem_ms,
                    mk_comm_ms,
                ),
                "speedup_vs_per_kernel":
                float(raw_naive.get("speedup_vs_per_kernel", 1.0) or 1.0),
            },
            "unavoidable_memory": {
                "step_time_ms":
                unavoid_step_ms,
                "compute_time_ms":
                mk_comp_ms,
                "memory_time_ms":
                unavoid_mem_ms,
                "comm_time_ms":
                mk_comm_ms,
                "bound":
                map_bound(
                    raw_unavoid.get("bottleneck"),
                    mk_comp_ms,
                    unavoid_mem_ms,
                    mk_comm_ms,
                ),
                "speedup_vs_per_kernel":
                float(raw_unavoid.get("speedup_vs_per_kernel", 1.0) or 1.0),
                "memory_bytes_by_class":
                bytes_by_class,
                "avoided_activation_bytes":
                max(0.0, naive_bytes - unavoid_bytes),
                "classification_coverage":
                1.0,
                "provenance":
                "tensor_class",
            },
            "uses_raw_busy_times":
            True,
            "onchip_capacity_mib_per_device":
            float(flat_params.get("VMEM_CAPACITY_MB", 0.0) or 0.0) or None,
        }

    ir: dict[str, Any] = {
        "metadata": metadata,
        "parameters": parameters,
        "modules": modules,
        "summary": summary,
        "hbm_budget": hbm_budget,
    }
    if native.get("hardware_assumptions"):
        ir["hardware_assumptions"] = list(native["hardware_assumptions"])
    return ir


translate_to_roofline_ir = translate_to_roofline_data

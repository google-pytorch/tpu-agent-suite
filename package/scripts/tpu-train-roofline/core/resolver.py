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
"""Preset loader, two-level override merger, and convention resolver for analytic_roofline."""

from __future__ import annotations

import copy
import dataclasses
import json
import pathlib
import re
from typing import Any

from core.conventions import ModelingConventions, parse_modeling_conventions
from core.efficiency import (resolve_hardware_symbols,
                             resolve_hw_override_attribution)
from core.types import ComponentContext, Regime, dtype_to_bytes

PRESETS_DIR = pathlib.Path(__file__).resolve().parent.parent


class PresetNotFoundError(LookupError):
    """Raised when a requested hardware preset cannot be found."""


def list_presets() -> dict[str, list[str]]:
    """Returns available hardware presets grouped under 'hardware'."""
    cat_dir = PRESETS_DIR / "hardware"
    hw_presets = (sorted(
        p.stem for p in cat_dir.glob("*.json")) if cat_dir.is_dir() else [])
    return {"hardware": hw_presets}


_VALID_PRESET_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_VALID_PRESET_CATEGORIES = frozenset({"hardware"})


def load_preset_file(preset_name: str,
                     category: str | None = "hardware") -> dict[str, Any]:
    """Loads a hardware preset JSON file by name from hardware/."""
    cleaned = preset_name.strip().removesuffix(".json")
    if not cleaned or not _VALID_PRESET_NAME_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid preset identifier '{preset_name}'; preset names must"
            " contain only alphanumeric characters, underscores, or hyphens.")
    cat = category or "hardware"
    if cat not in _VALID_PRESET_CATEGORIES:
        raise ValueError(f"Invalid preset category '{category}'.")
    cat_root = (PRESETS_DIR / cat).resolve()
    candidate = (cat_root / f"{cleaned}.json").resolve()
    if not candidate.is_relative_to(cat_root):
        raise ValueError(
            f"Preset '{preset_name}' escapes preset directory {cat_root}.")
    if candidate.is_file():
        with candidate.open(encoding="utf-8") as fp:
            data: dict[str, Any] = json.load(fp)
            return data
    raise PresetNotFoundError(
        f"Preset '{preset_name}' not found under {cat_root}")


@dataclasses.dataclass
class ResolvedWorkload:
    """Fully merged workload specification ready for component dispatch and aggregation."""

    regime: Regime
    model_name: str
    hardware_name: str
    symbols: dict[str, float | int]
    raw_parameters: dict[str, Any]
    conventions: ModelingConventions
    components: list[dict[str, Any]]
    component_contexts: list[tuple[dict[str, Any], ComponentContext]]
    metadata: dict[str, Any]
    hw_sources: dict[str, str] = dataclasses.field(default_factory=dict)


def _apply_additional_components(
    base_components: list[dict[str, Any]],
    additional: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Applies append, prepend, insert_before, insert_after, and remove actions."""
    comps = [copy.deepcopy(c) for c in base_components]
    for item in additional:
        action = str(item.get("action", "append")).lower()
        target_id = str(item.get("target_id", ""))
        if action == "remove":
            if not target_id:
                raise ValueError(
                    "additional_components action 'remove' requires a non-empty 'target_id'."
                )
            remaining = [
                c for c in comps
                if c.get("id") != target_id and c.get("component") != target_id
            ]
            if len(remaining) == len(comps):
                raise ValueError(
                    f"additional_components action 'remove' target_id {target_id!r} matched no component."
                )
            comps = remaining
            continue

        entry = {
            k: copy.deepcopy(v)
            for k, v in item.items() if k not in ("action", "target_id")
        }
        if "id" not in entry:
            entry["id"] = str(entry.get("component",
                                        "custom_component")).replace("/", "_")

        if action == "prepend":
            comps.insert(0, entry)
        elif action in ("insert_before", "before"):
            if not target_id:
                raise ValueError(
                    f"additional_components action {action!r} requires a non-empty 'target_id'."
                )
            idx = next(
                (i for i, c in enumerate(comps) if c.get("id") == target_id),
                None,
            )
            if idx is None:
                raise ValueError(
                    f"additional_components action {action!r} target_id {target_id!r} matched no component."
                )
            comps.insert(idx, entry)
        elif action in ("insert_after", "after"):
            if not target_id:
                raise ValueError(
                    f"additional_components action {action!r} requires a non-empty 'target_id'."
                )
            idx = next(
                (i + 1
                 for i, c in enumerate(comps) if c.get("id") == target_id),
                None,
            )
            if idx is None:
                raise ValueError(
                    f"additional_components action {action!r} target_id {target_id!r} matched no component."
                )
            comps.insert(idx, entry)
        else:
            comps.append(entry)
    return comps


def resolve_input_spec(spec: dict[str, Any]) -> ResolvedWorkload:
    """Resolves an input JSON dict into a ``ResolvedWorkload`` with two-level overrides."""
    regime_str = str(spec.get("regime", "prefill")).lower()
    if regime_str not in ("prefill", "decode", "training"):
        raise ValueError(
            f"Unsupported regime '{regime_str}'; must be prefill, decode, or"
            " training")
    regime: Regime = regime_str  # type: ignore[assignment]

    # 1. Load optional hardware preset
    hw_preset_name = str(spec.get("hardware_preset", "tpu_v7x")).strip()
    hw_data: dict[str, Any]
    if hw_preset_name and hw_preset_name.lower() not in ("custom", "none"):
        hw_data = load_preset_file(hw_preset_name, category="hardware")
    else:
        hw_data = {"name": "custom", "parameters": {}, "sources": {}}

    # 2. Parse and merge modeling_conventions (hardware -> exec_config -> top-level)
    hw_nested_conv = (spec.get("hardware", {}).get("modeling_conventions")
                      if isinstance(spec.get("hardware"), dict) else None)
    exec_nested_conv = (spec.get("exec_config", {}).get("modeling_conventions")
                        if isinstance(spec.get("exec_config"), dict) else None)
    conventions = parse_modeling_conventions(
        hw_data.get("modeling_conventions"),
        hw_nested_conv,
        exec_nested_conv,
        spec.get("modeling_conventions"),
    )

    # 3. Resolve hardware symbols (honoring hw_overrides and remaining HW conventions)
    hw_overrides = dict(spec.get("hardware_overrides", {}))
    hw_symbols = resolve_hardware_symbols(hw_data, hw_overrides, conventions)
    conv_override_layer: dict[str, Any] = {}
    if conventions.ici_latency_us_per_hop is not None:
        conv_override_layer[
            "ici_latency_us_per_hop"] = conventions.ici_latency_us_per_hop
    if conventions.ici_flat_bw_gbs_per_device is not None:
        conv_override_layer[
            "ici_flat_bw_gbs_per_device"] = conventions.ici_flat_bw_gbs_per_device
    overridden_hw_keys = set(
        resolve_hw_override_attribution(hw_overrides, conv_override_layer
                                        or None))
    raw_sources = hw_data.get("sources") or {}
    hw_sources: dict[str, str] = {
        str(k): str(v)
        for k, v in raw_sources.items() if k not in overridden_hw_keys
    }

    # 4. Merge global parameters
    merged_params: dict[str, Any] = {}
    if isinstance(spec.get("parameters"), dict):
        merged_params.update(spec["parameters"])

    # Establish standard default symbols so component equations always have clean
    # fallbacks.
    # ASSUMPTION: illustrative model-shape fallbacks, used only when neither the
    # preset
    # nor the request sets a symbol. They are not hardware values, and real runs
    # should always pass a model preset or explicit parameters. Provenance:
    #   - Dense shape (D=4096, H_q=32, H_kv=8, D_h=128, F=14336, V=128256, S=4096)
    #   is
    #     the Llama-3-8B shape
    #     (https://huggingface.co/meta-llama/Meta-Llama-3-8B).
    #   - MLA ranks (D_cq=1536, D_c=512, D_nope=128, D_rope=64) are from
    #     https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json.
    #   - Indexer (H_idx=32, D_idx=128, K_idx=2048) is from
    #     https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json.
    #   - W_swa=1024 is the Gemma 4 sliding window
    #     (https://huggingface.co/google/gemma-4-31B/blob/main/config.json).
    #   - Linear attention (H_k_lin=16, D_k_lin=D_v_lin=128, K_conv=4) is from
    #     https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json.
    #     H_v_lin=32 and chunk_size=64 are illustrative.
    #   - F_expert / F_shared fall back to 2048 (illustrative). Unit
    #     counts/parallel degrees default to 1.
    defaults: dict[str, float | int] = {
        "B": 1,
        "S": 4096,
        "S_q": 1 if regime == "decode" else int(merged_params.get("S", 4096)),
        "D": 4096,
        "L": 1,
        "L_dense": 0,
        "L_moe": int(merged_params.get("L", 1)),
        "H_q": 32,
        "H_kv": 8,
        "D_h": 128,
        "D_v": int(merged_params.get("D_h", 128)),
        "F": 14336,
        "V": 128256,
        "E": 1,
        "K": 1,
        "E_shared": 0,
        "F_expert": int(merged_params.get("F", 2048)),
        "F_shared": int(merged_params.get("F_expert", 2048)),
        "TP": 1,
        "EP": 1,
        "FSDP": 1,
        "DP": 1,
        "CP": 1,
        "PCP": 1,
        "DCP": 1,
        "PP": 1,
        "kv_prefix": 0,
        "W_swa": 1024,
        "D_cq": 1536,
        "D_c": 512,
        "D_nope": 128,
        "D_rope": 64,
        "H_idx": 32,
        "D_idx": 128,
        "K_idx": 2048,
        "L_dsa": 0,
        "L_swa": 0,
        "L_global": 0,
        "L_gdn": 0,
        "L_gqa": 0,
        "H_k_lin": 16,
        "H_v_lin": 32,
        "D_k_lin": 128,
        "D_v_lin": 128,
        "K_conv": 4,
        "chunk_size": 64,
        "CFG": 1,
        "num_denoising_steps": 1,
    }

    symbols: dict[str, float | int] = dict(defaults)
    symbols.update(hw_symbols)
    for k, v in merged_params.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            symbols[k] = v

    if regime in ("prefill", "training") and "S_q" not in merged_params:
        symbols["S_q"] = symbols["S"]
    if regime == "prefill":
        if ("kv_prefix" not in merged_params
                and float(symbols["S_q"]) < float(symbols["S"])):
            symbols["kv_prefix"] = max(
                0.0,
                float(symbols["S"]) - float(symbols["S_q"]))
        elif ("kv_prefix" in merged_params
              and float(merged_params["kv_prefix"]) > 0
              and "S" not in merged_params):
            symbols["S"] = float(symbols["kv_prefix"]) + float(symbols["S_q"])

    # Honor convention overrides that map to symbols or dtypes ("Conventions Win")
    if conventions.shared_experts_in_step is False:
        symbols["E_shared"] = 0
    if conventions.count_norm_ops is False:
        symbols["norms_per_layer"] = 0

    # Derive Attention DP (defaults to DP when not distinguished from MoE DP*EP)
    if "Attn_DP" not in merged_params:
        symbols["Attn_DP"] = float(symbols.get("DP", 1))
    else:
        symbols["Attn_DP"] = float(merged_params["Attn_DP"])

    # Derive Expert_TP (defaults to TP; set to 1 under vLLM boolean ep: True)
    if "Expert_TP" not in merged_params:
        symbols["Expert_TP"] = float(symbols.get("TP", 1))
    else:
        symbols["Expert_TP"] = float(merged_params["Expert_TP"])

    # Derive total devices and sequence-parallel effective batch symbol
    n_devices = (float(symbols.get("TP", 1)) * float(symbols.get("EP", 1)) *
                 float(symbols.get("FSDP", 1)) * float(symbols.get("DP", 1)) *
                 float(symbols.get("CP", 1)) * float(symbols.get("PP", 1)))
    symbols["N_devices"] = max(n_devices, 1.0)

    # Resolve dtypes (honoring model_dtypes, weight_read_dtype, gradient_dtype, fsdp_*_dtype)
    weight_dtype = str(
        conventions.model_dtypes.get(
            "param_dtype",
            merged_params.get("weight_dtype", "bf16"),
        ))
    weight_read_dtype = str(
        conventions.weight_read_dtype
        or conventions.model_dtypes.get("param_dtype")
        or merged_params.get("weight_read_dtype", weight_dtype))
    act_dtype = str(
        conventions.model_dtypes.get(
            "act_dtype",
            merged_params.get("act_dtype", "bf16"),
        ))
    kv_dtype = str(
        conventions.model_dtypes.get(
            "kv_dtype",
            merged_params.get("kv_dtype", "bf16"),
        ))
    kv_write_dtype = str(
        conventions.model_dtypes.get(
            "kv_write_dtype",
            merged_params.get("kv_write_dtype", kv_dtype),
        ))
    attn_qk_dtype = str(
        conventions.model_dtypes.get(
            "attn_qk_dtype",
            merged_params.get("attn_qk_dtype", act_dtype),
        ))
    explicit_router_dt = ("router_dtype" in merged_params
                          or "router_dtype" in conventions.explicit_keys
                          or "router_dtype" in conventions.model_dtypes)
    router_dtype = str(
        conventions.model_dtypes.get(
            "router_dtype",
            merged_params.get(
                "router_dtype",
                conventions.router_dtype
                if "router_dtype" in conventions.explicit_keys else "bf16",
            ),
        ))
    grad_dtype = str(conventions.gradient_dtype
                     or merged_params.get("grad_dtype", weight_dtype))
    fsdp_ag_dtype = str(
        conventions.fsdp_all_gather_dtype
        or merged_params.get("fsdp_ag_dtype", weight_read_dtype))
    fsdp_rs_dtype = str(conventions.fsdp_reduce_scatter_dtype
                        or merged_params.get("fsdp_rs_dtype", grad_dtype))
    routed_weight_dtype = str(
        merged_params.get("routed_weight_dtype", weight_dtype))
    routed_weight_read_dtype = str(
        merged_params.get(
            "routed_weight_read_dtype",
            merged_params.get("routed_weight_dtype", weight_read_dtype),
        ))
    ep_dispatch_dtype = str(merged_params.get("ep_dispatch_dtype", act_dtype))
    ep_combine_dtype = str(merged_params.get("ep_combine_dtype", act_dtype))
    tp_rs_dtype = str(merged_params.get("tp_rs_dtype", act_dtype))
    tp_ag_dtype = str(merged_params.get("tp_ag_dtype", act_dtype))
    tp_comm_pipe = str(merged_params.get("tp_comm_pipe", "BW_ICI"))
    dp_comm_pipe = str(merged_params.get("dp_comm_pipe", "BW_ICI"))

    symbols["bytes_weight"] = dtype_to_bytes(weight_dtype)
    symbols["bytes_weight_read"] = dtype_to_bytes(weight_read_dtype)
    symbols["bytes_routed_weight"] = dtype_to_bytes(routed_weight_dtype)
    symbols["bytes_routed_weight_read"] = dtype_to_bytes(
        routed_weight_read_dtype)
    symbols["bytes_act"] = dtype_to_bytes(act_dtype)
    symbols["bytes_kv"] = dtype_to_bytes(kv_dtype)
    symbols["bytes_kv_write"] = dtype_to_bytes(kv_write_dtype)
    symbols["bytes_attn_qk"] = dtype_to_bytes(attn_qk_dtype)
    symbols["bytes_router_weight"] = (dtype_to_bytes(router_dtype)
                                      if explicit_router_dt else
                                      symbols["bytes_weight"])
    symbols["bytes_router_weight_read"] = (dtype_to_bytes(router_dtype)
                                           if explicit_router_dt else
                                           symbols["bytes_weight_read"])
    symbols["bytes_grad"] = dtype_to_bytes(grad_dtype)
    symbols["bytes_fsdp_ag"] = dtype_to_bytes(fsdp_ag_dtype)
    symbols["bytes_fsdp_rs"] = dtype_to_bytes(fsdp_rs_dtype)
    symbols["bytes_ep_dispatch"] = dtype_to_bytes(ep_dispatch_dtype)
    symbols["bytes_ep_combine"] = dtype_to_bytes(ep_combine_dtype)
    symbols["bytes_tp_rs"] = dtype_to_bytes(tp_rs_dtype)
    symbols["bytes_tp_ag"] = dtype_to_bytes(tp_ag_dtype)
    symbols["bytes_linear_state"] = dtype_to_bytes(
        conventions.linear_attention_state_dtype)

    explicit_act_dt = ("act_dtype" in merged_params
                       or "act_dtype" in conventions.model_dtypes)
    if explicit_act_dt:
        # Widest-operand MXU pipe rule: w8a16 (fp8 weight + bf16 activation)
        # dequantizes to BF16 MXU while preserving 1-byte HBM weight reads.
        widest_proj = max(dtype_to_bytes(weight_read_dtype),
                          dtype_to_bytes(act_dtype))
        widest_routed = max(dtype_to_bytes(routed_weight_read_dtype),
                            dtype_to_bytes(act_dtype))
        use_fp8_gemm = bool(
            merged_params.get("use_fp8_gemm", widest_proj <= 1.0))
        proj_pipe = ("Peak_MXU_FP8" if (use_fp8_gemm and widest_proj <= 1.0)
                     else "Peak_MXU_BF16")
        routed_use_fp8 = bool(
            merged_params.get("use_fp8_gemm", widest_routed <= 1.0))
        routed_pipe = ("Peak_MXU_FP8" if
                       (routed_use_fp8
                        and widest_routed <= 1.0) else "Peak_MXU_BF16")
    else:
        use_fp8_gemm = bool(
            merged_params.get("use_fp8_gemm", weight_read_dtype == "fp8"))
        proj_pipe = "Peak_MXU_FP8" if use_fp8_gemm else "Peak_MXU_BF16"
        routed_pipe = ("Peak_MXU_FP8" if
                       (use_fp8_gemm
                        and dtype_to_bytes(routed_weight_read_dtype) <= 1.0)
                       else "Peak_MXU_BF16")

    router_pipe = ("Peak_MXU_FP8" if
                   (explicit_router_dt and dtype_to_bytes(router_dtype) <= 1.0
                    and
                    (not explicit_act_dt or dtype_to_bytes(act_dtype) <= 1.0))
                   else "Peak_MXU_BF16")

    # Resolve attention score & AV compute pipes
    if conventions.attention_matmul_dtype == "activation":
        attn_pipe = "Peak_MXU_FP8" if act_dtype == "fp8" else "Peak_MXU_BF16"
    elif conventions.attention_matmul_dtype:
        attn_pipe = ("Peak_MXU_FP8" if conventions.attention_matmul_dtype
                     == "fp8" else "Peak_MXU_BF16")
    else:
        attn_pipe = proj_pipe

    if conventions.attention_av_dtype:
        av_pipe = ("Peak_MXU_FP8" if conventions.attention_av_dtype == "fp8"
                   else "Peak_MXU_BF16")
    else:
        av_pipe = attn_pipe

    # 5. Resolve component list (explicit components + additional_components)
    if "components" in spec and isinstance(spec["components"], list):
        comp_specs = [copy.deepcopy(c) for c in spec["components"]]
    else:
        comp_specs = []

    if isinstance(spec.get("additional_components"), list):
        comp_specs = _apply_additional_components(
            comp_specs, spec["additional_components"])

    has_indexer_comp = any(
        str(c.get("component")) == "attention/dsa_indexer" for c in comp_specs)
    has_explicit_k_idx = (
        "K_idx" in merged_params and float(merged_params["K_idx"]) > 0
        and (has_indexer_comp or float(merged_params.get("L_dsa", 0)) > 0
             or bool(merged_params.get("use_dsa_sparse_attention", False))))
    has_sparse_mla = (bool(
        merged_params.get("use_dsa_sparse_attention", has_indexer_comp
                          or has_explicit_k_idx))
                      and float(symbols.get("K_idx", 0)) > 0)

    # 6. Apply per-component overrides (component_overrides keyed by instance 'id' or 'component' type)
    comp_overrides: dict[str, Any] = spec.get("component_overrides", {})
    component_contexts: list[tuple[dict[str, Any], ComponentContext]] = []

    for idx, cspec in enumerate(comp_specs):
        comp_type = str(cspec["component"])
        inst_id = str(cspec.get("id", f"{comp_type.replace('/', '_')}_{idx}"))
        cspec["id"] = inst_id

        # Merge component-level overrides by component type first, then by specific instance id
        for match_key in (comp_type, inst_id):
            if match_key in comp_overrides and isinstance(
                    comp_overrides[match_key], dict):
                ov = comp_overrides[match_key]
                if "layer_count" in ov:
                    cspec["layer_count"] = ov["layer_count"]
                if "name" in ov:
                    cspec["name"] = ov["name"]
                if "params" in ov and isinstance(ov["params"], dict):
                    cspec.setdefault("params", {}).update(ov["params"])
                # Also allow flat parameter keys inside component_overrides[id]
                for ok, oval in ov.items():
                    if ok not in ("layer_count", "name", "params", "component",
                                  "id"):
                        cspec.setdefault("params", {})[ok] = oval

        local_params = copy.deepcopy(merged_params)
        local_symbols = dict(symbols)
        if isinstance(cspec.get("params"), dict):
            local_params.update(cspec["params"])
            for pk, pval in cspec["params"].items():
                if isinstance(pval,
                              (int, float)) and not isinstance(pval, bool):
                    local_symbols[pk] = pval

        layer_count_formula = str(cspec.get("layer_count", "1"))
        ctx = ComponentContext(
            regime=regime,
            symbols=local_symbols,
            params=local_params,
            conventions=conventions,
            instance_id=inst_id,
            instance_name=str(cspec.get("name", "")),
            layer_count_formula=layer_count_formula,
            weight_dtype=weight_dtype,
            weight_read_dtype=weight_read_dtype,
            act_dtype=act_dtype,
            kv_dtype=kv_dtype,
            kv_write_dtype=kv_write_dtype,
            grad_dtype=grad_dtype,
            fsdp_ag_dtype=fsdp_ag_dtype,
            fsdp_rs_dtype=fsdp_rs_dtype,
            proj_compute_pipe=proj_pipe,
            routed_compute_pipe=routed_pipe,
            router_compute_pipe=router_pipe,
            attn_compute_pipe=attn_pipe,
            av_compute_pipe=av_pipe,
            tp_comm_pipe=str(local_params.get("tp_comm_pipe", tp_comm_pipe)),
            dp_comm_pipe=str(local_params.get("dp_comm_pipe", dp_comm_pipe)),
            has_sparse_mla=bool(
                local_params.get("use_dsa_sparse_attention", has_sparse_mla)),
        )
        component_contexts.append((cspec, ctx))

    model_name = str(
        merged_params.get(
            "name",
            spec.get("metadata", {}).get("model_name", "custom_workload"),
        ))
    hardware_name = str(hw_data.get("name", hw_preset_name))

    return ResolvedWorkload(
        regime=regime,
        model_name=model_name,
        hardware_name=hardware_name,
        symbols=symbols,
        raw_parameters=merged_params,
        conventions=conventions,
        components=comp_specs,
        component_contexts=component_contexts,
        metadata=dict(spec.get("metadata", {})),
        hw_sources=hw_sources,
    )

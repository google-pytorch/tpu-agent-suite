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
"""Normalizer and typed representation for analytic_roofline modeling conventions."""

from __future__ import annotations

import math
import types
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints


@dataclass
class ModelingConventions:
    """Typed analytical modeling conventions controlling hardware, formulas, and result assembly."""

    # Group A: Hardware & Interconnect Conventions (5 keys)
    ici_bandwidth_model: Literal["per_link", "flat_per_device"] = "per_link"
    ici_flat_bw_gbs_per_device: float | None = None
    ici_latency_us_per_hop: float | None = None
    mxu_contraction_padding: bool = False
    attention_low_contraction_half_rate: bool = False

    # Group B: Result Assembly, Scope Filtering & Overlap Conventions (14 keys)
    pricing_model: Literal[
        "first_principles_roofline",
        "roofline_with_link_latency"] = "first_principles_roofline"
    comm_compute_overlap: Literal["default", "per_module", "per_pass_module",
                                  "none"] = "per_module"
    ep_comm_compute_overlap: Literal["auto", "overlapped", "serial"] = "auto"
    ping_pong_microbatches: int = 1
    activation_hbm_granularity: Literal["component_fused", "per_gemm_launch",
                                        "module_io"] = ("component_fused")
    fsdp_prefetch_buffers: int = 0
    step_scope: Literal["full", "matmul_attention_collectives"] = "full"
    include_lm_head: bool = True
    count_norm_ops: bool = True
    shared_experts_in_step: bool = True
    swiglu_fused_in_vmem: bool = False
    moe_permute_fused_in_vmem: bool = False
    separate_master_weight_copy: bool = True
    fsdp_shards_vocab_tables: bool = True

    # Group C: Component-Level Formula & Counting Conventions (34 logical keys;
    # 36 dataclass fields including 3 recompute_* fields populated from a
    # single "recompute" dict key)
    mla_weight_absorption: bool = True
    mla_prefill_weight_absorption: bool = False
    attention_av_dtype: str | None = None
    attention_matmul_dtype: str | None = None
    causal_attention: bool = True
    causal_sliding_window: bool = False
    # FlashAttention backward recomputes S = QK^T and performs 4 more matmuls
    # (dV, dP, dQ, dK) = 5 matmuls [FA2] https://arxiv.org/abs/2307.08691.
    flash_attention_bwd_matmuls: int = 5
    kv_head_dim_sharded_over_tp: bool = False
    moe_gmm_tile_m: int | None = None
    linear_attention_output_gate: bool = True
    linear_attention_state_dtype: str = "bf16"
    gdn_non_chunked_prefill: bool = False
    ep_dispatch_collective: Literal["all_to_all", "all_gather",
                                    "hierarchical_ag"] | None = None
    ep_hierarchical_order: Literal["ici_first", "d2d_first"] = "ici_first"
    pcp_kv_strategy: Literal["ring", "allgather"] = "ring"
    dcp_indexer_gather: Literal["two_ag", "single_ag"] = "two_ag"
    sparse_attention_strategy: Literal["gathered", "masked_dense"] = "gathered"
    indexer_fused_scores: bool = False
    router_dtype: str = "bf16"
    moe_unfused_routing_passes: bool = False
    moe_router_allgather: bool = False
    moe_read_all_experts_in_decode: bool = False
    tp_activation_sharding: Literal["replicated",
                                    "sequence_parallel"] = ("replicated")
    tp_logits_all_gather: bool = False
    recompute_policy: Literal["default", "none", "full", "custom"] = "default"
    recompute_saved_on_device: list[str] = field(default_factory=list)
    recompute_offloaded_to_host: list[str] = field(default_factory=list)
    recompute_ffn_down_projection: bool = False
    recompute_lm_head: bool = False
    fsdp_weight_gather: Literal[
        "once_per_layer_backward", "regather_for_recompute",
        "forward_gather_only"] = "once_per_layer_backward"
    fsdp_core_to_core_phase: bool = False
    vocab_table_regather_in_backward: bool | None = None
    input_embedding_as_matmul: bool = False
    tied_embeddings: bool | None = None
    model_dtypes: dict[str, str] = field(default_factory=dict)
    weight_read_dtype: str | None = None
    gradient_dtype: str | None = None
    fsdp_all_gather_dtype: str | None = None
    fsdp_reduce_scatter_dtype: str | None = None

    # Record of explicitly provided keys and their rationales
    explicit_keys: dict[str, Any] = field(default_factory=dict)
    rationales: dict[str, str] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        """Returns a dictionary of explicitly applied conventions for output metadata."""
        return dict(self.explicit_keys)


def unwrap_convention_entry(entry: Any) -> tuple[Any, str]:
    """Extracts (value, rationale) from either {'value': v, 'rationale': r} or bare v."""
    if isinstance(entry, dict) and "value" in entry:
        return entry["value"], str(entry.get("rationale", ""))
    return entry, ""


def _allowed_literal_values(hint: Any) -> tuple[Any, ...] | None:
    """Returns allowed values for Literal[...] or Literal[...] | None annotations."""
    origin = get_origin(hint)
    if origin is Literal:
        return get_args(hint)
    if origin in (Union, types.UnionType):
        allowed: list[Any] = []
        has_literal = False
        for arg in get_args(hint):
            if get_origin(arg) is Literal:
                has_literal = True
                allowed.extend(get_args(arg))
            elif arg is type(None):
                allowed.append(None)
            else:
                return None
        return tuple(allowed) if has_literal else None
    return None


_MOVED_CONVENTION_HINTS: dict[str, str] = {
    "peak_bf16_tflops_per_chip": "hw_overrides.bf16_tflops_per_chip",
    "peak_fp8_tflops_per_chip": "hw_overrides.fp8_tflops_per_chip",
    "peak_vpu_bf16_tflops_per_chip": "hw_overrides.vpu_bf16_tflops_per_chip",
    "peak_vpu_fp32_tflops_per_chip": "hw_overrides.vpu_fp32_tflops_per_chip",
    "hbm_bw_gbs_per_chip": "hw_overrides.hbm_bw_gbs_per_chip",
    "ici_link_bw_gbs_per_direction": "hw_overrides.ici_bw_gbs_per_link",
    "core_to_core_bw_gbs": "hw_overrides.d2d_bw_gbs",
    "prompt_len": "serving_config.prompt_len",
}


def parse_modeling_conventions(
    *raw_dicts: dict[str, Any] | None, ) -> ModelingConventions:
    """Parses and merges one or more raw modeling_conventions dictionaries."""
    conv = ModelingConventions()
    valid_fields = set(asdict(conv).keys()) - {"explicit_keys", "rationales"}

    for raw in raw_dicts:
        if not raw or not isinstance(raw, dict):
            continue
        for key, raw_entry in raw.items():
            if key.startswith("_"):
                continue
            val, rationale = unwrap_convention_entry(raw_entry)

            if key == "recompute":
                if not isinstance(val, dict):
                    raise ValueError("Unsupported recompute convention value"
                                     f" {val!r}; expected a dict.")
                policy = str(val.get("policy", "custom"))
                if policy not in ("default", "none", "full", "custom"):
                    raise ValueError(
                        f"Unsupported recompute.policy {policy!r}; must be one"
                        " of ('default', 'none', 'full', 'custom').")
                conv.recompute_policy = policy  # type: ignore[assignment]
                conv.recompute_saved_on_device = [
                    str(x) for x in val.get("saved_on_device", [])
                ]
                conv.recompute_offloaded_to_host = [
                    str(x) for x in val.get("offloaded_to_host", [])
                ]
            elif key in valid_fields:
                if (key in (
                        "moe_read_all_experts_in_decode",
                        "mla_prefill_weight_absorption",
                        "gdn_non_chunked_prefill",
                ) and not isinstance(val, bool)):
                    raise ValueError(
                        f"Unsupported {key} {val!r}; expected a boolean.")
                setattr(conv, key, val)
            elif key in _MOVED_CONVENTION_HINTS:
                raise ValueError(
                    f"Unknown modeling_conventions key {key!r};"
                    f" use {_MOVED_CONVENTION_HINTS[key]} instead.")
            else:
                raise ValueError(f"Unknown modeling_conventions key {key!r}.")

            conv.explicit_keys[key] = val
            if rationale:
                conv.rationales[key] = rationale

    hints = get_type_hints(ModelingConventions)
    for field_name in sorted(valid_fields):
        allowed = _allowed_literal_values(hints.get(field_name))
        if allowed is not None:
            current = getattr(conv, field_name)
            if current not in allowed:
                raise ValueError(
                    f"Unsupported {field_name} {current!r}; must be one of"
                    f" {allowed!r}.")

    if conv.ici_latency_us_per_hop is not None:
        val = conv.ici_latency_us_per_hop
        if (isinstance(val, bool) or not isinstance(val, (int, float))
                or not math.isfinite(float(val)) or float(val) < 0.0):
            raise ValueError(
                f"Invalid ici_latency_us_per_hop {val!r}; expected a finite"
                " number >= 0.0.")
        conv.ici_latency_us_per_hop = float(val)

    if conv.ici_flat_bw_gbs_per_device is not None:
        val = conv.ici_flat_bw_gbs_per_device
        if (isinstance(val, bool) or not isinstance(val, (int, float))
                or not math.isfinite(float(val)) or float(val) <= 0.0):
            raise ValueError(
                f"Invalid ici_flat_bw_gbs_per_device {val!r}; expected a"
                " finite number > 0.0.")
        conv.ici_flat_bw_gbs_per_device = float(val)

    return conv

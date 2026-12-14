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
"""Deterministic multi-parallelism and rematerialization sweep & ranking."""

from __future__ import annotations

import copy
import json
import math
import os
from collections.abc import Sequence
from typing import Any

import api
import presets

ALLOWED_CANDIDATE_KEYS: frozenset[str] = frozenset({
    "label",
    "dp",
    "fsdp",
    "tp",
    "pp",
    "ep",
    "cp",
    "remat_mode",
    "activation_checkpointing",
    "remat_policy",
    "microbatch_size",
    "gradient_accumulation_steps",
})

_INT_AXIS_KEYS: tuple[str, ...] = ("dp", "fsdp", "tp", "pp", "ep", "cp")

_REMAT_MODE_TO_POLICY: dict[str, str] = {
    "none": "none",
    "minimal": "minimal",
    "selective": "save_dot_except_mlpwi",
    "save_dot_except_mlpwi": "save_dot_except_mlpwi",
    "full": "full",
    "default": "default",
    "custom": "custom",
}

DEFAULT_TRAINING_REMAT_MODES: tuple[str, ...] = ("none", "selective", "full")
DEFAULT_MAX_AUTO_CANDIDATES: int = 256


def _rank_product(mapping: dict[str, Any]) -> int:
    """Returns the 6-axis parallelism rank product dp*fsdp*tp*pp*ep*cp."""
    prod = 1
    for axis in _INT_AXIS_KEYS:
        prod *= max(1, int(mapping.get(axis) or 1))
    return prod


def _effective_base_par(
    base_meta: dict[str, Any],
    base_params: dict[str, Any],
) -> dict[str, int]:
    """Resolves effective 6-axis baseline parallelism from `base_params` (falling back to `base_meta`)."""
    out: dict[str, int] = {}
    for axis in _INT_AXIS_KEYS:
        raw = base_params.get(axis.upper())
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            val = int(round(float(raw)))
        else:
            val = int(base_meta.get(axis) or 1)
        out[axis] = max(1, val)
    return out


def _make_infeasible_error_row(
    label: str,
    par_vals: dict[str, int],
    remat_mode: str,
    reason: str,
) -> dict[str, Any]:
    """Builds a standard infeasible sweep row for validation or eval errors."""
    return {
        "label": label,
        "parallelism": par_vals,
        "remat_mode": remat_mode,
        "step_time_ms": 0.0,
        "tokens_per_s_per_chip": 0.0,
        "hbm_total_gib": 0.0,
        "hbm_headroom_gib": 0.0,
        "hbm_deficit_gib": None,
        "bound_by": "Error",
        "comm_overhead_pct": 0.0,
        "speedup_vs_baseline": None,
        "feasible": False,
        "rejection_reason": reason,
    }


def _divisors(n: int) -> list[int]:
    """Returns all positive divisors of `n` in ascending order."""
    if n < 1:
        return [1]
    small: list[int] = []
    large: list[int] = []
    d = 1
    while d * d <= n:
        if n % d == 0:
            small.append(d)
            if d * d != n:
                large.append(n // d)
        d += 1
    return small + list(reversed(large))


def _validate_positive_int(val: Any, key: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(
            f"Candidate field {key!r} must be a positive integer, got {val!r}."
        )
    return val


_REMAT_ALIAS_KEYS: tuple[str, ...] = (
    "remat_mode",
    "activation_checkpointing",
    "remat_policy",
)

_STALE_BASE_PAR_KEYS: tuple[str, ...] = (
    "dp_mesh",
    "fsdp_mesh",
    "tp_mesh",
    "pp_mesh",
    "ep_mesh",
    "cp_mesh",
    "fsdp_cross_cores",
    "fsdp_uses_cores",
    "expert_tp",
    "attn_dp",
    "pp_layers",
    "pp_stage_index",
    "fsdp_transpose_mesh",
    "attn_dp_mesh",
    "edp_mesh",
)

_BACKEND_PAR_PARAM_KEYS: tuple[str, ...] = (
    "DP",
    "FSDP",
    "TP",
    "PP",
    "EP",
    "CP",
    "Attn_DP",
    "Expert_TP",
    "num_microbatches",
    "pp_stage_index",
    "pp_layers",
    "pp_bucket_tokens",
)


def _extract_remat_mode(cand: dict[str, Any], default_mode: str) -> str:
    found: list[tuple[str, str, str]] = []
    for k in _REMAT_ALIAS_KEYS:
        if cand.get(k) is not None:
            raw = cand[k]
            if not isinstance(raw, str):
                raise ValueError(
                    f"Candidate remat mode ({k!r}) must be a string, got {raw!r}."
                )
            mode = raw.strip().lower()
            if mode not in _REMAT_MODE_TO_POLICY:
                raise ValueError(
                    f"Unsupported remat_mode {raw!r}; expected one of"
                    f" {sorted(_REMAT_MODE_TO_POLICY.keys())}.")
            found.append((k, mode, _REMAT_MODE_TO_POLICY[mode]))
    if not found:
        return default_mode
    canonical_policies = {policy for _, _, policy in found}
    if len(canonical_policies) > 1:
        details = ", ".join(f"{k}={m!r}" for k, m, _ in found)
        raise ValueError(
            f"Conflicting remat alias keys in candidate: {details}.")
    return found[0][1]


def parse_remat_modes(
    remat_modes: str | Sequence[str] | None,
    *,
    regime: str = "training",
) -> tuple[str, ...]:
    """Parses and validates a list or comma-separated string of remat modes."""
    if remat_modes is None:
        return DEFAULT_TRAINING_REMAT_MODES if regime == "training" else (
            "default", )
    if isinstance(remat_modes, str):
        items = [
            s.strip().lower() for s in remat_modes.split(",") if s.strip()
        ]
    else:
        items = []
        for s in remat_modes:
            if not isinstance(s, str):
                raise ValueError("Each remat_mode must be a string, got"
                                 f" {type(s).__name__}: {s!r}.")
            norm = s.strip().lower()
            if norm:
                items.append(norm)
    if not items:
        raise ValueError("remat_modes must contain at least one remat mode.")
    out: list[str] = []
    for m in items:
        if m not in _REMAT_MODE_TO_POLICY:
            raise ValueError(f"Unsupported remat_mode {m!r}; expected one of"
                             f" {sorted(_REMAT_MODE_TO_POLICY.keys())}.")
        if m not in out:
            out.append(m)
    return tuple(out)


def _load_json_source(raw: str) -> Any:
    """Loads JSON from an inline array literal, a file path, or an @file path."""
    s = raw.strip()
    if not s:
        raise ValueError("Candidates argument must not be empty.")
    if s.startswith("["):
        try:
            return json.loads(s)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Malformed inline candidates JSON: {exc}") from exc
    path = s[1:] if s.startswith("@") else s
    if not os.path.isfile(path):
        if s.startswith("@"):
            raise ValueError(f"Candidates file not found: {path!r}")
        raise ValueError(
            f"Candidates path {s!r} does not exist and is not a JSON array.")
    with open(path, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Malformed candidates JSON in {path!r}: {exc}") from exc


def load_candidates_arg(arg: Any) -> list[dict[str, Any]]:
    """Loads explicit parallelism candidates from a list, JSON string, or path/@path."""
    if isinstance(arg, list):
        data: Any = arg
    elif isinstance(arg, str):
        data = _load_json_source(arg)
    else:
        raise ValueError(
            "Unsupported parallelism candidates type:"
            f" {type(arg).__name__}; expected a list of dicts or JSON file path."
        )

    if not isinstance(data, list) or not data:
        raise ValueError(
            "Parallelism candidates must be a non-empty JSON list of candidate"
            " dicts.")
    return [validate_candidate_dict(c) for c in data]


def validate_candidate_dict(cand: Any) -> dict[str, Any]:
    """Validates a single explicit candidate dict; raises ValueError on unknown keys or bad types."""
    if not isinstance(cand, dict):
        raise ValueError(
            f"Each parallelism candidate must be a dict, got {type(cand).__name__}."
        )
    unknown = sorted(set(cand.keys()) - ALLOWED_CANDIDATE_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown parallelism candidate key(s): {unknown}. Allowed keys:"
            f" {sorted(ALLOWED_CANDIDATE_KEYS)}.")
    out: dict[str, Any] = {}
    if "label" in cand:
        if not isinstance(cand["label"], str) or not cand["label"].strip():
            raise ValueError(
                f"Candidate 'label' must be a non-empty string, got {cand['label']!r}."
            )
        out["label"] = cand["label"].strip()
    for axis in _INT_AXIS_KEYS:
        if axis in cand:
            out[axis] = _validate_positive_int(cand[axis], axis)
    for k in ("microbatch_size", "gradient_accumulation_steps"):
        if k in cand:
            out[k] = _validate_positive_int(cand[k], k)
    remat_keys_present = [k for k in _REMAT_ALIAS_KEYS if k in cand]
    if remat_keys_present:
        for k in remat_keys_present:
            if cand[k] is None:
                raise ValueError(
                    f"Candidate remat mode ({k!r}) must be a string, got None."
                )
        out["remat_mode"] = _extract_remat_mode(cand, "default")
    return out


def _has_explicit_base_par(spec: dict[str, Any]) -> bool:
    """Returns True iff `spec` explicitly specifies any parallelism axis."""
    par_ov = spec.get("parallelism")
    if isinstance(par_ov, dict) and any(
            par_ov.get(k) is not None for k in (
                "dp",
                "fsdp",
                "tp",
                "pp",
                "ep",
                "cp",
                "dp_mesh",
                "fsdp_mesh",
                "tp_mesh",
                "pp_mesh",
                "ep_mesh",
                "cp_mesh",
            )):
        return True
    backend_opts = spec.get("backend_options")
    analytic_opts = (backend_opts.get("analytic_roofline") if isinstance(
        backend_opts, dict) else None)
    if isinstance(analytic_opts, dict):
        b_params = analytic_opts.get("parameters")
        if isinstance(b_params, dict) and any(
                b_params.get(k) is not None
                for k in ("DP", "FSDP", "TP", "PP", "EP", "CP")):
            return True
    return False


def _has_explicit_backend_hbm_override(spec: dict[str, Any]) -> bool:
    """Returns True iff backend_options.analytic_roofline overrides HBM_CAPACITY_GB."""
    backend_opts = spec.get("backend_options")
    analytic_opts = (backend_opts.get("analytic_roofline") if isinstance(
        backend_opts, dict) else None)
    if not isinstance(analytic_opts, dict):
        return False
    hw_dict = analytic_opts.get("hardware_overrides")
    return (isinstance(hw_dict, dict)
            and hw_dict.get("HBM_CAPACITY_GB") is not None)


def _unwrap_convention_entry(entry: Any) -> Any:
    """Extracts value from either {'value': v, ...} or bare v."""
    if isinstance(entry, dict) and "value" in entry:
        return entry["value"]
    return entry


def _resolve_device_granularity(spec: dict[str, Any]) -> str:
    """Resolves device_granularity with the exact precedence of presets.py."""
    hw_ov = dict(spec.get("hw_overrides") or {})
    hw_ov.update(dict(spec.get("hardware_overrides") or {}))
    par_ov = spec.get("parallelism") or {}
    return str(
        hw_ov.get("device_granularity") or par_ov.get("device_granularity")
        or spec.get("device_granularity") or "auto").strip().lower()


def _resolve_target_device_count(
    norm_spec: dict[str, Any],
    base_spec: dict[str, Any] | None = None,
) -> int:
    """Determines single-slice rank count `N_devices` consistently."""
    meta = norm_spec.get("_meta") or {}
    slice_chips = max(1, int(meta.get("slice_chips") or 1))
    cores_per_chip = max(1, int(meta.get("cores_per_chip") or 1))
    if cores_per_chip <= 1:
        return slice_chips
    if base_spec is not None:
        par_ov = base_spec.get("parallelism") or {}
        dev_gran = _resolve_device_granularity(base_spec)
        if dev_gran == "core":
            return slice_chips * cores_per_chip
        if dev_gran == "chip":
            return slice_chips
        raw_cross = par_ov.get("fsdp_cross_cores")
        base_cross_cores = bool(raw_cross if raw_cross is not None else par_ov.
                                get("fsdp_uses_cores", False))
        base_ranks = _rank_product(
            _effective_base_par(meta,
                                norm_spec.get("parameters") or {}))
        if base_cross_cores or base_ranks > slice_chips:
            return slice_chips * cores_per_chip
        return slice_chips
    core_divisor = max(1, int(round(float(meta.get("core_divisor") or 1.0))))
    return slice_chips * core_divisor


def compute_ga_step_time_ms(
    summary: dict[str, Any],
    pp_deg: int,
    ga_steps: int,
) -> float:
    """Scales a single-microbatch step summary to `ga_steps` microbatches."""
    micro_step_ms = float(summary.get("total_step_time_ms") or 0.0)
    if ga_steps <= 1:
        return micro_step_ms
    dp_ser_ms = float(summary.get("dp_serialized_comm_time_ms") or 0.0)
    opt_step_ms = float(summary.get("optimizer_step_time_ms") or 0.0)
    once_per_step_ms = dp_ser_ms + opt_step_ms
    pp_info = summary.get("pp_stages")
    if (pp_deg > 1 and isinstance(pp_info, dict)
            and pp_info.get("bottleneck_stage_non_once_ms") is not None):
        bottleneck_ms = float(pp_info["bottleneck_stage_non_once_ms"])
        return micro_step_ms + float(ga_steps - 1) * bottleneck_ms
    stage_micro_ms = max(0.0, micro_step_ms - once_per_step_ms) / float(
        max(1, pp_deg))
    return (stage_micro_ms * float(ga_steps + max(1, pp_deg) - 1) +
            once_per_step_ms)


def format_candidate_label(
    par: dict[str, int],
    remat_mode: str,
    *,
    microbatch_size: int | None = None,
    gradient_accumulation_steps: int | None = None,
) -> str:
    """Builds a deterministic human-readable label for a candidate configuration."""
    parts = [f"fsdp={par['fsdp']}", f"tp={par['tp']}"]
    if par["pp"] > 1:
        parts.append(f"pp={par['pp']}")
    if par["ep"] > 1:
        parts.append(f"ep={par['ep']}")
    if par["cp"] > 1:
        parts.append(f"cp={par['cp']}")
    if par["dp"] > 1:
        parts.append(f"dp={par['dp']}")
    label = ",".join(parts) + f"/{remat_mode}"
    if microbatch_size is not None:
        label += f"/mbs={microbatch_size}"
    if gradient_accumulation_steps is not None and gradient_accumulation_steps > 1:
        label += f"/ga={gradient_accumulation_steps}"
    return label


def _canonical_remat_key(remat_mode: str) -> str:
    """Maps remat modes that model identically onto a single canonical dedup key."""
    policy = _REMAT_MODE_TO_POLICY[remat_mode]
    if policy in ("none", "minimal"):
        return "none"
    return policy


def _is_moe_model(norm_spec: dict[str, Any]) -> bool:
    """Returns True iff `norm_spec` has routed MoE layers and an MoE component."""
    params = norm_spec.get("parameters") or {}
    e_routed = int(params.get("E") or 1)
    l_moe = int(params.get("L_moe") or 0)
    components = list(norm_spec.get("components") or []) + list(
        norm_spec.get("additional_components") or [])
    has_moe_comp = any(
        str(c.get("component") or "") in ("ffn/moe", "ffn/latent_moe", "moe")
        for c in components if isinstance(c, dict))
    return e_routed > 1 and l_moe > 0 and has_moe_comp


def _validate_mesh_against_architecture(
    par_vals: dict[str, int],
    norm_spec: dict[str, Any],
    *,
    dev_gran: str = "auto",
    effective_batch_size: int | None = None,
    base_pp: int | None = None,
) -> str | None:
    """Checks architectural divisibility, slice capacity, and whole-batch constraints."""
    params = norm_spec.get("parameters") or {}
    meta = norm_spec.get("_meta") or {}
    tp = par_vals["tp"]
    pp = par_vals["pp"]
    ep = par_vals["ep"]
    cp = par_vals["cp"]

    slice_chips = max(1, int(meta.get("slice_chips") or 1))
    cores_per_chip = max(1, int(meta.get("cores_per_chip") or 1))
    max_in_slice_ranks = (slice_chips if dev_gran == "chip" else slice_chips *
                          cores_per_chip)
    in_slice_ranks = (par_vals["fsdp"] * tp * pp * ep * cp)
    if in_slice_ranks > max_in_slice_ranks:
        return (f"INVALID_MESH: in-slice non-DP ranks"
                f" fsdp*tp*pp*ep*cp={in_slice_ranks} exceeds single-slice"
                f" capacity {max_in_slice_ranks}")

    h_q = int(params.get("H_q") or 0)
    h_kv = int(params.get("H_kv") or 0)
    h_kv_global = int(params.get("H_kv_global") or 0)
    h_k_lin = int(params.get("H_k_lin") or 0)
    h_v_lin = int(params.get("H_v_lin") or 0)
    num_layers = int(params.get("L") or 0)
    e_routed = int(params.get("E") or 1)
    seq_len = int(params.get("S") or 0)
    global_batch_size = (int(effective_batch_size) if effective_batch_size
                         is not None else int(params.get("B") or 0))

    if h_q > 0 and h_q % tp != 0:
        return f"INVALID_MESH: tp={tp} does not divide num_q_heads={h_q}"
    if h_kv > 0 and h_kv % tp != 0:
        return f"INVALID_MESH: tp={tp} does not divide num_kv_heads={h_kv}"
    if h_kv_global > 0 and h_kv_global % tp != 0:
        return (f"INVALID_MESH: tp={tp} does not divide"
                f" global_num_kv_heads={h_kv_global}")
    if h_k_lin > 0 and h_k_lin % tp != 0:
        return f"INVALID_MESH: tp={tp} does not divide H_k_lin={h_k_lin}"
    if h_v_lin > 0 and h_v_lin % tp != 0:
        return f"INVALID_MESH: tp={tp} does not divide H_v_lin={h_v_lin}"
    if pp > 1 and num_layers > 0:
        if pp > num_layers:
            return f"INVALID_MESH: pp={pp} exceeds num_layers={num_layers}"
        if num_layers % pp != 0 and pp != base_pp:
            return f"INVALID_MESH: pp={pp} does not divide num_layers={num_layers}"
    if cp > 1 and seq_len > 0 and seq_len % cp != 0:
        return f"INVALID_MESH: cp={cp} does not divide seq_len={seq_len}"
    if ep > 1:
        if not _is_moe_model(norm_spec):
            return (f"INVALID_MESH: ep={ep} requires an MoE model with"
                    f" routed experts and L_moe > 0")
        if e_routed % ep != 0:
            return (f"INVALID_MESH: ep={ep} does not divide"
                    f" num_experts={e_routed}")
    data_parallel_ways = par_vals["dp"] * par_vals["fsdp"] * ep
    if global_batch_size > 0 and (data_parallel_ways > global_batch_size or
                                  global_batch_size % data_parallel_ways != 0):
        return (f"INVALID_MESH: dp*fsdp*ep={data_parallel_ways} must evenly"
                f" divide global_batch_size={global_batch_size}")
    return None


def _stratify_meshes(meshes: list[dict[str, int]]) -> list[dict[str, int]]:
    """Orders meshes by structural simplicity, round-robin across (axis_mask, tp)."""
    if len(meshes) <= 1:
        return meshes
    by_tier: dict[int, dict[tuple[tuple[bool, bool, bool], int],
                            list[dict[str, int]]]] = {}
    for m in meshes:
        mask = (m["pp"] > 1, m["ep"] > 1, m["cp"] > 1)
        tier = int(mask[0]) + int(mask[1]) + int(mask[2])
        bucket_key = (mask, m["tp"])
        by_tier.setdefault(tier, {}).setdefault(bucket_key, []).append(m)

    ordered: list[dict[str, int]] = []
    for tier in sorted(by_tier.keys()):
        buckets = by_tier[tier]
        keys = sorted(buckets.keys())
        max_len = max(len(buckets[k]) for k in keys)
        for i in range(max_len):
            for k in keys:
                if i < len(buckets[k]):
                    ordered.append(buckets[k][i])
    return ordered


def _resolve_candidate_par_vals(
    base_meta: dict[str, Any],
    cand: dict[str, Any],
) -> dict[str, int]:
    """Resolves 6-axis integer parallelism dict by overlaying `cand` onto `base_meta`."""
    par_vals: dict[str, int] = {}
    for axis in _INT_AXIS_KEYS:
        if axis in cand and cand[axis] is not None:
            par_vals[axis] = int(cand[axis])
        else:
            par_vals[axis] = max(1, int(base_meta.get(axis) or 1))
    return par_vals


def _enumerate_parallelism_candidates_with_total(
    base_spec: dict[str, Any],
    *,
    max_tp: int | None = None,
    allow_pp: bool = False,
    allow_ep: bool = False,
    allow_cp: bool = False,
    remat_modes: str | Sequence[str] | None = None,
    max_candidates: int | None = DEFAULT_MAX_AUTO_CANDIDATES,
) -> tuple[list[dict[str, Any]], int, int]:
    """Internal helper returning `(candidates, n_devices, total_untruncated)`."""
    if max_candidates is not None:
        _validate_positive_int(max_candidates, "max_candidates")
    norm_spec = presets.normalize_to_engine_spec(base_spec)
    regime = str(norm_spec.get("regime") or "training").strip().lower()
    if regime != "training":
        raise ValueError(
            f"Parallelism sweep is only supported for training specs (got regime={regime!r})."
        )
    meta = norm_spec.get("_meta") or {}
    params = norm_spec.get("parameters") or {}
    base_ranks = _rank_product(_effective_base_par(meta, params))
    max_slice_ranks = _resolve_target_device_count(norm_spec, base_spec)
    if base_ranks > max_slice_ranks:
        raise ValueError(
            f"Auto parallelism sweep only supports single-slice specs"
            f" (base spec has {base_ranks} ranks > single-slice capacity"
            f" {max_slice_ranks}). Pass explicit parallelism candidates or a"
            f" single-slice hardware spec.")
    if _has_explicit_base_par(base_spec) and 1 < base_ranks < max_slice_ranks:
        n_devices = base_ranks
    else:
        n_devices = max_slice_ranks

    h_q = int(params.get("H_q") or 0)
    h_kv = int(params.get("H_kv") or 0)
    h_kv_global = int(params.get("H_kv_global") or 0)
    h_k_lin = int(params.get("H_k_lin") or 0)
    h_v_lin = int(params.get("H_v_lin") or 0)
    num_layers = int(params.get("L") or 1)
    e_routed = int(params.get("E") or 1)
    is_moe = _is_moe_model(norm_spec)
    seq_len = int(params.get("S") or 0)
    global_batch_size = int(params.get("B") or 0)

    if max_tp is not None:
        _validate_positive_int(max_tp, "max_tp")
        tp_cap = min(max_tp, n_devices)
    else:
        tp_cap = min(16, n_devices)

    raw_modes = parse_remat_modes(remat_modes, regime=regime)
    deduped_modes: list[str] = []
    seen_remat_keys: set[str] = set()
    for m in raw_modes:
        ckey = _canonical_remat_key(m)
        if ckey not in seen_remat_keys:
            seen_remat_keys.add(ckey)
            deduped_modes.append(m)
    modes = tuple(deduped_modes)

    tp_values = [
        tp for tp in _divisors(n_devices) if tp <= tp_cap and (
            h_q <= 0 or h_q % tp == 0) and (h_kv <= 0 or h_kv % tp == 0) and (
                h_kv_global <= 0 or h_kv_global %
                tp == 0) and (h_k_lin <= 0 or h_k_lin %
                              tp == 0) and (h_v_lin <= 0 or h_v_lin % tp == 0)
    ]

    meshes: list[dict[str, int]] = []
    for tp in tp_values:
        rem_after_tp = n_devices // tp
        if allow_pp:
            pp_values = [
                pp for pp in _divisors(rem_after_tp)
                if pp <= min(16, rem_after_tp) and num_layers % pp == 0
            ]
        else:
            pp_values = [1]

        for pp in pp_values:
            rem_after_pp = rem_after_tp // pp
            if allow_ep and is_moe:
                ep_values = [
                    ep for ep in _divisors(rem_after_pp) if e_routed % ep == 0
                ]
            else:
                ep_values = [1]

            for ep in ep_values:
                rem_after_ep = rem_after_pp // ep
                if allow_cp:
                    cp_values = [
                        cp for cp in _divisors(rem_after_ep)
                        if cp <= min(16, rem_after_ep) and (
                            seq_len <= 0 or seq_len % cp == 0)
                    ]
                else:
                    cp_values = [1]

                for cp in cp_values:
                    rem_after_cp = rem_after_ep // cp
                    fsdp_values = list(reversed(_divisors(rem_after_cp)))
                    for fsdp in fsdp_values:
                        dp = rem_after_cp // fsdp
                        data_parallel_ways = dp * fsdp * ep
                        if global_batch_size > 0 and (
                                data_parallel_ways > global_batch_size or
                                global_batch_size % data_parallel_ways != 0):
                            continue
                        meshes.append({
                            "dp": dp,
                            "fsdp": fsdp,
                            "tp": tp,
                            "pp": pp,
                            "ep": ep,
                            "cp": cp,
                        })

    ordered_meshes = _stratify_meshes(meshes)
    total_untruncated = len(ordered_meshes) * len(modes)
    if max_candidates is not None and total_untruncated > max_candidates:
        if max_candidates >= len(modes):
            max_meshes = max_candidates // len(modes)
            selected_meshes = ordered_meshes[:max_meshes]
            candidates = [{
                **par_dict,
                "remat_mode": mode,
                "label": format_candidate_label(par_dict, mode),
            } for par_dict in selected_meshes for mode in modes]
        else:
            all_cands = [{
                **par_dict,
                "remat_mode": mode,
                "label": format_candidate_label(par_dict, mode),
            } for par_dict in ordered_meshes for mode in modes]
            candidates = all_cands[:max_candidates]
    else:
        candidates = [{
            **par_dict,
            "remat_mode": mode,
            "label": format_candidate_label(par_dict, mode),
        } for par_dict in ordered_meshes for mode in modes]
    return candidates, n_devices, total_untruncated


def enumerate_parallelism_candidates(
    base_spec: dict[str, Any],
    *,
    max_tp: int | None = None,
    allow_pp: bool = False,
    allow_ep: bool = False,
    allow_cp: bool = False,
    remat_modes: str | Sequence[str] | None = None,
    max_candidates: int | None = DEFAULT_MAX_AUTO_CANDIDATES,
) -> tuple[list[dict[str, Any]], int]:
    """Deterministically enumerates valid parallelism meshes and remat modes for `base_spec`.

    Returns:
      A tuple ``(candidates, n_devices)`` where every candidate satisfies
      ``dp * fsdp * tp * pp * cp * ep == n_devices``, integer per-rank batch
      divisibility (``B % (dp * fsdp * ep) == 0``), and architectural
      divisibility constraints (``H_q % tp == 0``, ``H_kv % tp == 0`` when
      ``H_kv > 0``, ``L % pp == 0``, ``E % ep == 0`` when MoE + ``allow_ep``).
    """
    candidates, n_devices, _ = _enumerate_parallelism_candidates_with_total(
        base_spec,
        max_tp=max_tp,
        allow_pp=allow_pp,
        allow_ep=allow_ep,
        allow_cp=allow_cp,
        remat_modes=remat_modes,
        max_candidates=max_candidates,
    )
    return candidates, n_devices


def _build_candidate_spec(
    base_spec: dict[str, Any],
    cand: dict[str, Any],
    default_remat: str,
    *,
    base_meta: dict[str, Any] | None = None,
    base_params: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, int], str, int, int | None]:
    """Constructs the call spec for a single candidate override dict."""
    spec = copy.deepcopy(base_spec)
    spec.pop("parallelism_candidates", None)

    if base_meta is None or base_params is None:
        norm_tmp = presets.normalize_to_engine_spec(spec)
        if base_meta is None:
            base_meta = norm_tmp.get("_meta") or {}
        if base_params is None:
            base_params = norm_tmp.get("parameters") or {}

    base_par = dict(spec.get("parallelism") or {})
    raw_cross = base_par.get("fsdp_cross_cores")
    base_cross_cores = bool(raw_cross if raw_cross is not None else base_par.
                            get("fsdp_uses_cores", False))
    cores_per_chip = max(1, int(base_meta.get("cores_per_chip") or 1))
    slice_chips = max(1, int(base_meta.get("slice_chips") or 1))
    base_par_eff = _effective_base_par(base_meta, base_params)
    base_ranks = _rank_product(base_par_eff)
    base_core_divisor = max(1.0, float(base_meta.get("core_divisor") or 1.0))
    dev_gran = _resolve_device_granularity(spec)

    par_vals = _resolve_candidate_par_vals(base_par_eff, cand)
    cand_ranks = _rank_product(par_vals)

    is_core_granularity = (
        dev_gran == "core"
        or (dev_gran == "auto" and
            (cand_ranks == slice_chips * cores_per_chip or
             (cand_ranks == base_ranks and base_core_divisor > 1.0))))
    preserve_cross_cores = (base_cross_cores and cores_per_chip > 1
                            and is_core_granularity
                            and par_vals["fsdp"] >= cores_per_chip
                            and par_vals["fsdp"] % cores_per_chip == 0
                            and par_vals["tp"] == 1)

    # Strip explicit submesh and dual-core / specialized overrides so candidate
    # scalar axis values take effect cleanly without leaking stale base state.
    # Preserve pp_layers and pp_stage_index when the candidate keeps the
    # baseline pp degree.
    base_pp = base_par_eff["pp"]
    keep_pp_layout = par_vals["pp"] > 1 and par_vals["pp"] == base_pp
    for stale_key in _STALE_BASE_PAR_KEYS:
        if stale_key in ("pp_layers", "pp_stage_index") and keep_pp_layout:
            continue
        base_par.pop(stale_key, None)
    base_par.update(par_vals)
    if preserve_cross_cores:
        base_par["fsdp"] = par_vals["fsdp"] // cores_per_chip
        base_par["fsdp_cross_cores"] = True
    elif (is_core_granularity and dev_gran == "auto"
          and cand_ranks <= slice_chips):
        base_par["device_granularity"] = "core"
        for hw_ov_key in ("hw_overrides", "hardware_overrides"):
            if isinstance(spec.get(hw_ov_key), dict):
                spec[hw_ov_key].pop("device_granularity", None)
    spec["parallelism"] = base_par

    remat_mode = _extract_remat_mode(cand, default_remat)
    regime = str(spec.get("regime") or "training").strip().lower()
    ga_steps = 1
    mbs_out: int | None = None

    if regime == "training":
        tcfg = dict(spec.get("training_config") or {})
        tcfg["remat_policy"] = _REMAT_MODE_TO_POLICY[remat_mode]
        base_ga = max(1, int(tcfg.get("gradient_accumulation_steps") or 1))
        base_micro_gbs = int(
            base_params.get("B") or tcfg.get("global_batch_size") or 1024)
        effective_gbs = base_micro_gbs * base_ga
        data_parallel_ways = max(
            1,
            par_vals["dp"] * par_vals["fsdp"] * par_vals["ep"],
        )
        has_mbs = cand.get("microbatch_size") is not None
        has_ga = cand.get("gradient_accumulation_steps") is not None
        rewrote_gbs = False
        ga_steps = base_ga
        micro_global = base_micro_gbs

        if has_mbs and has_ga:
            mbs_out = int(cand["microbatch_size"])
            ga_steps = int(cand["gradient_accumulation_steps"])
            micro_global = mbs_out * data_parallel_ways
            if micro_global * ga_steps != effective_gbs:
                raise ValueError(
                    f"Conflicting microbatch_size={mbs_out} and"
                    f" gradient_accumulation_steps={ga_steps} for"
                    f" dp*fsdp*ep={data_parallel_ways} and"
                    f" global_batch_size={effective_gbs}:"
                    f" {mbs_out} * {data_parallel_ways} * {ga_steps} ="
                    f" {micro_global * ga_steps} != {effective_gbs}.")
            tcfg["global_batch_size"] = micro_global
            rewrote_gbs = True
        elif has_mbs:
            mbs_out = int(cand["microbatch_size"])
            micro_global = mbs_out * data_parallel_ways
            if micro_global > effective_gbs or effective_gbs % micro_global != 0:
                raise ValueError(
                    f"microbatch_size={mbs_out} with"
                    f" dp*fsdp*ep={data_parallel_ways} gives"
                    f" micro_global_batch_size={micro_global}, which must"
                    f" evenly divide global_batch_size={effective_gbs}.")
            ga_steps = effective_gbs // micro_global
            tcfg["global_batch_size"] = micro_global
            rewrote_gbs = True
        elif has_ga:
            ga_steps = int(cand["gradient_accumulation_steps"])
            if effective_gbs % ga_steps != 0:
                raise ValueError(
                    f"gradient_accumulation_steps={ga_steps} must evenly"
                    f" divide global_batch_size={effective_gbs}.")
            micro_global = effective_gbs // ga_steps
            if (micro_global < data_parallel_ways
                    or micro_global % data_parallel_ways != 0):
                raise ValueError(
                    f"gradient_accumulation_steps={ga_steps} gives"
                    f" micro_global_batch_size={micro_global}, which must be"
                    f" evenly divisible by dp*fsdp*ep={data_parallel_ways}.")
            tcfg["global_batch_size"] = micro_global
            rewrote_gbs = True
        if ga_steps > 1:
            tcfg["gradient_accumulation_steps"] = ga_steps
        else:
            tcfg.pop("gradient_accumulation_steps", None)
        spec["training_config"] = tcfg

        # Strip/update backend_options.analytic_roofline overrides that would
        # otherwise clobber candidate parallelism, remat_mode, or microbatch/GA
        # global_batch_size.
        backend_opts = spec.get("backend_options")
        analytic_opts = (backend_opts.get("analytic_roofline") if isinstance(
            backend_opts, dict) else None)
        if isinstance(analytic_opts, dict):
            b_params = analytic_opts.get("parameters")
            if isinstance(b_params, dict):
                for pk in _BACKEND_PAR_PARAM_KEYS:
                    if pk in ("pp_layers",
                              "pp_stage_index") and keep_pp_layout:
                        continue
                    b_params.pop(pk, None)
                if rewrote_gbs:
                    b_params.pop("B", None)
            winning_remat_src: tuple[str, str] | None = None
            for conv_key in ("modeling_conventions", "conventions"):
                c_dict = analytic_opts.get(conv_key)
                if not isinstance(c_dict, dict):
                    continue
                for k, raw_val in c_dict.items():
                    if k == "recompute":
                        val = _unwrap_convention_entry(raw_val)
                        if isinstance(val, dict):
                            winning_remat_src = (conv_key, "recompute")
                    elif k == "recompute_policy":
                        val = _unwrap_convention_entry(raw_val)
                        if val is not None and str(val).strip():
                            winning_remat_src = (conv_key, "recompute_policy")
            for conv_key in ("modeling_conventions", "conventions"):
                c_dict = analytic_opts.get(conv_key)
                if isinstance(c_dict, dict):
                    nested_recompute = _unwrap_convention_entry(
                        c_dict.get("recompute"))
                    preserve_nested_custom = (
                        remat_mode == "custom"
                        and winning_remat_src == (conv_key, "recompute")
                        and isinstance(nested_recompute, dict)
                        and str(nested_recompute.get("policy")
                                or "custom").strip().lower() == "custom")
                    rk_keys: tuple[str, ...] = (("recompute_policy", ) if
                                                preserve_nested_custom else (
                                                    "recompute",
                                                    "recompute_policy",
                                                ))
                    if remat_mode != "custom":
                        rk_keys += (
                            "recompute_saved_on_device",
                            "recompute_offloaded_to_host",
                        )
                    for rk in rk_keys:
                        c_dict.pop(rk, None)

    return spec, par_vals, remat_mode, ga_steps, mbs_out


def sweep_parallelism(
    base_spec: dict[str, Any],
    *,
    candidates: list[dict[str, Any]] | str | None = None,
    max_tp: int | None = None,
    allow_pp: bool = False,
    allow_ep: bool = False,
    allow_cp: bool = False,
    remat_modes: str | Sequence[str] | None = None,
    hbm_margin: float = 0.90,
    top_k: int = 10,
    max_candidates: int | None = DEFAULT_MAX_AUTO_CANDIDATES,
    baseline_step_time_ms: float | None = None,
) -> dict[str, Any]:
    """Evaluates candidate parallelism/remat schemes and ranks HBM-feasible configs.

    Args:
      base_spec: Canonical RooflineCallSpec dict.
      candidates: Explicit list of candidate dicts, JSON path/@path/array,
        ``"auto"``, or ``None`` (auto-enumerate unless ``base_spec`` contains
        ``parallelism_candidates``).
      max_tp: Optional maximum TP degree during auto-enumeration.
      allow_pp: Allow PP > 1 during auto-enumeration.
      allow_ep: Allow EP > 1 for MoE models during auto-enumeration.
      allow_cp: Allow CP > 1 during auto-enumeration.
      remat_modes: Rematerialization modes to sweep during auto-enumeration.
      hbm_margin: Fraction of HBM capacity usable (0 < hbm_margin <= 1.0).
      top_k: Maximum number of feasible candidates returned in
        ``ranked_candidates``.
      max_candidates: Safety cap on auto-enumerated candidates (default 256;
        ``None`` disables capping).
      baseline_step_time_ms: Optional pre-computed baseline step time in ms for
        computing ``speedup_vs_baseline``.

    Returns:
      Structured ``parallelism_sweep`` dict matching ``schemas/roofline-output.json``.
    """
    if (isinstance(hbm_margin, bool) or not isinstance(hbm_margin,
                                                       (int, float))
            or not math.isfinite(float(hbm_margin))
            or not (0.0 < float(hbm_margin) <= 1.0)):
        raise ValueError(
            f"hbm_margin must be in (0.0, 1.0], got {hbm_margin!r}.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")
    if max_tp is not None:
        _validate_positive_int(max_tp, "max_tp")
    if max_candidates is not None:
        _validate_positive_int(max_candidates, "max_candidates")
    if remat_modes is not None:
        parse_remat_modes(remat_modes, regime="training")

    clean_base = copy.deepcopy(base_spec)
    spec_candidates = clean_base.pop("parallelism_candidates", None)

    norm_base = presets.normalize_to_engine_spec(clean_base)
    regime = str(norm_base.get("regime") or "decode").strip().lower()
    if regime != "training":
        raise ValueError(
            f"Parallelism sweep is only supported for training specs (got regime={regime!r})."
        )

    def _extract_remat_from_conv_dict(d: Any, current: str = "") -> str:
        if not isinstance(d, dict):
            return current
        remat = current
        for k, raw_val in d.items():
            if k == "recompute":
                val = _unwrap_convention_entry(raw_val)
                if isinstance(val, dict):
                    remat = str(val.get("policy") or "custom").strip().lower()
            elif k == "recompute_policy":
                val = _unwrap_convention_entry(raw_val)
                if val is not None and str(val).strip():
                    remat = str(val).strip().lower()
        return remat

    backend_remat = ""
    raw_backend_opts = clean_base.get("backend_options")
    analytic_opts = (raw_backend_opts.get("analytic_roofline") if isinstance(
        raw_backend_opts, dict) else None)
    if isinstance(analytic_opts, dict):
        for conv_key in ("modeling_conventions", "conventions"):
            backend_remat = _extract_remat_from_conv_dict(
                analytic_opts.get(conv_key), backend_remat)

    base_tcfg = dict(clean_base.get("training_config") or {})
    raw_tcfg_remat = base_tcfg.get("remat_policy")
    if backend_remat:
        raw_base_remat = backend_remat
    elif raw_tcfg_remat is not None and str(raw_tcfg_remat).strip():
        raw_base_remat = str(raw_tcfg_remat).strip().lower()
    else:
        raw_base_remat = (_extract_remat_from_conv_dict(
            norm_base.get("modeling_conventions")) or "default")
    if raw_base_remat == "save_dot_except_mlpwi":
        default_remat = "selective"
    elif raw_base_remat in _REMAT_MODE_TO_POLICY:
        default_remat = raw_base_remat
    else:
        default_remat = "default"

    base_meta = norm_base.get("_meta") or {}
    base_params = norm_base.get("parameters") or {}
    base_par_eff = _effective_base_par(base_meta, base_params)
    base_ranks = _rank_product(base_par_eff)
    base_core_divisor = max(1.0, float(base_meta.get("core_divisor") or 1.0))
    base_num_chips = float(base_ranks) / base_core_divisor
    slice_chips = max(1, int(base_meta.get("slice_chips") or 1))
    cores_per_chip = max(1, int(base_meta.get("cores_per_chip") or 1))
    dev_gran = _resolve_device_granularity(clean_base)
    has_explicit_base_par = _has_explicit_base_par(clean_base)
    single_slice_n_devices = _resolve_target_device_count(
        norm_base, clean_base)
    target_n_devices = (base_ranks if base_ranks > single_slice_n_devices else
                        single_slice_n_devices)
    truncated_from: int | None = None
    is_auto_arg = (isinstance(candidates, str)
                   and candidates.strip().lower() == "auto")
    is_auto_spec = (isinstance(spec_candidates, str)
                    and spec_candidates.strip().lower() == "auto")
    is_explicit_sweep = False

    if candidates is not None and not is_auto_arg:
        cand_list = load_candidates_arg(candidates)
        is_explicit_sweep = True
    elif (candidates is None and spec_candidates is not None
          and not is_auto_spec):
        cand_list = load_candidates_arg(spec_candidates)
        is_explicit_sweep = True
    else:
        cand_list, target_n_devices, total_untruncated = (
            _enumerate_parallelism_candidates_with_total(
                clean_base,
                max_tp=max_tp,
                allow_pp=allow_pp,
                allow_ep=allow_ep,
                allow_cp=allow_cp,
                remat_modes=remat_modes,
                max_candidates=max_candidates,
            ))
        if total_untruncated > len(cand_list):
            truncated_from = total_untruncated

    allowed_rank_counts: set[int] = {target_n_devices}
    if is_explicit_sweep:
        is_full_slice_chips = math.isclose(base_num_chips,
                                           float(slice_chips),
                                           rel_tol=1e-6,
                                           abs_tol=1e-6)
        if has_explicit_base_par and 1 < base_ranks < target_n_devices:
            allowed_rank_counts = {base_ranks}
        if (dev_gran == "auto" and cores_per_chip > 1
                and (is_full_slice_chips or not has_explicit_base_par
                     or base_ranks == 1)):
            allowed_rank_counts = {slice_chips, slice_chips * cores_per_chip}

    # Resolve base HBM capacity deterministically from norm_base so CLI and
    # Python API always report identical hbm_budget_gib regardless of whether
    # baseline_step_time_ms was pre-computed.
    base_hbm_cap_gib: float | None = None
    try:
        clean_norm = {k: v for k, v in norm_base.items() if k != "_meta"}
        resolved_base = api.resolve_input_spec(clean_norm)
        cap = float(resolved_base.symbols.get("HBM_CAPACITY_GB") or 0.0)
        if math.isfinite(cap) and cap > 0.0:
            base_hbm_cap_gib = cap
    except (ValueError, KeyError, ZeroDivisionError):
        pass

    base_ga = max(1, int(base_tcfg.get("gradient_accumulation_steps") or 1))
    # Establish baseline step time reference.
    if baseline_step_time_ms is not None:
        if (isinstance(baseline_step_time_ms, bool)
                or not isinstance(baseline_step_time_ms, (int, float))):
            raise ValueError(
                "baseline_step_time_ms must be a numeric float/int (or None),"
                f" got {type(baseline_step_time_ms).__name__}.")
        b_val = float(baseline_step_time_ms)
        baseline_step_time_ms = (b_val if (math.isfinite(b_val)
                                           and b_val > 0.0) else None)
    else:
        try:
            base_run = api.evaluate_roofline_spec(clean_base)
            base_sum = base_run.native_result.get("summary") or {}
            base_hbm = base_run.native_result.get("hbm_budget") or {}
            base_pp = max(
                1,
                int(
                    round(
                        float(
                            base_run.symbols.get("PP") or base_meta.get("pp")
                            or 1))),
            )
            b_ms = compute_ga_step_time_ms(base_sum, base_pp, base_ga)
            if math.isfinite(b_ms) and b_ms > 0.0:
                baseline_step_time_ms = b_ms
            if base_hbm_cap_gib is None:
                cap = float(base_hbm.get("hardware_capacity_gb") or 0.0)
                if math.isfinite(cap) and cap > 0.0:
                    base_hbm_cap_gib = cap
        except Exception:  # pylint: disable=broad-except
            baseline_step_time_ms = None

    if (base_hbm_cap_gib is not None and base_ranks == 1 and cores_per_chip > 1
            and slice_chips > 1 and target_n_devices == slice_chips
            and dev_gran != "core" and base_core_divisor > 1.0
            and not _has_explicit_backend_hbm_override(clean_base)):
        base_hbm_cap_gib *= base_core_divisor

    feasible_rows: list[dict[str, Any]] = []
    infeasible_rows: list[dict[str, Any]] = []
    seen_labels: set[str] = set()
    seen_configs: set[tuple[Any, ...]] = set()

    base_micro_gbs = int(
        base_params.get("B") or base_tcfg.get("global_batch_size") or 1024)
    effective_gbs = base_micro_gbs * base_ga
    base_seq = int(base_params.get("S") or base_tcfg.get("seq_len") or 4096)

    def _dedup_label(raw_label: str, idx_val: int) -> str:
        lbl = raw_label
        if lbl in seen_labels:
            suffix = idx_val
            while f"{lbl}#{suffix}" in seen_labels:
                suffix += 1
            lbl = f"{lbl}#{suffix}"
        seen_labels.add(lbl)
        return lbl

    for idx, cand in enumerate(cand_list):
        par_vals_pre = _resolve_candidate_par_vals(base_par_eff, cand)
        remat_pre = _extract_remat_mode(cand, default_remat)
        cand_ranks_pre = _rank_product(par_vals_pre)

        if cand_ranks_pre not in allowed_rank_counts:
            raw_lbl = cand.get("label") or format_candidate_label(
                par_vals_pre,
                remat_pre,
                microbatch_size=cand.get("microbatch_size"),
                gradient_accumulation_steps=(
                    cand.get("gradient_accumulation_steps") if
                    (cand.get("gradient_accumulation_steps")
                     or 1) > 1 else None),
            )
            label = _dedup_label(raw_lbl, idx)
            if len(allowed_rank_counts) == 1:
                expected_ranks = next(iter(allowed_rank_counts))
                mismatch_msg = (
                    f"MESH_MISMATCH: mesh product {cand_ranks_pre} !="
                    f" target device count {expected_ranks}")
            else:
                mismatch_msg = (
                    f"MESH_MISMATCH: mesh product {cand_ranks_pre} not in"
                    f" allowed device counts {sorted(allowed_rank_counts)}")
            infeasible_rows.append(
                _make_infeasible_error_row(
                    label,
                    par_vals_pre,
                    remat_pre,
                    mismatch_msg,
                ))
            continue

        if is_explicit_sweep:
            has_batch_override = (cand.get("microbatch_size") is not None
                                  or cand.get("gradient_accumulation_steps")
                                  is not None)
            arch_err = _validate_mesh_against_architecture(
                par_vals_pre,
                norm_base,
                dev_gran=dev_gran,
                effective_batch_size=(effective_gbs if has_batch_override else
                                      base_micro_gbs),
                base_pp=base_par_eff["pp"],
            )
            if arch_err is not None:
                raw_lbl = cand.get("label") or format_candidate_label(
                    par_vals_pre,
                    remat_pre,
                    microbatch_size=cand.get("microbatch_size"),
                    gradient_accumulation_steps=(
                        cand.get("gradient_accumulation_steps") if
                        (cand.get("gradient_accumulation_steps")
                         or 1) > 1 else None),
                )
                label = _dedup_label(raw_lbl, idx)
                infeasible_rows.append(
                    _make_infeasible_error_row(
                        label,
                        par_vals_pre,
                        remat_pre,
                        arch_err,
                    ))
                continue

        cand_spec, par_vals, remat_mode, ga_steps, mbs_out = (
            _build_candidate_spec(clean_base,
                                  cand,
                                  default_remat,
                                  base_meta=base_meta,
                                  base_params=base_params))
        preserve_cross_cores = bool((cand_spec.get("parallelism")
                                     or {}).get("fsdp_cross_cores", False))
        effective_micro_global = effective_gbs // max(1, ga_steps)
        config_key = (
            par_vals["dp"],
            par_vals["fsdp"],
            par_vals["tp"],
            par_vals["pp"],
            par_vals["ep"],
            par_vals["cp"],
            _canonical_remat_key(remat_mode),
            preserve_cross_cores,
            effective_micro_global,
            ga_steps,
        )
        if config_key in seen_configs:
            continue
        seen_configs.add(config_key)

        raw_lbl = cand.get("label") or format_candidate_label(
            par_vals,
            remat_mode,
            microbatch_size=mbs_out,
            gradient_accumulation_steps=(ga_steps if ga_steps > 1 else None),
        )
        label = _dedup_label(raw_lbl, idx)

        try:
            run_res = api.evaluate_roofline_spec(cand_spec)
        except Exception as exc:  # pylint: disable=broad-except
            infeasible_rows.append(
                _make_infeasible_error_row(
                    label,
                    par_vals,
                    remat_mode,
                    f"EVAL_ERROR: {exc}",
                ))
            continue

        summary = run_res.native_result.get("summary") or {}
        hbm = run_res.native_result.get("hbm_budget") or {}
        meta = run_res.engine_spec.get("_meta") or {}

        raw_step = summary.get("total_step_time_ms")
        raw_hbm_tot = hbm.get("total_required_gb")
        raw_hbm_cap = hbm.get("hardware_capacity_gb")
        if (raw_step is None or not math.isfinite(float(raw_step))
                or float(raw_step) <= 0.0):
            infeasible_rows.append(
                _make_infeasible_error_row(
                    label,
                    par_vals,
                    remat_mode,
                    f"EVAL_ERROR: invalid total_step_time_ms={raw_step!r}",
                ))
            continue
        if (raw_hbm_cap is None or raw_hbm_tot is None
                or not math.isfinite(float(raw_hbm_cap))
                or float(raw_hbm_cap) <= 0.0
                or not math.isfinite(float(raw_hbm_tot))
                or float(raw_hbm_tot) < 0.0):
            infeasible_rows.append(
                _make_infeasible_error_row(
                    label,
                    par_vals,
                    remat_mode,
                    "EVAL_ERROR: missing or invalid hbm_budget",
                ))
            continue

        pp_deg = max(1, int(par_vals.get("pp") or 1))
        dp_comm_ms = float(summary.get("total_dp_comm_time_ms") or 0.0)
        opt_step_ms = float(summary.get("optimizer_step_time_ms") or 0.0)
        pp_info = summary.get("pp_stages")
        step_time_ms = compute_ga_step_time_ms(summary, pp_deg, ga_steps)
        raw_comm_ms = float(summary.get("total_comm_time_ms") or 0.0)
        if (pp_deg > 1 and isinstance(pp_info, dict)
                and pp_info.get("pipeline_non_dp_comm_ms") is not None):
            pipe_non_dp_ms = float(pp_info["pipeline_non_dp_comm_ms"])
            bn_non_dp_ms = float(
                pp_info.get("bottleneck_stage_non_dp_comm_ms") or 0.0)
            pipe_dp_ms = float(
                pp_info.get("pipeline_dp_comm_ms") or dp_comm_ms)
            comm_time_ms = (pipe_non_dp_ms +
                            float(ga_steps - 1) * bn_non_dp_ms + pipe_dp_ms)
        else:
            non_dp_comm_ms = max(0.0, raw_comm_ms - dp_comm_ms)
            comm_time_ms = non_dp_comm_ms * float(ga_steps) + dp_comm_ms
        comm_overhead_pct = round(
            min(100.0, max(0.0, (comm_time_ms / step_time_ms *
                                 100.0))) if step_time_ms > 0.0 else 0.0,
            2,
        )
        if ga_steps > 1:
            ga_compute_ms = (
                float(summary.get("total_compute_time_ms") or 0.0) *
                float(ga_steps))
            raw_mem_ms = float(summary.get("total_memory_time_ms") or 0.0)
            ga_memory_ms = (
                max(0.0, raw_mem_ms - opt_step_ms) * float(ga_steps) +
                opt_step_ms)
            ga_stage_comm_ms = (
                max(0.0, raw_comm_ms - dp_comm_ms) * float(ga_steps) +
                dp_comm_ms)
            if (ga_compute_ms >= ga_memory_ms
                    and ga_compute_ms >= ga_stage_comm_ms):
                bound_by = "Compute"
            elif ga_memory_ms >= ga_stage_comm_ms:
                bound_by = "HBM Memory"
            else:
                bound_by = "Communication"
        else:
            bound_by = str(summary.get("overall_bottleneck") or "Compute")

        hbm_total_gib = float(raw_hbm_tot)
        hbm_cap_gib = float(raw_hbm_cap)
        if base_hbm_cap_gib is None and hbm_cap_gib > 0.0:
            base_hbm_cap_gib = hbm_cap_gib
        hbm_budget_gib = hbm_cap_gib * float(hbm_margin)
        hbm_headroom_gib = hbm_budget_gib - hbm_total_gib
        is_feasible = hbm_total_gib <= hbm_budget_gib

        # Compute tokens_per_s_per_chip across the candidate's physical chips.
        core_divisor = float(meta.get("core_divisor") or 1.0)
        total_ranks = _rank_product(par_vals)
        num_chips = float(total_ranks) / max(1.0, core_divisor)
        eff_tokens = float(effective_gbs * base_seq)
        tokens_per_s_per_chip = ((eff_tokens / (step_time_ms / 1000.0)) /
                                 num_chips if step_time_ms > 0.0 else 0.0)

        like_for_like_chips = math.isclose(num_chips,
                                           base_num_chips,
                                           rel_tol=1e-6,
                                           abs_tol=1e-6)
        speedup = (round(baseline_step_time_ms / step_time_ms, 4) if
                   (like_for_like_chips and baseline_step_time_ms is not None
                    and math.isfinite(baseline_step_time_ms)
                    and baseline_step_time_ms > 0.0 and step_time_ms > 0.0)
                   else None)

        entry: dict[str, Any] = {
            "label": label,
            "parallelism": par_vals,
            "remat_mode": remat_mode,
            "step_time_ms": round(step_time_ms, 6),
            "tokens_per_s_per_chip": round(tokens_per_s_per_chip, 2),
            "hbm_total_gib": round(hbm_total_gib, 4),
            "hbm_headroom_gib": round(hbm_headroom_gib, 4),
            "bound_by": bound_by,
            "comm_overhead_pct": comm_overhead_pct,
            "speedup_vs_baseline": speedup,
            "feasible": is_feasible,
        }
        if mbs_out is not None:
            entry["microbatch_size"] = mbs_out
        if ga_steps > 1:
            entry["gradient_accumulation_steps"] = ga_steps
        if (base_hbm_cap_gib is not None and not math.isclose(
                hbm_cap_gib, base_hbm_cap_gib, rel_tol=1e-6, abs_tol=1e-6)):
            entry["hbm_budget_gib"] = round(hbm_budget_gib, 4)

        if is_feasible:
            feasible_rows.append(entry)
        else:
            entry["hbm_deficit_gib"] = max(
                1e-4, round(hbm_total_gib - hbm_budget_gib, 4))
            entry["rejection_reason"] = "HBM_OOM"
            infeasible_rows.append(entry)

    feasible_rows.sort(
        key=lambda c: (c["step_time_ms"], -c["hbm_headroom_gib"], c["label"]))
    infeasible_rows.sort(key=lambda c: (c["hbm_deficit_gib"] if c.get(
        "hbm_deficit_gib") is not None else float("inf"), c["label"]))

    top_feasible = feasible_rows[:top_k]
    best = top_feasible[0] if top_feasible else None
    overall_budget_gib = round((base_hbm_cap_gib or 0.0) * float(hbm_margin),
                               4)

    result: dict[str, Any] = {
        "hbm_margin": round(float(hbm_margin), 4),
        "hbm_budget_gib": overall_budget_gib,
        "num_evaluated": len(feasible_rows) + len(infeasible_rows),
        "num_feasible": len(feasible_rows),
        "num_infeasible": len(infeasible_rows),
        "best": best,
        "ranked_candidates": top_feasible,
        "rejected_infeasible": infeasible_rows,
    }
    if truncated_from is not None:
        result["truncated_from"] = truncated_from
    return result

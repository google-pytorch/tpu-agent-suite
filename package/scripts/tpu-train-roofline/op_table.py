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
"""Structured per-layer, per-kind, per-operator table adapter for DuckDB joins."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

import api
import presets
from core.registry import invoke_component
from core.resolver import resolve_input_spec
from core.types import (ComponentContext, ComponentOutput, OpDescriptor,
                        dtype_to_bytes, op_compute_split_ns,
                        resolve_dominant_compute_unit)

_MIB = float(2**20)
_EXCLUDED_LAYER_COMPONENTS = frozenset({
    "embedding/token_embedding",
    "token_embedding",
    "head/lm_head",
    "lm_head",
    "head/optimizer_step",
})


def _classify_cell_regime(
    cell: dict[str, Any],
    fallback_regime: str = "decode",
) -> str:
    """Classifies a microbenchmark cell into ``'prefill'`` or ``'decode'``."""
    explicit = str(cell.get("regime") or "").strip().lower()
    if explicit in ("prefill", "decode"):
        return explicit
    name = str(cell.get("name") or "").strip().lower()
    if "prefill" in name:
        return "prefill"
    if "decode" in name:
        return "decode"
    tokens = int(cell.get("tokens") or 0)
    batch = int(cell.get("batch") or 1)
    kv_len = int(cell.get("kv_len") or 0)
    if tokens > batch:
        return "prefill"
    if tokens == batch and kv_len > tokens:
        return "decode"
    return fallback_regime if fallback_regime in ("prefill",
                                                  "decode") else "decode"


def _chunks_of_cell(
    regime: str,
    tokens: int,
    kv_len: int,
    batch: int,
    mnbt: int,
) -> list[dict[str, int]]:
    """Splits a prefill cell into chunk passes when ``0 < mnbt < tokens``."""
    b = max(1, int(batch))
    tot_tok = max(1, int(tokens))
    per_req_tok = max(1, int(round(tot_tok / b)))
    if regime != "prefill" or mnbt <= 0 or mnbt >= tot_tok:
        return [{
            "tokens":
            tot_tok,
            "kv_prefix":
            max(0,
                int(kv_len) - per_req_tok) if regime == "prefill" else 0,
            "context_len":
            max(int(kv_len), per_req_tok) if regime == "prefill" else max(
                0, int(kv_len)),
            "batch":
            b,
        }]
    n_passes = math.ceil(tot_tok / mnbt)
    base_prefix = max(0, int(kv_len) - per_req_tok)
    prefix_cursor = base_prefix
    out: list[dict[str, int]] = []
    for idx in range(n_passes):
        tok = min(mnbt, tot_tok - idx * mnbt)
        chunk_per_req = max(1, int(round(tok / b)))
        kv_pref = prefix_cursor
        ctx_len = kv_pref + chunk_per_req
        prefix_cursor = ctx_len
        out.append({
            "tokens": int(tok),
            "kv_prefix": int(kv_pref),
            "context_len": int(ctx_len),
            "batch": b,
        })
    return out


def _bound_by(
    mem_ms: float,
    comp_ms: float,
    ici_ms: float,
    unit: str,
    *,
    mxu_ms: float | None = None,
    vpu_ms: float | None = None,
) -> str:
    """Maps operator timings to canonical ``bound_by`` enum."""
    if unit == "collective" or (ici_ms > 0.0
                                and ici_ms > max(mem_ms, comp_ms)):
        return "collective"
    if mem_ms >= comp_ms:
        return "HBM"
    if mxu_ms is not None and vpu_ms is not None and (mxu_ms > 0.0
                                                      or vpu_ms > 0.0):
        return "VPU" if vpu_ms > mxu_ms else "MXU"
    if unit == "vpu":
        return "VPU"
    return "MXU"


def _reconcile_pass_shape(
    shapes: Sequence[dict[str, Any] | None], ) -> dict[str, Any] | None:
    """Reconciles shapes across chunk passes, adding ``by_pass`` when dims vary."""
    if not shapes or shapes[0] is None:
        return None
    base_s = copy.deepcopy(shapes[0])
    all_shapes = [s for s in shapes if s is not None]
    if len(all_shapes) > 1:
        varying_keys = [
            sk for sk in base_s if len({repr(s.get(sk))
                                        for s in all_shapes}) > 1
        ]
        if varying_keys:
            base_s["by_pass"] = [{
                sk: s[sk]
                for sk in varying_keys
            } for s in all_shapes]
    return base_s


def _format_null_shape_comment(
    comment: str,
    *,
    shape: dict[str, Any] | None,
    role: str,
    unit: str,
) -> str:
    """Appends canonical null-shape rationale for ``op``/``sub`` rows when ``shape is None``."""
    if shape is None and role in ("op", "sub") and "shape" not in comment:
        why = ("collective: its payload is in the ici_* fields"
               if unit == "collective" else "not built by gemm()/vpu()")
        return "; ".join(x for x in (comment, f"shape null: {why}") if x)
    return comment


def _build_op_row(
    *,
    cell_name: str,
    kind_key: str,
    count_per_step: int,
    role: str,
    operator: str,
    op_id: str,
    parent: str | None,
    unit: str,
    floor_ms: float,
    layer_total_ms: float,
    mem_ms: float,
    comp_ms: float,
    ici_ms: float,
    lat_ms: float,
    bw_ms: float,
    bound_by: str,
    act_mib: float,
    weight_mib: float,
    kv_mib: float,
    n_passes: int,
    shape: dict[str, Any] | None,
    comment: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Constructs a canonical ``op_table`` row dictionary."""
    row: dict[str, Any] = {
        "regime":
        cell_name,
        "layer_kind":
        kind_key,
        "count_per_step":
        count_per_step,
        "role":
        role,
        "operator":
        operator,
        "op_id":
        op_id,
        "parent":
        parent,
        "unit":
        unit,
        "floor_ms":
        floor_ms,
        "floor_ms_per_pass":
        floor_ms / float(n_passes),
        "layer_total_ms":
        layer_total_ms,
        "memory_ms":
        mem_ms,
        "compute_ms":
        comp_ms,
        "ici_ms":
        ici_ms,
        "ici_latency_ms":
        lat_ms,
        "ici_bw_ms":
        bw_ms,
        "bound_by":
        bound_by,
        "act_mib":
        act_mib,
        "weight_mib":
        weight_mib,
        "kv_mib":
        kv_mib,
        "passes":
        n_passes,
        "shape":
        shape,
        "comment":
        _format_null_shape_comment(comment, shape=shape, role=role, unit=unit),
    }
    if extra:
        row.update(extra)
    return row


def _resolve_cell_defs(
    spec_dict: dict[str, Any],
    cells: Sequence[dict[str, Any]] | None,
    fallback_regime: str,
    pre_evaluated: tuple[dict[str, Any], list[tuple[ComponentOutput,
                                                    ComponentContext]],
                         dict[str, float | int]] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], int, float, list[dict[
        str, Any]], bool]:
    """Resolves normalized layer schedule and cell definitions shared by op_table & fusion."""
    norm0 = (pre_evaluated[0] if pre_evaluated is not None else
             presets.normalize_to_engine_spec(spec_dict))
    params0 = norm0["parameters"]
    mo0 = dict(spec_dict.get("model_overrides") or {})
    layer_types = presets.resolve_layer_types_schedule(params0, mo0)
    total_layers = sum(int(v["count"]) for v in layer_types.values())
    pp_deg = max(1, int(round(float(params0.get("PP", 1)))))
    stage_factor = 1.0 / float(pp_deg)

    if cells is not None:
        cell_defs: list[dict[str, Any]] = []
        for c in cells:
            c_reg = _classify_cell_regime(c, fallback_regime=fallback_regime)
            cell_defs.append({
                "name": str(c["name"]),
                "regime": c_reg,
                "tokens": int(c["tokens"]),
                "kv_len": int(c["kv_len"]),
                "batch": int(c["batch"]),
                "mnbt": int(c.get("mnbt") or 0),
            })
        can_reuse_pre = False
    else:
        srv_s = dict(spec_dict.get("serving_config") or {})
        eff_adp = max(1, int(params0.get("Attn_DP", 1)))
        b_eng = max(1, int(round(float(params0.get("B", 1)) / float(eff_adp))))
        s_q_val = int(params0.get("S_q", 1))
        s_tot_val = int(params0.get("S", 4096))
        mnbt_val = int(
            srv_s.get("max_num_batched_tokens") or srv_s.get("mnbt") or 0)
        cell_defs = [{
            "name": fallback_regime,
            "regime": fallback_regime,
            "tokens": b_eng * s_q_val,
            "kv_len": s_tot_val,
            "batch": b_eng,
            "mnbt": mnbt_val,
        }]
        can_reuse_pre = pre_evaluated is not None

    return norm0, layer_types, total_layers, stage_factor, cell_defs, can_reuse_pre


def _collect_pass_ops(
    comp_outputs: Sequence[tuple[ComponentOutput, ComponentContext]],
    layer_types: Mapping[str, dict[str, Any]],
    *,
    deepcopy_ops: bool = False,
) -> tuple[dict[str, list[OpDescriptor]], list[OpDescriptor]]:
    """Splits one pass's component OpDescriptors into per-layer-kind and per-step lists."""
    per_kind: dict[str, list[OpDescriptor]] = {}
    for kind_key in layer_types:
        kind_ops: list[OpDescriptor] = []
        for comp_out, _ in comp_outputs:
            if comp_out.layer_count <= 0:
                continue
            if not _component_applies_to_kind(comp_out.component_id, kind_key):
                continue
            if deepcopy_ops:
                kind_ops.extend(
                    copy.deepcopy(o) for o in comp_out.op_descriptors
                    if not o.is_per_step)
            else:
                kind_ops.extend(o for o in comp_out.op_descriptors
                                if not o.is_per_step)
        per_kind[kind_key] = kind_ops

    step_ops: list[OpDescriptor] = []
    for comp_out, _ in comp_outputs:
        if (comp_out.layer_count <= 0
                or comp_out.component_id in _EXCLUDED_LAYER_COMPONENTS):
            continue
        if deepcopy_ops:
            step_ops.extend(
                copy.deepcopy(o) for o in comp_out.op_descriptors
                if o.is_per_step)
        else:
            step_ops.extend(o for o in comp_out.op_descriptors
                            if o.is_per_step)
    return per_kind, step_ops


def _component_applies_to_kind(comp_id: str, kind_key: str) -> bool:
    """Returns True if ``comp_id`` executes inside transformer layers of ``kind_key``."""
    parts = set(kind_key.split("_"))
    if comp_id in (
            "embedding/token_embedding",
            "token_embedding",
            "head/lm_head",
            "lm_head",
            "head/optimizer_step",
    ):
        return False
    if comp_id == "attention/dsa_indexer":
        return "idx" in parts
    if comp_id == "ffn/dense_ffn":
        return "dense" in parts
    if comp_id in ("ffn/moe", "ffn/latent_moe"):
        return "moe" in parts
    if "swa" in parts or "global" in parts:
        if comp_id == "attention/swa":
            return "swa" in parts
        if comp_id == "attention/gqa":
            return "global" in parts
    if "gdn" in parts or "gqa" in parts:
        if comp_id in ("attention/gdn", "attention/kda"):
            return "gdn" in parts
        if comp_id == "attention/gqa":
            return "gqa" in parts
    return True


def _apply_fusion_mode_to_spec(
    spec_dict: dict[str, Any],
    fusion_mode: str,
) -> dict[str, Any]:
    """Adjusts spec conventions for ``'unfused'`` (F1) vs ``'megakernel'`` (F2)."""
    s = copy.deepcopy(spec_dict)
    srv = dict(s.get("serving_config") or {})
    if fusion_mode == "unfused":
        srv.setdefault("activation_hbm_granularity", "per_gemm_launch")
        srv.setdefault("fuse_swiglu_vmem", False)
        srv.setdefault("vmem_fused_moe_roofline", False)
    elif fusion_mode == "megakernel":
        srv["activation_hbm_granularity"] = "module_io"
        srv["fuse_swiglu_vmem"] = True
        srv["vmem_fused_moe_roofline"] = True
    s["serving_config"] = srv
    return s


def _boundary_act_bytes(op: OpDescriptor, *, keep_input: bool) -> float:
    """Computes single-sided boundary activation bytes from first principles."""
    if op.vmem_fusible or op.act_bytes <= 0.0:
        return 0.0
    shape = op.shape
    if isinstance(shape,
                  dict) and "m" in shape and "k" in shape and "n" in shape:
        b_dt = dtype_to_bytes(str(shape.get("dtype") or "bf16"))
        batch = float(shape.get("batch", 1.0))
        m_dim = float(shape["m"])
        side_dim = float(shape["k"] if keep_input else shape["n"])
        return min(op.act_bytes, batch * m_dim * side_dim * b_dt)
    return op.act_bytes


def _apply_megakernel_op_fusion(
    ops: list[OpDescriptor],
    bw_hbm_gbs: float,
    vmem_cap_bytes: float,
) -> list[OpDescriptor]:
    """Applies first-principles intra-layer VMEM fusion across non-collective boundaries (F2).

    Consistent with ``core/megakernel.py``, transient intermediate activations stay in
    VMEM while unavoidable weight, KV-cache, and barrier-boundary bytes hit HBM.
    ``role='sub'`` children are updated consistently with their ``role='fused'`` parent.
    """
    # Group top-level ops (op / collective / fused+children) to evaluate barrier adjacency.
    groups: list[list[OpDescriptor]] = []
    for op in ops:
        if op.role == "sub" and groups and groups[-1][0].role == "fused":
            groups[-1].append(copy.deepcopy(op))
        else:
            groups.append([copy.deepcopy(op)])

    fused_list: list[OpDescriptor] = []
    for g_idx, grp in enumerate(groups):
        head = grp[0]
        if head.unit == "collective":
            fused_list.extend(grp)
            continue
        prev_is_barrier = g_idx == 0 or groups[g_idx -
                                               1][0].unit == "collective"
        next_is_barrier = (g_idx == len(groups) - 1
                           or groups[g_idx + 1][0].unit == "collective")
        fits_vmem = (head.act_bytes
                     <= vmem_cap_bytes) if vmem_cap_bytes > 0 else True
        if fits_vmem and not (prev_is_barrier and next_is_barrier):
            if head.role == "fused" and len(grp) > 1:
                children = grp[1:]
                for c_idx, child in enumerate(children):
                    if not prev_is_barrier and not next_is_barrier:
                        child.act_bytes = 0.0
                    elif prev_is_barrier and c_idx == 0:
                        child.act_bytes = _boundary_act_bytes(child,
                                                              keep_input=True)
                    elif next_is_barrier and c_idx == len(children) - 1:
                        child.act_bytes = _boundary_act_bytes(child,
                                                              keep_input=False)
                    else:
                        child.act_bytes = 0.0
                    c_mem = (child.act_bytes + child.weight_read_bytes +
                             child.kv_read_bytes)
                    child.memory_time_ns = (c_mem / bw_hbm_gbs
                                            if bw_hbm_gbs > 0 else 0.0)
                head.act_bytes = max((c.act_bytes for c in children),
                                     default=0.0)
                head.memory_time_ns = sum(c.memory_time_ns for c in children)
            else:
                if not prev_is_barrier and not next_is_barrier:
                    head.act_bytes = 0.0
                elif prev_is_barrier:
                    head.act_bytes = _boundary_act_bytes(head, keep_input=True)
                else:
                    head.act_bytes = _boundary_act_bytes(head,
                                                         keep_input=False)
                mem_bytes = (head.act_bytes + head.weight_read_bytes +
                             head.kv_read_bytes)
                head.memory_time_ns = (mem_bytes /
                                       bw_hbm_gbs if bw_hbm_gbs > 0 else 0.0)
        fused_list.extend(grp)
    return fused_list


def evaluate_pass_components(
    spec_dict: dict[str, Any],
) -> tuple[dict[str, Any], list[tuple[ComponentOutput, ComponentContext]],
           dict[str, float | int]]:
    """Normalizes ``spec_dict`` and evaluates all component outputs and symbols for one pass."""
    engine_input = presets.normalize_to_engine_spec(spec_dict)
    clean_input = {k: v for k, v in engine_input.items() if k != "_meta"}
    workload = resolve_input_spec(clean_input)
    outputs: list[tuple[ComponentOutput, ComponentContext]] = []
    for cspec, ctx in workload.component_contexts:
        comp_id = str(cspec["component"])
        out = invoke_component(comp_id, ctx)
        outputs.append((out, ctx))
    return engine_input, outputs, dict(workload.symbols)


def _prepare_cell_pass_spec(
    base_spec: dict[str, Any],
    regime: str,
    pass_cfg: dict[str, int],
    fusion_mode: str,
    *,
    cell_batch_is_per_engine: bool,
) -> dict[str, Any]:
    """Builds a single-pass RooflineCallSpec for ``pass_cfg`` without double-dividing DP."""
    s = _apply_fusion_mode_to_spec(base_spec, fusion_mode)
    s["regime"] = regime
    probe = presets.normalize_to_engine_spec(s)
    eff_attn_dp = max(1, int(probe["parameters"].get("Attn_DP", 1)))

    srv = dict(s.get("serving_config") or {})
    b_val = int(pass_cfg["batch"])
    srv["batch_size"] = b_val * eff_attn_dp if cell_batch_is_per_engine else b_val

    if regime == "decode":
        per_req_tok = max(1, int(round(pass_cfg["tokens"] / max(1, b_val))))
        srv["active_tokens"] = per_req_tok
        srv["context_len"] = int(pass_cfg["context_len"])
        srv.pop("kv_prefix", None)
    else:
        per_req_tok = max(1, int(round(pass_cfg["tokens"] / max(1, b_val))))
        srv["active_tokens"] = per_req_tok
        srv["prompt_len"] = per_req_tok
        srv["kv_prefix"] = int(pass_cfg["kv_prefix"])
        srv["context_len"] = int(pass_cfg["context_len"])
    s["serving_config"] = srv
    return s


def _collect_children_after(
    plist: Sequence[OpDescriptor],
    idx: int,
) -> list[OpDescriptor]:
    """Collects contiguous ``role='sub'`` children immediately following ``plist[idx]``."""
    children: list[OpDescriptor] = []
    for sub in plist[idx + 1:]:
        if sub.role != "sub":
            break
        children.append(sub)
    return children


def _emit_aggregated_rows(
    all_rows: list[dict[str, Any]],
    *,
    cell_name: str,
    kind_key: str,
    kind_count: int,
    stage_factor: float,
    n_passes: int,
    pass_lists: list[list[OpDescriptor]],
) -> None:
    """Aggregates per-pass ``OpDescriptor`` lists into canonical ``op_table`` rows."""
    if not pass_lists or not pass_lists[0]:
        return
    first_pass = pass_lists[0]
    for op_idx, base_op in enumerate(first_pass):
        across_passes = [
            plist[op_idx] for plist in pass_lists if op_idx < len(plist)
        ]
        mem_ms = sum(o.memory_time_ns / 1e6 for o in across_passes)
        comp_ms = sum(o.compute_time_ns / 1e6 for o in across_passes)
        lat_ms = sum(o.ici_latency_ns / 1e6 for o in across_passes)
        bw_ms = sum(o.ici_bw_ns / 1e6 for o in across_passes)
        ici_ms = lat_ms + bw_ms
        floor_ms = sum(
            max(o.memory_time_ns, o.compute_time_ns) / 1e6 +
            (o.ici_latency_ns + o.ici_bw_ns) / 1e6 for o in across_passes)
        layer_total_ms = floor_ms * float(kind_count) * stage_factor

        mxu_ms = 0.0
        vpu_ms = 0.0
        for plist in pass_lists:
            if op_idx >= len(plist):
                continue
            p_op = plist[op_idx]
            children = (_collect_children_after(plist, op_idx)
                        if p_op.role == "fused" else ())
            p_mxu_ns, p_vpu_ns = op_compute_split_ns(p_op, children)
            mxu_ms += p_mxu_ns / 1e6
            vpu_ms += p_vpu_ns / 1e6
        unit_out = resolve_dominant_compute_unit(mxu_ms, vpu_ms, base_op.unit)

        # Peak activation & KV MiB across chunk passes (never summed across passes)
        act_mib = max((o.act_bytes for o in across_passes), default=0.0) / _MIB
        weight_mib = base_op.weight_resident_bytes / _MIB
        kv_mib = max(
            (o.kv_resident_bytes for o in across_passes), default=0.0) / _MIB

        shape_out = _reconcile_pass_shape([o.shape for o in across_passes])
        bound = _bound_by(mem_ms,
                          comp_ms,
                          ici_ms,
                          unit_out,
                          mxu_ms=mxu_ms,
                          vpu_ms=vpu_ms)
        all_rows.append(
            _build_op_row(
                cell_name=cell_name,
                kind_key=kind_key,
                count_per_step=kind_count,
                role=base_op.role,
                operator=base_op.operator,
                op_id=base_op.op_id,
                parent=base_op.parent if base_op.role == "sub" else None,
                unit=unit_out,
                floor_ms=floor_ms,
                layer_total_ms=layer_total_ms,
                mem_ms=mem_ms,
                comp_ms=comp_ms,
                ici_ms=ici_ms,
                lat_ms=lat_ms,
                bw_ms=bw_ms,
                bound_by=bound,
                act_mib=act_mib,
                weight_mib=weight_mib,
                kv_mib=kv_mib,
                n_passes=n_passes,
                shape=shape_out,
                comment=base_op.comment,
            ))


def _build_rows_for_mode(
    spec_dict: dict[str, Any],
    cell_defs: list[dict[str, Any]],
    fusion_mode: str,
    *,
    cell_batch_is_per_engine: bool,
    pre_evaluated: tuple[dict[str, Any], list[tuple[ComponentOutput,
                                                    ComponentContext]],
                         dict[str, float | int]] | None = None,
) -> tuple[int, dict[str, dict[str, Any]], dict[str, dict[str, Any]],
           list[dict[str, Any]]]:
    """Generates ``(layers, layer_types, regimes, rows)`` for a single fusion mode."""
    norm0 = (pre_evaluated[0] if pre_evaluated is not None else
             presets.normalize_to_engine_spec(spec_dict))
    params0 = norm0["parameters"]
    mo0 = dict(spec_dict.get("model_overrides") or {})
    layer_types = presets.resolve_layer_types_schedule(params0, mo0)
    total_layers = sum(int(v["count"]) for v in layer_types.values())
    pp_deg = max(1, int(round(float(params0.get("PP", 1)))))
    stage_factor = 1.0 / float(pp_deg)

    regimes_out: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []

    for cell in cell_defs:
        cell_name = str(cell["name"])
        c_regime = str(cell["regime"])
        c_tokens = int(cell["tokens"])
        c_kv_len = int(cell["kv_len"])
        c_batch = int(cell["batch"])
        c_mnbt = int(cell.get("mnbt") or 0)

        passes_list = _chunks_of_cell(c_regime, c_tokens, c_kv_len, c_batch,
                                      c_mnbt)
        n_passes = len(passes_list)
        regimes_out[cell_name] = {
            "regime": c_regime,
            "tokens": c_tokens,
            "kv_len": c_kv_len,
            "batch": c_batch,
            "mnbt": c_mnbt,
            "passes": n_passes,
        }

        # Evaluate each pass and collect per-kind and per-step op lists
        per_kind_pass_ops: dict[str, list[list[OpDescriptor]]] = {
            k: []
            for k in layer_types
        }
        per_step_pass_ops: list[list[OpDescriptor]] = []
        can_reuse_pre = (pre_evaluated is not None and len(cell_defs) == 1
                         and n_passes == 1 and fusion_mode == "unfused")
        for p_cfg in passes_list:
            if can_reuse_pre and pre_evaluated is not None:
                _, comp_outputs, symbols = pre_evaluated
            else:
                pass_spec = _prepare_cell_pass_spec(
                    spec_dict,
                    c_regime,
                    p_cfg,
                    fusion_mode,
                    cell_batch_is_per_engine=cell_batch_is_per_engine,
                )
                _, comp_outputs, symbols = evaluate_pass_components(pass_spec)
            bw_hbm = float(symbols["BW_HBM"])
            vmem_cap = float(symbols["VMEM_CAPACITY_MB"]) * _MIB
            pass_kind_ops, step_ops = _collect_pass_ops(comp_outputs,
                                                        layer_types,
                                                        deepcopy_ops=True)
            for kind_key, kind_ops in pass_kind_ops.items():
                if fusion_mode == "megakernel":
                    kind_ops = _apply_megakernel_op_fusion(
                        kind_ops, bw_hbm, vmem_cap)
                per_kind_pass_ops[kind_key].append(kind_ops)

            if step_ops:
                if fusion_mode == "megakernel":
                    step_ops = _apply_megakernel_op_fusion(
                        step_ops, bw_hbm, vmem_cap)
                per_step_pass_ops.append(step_ops)

        # Aggregate across passes per layer_kind while preserving operator order
        for kind_key, kind_info in layer_types.items():
            _emit_aggregated_rows(
                all_rows,
                cell_name=cell_name,
                kind_key=kind_key,
                kind_count=int(kind_info["count"]),
                stage_factor=stage_factor,
                n_passes=n_passes,
                pass_lists=per_kind_pass_ops[kind_key],
            )
        if per_step_pass_ops:
            _emit_aggregated_rows(
                all_rows,
                cell_name=cell_name,
                kind_key="per_step",
                kind_count=1,
                stage_factor=stage_factor,
                n_passes=n_passes,
                pass_lists=per_step_pass_ops,
            )

    return total_layers, layer_types, regimes_out, all_rows


def filter_rows_for_result(
    rows: Sequence[dict[str, Any]],
    requested_operators: Sequence[str],
) -> list[dict[str, Any]]:
    """Aggregates ``layer_total_ms`` across layer kinds per ``(operator, cell)`` for ``roofline-result.json``."""
    req_norm = [r.strip() for r in requested_operators if r.strip()]
    if not req_norm:
        return []
    out_summary: list[dict[str, Any]] = []
    cells_in_order = list(dict.fromkeys(str(r["regime"]) for r in rows))

    for req_op in req_norm:
        req_low = req_op.lower()
        for cell_name in cells_in_order:
            matched = [
                r for r in rows
                if r["regime"] == cell_name and (str(r["operator"]).lower(
                ) == req_low or req_low in str(r["operator"]).lower())
            ]
            if not matched:
                continue
            # Prefer exact case-insensitive match if available
            exact = [
                r for r in matched if str(r["operator"]).lower() == req_low
            ]
            chosen = exact if exact else matched
            canonical_op = str(chosen[0]["operator"])
            chosen = [r for r in chosen if r["operator"] == canonical_op]
            total_ms = sum(float(r["layer_total_ms"]) for r in chosen)
            by_bound: dict[str, float] = {}
            for r in chosen:
                b = str(r["bound_by"])
                by_bound[b] = by_bound.get(b, 0.0) + float(r["layer_total_ms"])
            dom_bound = max(by_bound, key=lambda k: by_bound[k])
            out_summary.append({
                "operator": req_op if exact else canonical_op,
                "cell": cell_name,
                "layer_total_ms": round(total_ms, 6),
                "bound_by": dom_bound,
            })
    return out_summary


def build_op_table(
    spec_dict: dict[str, Any],
    *,
    cells: Sequence[dict[str, Any]] | None = None,
    fusion_mode: str | None = None,
    rows_filter: Sequence[str] | None = None,
    pre_evaluated: tuple[dict[str, Any], list[tuple[ComponentOutput,
                                                    ComponentContext]],
                         dict[str, float | int]] | None = None,
    fusion_groups: Sequence[dict[str, Any]] | None = None,
    fusion_policy: dict[str, Any] | Any = None,
    op_graph: Any = None,
) -> dict[str, Any]:
    """Builds the structured ``{provenance, layers, layer_types, regimes, rows}`` table."""
    from core.fusion import (FusionPolicy, FusionValidationError,
                             build_op_graph, evaluate_fusion_groups,
                             maximal_non_barrier_groups)

    eff_fg = (fusion_groups
              if fusion_groups is not None else spec_dict.get("fusion_groups"))
    eff_fp = (fusion_policy
              if fusion_policy is not None else spec_dict.get("fusion_policy"))
    if fusion_mode is None:
        mode = "custom" if eff_fg is not None else "unfused"
    else:
        mode = str(fusion_mode).strip().lower()
    if mode not in ("unfused", "megakernel", "both", "custom"):
        raise ValueError(
            f"Unsupported fusion_mode {fusion_mode!r}; expected 'unfused',"
            " 'megakernel', 'both', or 'custom'.")
    if mode == "custom" and eff_fg is None:
        raise FusionValidationError(
            "fusion_mode='custom' requires fusion_groups in the call spec or"
            " via --fusion-groups.")

    fallback_regime = str(spec_dict.get("regime", "decode")).strip().lower()
    if fallback_regime == "training":
        if mode == "custom":
            raise FusionValidationError(
                "Declarative fusion_groups are supported for 'prefill' and"
                " 'decode' regimes only; 'training' op-DAGs are not yet"
                " supported.")
        norm_tr = (pre_evaluated[0] if pre_evaluated is not None else
                   presets.normalize_to_engine_spec(spec_dict))
        lt_tr = presets.resolve_layer_types_schedule(
            norm_tr["parameters"],
            dict(spec_dict.get("model_overrides") or {}))
        return {
            "provenance": "modeled",
            "layers": sum(int(v["count"]) for v in lt_tr.values()),
            "layer_types": lt_tr,
            "regimes": {},
            "rows": [],
        }

    _, _, _, _, cell_defs, can_reuse_pre = _resolve_cell_defs(
        spec_dict, cells, fallback_regime, pre_evaluated)
    cell_batch_per_engine = True
    can_pass_pre = pre_evaluated if can_reuse_pre else None

    if mode == "custom":
        og = (op_graph if op_graph is not None else build_op_graph(
            spec_dict,
            cells=cells,
            pre_evaluated=can_pass_pre,
        ))
        eval_res = evaluate_fusion_groups(
            og,
            eff_fg or [],
            policy=eff_fp,
            validate_convexity=True,
            build_rows=True,
        )
        summary_dict = eval_res.to_summary_dict()

        # Price F2 megakernel lower bound on the SAME OpGraph & policy/overlap
        # so partial custom fusion can never exceed 100% of the F1->F2 gap.
        base_pol = (eff_fp if isinstance(eff_fp, FusionPolicy) else
                    FusionPolicy.from_dict(eff_fp))
        any_comm_fusion = base_pol.allow_comm_fusion or any(
            bool(g.get("allow_comm_fusion"))
            for g in (eff_fg or []) if isinstance(g, Mapping))
        any_parallel = (base_pol.mxu_vpu_overlap == "parallel") or any(
            g.get("mxu_vpu_overlap") == "parallel"
            for g in (eff_fg or []) if isinstance(g, Mapping))
        f2_pol = FusionPolicy(
            mxu_vpu_overlap="parallel"
            if any_parallel else base_pol.mxu_vpu_overlap,
            deduplicate_shared_inputs=base_pol.deduplicate_shared_inputs,
            deduplicate_kv_reads=base_pol.deduplicate_kv_reads,
            allow_comm_fusion=any_comm_fusion,
            barrier_policy=base_pol.barrier_policy,
            vmem_usable_frac=base_pol.vmem_usable_frac,
            enforce_vmem_feasibility=False,
        )
        if any_comm_fusion:
            f2_groups: Any = {
                cname: {
                    lk: ([frozenset(range(len(lg.nodes)))]
                         if len(lg.nodes) > 1 else [])
                    for lk, lg in cg.layer_kinds.items()
                }
                for cname, cg in og.cells.items()
            }
        else:
            f2_groups = maximal_non_barrier_groups(og)
        f2_res = evaluate_fusion_groups(
            og,
            f2_groups,
            policy=f2_pol,
            validate_convexity=False,
            build_rows=False,
        )
        for c_name, c_blk in summary_dict["by_cell"].items():
            if c_name not in f2_res.by_cell:
                continue
            m_ms = float(f2_res.by_cell[c_name]["custom_fused_total_ms"])
            c_blk["megakernel_f2_total_ms"] = m_ms
            u_ms = float(c_blk["unfused_f1_total_ms"])
            f_ms = float(c_blk["custom_fused_total_ms"])
            gap = u_ms - m_ms
            c_blk["pct_of_megakernel_gap_captured"] = (round(
                ((u_ms - f_ms) / gap) * 100.0, 2) if gap > 1e-12 else 0.0)

        rows = eval_res.rows
        result: dict[str, Any] = {
            "provenance": "modeled",
            "layers": og.layers,
            "layer_types": og.layer_types,
            "regimes": og.regimes,
            "rows": rows,
            "fusion_groups_summary": summary_dict,
        }
        primary_mode = "unfused"
    else:
        primary_mode = ("unfused" if mode in ("unfused",
                                              "both") else "megakernel")
        total_l, layer_types, regimes_out, rows = _build_rows_for_mode(
            spec_dict,
            cell_defs,
            primary_mode,
            cell_batch_is_per_engine=cell_batch_per_engine,
            pre_evaluated=can_pass_pre,
        )
        result = {
            "provenance": "modeled",
            "layers": total_l,
            "layer_types": layer_types,
            "regimes": regimes_out,
            "rows": rows,
        }
    if mode == "both":
        _, _, _, mk_rows = _build_rows_for_mode(
            spec_dict,
            cell_defs,
            "megakernel",
            cell_batch_is_per_engine=cell_batch_per_engine,
        )
        by_cell: dict[str, dict[str, float]] = {}
        for c in cell_defs:
            c_name = str(c["name"])
            u_ms = sum(
                r["layer_total_ms"] for r in rows
                if r["regime"] == c_name and r["role"] in ("op", "fused"))
            m_ms = sum(
                r["layer_total_ms"] for r in mk_rows
                if r["regime"] == c_name and r["role"] in ("op", "fused"))
            by_cell[c_name] = {
                "unfused_total_ms": u_ms,
                "megakernel_total_ms": m_ms,
                "speedup_x": (u_ms / m_ms) if m_ms > 0 else 1.0,
            }
        fc: dict[str, Any] = {
            "by_cell": by_cell,
            "megakernel_rows": mk_rows,
        }
        if len(cell_defs) == 1:
            only_c = by_cell[str(cell_defs[0]["name"])]
            fc["unfused_total_ms"] = only_c["unfused_total_ms"]
            fc["megakernel_total_ms"] = only_c["megakernel_total_ms"]
            fc["speedup_x"] = only_c["speedup_x"]
        result["fusion_comparison"] = fc

    if rows_filter:
        result["filtered_rows_summary"] = filter_rows_for_result(
            rows, rows_filter)

    if cells is not None:
        per_regime_ir: dict[str, Any] = {}
        for c in cell_defs:
            p0 = _chunks_of_cell(c["regime"], c["tokens"], c["kv_len"],
                                 c["batch"], c["mnbt"])[0]
            c_spec = _prepare_cell_pass_spec(
                spec_dict,
                c["regime"],
                p0,
                primary_mode,
                cell_batch_is_per_engine=True,
            )
            for k_drop in ("candidate_id", "id", "name"):
                c_spec.pop(k_drop, None)
            per_regime_ir[c["name"]] = api.evaluate_to_roofline_ir(c_spec)
        result["per_regime_ir"] = per_regime_ir

    return result

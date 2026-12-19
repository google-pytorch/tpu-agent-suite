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
"""Serving admission gates, Model 1 & Model 2 step solvers, and Little's Law queueing."""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import op_table
import presets
from core.aggregator import pp_default_partition
from core.types import (OpDescriptor, group_fused_ops, op_compute_split_ns,
                        resolve_dominant_compute_unit)

_GIB = float(2**30)


@dataclass(frozen=True)
class ServingWorkload:
    """Closed-loop serving request shape and server scheduler knobs."""

    isl: int
    osl: int
    max_num_batched_tokens: int = 2048
    max_num_seqs: int = 256
    prefill_schedule_interval: int = 1
    memory_utilization: float = 0.92
    resident_overhead_gb: float = 4.0


@dataclass(frozen=True)
class OperatingPoint:
    """Evaluated serving operating point at one fleet-wide concurrency."""

    concurrency: int
    per_engine: float
    feasible: bool
    reason: str = ""
    model: str = "model1"
    running: float = 0.0
    gate: str = ""
    kv_cap_reqs: float = 0.0
    kv_pool_gib: float = 0.0
    kv_used_gib: float = 0.0
    weights_gib: float = 0.0
    decode_tokens: float = 0.0
    prefill_tokens: float = 0.0
    prefill_reqs: float = 0.0
    chunk: float = 0.0
    n_chunks: float = 0.0
    step_ms: float = 0.0
    prefill_ms: float = 0.0
    step_bound: str = ""
    ici_share: float = 0.0
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    e2e_ms: float = 0.0
    queue_ms: float = 0.0
    output_tok_s: float = 0.0
    total_tok_s: float = 0.0
    req_s: float = 0.0
    littles_residual: float = 0.0
    pp_stages: int = 1
    pp_microbatches: float = 1.0
    pp_fill: float = 1.0
    stage_slow_ms: float = 0.0
    round_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["hbm_used_gib"] = self.weights_gib + self.kv_used_gib
        return d


def token_mix(
    running: float,
    isl: int,
    osl: int,
    mnbt: int,
) -> tuple[float, float, float, float]:
    """Solves steady-state continuous-batching token split ``(d, p, q, chunk)``."""
    ratio = float(isl) / float(max(1, osl))
    d_budget = float(mnbt) * float(osl) / float(max(1, isl + osl))
    d = min(d_budget, float(running))
    chunk = max(1.0, min(float(mnbt) - d, float(isl)))
    q = 0.0
    for _ in range(32):
        chunk = max(1.0, min(float(mnbt) - d, float(isl)))
        q = (d * ratio) / chunk
        nd = min(d_budget, max(0.0, float(running) - q))
        if abs(nd - d) < 1e-12 * max(1.0, d):
            d = nd
            break
        d = nd
    return d, d * ratio, q, chunk


def concurrency_ladder(dp: int, *, lo: int = 1, hi: int = 4096) -> list[int]:
    """Generates balanced fleet-wide concurrency rungs that are multiples of ``dp``."""
    step_dp = max(1, int(dp))
    out: list[int] = []
    c = step_dp * max(1, int(lo))
    while c <= hi:
        out.append(c)
        c = max(c + step_dp, int(round(c * 1.4 / step_dp)) * step_dp)
    return out


def _admission_metrics(
    spec_dict: dict[str, Any],
    workload: ServingWorkload,
) -> dict[str, Any]:
    """Computes per-core weight residency, KV bytes/token, KV pool GiB, and DP engines."""
    probe_spec = copy.deepcopy(spec_dict)
    probe_spec["regime"] = "decode"
    srv = dict(probe_spec.get("serving_config") or {})
    norm0 = presets.normalize_to_engine_spec(probe_spec)
    dp_engines = max(1, int(norm0["parameters"].get("Attn_DP", 1)))
    pp_deg = max(1, int(norm0["parameters"].get("PP", 1)))

    srv["batch_size"] = dp_engines
    full_ctx = max(1, int(workload.isl + workload.osl))
    srv["context_len"] = full_ctx
    srv["active_tokens"] = 1
    probe_spec["serving_config"] = srv

    import api

    probe_res = api.evaluate_roofline_spec(probe_spec).native_result
    hbm = probe_res["hbm_budget"]
    weights_bytes = float(hbm["weights_only_gb"]) * _GIB
    req_kv_bytes = float(hbm["kv_cache_gb"]) * _GIB
    kv_bytes_per_token = req_kv_bytes / float(full_ctx)
    hbm_cap_bytes = float(hbm["hardware_capacity_gb"]) * _GIB

    usable_bytes = hbm_cap_bytes * float(workload.memory_utilization)
    overhead_bytes = float(workload.resident_overhead_gb) * _GIB
    pool_bytes = usable_bytes - overhead_bytes - weights_bytes
    kv_cap_reqs = (pool_bytes /
                   req_kv_bytes) if (pool_bytes > 0
                                     and req_kv_bytes > 0) else 0.0

    return {
        "dp_engines": dp_engines,
        "pp_deg": pp_deg,
        "weights_bytes": weights_bytes,
        "weights_gib": weights_bytes / _GIB,
        "req_kv_bytes": req_kv_bytes,
        "kv_bytes_per_token": kv_bytes_per_token,
        "hbm_cap_gib": hbm_cap_bytes / _GIB,
        "usable_gib": usable_bytes / _GIB,
        "pool_bytes": pool_bytes,
        "pool_gib": pool_bytes / _GIB,
        "kv_cap_reqs": kv_cap_reqs,
    }


def _pp_handoff_ms(spec_dict: dict[str, Any], bucket_tokens: float) -> float:
    norm = presets.normalize_to_engine_spec(spec_dict)
    p = norm["parameters"]
    pp_deg = max(1, int(round(float(p.get("PP", 1)))))
    if pp_deg <= 1:
        return 0.0
    from core.resolver import resolve_input_spec

    clean = {k: v for k, v in norm.items() if k != "_meta"}
    wl = resolve_input_spec(clean)
    sym = wl.symbols
    per_tok = float(sym.get("D", 0.0)) * float(sym.get("bytes_act", 2.0))
    if float(sym.get("L_dsa", 0.0)) > 0 and float(sym.get("K_idx", 0.0)) > 0:
        per_tok += float(sym.get("K_idx", 0.0)) * 4.0
    bw_ici = float(sym.get("BW_ICI", 0.0))
    bw_ns = (bucket_tokens * per_tok) / bw_ici if bw_ici > 0 else 0.0
    lat_ns = float(sym.get("ICI_LATENCY_US", 1.0)) * 1000.0
    return (bw_ns + lat_ns) / 1e6


def _phase_metrics_from_op_table(
    spec_dict: dict[str, Any],
    *,
    regime: str,
    tokens: float,
    kv_len: float,
    batch: float,
    mnbt: int = 0,
) -> tuple[float, str, float, list[float]]:
    """Returns ``(step_ms, step_bound, ici_ms, per_stage_ms)`` for one phase."""
    tok_int = max(1, int(round(tokens)))
    b_int = max(1, int(round(batch)))
    kv_int = max(0, int(round(kv_len)))
    scale = float(tokens) / float(tok_int) if tok_int > 0 else 1.0

    tbl = op_table.build_op_table(
        spec_dict,
        cells=[{
            "name": regime,
            "regime": regime,
            "tokens": tok_int,
            "kv_len": kv_int,
            "batch": b_int,
            "mnbt": int(mnbt),
        }],
        fusion_mode="unfused",
    )
    norm = presets.normalize_to_engine_spec(spec_dict)
    pp_deg = max(1, int(round(float(norm["parameters"].get("PP", 1)))))
    pp_div = float(pp_deg)

    # Evaluate per-step embedding + LM head per chunk pass (avoiding n_passes x overcharge)
    chunks = op_table._chunks_of_cell(regime, tok_int, kv_int, b_int,
                                      int(mnbt))
    n_passes = int(tbl["regimes"][regime]["passes"])
    emb_ms = 0.0
    head_ms = 0.0
    bw_hbm = 0.0
    chunk_token_counts: dict[tuple[int, int], int] = {}
    chunk_samples: dict[tuple[int, int], dict[str, int]] = {}
    for ch in chunks:
        ck = (int(ch["tokens"]), int(ch["batch"]))
        chunk_token_counts[ck] = chunk_token_counts.get(ck, 0) + 1
        chunk_samples.setdefault(ck, ch)
    for ck, mult in chunk_token_counts.items():
        pass_spec = op_table._prepare_cell_pass_spec(
            spec_dict,
            regime,
            chunk_samples[ck],
            "unfused",
            cell_batch_is_per_engine=True,
        )
        _, comp_outs, pass_syms = op_table.evaluate_pass_components(pass_spec)
        if bw_hbm <= 0.0:
            bw_hbm = float(pass_syms.get("BW_HBM", 0.0))
        for c_out, _ in comp_outs:
            if c_out.component_id in ("embedding/token_embedding",
                                      "token_embedding"):
                emb_ms += (c_out.roofline_time_ns / 1e6) * float(mult)
            elif c_out.component_id in ("head/lm_head", "lm_head"):
                head_ms += (c_out.roofline_time_ns / 1e6) * float(mult)

    rows = [r for r in tbl["rows"] if r["role"] in ("op", "fused")]
    by_bound: dict[str, float] = {}
    total_ms = 0.0
    ici_ms = 0.0
    per_kind_ms: dict[str, float] = {}
    mib_bytes = float(2**20)
    for r in rows:
        cnt = float(r["count_per_step"])
        # Scale activation/KV/compute/ICI-BW terms smoothly for fractional decode batch
        if abs(scale - 1.0) > 1e-6 and regime == "decode":
            comp = float(r["compute_ms"]) * scale
            raw_mem = float(r["memory_ms"])
            if float(r["weight_mib"]) == 0.0:
                mem = raw_mem * scale
            elif bw_hbm > 0.0:
                act_ms = min(raw_mem,
                             float(r["act_mib"]) * mib_bytes / (bw_hbm * 1e6))
                mem = (raw_mem - act_ms) + act_ms * scale
            else:
                mem = raw_mem
            row_ici = float(r["ici_bw_ms"]) * scale + float(
                r["ici_latency_ms"])
            row_floor = max(mem, comp) + row_ici
            lt_ms = row_floor * cnt / pp_div
            ici_contrib = row_ici * cnt / pp_div
        else:
            lt_ms = float(r["layer_total_ms"])
            ici_contrib = float(r["ici_ms"]) * cnt / pp_div
            row_floor = float(r["floor_ms"])
        total_ms += lt_ms
        ici_ms += ici_contrib
        b_lbl = str(r["bound_by"])
        by_bound[b_lbl] = by_bound.get(b_lbl, 0.0) + lt_ms
        per_kind_ms[str(
            r["layer_kind"])] = (per_kind_ms.get(str(r["layer_kind"]), 0.0) +
                                 row_floor)

    total_l = int(tbl["layers"])
    layer_to_kind: dict[int, str] = {}
    for k_name, k_info in tbl["layer_types"].items():
        for lid in k_info["layers"]:
            layer_to_kind[int(lid)] = k_name

    if pp_deg > 1:
        raw_pp = norm["parameters"].get("pp_layers")
        part = ([int(x) for x in raw_pp] if isinstance(raw_pp, list)
                and len(raw_pp) == pp_deg else pp_default_partition(
                    total_l, pp_deg))
        handoff = _pp_handoff_ms(spec_dict, float(mnbt or tok_int)) * n_passes
        stage_ms: list[float] = []
        cur = 0
        for s_idx, take in enumerate(part):
            s_cost = sum(
                per_kind_ms.get(layer_to_kind[lid], 0.0)
                for lid in range(cur, cur + take))
            if s_idx == 0:
                s_cost += emb_ms
            if s_idx == pp_deg - 1:
                s_cost += head_ms
            stage_ms.append(s_cost + handoff)
            cur += take
        total_ms += (emb_ms + head_ms) / float(pp_deg) + handoff
    else:
        total_ms += emb_ms + head_ms
        stage_ms = [total_ms]

    dom_bound = max(by_bound, key=lambda k: by_bound[k]) if by_bound else "HBM"
    return total_ms, dom_bound, ici_ms, stage_ms


def _solve_model1(
    spec_dict: dict[str, Any],
    workload: ServingWorkload,
    running: float,
    pp_deg: int,
) -> dict[str, Any]:
    """Model 1: separate dedicated prefill and decode passes."""
    v = float(max(1, min(pp_deg, int(running)))) if pp_deg > 1 else 1.0
    db = max(1.0, running / v)
    full_ctx = workload.isl + workload.osl

    t_step, bound, ici_ms, dec_stages = _phase_metrics_from_op_table(
        spec_dict,
        regime="decode",
        tokens=db,
        kv_len=full_ctx,
        batch=db,
        mnbt=workload.max_num_batched_tokens if pp_deg > 1 else 0,
    )

    if pp_deg > 1:
        chunks = op_table._chunks_of_cell(
            "prefill",
            workload.isl,
            workload.isl,
            1,
            workload.max_num_batched_tokens,
        )
        chunk_stage_lists: list[list[float]] = []
        for ch in chunks:
            _, _, _, c_st = _phase_metrics_from_op_table(
                spec_dict,
                regime="prefill",
                tokens=ch["tokens"],
                kv_len=ch["context_len"],
                batch=1,
                mnbt=workload.max_num_batched_tokens,
            )
            chunk_stage_lists.append(c_st)
        t_prefill = sum(max(cs) for cs in chunk_stage_lists)
        last_st = chunk_stage_lists[-1]
        ttft_core = sum(
            max(cs) for cs in chunk_stage_lists) + sum(last_st) - max(last_st)
        cycle_ms = max(sum(dec_stages), v * max(dec_stages))
    else:
        t_prefill, _, _, _ = _phase_metrics_from_op_table(
            spec_dict,
            regime="prefill",
            tokens=workload.isl,
            kv_len=workload.isl,
            batch=1,
            mnbt=workload.max_num_batched_tokens,
        )
        ttft_core = t_prefill
        cycle_ms = t_step

    mnbt = workload.max_num_batched_tokens
    qp = 1.0 / (t_prefill / 1e3) if t_prefill > 0 else 0.0
    qd = running / (workload.osl * cycle_ms / 1e3) if cycle_ms > 0 else 0.0
    qc = 1.0 / (1.0 / qp + 1.0 / qd) if (qp > 0 and qd > 0) else 0.0
    return {
        "decode_tokens":
        running,
        "prefill_tokens":
        0.0,
        "prefill_reqs":
        0.0,
        "chunk":
        float(min(mnbt, workload.isl)) if mnbt > 0 else float(workload.isl),
        "n_chunks":
        float(math.ceil(workload.isl / mnbt)) if mnbt > 0 else 1.0,
        "step_ms":
        t_step,
        "prefill_ms":
        t_prefill,
        "tpot_ms":
        cycle_ms,
        "ttft_core_ms":
        ttft_core,
        "tok_s_engine":
        qc * workload.osl,
        "bound":
        bound,
        "ici_ms":
        ici_ms,
        "stage_ms":
        dec_stages,
    }


def _solve_model2(
    spec_dict: dict[str, Any],
    workload: ServingWorkload,
    running: float,
    pp_deg: int,
) -> dict[str, Any]:
    """Model 2: coupled continuous-batching step sharing one weight read across (d, p)."""
    v = float(max(1, min(pp_deg, int(running)))) if pp_deg > 1 else 1.0
    d, p, q, chunk = token_mix(
        running / v,
        workload.isl,
        workload.osl,
        workload.max_num_batched_tokens,
    )
    if d <= 0.0:
        return {"tok_s_engine": 0.0, "tpot_ms": 0.0}

    full_ctx = workload.isl + workload.osl
    d_int = max(1, int(round(d)))
    d_scale = d / float(d_int)

    dec_spec = op_table._prepare_cell_pass_spec(
        spec_dict,
        "decode",
        {
            "tokens": d_int,
            "kv_prefix": 0,
            "context_len": full_ctx,
            "batch": d_int
        },
        "unfused",
        cell_batch_is_per_engine=True,
    )
    _, dec_outs, dec_syms = op_table.evaluate_pass_components(dec_spec)
    bw_hbm = float(dec_syms["BW_HBM"])

    if p > 0.0:
        p_int = max(1, int(round(p)))
        q_int = max(1, int(round(max(1.0, q))))
        p_scale = p / float(p_int)
        per_req_p = max(1, int(round(p_int / max(1, q_int))))
        mean_ctx = max(per_req_p, int(round(workload.isl / 2.0)))
        pre_spec = op_table._prepare_cell_pass_spec(
            spec_dict,
            "prefill",
            {
                "tokens": p_int,
                "kv_prefix": max(0, mean_ctx - per_req_p),
                "context_len": mean_ctx,
                "batch": q_int,
            },
            "unfused",
            cell_batch_is_per_engine=True,
        )
        _, pre_outs, pre_syms = op_table.evaluate_pass_components(pre_spec)
        pcp_deg = max(1.0, float(pre_syms.get("PCP", 1.0)))
    else:
        p_scale = 0.0
        pre_outs = []
        pcp_deg = 1.0

    # Price collectives once at total fused tokens (d + p)
    tot_tok = d + p
    tot_tok_int = max(1, int(round(tot_tok)))
    tot_scale = tot_tok / float(tot_tok_int)
    coll_spec = op_table._prepare_cell_pass_spec(
        spec_dict,
        "decode",
        {
            "tokens": tot_tok_int,
            "kv_prefix": 0,
            "context_len": full_ctx,
            "batch": tot_tok_int,
        },
        "unfused",
        cell_batch_is_per_engine=True,
    )
    _, coll_outs, _ = op_table.evaluate_pass_components(coll_spec)

    norm = presets.normalize_to_engine_spec(spec_dict)
    layer_types = presets.resolve_layer_types_schedule(
        norm["parameters"], dict(spec_dict.get("model_overrides") or {}))
    total_l = sum(int(val["count"]) for val in layer_types.values())
    stage_factor = 1.0 / float(pp_deg)

    def _inst_key(co: Any) -> str:
        return str(co.instance_id or co.component_id)

    pre_by_id = {_inst_key(co): co for co, _ in pre_outs}
    coll_by_id = {_inst_key(co): co for co, _ in coll_outs}

    per_kind_ms: dict[str, float] = {}
    by_bound: dict[str, float] = {}
    total_ici_ms = 0.0

    def _pipe_for_unit(
        op: OpDescriptor,
        subs: list[OpDescriptor],
        unit: str,
    ) -> str:
        if op.unit == unit:
            return op.compute_pipe
        matching = [s for s in subs if s.unit == unit]
        if matching:
            return max(matching, key=lambda s: s.compute_time_ns).compute_pipe
        return op.compute_pipe

    def _merge_component_ops(
        inst_id: str,
        dec_co: Any,
    ) -> list[tuple[OpDescriptor, float, float]]:
        pre_co = pre_by_id.get(inst_id)
        coll_co = coll_by_id.get(inst_id, dec_co)
        dec_grouped = [(o, subs)
                       for o, subs in group_fused_ops(dec_co.op_descriptors)
                       if o.unit != "collective"]
        pre_grouped = ([(o, subs)
                        for o, subs in group_fused_ops(pre_co.op_descriptors)
                        if o.unit != "collective"]
                       if pre_co is not None else [])
        pre_map = {o.operator: (o, subs) for o, subs in pre_grouped}
        matched_pre: set[str] = set()
        merged_ops: list[tuple[OpDescriptor, float, float]] = []
        for dop, dec_subs in dec_grouped:
            m_op = copy.deepcopy(dop)
            m_op.flops = dop.flops * d_scale
            m_op.compute_time_ns = dop.compute_time_ns * d_scale
            m_op.act_bytes = dop.act_bytes * d_scale
            m_op.kv_read_bytes = dop.kv_read_bytes * d_scale
            d_mxu_ns, d_vpu_ns = op_compute_split_ns(dop, dec_subs)
            mxu_ns = d_mxu_ns * d_scale
            vpu_ns = d_vpu_ns * d_scale
            pre_entry = pre_map.get(dop.operator)
            if pre_entry is not None:
                pop, pre_subs = pre_entry
                matched_pre.add(dop.operator)
                m_op.flops += pop.flops * p_scale
                m_op.compute_time_ns += pop.compute_time_ns * p_scale
                m_op.act_bytes += pop.act_bytes * p_scale
                m_op.kv_read_bytes += pop.kv_read_bytes * p_scale
                # Shared weight read: parameters are read ONCE per fused step!
                m_op.weight_read_bytes = max(dop.weight_read_bytes,
                                             pop.weight_read_bytes)
                p_mxu_ns, p_vpu_ns = op_compute_split_ns(pop, pre_subs)
                mxu_ns += p_mxu_ns * p_scale
                vpu_ns += p_vpu_ns * p_scale
            m_op.unit = resolve_dominant_compute_unit(mxu_ns, vpu_ns, dop.unit)
            if pre_entry is not None and m_op.unit in ("mxu", "vpu"):
                pop, pre_subs = pre_entry
                d_win = (d_vpu_ns
                         if m_op.unit == "vpu" else d_mxu_ns) * d_scale
                p_win = (p_vpu_ns
                         if m_op.unit == "vpu" else p_mxu_ns) * p_scale
                if p_win > d_win:
                    m_op.compute_pipe = _pipe_for_unit(pop, pre_subs,
                                                       m_op.unit)
                else:
                    m_op.compute_pipe = _pipe_for_unit(dop, dec_subs,
                                                       m_op.unit)
            tot_b = m_op.act_bytes + m_op.weight_read_bytes + m_op.kv_read_bytes
            m_op.memory_time_ns = tot_b / bw_hbm if bw_hbm > 0 else 0.0
            merged_ops.append((m_op, mxu_ns, vpu_ns))
        # Preserve prefill-only ops (e.g. MLA: KV Up Proj under mla_absorb_decode=True)
        for pop, pre_subs in pre_grouped:
            if pop.operator in matched_pre:
                continue
            m_op = copy.deepcopy(pop)
            m_op.flops = pop.flops * p_scale
            m_op.compute_time_ns = pop.compute_time_ns * p_scale
            m_op.act_bytes = pop.act_bytes * p_scale
            m_op.kv_read_bytes = pop.kv_read_bytes * p_scale
            p_mxu_ns, p_vpu_ns = op_compute_split_ns(pop, pre_subs)
            mxu_ns = p_mxu_ns * p_scale
            vpu_ns = p_vpu_ns * p_scale
            tot_b = m_op.act_bytes + m_op.weight_read_bytes + m_op.kv_read_bytes
            m_op.memory_time_ns = tot_b / bw_hbm if bw_hbm > 0 else 0.0
            merged_ops.append((m_op, mxu_ns, vpu_ns))
        for cop in coll_co.op_descriptors:
            if cop.unit == "collective":
                c_copy = copy.deepcopy(cop)
                c_copy.ici_bw_ns *= tot_scale
                merged_ops.append((c_copy, 0.0, 0.0))
        # Preserve PCP collectives from prefill when PCP > 1 (decode clamps PCP=1)
        if pre_co is not None and pcp_deg > 1.0:
            for cop in pre_co.op_descriptors:
                if cop.unit == "collective" and "pcp" in cop.operator.lower():
                    c_copy = copy.deepcopy(cop)
                    c_copy.ici_bw_ns *= p_scale
                    merged_ops.append((c_copy, 0.0, 0.0))
        return merged_ops

    merged_by_comp: dict[str,
                         tuple[str,
                               list[tuple[OpDescriptor, float, float]]]] = {
                                   _inst_key(co):
                                   (co.component_id,
                                    _merge_component_ops(_inst_key(co), co))
                                   for co, _ in dec_outs if co.layer_count > 0
                               }

    step_ms = 0.0
    for kind_key, kind_info in layer_types.items():
        cnt = int(kind_info["count"])
        kind_floor_ms = 0.0
        for comp_id, m_ops in merged_by_comp.values():
            if not op_table._component_applies_to_kind(comp_id, kind_key):
                continue
            for o, mxu_ns, vpu_ns in m_ops:
                mem_m = o.memory_time_ns / 1e6
                cmp_m = o.compute_time_ns / 1e6
                ici_m = (o.ici_bw_ns + o.ici_latency_ns) / 1e6
                fl_m = max(mem_m, cmp_m) + ici_m
                kind_floor_ms += fl_m
                lt_m = fl_m * cnt * stage_factor
                b_lbl = op_table._bound_by(
                    mem_m,
                    cmp_m,
                    ici_m,
                    o.unit,
                    mxu_ms=mxu_ns / 1e6,
                    vpu_ms=vpu_ns / 1e6,
                )
                by_bound[b_lbl] = by_bound.get(b_lbl, 0.0) + lt_m
                total_ici_ms += ici_m * cnt * stage_factor
        per_kind_ms[kind_key] = kind_floor_ms
        step_ms += kind_floor_ms * cnt * stage_factor

    # Include per-step embedding and LM head once (supporting short aliases)
    emb_ms = 0.0
    head_ms = 0.0
    for comp_id, m_ops in merged_by_comp.values():
        if comp_id in ("embedding/token_embedding", "token_embedding"):
            for o, _, _ in m_ops:
                emb_ms += (max(o.memory_time_ns, o.compute_time_ns) +
                           o.ici_bw_ns + o.ici_latency_ns) / 1e6
        elif comp_id in ("head/lm_head", "lm_head"):
            for o, _, _ in m_ops:
                head_ms += (max(o.memory_time_ns, o.compute_time_ns) +
                            o.ici_bw_ns + o.ici_latency_ns) / 1e6

    layer_to_kind = {
        int(lid): k_name
        for k_name, k_info in layer_types.items()
        for lid in k_info["layers"]
    }
    if pp_deg > 1:
        raw_pp = norm["parameters"].get("pp_layers")
        part = ([int(x) for x in raw_pp] if isinstance(raw_pp, list)
                and len(raw_pp) == pp_deg else pp_default_partition(
                    total_l, pp_deg))
        p2p = _pp_handoff_ms(spec_dict,
                             float(workload.max_num_batched_tokens or (d + p)))
        stage_ms: list[float] = []
        cur = 0
        for s_idx, take in enumerate(part):
            s_cost = sum(
                per_kind_ms.get(layer_to_kind[lid], 0.0)
                for lid in range(cur, cur + take))
            if s_idx == 0:
                s_cost += emb_ms
            if s_idx == pp_deg - 1:
                s_cost += head_ms
            stage_ms.append(s_cost + p2p)
            cur += take
        step_ms += (emb_ms + head_ms) / float(pp_deg) + p2p
    else:
        step_ms += emb_ms + head_ms
        stage_ms = [step_ms]

    cycle_ms = max(sum(stage_ms), v * max(stage_ms)) if pp_deg > 1 else step_ms
    dispatch_ms = cycle_ms / v
    n_chunks = float(math.ceil(workload.isl / chunk)) if chunk > 0 else 1.0
    throttle = (workload.prefill_schedule_interval - 1) / 2.0 * dispatch_ms
    ttft_core = ((n_chunks * max(stage_ms) + sum(stage_ms) -
                  max(stage_ms)) if pp_deg > 1 else
                 (n_chunks * dispatch_ms)) + throttle
    dom_bound = max(by_bound, key=lambda k: by_bound[k]) if by_bound else "HBM"

    return {
        "decode_tokens": d * v,
        "prefill_tokens": p * v,
        "prefill_reqs": q * v,
        "chunk": chunk,
        "n_chunks": n_chunks,
        "step_ms": step_ms,
        "prefill_ms": ttft_core,
        "tpot_ms": cycle_ms,
        "ttft_core_ms": ttft_core,
        "tok_s_engine": (v * d) / (cycle_ms / 1e3) if cycle_ms > 0 else 0.0,
        "bound": dom_bound,
        "ici_ms": total_ici_ms,
        "stage_ms": stage_ms,
    }


def evaluate_operating_point(
    spec_dict: dict[str, Any],
    workload: ServingWorkload,
    concurrency: int,
    *,
    model: int = 1,
    adm_cache: dict[str, Any] | None = None,
) -> OperatingPoint:
    """Evaluates admission gates, Model 1 or Model 2 step time, and Little's Law queueing."""
    model_name = f"model{model}"
    adm = adm_cache or _admission_metrics(spec_dict, workload)
    dp_engines = int(adm["dp_engines"])
    pp_deg = int(adm["pp_deg"])
    c_eng = float(concurrency) / float(dp_engines)

    if c_eng < 1.0:
        return OperatingPoint(
            concurrency=int(concurrency),
            per_engine=c_eng,
            feasible=False,
            reason=
            f"concurrency {concurrency} < dp {dp_engines}: engines would idle",
            model=model_name,
        )

    weights_gib = float(adm["weights_gib"])
    pool_gib = float(adm["pool_gib"])
    usable_gib = float(adm["usable_gib"])
    if adm["pool_bytes"] <= 0.0:
        why = (
            "weights alone exceed the budget" if weights_gib >= usable_gib else
            (f"weights fit ({usable_gib - weights_gib:.1f} GiB spare) but the"
             f" {workload.resident_overhead_gb:.1f} GiB resident overhead does not"
             ))
        return OperatingPoint(
            concurrency=int(concurrency),
            per_engine=c_eng,
            feasible=False,
            reason=f"no KV pool: {why}",
            model=model_name,
            weights_gib=weights_gib,
            kv_pool_gib=pool_gib,
        )

    kv_cap = float(adm["kv_cap_reqs"])
    if kv_cap < 1.0:
        return OperatingPoint(
            concurrency=int(concurrency),
            per_engine=c_eng,
            feasible=False,
            reason=(f"KV pool holds {kv_cap:.2f} requests of"
                    f" {workload.isl}/{workload.osl} -- under one"),
            model=model_name,
            weights_gib=weights_gib,
            kv_pool_gib=pool_gib,
            kv_cap_reqs=kv_cap,
        )

    gates = {
        "offered": c_eng,
        "slots": float(workload.max_num_seqs),
        "kv": kv_cap,
    }
    binding_gate = min(gates, key=lambda g: gates[g])
    running = gates[binding_gate]
    kv_used_gib = running * float(adm["req_kv_bytes"]) / _GIB

    sol = (_solve_model1(spec_dict, workload, running, pp_deg) if model == 1
           else _solve_model2(spec_dict, workload, running, pp_deg))
    tok_s_eng = float(sol.get("tok_s_engine", 0.0))
    tpot_ms = float(sol.get("tpot_ms", 0.0))
    if tok_s_eng <= 0.0 or tpot_ms <= 0.0:
        return OperatingPoint(
            concurrency=int(concurrency),
            per_engine=c_eng,
            feasible=False,
            reason=
            f"{model_name} returned no operating point at running={running:.1f}",
            model=model_name,
            running=running,
            gate=binding_gate,
            kv_cap_reqs=kv_cap,
            kv_pool_gib=pool_gib,
            weights_gib=weights_gib,
        )

    req_s_eng = tok_s_eng / float(max(1, workload.osl))
    queue_ms = 1e3 * max(0.0, c_eng - running) / req_s_eng
    ttft_ms = float(sol["ttft_core_ms"]) + queue_ms
    e2e_ms = ttft_ms + float(max(0, workload.osl - 1)) * tpot_ms
    littles_ms = 1e3 * c_eng / req_s_eng
    residual = (e2e_ms - littles_ms) / tpot_ms if tpot_ms > 0 else 0.0

    stage_ms = list(sol.get("stage_ms") or [float(sol["step_ms"])])
    step_ms = float(sol["step_ms"])
    v_mb = float(max(1, min(pp_deg, int(running))))
    return OperatingPoint(
        concurrency=int(concurrency),
        per_engine=c_eng,
        feasible=True,
        model=model_name,
        running=running,
        gate=binding_gate,
        kv_cap_reqs=kv_cap,
        kv_pool_gib=pool_gib,
        kv_used_gib=kv_used_gib,
        weights_gib=weights_gib,
        decode_tokens=float(sol["decode_tokens"]),
        prefill_tokens=float(sol["prefill_tokens"]),
        prefill_reqs=float(sol["prefill_reqs"]),
        chunk=float(sol["chunk"]),
        n_chunks=float(sol["n_chunks"]),
        step_ms=step_ms,
        prefill_ms=float(sol["prefill_ms"]),
        step_bound=str(sol["bound"]),
        ici_share=(float(sol["ici_ms"]) / step_ms) if step_ms > 0 else 0.0,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        e2e_ms=e2e_ms,
        queue_ms=queue_ms,
        output_tok_s=tok_s_eng * dp_engines,
        total_tok_s=req_s_eng * (workload.isl + workload.osl) * dp_engines,
        req_s=req_s_eng * dp_engines,
        littles_residual=residual,
        pp_stages=pp_deg,
        pp_microbatches=v_mb,
        pp_fill=v_mb / float(pp_deg),
        stage_slow_ms=max(stage_ms),
        round_ms=sum(stage_ms),
    )


def evaluate_serving_schedule(
    spec_dict: dict[str, Any],
    workload_cfg: dict[str, Any],
    *,
    concurrencies: Iterable[int] | None = None,
    roofline_model: str | int = "both",
    ttft_budgets_ms: Sequence[float] = (500.0, 1000.0, 2000.0, 5000.0,
                                        30000.0),
) -> dict[str, Any]:
    """Runs single-point or sweep evaluation for Model 1, Model 2, or both."""
    srv = dict(spec_dict.get("serving_config") or {})
    wl = ServingWorkload(
        isl=int(workload_cfg.get("isl") or srv.get("prompt_len") or 1024),
        osl=int(workload_cfg.get("osl") or 1024),
        max_num_batched_tokens=int(
            workload_cfg.get("max_num_batched_tokens")
            or workload_cfg.get("mnbt") or srv.get("max_num_batched_tokens")
            or 2048),
        max_num_seqs=int(
            workload_cfg.get("max_num_seqs") or srv.get("max_num_seqs")
            or 256),
        prefill_schedule_interval=int(
            workload_cfg.get("prefill_schedule_interval", 1)),
        memory_utilization=float(workload_cfg.get("memory_utilization", 0.92)),
        resident_overhead_gb=float(
            workload_cfg.get("resident_overhead_gb", 4.0)),
    )

    adm = _admission_metrics(spec_dict, wl)
    if concurrencies is not None:
        conc_list = [int(c) for c in concurrencies]
    elif workload_cfg.get("concurrency") is not None:
        raw_c = workload_cfg["concurrency"]
        conc_list = ([int(x)
                      for x in raw_c] if isinstance(raw_c,
                                                    (list,
                                                     tuple)) else [int(raw_c)])
    elif workload_cfg.get("concurrencies") is not None:
        conc_list = [int(x) for x in workload_cfg["concurrencies"]]
    else:
        conc_list = concurrency_ladder(int(adm["dp_engines"]), hi=2048)

    rm_str = str(roofline_model).strip().lower()
    if rm_str in ("both", "all", "1,2"):
        models = [1, 2]
    elif rm_str in ("2", "model2"):
        models = [2]
    else:
        models = [1]

    out_models: dict[str, Any] = {}
    for m_id in models:
        pts = [
            evaluate_operating_point(spec_dict,
                                     wl,
                                     c,
                                     model=m_id,
                                     adm_cache=adm) for c in conc_list
        ]
        feasible_pts = [p for p in pts if p.feasible]
        curves: list[dict[str, Any]] = []
        for b_ms in ttft_budgets_ms:
            under = [p for p in feasible_pts if p.ttft_ms <= b_ms]
            if not under:
                continue
            lo = under[-1]
            above = [p for p in feasible_pts if p.ttft_ms > b_ms]
            if not above:
                curves.append({
                    "ttft_budget_ms": b_ms,
                    "output_tok_s": lo.output_tok_s,
                    "concurrency": float(lo.concurrency),
                    "tpot_ms": lo.tpot_ms,
                    "gate": lo.gate,
                    "step_bound": lo.step_bound,
                    "interpolated": False,
                })
            else:
                hi = above[0]
                span = hi.ttft_ms - lo.ttft_ms
                frac = 0.0 if span <= 0 else (b_ms - lo.ttft_ms) / span
                curves.append({
                    "ttft_budget_ms":
                    b_ms,
                    "output_tok_s":
                    lo.output_tok_s + frac *
                    (hi.output_tok_s - lo.output_tok_s),
                    "concurrency":
                    float(lo.concurrency) +
                    frac * float(hi.concurrency - lo.concurrency),
                    "tpot_ms":
                    lo.tpot_ms + frac * (hi.tpot_ms - lo.tpot_ms),
                    "gate":
                    lo.gate,
                    "step_bound":
                    lo.step_bound,
                    "interpolated":
                    True,
                })
        out_models[f"model{m_id}"] = {
            "points": [p.to_dict() for p in pts],
            "ttft_curve":
            curves,
            "peak_output_tok_s":
            max((p.output_tok_s for p in feasible_pts), default=0.0),
        }

    return {
        "provenance": "modeled",
        "workload": asdict(wl),
        "admission": {
            "dp_engines": adm["dp_engines"],
            "pp_stages": adm["pp_deg"],
            "weights_gib": adm["weights_gib"],
            "kv_pool_gib": adm["pool_gib"],
            "kv_cap_reqs_per_engine": adm["kv_cap_reqs"],
            "kv_bytes_per_token": adm["kv_bytes_per_token"],
        },
        "models": out_models,
    }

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
"""Result assembler for analytic_roofline: scope filtering, VMEM fusion, overlap modes, and MegaKernel."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
from typing import Any

from core.evaluator import evaluate_component
from core.megakernel import compute_megakernel_roofline
from core.resolver import ResolvedWorkload
from core.types import (CommTerm, ComponentContext, ComponentOutput,
                        ComputeTerm, MemoryTerm)


def pp_default_partition(n_layers: int, pp: int) -> list[int]:
    """Layers per PP stage under vLLM ``get_pp_indices`` (sparing last stage, then stage 0)."""
    if pp <= 1:
        return [max(0, n_layers)]
    n, r = divmod(max(0, n_layers), pp)
    out = [n] * pp
    order = list(range(pp - 2, -1, -1)) + [pp - 1]
    for j in range(r):
        out[order[j % len(order)]] += 1
    return out


def spread_layer_ids(n_layers: int, count: int) -> set[int]:
    """Evenly distributes ``count`` 0-based layer indices across ``0..n_layers-1``."""
    if count <= 0 or n_layers <= 0:
        return set()
    if count >= n_layers:
        return set(range(n_layers))
    return {
        i
        for i in range(n_layers)
        if (i * count) // n_layers != ((i + 1) * count) // n_layers
    }


def indexer_layer_ids(
    n_layers: int,
    l_dsa: int,
    freq: int = 0,
    offset: int = 0,
) -> set[int]:
    """0-based transformer layer indices carrying a DSA sparse indexer (vLLM rule)."""
    if l_dsa <= 0 or n_layers <= 0:
        return set()
    if l_dsa >= n_layers and freq <= 1 and offset <= 0:
        return set(range(n_layers))
    if freq > 0:
        step = max(1, int(freq))
        ids = [
            i for i in range(n_layers) if max(i - offset + 1, 0) % step == 0
        ]
        if len(ids) == l_dsa or freq > 1 or offset > 0:
            return set(
                ids[:l_dsa] if len(ids) > l_dsa and offset == 0 else ids)
    return spread_layer_ids(n_layers, l_dsa)


def _stage_component_count(
    comp_id: str,
    full_count: int,
    stage_idx: int,
    pp_deg: int,
    stage_range: range,
    total_l: int,
    l_dense: int,
    l_moe: int,
    l_swa: int,
    l_global: int,
    l_gdn: int,
    l_gqa: int,
    idx_ids: set[int],
) -> int:
    """Resolves how many instances of ``comp_id`` execute on pipeline stage ``stage_idx``."""
    if full_count <= 0:
        return 0
    take = len(stage_range)
    if comp_id in ("embedding/token_embedding", "token_embedding"):
        return full_count if stage_idx == 0 else 0
    if comp_id in ("head/lm_head", "lm_head"):
        return full_count if stage_idx == pp_deg - 1 else 0
    if comp_id == "head/optimizer_step":
        return 1
    if comp_id == "attention/dsa_indexer" and idx_ids:
        return sum(1 for lid in stage_range if lid in idx_ids)
    if comp_id == "ffn/dense_ffn" and l_dense > 0 and l_moe > 0:
        return sum(1 for lid in stage_range if lid < l_dense)
    if comp_id in ("ffn/moe", "ffn/latent_moe") and l_moe > 0 and l_dense > 0:
        return sum(1 for lid in stage_range if lid >= l_dense)
    if l_swa > 0 and l_global > 0 and (l_swa + l_global) == total_l:
        global_ids = spread_layer_ids(total_l, l_global)
        if comp_id == "attention/swa":
            return sum(1 for lid in stage_range if lid not in global_ids)
        if comp_id == "attention/gqa":
            return sum(1 for lid in stage_range if lid in global_ids)
    if l_gdn > 0 and l_gqa > 0 and (l_gdn + l_gqa) == total_l:
        gqa_ids = spread_layer_ids(total_l, l_gqa)
        if comp_id in ("attention/gdn", "attention/kda"):
            return sum(1 for lid in stage_range if lid not in gqa_ids)
        if comp_id == "attention/gqa":
            return sum(1 for lid in stage_range if lid in gqa_ids)
    if full_count == total_l:
        return take
    if full_count < pp_deg:
        return 1 if stage_idx < full_count else 0
    prev_cum = int(
        round(
            float(full_count) * float(stage_range.start) /
            float(max(1, total_l))))
    curr_cum = int(
        round(
            float(full_count) * float(stage_range.stop) /
            float(max(1, total_l))))
    return max(0, curr_cum - prev_cum)


def _filter_component_for_conventions(
    comp: ComponentOutput,
    ctx: ComponentContext,
) -> ComponentOutput | None:
    """Applies result-assembly filtering and VMEM fusion conventions to a component."""
    conv = ctx.conventions

    # 1. Whole-module exclusion conventions
    if not conv.include_lm_head and comp.component_id in (
            "head/lm_head",
            "lm_head",
    ):
        return None
    if not conv.count_norm_ops and comp.component_id in (
            "norm/rmsnorm",
            "norm/layernorm",
            "rmsnorm",
            "layernorm",
    ):
        return None
    if (conv.step_scope == "matmul_attention_collectives"
            and comp.component_id in (
                "norm/rmsnorm",
                "norm/layernorm",
                "head/optimizer_step",
                "embedding/token_embedding",
            )):
        # Keep token_embedding only if priced as matmul or has FSDP collectives
        if comp.component_id == "embedding/token_embedding" and (
                conv.input_embedding_as_matmul or len(comp.comm_terms) > 0):
            pass
        else:
            return None

    filtered = copy.deepcopy(comp)

    # 2. Sub-term filtering for step_scope and count_norm_ops
    kept_compute: list[ComputeTerm] = []
    for cterm in filtered.compute_terms:
        if not conv.count_norm_ops and cterm.op_kind == "norm":
            continue
        if (conv.step_scope == "matmul_attention_collectives"
                and cterm.op_kind not in (
                    "matmul",
                    "attention",
                )):
            continue
        kept_compute.append(cterm)
    filtered.compute_terms = kept_compute

    # 3. Sub-term filtering for memory_terms (step_scope + VMEM fusion conventions)
    kept_memory: list[MemoryTerm] = []
    for mterm in filtered.memory_terms:
        if not conv.count_norm_ops and mterm.op_kind == "norm":
            continue
        if (conv.step_scope == "matmul_attention_collectives"
                and mterm.op_kind not in (
                    "matmul",
                    "attention",
                )):
            continue
        if conv.swiglu_fused_in_vmem and mterm.vmem_fusible_group == "swiglu":
            continue
        if (conv.moe_permute_fused_in_vmem
                and mterm.vmem_fusible_group == "moe_permute"):
            continue
        kept_memory.append(mterm)
    filtered.memory_terms = kept_memory

    # Re-evaluate component rollup after term filtering
    evaluate_component(filtered, ctx)
    return filtered


def _serialize_component_output(comp: ComponentOutput) -> dict[str, Any]:
    """Formats an evaluated ``ComponentOutput`` into the canonical v2.0.0 module JSON dict."""
    return {
        "id":
        comp.instance_id or comp.component_id,
        "component_id":
        comp.component_id,
        "name":
        comp.name,
        "category":
        comp.category,
        "regime":
        comp.regime,
        "layer_count_formula":
        comp.layer_count_formula,
        "layer_count":
        comp.layer_count,
        "compute_terms": [{
            "name": t.name,
            "formula": t.formula,
            "substituted_formula": t.substituted_formula,
            "value": t.flops,
            "pipe": t.pipe,
            "op_kind": t.op_kind,
            "peak_tflops": t.peak_tflops,
            "time_ns": t.time_ns,
            "note": t.note,
        } for t in comp.compute_terms],
        "memory_terms": [{
            "name": t.name,
            "formula": t.formula,
            "substituted_formula": t.substituted_formula,
            "value": t.bytes_transferred,
            "pipe": t.pipe,
            "dtype": t.dtype,
            "tensor_class": t.tensor_class,
            "op_kind": t.op_kind,
            "vmem_fusible_group": t.vmem_fusible_group,
            "bw_gbs": t.bw_gbs,
            "time_ns": t.time_ns,
            "note": t.note,
        } for t in comp.memory_terms],
        "comm_terms": [{
            "name": t.name,
            "collective_type": t.collective_type,
            "axis": t.axis,
            "volume_formula": t.volume_formula,
            "substituted_formula": t.substituted_formula,
            "raw_volume_bytes": t.raw_volume_bytes,
            "value": t.effective_comm_bytes,
            "pipe": t.pipe,
            "comm_group": t.comm_group,
            "dtype": t.dtype,
            "num_calls": t.num_calls,
            "bandwidth_time_ns": t.bandwidth_time_ns,
            "latency_time_ns": t.latency_time_ns,
            "time_ns": t.time_ns,
            "note": t.note,
        } for t in comp.comm_terms],
        "mxu_flops":
        comp.mxu_flops,
        "vpu_flops":
        comp.vpu_flops,
        "total_flops":
        comp.total_flops,
        "total_bytes":
        comp.total_hbm_bytes,
        "unavoidable_bytes":
        comp.unavoidable_hbm_bytes,
        "total_comm_bytes":
        comp.total_comm_bytes,
        "compute_time_ns":
        comp.compute_time_ns,
        "memory_time_ns":
        comp.memory_time_ns,
        "megakernel_memory_time_ns":
        comp.megakernel_memory_time_ns,
        "tp_ep_comm_time_ns":
        comp.tp_ep_comm_time_ns,
        "fsdp_comm_time_ns":
        comp.fsdp_comm_time_ns,
        "communication_time_ns":
        comp.communication_time_ns,
        "roofline_time_ns":
        comp.roofline_time_ns,
        "bottleneck":
        comp.bottleneck,
        "notes":
        comp.notes,
    }


def assemble_results(
    workload: ResolvedWorkload,
    raw_outputs: list[tuple[ComponentOutput, ComponentContext]],
) -> dict[str, Any]:
    """Assembles component outputs into the final roofline JSON, honoring all conventions."""
    conv = workload.conventions
    symbols = workload.symbols

    active_modules: list[ComponentOutput] = []
    for comp, ctx in raw_outputs:
        filtered = _filter_component_for_conventions(comp, ctx)
        if filtered is not None and filtered.layer_count > 0:
            active_modules.append(filtered)

    # Pipeline Parallelism (PP > 1): partition layers across stages (defaulting to
    # vLLM's get_pp_indices rule or explicit pp_layers), select the bottleneck stage
    # for per-stage steady-state step timing + P2P activation handoff, and price HBM
    # weight & KV residency on the heaviest stage.
    pp_deg = max(1, int(round(float(symbols.get("PP", 1.0)))))
    pp_stages_summary: dict[str, Any] | None = None
    pp_max_weights_bytes: float | None = None
    pp_max_kv_bytes: float | None = None
    if pp_deg > 1:
        total_l = max(1, int(round(float(symbols.get("L", 1.0)))))
        l_dense = int(round(float(symbols.get("L_dense", 0.0))))
        l_moe = int(round(float(symbols.get("L_moe", 0.0))))
        l_swa = int(round(float(symbols.get("L_swa", 0.0))))
        l_global = int(round(float(symbols.get("L_global", 0.0))))
        l_gdn = int(round(float(symbols.get("L_gdn", 0.0))))
        l_gqa = int(round(float(symbols.get("L_gqa", 0.0))))
        l_dsa = int(round(float(symbols.get("L_dsa", 0.0))))
        idx_freq = int(workload.raw_parameters.get("indexer_freq", 0) or 0)
        idx_offset = int(workload.raw_parameters.get("indexer_offset", 0) or 0)
        idx_ids = indexer_layer_ids(total_l, l_dsa, idx_freq, idx_offset)

        raw_pp_layers = workload.raw_parameters.get("pp_layers")
        if (isinstance(raw_pp_layers,
                       (list, tuple)) and len(raw_pp_layers) == pp_deg
                and sum(int(x) for x in raw_pp_layers) == total_l):
            stage_part = [int(x) for x in raw_pp_layers]
        else:
            stage_part = pp_default_partition(total_l, pp_deg)

        stage_ranges: list[range] = []
        cursor = 0
        for take in stage_part:
            stage_ranges.append(range(cursor, cursor + take))
            cursor += take

        # P2P handoff per stage boundary: hidden [bucket, D] + sparse [bucket, K_idx] int32
        b_global = float(symbols.get("B", 1.0))
        attn_dp = max(float(symbols.get("Attn_DP", symbols.get("DP", 1.0))),
                      1.0)
        pcp_deg = max(float(symbols.get("PCP", 1.0)), 1.0)
        s_act = (float(symbols.get("S_q", 1.0)) if workload.regime
                 in ("decode", "prefill") else float(symbols.get("S", 1.0)))
        if workload.regime == "training":
            dp_deg_pp = max(float(symbols.get("DP", 1.0)), 1.0)
            fsdp_deg_pp = max(float(symbols.get("FSDP", 1.0)), 1.0)
            ep_deg_pp = max(float(symbols.get("EP", 1.0)), 1.0)
            cp_deg_pp = max(float(symbols.get("CP", 1.0)), 1.0)
            default_bucket = ((b_global /
                               (dp_deg_pp * fsdp_deg_pp * ep_deg_pp)) *
                              (s_act / cp_deg_pp))
        else:
            default_bucket = (b_global / attn_dp) * (s_act / pcp_deg)
        bucket_tokens = float(
            workload.raw_parameters.get("pp_bucket_tokens") or default_bucket)
        per_tok_handoff = float(symbols.get("D", 0.0)) * float(
            symbols.get("bytes_act", 2.0))
        if l_dsa > 0 and float(symbols.get("K_idx", 0.0)) > 0:
            per_tok_handoff += float(symbols.get("K_idx", 0.0)) * 4.0
        handoff_bytes = bucket_tokens * per_tok_handoff
        bw_ici = float(symbols.get("BW_ICI", 0.0))
        handoff_bw_ns = handoff_bytes / bw_ici if bw_ici > 0 else 0.0
        include_lat = (conv.pricing_model == "roofline_with_link_latency"
                       or conv.ici_latency_us_per_hop is not None)
        handoff_lat_ns = (float(symbols.get("ICI_LATENCY_US", 0.0)) *
                          1000.0 if include_lat else 0.0)
        handoff_ns = handoff_bw_ns + handoff_lat_ns

        # Compute per-stage step_ns, weights_bytes, and kv_bytes
        emb_weight_bytes = 0.0
        has_tied_lm_head = False
        for rc, _ in raw_outputs:
            if rc.component_id in ("embedding/token_embedding",
                                   "token_embedding"):
                emb_weight_bytes = rc.weight_bytes
            if rc.component_id in ("head/lm_head",
                                   "lm_head") and rc.weight_bytes == 0.0:
                has_tied_lm_head = True

        stage_step_ns_list: list[float] = []
        stage_dp_ser_ns_list: list[float] = []
        stage_opt_ns_list: list[float] = []
        stage_non_once_ns_list: list[float] = []
        stage_non_dp_comm_ns_list: list[float] = []
        stage_dp_comm_ns_list: list[float] = []
        stage_weights_list: list[float] = []
        stage_kv_list: list[float] = []
        for s_idx, s_rng in enumerate(stage_ranges):
            s_ns = handoff_ns
            s_dp_ser = 0.0
            s_dp_comm = 0.0
            s_non_dp_comm = handoff_ns
            s_opt = 0.0
            s_layer_cm_tp = handoff_ns
            s_layer_fsdp = 0.0
            for mod in active_modules:
                sc = _stage_component_count(
                    mod.component_id,
                    mod.layer_count,
                    s_idx,
                    pp_deg,
                    s_rng,
                    total_l,
                    l_dense,
                    l_moe,
                    l_swa,
                    l_global,
                    l_gdn,
                    l_gqa,
                    idx_ids,
                )
                s_ns += float(sc) * mod.roofline_time_ns
                mod_dp_ser = (mod.dp_comm_time_ns if conv.comm_compute_overlap
                              in ("default",
                                  "none") else mod.exposed_dp_comm_time_ns)
                s_dp_ser += float(sc) * mod_dp_ser
                s_dp_comm += float(sc) * mod.dp_comm_time_ns
                s_non_dp_comm += float(sc) * (mod.tp_ep_comm_time_ns +
                                              mod.fsdp_comm_time_ns)
                if mod.component_id == "head/optimizer_step":
                    s_opt += float(sc) * mod.roofline_time_ns
                else:
                    s_layer_cm_tp += float(sc) * max(mod.compute_time_ns,
                                                     mod.memory_time_ns,
                                                     mod.tp_ep_comm_time_ns)
                s_layer_fsdp += float(sc) * mod.fsdp_comm_time_ns
            if (conv.comm_compute_overlap == "default"
                    and workload.regime == "training"):
                s_eff_ns = max(s_layer_cm_tp, s_layer_fsdp) + s_dp_ser + s_opt
            elif (conv.comm_compute_overlap == "none"
                  and workload.regime == "training"):
                s_eff_ns = s_ns + s_layer_fsdp + s_dp_ser
            else:
                s_eff_ns = s_ns
            stage_step_ns_list.append(s_eff_ns)
            stage_dp_ser_ns_list.append(s_dp_ser)
            stage_opt_ns_list.append(s_opt)
            stage_non_once_ns_list.append(
                max(0.0, s_eff_ns - (s_dp_ser + s_opt)))
            stage_non_dp_comm_ns_list.append(s_non_dp_comm)
            stage_dp_comm_ns_list.append(s_dp_comm)

            s_w = 0.0
            s_kv = 0.0
            for rc, _ in raw_outputs:
                if rc.layer_count <= 0:
                    continue
                rc_sc = _stage_component_count(
                    rc.component_id,
                    rc.layer_count,
                    s_idx,
                    pp_deg,
                    s_rng,
                    total_l,
                    l_dense,
                    l_moe,
                    l_swa,
                    l_global,
                    l_gdn,
                    l_gqa,
                    idx_ids,
                )
                s_w += float(rc_sc) * rc.weight_bytes
                s_kv += float(rc_sc) * rc.kv_cache_bytes
            if s_idx == pp_deg - 1 and has_tied_lm_head and emb_weight_bytes > 0.0:
                s_w += emb_weight_bytes
            stage_weights_list.append(s_w)
            stage_kv_list.append(s_kv)

        req_stage = workload.raw_parameters.get("pp_stage_index")
        if (isinstance(req_stage, int) and not isinstance(req_stage, bool)
                and 0 <= req_stage < pp_deg):
            chosen_stage = req_stage
        else:
            chosen_stage = max(
                range(pp_deg),
                key=lambda s: (stage_step_ns_list[s], stage_weights_list[s]),
            )

        chosen_rng = stage_ranges[chosen_stage]
        stage_active_modules: list[ComponentOutput] = []
        for mod in active_modules:
            sc = _stage_component_count(
                mod.component_id,
                mod.layer_count,
                chosen_stage,
                pp_deg,
                chosen_rng,
                total_l,
                l_dense,
                l_moe,
                l_swa,
                l_global,
                l_gdn,
                l_gqa,
                idx_ids,
            )
            if sc > 0:
                mod_copy = copy.deepcopy(mod)
                mod_copy.layer_count = sc
                stage_active_modules.append(mod_copy)

        if handoff_ns > 0 or handoff_bytes > 0:
            p2p_term = CommTerm(
                name="Pipeline Stage P2P Activation Handoff",
                collective_type="P2P",
                axis="PP",
                volume_formula=f"{bucket_tokens:g} * {per_tok_handoff:g}",
                substituted_formula=f"{bucket_tokens:g} * {per_tok_handoff:g}",
                raw_volume_bytes=handoff_bytes,
                effective_comm_bytes=handoff_bytes,
                pipe="BW_ICI",
                comm_group="pp",
                dtype=str(workload.raw_parameters.get("act_dtype", "bf16")),
                num_calls=1.0,
                bandwidth_time_ns=handoff_bw_ns,
                latency_time_ns=handoff_lat_ns,
                time_ns=handoff_ns,
            )
            stage_active_modules.append(
                ComponentOutput(
                    component_id="primitives/collective_op",
                    instance_id="pp_p2p_handoff",
                    name="Pipeline P2P Activation Handoff",
                    category="Communication",
                    regime=workload.regime,
                    layer_count_formula="1",
                    layer_count=1,
                    comm_terms=[p2p_term],
                    total_comm_bytes=handoff_bytes,
                    tp_ep_comm_time_ns=handoff_ns,
                    communication_time_ns=handoff_ns,
                    roofline_time_ns=handoff_ns,
                    bottleneck="Communication",
                ))
        active_modules = stage_active_modules
        tightest_hbm_stage = max(
            range(pp_deg),
            key=lambda s:
            (stage_weights_list[s] + stage_kv_list[s], stage_weights_list[s]),
        )
        pp_max_weights_bytes = stage_weights_list[tightest_hbm_stage]
        pp_max_kv_bytes = stage_kv_list[tightest_hbm_stage]
        bytes_per_gib_pp = float(2**30)
        pp_stages_summary = {
            "pp_degree": pp_deg,
            "stage_layers": stage_part,
            "bottleneck_stage": chosen_stage,
            "tightest_hbm_stage": tightest_hbm_stage,
            "handoff_time_ms": handoff_ns / 1e6,
            "stage_step_time_ms": [x / 1e6 for x in stage_step_ns_list],
            "stage_weights_gb":
            [x / bytes_per_gib_pp for x in stage_weights_list],
            "stage_kv_gb": [x / bytes_per_gib_pp for x in stage_kv_list],
        }

    # If comm_compute_overlap == "none", emit a dedicated serialized FSDP/DP
    # communication module or account for serialized comm time in the step rollup.
    serialized_fsdp_ns = 0.0
    if conv.comm_compute_overlap == "none":
        fsdp_comm_terms: list[CommTerm] = []
        for mod in active_modules:
            mod_serial_comm_ns = mod.fsdp_comm_time_ns + mod.dp_comm_time_ns
            if mod_serial_comm_ns > 0:
                serialized_fsdp_ns += float(
                    mod.layer_count) * mod_serial_comm_ns
                for ct in mod.comm_terms:
                    if ct.comm_group in ("fsdp", "dp") and ct.time_ns > 0:
                        scaled_ct = copy.deepcopy(ct)
                        scaled_ct.name = f"{mod.name} ({mod.layer_count}x) - {ct.name}"
                        scaled_ct.raw_volume_bytes *= mod.layer_count
                        scaled_ct.effective_comm_bytes *= mod.layer_count
                        scaled_ct.bandwidth_time_ns *= mod.layer_count
                        scaled_ct.latency_time_ns *= mod.layer_count
                        scaled_ct.time_ns *= mod.layer_count
                        fsdp_comm_terms.append(scaled_ct)

        if fsdp_comm_terms:
            fsdp_block = ComponentOutput(
                component_id="primitives/collective_op",
                instance_id="serialized_fsdp_comm",
                name="Serialized FSDP Collectives (AllGather + ReduceScatter)",
                category="Communication",
                regime=workload.regime,
                layer_count_formula="1",
                layer_count=1,
                comm_terms=fsdp_comm_terms,
                total_comm_bytes=sum(t.effective_comm_bytes
                                     for t in fsdp_comm_terms),
                fsdp_comm_time_ns=serialized_fsdp_ns,
                communication_time_ns=serialized_fsdp_ns,
                roofline_time_ns=serialized_fsdp_ns,
                bottleneck="Communication",
            )
            active_modules.append(fsdp_block)

    # Aggregate step totals across active modules
    total_flops = 0.0
    total_hbm_bytes = 0.0
    total_comm_bytes = 0.0
    total_compute_ns = 0.0
    total_memory_ns = 0.0
    total_comm_ns = 0.0
    total_step_ns = 0.0

    activations_peak_bytes = 0.0
    vmem_peak_bytes = 0.0

    for mod in active_modules:
        L = float(mod.layer_count)
        total_flops += L * mod.total_flops
        total_hbm_bytes += L * mod.total_hbm_bytes
        if mod.instance_id != "serialized_fsdp_comm":
            total_comm_bytes += L * mod.total_comm_bytes
        total_compute_ns += L * mod.compute_time_ns
        total_memory_ns += L * mod.memory_time_ns
        total_comm_ns += L * mod.communication_time_ns
        total_step_ns += L * mod.roofline_time_ns

        activations_peak_bytes += L * mod.activation_stash_bytes
        vmem_peak_bytes = max(vmem_peak_bytes, mod.vmem_peak_bytes)

    # Resident model weights and KV cache exist in HBM regardless of step_scope /
    # include_lm_head / count_norm_ops step-timing filters.
    model_weights_bytes = 0.0
    kv_cache_bytes = 0.0
    if pp_max_weights_bytes is not None and pp_max_kv_bytes is not None:
        model_weights_bytes = pp_max_weights_bytes
        kv_cache_bytes = pp_max_kv_bytes
    else:
        for raw_comp, _ in raw_outputs:
            if raw_comp.layer_count > 0:
                raw_l = float(raw_comp.layer_count)
                model_weights_bytes += raw_l * raw_comp.weight_bytes
                kv_cache_bytes += raw_l * raw_comp.kv_cache_bytes

    # Layer-window overlap mode ("default"): FSDP comm overlaps with layer
    # compute/memory, while end-of-step DP gradient AllReduce runs after backward.
    # In per_pass_module / per_module modes, exposed_dp_comm_time_ns tracks the
    # non-overlapped DP AllReduce time (both DCN and exposed ICI) so GA / PP
    # scaling counts it once per optimizer step.
    total_dp_comm_ns = sum(
        float(m.layer_count) * m.dp_comm_time_ns for m in active_modules
        if m.instance_id != "serialized_fsdp_comm")
    if conv.comm_compute_overlap in ("default", "none"):
        dp_serialized_ns = total_dp_comm_ns
    else:
        dp_serialized_ns = sum(
            float(m.layer_count) * m.exposed_dp_comm_time_ns
            for m in active_modules if m.instance_id != "serialized_fsdp_comm")
    optimizer_step_ns = sum(
        float(m.layer_count) * m.roofline_time_ns for m in active_modules
        if m.component_id == "head/optimizer_step")
    if conv.comm_compute_overlap == "default" and workload.regime == "training":
        # Recompute step envelope at the layer window level for multi-layer blocks
        layer_compute_mem_tp_ns = sum(
            float(m.layer_count) *
            max(m.compute_time_ns, m.memory_time_ns, m.tp_ep_comm_time_ns)
            for m in active_modules if m.component_id != "head/optimizer_step")
        layer_fsdp_ns = sum(
            float(m.layer_count) * m.fsdp_comm_time_ns for m in active_modules)
        layer_dp_ns = total_dp_comm_ns
        total_step_ns = (max(layer_compute_mem_tp_ns, layer_fsdp_ns) +
                         layer_dp_ns + optimizer_step_ns)

    # Capture single-stage step time before PP pipeline aggregation so
    # compute_megakernel_roofline compares like-for-like against base_modules
    # (which represent the chosen PP stage when pp_deg > 1).
    stage_step_ns = total_step_ns

    # In training with PP > 1, a single microbatch traverses all PP stages
    # sequentially (sum of per-stage non-once times) plus once-per-step DP
    # AllReduce and optimizer_step. This is independent of pp_stage_index, and
    # the fill/drain bubble across the other (PP - 1) stages is emitted as an
    # explicit module so report tables sum to 100%.
    if workload.regime == "training" and pp_deg > 1 and pp_stages_summary is not None:
        pipeline_non_once_ns = sum(stage_non_once_ns_list)
        bottleneck_stage_idx = max(range(pp_deg),
                                   key=lambda s: stage_non_once_ns_list[s])
        bottleneck_stage_non_once_ns = stage_non_once_ns_list[
            bottleneck_stage_idx]
        pipeline_dp_ser_ns = max(stage_dp_ser_ns_list)
        pipeline_opt_ns = max(stage_opt_ns_list)
        pipeline_once_ns = pipeline_dp_ser_ns + pipeline_opt_ns
        pipeline_total_ns = pipeline_non_once_ns + pipeline_once_ns
        bubble_ns = max(0.0, pipeline_total_ns - total_step_ns)
        if bubble_ns > 0.0:
            active_modules.append(
                ComponentOutput(
                    component_id="primitives/pipeline_bubble",
                    instance_id="pp_pipeline_bubble",
                    name=(f"Pipeline Fill/Drain Bubble"
                          f" ({pp_deg - 1} other stages)"),
                    category="Communication",
                    regime=workload.regime,
                    layer_count_formula="1",
                    layer_count=1,
                    roofline_time_ns=bubble_ns,
                    bottleneck="Communication",
                ))
        dp_serialized_ns = pipeline_dp_ser_ns
        optimizer_step_ns = pipeline_opt_ns
        total_step_ns = pipeline_total_ns
        pp_stages_summary["pipeline_bubble_factor"] = (
            pipeline_total_ns / stage_step_ns_list[chosen_stage]
            if stage_step_ns_list[chosen_stage] > 0.0 else float(pp_deg))
        pp_stages_summary["bottleneck_stage_non_once_ms"] = (
            bottleneck_stage_non_once_ns / 1e6)
        pp_stages_summary["pipeline_once_per_step_ms"] = (pipeline_once_ns /
                                                          1e6)
        pp_stages_summary["pipeline_non_dp_comm_ms"] = (
            sum(stage_non_dp_comm_ns_list) / 1e6)
        pp_stages_summary["bottleneck_stage_non_dp_comm_ms"] = (
            stage_non_dp_comm_ns_list[bottleneck_stage_idx] / 1e6)
        pp_stages_summary["pipeline_dp_comm_ms"] = (
            max(stage_dp_comm_ns_list) / 1e6)

    # Support multi-step Diffusion denoising loop (num_denoising_steps > 1)
    denoising_steps = max(int(symbols.get("num_denoising_steps", 1)), 1)
    single_step_time_ms = total_step_ns / 1e6
    total_step_time_ms = single_step_time_ms * denoising_steps

    # Compute MegaKernel Roofline (excluding synthetic serialized_fsdp_comm and
    # pp_pipeline_bubble wrappers to avoid double-counting comm)
    base_modules = [
        m for m in active_modules
        if m.instance_id not in ("serialized_fsdp_comm", "pp_pipeline_bubble")
    ]
    megakernel_summary = compute_megakernel_roofline(
        modules=base_modules,
        regime=workload.regime,
        symbols=symbols,
        standard_step_time_ms=stage_step_ns / 1e6,
    )
    megakernel_summary["per_kernel_step_time_ms"] = stage_step_ns / 1e6
    if denoising_steps > 1:
        megakernel_summary["denoising_steps"] = denoising_steps
        megakernel_summary["total_generation_time_ms"] = (
            megakernel_summary["unavoidable_memory"]["step_time_ms"] *
            denoising_steps)

    # Overall bottleneck classification
    if total_compute_ns >= total_memory_ns and total_compute_ns >= total_comm_ns:
        overall_bottleneck = "Compute"
    elif total_memory_ns >= total_comm_ns:
        overall_bottleneck = "HBM Memory"
    else:
        overall_bottleneck = "Communication"

    # Throughput calculation (tokens/sec)
    batch_size = float(symbols.get("B", 1.0))
    seq_tokens = (float(symbols.get("S_q", symbols.get("S", 1.0)))
                  if workload.regime in ("decode", "prefill") else float(
                      symbols.get("S", 1.0)))
    tokens_per_step = batch_size * seq_tokens
    throughput_tok_s = ((tokens_per_step / (total_step_time_ms / 1000.0))
                        if total_step_time_ms > 0 else 0.0)

    # HBM & VMEM Capacity Budget
    # In training, account for gradients + optimizer states (+ optional master weights)
    # and peak single-layer transient activation working set.
    grad_bytes = 0.0
    opt_state_bytes = 0.0
    transient_buffers_bytes = 0.0
    if workload.regime == "training":
        # Standard AdamW state: m (4B) + v (4B) + optional fp32 master weight (4B) + grad
        opt_bytes_per_elem = 8.0 + (4.0 if conv.separate_master_weight_copy
                                    else 0.0)
        bytes_w = float(symbols.get("bytes_weight", 2.0))
        bytes_g = float(symbols.get("bytes_grad", 2.0))
        base_sharded_weight_bytes = model_weights_bytes
        param_elems = base_sharded_weight_bytes / bytes_w if bytes_w > 0 else 0.0
        grad_bytes = param_elems * bytes_g
        opt_state_bytes = param_elems * opt_bytes_per_elem

        # Single-layer peak transient activation buffer during fwd/remat/bwd
        # (one active FFN/MoE intermediate buffer or active LM-head logits buffer).
        tp_deg = max(float(symbols.get("TP", 1.0)), 1.0)
        ep_deg = max(float(symbols.get("EP", 1.0)), 1.0)
        dp_deg = max(float(symbols.get("DP", 1.0)), 1.0)
        fsdp_deg = max(float(symbols.get("FSDP", 1.0)), 1.0)
        cp_deg = max(float(symbols.get("CP", 1.0)), 1.0)
        bytes_a = float(symbols.get("bytes_act", 2.0))
        b_non_routed = batch_size / (dp_deg * ep_deg * fsdp_deg * cp_deg)
        b_routed = batch_size / (dp_deg * fsdp_deg * cp_deg)

        transient_candidates: list[float] = [0.0]
        active_comp_ids = {m.component_id for m in active_modules}
        if "ffn/dense_ffn" in active_comp_ids:
            f_dim = float(symbols.get("F", 0.0))
            transient_candidates.append(b_non_routed * seq_tokens *
                                        (3.0 * f_dim / tp_deg) * bytes_a)
        if "ffn/moe" in active_comp_ids or "ffn/latent_moe" in active_comp_ids:
            k_exp = float(symbols.get("K", 0.0))
            f_exp = float(symbols.get("F_expert", 0.0))
            e_sh = float(symbols.get("E_shared", 0.0))
            f_sh = float(symbols.get("F_shared", 0.0))
            transient_candidates.append(
                seq_tokens * 3.0 *
                (b_routed * k_exp * f_exp /
                 (ep_deg * tp_deg) + b_non_routed * e_sh * f_sh / tp_deg) *
                bytes_a)
        if "head/lm_head" in active_comp_ids:
            v_dim = float(symbols.get("V", 0.0))
            # ASSUMPTION: fwd logits + bwd dLogits buffer (2 x bytes_act / 1 x fp32)
            transient_candidates.append(b_non_routed * seq_tokens *
                                        (2.0 * v_dim / tp_deg) * bytes_a)
        peak_train_transient = max(transient_candidates)
        # In 1F1B pipeline parallelism with multiple microbatches, stage 0 must
        # keep up to min(PP, num_microbatches) microbatches' stashed activations
        # resident simultaneously (the single-layer transient buffer is only
        # needed for the currently executing microbatch).
        num_microbatches = max(1, int(symbols.get("num_microbatches", 1)))
        if pp_deg > 1 and num_microbatches > 1:
            activations_peak_bytes *= float(min(pp_deg, num_microbatches))
        activations_peak_bytes += peak_train_transient

        per_layer_unsharded_weight_bytes = 0.0
        for raw_comp, _ in raw_outputs:
            if raw_comp.layer_count > 1:
                per_layer_unsharded_weight_bytes += raw_comp.weight_bytes * fsdp_deg
        if per_layer_unsharded_weight_bytes == 0.0:
            per_layer_unsharded_weight_bytes = max(
                (rc.weight_bytes * fsdp_deg
                 for rc, _ in raw_outputs if rc.layer_count > 0),
                default=0.0,
            )
        fsdp_buffer_bytes = ((float(conv.fsdp_prefetch_buffers) *
                              per_layer_unsharded_weight_bytes) if
                             (fsdp_deg > 1.0
                              and conv.fsdp_prefetch_buffers > 0) else 0.0)
        model_weights_bytes += fsdp_buffer_bytes
        transient_buffers_bytes = fsdp_buffer_bytes + peak_train_transient
    elif workload.regime == "decode":
        ep_deg = max(float(symbols.get("EP", 1.0)), 1.0)
        tp_deg = max(float(symbols.get("TP", 1.0)), 1.0)
        attn_dp_deg = max(
            float(symbols.get("Attn_DP", symbols.get("DP", 1.0))), 1.0)
        d_dim = float(symbols.get("D", 0.0))
        f_dim = float(symbols.get("F", 0.0))
        v_dim = float(symbols.get("V", 0.0))
        bytes_a = float(symbols.get("bytes_act", 2.0))
        raw_comp_ids = {
            rc.component_id
            for rc, _ in raw_outputs if rc.layer_count > 0
        }
        if ep_deg > 1.0 and ("ffn/moe" in raw_comp_ids
                             or "ffn/latent_moe" in raw_comp_ids):
            bytes_disp = float(symbols.get("bytes_ep_dispatch", bytes_a))
            # ASSUMPTION: BF16 (2 B) EP combine buffer default when unspecified.
            bytes_comb = float(symbols.get("bytes_ep_combine", 2.0))
            decode_transient_bytes = (batch_size * seq_tokens *
                                      (d_dim / tp_deg) *
                                      (bytes_disp + bytes_comb))
        elif conv.tp_logits_all_gather and v_dim > 0.0:
            decode_transient_bytes = ((batch_size / attn_dp_deg) * seq_tokens *
                                      v_dim * bytes_a)
        elif f_dim > 0.0:
            # ASSUMPTION: single-layer gated FFN intermediate working buffer in
            # >=2-byte (BF16) precision.
            decode_transient_bytes = ((batch_size / attn_dp_deg) * seq_tokens *
                                      (2.0 * f_dim / tp_deg) *
                                      max(bytes_a, 2.0))
        else:
            decode_transient_bytes = 0.0
        activations_peak_bytes += decode_transient_bytes
        transient_buffers_bytes = decode_transient_bytes

    optimizer_and_grad_bytes = grad_bytes + opt_state_bytes

    # Unit convention (see SOURCES.md): HBM_CAPACITY_GB holds GiB (2**30 bytes)
    # and
    # VMEM_CAPACITY_MB holds MiB (2**20 bytes), matching the published TPU specs.
    # The *_gb / *_mb budget fields below are therefore expressed in GiB / MiB.
    bytes_per_gib = float(2**30)
    bytes_per_mib = float(2**20)
    weights_only_gb = model_weights_bytes / bytes_per_gib
    gradients_gb = grad_bytes / bytes_per_gib
    optimizer_states_gb = opt_state_bytes / bytes_per_gib
    model_weights_gb = (model_weights_bytes +
                        optimizer_and_grad_bytes) / bytes_per_gib
    kv_cache_gb = kv_cache_bytes / bytes_per_gib
    activations_peak_gb = activations_peak_bytes / bytes_per_gib
    total_required_gb = model_weights_gb + kv_cache_gb + activations_peak_gb
    hw_hbm_cap_gb = float(symbols["HBM_CAPACITY_GB"])
    hw_vmem_cap_mb = float(symbols["VMEM_CAPACITY_MB"])
    vmem_peak_mb = vmem_peak_bytes / bytes_per_mib

    hw_units = {
        "Peak_MXU_BF16": "TFLOP/s",
        "Peak_MXU_FP8": "TFLOP/s",
        "Peak_VPU": "TFLOP/s",
        "Peak_VPU_BF16": "TFLOP/s",
        "Peak_VPU_FP32": "TFLOP/s",
        "BW_HBM": "GB/s",
        "BW_VMEM": "GB/s",
        "BW_ICI": "GB/s",
        "BW_ICI_FLAT": "GB/s",
        "BW_D2D": "GB/s",
        "BW_DCN": "GB/s",
        "HBM_CAPACITY_GB": "GiB",
        "VMEM_CAPACITY_MB": "MiB",
        "ICI_LATENCY_US": "us",
        "ICI_AXES": "",
        "ICI_DIRECTIONS_PER_AXIS": "",
        "ICI_LINK_SHARING": "",
        "devices_per_chip": "",
        "tensor_cores_per_chip": "",
        "MXU_DIM": "",
    }
    overridden_by_conv: set[str] = set()
    if conv.peak_bf16_tflops_per_chip is not None:
        overridden_by_conv.add("Peak_MXU_BF16")
        overridden_by_conv.add("Peak_MXU_FP8")
    if conv.peak_fp8_tflops_per_chip is not None:
        overridden_by_conv.add("Peak_MXU_FP8")
    if conv.peak_vpu_bf16_tflops_per_chip is not None:
        overridden_by_conv.add("Peak_VPU_BF16")
        overridden_by_conv.add("Peak_VPU")
    if conv.peak_vpu_fp32_tflops_per_chip is not None:
        overridden_by_conv.add("Peak_VPU_FP32")
    if conv.hbm_bw_gbs_per_chip is not None:
        overridden_by_conv.add("BW_HBM")
    if conv.ici_link_bw_gbs_per_direction is not None:
        overridden_by_conv.add("BW_ICI")
    if conv.core_to_core_bw_gbs is not None:
        overridden_by_conv.add("BW_D2D")
    if conv.ici_latency_us_per_hop is not None:
        overridden_by_conv.add("ICI_LATENCY_US")

    hardware_assumptions = [
        {
            "symbol": k,
            "value": symbols[k],
            "unit": hw_units.get(k, ""),
            "basis": src,
        } for k, src in sorted((workload.hw_sources or {}).items())
        if src.startswith("A") and k in symbols and k not in overridden_by_conv
    ]

    hw_keys = {
        "Peak_MXU_BF16",
        "Peak_MXU_FP8",
        "Peak_VPU",
        "Peak_VPU_BF16",
        "Peak_VPU_FP32",
        "BW_HBM",
        "BW_VMEM",
        "BW_ICI",
        "BW_ICI_FLAT",
        "BW_D2D",
        "BW_DCN",
        "HBM_CAPACITY_GB",
        "VMEM_CAPACITY_MB",
        "ICI_AXES",
        "ICI_DIRECTIONS_PER_AXIS",
        "ICI_LINK_SHARING",
        "ICI_LATENCY_US",
        "devices_per_chip",
        "tensor_cores_per_chip",
        "MXU_DIM",
    }
    exec_keys = {
        "B",
        "S",
        "S_q",
        "ISL",
        "TP",
        "EP",
        "FSDP",
        "DP",
        "Attn_DP",
        "CP",
        "PCP",
        "DCP",
        "PP",
        "num_microbatches",
        "kv_prefix",
        "N_devices",
        "CFG",
        "num_denoising_steps",
        "bytes_weight",
        "bytes_weight_read",
        "bytes_routed_weight",
        "bytes_routed_weight_read",
        "bytes_router_weight",
        "bytes_router_weight_read",
        "bytes_act",
        "bytes_kv",
        "bytes_kv_write",
        "bytes_attn_qk",
        "bytes_grad",
        "bytes_fsdp_ag",
        "bytes_fsdp_rs",
        "bytes_ep_dispatch",
        "bytes_ep_combine",
        "bytes_tp_rs",
        "bytes_tp_ag",
        "bytes_linear_state",
    }

    hw_param_list = [{
        "symbol": k,
        "value": symbols[k]
    } for k in sorted(symbols) if k in hw_keys]
    exec_param_list = [{
        "symbol": k,
        "value": symbols[k]
    } for k in sorted(symbols) if k in exec_keys]
    model_param_list = [{
        "symbol": k,
        "value": symbols[k]
    } for k in sorted(symbols) if k not in hw_keys and k not in exec_keys]

    return {
        "schema_version": "2.0.0",
        "metadata": {
            "model_name": workload.model_name,
            "hardware_name": workload.hardware_name,
            "regime": workload.regime,
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "applied_conventions": conv.to_summary_dict(),
        },
        "parameters": {
            "model": model_param_list,
            "execution": exec_param_list,
            "hardware": hw_param_list,
        },
        "modules": [_serialize_component_output(m) for m in active_modules],
        "summary": {
            "total_flops":
            total_flops * denoising_steps,
            "total_hbm_bytes":
            total_hbm_bytes * denoising_steps,
            "total_comm_bytes":
            total_comm_bytes * denoising_steps,
            "total_compute_time_ms":
            (total_compute_ns / 1e6) * denoising_steps,
            "total_memory_time_ms": (total_memory_ns / 1e6) * denoising_steps,
            "total_comm_time_ms": (total_comm_ns / 1e6) * denoising_steps,
            "total_dp_comm_time_ms":
            (total_dp_comm_ns / 1e6) * denoising_steps,
            "dp_serialized_comm_time_ms":
            (dp_serialized_ns / 1e6) * denoising_steps,
            "optimizer_step_time_ms":
            (optimizer_step_ns / 1e6) * denoising_steps,
            "single_step_time_ms":
            single_step_time_ms,
            "denoising_steps":
            denoising_steps,
            "total_step_time_ms":
            total_step_time_ms,
            "throughput_tokens_per_sec":
            throughput_tok_s,
            "overall_bottleneck":
            overall_bottleneck,
            "megakernel":
            megakernel_summary,
            **({
                "pp_stages": pp_stages_summary
            } if pp_stages_summary is not None else {}),
        },
        "hbm_budget": {
            "model_weights_gb": model_weights_gb,
            "weights_only_gb": weights_only_gb,
            "gradients_gb": gradients_gb,
            "optimizer_states_gb": optimizer_states_gb,
            "transient_buffers_gb": transient_buffers_bytes / bytes_per_gib,
            "kv_cache_gb": kv_cache_gb,
            "activations_peak_gb": activations_peak_gb,
            "total_required_gb": total_required_gb,
            "hardware_capacity_gb": hw_hbm_cap_gb,
            "fits_in_hbm": total_required_gb <= hw_hbm_cap_gb,
        },
        "vmem_budget": {
            "peak_working_set_mb": vmem_peak_mb,
            "hardware_capacity_mb": hw_vmem_cap_mb,
            "fits_in_vmem": vmem_peak_mb <= hw_vmem_cap_mb,
        },
        "hardware_assumptions": hardware_assumptions,
    }

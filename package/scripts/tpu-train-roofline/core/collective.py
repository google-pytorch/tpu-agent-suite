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
"""Clean-room alpha-beta collective communication estimator for analytic_roofline."""

from __future__ import annotations

from core.conventions import ModelingConventions
from core.types import CommTerm


def _d2d_ring_factor(collective_type: str) -> float:
    """Ring volume factor for a 2-device (D2D) step: (N-1)/N or 2(N-1)/N, N = 2."""
    return 1.0 if collective_type == "AllReduce" else 0.5


def _ici_link_sharing(symbols: dict[str, float | int]) -> float:
    """Number of devices sharing one chip's ICI links (1 when not specified)."""
    if "ICI_LINK_SHARING" not in symbols:
        return 1.0
    return max(float(symbols["ICI_LINK_SHARING"]), 1.0)


def comm_time_split_ns(term: CommTerm) -> tuple[float, float]:
    """Returns ``(ici_bw_ns, ici_latency_ns)`` from an evaluated ``CommTerm``."""
    return (float(term.bandwidth_time_ns), float(term.latency_time_ns))


def evaluate_comm_term(
    term: CommTerm,
    symbols: dict[str, float | int],
    conventions: ModelingConventions,
) -> CommTerm:
    """Evaluates a ``CommTerm`` against ``symbols`` and ``conventions``."""
    from core.evaluator import eval_formula, substitute_formula

    raw_vol = eval_formula(term.volume_formula, symbols)
    term.raw_volume_bytes = raw_vol * term.num_calls
    term.substituted_formula = substitute_formula(term.volume_formula, symbols)

    axis_deg = float(symbols.get(term.axis, 1.0))
    if axis_deg <= 1.0 or raw_vol <= 0.0:
        term.effective_comm_bytes = 0.0
        term.bandwidth_time_ns = 0.0
        term.latency_time_ns = 0.0
        term.time_ns = 0.0
        return term

    # Determine ring / torus scaling factor
    # ASSUMPTION: Standard ring collective volume factor (N-1)/N
    # (AllGather/ReduceScatter/AllToAll)
    # and 2*(N-1)/N (AllReduce).
    if term.collective_type == "P2P":
        ring_factor = 1.0
    elif term.collective_type == "AllReduce":
        ring_factor = 2.0 * (axis_deg - 1.0) / axis_deg
    else:
        ring_factor = (axis_deg - 1.0) / axis_deg

    # Determine effective bandwidth and axis count based on ici_bandwidth_model
    if term.collective_type == "P2P":
        bw_p2p = float(symbols[term.pipe] if term.pipe in
                       symbols else symbols["BW_ICI"])
        eff_bytes = term.raw_volume_bytes
        bw_time_ns = eff_bytes / bw_p2p if bw_p2p > 0 else 0.0
    elif (conventions.ici_bandwidth_model == "flat_per_device"
          or term.pipe == "BW_ICI_FLAT"):
        if "BW_ICI_FLAT" in symbols:
            bw_gbs = float(symbols["BW_ICI_FLAT"])
        else:
            bw_gbs = float(symbols["BW_ICI"])
        # In flat_per_device mode, ring_factor applies over the flat per-device bandwidth
        eff_bytes = term.raw_volume_bytes * ring_factor
        bw_time_ns = eff_bytes / bw_gbs if bw_gbs > 0 else 0.0
    elif term.pipe == "BW_D2D":
        bw_gbs = float(symbols["BW_D2D"])
        # D2D is a 2-device (two dies / TensorCores per package) ring step, so the
        # standard ring volume factor with N = 2 applies: (N-1)/N = 0.5 for
        # AllGather/ReduceScatter/AllToAll and 2*(N-1)/N = 1.0 for AllReduce. Each
        # die sends over its own one-way D2D direction concurrently (full duplex).
        eff_bytes = term.raw_volume_bytes * _d2d_ring_factor(
            term.collective_type)
        bw_time_ns = eff_bytes / bw_gbs if bw_gbs > 0 else 0.0
    elif term.pipe == "BW_DCN":
        bw_gbs = float(symbols["BW_DCN"])
        # BW_DCN in hardware presets is already per-device DCN egress bandwidth.
        eff_bytes = term.raw_volume_bytes * ring_factor
        bw_time_ns = eff_bytes / bw_gbs if bw_gbs > 0 else 0.0
    else:
        bw_link = float(symbols[term.pipe] if term.pipe in
                        symbols else symbols["BW_ICI"])
        num_axes = float(symbols[f"{term.axis}_axes"] if f"{term.axis}_axes" in
                         symbols else symbols["ICI_AXES"])
        num_axes = max(num_axes, 1.0)
        # ASSUMPTION: a bidirectional ring is run on every active torus axis
        # concurrently, so per-device egress = BW_ICI x directions x axes.
        bidir_factor = float(symbols["ICI_DIRECTIONS_PER_AXIS"])
        eff_bw_gbs = bw_link * bidir_factor * num_axes
        # BW_ICI is the bandwidth of one physical link, shared by the
        # ICI_LINK_SHARING devices on a chip (2 TensorCores per TPU7x chip [CT-7x]:
        # 6 x 100 GB/s / 2 = 300 GB/s one-way egress per TensorCore). Hierarchical
        # FSDP (fsdp_core_to_core_phase) moves one copy per chip over ICI and fans
        # it out over D2D, so the FSDP ICI phase is not shared.
        c_share = _ici_link_sharing(symbols)
        if not (term.axis == "FSDP" and conventions.fsdp_core_to_core_phase):
            eff_bw_gbs /= c_share
        has_d2d = "BW_D2D" in symbols and float(symbols["BW_D2D"]) > 0.0
        if term.axis == "EP" and c_share > 1.0 and axis_deg >= c_share and has_d2d:
            bw_d2d = float(symbols["BW_D2D"])
            # Hierarchical 2-stage EP collective on multi-core packages (e.g., 2
            # TensorCores per TPU7x chip [CT-7x]): inter-chip peer traffic traverses
            # ICI while intra-package peer traffic traverses D2D, preserving total
            # ring/all-to-all volume (EP - 1) / EP (or 2 * (EP - 1) / EP).
            n_chips = axis_deg / c_share
            if term.collective_type == "AllToAll":
                ici_factor = max(axis_deg - c_share, 0.0) / axis_deg
                d2d_factor = (c_share - 1.0) / axis_deg
            elif term.collective_type == "AllReduce":
                ici_factor = 2.0 * max(n_chips - 1.0, 0.0) / axis_deg
                d2d_factor = 2.0 * (c_share - 1.0) / c_share
            else:
                ici_factor = max(n_chips - 1.0, 0.0) / axis_deg
                d2d_factor = (c_share - 1.0) / c_share
            ici_bytes = term.raw_volume_bytes * ici_factor
            d2d_bytes = term.raw_volume_bytes * d2d_factor
            eff_bytes = ici_bytes + d2d_bytes
            bw_time_ns = (ici_bytes / eff_bw_gbs
                          if eff_bw_gbs > 0 else 0.0) + (d2d_bytes / bw_d2d)
        else:
            eff_bytes = term.raw_volume_bytes * ring_factor
            bw_time_ns = eff_bytes / eff_bw_gbs if eff_bw_gbs > 0 else 0.0

    # Add optional intra-chip core-to-core (D2D) phase for hierarchical FSDP when enabled
    # on multi-core presets that define a positive BW_D2D.
    has_d2d_bw = "BW_D2D" in symbols and float(symbols["BW_D2D"]) > 0.0
    if (term.axis == "FSDP" and conventions.fsdp_core_to_core_phase
            and term.pipe != "BW_D2D" and has_d2d_bw):
        d2d_bytes = term.raw_volume_bytes * _d2d_ring_factor(
            term.collective_type)
        eff_bytes += d2d_bytes
        bw_d2d = float(symbols["BW_D2D"])
        # Intra-chip phase is a 2-device ring step: (N-1)/N volume with N = 2
        # (see _d2d_ring_factor).
        bw_time_ns += d2d_bytes / bw_d2d

    # Hop latency when pricing_model == "roofline_with_link_latency"
    latency_ns = 0.0
    if conventions.pricing_model == "roofline_with_link_latency":
        hop_us = (conventions.ici_latency_us_per_hop
                  if conventions.ici_latency_us_per_hop is not None else float(
                      symbols["ICI_LATENCY_US"]))
        if term.collective_type == "P2P":
            hops = 1.0 * term.num_calls
        elif (term.axis == "EP"
              and conventions.ep_dispatch_collective == "hierarchical_ag"
              and _ici_link_sharing(symbols) > 1.0
              and axis_deg >= _ici_link_sharing(symbols)):
            c_share = _ici_link_sharing(symbols)
            n_chips = max(axis_deg / c_share, 1.0)
            hops = (max(n_chips - 1.0, 0.0) +
                    max(c_share - 1.0, 0.0)) * term.num_calls
        else:
            hops = max(axis_deg - 1.0, 1.0) * term.num_calls
        latency_ns = hops * hop_us * 1000.0

    term.effective_comm_bytes = eff_bytes
    term.bandwidth_time_ns = bw_time_ns
    term.latency_time_ns = latency_ns
    term.time_ns = bw_time_ns + latency_ns
    return term

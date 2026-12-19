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

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, NamedTuple

from core.conventions import ModelingConventions
from core.types import CommTerm


def _iter_active_all_to_all_axes(
    dims: Sequence[int],
    full_axis: int | None = None,
    torus_axes: Sequence[bool] | None = None,
) -> Iterator[tuple[int, bool]]:
    """Yields ``(side, is_torus)`` for each active axis (``side > 1``)."""
    if torus_axes is not None and len(torus_axes) != len(dims):
        raise ValueError(
            f"torus_axes length ({len(torus_axes)}) must match dims ({len(dims)})"
        )
    for idx, raw_d in enumerate(dims):
        side = int(raw_d)
        if side <= 1:
            continue
        is_torus = (bool(torus_axes[idx]) if torus_axes is not None else
                    (side > 2 and (full_axis is None or side >= full_axis)))
        yield (side, is_torus)


def all_to_all_bisection_factor(
    dims: Sequence[int],
    full_axis: int | None = None,
    *,
    torus_axes: Sequence[bool] | None = None,
) -> float:
    """Returns the per-chip AllToAll bisection load factor (in V_chip / BW_ICI).

    For each active chip axis of length ``L > 1``:
    - Wraparound torus axis (``torus_axes[i]`` when given, else
      ``full_axis is None`` or ``L >= full_axis``): 2 unidirectional links
      cross the bisection cut, so the load per link is
      ``(L^2 - (L % 2)) / (8 * L)`` (equals ``L / 8`` for even ``L``).
    - Open mesh axis: 1 unidirectional link crosses the bisection cut, so the
      load per link is ``(L^2 - (L % 2)) / (4 * L)`` (equals ``L / 4`` for
      even ``L``).

    Returns the bottleneck (maximum) across active axes, or ``0.0`` for a
    single-chip group.
    """
    loads = [
        (side * side - (side % 2)) / (4.0 * side * (2.0 if is_torus else 1.0))
        for side, is_torus in _iter_active_all_to_all_axes(
            dims, full_axis, torus_axes)
    ]
    return max(loads) if loads else 0.0


def all_to_all_diameter_hops(
    dims: Sequence[int],
    full_axis: int | None = None,
    *,
    torus_axes: Sequence[bool] | None = None,
) -> float:
    """Returns the chip-level Manhattan diameter (max hops) of a mesh/torus."""
    return sum(
        (float(side // 2) if is_torus else float(side - 1)
         for side, is_torus in _iter_active_all_to_all_axes(
             dims, full_axis, torus_axes)),
        0.0,
    )


def _symmetric_axes_and_side(
    n_chips: float,
    num_axes: float,
    bidir_factor: float,
    *,
    full_axis: float | None = None,
    slice_chips: float | None = None,
) -> tuple[float, float, float]:
    """Returns ``(eff_axes, side, eff_bidir)`` for symmetric mesh/torus fallback."""
    if n_chips <= 1.0:
        return (0.0, 1.0, 1.0)
    # A group of n_chips cannot span more than floor(log2(n_chips)) active axes.
    eff_axes = min(max(num_axes, 1.0), max(1.0,
                                           math.floor(math.log2(n_chips))))
    side = n_chips**(1.0 / eff_axes)
    # A length-2 axis cannot wrap around, and a sub-slice shorter than the
    # hardware torus minimum or the per-pod physical axis length is an open mesh.
    is_open_mesh = side <= 2.0 + 1e-9
    if full_axis is not None and side < full_axis - 1e-9:
        is_open_mesh = True
    if (slice_chips is not None and slice_chips > 1.0
            and n_chips < slice_chips - 1e-9):
        phys_side = slice_chips**(1.0 / max(num_axes, 1.0))
        if side < phys_side - 1e-9:
            is_open_mesh = True
    eff_bidir = 1.0 if is_open_mesh else bidir_factor
    return (eff_axes, side, eff_bidir)


def _symmetric_all_to_all_bisection_factor(
    n_chips: float,
    num_axes: float,
    bidir_factor: float,
    *,
    full_axis: float | None = None,
    slice_chips: float | None = None,
) -> float:
    """Symmetric-mesh fallback bisection factor when exact chip dims are absent."""
    if n_chips <= 1.0 or bidir_factor <= 0.0:
        return 0.0
    _, side, eff_bidir = _symmetric_axes_and_side(
        n_chips,
        num_axes,
        bidir_factor,
        full_axis=full_axis,
        slice_chips=slice_chips,
    )
    if eff_bidir <= 0.0:
        return 0.0
    rounded = int(round(side))
    if abs(side - rounded) < 1e-9 and rounded >= 2 and (rounded % 2 == 1):
        return (rounded * rounded - 1.0) / (4.0 * rounded * eff_bidir)
    return side / (4.0 * eff_bidir)


def _symmetric_all_to_all_diameter_hops(
    n_chips: float,
    num_axes: float,
    bidir_factor: float,
    *,
    full_axis: float | None = None,
    slice_chips: float | None = None,
) -> float:
    """Symmetric-mesh fallback diameter (max chip hops) when exact dims are absent."""
    if n_chips <= 1.0:
        return 0.0
    eff_axes, side, eff_bidir = _symmetric_axes_and_side(
        n_chips,
        num_axes,
        bidir_factor,
        full_axis=full_axis,
        slice_chips=slice_chips,
    )
    rounded = int(round(side))
    torus_hops = (float(rounded // 2) if abs(side - rounded) < 1e-9 else side /
                  2.0)
    torus_frac = min(max(eff_bidir - 1.0, 0.0), 1.0)
    per_axis_hops = torus_frac * torus_hops + (1.0 - torus_frac) * max(
        side - 1.0, 1.0)
    return eff_axes * per_axis_hops


def _ep_intra_chip_share(symbols: dict[str, float | int]) -> float:
    """Number of EP ranks co-located on one physical chip."""
    c_share = _ici_link_sharing(symbols)
    if c_share <= 1.0:
        return 1.0
    expert_tp = max(float(symbols.get("Expert_TP", symbols.get("TP", 1.0))),
                    1.0)
    return max(1.0, c_share / expert_tp)


def _all_to_all_chip_layout(
    term: CommTerm,
    axis_deg: float,
    symbols: dict[str, float | int],
) -> tuple[float, float]:
    """Returns ``(n_chips, intra_chip_share)`` for an AllToAll collective."""
    if term.axis != "EP":
        return (axis_deg, 1.0)
    ep_share = _ep_intra_chip_share(symbols)
    if ep_share > 1.0 and axis_deg >= ep_share:
        return (axis_deg / ep_share, ep_share)
    return (axis_deg, 1.0)


def _symmetric_topology_bounds(
    symbols: dict[str, float | int], ) -> tuple[float | None, float | None]:
    """Returns optional ``(full_axis, slice_chips)`` bounds from hardware symbols."""
    full_axis = (float(symbols["ICI_TORUS_MIN_AXIS"])
                 if "ICI_TORUS_MIN_AXIS" in symbols else None)
    slice_chips = (float(symbols["ICI_SLICE_CHIPS"])
                   if "ICI_SLICE_CHIPS" in symbols else None)
    return (full_axis, slice_chips)


def _all_to_all_pod_decomposition(
    n_chips: float,
    slice_chips: float | None,
) -> tuple[bool, float, float]:
    """Returns ``(is_multipod, ici_n_chips, n_pods)`` for AllToAll across pods."""
    if slice_chips is not None and slice_chips > 0.0:
        if n_chips > slice_chips + 1e-9:
            return (True, slice_chips, n_chips / slice_chips)
        return (False, min(n_chips, slice_chips), 1.0)
    return (False, n_chips, 1.0)


class _AllToAllTopology(NamedTuple):
    """Chip layout, symmetric topology bounds, and pod decomposition for AllToAll."""

    ep_share: float
    full_axis: float | None
    slice_chips: float | None
    is_multipod: bool
    ici_n_chips: float
    n_pods: float


def _resolve_all_to_all_topology(
    term: CommTerm,
    axis_deg: float,
    symbols: dict[str, float | int],
) -> _AllToAllTopology:
    """Computes chip layout, topology bounds, and pod decomposition once."""
    n_chips, ep_share = _all_to_all_chip_layout(term, axis_deg, symbols)
    full_axis_sym, slice_chips_sym = _symmetric_topology_bounds(symbols)
    is_multipod, ici_n_chips, n_pods = _all_to_all_pod_decomposition(
        n_chips, slice_chips_sym)
    return _AllToAllTopology(
        ep_share=ep_share,
        full_axis=full_axis_sym,
        slice_chips=slice_chips_sym,
        is_multipod=is_multipod,
        ici_n_chips=ici_n_chips,
        n_pods=n_pods,
    )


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


def _exact_all_to_all_mesh(
    term: CommTerm,
    ici_n_chips: float,
    symbols: dict[str, float | int],
    params: Mapping[str, Any] | None,
) -> tuple[tuple[int, ...], tuple[bool, ...] | None] | None:
    """Returns exact ``(dims, torus_axes)`` from internal ``params`` when valid."""
    if not params:
        return None
    axis_prefix = term.axis.lower()
    raw_dims = params.get(f"_{axis_prefix}_alltoall_mesh_dims")
    if not isinstance(raw_dims, (list, tuple)) or not raw_dims:
        return None
    dims = tuple(int(d) for d in raw_dims if int(d) > 1)
    if not dims or abs(float(math.prod(dims)) - ici_n_chips) > 1e-6:
        return None
    raw_torus = params.get(f"_{axis_prefix}_alltoall_torus_axes")
    torus_axes: tuple[bool, ...] | None = None
    if isinstance(raw_torus,
                  (list, tuple)) and len(raw_torus) == len(raw_dims):
        torus_axes = tuple(
            bool(t) for d, t in zip(raw_dims, raw_torus) if int(d) > 1)
    elif float(symbols.get("ICI_DIRECTIONS_PER_AXIS", 2.0)) <= 1.0:
        torus_axes = tuple(False for _ in dims)
    return (dims, torus_axes)


def evaluate_comm_term(
    term: CommTerm,
    symbols: dict[str, float | int],
    conventions: ModelingConventions,
    params: Mapping[str, Any] | None = None,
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

    alltoall_topo: _AllToAllTopology | None = None
    if (term.collective_type == "AllToAll"
            and term.pipe not in ("BW_D2D", "BW_DCN") and
        ((conventions.ici_bandwidth_model != "flat_per_device"
          and term.pipe != "BW_ICI_FLAT")
         or conventions.pricing_model == "roofline_with_link_latency")):
        alltoall_topo = _resolve_all_to_all_topology(term, axis_deg, symbols)

    has_d2d = "BW_D2D" in symbols and float(symbols["BW_D2D"]) > 0.0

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
        chip_ici_bw = bw_link * bidir_factor * num_axes
        eff_bw_gbs = chip_ici_bw
        # BW_ICI is the bandwidth of one physical link, shared by the
        # ICI_LINK_SHARING devices on a chip (2 TensorCores per TPU7x chip [CT-7x]:
        # 6 x 100 GB/s / 2 = 300 GB/s one-way egress per TensorCore). Hierarchical
        # FSDP (fsdp_core_to_core_phase) moves one copy per chip over ICI and fans
        # it out over D2D, so the FSDP ICI phase is not shared.
        c_share = _ici_link_sharing(symbols)
        ici_share = (1.0 if
                     (term.axis == "FSDP"
                      and conventions.fsdp_core_to_core_phase) else c_share)
        eff_bw_gbs /= ici_share
        if term.collective_type == "AllToAll":
            assert alltoall_topo is not None
            ep_share = alltoall_topo.ep_share
            is_multipod = alltoall_topo.is_multipod
            ici_n_chips = alltoall_topo.ici_n_chips
            n_pods = alltoall_topo.n_pods
            use_hier_d2d = ep_share > 1.0 and has_d2d
            if use_hier_d2d:
                bw_d2d = float(symbols["BW_D2D"])
                d2d_factor = (ep_share - 1.0) / axis_deg
                d2d_bytes = term.raw_volume_bytes * d2d_factor
                d2d_time_ns = d2d_bytes / bw_d2d
            else:
                d2d_bytes = 0.0
                d2d_time_ns = 0.0
            if is_multipod:
                dcn_bytes = term.raw_volume_bytes * ((n_pods - 1.0) / n_pods)
                bw_dcn = float(symbols.get("BW_DCN", 0.0))
                dcn_time_ns = dcn_bytes / bw_dcn if bw_dcn > 0.0 else 0.0
                pod_ranks = ici_n_chips * ep_share
                # ASSUMPTION: Cross-pod tokens traverse direct switched
                # host-to-host DCN bypassing intra-pod ICI; intra-pod ICI
                # carries only the local 1 / n_pods fraction of AllToAll
                # traffic (the remaining (n_pods - 1) / n_pods goes over DCN).
                pod_vol_scale = 1.0 / n_pods
            else:
                dcn_bytes = 0.0
                dcn_time_ns = 0.0
                pod_ranks = axis_deg
                pod_vol_scale = 1.0
            local_peer_count = ep_share if use_hier_d2d else 1.0
            ici_factor = max(pod_ranks - local_peer_count, 0.0) / axis_deg
            ici_bytes = term.raw_volume_bytes * ici_factor
            eff_bytes = ici_bytes + d2d_bytes + dcn_bytes
            exact_mesh = (_exact_all_to_all_mesh(term, ici_n_chips, symbols,
                                                 params)
                          if ici_n_chips > 1.0 else None)
            if ici_n_chips > 1.0 and bw_link > 0.0:
                if exact_mesh is not None:
                    mesh_dims, torus_axes = exact_mesh
                    bisect_factor = all_to_all_bisection_factor(
                        mesh_dims,
                        full_axis=alltoall_topo.full_axis,
                        torus_axes=torus_axes,
                    )
                else:
                    bisect_factor = _symmetric_all_to_all_bisection_factor(
                        ici_n_chips,
                        num_axes,
                        bidir_factor,
                        full_axis=alltoall_topo.full_axis,
                        slice_chips=alltoall_topo.slice_chips,
                    )
                ici_time_ns = (term.raw_volume_bytes * pod_vol_scale *
                               bisect_factor * ici_share / bw_link)
            elif not use_hier_d2d and ici_bytes > 0.0 and eff_bw_gbs > 0.0:
                # Without a D2D stage (BW_D2D omitted/zero or intra-chip EP
                # without D2D), still price intra-pod/intra-chip AllToAll bytes
                # over eff_bw_gbs.
                ici_time_ns = ici_bytes / eff_bw_gbs
            else:
                ici_time_ns = 0.0
            bw_time_ns = ici_time_ns + d2d_time_ns + dcn_time_ns
        elif term.axis == "EP" and has_d2d:
            ep_share = _ep_intra_chip_share(symbols)
            if ep_share > 1.0 and axis_deg >= ep_share:
                bw_d2d = float(symbols["BW_D2D"])
                # Hierarchical 2-stage EP collective on multi-core packages (e.g., 2
                # TensorCores per TPU7x chip [CT-7x]): inter-chip peer traffic traverses
                # ICI while intra-package peer traffic traverses D2D, preserving total
                # ring/all-to-all volume (EP - 1) / EP (or 2 * (EP - 1) / EP).
                n_chips = axis_deg / ep_share
                mult = 2.0 if term.collective_type == "AllReduce" else 1.0
                if conventions.ep_hierarchical_order == "d2d_first":
                    # ASSUMPTION: opt-in "d2d_first" is an idealized model where
                    # intra-chip D2D gathers 1/EP shards across ep_share cores and
                    # inter-chip ICI delivers consolidated (n_chips - 1) /
                    # n_chips shards over unshared chip_ici_bw with zero post-ICI
                    # D2D broadcast (requires hardware/ICI multicast into both
                    # separate per-core HBM stacks).
                    ici_factor = mult * max(n_chips - 1.0, 0.0) / n_chips
                    d2d_factor = mult * (ep_share - 1.0) / axis_deg
                    ici_bw = chip_ici_bw
                else:
                    # ASSUMPTION: default "ici_first" models dual-core packages
                    # with separate per-core HBM stacks (e.g., TPU7x [CT-7x]):
                    # each core gathers (n_chips - 1) / EP over shared per-core
                    # ICI (moving one chip-copy over unshared chip_ici_bw) and
                    # fans out (ep_share - 1) / ep_share over D2D, preserving byte
                    # conservation consistent with fsdp_core_to_core_phase.
                    ici_factor = mult * max(n_chips - 1.0, 0.0) / axis_deg
                    d2d_factor = mult * (ep_share - 1.0) / ep_share
                    ici_bw = eff_bw_gbs
                ici_bytes = term.raw_volume_bytes * ici_factor
                d2d_bytes = term.raw_volume_bytes * d2d_factor
                eff_bytes = ici_bytes + d2d_bytes
                bw_time_ns = (ici_bytes / ici_bw
                              if ici_bw > 0 else 0.0) + (d2d_bytes / bw_d2d)
            else:
                eff_bytes = term.raw_volume_bytes * ring_factor
                bw_time_ns = eff_bytes / eff_bw_gbs if eff_bw_gbs > 0 else 0.0
        else:
            eff_bytes = term.raw_volume_bytes * ring_factor
            bw_time_ns = eff_bytes / eff_bw_gbs if eff_bw_gbs > 0 else 0.0

    # Add optional intra-chip core-to-core (D2D) phase for hierarchical FSDP when enabled
    # on multi-core presets that define a positive BW_D2D.
    if (term.axis == "FSDP" and conventions.fsdp_core_to_core_phase
            and term.pipe != "BW_D2D" and has_d2d):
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
        # ASSUMPTION: DCN hop latency uses DCN_LATENCY_US when provided in
        # hardware symbols/presets, and falls back to ICI_LATENCY_US when
        # DCN_LATENCY_US is omitted so hardware-independent defaults stay sane.
        dcn_hop_us = (float(symbols["DCN_LATENCY_US"])
                      if "DCN_LATENCY_US" in symbols else hop_us)
        if term.collective_type == "P2P":
            latency_ns = 1.0 * term.num_calls * hop_us * 1000.0
        elif term.collective_type == "AllToAll":
            if term.pipe == "BW_D2D":
                latency_ns = 1.0 * term.num_calls * hop_us * 1000.0
            elif term.pipe == "BW_DCN":
                dcn_hops = max(axis_deg - 1.0, 1.0)
                latency_ns = dcn_hops * term.num_calls * dcn_hop_us * 1000.0
            else:
                assert alltoall_topo is not None
                if alltoall_topo.ici_n_chips > 1.0:
                    exact_mesh = _exact_all_to_all_mesh(
                        term, alltoall_topo.ici_n_chips, symbols, params)
                    if exact_mesh is not None:
                        mesh_dims, torus_axes = exact_mesh
                        chip_hops = all_to_all_diameter_hops(
                            mesh_dims,
                            full_axis=alltoall_topo.full_axis,
                            torus_axes=torus_axes,
                        )
                    else:
                        num_axes_lat = max(
                            float(symbols[f"{term.axis}_axes"]
                                  if f"{term.axis}_axes" in
                                  symbols else symbols.get("ICI_AXES", 1.0)),
                            1.0,
                        )
                        bidir_lat = float(
                            symbols.get("ICI_DIRECTIONS_PER_AXIS", 2.0))
                        chip_hops = _symmetric_all_to_all_diameter_hops(
                            alltoall_topo.ici_n_chips,
                            num_axes_lat,
                            bidir_lat,
                            full_axis=alltoall_topo.full_axis,
                            slice_chips=alltoall_topo.slice_chips,
                        )
                else:
                    chip_hops = 0.0
                # ASSUMPTION: Multi-pod AllToAll separates DCN hops
                # (max(n_pods - 1, 1) * dcn_hop_us) from intra-pod ICI and
                # intra-chip D2D hops ((chip_hops + d2d_hops) * hop_us).
                dcn_hops = (max(alltoall_topo.n_pods - 1.0, 1.0)
                            if alltoall_topo.is_multipod else 0.0)
                d2d_hops = (max(alltoall_topo.ep_share -
                                1.0, 0.0) if has_d2d else 0.0)
                ici_d2d_hops = chip_hops + d2d_hops
                if dcn_hops > 0.0:
                    per_call_us = (ici_d2d_hops * hop_us +
                                   dcn_hops * dcn_hop_us)
                else:
                    per_call_us = max(ici_d2d_hops, 1.0) * hop_us
                latency_ns = per_call_us * term.num_calls * 1000.0
        elif (term.axis == "EP"
              and conventions.ep_dispatch_collective == "hierarchical_ag"
              and _ep_intra_chip_share(symbols) > 1.0
              and axis_deg >= _ep_intra_chip_share(symbols)):
            ep_share = _ep_intra_chip_share(symbols)
            n_chips = max(axis_deg / ep_share, 1.0)
            hops = (max(n_chips - 1.0, 0.0) +
                    max(ep_share - 1.0, 0.0)) * term.num_calls
            latency_ns = hops * hop_us * 1000.0
        else:
            hops = max(axis_deg - 1.0, 1.0) * term.num_calls
            pipe_hop_us = dcn_hop_us if term.pipe == "BW_DCN" else hop_us
            latency_ns = hops * pipe_hop_us * 1000.0

    term.effective_comm_bytes = eff_bytes
    term.bandwidth_time_ns = bw_time_ns
    term.latency_time_ns = latency_ns
    term.time_ns = bw_time_ns + latency_ns
    return term

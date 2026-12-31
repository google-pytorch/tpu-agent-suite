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
"""TPU two-tier (on-chip die-to-die + 1D/2D/3D torus ICI) collective pricing.

Complements `package/scripts/tpu-roofline/cost_estimator/collective.py` by
pricing the 7-schedule Speed-of-Light envelope (multi-dim torus ring, RHD,
dim-ordered ND, 1D ring, Pallas chip-pairs, Pallas direct 2-shot, Pallas
1-shot) plus bisection-bound AllToAll/RaggedAllToAll and dual-die overlap
(`TPU_RS_CORE_EXPOSED = 0.7`) for per-op E2E roofline floors.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping


@dataclasses.dataclass(frozen=True)
class CollectiveSpec:
    """One collective communication operation priced by `roofline_model`."""

    key: str
    row: str
    kind: str  # 'AllGather' | 'ReduceScatter' | 'AllReduce' | 'AllToAll' | 'RaggedAllToAll'
    phase: str
    edge: str
    rule: str
    axes: tuple[str, ...]
    group_size: int
    count: str
    payload: str
    payload_desc: str
    basis: str
    group_expr: str = ''
    in_sheet: bool = True
    sheet_payload: str = ''
    what_if: bool = False


def wire_factor(kind: str, group_size: int) -> float:
    """Ring/all-to-all wire-volume multiplier relative to one tensor payload."""
    if group_size <= 1:
        return 0.0
    frac = (group_size - 1) / group_size
    if kind == 'AllReduce':
        return 2.0 * frac
    if kind in ('AllGather', 'ReduceScatter', 'AllToAll', 'RaggedAllToAll'):
        return frac
    raise ValueError(f'Unknown collective kind: {kind!r}')


# Exposed fraction of the on-chip core reduce-scatter phase when partially
# overlapped with the inter-chip ICI phase (`rhd`/`nd`/`pairs`).
TPU_RS_CORE_EXPOSED = 0.7

# `coll_model` selector codes.
MODEL_SHEET = 0
MODEL_AUTO = 1
MODEL_BEST = 2
MODEL_RING = 3
MODEL_ONESHOT = 5
MODEL_TWOSHOT = 6
MODEL_DIMRING = 8
MODEL_RHD = 9
MODEL_ND = 10
MODEL_PAIRS = 11
MODEL_HIER = MODEL_DIMRING

TPU_ALGORITHMS: tuple[tuple[str, str, int], ...] = (
    ('dimring', 'Multi-Dim Ring', MODEL_DIMRING),
    ('rhd', 'Halving-Doubling (RHD)', MODEL_RHD),
    ('nd', 'Dim-Ordered (ND)', MODEL_ND),
    ('ring', '1D Ring', MODEL_RING),
    ('pairs', 'Pallas Chip-Pairs', MODEL_PAIRS),
    ('direct', 'Pallas Direct (2-Shot)', MODEL_TWOSHOT),
    ('oneshot', 'Pallas 1-Shot', MODEL_ONESHOT),
)

_A2A = ('AllToAll', 'RaggedAllToAll')


def call_ms(
    kind: str,
    nbytes: float,
    g: int,
    env: Mapping[str, float],
    *,
    chip_only: bool = False,
) -> float:
    """One TPU collective call in ms under the model selected by `env['coll_model']`."""
    return tpu_call_ns(kind, nbytes, g, env, chip_only=chip_only) / 1e6


@dataclasses.dataclass(frozen=True)
class TpuLinkRates:
    """Evaluated TPU link rates (bytes / (GB/s) = ns).

  Attributes:
    launch_ns: Per-call software launch overhead.
    cores_per_chip: TensorCores (devices) per chip.
    core_bw: Core-to-core bandwidth on one chip, per direction (GB/s).
    core_hop_ns: Core-to-core latency.
    pair_bw: Bandwidth between two neighbouring chips over all their ICI links,
      per direction (GB/s).
    chip_hop_ns: Neighbour-chip latency.
    extra_hop_ns: Added latency per further ICI hop.
  """

    launch_ns: float
    cores_per_chip: int
    core_bw: float
    core_hop_ns: float
    pair_bw: float
    chip_hop_ns: float
    extra_hop_ns: float


def is_tpu(env: Mapping[str, float]) -> bool:
    """True when `env` describes TPU TensorCores (two-tier links)."""
    return round(env.get('tpu_cores_per_chip', 0.0)) > 0


def tpu_links(env: Mapping[str, float]) -> TpuLinkRates:
    """Evaluates the TPU link parameters of `env` (see `is_tpu`)."""
    links_per_pair = env.get('ici_links_per_pair', 1.0)
    return TpuLinkRates(
        launch_ns=env.get('coll_floor_ns', 0.0),
        cores_per_chip=max(1, round(env['tpu_cores_per_chip'])),
        core_bw=env['ici_core_bw_raw'] * env.get('ici_core_derate', 1.0),
        core_hop_ns=env.get('ici_core_hop_ns', 0.0),
        pair_bw=(env['ici_chip_bw_raw'] * env.get('ici_chip_derate', 1.0) *
                 (links_per_pair if links_per_pair > 0 else 1.0)),
        chip_hop_ns=env.get('ici_chip_hop_ns', 0.0),
        extra_hop_ns=env.get('ici_extra_hop_ns', 0.0),
    )


@dataclasses.dataclass(frozen=True)
class TpuMeshTopology:
    """Torus geometry of a TPU chip group (matches TPU microbenchmark reference's `Mt` table).

  Attributes:
    axes: Active torus dimensions (> 1), e.g. `(2,)` for `1x2`, `(2, 2)` for
      `2x2`, `(2, 2, 4)` for `2x2x4`. Empty for a single chip.
    chips: Number of chips in the group.
    links: Total bidirectional chip-to-chip ICI links in the chip group.
    bisect: Minimum bidirectional ICI links crossing a bisection cut.
    max_hops: Maximum shortest-path hop count between two chips.
    rhd_hops: Recursive halving/doubling steps (`ceil(log2(chips))`).
    mean_hops: Average shortest-path hop count to the `chips - 1` other chips.
    dims: Number of active torus axes (`len(axes)`).
  """

    axes: tuple[int, ...]
    chips: int
    links: int
    bisect: int
    max_hops: int
    rhd_hops: int
    mean_hops: float
    dims: int


def tpu_slice_dims(env: Mapping[str, float]) -> tuple[int, int, int]:
    """Reads optional `(tpu_mesh_x, tpu_mesh_y, tpu_mesh_z)` chip dims."""
    return (
        max(0, round(env.get('tpu_mesh_x', 0.0))),
        max(0, round(env.get('tpu_mesh_y', 0.0))),
        max(0, round(env.get('tpu_mesh_z', 0.0))),
    )


def _default_chip_axes(chips: int) -> tuple[int, ...]:
    """Factors `chips` into balanced up-to-3D torus axes (e.g. 8 -> (2, 2, 2))."""
    if chips <= 1:
        return ()
    factors: list[int] = []
    rem = chips
    divisor = 2
    while divisor * divisor <= rem:
        while rem % divisor == 0:
            factors.append(divisor)
            rem //= divisor
        divisor += 1
    if rem > 1:
        factors.append(rem)
    dims = [1, 1, 1]
    for factor in reversed(factors):
        idx = min(range(3), key=lambda i: dims[i])
        dims[idx] *= factor
    return tuple(sorted(d for d in dims if d > 1))


def tpu_mesh_topology(
    chips: int, slice_dims: tuple[int, int,
                                  int] = (0, 0, 0)) -> TpuMeshTopology:
    """Computes torus metrics for a group of `chips` TPU chips.

  Uses `slice_dims` when positive and its product equals `chips`, otherwise
  factors `chips` into a balanced up-to-3D mesh/torus (`1x2`, `2x2`, `2x2x2`,
  `2x2x4`, `4x4x4`, ...). Wraparound follows physical TPU OCS/board rules:
  3D slices wrap only on full 4x4x4-multiple cubes (so `2x2x4` has no Z
  wraparound, matching TPU v4/v5p/v7x OCS topology), and 2D slices wrap only
  on full 16-wide axes (matching v5e/v6e); sub-slices never wrap.

  Args:
    chips: Number of chips in the collective group.
    slice_dims: Optional `(x, y, z)` chip dimensions of the slice.

  Returns:
    Torus link count, bisection width, hop counts, and active dimension count.
  """
    if chips <= 1:
        return TpuMeshTopology(
            axes=(),
            chips=1,
            links=1,
            bisect=1,
            max_hops=0,
            rhd_hops=0,
            mean_hops=0.0,
            dims=0,
        )
    sx, sy, sz = slice_dims
    has_slice_hint = sx > 0 and sy > 0 and sz > 0
    is_full_slice = has_slice_hint and sx * sy * sz == chips
    if is_full_slice:
        axes = tuple(d for d in (sx, sy, sz) if d > 1)
    else:
        axes = _default_chip_axes(chips)

    full_3d_cube = (len(axes) == 3 and all(d >= 4 and d % 4 == 0 for d in axes)
                    and (not has_slice_hint or is_full_slice))

    def _axis_wraps(d: int) -> bool:
        if full_3d_cube:
            return True
        if len(axes) == 2 and (not has_slice_hint or is_full_slice):
            return d >= 16 and d % 16 == 0
        return False

    links = sum(chips if _axis_wraps(d) else (chips // d) * (d - 1)
                for d in axes)
    bisect = min((chips // d) * (2 if _axis_wraps(d) else 1) for d in axes)
    max_hops = sum(d // 2 if _axis_wraps(d) else d - 1 for d in axes)
    avg_with_self = sum(
        ((d * d) // 4) / d if _axis_wraps(d) else (d * d - 1) / (3.0 * d)
        for d in axes)
    mean_hops = avg_with_self * chips / (chips - 1)
    rhd_hops = math.ceil(math.log2(chips))
    return TpuMeshTopology(
        axes=axes,
        chips=chips,
        links=links,
        bisect=bisect,
        max_hops=max_hops,
        rhd_hops=rhd_hops,
        mean_hops=mean_hops,
        dims=len(axes),
    )


def tpu_group_shape(g: int, cores_per_chip: int) -> tuple[int, int]:
    """Returns (cores per chip, chips) of a core-first group of `g` devices."""
    if g <= 0:
        return 0, 0
    cores = min(g, max(1, cores_per_chip))
    return cores, math.ceil(g / cores)


def _tpu_phase_ns(hops: int, links: TpuLinkRates) -> float:
    """Per-phase copy latency in ns (0 hops = on-chip core-to-core)."""
    if hops <= 0:
        return links.core_hop_ns
    return links.chip_hop_ns + links.extra_hop_ns * (hops - 1)


def _tpu_chip_bw_ns(total_mesh_bytes: float, topo: TpuMeshTopology,
                    links: TpuLinkRates) -> float:
    if total_mesh_bytes <= 0.0:
        return 0.0
    return total_mesh_bytes / (topo.links * 2.0 * links.pair_bw)


def _tpu_mate_bw_ns(total_mate_bytes: float, links: TpuLinkRates) -> float:
    if total_mate_bytes <= 0.0:
        return 0.0
    return total_mate_bytes / (2.0 * links.core_bw)


def _tpu_ag_bw_ns(
    whole: float,
    piece: float,
    cores: int,
    topo: TpuMeshTopology,
    links: TpuLinkRates,
    *,
    direct_peers: bool,
    full_core_overlap: bool,
    hop_mult: float,
) -> float:
    """AllGather bandwidth time in ns across the chip torus and core link."""
    chips = topo.chips
    core_only = chips <= 1
    chip_only = cores <= 1
    single_tier = core_only or chip_only

    if core_only:
        t_chip = 0.0
    else:
        peers = (chips - 1) * cores if direct_peers else (chips - 1)
        t_chip = _tpu_chip_bw_ns(piece * peers * chips * cores * hop_mult,
                                 topo, links)

    if direct_peers:
        t_core = _tpu_mate_bw_ns(piece * (cores - 1) * cores, links)
        t_core_exposed = max(0.0, t_core - t_chip)
    elif not single_tier and full_core_overlap:
        t_core = _tpu_mate_bw_ns(whole * (cores - 1), links)
        t_core_exposed = max(0.0, t_core - t_chip)
    elif core_only:
        t_core_exposed = _tpu_mate_bw_ns(piece * (cores - 1) * cores, links)
    elif chip_only:
        t_core_exposed = 0.0
    else:
        t_core_exposed = _tpu_mate_bw_ns(whole * (cores - 1), links) / chips
    return t_chip + t_core_exposed


def _tpu_rs_bw_ns(
    full: float,
    cores: int,
    topo: TpuMeshTopology,
    links: TpuLinkRates,
    *,
    direct_peers: bool,
    full_core_overlap: bool,
    hop_mult: float,
) -> float:
    """ReduceScatter bandwidth time in ns across the core link and chip torus."""
    chips = topo.chips
    core_only = chips <= 1
    chip_only = cores <= 1
    single_tier = core_only or chip_only

    if direct_peers:
        k_dev = chips * cores
        t_chip = _tpu_chip_bw_ns(full * (chips - 1) * cores * hop_mult, topo,
                                 links)
        t_core = _tpu_mate_bw_ns((full / k_dev) * (cores - 1) * cores, links)
        return t_chip + max(0.0, t_core - t_chip)

    if full_core_overlap and not single_tier:
        t_chip = _tpu_chip_bw_ns(full * (chips - 1), topo, links)
        t_core = _tpu_mate_bw_ns(full * (cores - 1), links)
        return t_chip + max(0.0, t_core - t_chip)

    t_core = 0.0
    if not chip_only:
        exposed = 1.0 if single_tier else TPU_RS_CORE_EXPOSED
        t_core = _tpu_mate_bw_ns(full * (cores - 1), links) * exposed
    t_chip = 0.0
    if not core_only:
        chip_mult = cores if single_tier else 1
        t_chip = _tpu_chip_bw_ns(full * (chips - 1) * chip_mult * hop_mult,
                                 topo, links)
    return t_core + t_chip


def _tpu_ring_ns(
    kind: str,
    before: float,
    g: int,
    cores: int,
    chips: int,
    links: TpuLinkRates,
) -> float:
    """1D ring with dependent steps (matches XLA StrategyRing / rsketch ring).

  A ring of >= 3 chips (or >= 3 cores on one chip) uses both ring directions
  over two distinct links per chip (`ring_dirs = 2`). A 2-chip (`1x2`) or
  2-core pair has only one link between the two endpoints (`ring_dirs = 1`),
  preserving the physical cut-set bound.

  Args:
    kind: Collective kind (`AllReduce`, `ReduceScatter`, or `AllGather`).
    before: Input tensor size in bytes per rank before the collective.
    g: Collective group size in TensorCores.
    cores: Participating TensorCores per chip.
    chips: Participating chips in the group.
    links: Effective TPU link rates and latencies.

  Returns:
    Estimated collective latency in nanoseconds.
  """
    core_only = chips <= 1
    chip_lat = _tpu_phase_ns(1, links)
    mate_lat = _tpu_phase_ns(0, links)
    near = mate_lat if core_only else chip_lat
    ring_dirs = 2 if (chips >= 3 or (core_only and cores >= 3)) else 1

    def rs_phase(full: float) -> float:
        link_b = (g - 1) / g * full / ring_dirs
        chunk_b = full / g / ring_dirs
        chip_bw = 0.0 if core_only else link_b / links.pair_bw
        mate_bw = link_b / links.core_bw if cores > 1 else 0.0
        bw = max(chip_bw, mate_bw)
        n_chip = 0 if core_only else chips
        n_mate = g - n_chip
        chip_chunk = chunk_b / links.pair_bw if chunk_b > 0.0 else 0.0
        mate_chunk = chunk_b / links.core_bw if chunk_b > 0.0 else 0.0
        drop_mate = n_mate > 0 and (n_chip == 0 or mate_lat + mate_chunk
                                    <= chip_lat + chip_chunk)
        chip_steps = n_chip - (0 if drop_mate else 1)
        mate_steps = n_mate - (1 if drop_mate else 0)
        chain = chip_steps * (chip_lat + chip_chunk) + mate_steps * (
            mate_lat + mate_chunk)
        return max(near + bw, chain)

    def ag_phase(shard: float) -> float:
        chip_b = 0.0 if core_only else (g - cores) / ring_dirs * shard
        mate_b = (cores - 1) * shard
        chip_bw = chip_b / links.pair_bw if chip_b > 0.0 else 0.0
        mate_bw = mate_b / links.core_bw if mate_b > 0.0 else 0.0
        bw = max(chip_bw, mate_bw)
        chip_steps = 0 if core_only else chips - 1
        mate_steps = 1 if cores > 1 else 0
        chip_chunk = ((cores * shard / ring_dirs) /
                      links.pair_bw if shard > 0.0 else 0.0)
        chain = chip_steps * (chip_lat + chip_chunk) + mate_steps * (mate_lat +
                                                                     mate_bw)
        return max(near + bw, chain)

    if kind == 'AllGather':
        return links.launch_ns + ag_phase(before)
    if kind == 'ReduceScatter':
        return links.launch_ns + rs_phase(before)
    return links.launch_ns + rs_phase(before) + ag_phase(before / g)


def _tpu_a2a_ns(
    nbytes: float,
    g: int,
    cores: int,
    topo: TpuMeshTopology,
    links: TpuLinkRates,
) -> float:
    """Bisection-bound TPU AllToAll / RaggedAllToAll time in ns."""
    if topo.chips <= 1:
        bw = _tpu_mate_bw_ns(nbytes * (cores - 1), links)
        return links.launch_ns + _tpu_phase_ns(0, links) + bw
    bw = ((nbytes * g / 4.0) /
          (topo.bisect * links.pair_bw) if nbytes > 0.0 else 0.0)
    far = _tpu_phase_ns(topo.max_hops, links)
    near = _tpu_phase_ns(1, links)
    return links.launch_ns + max(far, near + bw)


def tpu_algo_ns(
    algo: str,
    kind: str,
    nbytes: float,
    g: int,
    env: Mapping[str, float],
    *,
    chip_only: bool = False,
) -> float:
    """Time of one call in ns under TPU schedule `algo` (see TPU_ALGORITHMS).

  Args:
    algo: 'dimring', 'rhd', 'nd', 'ring', 'pairs', 'direct', or 'oneshot'.
    kind: Collective kind (AllGather, ReduceScatter, AllReduce or all-to-all).
    nbytes: Payload per call (see the module docstring).
    g: Participating devices (TensorCores).
    env: Evaluated roofline environment with the TPU link parameters.
    chip_only: True when the intra-chip core axis is already owned by an
      orthogonal parallel group (e.g. DP-EP across chips when TP >= cores/chip),
      so all `g` peers sit on distinct physical chips (`cores=1, chips=g`).

  Returns:
    Call time in ns (0 for a group of one device).

  Raises:
    ValueError: `algo` is not a TPU collective schedule.
  """
    if g <= 1:
        return 0.0
    links = tpu_links(env)
    if chip_only:
        cores, chips = 1, g
        # Under SPMD, all cores on each physical chip run concurrent orthogonal
        # collectives over the same physical ICI wires, dividing per-core ICI BW
        # by `cores_per_chip` (e.g. 2x contention on dual-chiplet TPU v7x).
        if links.cores_per_chip > 1:
            links = dataclasses.replace(links,
                                        pair_bw=links.pair_bw /
                                        links.cores_per_chip)
    else:
        cores, chips = tpu_group_shape(g, links.cores_per_chip)
    topo = tpu_mesh_topology(chips, tpu_slice_dims(env))
    if kind in _A2A:
        return _tpu_a2a_ns(nbytes, g, cores, topo, links)

    before = nbytes / g if kind == 'AllGather' else nbytes
    after = (nbytes if kind == 'AllGather' else
             (nbytes / g if kind == 'ReduceScatter' else nbytes))
    if algo == 'ring':
        return _tpu_ring_ns(kind, before, g, cores, chips, links)
    if algo not in ('dimring', 'rhd', 'nd', 'pairs', 'direct', 'oneshot'):
        raise ValueError(f'Unknown TPU collective algorithm: {algo!r}')

    core_only = chips <= 1
    is_chip_only = cores <= 1
    single_tier = core_only or is_chip_only
    is_torus_tree = algo in ('dimring', 'rhd', 'nd')
    hop_mult = 1.0 if (is_torus_tree or core_only) else topo.mean_hops
    full_core_overlap = algo == 'dimring'
    direct_peers = algo in ('direct', 'oneshot') and not single_tier

    if kind == 'AllGather':
        phase_bws = [
            _tpu_ag_bw_ns(
                after,
                before,
                cores,
                topo,
                links,
                direct_peers=direct_peers,
                full_core_overlap=full_core_overlap,
                hop_mult=hop_mult,
            )
        ]
    elif kind == 'ReduceScatter':
        phase_bws = [
            _tpu_rs_bw_ns(
                before,
                cores,
                topo,
                links,
                direct_peers=direct_peers,
                full_core_overlap=full_core_overlap,
                hop_mult=hop_mult,
            )
        ]
    elif algo == 'oneshot':
        phase_bws = [
            _tpu_ag_bw_ns(
                before * g,
                before,
                cores,
                topo,
                links,
                direct_peers=direct_peers,
                full_core_overlap=False,
                hop_mult=hop_mult,
            )
        ]
    else:
        rs_bw = _tpu_rs_bw_ns(
            before,
            cores,
            topo,
            links,
            direct_peers=direct_peers,
            full_core_overlap=full_core_overlap,
            hop_mult=hop_mult,
        )
        ag_bw = _tpu_ag_bw_ns(
            before,
            before / g,
            cores,
            topo,
            links,
            direct_peers=direct_peers,
            full_core_overlap=full_core_overlap,
            hop_mult=hop_mult,
        )
        phase_bws = [rs_bw, ag_bw]

    if algo == 'nd':
        chip_phases = 0 if core_only else topo.dims
        mate_phases = 0 if is_chip_only else 1
        lat = chip_phases * _tpu_phase_ns(
            1, links) + mate_phases * _tpu_phase_ns(0, links)
        return links.launch_ns + sum(phase_bws) + lat

    if algo in ('dimring', 'rhd'):
        hops_per_phase = 1 if core_only else topo.rhd_hops
        hop_lat = _tpu_phase_ns(0 if core_only else 1, links)
        return (links.launch_ns + sum(phase_bws) +
                len(phase_bws) * hops_per_phase * hop_lat)

    if core_only:
        return (links.launch_ns + sum(phase_bws) +
                len(phase_bws) * _tpu_phase_ns(0, links))

    far = _tpu_phase_ns(topo.max_hops, links)
    if algo == 'pairs' and not is_chip_only:
        lat = len(phase_bws) * (far + _tpu_phase_ns(0, links))
        return links.launch_ns + sum(phase_bws) + lat

    near = _tpu_phase_ns(1, links)
    return links.launch_ns + sum(max(far, near + pb) for pb in phase_bws)


def tpu_all_algos_ns(
    kind: str,
    nbytes: float,
    g: int,
    env: Mapping[str, float],
    *,
    chip_only: bool = False,
) -> dict[str, float]:
    """Returns {algo_key: time_ns} across the TPU algorithms."""
    return {
        key: tpu_algo_ns(key, kind, nbytes, g, env, chip_only=chip_only)
        for key, _, _ in TPU_ALGORITHMS
    }


def tpu_best_algo_ns(
    kind: str,
    nbytes: float,
    g: int,
    env: Mapping[str, float],
    *,
    chip_only: bool = False,
) -> tuple[str, float]:
    """Returns (best_algo_key, min_time_ns) across the TPU algorithms."""
    if g <= 1:
        return ('none', 0.0)
    if kind in _A2A:
        return (
            'a2a',
            tpu_algo_ns('dimring', kind, nbytes, g, env, chip_only=chip_only),
        )
    scores = tpu_all_algos_ns(kind, nbytes, g, env, chip_only=chip_only)
    best_key, _, _ = min(TPU_ALGORITHMS, key=lambda item: scores[item[0]])
    return (best_key, scores[best_key])


def tpu_call_ns(
    kind: str,
    nbytes: float,
    g: int,
    env: Mapping[str, float],
    *,
    chip_only: bool = False,
) -> float:
    """One TPU call in ns under env['coll_model'].

  `MODEL_AUTO` (auto) uses `rhd` (TPU microbenchmark reference's default schedule). Unrecognized codes fall back to `MODEL_BEST`.

  Args:
    kind: Collective kind.
    nbytes: Payload per call.
    g: Participating devices (TensorCores).
    env: Evaluated roofline environment with the TPU link parameters.
    chip_only: True when all `g` peers sit on distinct physical chips.

  Returns:
    Call time in ns.
  """
    model = round(env.get('coll_model', MODEL_BEST))
    if model == MODEL_SHEET:
        # Sheet mode charges launch floor even for g=1.
        links = tpu_links(env)
        chips = g if chip_only else tpu_group_shape(g, links.cores_per_chip)[1]
        pair_bw = (links.pair_bw / links.cores_per_chip if chip_only
                   and links.cores_per_chip > 1 else links.pair_bw)
        bw = pair_bw if chips > 1 else links.core_bw
        wf = (wire_factor(kind, g) if env.get('coll_wire', 1.0) else 1.0)
        return nbytes * wf / bw + env.get('coll_ms', 0.0) * 1e6
    if g <= 1:
        return 0.0
    if model == MODEL_AUTO:
        return tpu_algo_ns('rhd', kind, nbytes, g, env, chip_only=chip_only)
    for key, _, code in TPU_ALGORITHMS:
        if model == code:
            return tpu_algo_ns(key, kind, nbytes, g, env, chip_only=chip_only)
    return tpu_best_algo_ns(kind, nbytes, g, env, chip_only=chip_only)[1]

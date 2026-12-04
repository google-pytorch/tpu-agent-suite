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
"""Cloud TPU hardware specs and derates for `sol_analyzer`.

Canonical public Cloud TPU specs (`v4`, `v5e`, `v5p`, `v6e`, `tpu7x`) are
sourced from `package/scripts/ici-mesh-sharding/tpu_specs.py` when present
(with matching built-in defaults for standalone runs). Every rate is stored as
`Peak x Derate = Effective` so derates remain explicit and editable.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import pathlib
import re
from typing import Any

import dtypes


@dataclasses.dataclass(frozen=True)
class TpuLinks:
    """Two-tier TPU interconnect: TensorCores on one chip, then chips over ICI.

    TensorCores on the same chip communicate over the on-package die-to-die
    link; chips communicate over 1D/2D/3D torus ICI links. Collective groups
    pack core-first onto chips so `TP=2` stays intra-chip on dual-die chips.
    """

    cores_per_chip: int
    core_raw_gbps: float
    core_derate: float
    core_hop_ns: float
    chip_raw_gbps: float
    chip_derate: float
    chip_hop_ns: float
    extra_hop_ns: float
    links_per_pair: float = 1.0

    def to_params(self) -> dict[str, float]:
        """Link parameters consumed by `collective_cost`."""
        return {
            'tpu_cores_per_chip': float(self.cores_per_chip),
            'tpu_mesh_x': 0.0,
            'tpu_mesh_y': 0.0,
            'tpu_mesh_z': 0.0,
            'ici_core_bw_raw': self.core_raw_gbps,
            'ici_core_derate': self.core_derate,
            'ici_core_hop_ns': self.core_hop_ns,
            'ici_chip_bw_raw': self.chip_raw_gbps,
            'ici_chip_derate': self.chip_derate,
            'ici_chip_hop_ns': self.chip_hop_ns,
            'ici_extra_hop_ns': self.extra_hop_ns,
            'ici_links_per_pair': self.links_per_pair,
        }


_FAMILY_WIDTH_ORDER: dict[str, float] = {
    'fp4': 0.5,
    'int4': 0.5,
    'fp8': 1.0,
    'int8': 1.0,
    'bf16': 2.0,
    'fp16': 2.0,
    'int16': 2.0,
    'fp32': 4.0,
    'int32': 4.0,
    'fp64': 8.0,
    'int64': 8.0,
}


def _canonical_family(family_or_dtype: str) -> str:
    key = family_or_dtype.strip().lower()
    if key in _FAMILY_WIDTH_ORDER:
        return 'bf16' if key == 'fp16' else key
    return dtypes.dtype_pipe_family(family_or_dtype)


@dataclasses.dataclass(frozen=True)
class HardwareSpec:
    """One TPU TensorCore device plus its chip/ICI interconnect."""

    name: str
    source: str
    matrix_bf16_tflops: float
    matrix_fp8_tflops: float
    matrix_int4_tflops: float
    alu_bf16_tflops: float
    alu_fp32_tflops: float
    sfu_tflops: float
    hbm_bw_gbps: float
    hbm_capacity_gib: float
    hbm_reserved_gib: float
    hbm_floor_us: float
    comm_raw_gbps: float
    collective_floor_ns: float
    hbm_lut: tuple[tuple[int, float], ...]
    comm_hop_ns: float = 0.0
    collective_model: float = 2.0
    hbm_model: float = 1.0
    clock_throttling_factor: float = 1.0
    compute_derate: float = 0.95
    alu_derate: float = 1.0
    sfu_derate: float = 1.0
    hbm_derate: float = 1.0
    comm_derate: float = 1.0
    arch: str = 'tpu7x'
    matrix_fp4_tflops: float = 0.0
    matrix_int8_tflops: float = 0.0
    tpu: TpuLinks | None = None
    vendor_bf16_tflops: float = 0.0
    vendor_fp8_tflops: float = 0.0
    vendor_hbm_bw_gbps: float = 0.0
    clock_source: str = 'vendor_datasheet_spec'

    def __post_init__(self) -> None:
        if self.matrix_fp4_tflops <= 0.0:
            object.__setattr__(self, 'matrix_fp4_tflops',
                               self.matrix_int4_tflops)
        if self.matrix_int8_tflops <= 0.0:
            object.__setattr__(self, 'matrix_int8_tflops',
                               self.matrix_fp8_tflops)
        if self.vendor_bf16_tflops <= 0.0:
            object.__setattr__(self, 'vendor_bf16_tflops',
                               self.matrix_bf16_tflops)
        if self.vendor_fp8_tflops <= 0.0:
            object.__setattr__(self, 'vendor_fp8_tflops',
                               self.matrix_fp8_tflops)
        if self.vendor_hbm_bw_gbps <= 0.0:
            object.__setattr__(self, 'vendor_hbm_bw_gbps', self.hbm_bw_gbps)

    def _single_family_tflops(self, family: str) -> float:
        if family == 'fp4':
            return self.matrix_fp4_tflops
        if family == 'int4':
            return self.matrix_int4_tflops
        if family == 'fp8':
            return self.matrix_fp8_tflops
        if family == 'int8':
            return self.matrix_int8_tflops
        if family in ('bf16', 'fp16', 'int16'):
            return self.matrix_bf16_tflops
        if family in ('fp32', 'int32', 'fp64', 'int64'):
            return self.alu_fp32_tflops
        raise KeyError(f'Unsupported compute pipe family: {family!r}')

    def matrix_tflops_for(self,
                          lhs_family: str,
                          rhs_family: str | None = None) -> float:
        """Raw TFLOP/s peak for a (possibly mixed-precision) matmul."""
        lhs = _canonical_family(lhs_family)
        rhs = _canonical_family(rhs_family if rhs_family is not None else lhs)
        w_lhs = _FAMILY_WIDTH_ORDER[lhs]
        w_rhs = _FAMILY_WIDTH_ORDER[rhs]
        r_lhs = self._single_family_tflops(lhs)
        r_rhs = self._single_family_tflops(rhs)
        if w_lhs > w_rhs:
            return r_lhs
        if w_rhs > w_lhs:
            return r_rhs
        return min(r_lhs, r_rhs)

    def hbm_floor_from_lut_us(self) -> float:
        """Floor implied by the smallest LUT entry."""
        nbytes, gbps = self.hbm_lut[0]
        return nbytes / (gbps * 1e9) * 1e6

    def hbm_lut_bw_gbps(self, nbytes: float) -> float:
        """Achieved HBM bandwidth (GB/s) for a transfer of `nbytes`."""
        lut = self.hbm_lut
        if nbytes <= lut[0][0]:
            return lut[0][1] * nbytes / lut[0][0]
        for (b0, g0), (b1, g1) in zip(lut, lut[1:]):
            if nbytes <= b1:
                frac = (nbytes - b0) / (b1 - b0)
                return g0 + frac * (g1 - g0)
        return lut[-1][1]

    @property
    def devices_per_chip(self) -> int:
        """Logical TensorCore devices per physical TPU chip."""
        return self.tpu.cores_per_chip if self.tpu is not None else 1

    def to_params(self) -> dict[str, float]:
        """Raw + derate parameters consumed by roofline expressions."""
        params = {
            'tf_matrix_peak': self.matrix_bf16_tflops,
            'tf_matrix_fp8_peak': self.matrix_fp8_tflops,
            'tf_matrix_int8_peak': self.matrix_int8_tflops,
            'tf_matrix_int4_peak': self.matrix_int4_tflops,
            'tf_matrix_fp4_peak': self.matrix_fp4_tflops,
            'tf_alu_bf16_peak': self.alu_bf16_tflops,
            'tf_alu_fp32_peak': self.alu_fp32_tflops,
            'tf_sfu_peak': self.sfu_tflops,
            'hbm_bw_peak': self.hbm_bw_gbps,
            'comm_bw_raw': self.comm_raw_gbps,
            'compute_derate': self.compute_derate,
            'alu_derate': self.alu_derate,
            'sfu_derate': self.sfu_derate,
            'hbm_derate': self.hbm_derate,
            'comm_derate': self.comm_derate,
            'hbm_floor_us': self.hbm_floor_us,
            'coll_floor_ns': self.collective_floor_ns,
            'coll_hop_ns': self.comm_hop_ns,
            'coll_model': self.collective_model,
            'hbm_model': self.hbm_model,
            'hbm_capacity_gib': self.hbm_capacity_gib,
            'hbm_reserved_gib': self.hbm_reserved_gib,
        }
        if self.tpu is not None:
            params.update(self.tpu.to_params())
        return params

    def source_for(self, name: str) -> str:
        """Provenance string for hardware parameter `name`."""
        del name
        return self.source


def _load_canonical_tpu_specs() -> dict[str, dict[str, Any]]:
    """Loads public TPU specs from `ici-mesh-sharding/tpu_specs.py` if present."""
    candidate = (pathlib.Path(__file__).resolve().parent.parent /
                 'ici-mesh-sharding' / 'tpu_specs.py')
    if candidate.is_file():
        spec = importlib.util.spec_from_file_location('_canon_tpu_specs',
                                                      candidate)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(mod)
                table = getattr(mod, 'PLATFORM_SPECS', None)
                if table:
                    return {k: dict(v) for k, v in table.items()}
            except Exception:  # pylint: disable=broad-except
                pass
    # Matching fallback values synced with `ici-mesh-sharding/tpu_specs.py`.
    return {
        'v4': {
            'devices_per_chip': 1,
            'hbm_gib_per_core': 32.0,
            'peak_bf16_tflops': 275.0,
            'mem_bw_gbs': 1200.0,
            'ici_bw_bidirectional_gbs': 240.0,
            'topology_dim': 3
        },
        'v5e': {
            'devices_per_chip': 1,
            'hbm_gib_per_core': 16.0,
            'peak_bf16_tflops': 197.0,
            'mem_bw_gbs': 819.0,
            'ici_bw_bidirectional_gbs': 400.0,
            'topology_dim': 2
        },
        'v5p': {
            'devices_per_chip': 1,
            'hbm_gib_per_core': 95.0,
            'peak_bf16_tflops': 459.0,
            'mem_bw_gbs': 2765.0,
            'ici_bw_bidirectional_gbs': 1200.0,
            'topology_dim': 3
        },
        'v6e': {
            'devices_per_chip': 1,
            'hbm_gib_per_core': 32.0,
            'peak_bf16_tflops': 918.0,
            'mem_bw_gbs': 1638.0,
            'ici_bw_bidirectional_gbs': 800.0,
            'topology_dim': 2
        },
        'tpu7x': {
            'devices_per_chip': 2,
            'hbm_gib_per_core': 96.0,
            'peak_bf16_tflops': 2307.0,
            'peak_fp8_tflops': 4614.0,
            'mem_bw_gbs': 7380.0,
            'ici_bw_bidirectional_gbs': 1200.0,
            'topology_dim': 3
        },
    }


_CANON = _load_canonical_tpu_specs()

_TPU7X_HBM_LUT = (
    (1024, 6.052663871),
    (2048, 11.79462444),
    (4096, 21.98765558),
    (8192, 44.47242677),
    (16384, 84.93340778),
    (32768, 165.8740529),
    (65536, 321.4732018),
    (131072, 584.1976935),
    (262144, 1036.666861),
    (524288, 1631.743975),
    (1048576, 2533.770322),
    (2097152, 3105.704274),
    (4194304, 3108.875),
)

_T7 = _CANON['tpu7x']
_T7_DEVS = int(_T7['devices_per_chip'])

# TPU v7x (Ironwood): dual-chiplet package, 2 TensorCore devices per chip.
# Default matrix/HBM peaks match XProf's profiled-clock device stats so
# utilization aligns with XProf; vendor peaks come from `tpu_specs.py`.
TPU7X = HardwareSpec(
    name='tpu7x',
    source='tpu_specs.py + XProf TPU v7x device stats + link micro-benchmarks',
    arch='tpu7x',
    matrix_bf16_tflops=1028.75,
    matrix_fp8_tflops=2057.5,
    matrix_int8_tflops=1028.75,
    matrix_int4_tflops=1028.75,
    matrix_fp4_tflops=1028.75,
    alu_bf16_tflops=15.564,
    alu_fp32_tflops=7.782,
    sfu_tflops=1.9456,
    hbm_bw_gbps=3686.1556817920005,
    hbm_capacity_gib=float(_T7['hbm_gib_per_core']),
    hbm_reserved_gib=1.5,
    hbm_floor_us=0.0,
    comm_raw_gbps=100.0,
    comm_derate=0.93243,
    collective_floor_ns=0.0,
    comm_hop_ns=2515.4,
    hbm_lut=_TPU7X_HBM_LUT,
    compute_derate=0.95,
    hbm_derate=3479.0 / 3686.1556817920005,
    tpu=TpuLinks(
        cores_per_chip=_T7_DEVS,
        core_raw_gbps=698.4,
        core_derate=1.0,
        core_hop_ns=858.9,
        chip_raw_gbps=100.0,
        chip_derate=0.93243,
        chip_hop_ns=2515.4,
        extra_hop_ns=455.8,
        links_per_pair=1.0,
    ),
    vendor_bf16_tflops=float(_T7['peak_bf16_tflops']) / _T7_DEVS,
    vendor_fp8_tflops=float(
        _T7.get('peak_fp8_tflops', _T7['peak_bf16_tflops'] * 2.0)) / _T7_DEVS,
    vendor_hbm_bw_gbps=float(_T7['mem_bw_gbs']) / _T7_DEVS,
    clock_source='xprof_profiled_clock',
)


def _spec_from_canon(name: str) -> HardwareSpec:
    """Builds a public Cloud TPU HardwareSpec from `tpu_specs.py`."""
    row = _CANON[name]
    devs = int(row['devices_per_chip'])
    bf16 = float(row['peak_bf16_tflops']) / devs
    fp8 = float(row.get('peak_fp8_tflops',
                        row['peak_bf16_tflops'] * 2.0)) / devs
    hbm_bw = float(row['mem_bw_gbs']) / devs
    topo_dim = int(row.get('topology_dim', 2))
    # Bidirectional total ICI bandwidth divided by 2*topo_dim per-direction links.
    link_uni = float(
        row['ici_bw_bidirectional_gbs']) / (2.0 * max(1, topo_dim) * 2.0)
    return HardwareSpec(
        name=name,
        source='ici-mesh-sharding/tpu_specs.py (public Cloud TPU spec)',
        arch=name,
        matrix_bf16_tflops=bf16,
        matrix_fp8_tflops=fp8,
        matrix_int8_tflops=bf16,
        matrix_int4_tflops=bf16,
        matrix_fp4_tflops=bf16,
        alu_bf16_tflops=bf16 * 0.015,
        alu_fp32_tflops=bf16 * 0.0075,
        sfu_tflops=bf16 * 0.002,
        hbm_bw_gbps=hbm_bw,
        hbm_capacity_gib=float(row['hbm_gib_per_core']),
        hbm_reserved_gib=1.5,
        hbm_floor_us=0.0,
        comm_raw_gbps=link_uni,
        comm_derate=0.90,
        collective_floor_ns=0.0,
        comm_hop_ns=2500.0,
        hbm_lut=((4096, hbm_bw * 0.01), (4194304, hbm_bw * 0.90)),
        compute_derate=0.95,
        hbm_derate=0.90,
        tpu=TpuLinks(
            cores_per_chip=devs,
            core_raw_gbps=hbm_bw * 0.25,
            core_derate=1.0,
            core_hop_ns=850.0,
            chip_raw_gbps=link_uni,
            chip_derate=0.90,
            chip_hop_ns=2500.0,
            extra_hop_ns=500.0,
            links_per_pair=1.0,
        ),
        vendor_bf16_tflops=bf16,
        vendor_fp8_tflops=fp8,
        vendor_hbm_bw_gbps=hbm_bw,
        clock_source='vendor_datasheet_spec',
    )


CLOCK_MODES = frozenset({'xprof', 'spec', 'vendor_l0'})


def with_clock_mode(spec: HardwareSpec,
                    clock_mode: str = 'xprof') -> HardwareSpec:
    """Returns `spec` adjusted for `clock_mode` (`xprof`, `spec`, `vendor_l0`)."""
    mode = clock_mode.strip().lower()
    if mode not in CLOCK_MODES:
        raise ValueError(f'Unknown clock_mode {clock_mode!r}; expected one of'
                         f' {sorted(CLOCK_MODES)}')
    if mode == 'xprof':
        return spec
    scale_bf16 = (spec.vendor_bf16_tflops / spec.matrix_bf16_tflops
                  if spec.matrix_bf16_tflops > 0.0 else 1.0)
    spec_adj = dataclasses.replace(
        spec,
        matrix_bf16_tflops=spec.vendor_bf16_tflops,
        matrix_fp8_tflops=spec.vendor_fp8_tflops,
        matrix_int8_tflops=spec.matrix_int8_tflops * scale_bf16,
        matrix_int4_tflops=spec.matrix_int4_tflops * scale_bf16,
        matrix_fp4_tflops=spec.matrix_fp4_tflops * scale_bf16,
        hbm_bw_gbps=spec.vendor_hbm_bw_gbps,
        clock_source='vendor_datasheet_spec',
    )
    if mode == 'vendor_l0':
        tpu_l0 = (dataclasses.replace(
            spec.tpu, core_derate=1.0, chip_derate=1.0)
                  if spec.tpu is not None else None)
        return dataclasses.replace(
            spec_adj,
            compute_derate=1.0,
            alu_derate=1.0,
            sfu_derate=1.0,
            hbm_derate=1.0,
            comm_derate=1.0,
            clock_source='vendor_l0_peak',
            tpu=tpu_l0,
        )
    return spec_adj


REGISTRY: dict[str, HardwareSpec] = {
    'v4': _spec_from_canon('v4'),
    'v5e': _spec_from_canon('v5e'),
    'v5p': _spec_from_canon('v5p'),
    'v6e': _spec_from_canon('v6e'),
    'tpu7x': TPU7X,
}


def parse_slice_dims(
    slice_str: str, ) -> tuple[HardwareSpec, int, tuple[int, int, int]]:
    """Parses `<tpu>=<dims>` (e.g. `tpu7x=2x2x4`) into `(spec, devices, mesh)`."""
    m = re.fullmatch(r'(\w+)=([\dx]+)', slice_str.strip())
    if not m:
        raise ValueError(f'Bad slice string {slice_str!r}')
    chip = m.group(1).lower()
    if chip not in REGISTRY:
        raise ValueError(
            f'No HardwareSpec for {chip!r}; known: {sorted(REGISTRY)}')
    raw_dims = [int(d) for d in m.group(2).split('x') if d]
    if not raw_dims or any(d <= 0 for d in raw_dims):
        raise ValueError(f'Bad slice dimensions in {slice_str!r}')
    n = 1
    for d in raw_dims:
        n *= d
    if len(raw_dims) == 1:
        mesh = (raw_dims[0], 1, 1)
    elif len(raw_dims) == 2:
        mesh = (raw_dims[0], raw_dims[1], 1)
    else:
        tail = 1
        for d in raw_dims[2:]:
            tail *= d
        mesh = (raw_dims[0], raw_dims[1], tail)
    spec = REGISTRY[chip]
    return spec, n * spec.devices_per_chip, mesh


def parse_slice(slice_str: str) -> tuple[HardwareSpec, int]:
    """Parses `<tpu>=<dims>` into `(spec, device_count)`."""
    spec, devices, _ = parse_slice_dims(slice_str)
    return spec, devices

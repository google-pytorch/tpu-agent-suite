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
"""Unit and end-to-end regression tests for MoE EP AllToAll volume and torus bisection."""

from __future__ import annotations

import unittest
from typing import Any

from package.tests.tpu_train_roofline import RooflineImportGuard

_IMPORT_GUARD = RooflineImportGuard()
api: Any = None
call_spec: Any = None
collective: Any = None
conventions_mod: Any = None
parallelism_sweep: Any = None
presets_mod: Any = None
translator_mod: Any = None
types_mod: Any = None


def setUpModule() -> None:
    global api, call_spec, collective, conventions_mod, parallelism_sweep, presets_mod, translator_mod, types_mod
    (
        api,
        call_spec,
        collective,
        conventions_mod,
        parallelism_sweep,
        presets_mod,
        translator_mod,
        types_mod,
    ) = _IMPORT_GUARD.enter(
        "api",
        "call_spec",
        "core.collective",
        "core.conventions",
        "parallelism_sweep",
        "presets",
        "translator",
        "core.types",
    )


def tearDownModule() -> None:
    _IMPORT_GUARD.exit()


def _moe_spec(
    *,
    regime: str,
    hardware: str = "v7x_2x4x4",
    ep: int = 64,
    ep_comm: str = "all_to_all",
    batch_size: int = 12288,
    seq_len: int = 1024,
    bw_ici: float = 89.0,
) -> dict[str, Any]:
    """Builds a minimal custom MoE RooflineCallSpec exercising ffn/moe."""
    spec: dict[str, Any] = {
        "backend":
        "analytic_roofline",
        "model":
        "custom",
        "model_overrides": {
            "name": "test_moe",
            "L": 1,
            "L_dense": 0,
            "L_moe": 1,
            "D": 7168,
            "E": 256,
            "K": 8,
            "F_expert": 2048,
            "E_shared": 0,
            "F_shared": 2048,
            "H_q": 64,
            "H_kv": 8,
            "D_h": 128,
            "V": 32000,
        },
        "components": [{
            "id": "moe_ffn",
            "component": "ffn/moe",
            "layer_count": "L_moe",
        }],
        "hardware":
        hardware,
        "hw_overrides": {
            "ici_bw_gbs_per_link": bw_ici,
            "d2d_bw_gbs": 600.0,
        },
        "regime":
        regime,
        "parallelism": {
            "tp": 1,
            "ep": ep,
            "dp": 1,
            "attn_dp": ep,
            "ep_comm": ep_comm,
        },
        "backend_options": {
            "analytic_roofline": {
                "conventions": {
                    "ici_bandwidth_model": "per_link",
                    "pricing_model": "first_principles_roofline",
                    "ep_dispatch_collective": ep_comm,
                    "comm_compute_overlap": "none",
                }
            }
        },
    }
    if regime == "decode":
        spec["serving_config"] = {
            "batch_size": batch_size,
            "context_len": seq_len,
            "weight_dtype": "fp8",
            "use_fp8_gemm": True,
            "ep_dispatch_dtype": "fp8",
            "ep_combine_dtype": "bf16",
        }
    elif regime == "prefill":
        spec["serving_config"] = {
            "batch_size": batch_size,
            "prompt_len": seq_len,
            "context_len": seq_len,
            "weight_dtype": "fp8",
            "use_fp8_gemm": True,
            "ep_dispatch_dtype": "fp8",
            "ep_combine_dtype": "bf16",
        }
    else:
        spec["parallelism"] = {
            "tp": 1,
            "ep": ep,
            "fsdp": 1,
            "dp": 1,
            "cp": 1,
            "pp": 1,
            "ep_comm": ep_comm,
        }
        spec["training_config"] = {
            "global_batch_size": batch_size,
            "seq_len": seq_len,
            "remat_policy": "none",
            "optimizer": "adamw",
            "use_fp8_gemm": False,
        }
        spec["backend_options"]["analytic_roofline"]["parameters"] = {
            "ep_dispatch_dtype": "bf16",
            "ep_combine_dtype": "bf16",
        }
    return spec


class AllToAllBisectionHelperTest(unittest.TestCase):
    """Tests exact bisection load and diameter helpers across 1D/2D/3D topologies."""

    def test_bisection_factor_1d_2d_3d_mesh_and_torus(self) -> None:
        bf = collective.all_to_all_bisection_factor
        self.assertEqual(bf((1, 1, 1), full_axis=4), 0.0)
        # 1D open mesh (2) and 1D wraparound torus (4) and odd ring (3)
        self.assertAlmostEqual(bf((2, ), full_axis=4), 0.5, places=12)
        self.assertAlmostEqual(bf((4, ), full_axis=4), 0.5, places=12)
        self.assertAlmostEqual(bf((3, ), full_axis=None), 1.0 / 3.0, places=12)
        # 2D open meshes vs wraparound tori
        self.assertAlmostEqual(bf((2, 2), full_axis=4), 0.5, places=12)
        self.assertAlmostEqual(bf((4, 4), full_axis=16), 1.0, places=12)
        self.assertAlmostEqual(bf((4, 4), full_axis=4), 0.5, places=12)
        self.assertAlmostEqual(bf((16, 16), full_axis=16), 2.0, places=12)
        # 3D asymmetric (2x4x4) is permutation-invariant and equals 0.5
        self.assertAlmostEqual(bf((2, 4, 4), full_axis=4), 0.5, places=12)
        self.assertAlmostEqual(bf((4, 4, 2), full_axis=4), 0.5, places=12)
        # 3D asymmetric (4x4x8) is bottlenecked by the length-8 torus axis (8/8=1.0)
        self.assertAlmostEqual(bf((4, 4, 8), full_axis=4), 1.0, places=12)

    def test_diameter_hops_1d_2d_3d(self) -> None:
        dh = collective.all_to_all_diameter_hops
        self.assertEqual(dh((1, ), full_axis=4), 0.0)
        self.assertEqual(dh((2, ), full_axis=4), 1.0)
        self.assertEqual(dh((2, 4, 4), full_axis=4), 5.0)
        self.assertEqual(dh((4, 4, 4), full_axis=4), 6.0)
        # Open mesh vs wraparound torus vs per-axis torus_axes
        self.assertEqual(dh((4, 4), full_axis=16), 6.0)
        self.assertEqual(dh((4, 4), full_axis=None), 4.0)
        self.assertEqual(
            dh((4, 4, 4), torus_axes=(True, True, False)),
            7.0,
        )
        self.assertAlmostEqual(
            collective.all_to_all_bisection_factor(
                (4, 4, 4), torus_axes=(True, True, False)),
            1.0,
            places=12,
        )

    def test_symmetric_fallback_never_wraps_side_le_2_or_open_subslice(
            self) -> None:
        # Length-2 axes never wrap around even when full_axis is None / bidir=2.0
        self.assertAlmostEqual(
            collective.all_to_all_bisection_factor((2, 2), full_axis=None),
            0.5,
            places=12,
        )
        self.assertAlmostEqual(
            collective._symmetric_all_to_all_bisection_factor(4.0, 3.0, 2.0),
            0.5,
            places=12,
        )
        self.assertAlmostEqual(
            collective._symmetric_all_to_all_diameter_hops(4.0, 3.0, 2.0),
            2.0,
            places=12,
        )
        # 4x4 sub-slice on 16x16 (full_axis=16, slice_chips=256) stays open mesh
        self.assertAlmostEqual(
            collective._symmetric_all_to_all_bisection_factor(
                16.0, 2.0, 2.0, full_axis=16.0, slice_chips=256.0),
            1.0,
            places=12,
        )
        self.assertAlmostEqual(
            collective._symmetric_all_to_all_diameter_hops(16.0,
                                                           2.0,
                                                           2.0,
                                                           full_axis=16.0,
                                                           slice_chips=256.0),
            6.0,
            places=12,
        )
        # 4x4x4 sub-slice inside 8x8x8 (slice_chips=512, full_axis=4) stays open mesh
        self.assertAlmostEqual(
            collective._symmetric_all_to_all_bisection_factor(
                64.0, 3.0, 2.0, full_axis=4.0, slice_chips=512.0),
            1.0,
            places=12,
        )
        self.assertAlmostEqual(
            collective._symmetric_all_to_all_diameter_hops(64.0,
                                                           3.0,
                                                           2.0,
                                                           full_axis=4.0,
                                                           slice_chips=512.0),
            9.0,
            places=12,
        )


class AllToAllCollectiveEvalTest(unittest.TestCase):
    """Tests evaluate_comm_term for AllToAll bandwidth and latency across topologies."""

    def _make_term(self, num_calls: float = 1.0) -> Any:
        return types_mod.CommTerm(
            name="MoE EP Dispatch & Combine AllToAll",
            collective_type="AllToAll",
            axis="EP",
            volume_formula="V",
            comm_group="tp_ep",
            dtype="fp8",
            num_calls=num_calls,
        )

    def test_dual_core_3d_asymmetric_2x4x4_exact_bisection(self) -> None:
        conv = conventions_mod.ModelingConventions(
            ici_bandwidth_model="per_link",
            pricing_model="first_principles_roofline",
        )
        raw_vol = 33_030_144.0
        symbols = {
            "V": raw_vol,
            "EP": 64,
            "BW_ICI": 89.0,
            "BW_D2D": 600.0,
            "ICI_AXES": 3.0,
            "ICI_DIRECTIONS_PER_AXIS": 5.0 / 3.0,
            "ICI_LINK_SHARING": 2.0,
            "ICI_TORUS_MIN_AXIS": 4.0,
        }
        res = collective.evaluate_comm_term(
            self._make_term(),
            symbols,
            conv,
            params={"_ep_alltoall_mesh_dims": [2, 4, 4]},
        )
        # Inter-chip bisection: raw_vol * 0.5 * 2 / 89.0 = raw_vol / 89.0 ns
        # Intra-chip D2D: (1/64) * raw_vol / 600.0 ns
        expected_ns = (raw_vol / 89.0) + ((1.0 / 64.0) * raw_vol / 600.0)
        self.assertAlmostEqual(res.bandwidth_time_ns, expected_ns, places=6)
        self.assertAlmostEqual(res.effective_comm_bytes,
                               raw_vol * (63.0 / 64.0),
                               places=4)

    def test_dual_core_intra_chip_only_ep2_uses_d2d_only(self) -> None:
        conv = conventions_mod.ModelingConventions(
            ici_bandwidth_model="per_link",
            pricing_model="first_principles_roofline",
        )
        raw_vol = 1_000_000.0
        symbols = {
            "V": raw_vol,
            "EP": 2,
            "BW_ICI": 89.0,
            "BW_D2D": 600.0,
            "ICI_AXES": 3.0,
            "ICI_DIRECTIONS_PER_AXIS": 2.0,
            "ICI_LINK_SHARING": 2.0,
        }
        res = collective.evaluate_comm_term(self._make_term(), symbols, conv)
        # 2 cores on 1 chip -> 0 ICI traffic, 0.5 * V over D2D
        self.assertAlmostEqual(res.bandwidth_time_ns,
                               0.5 * raw_vol / 600.0,
                               places=6)

    def test_multi_core_without_d2d_does_not_zero_bandwidth_time(self) -> None:
        conv = conventions_mod.ModelingConventions(
            ici_bandwidth_model="per_link",
            pricing_model="first_principles_roofline",
        )
        raw_vol = 1_000_000.0
        symbols = {
            "V": raw_vol,
            "EP": 2,
            "BW_ICI": 100.0,
            "ICI_AXES": 3.0,
            "ICI_DIRECTIONS_PER_AXIS": 2.0,
            "ICI_LINK_SHARING": 2.0,
        }
        res = collective.evaluate_comm_term(self._make_term(), symbols, conv)
        # BW_D2D omitted -> eff_bw_gbs = 100 * 2 * 3 / 2 = 300 GB/s
        self.assertAlmostEqual(res.effective_comm_bytes, 500_000.0, places=4)
        self.assertAlmostEqual(res.bandwidth_time_ns,
                               500_000.0 / 300.0,
                               places=6)

        # Without BW_D2D under link-latency pricing, no phantom D2D hop is added
        conv_lat = conventions_mod.ModelingConventions(
            ici_bandwidth_model="per_link",
            pricing_model="roofline_with_link_latency",
        )
        sym_ep4_no_d2d = dict(symbols, EP=4, ICI_LATENCY_US=1.0)
        res_ep4 = collective.evaluate_comm_term(self._make_term(num_calls=1.0),
                                                sym_ep4_no_d2d, conv_lat)
        # 2 chips (EP=4 / share=2): 1 chip hop + 0 D2D hops = 1000 ns
        self.assertAlmostEqual(res_ep4.latency_time_ns, 1_000.0, places=4)

    def test_single_core_3d_torus_and_symmetric_fallback(self) -> None:
        conv = conventions_mod.ModelingConventions(
            ici_bandwidth_model="per_link",
            pricing_model="first_principles_roofline",
        )
        raw_vol = 8_000_000.0
        # 4x4x4 single-core torus (64 chips, 3 axes, 2 dirs/axis, c_share=1)
        symbols_4x4x4 = {
            "V": raw_vol,
            "EP": 64,
            "BW_ICI": 100.0,
            "ICI_AXES": 3.0,
            "ICI_DIRECTIONS_PER_AXIS": 2.0,
            "ICI_LINK_SHARING": 1.0,
        }
        res = collective.evaluate_comm_term(self._make_term(), symbols_4x4x4,
                                            conv)
        # Bisection factor = 4 / (4 * 2) = 0.5 -> 0.5 * raw_vol / 100.0
        self.assertAlmostEqual(res.bandwidth_time_ns,
                               0.5 * raw_vol / 100.0,
                               places=6)

        # Sub-slice EP=8 on dual-core 3D open-mesh (n_chips=4 -> eff_axes capped to 2)
        symbols_sub = {
            "V": raw_vol,
            "EP": 8,
            "BW_ICI": 100.0,
            "BW_D2D": 600.0,
            "ICI_AXES": 3.0,
            "ICI_DIRECTIONS_PER_AXIS": 1.0,
            "ICI_LINK_SHARING": 2.0,
        }
        res_sub = collective.evaluate_comm_term(self._make_term(), symbols_sub,
                                                conv)
        # n_chips=4, eff_axes=2 -> side=2, bisect=2/(4*1)=0.5 -> ici = raw_vol*0.5*2/100
        expected_sub = (raw_vol / 100.0) + ((1.0 / 8.0) * raw_vol / 600.0)
        self.assertAlmostEqual(res_sub.bandwidth_time_ns,
                               expected_sub,
                               places=6)

    def test_all_to_all_latency_uses_torus_diameter_not_linear_ring(
            self) -> None:
        conv = conventions_mod.ModelingConventions(
            ici_bandwidth_model="per_link",
            pricing_model="roofline_with_link_latency",
        )
        symbols = {
            "V": 1_000_000.0,
            "EP": 64,
            "BW_ICI": 89.0,
            "BW_D2D": 600.0,
            "ICI_AXES": 3.0,
            "ICI_DIRECTIONS_PER_AXIS": 5.0 / 3.0,
            "ICI_LINK_SHARING": 2.0,
            "ICI_TORUS_MIN_AXIS": 4.0,
            "ICI_LATENCY_US": 1.0,
        }
        res = collective.evaluate_comm_term(
            self._make_term(num_calls=2.0),
            symbols,
            conv,
            params={"_ep_alltoall_mesh_dims": [2, 4, 4]},
        )
        # 5 chip hops + 1 intra-chip D2D hop = 6 hops per call -> 12 us = 12000 ns
        self.assertAlmostEqual(res.latency_time_ns, 12_000.0, places=4)

        # Fallback path without _ep_alltoall_mesh_dims (_symmetric_all_to_all_diameter_hops)
        # 1) 4x4x4 single-core torus (64 chips, 3 axes, 2 dirs/axis): 3 * (4 // 2) = 6 hops
        sym_torus = {
            "V": 1_000_000.0,
            "EP": 64,
            "BW_ICI": 100.0,
            "ICI_AXES": 3.0,
            "ICI_DIRECTIONS_PER_AXIS": 2.0,
            "ICI_LINK_SHARING": 1.0,
            "ICI_LATENCY_US": 1.0,
        }
        res_torus = collective.evaluate_comm_term(
            self._make_term(num_calls=1.0), sym_torus, conv)
        self.assertAlmostEqual(res_torus.latency_time_ns, 6_000.0, places=4)

        # 2) Sub-slice dual-core open mesh (EP=8 -> n_chips=4, eff_axes=2, side=2):
        #    chip_hops = 2 * (2 - 1) = 2, d2d_hops = 1 -> 3 hops per call
        sym_open = {
            "V": 1_000_000.0,
            "EP": 8,
            "BW_ICI": 100.0,
            "BW_D2D": 600.0,
            "ICI_AXES": 3.0,
            "ICI_DIRECTIONS_PER_AXIS": 1.0,
            "ICI_LINK_SHARING": 2.0,
            "ICI_LATENCY_US": 1.0,
        }
        res_open = collective.evaluate_comm_term(
            self._make_term(num_calls=2.0), sym_open, conv)
        self.assertAlmostEqual(res_open.latency_time_ns, 6_000.0, places=4)

    def test_multipod_alltoall_dcn_ici_d2d_decomposition(self) -> None:
        conv = conventions_mod.ModelingConventions(
            ici_bandwidth_model="per_link",
            pricing_model="roofline_with_link_latency",
        )
        raw_vol = 8_000_000.0
        # 2 pods of 8192 chips (8x16x64 intra-pod bisect=8.0, diam=44.0) in chip mode
        sym_2pod = {
            "V": raw_vol,
            "EP": 16384,
            "BW_ICI": 100.0,
            "BW_DCN": 12.5,
            "ICI_AXES": 3.0,
            "ICI_DIRECTIONS_PER_AXIS": 2.0,
            "ICI_LINK_SHARING": 1.0,
            "ICI_SLICE_CHIPS": 8192.0,
            "ICI_TORUS_MIN_AXIS": 4.0,
            "ICI_LATENCY_US": 1.0,
        }
        params_8x16x64 = {"_ep_alltoall_mesh_dims": [8, 16, 64]}
        res_2pod = collective.evaluate_comm_term(
            self._make_term(num_calls=2.0),
            sym_2pod,
            conv,
            params=params_8x16x64,
        )
        expected_bw_2pod = ((raw_vol * 2.0 / 2.0) * 8.0 / 100.0) + (
            (raw_vol * 2.0 * 0.5) / 12.5)
        self.assertAlmostEqual(res_2pod.bandwidth_time_ns,
                               expected_bw_2pod,
                               places=4)
        self.assertAlmostEqual(res_2pod.effective_comm_bytes,
                               raw_vol * 2.0 * (16383.0 / 16384.0),
                               places=2)
        # 44 intra-pod chip hops + 1 DCN hop = 45 hops per call -> 90 us = 90000 ns
        self.assertAlmostEqual(res_2pod.latency_time_ns, 90_000.0, places=4)

        # Dual-core 2-pod (EP=32768, ICI_LINK_SHARING=2.0 -> 16384 chips, 2 pods)
        sym_core_2pod = dict(sym_2pod)
        sym_core_2pod.update({
            "EP": 32768,
            "BW_D2D": 600.0,
            "BW_DCN": 6.25,
            "ICI_LINK_SHARING": 2.0,
        })
        res_core = collective.evaluate_comm_term(
            self._make_term(num_calls=1.0),
            sym_core_2pod,
            conv,
            params=params_8x16x64,
        )
        expected_core_bw = (((raw_vol / 2.0) * 8.0 * 2.0 / 100.0) +
                            ((raw_vol * 0.5) / 6.25) +
                            ((raw_vol / 32768.0) / 600.0))
        self.assertAlmostEqual(res_core.bandwidth_time_ns,
                               expected_core_bw,
                               places=4)
        self.assertAlmostEqual(res_core.effective_comm_bytes,
                               raw_vol * (32767.0 / 32768.0),
                               places=2)
        # 44 chip hops + 1 DCN hop + 1 D2D hop = 46 hops -> 46000 ns
        self.assertAlmostEqual(res_core.latency_time_ns, 46_000.0, places=4)

        # Fractional n_pods (1.5 pods) and 1-chip pods (ICI_SLICE_CHIPS=1)
        sym_frac = {
            "V": raw_vol,
            "EP": 12288,
            "BW_ICI": 100.0,
            "BW_DCN": 12.5,
            "ICI_AXES": 3.0,
            "ICI_DIRECTIONS_PER_AXIS": 2.0,
            "ICI_LINK_SHARING": 1.0,
            "ICI_SLICE_CHIPS": 8192.0,
            "ICI_TORUS_MIN_AXIS": 4.0,
            "ICI_LATENCY_US": 1.0,
        }
        res_frac = collective.evaluate_comm_term(
            self._make_term(num_calls=1.0), sym_frac, conv)
        pod_bisect_8k = collective._symmetric_all_to_all_bisection_factor(
            8192.0, 3.0, 2.0, full_axis=4.0, slice_chips=8192.0)
        pod_diam_8k = collective._symmetric_all_to_all_diameter_hops(
            8192.0, 3.0, 2.0, full_axis=4.0, slice_chips=8192.0)
        expected_frac_bw = (((raw_vol / 1.5) * pod_bisect_8k / 100.0) +
                            ((raw_vol * (0.5 / 1.5)) / 12.5))
        self.assertAlmostEqual(res_frac.bandwidth_time_ns,
                               expected_frac_bw,
                               places=4)
        self.assertAlmostEqual(res_frac.latency_time_ns,
                               (pod_diam_8k + 1.0) * 1_000.0,
                               places=4)

        sym_1chip_pods = {
            "V": raw_vol,
            "EP": 4,
            "BW_ICI": 100.0,
            "BW_DCN": 12.5,
            "ICI_AXES": 1.0,
            "ICI_DIRECTIONS_PER_AXIS": 1.0,
            "ICI_SLICE_CHIPS": 1.0,
            "ICI_LATENCY_US": 1.0,
        }
        res_1chip = collective.evaluate_comm_term(
            self._make_term(num_calls=1.0), sym_1chip_pods, conv)
        self.assertAlmostEqual(res_1chip.bandwidth_time_ns,
                               (raw_vol * 0.75) / 12.5,
                               places=4)
        self.assertAlmostEqual(res_1chip.latency_time_ns, 3_000.0, places=4)

    def test_expert_tp_multipod_dcn_decomposition(self) -> None:
        conv = conventions_mod.ModelingConventions(
            ici_bandwidth_model="per_link",
            pricing_model="roofline_with_link_latency",
        )
        raw_vol = 8_000_000.0
        # EP=128, Expert_TP=2, ICI_LINK_SHARING=2, ICI_SLICE_CHIPS=64 ->
        # ep_share=1 -> n_chips=128 -> 2 pods of 64 chips (DCN + ICI, zero D2D).
        sym_2pod_tp2 = {
            "V": raw_vol,
            "EP": 128,
            "Expert_TP": 2,
            "BW_ICI": 100.0,
            "BW_D2D": 600.0,
            "BW_DCN": 12.5,
            "ICI_AXES": 3.0,
            "ICI_DIRECTIONS_PER_AXIS": 2.0,
            "ICI_LINK_SHARING": 2.0,
            "ICI_SLICE_CHIPS": 64.0,
            "ICI_TORUS_MIN_AXIS": 4.0,
            "ICI_LATENCY_US": 1.0,
        }
        params_4x4x4 = {"_ep_alltoall_mesh_dims": [4, 4, 4]}
        res = collective.evaluate_comm_term(
            self._make_term(num_calls=1.0),
            sym_2pod_tp2,
            conv,
            params=params_4x4x4,
        )
        # 2 pods: 0.5 * raw over DCN, (raw / 2) * bisect(0.5) * c_share(2) / BW_ICI
        expected_bw = ((raw_vol * 0.5) * 0.5 * 2.0 / 100.0) + (
            (raw_vol * 0.5) / 12.5)
        self.assertAlmostEqual(res.bandwidth_time_ns, expected_bw, places=4)
        self.assertAlmostEqual(res.effective_comm_bytes,
                               raw_vol * (127.0 / 128.0),
                               places=2)
        # 6 chip hops + 1 DCN hop + 0 D2D hops = 7 us = 7000 ns
        self.assertAlmostEqual(res.latency_time_ns, 7_000.0, places=4)

        # Halving BW_DCN slows down 2-pod EP=128 because 0.5 * V traverses DCN.
        sym_slow_dcn = dict(sym_2pod_tp2, BW_DCN=6.25)
        res_slow = collective.evaluate_comm_term(
            self._make_term(num_calls=1.0),
            sym_slow_dcn,
            conv,
            params=params_4x4x4,
        )
        self.assertGreater(res_slow.bandwidth_time_ns, res.bandwidth_time_ns)

        # Setting DCN_LATENCY_US prices dcn_hops separately from ICI_LATENCY_US,
        # without affecting single-pod AllToAll latency.
        sym_dcn_lat = dict(sym_2pod_tp2, DCN_LATENCY_US=15.0)
        res_dcn_lat = collective.evaluate_comm_term(
            self._make_term(num_calls=1.0),
            sym_dcn_lat,
            conv,
            params=params_4x4x4,
        )
        # 6 chip hops * 1 us + 1 DCN hop * 15 us = 21 us = 21000 ns
        self.assertAlmostEqual(res_dcn_lat.latency_time_ns, 21_000.0, places=4)
        sym_1pod_dcn_lat = dict(sym_dcn_lat, EP=64)
        res_1pod_dcn_lat = collective.evaluate_comm_term(
            self._make_term(num_calls=1.0),
            sym_1pod_dcn_lat,
            conv,
            params=params_4x4x4,
        )
        self.assertAlmostEqual(res_1pod_dcn_lat.latency_time_ns,
                               6_000.0,
                               places=4)

    def test_ep_allgather_expert_tp_and_hierarchical_ag_latency(self) -> None:
        raw_vol = 16_000_000.0

        def _make_ag_term() -> Any:
            return types_mod.CommTerm(
                name="EP AllGather",
                collective_type="AllGather",
                axis="EP",
                volume_formula="V",
                comm_group="ep",
                dtype="fp8",
                num_calls=1.0,
            )

        base_syms = {
            "V": raw_vol,
            "EP": 16,
            "BW_ICI": 100.0,
            "BW_D2D": 600.0,
            "ICI_AXES": 3.0,
            "ICI_DIRECTIONS_PER_AXIS": 2.0,
            "ICI_LINK_SHARING": 2.0,
            "ICI_LATENCY_US": 1.0,
        }
        # eff_bw_gbs = 100 * 2 * 3 / 2 = 300 GB/s
        conv_flat = conventions_mod.ModelingConventions(
            ici_bandwidth_model="per_link",
            pricing_model="roofline_with_link_latency",
            ep_dispatch_collective="all_gather",
        )
        conv_hier = conventions_mod.ModelingConventions(
            ici_bandwidth_model="per_link",
            pricing_model="roofline_with_link_latency",
            ep_dispatch_collective="hierarchical_ag",
        )

        # Expert_TP=2 -> ep_share=1 -> flat ring over ICI, 15 hops even under hierarchical_ag
        sym_tp2 = dict(base_syms, Expert_TP=2)
        res_tp2_flat = collective.evaluate_comm_term(_make_ag_term(), sym_tp2,
                                                     conv_flat)
        res_tp2_hier = collective.evaluate_comm_term(_make_ag_term(), sym_tp2,
                                                     conv_hier)
        expected_tp2_bw = (raw_vol * (15.0 / 16.0)) / 300.0
        self.assertAlmostEqual(res_tp2_flat.bandwidth_time_ns,
                               expected_tp2_bw,
                               places=4)
        self.assertAlmostEqual(res_tp2_hier.bandwidth_time_ns,
                               expected_tp2_bw,
                               places=4)
        self.assertAlmostEqual(res_tp2_flat.latency_time_ns,
                               15_000.0,
                               places=4)
        self.assertAlmostEqual(res_tp2_hier.latency_time_ns,
                               15_000.0,
                               places=4)

        # Expert_TP=1 -> ep_share=2 -> 2-stage ICI (7/16) + D2D (1/2); hierarchical_ag = 8 hops
        sym_tp1 = dict(base_syms, Expert_TP=1)
        res_tp1_flat = collective.evaluate_comm_term(_make_ag_term(), sym_tp1,
                                                     conv_flat)
        res_tp1_hier = collective.evaluate_comm_term(_make_ag_term(), sym_tp1,
                                                     conv_hier)
        expected_tp1_bw = ((raw_vol * (7.0 / 16.0)) / 300.0 +
                           (raw_vol * 0.5) / 600.0)
        self.assertAlmostEqual(res_tp1_flat.bandwidth_time_ns,
                               expected_tp1_bw,
                               places=4)
        self.assertAlmostEqual(res_tp1_hier.bandwidth_time_ns,
                               expected_tp1_bw,
                               places=4)
        self.assertAlmostEqual(res_tp1_flat.latency_time_ns,
                               15_000.0,
                               places=4)
        self.assertAlmostEqual(res_tp1_hier.latency_time_ns, 8_000.0, places=4)


class MoEAllToAllEndToEndTest(unittest.TestCase):
    """End-to-end tests verifying MoE AllToAll divides volume by EP across all regimes."""

    def _find_ep_comm_term(self, res: Any) -> Any:
        out, _ = res.raw_outputs[0]
        return next(t for t in out.comm_terms if t.axis == "EP")

    def test_decode_prefill_training_divide_routed_volume_by_ep(self) -> None:
        # Decode on v7x_2x4x4 (EP=64, B=12288, S_q=1, K=8, D=7168, disp=1B, comb=2B)
        dec_res = api.evaluate_roofline_spec(
            _moe_spec(regime="decode",
                      hardware="v7x_2x4x4",
                      ep=64,
                      batch_size=12288))
        dec_term = self._find_ep_comm_term(dec_res)
        expected_dec_raw = (12288 / 64) * 1 * 8 * 7168 * (1.0 + 2.0)
        self.assertAlmostEqual(dec_term.raw_volume_bytes,
                               expected_dec_raw,
                               places=2)
        expected_dec_ns = (expected_dec_raw / 89.0) + (
            (1.0 / 64.0) * expected_dec_raw / 600.0)
        self.assertAlmostEqual(dec_term.bandwidth_time_ns,
                               expected_dec_ns,
                               places=2)
        # Verify op_descriptors agree with rolled-up CommTerm
        dec_out, _ = dec_res.raw_outputs[0]
        ep_ops = [op for op in dec_out.op_descriptors if op.comm_axis == "EP"]
        self.assertEqual(len(ep_ops), 1)
        self.assertAlmostEqual(ep_ops[0].ici_bw_ns + ep_ops[0].ici_latency_ns,
                               dec_term.time_ns,
                               places=4)
        # Verify internal EP AllToAll derived metrics do NOT leak into public
        # symbols, parameters.execution, parameters.model, or translator IR.
        for sec in ("execution", "model", "hardware"):
            sec_syms = {
                p["symbol"]
                for p in dec_res.native_result["parameters"][sec]
            }
            self.assertNotIn("EP_alltoall_bisect_factor", sec_syms)
            self.assertNotIn("EP_alltoall_diameter_hops", sec_syms)
            self.assertNotIn("_ep_alltoall_mesh_dims", sec_syms)
            self.assertNotIn("_ep_alltoall_torus_axes", sec_syms)
        for bad_key in (
                "EP_alltoall_bisect_factor",
                "EP_alltoall_diameter_hops",
                "_ep_alltoall_mesh_dims",
                "_ep_alltoall_torus_axes",
        ):
            self.assertNotIn(bad_key, dec_res.symbols)
        ir_out = translator_mod.translate_to_roofline_ir(dec_res)
        ir_syms = {
            p["symbol"]
            for plist in ir_out["parameters"].values()
            for p in plist
        }
        self.assertNotIn("EP_alltoall_bisect_factor", ir_syms)
        self.assertNotIn("EP_alltoall_diameter_hops", ir_syms)
        self.assertNotIn("_ep_alltoall_mesh_dims", ir_syms)
        self.assertNotIn("_ep_alltoall_torus_axes", ir_syms)

        # Prefill on v7x_2x4x4 (EP=64, B=64, S_q=1024, K=8, D=7168, disp=1B, comb=2B)
        pf_res = api.evaluate_roofline_spec(
            _moe_spec(regime="prefill",
                      hardware="v7x_2x4x4",
                      ep=64,
                      batch_size=64,
                      seq_len=1024))
        pf_term = self._find_ep_comm_term(pf_res)
        expected_pf_raw = (64 / 64) * 1024 * 8 * 7168 * (1.0 + 2.0)
        self.assertAlmostEqual(pf_term.raw_volume_bytes,
                               expected_pf_raw,
                               places=2)
        expected_pf_ns = (expected_pf_raw / 89.0) + (
            (1.0 / 64.0) * expected_pf_raw / 600.0)
        self.assertAlmostEqual(pf_term.bandwidth_time_ns,
                               expected_pf_ns,
                               places=2)

        # Training on v7x_2x4x4: doubling EP from 32 to 64 at fixed B halves per-rank raw volume
        tr_ep32 = api.evaluate_roofline_spec(
            _moe_spec(regime="training",
                      hardware="v7x_2x4x4",
                      ep=32,
                      batch_size=128,
                      seq_len=512))
        tr_ep64 = api.evaluate_roofline_spec(
            _moe_spec(regime="training",
                      hardware="v7x_2x4x4",
                      ep=64,
                      batch_size=128,
                      seq_len=512))
        tr32_term = self._find_ep_comm_term(tr_ep32)
        tr64_term = self._find_ep_comm_term(tr_ep64)
        expected_tr64_raw = (128 / 64) * 512 * 8 * 7168 * (2.0 + 2.0) * 2.0
        self.assertAlmostEqual(tr64_term.raw_volume_bytes,
                               expected_tr64_raw,
                               places=2)
        self.assertAlmostEqual(tr32_term.raw_volume_bytes /
                               tr64_term.raw_volume_bytes,
                               2.0,
                               places=6)

    def test_all_gather_ep_does_not_inject_alltoall_symbols(self) -> None:
        ag_res = api.evaluate_roofline_spec(
            _moe_spec(regime="decode",
                      hardware="v7x_2x4x4",
                      ep=64,
                      ep_comm="all_gather",
                      batch_size=12288))
        self.assertNotIn("EP_alltoall_bisect_factor", ag_res.symbols)
        self.assertNotIn("EP_alltoall_diameter_hops", ag_res.symbols)
        ag_params = ag_res.engine_spec.get("parameters") or {}
        self.assertNotIn("_ep_alltoall_mesh_dims", ag_params)
        self.assertNotIn("_ep_alltoall_torus_axes", ag_params)

    def test_parameter_ep_override_controls_alltoall_symbol_injection(
            self) -> None:
        # parallelism.ep=64 overridden to parameters.EP=8 -> must NOT use 2x4x4 mesh dims
        spec_down = _moe_spec(regime="decode",
                              hardware="v7x_2x4x4",
                              ep=64,
                              batch_size=1024)
        spec_down["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        spec_down["backend_options"]["analytic_roofline"]["parameters"] = {
            "EP": 8
        }
        res_down = api.evaluate_roofline_spec(spec_down)
        self.assertEqual(res_down.symbols["EP"], 8)
        self.assertNotIn("EP_alltoall_bisect_factor", res_down.symbols)
        self.assertNotIn("EP_alltoall_diameter_hops", res_down.symbols)
        self.assertNotIn("_ep_alltoall_mesh_dims",
                         res_down.engine_spec["parameters"])
        t_down = self._find_ep_comm_term(res_down)
        # 4 chips symmetric fallback (not 2x4x4): eff_axes=2, side=2 -> diam=2, +1 D2D = 3 us
        self.assertAlmostEqual(t_down.latency_time_ns, 3_000.0, places=4)

        # parallelism.ep=1 overridden to parameters.EP=64 -> MUST use 2x4x4 mesh dims
        spec_up = _moe_spec(regime="decode",
                            hardware="v7x_2x4x4",
                            ep=1,
                            batch_size=12288)
        spec_up["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        spec_up["backend_options"]["analytic_roofline"]["parameters"] = {
            "EP": 64
        }
        res_up = api.evaluate_roofline_spec(spec_up)
        self.assertEqual(res_up.symbols["EP"], 64)
        self.assertNotIn("EP_alltoall_bisect_factor", res_up.symbols)
        self.assertNotIn("EP_alltoall_diameter_hops", res_up.symbols)
        t_up = self._find_ep_comm_term(res_up)
        # 2x4x4 exact: bisect=0.5, diam=5 + 1 D2D = 6 us
        expected_up_bw = (t_up.raw_volume_bytes / 89.0) + (
            (1.0 / 64.0) * t_up.raw_volume_bytes / 600.0)
        self.assertAlmostEqual(t_up.bandwidth_time_ns,
                               expected_up_bw,
                               places=2)
        self.assertAlmostEqual(t_up.latency_time_ns, 6_000.0, places=4)

    def test_open_mesh_ici_directions_override_respected(self) -> None:
        # Custom 4x4 open mesh (ICI_DIRECTIONS_PER_AXIS=1.0)
        custom_spec = _moe_spec(regime="decode",
                                hardware="custom",
                                ep=16,
                                batch_size=1024)
        custom_spec["hw_overrides"] = {"slice_shape": [4, 4]}
        custom_spec["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        custom_spec["backend_options"]["analytic_roofline"][
            "hardware_overrides"] = {
                "Peak_MXU_BF16": 500.0,
                "Peak_MXU_FP8": 1000.0,
                "Peak_VPU": 50.0,
                "BW_HBM": 2000.0,
                "BW_VMEM": 10000.0,
                "BW_ICI": 100.0,
                "BW_DCN": 25.0,
                "HBM_CAPACITY_GB": 64.0,
                "VMEM_CAPACITY_MB": 64.0,
                "ICI_AXES": 2.0,
                "ICI_DIRECTIONS_PER_AXIS": 1.0,
                "ICI_LINK_SHARING": 1.0,
                "ICI_LATENCY_US": 1.0,
                "MXU_DIM": 128,
            }
        res_custom = api.evaluate_roofline_spec(custom_spec)
        t_custom = self._find_ep_comm_term(res_custom)
        # 4x4 open mesh: bisect=1.0 -> raw * 1.0 / 100.0; diam=6.0 -> 6000 ns
        self.assertAlmostEqual(t_custom.bandwidth_time_ns,
                               t_custom.raw_volume_bytes * 1.0 / 100.0,
                               places=4)
        self.assertAlmostEqual(t_custom.latency_time_ns, 6_000.0, places=4)

        # TPU preset v7x_4x4x4 explicitly overridden to open mesh (ICI_DIRECTIONS_PER_AXIS=1.0)
        v7x_open = _moe_spec(regime="decode",
                             hardware="v7x_4x4x4",
                             ep=128,
                             batch_size=12288)
        v7x_open["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        v7x_open["backend_options"]["analytic_roofline"][
            "hardware_overrides"] = {
                "ICI_DIRECTIONS_PER_AXIS": 1.0
            }
        res_v7x_open = api.evaluate_roofline_spec(v7x_open)
        t_v7x_open = self._find_ep_comm_term(res_v7x_open)
        # 4x4x4 open mesh: bisect=1.0, c_share=2, diam=9 + 1 D2D = 10 us
        expected_v7x_bw = (t_v7x_open.raw_volume_bytes * 1.0 * 2.0 / 89.0) + (
            (1.0 / 128.0) * t_v7x_open.raw_volume_bytes / 600.0)
        self.assertAlmostEqual(t_v7x_open.bandwidth_time_ns,
                               expected_v7x_bw,
                               places=2)
        self.assertAlmostEqual(t_v7x_open.latency_time_ns, 10_000.0, places=4)

    def test_expert_tp_dp_chip_granularity_ep_mesh_and_flat_mode(self) -> None:
        # Expert_TP=2 and DP=2 divide AllToAll raw volume by DP * EP * Expert_TP
        spec = _moe_spec(regime="decode",
                         hardware="v7x_2x4x4",
                         ep=16,
                         batch_size=4096)
        spec["parallelism"] = {
            "tp": 2,
            "expert_tp": 2,
            "ep": 16,
            "dp": 2,
            "attn_dp": 32,
            "ep_comm": "all_to_all",
        }
        res = api.evaluate_roofline_spec(spec)
        term = self._find_ep_comm_term(res)
        expected_raw = (4096 / 2) * 1 * 8 * 7168 / (16 * 2) * (1.0 + 2.0)
        self.assertAlmostEqual(term.raw_volume_bytes, expected_raw, places=2)

        # Sub-slice ep_mesh=[4, 4, 4] on v7x_4x4x8 (dp=2, device_granularity='chip'):
        # exercises the explicit sub-slice ep_mesh branch. Two axes match full 4-chip
        # torus axes (4/8=0.5, 2 hops each); third axis is a 4-chip segment of the 8-long
        # ring (open mesh: 4/4=1.0, 3 hops) -> bisect=1.0, diameter=7.0.
        sub_chip_spec = _moe_spec(regime="decode",
                                  hardware="v7x_4x4x8",
                                  ep=64,
                                  batch_size=4096)
        sub_chip_spec["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        sub_chip_spec["parallelism"] = {
            "tp": 1,
            "ep_mesh": [4, 4, 4],
            "dp": 2,
            "attn_dp": 128,
            "ep_comm": "all_to_all",
            "device_granularity": "chip",
        }
        sub_chip_res = api.evaluate_roofline_spec(sub_chip_spec)
        sub_chip_term = self._find_ep_comm_term(sub_chip_res)
        self.assertNotIn("EP_alltoall_bisect_factor", sub_chip_res.symbols)
        self.assertNotIn("EP_alltoall_diameter_hops", sub_chip_res.symbols)
        self.assertAlmostEqual(sub_chip_term.bandwidth_time_ns,
                               sub_chip_term.raw_volume_bytes * 1.0 / 89.0,
                               places=4)
        self.assertAlmostEqual(sub_chip_term.latency_time_ns,
                               7_000.0,
                               places=4)

        # Logical 1D ep_mesh=[16] on v5p_4x4x4 (no 16-chip physical axis): must NOT
        # use 16-chip torus dims, falling back cleanly to symmetric estimate.
        logical_spec = _moe_spec(regime="training",
                                 hardware="v5p_4x4x4",
                                 ep=16,
                                 batch_size=256,
                                 seq_len=512)
        logical_spec["parallelism"] = {
            "tp": 1,
            "ep_mesh": [16],
            "fsdp": 4,
            "dp": 1,
            "cp": 1,
            "pp": 1,
            "ep_comm": "all_to_all",
        }
        logical_res = api.evaluate_roofline_spec(logical_spec)
        self.assertNotIn("EP_alltoall_bisect_factor", logical_res.symbols)
        self.assertNotIn("EP_alltoall_diameter_hops", logical_res.symbols)
        self.assertNotIn("_ep_alltoall_mesh_dims",
                         logical_res.engine_spec["parameters"])
        logical_term = self._find_ep_comm_term(logical_res)
        sym_bisect_16 = collective._symmetric_all_to_all_bisection_factor(
            16.0, 3.0, 2.0, full_axis=4.0, slice_chips=64.0)
        self.assertAlmostEqual(logical_term.bandwidth_time_ns,
                               logical_term.raw_volume_bytes * sym_bisect_16 /
                               89.0,
                               places=4)

        # flat_per_device mode: exact raw * (EP-1)/EP / BW_ICI_FLAT (or BW_ICI)
        flat_spec = _moe_spec(regime="decode",
                              hardware="v7x_2x4x4",
                              ep=64,
                              batch_size=12288)
        flat_spec["backend_options"]["analytic_roofline"]["conventions"][
            "ici_bandwidth_model"] = "flat_per_device"
        flat_res = api.evaluate_roofline_spec(flat_spec)
        flat_term = self._find_ep_comm_term(flat_res)
        flat_bw = float(
            flat_res.symbols.get("BW_ICI_FLAT", flat_res.symbols["BW_ICI"]))
        expected_flat_ns = flat_term.raw_volume_bytes * (63.0 / 64.0) / flat_bw
        self.assertAlmostEqual(flat_term.bandwidth_time_ns,
                               expected_flat_ns,
                               places=4)

    def test_ep_dispatch_collective_none_and_wrapped_dict_inject_symbols(
            self) -> None:
        # Explicit None in conventions (default in ModelingConventions) -> AllToAll
        spec_none = _moe_spec(regime="decode",
                              hardware="v7x_2x4x4",
                              ep=64,
                              batch_size=12288)
        spec_none["parallelism"].pop("ep_comm", None)
        spec_none["backend_options"]["analytic_roofline"]["conventions"][
            "ep_dispatch_collective"] = None
        spec_none["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        res_none = api.evaluate_roofline_spec(spec_none)
        t_none = self._find_ep_comm_term(res_none)
        expected_none_bw = (t_none.raw_volume_bytes / 89.0) + (
            (1.0 / 64.0) * t_none.raw_volume_bytes / 600.0)
        self.assertAlmostEqual(t_none.bandwidth_time_ns,
                               expected_none_bw,
                               places=2)
        self.assertAlmostEqual(t_none.latency_time_ns, 6_000.0, places=4)

        # Wrapped {"value": "all_to_all", "rationale": ...} -> AllToAll
        spec_wrapped = _moe_spec(regime="decode",
                                 hardware="v7x_2x4x4",
                                 ep=64,
                                 batch_size=12288)
        spec_wrapped["parallelism"].pop("ep_comm", None)
        spec_wrapped["backend_options"]["analytic_roofline"]["conventions"][
            "ep_dispatch_collective"] = {
                "value": "all_to_all",
                "rationale": "explicit rationale",
            }
        spec_wrapped["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        res_wrapped = api.evaluate_roofline_spec(spec_wrapped)
        t_wrapped = self._find_ep_comm_term(res_wrapped)
        self.assertAlmostEqual(t_wrapped.bandwidth_time_ns,
                               expected_none_bw,
                               places=2)
        self.assertAlmostEqual(t_wrapped.latency_time_ns, 6_000.0, places=4)

    def test_subslice_ep_open_mesh_presets_no_false_torus_wraparound(
            self) -> None:
        # 1) v6e_16x16 EP=16 -> 4x4 open mesh (bisect=1.0, diam=6.0), not 4x4 torus
        v6e_spec = {
            "backend":
            "analytic_roofline",
            "model":
            "custom",
            "model_overrides": {
                "L": 1,
                "L_dense": 0,
                "L_moe": 1,
                "D": 4096,
                "E": 256,
                "K": 8,
                "F_expert": 2048,
                "H_q": 32,
                "H_kv": 8,
                "D_h": 128,
                "V": 32000,
            },
            "components": [{
                "id": "moe_ffn",
                "component": "ffn/moe",
                "layer_count": "L_moe",
            }],
            "hardware":
            "v6e_16x16",
            "regime":
            "decode",
            "parallelism": {
                "tp": 1,
                "ep": 16,
                "dp": 1,
                "attn_dp": 16,
                "ep_comm": "all_to_all",
            },
            "serving_config": {
                "batch_size": 1024,
                "context_len": 1024
            },
            "backend_options": {
                "analytic_roofline": {
                    "conventions": {
                        "pricing_model": "roofline_with_link_latency"
                    }
                }
            },
        }
        v6e_res = api.evaluate_roofline_spec(v6e_spec)
        v6e_term = self._find_ep_comm_term(v6e_res)
        self.assertAlmostEqual(v6e_term.raw_volume_bytes,
                               8_388_608.0,
                               places=2)
        self.assertAlmostEqual(v6e_term.bandwidth_time_ns, 83_886.08, places=2)
        self.assertAlmostEqual(v6e_term.latency_time_ns, 6_000.0, places=2)

        # 2) v7x_2x4x4 EP=16 (n_chips=8 -> 2x2x2 open mesh) vs EP=64 (full 2x4x4)
        for ep_val, exp_lat in ((16, 4_000.0), (64, 6_000.0)):
            s = _moe_spec(regime="decode",
                          hardware="v7x_2x4x4",
                          ep=ep_val,
                          batch_size=1024,
                          bw_ici=100.0)
            s["parallelism"]["dp"] = 64 // ep_val
            s["parallelism"]["attn_dp"] = 64
            s["backend_options"]["analytic_roofline"]["conventions"][
                "pricing_model"] = "roofline_with_link_latency"
            r = api.evaluate_roofline_spec(s)
            t = self._find_ep_comm_term(r)
            self.assertAlmostEqual(t.latency_time_ns, exp_lat, places=2)
            # EP=16 (n_chips=8) must have bisect=0.5 -> ici_bw = raw*0.5*2/100
            if ep_val == 16:
                expected_bw = (t.raw_volume_bytes / 100.0) + (
                    (1.0 / 16.0) * t.raw_volume_bytes / 600.0)
                self.assertAlmostEqual(t.bandwidth_time_ns,
                                       expected_bw,
                                       places=2)

        # 3) v7x_4x4x4 n_chips=2,4,8 (EP=4,8,16): side=2 open mesh (bisect=0.5, not 0.25)
        for n_chips in (2, 4, 8):
            ep_val = 2 * n_chips
            s = _moe_spec(regime="decode",
                          hardware="v7x_4x4x4",
                          ep=ep_val,
                          batch_size=1024,
                          bw_ici=100.0)
            s["parallelism"]["dp"] = 128 // ep_val
            s["parallelism"]["attn_dp"] = 128
            s["backend_options"]["analytic_roofline"]["conventions"][
                "pricing_model"] = "roofline_with_link_latency"
            r = api.evaluate_roofline_spec(s)
            t = self._find_ep_comm_term(r)
            expected_bw = (t.raw_volume_bytes / 100.0) + (
                (1.0 / ep_val) * t.raw_volume_bytes / 600.0)
            self.assertAlmostEqual(t.bandwidth_time_ns, expected_bw, places=2)
            self.assertAlmostEqual(t.latency_time_ns,
                                   (n_chips.bit_length()) * 1_000.0,
                                   places=2)

    def test_expert_tp_occupies_chip_cores_and_non_ep_alltoall_uses_ici(
            self) -> None:
        # v7x_2x2x1 tp=2, expert_tp=2, ep=2, dp=2: Expert_TP=2 occupies both
        # cores per chip, so EP=2 crosses 2 chips over BW_ICI=100 GB/s (0 D2D).
        spec_2x2x1 = {
            "backend":
            "analytic_roofline",
            "model":
            "custom",
            "model_overrides": {
                "L": 1,
                "L_dense": 0,
                "L_moe": 1,
                "D": 4096,
                "E": 16,
                "K": 2,
                "F_expert": 2048,
                "H_q": 32,
                "H_kv": 8,
                "D_h": 128,
                "V": 32000,
            },
            "components": [{
                "id": "moe_ffn",
                "component": "ffn/moe",
                "layer_count": "L_moe",
            }],
            "hardware":
            "v7x_2x2x1",
            "regime":
            "decode",
            "parallelism": {
                "tp": 2,
                "expert_tp": 2,
                "ep": 2,
                "dp": 2,
                "attn_dp": 4,
                "ep_comm": "all_to_all",
            },
            "serving_config": {
                "batch_size": 1024,
                "context_len": 1024
            },
            "backend_options": {
                "analytic_roofline": {
                    "conventions": {
                        "pricing_model": "roofline_with_link_latency"
                    }
                }
            },
        }
        res_2x2x1 = api.evaluate_roofline_spec(spec_2x2x1)
        term_2x2x1 = self._find_ep_comm_term(res_2x2x1)
        self.assertAlmostEqual(term_2x2x1.raw_volume_bytes,
                               4_194_304.0,
                               places=2)
        self.assertAlmostEqual(term_2x2x1.effective_comm_bytes,
                               2_097_152.0,
                               places=2)
        # 2 chips sharing links (c_share=2): raw * bisect(0.5) * 2 / 100 = 41943.04 ns
        self.assertAlmostEqual(term_2x2x1.bandwidth_time_ns,
                               41_943.04,
                               places=2)
        self.assertAlmostEqual(term_2x2x1.latency_time_ns, 1_000.0, places=2)

        # v7x_2x4x4 tp=2, expert_tp=2, ep=16, dp=2: EP spans 16 chips (not 8)
        spec_16 = dict(spec_2x2x1)
        spec_16["hardware"] = "v7x_2x4x4"
        spec_16["parallelism"] = {
            "tp": 2,
            "expert_tp": 2,
            "ep": 16,
            "dp": 2,
            "attn_dp": 32,
            "ep_comm": "all_to_all",
        }
        res_16 = api.evaluate_roofline_spec(spec_16)
        term_16 = self._find_ep_comm_term(res_16)
        expected_bisect_16 = collective._symmetric_all_to_all_bisection_factor(
            16.0, 3.0, 5.0 / 3.0, full_axis=4.0, slice_chips=32.0)
        expected_bw_16 = term_16.raw_volume_bytes * expected_bisect_16 * 2.0 / 100.0
        self.assertAlmostEqual(term_16.bandwidth_time_ns,
                               expected_bw_16,
                               places=2)

        # Non-EP AllToAll (axis="CP", CP=2) on v7x_2x4x4 must not divide CP by c_share
        cp_spec = {
            "backend":
            "analytic_roofline",
            "model":
            "custom",
            "model_overrides":
            spec_2x2x1["model_overrides"],
            "components": [{
                "id": "cp_a2a",
                "component": "primitives/collective_op",
                "layer_count": 1,
                "params": {
                    "collective_type": "AllToAll",
                    "axis": "CP",
                    "payload_bytes": "1048576",
                },
            }],
            "hardware":
            "v7x_2x4x4",
            "regime":
            "training",
            "parallelism": {
                "tp": 1,
                "ep": 1,
                "dp": 32,
                "cp": 2,
                "fsdp": 1,
                "pp": 1,
            },
            "training_config": {
                "global_batch_size": 64,
                "seq_len": 1024
            },
            "backend_options": {
                "analytic_roofline": {
                    "conventions": {
                        "pricing_model": "roofline_with_link_latency"
                    }
                }
            },
        }
        cp_res = api.evaluate_roofline_spec(cp_spec)
        cp_term = cp_res.raw_outputs[0][0].comm_terms[0]
        self.assertAlmostEqual(cp_term.raw_volume_bytes, 1_048_576.0, places=2)
        self.assertAlmostEqual(cp_term.bandwidth_time_ns,
                               1_048_576.0 * 0.5 * 2.0 / 100.0,
                               places=2)
        self.assertAlmostEqual(cp_term.latency_time_ns, 1_000.0, places=2)

    def test_multipod_dcn_preset_excludes_pod_count_from_ici_axes(
            self) -> None:
        # Cross-pod EP=16384 on v7x_2pods_16K: ICI_AXES=3 (8x16x64), not 4 (2x8x16x64)
        spec_cross = {
            "backend":
            "analytic_roofline",
            "model":
            "custom",
            "model_overrides": {
                "L": 1,
                "L_dense": 0,
                "L_moe": 1,
                "D": 4096,
                "E": 32768,
                "K": 8,
                "F_expert": 2048,
                "H_q": 32,
                "H_kv": 8,
                "D_h": 128,
                "V": 32000,
            },
            "components": [{
                "id": "moe_ffn",
                "component": "ffn/moe",
                "layer_count": "L_moe",
            }],
            "hardware":
            "v7x_2pods_16K",
            "regime":
            "training",
            "parallelism": {
                "tp": 1,
                "ep": 16384,
                "fsdp": 1,
                "dp": 1,
                "cp": 1,
                "pp": 1,
            },
            "training_config": {
                "global_batch_size": 32768,
                "seq_len": 1024
            },
            "backend_options": {
                "analytic_roofline": {
                    "conventions": {
                        "pricing_model": "roofline_with_link_latency"
                    }
                }
            },
        }
        res_cross = api.evaluate_roofline_spec(spec_cross)
        self.assertEqual(res_cross.symbols["ICI_AXES"], 3.0)
        self.assertEqual(res_cross.symbols["ICI_DIRECTIONS_PER_AXIS"], 2.0)

        # Single-pod EP=8192 with dp=2 on v7x_2pods_16K matches 8x16x64 ICI torus
        spec_pod = dict(spec_cross)
        spec_pod["parallelism"] = {
            "tp": 1,
            "ep": 8192,
            "fsdp": 1,
            "dp": 2,
            "cp": 1,
            "pp": 1,
        }
        res_pod = api.evaluate_roofline_spec(spec_pod)
        self.assertEqual(res_pod.symbols["ICI_AXES"], 3.0)

        # Cross-pod EP must never be faster or lower-latency than single-pod EP
        t_1pod = self._find_ep_comm_term(res_pod)
        t_2pod = self._find_ep_comm_term(res_cross)
        expected_1pod_bw = t_1pod.raw_volume_bytes * 8.0 / 100.0
        self.assertAlmostEqual(t_1pod.bandwidth_time_ns,
                               expected_1pod_bw,
                               places=2)
        self.assertEqual(t_1pod.raw_volume_bytes, t_2pod.raw_volume_bytes)
        self.assertGreaterEqual(t_2pod.bandwidth_time_ns,
                                t_1pod.bandwidth_time_ns - 1e-6)
        self.assertGreater(t_2pod.latency_time_ns, t_1pod.latency_time_ns)
        self.assertAlmostEqual(t_1pod.latency_time_ns, 88_000.0, places=4)
        self.assertAlmostEqual(t_2pod.latency_time_ns, 90_000.0, places=4)

        # Halving BW_DCN slows down 2-pod EP (not 1-pod EP)
        spec_slow_dcn = dict(spec_cross)
        spec_slow_dcn["hw_overrides"] = {"BW_DCN": 6.25}
        res_slow_dcn = api.evaluate_roofline_spec(spec_slow_dcn)
        t_slow_dcn = self._find_ep_comm_term(res_slow_dcn)
        self.assertGreater(t_slow_dcn.bandwidth_time_ns,
                           t_1pod.bandwidth_time_ns)
        self.assertAlmostEqual(
            t_slow_dcn.bandwidth_time_ns,
            (t_slow_dcn.raw_volume_bytes * 0.5 * 8.0 / 100.0) +
            (t_slow_dcn.raw_volume_bytes * 0.5 / 6.25),
            places=2,
        )

        # 4D ep_mesh=[2, 8, 16, 64] on v7x_2pods_16K & 4-pod EP=32768 on v7x_4pods_32K
        spec_4d = dict(spec_cross)
        spec_4d["parallelism"] = {
            "tp": 1,
            "ep_mesh": [2, 8, 16, 64],
            "fsdp": 1,
            "dp": 1,
            "cp": 1,
            "pp": 1,
        }
        res_4d = api.evaluate_roofline_spec(spec_4d)
        t_4d = self._find_ep_comm_term(res_4d)
        self.assertAlmostEqual(t_4d.bandwidth_time_ns,
                               t_2pod.bandwidth_time_ns,
                               places=4)
        self.assertAlmostEqual(t_4d.latency_time_ns, 90_000.0, places=4)

        spec_4pod = dict(spec_cross)
        spec_4pod["hardware"] = "v7x_4pods_32K"
        spec_4pod["parallelism"] = {
            "tp": 1,
            "ep": 32768,
            "fsdp": 1,
            "dp": 1,
            "cp": 1,
            "pp": 1,
        }
        spec_4pod["training_config"] = {
            "global_batch_size": 65536,
            "seq_len": 1024,
        }
        res_4pod = api.evaluate_roofline_spec(spec_4pod)
        t_4pod = self._find_ep_comm_term(res_4pod)
        self.assertAlmostEqual(t_4pod.latency_time_ns, 94_000.0, places=4)

        # Core-mode cross-pod EP=32768 on v7x_2pods_16K (2 cores/chip -> 16384 chips)
        spec_core = dict(spec_cross)
        spec_core["parallelism"] = {
            "tp": 1,
            "ep": 32768,
            "fsdp": 1,
            "dp": 1,
            "cp": 1,
            "pp": 1,
        }
        spec_core["training_config"] = {
            "global_batch_size": 65536,
            "seq_len": 1024,
        }
        res_core = api.evaluate_roofline_spec(spec_core)
        t_core = self._find_ep_comm_term(res_core)
        self.assertAlmostEqual(res_core.symbols["ICI_LINK_SHARING"],
                               2.0,
                               places=12)
        self.assertAlmostEqual(t_core.latency_time_ns, 92_000.0, places=4)

        # Fractional n_pods (EP=12288 on v7x_2pods_16K) bounds ICI to ICI_SLICE_CHIPS
        spec_frac = dict(spec_cross)
        spec_frac["parallelism"] = {
            "tp": 1,
            "ep": 12288,
            "fsdp": 1,
            "dp": 1,
            "cp": 1,
            "pp": 1,
        }
        spec_frac["training_config"] = {
            "global_batch_size": 24576,
            "seq_len": 1024,
        }
        res_frac = api.evaluate_roofline_spec(spec_frac)
        self.assertNotIn("_ep_alltoall_mesh_dims",
                         res_frac.engine_spec["parameters"])
        t_frac = self._find_ep_comm_term(res_frac)
        self.assertGreater(t_frac.bandwidth_time_ns, 0.0)

        # 4D ep_mesh=[2, 8, 16, 32] on v7x_4pods_32K has product 8192 == pod_chips
        # but 4 active axes (> 3 ICI axes): must NOT falsely match single-pod
        # ici_topo=(8, 16, 64). Same for [4, 8, 16, 32] at 2 * pod_chips.
        for non_pod_mesh, gbs in (([2, 8, 16, 32], 32768), ([4, 8, 16,
                                                             32], 65536)):
            spec_non_pod = dict(spec_4pod)
            spec_non_pod["parallelism"] = {
                "tp": 1,
                "ep_mesh": non_pod_mesh,
                "fsdp": 1,
                "dp": 1,
                "cp": 1,
                "pp": 1,
            }
            spec_non_pod["training_config"] = {
                "global_batch_size": gbs,
                "seq_len": 1024,
            }
            res_non_pod = api.evaluate_roofline_spec(spec_non_pod)
            self.assertNotIn("_ep_alltoall_mesh_dims",
                             res_non_pod.engine_spec["parameters"])

        # Leading-1 4D ep_mesh=[1, 8, 16, 64] on v7x_4pods_32K is 1 pod -> matches
        spec_1pod_mesh = dict(spec_4pod)
        spec_1pod_mesh["parallelism"] = {
            "tp": 1,
            "ep_mesh": [1, 8, 16, 64],
            "fsdp": 1,
            "dp": 1,
            "cp": 1,
            "pp": 1,
        }
        spec_1pod_mesh["training_config"] = {
            "global_batch_size": 32768,
            "seq_len": 1024,
        }
        res_1pod_mesh = api.evaluate_roofline_spec(spec_1pod_mesh)
        t_1pod_mesh = self._find_ep_comm_term(res_1pod_mesh)
        self.assertAlmostEqual(
            t_1pod_mesh.bandwidth_time_ns,
            t_1pod_mesh.raw_volume_bytes * 8.0 / 100.0,
            places=4,
        )
        self.assertAlmostEqual(t_1pod_mesh.latency_time_ns,
                               t_1pod.latency_time_ns,
                               places=4)

    def test_explicit_hw_overrides_for_torus_axes_slice_and_link_sharing(
            self) -> None:
        # 1) ICI_TORUS_MIN_AXIS override recomputes ICI_DIRECTIONS_PER_AXIS consistently:
        #    - v7x_4x4x4 with ICI_TORUS_MIN_AXIS=8 -> open mesh (dirs=1.0, bisect=1.0, diam=9.0)
        #    - v6e_4x4 with ICI_TORUS_MIN_AXIS=4 -> full torus (dirs=2.0, bisect=0.5, diam=4.0)
        #    - v7x_2x4x4 with ICI_TORUS_MIN_AXIS=2 -> length-2 never wraps (dirs=5/3)
        sp_min = _moe_spec(regime="decode",
                           hardware="v7x_4x4x4",
                           ep=128,
                           batch_size=4096)
        sp_min["hw_overrides"] = {"ICI_TORUS_MIN_AXIS": 8}
        sp_min["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        r_min = api.evaluate_roofline_spec(sp_min)
        t_min = self._find_ep_comm_term(r_min)
        self.assertEqual(r_min.symbols["ICI_TORUS_MIN_AXIS"], 8)
        self.assertAlmostEqual(r_min.symbols["ICI_DIRECTIONS_PER_AXIS"],
                               1.0,
                               places=12)
        expected_min_bw = (t_min.raw_volume_bytes * 1.0 * 2.0 / 100.0) + (
            (1.0 / 128.0) * t_min.raw_volume_bytes / 600.0)
        self.assertAlmostEqual(t_min.bandwidth_time_ns,
                               expected_min_bw,
                               places=2)
        self.assertAlmostEqual(t_min.latency_time_ns, 10_000.0, places=4)

        sp_v6e_torus = _moe_spec(regime="decode",
                                 hardware="v6e_4x4",
                                 ep=16,
                                 batch_size=4096)
        sp_v6e_torus["hw_overrides"] = {"ICI_TORUS_MIN_AXIS": 4}
        sp_v6e_torus["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        r_v6e_torus = api.evaluate_roofline_spec(sp_v6e_torus)
        t_v6e_torus = self._find_ep_comm_term(r_v6e_torus)
        self.assertEqual(r_v6e_torus.symbols["ICI_TORUS_MIN_AXIS"], 4)
        self.assertAlmostEqual(r_v6e_torus.symbols["ICI_DIRECTIONS_PER_AXIS"],
                               2.0,
                               places=12)
        self.assertAlmostEqual(t_v6e_torus.bandwidth_time_ns,
                               t_v6e_torus.raw_volume_bytes * 0.5 / 100.0,
                               places=2)
        self.assertAlmostEqual(t_v6e_torus.latency_time_ns, 4_000.0, places=4)

        sp_v7x_len2 = _moe_spec(regime="decode",
                                hardware="v7x_2x4x4",
                                ep=64,
                                batch_size=4096)
        sp_v7x_len2["hw_overrides"] = {"ICI_TORUS_MIN_AXIS": 2}
        r_v7x_len2 = api.evaluate_roofline_spec(sp_v7x_len2)
        t_v7x_len2 = self._find_ep_comm_term(r_v7x_len2)
        self.assertAlmostEqual(r_v7x_len2.symbols["ICI_DIRECTIONS_PER_AXIS"],
                               5.0 / 3.0,
                               places=12)
        expected_len2_bw = (t_v7x_len2.raw_volume_bytes * 0.5 * 2.0 /
                            100.0) + ((1.0 / 64.0) *
                                      t_v7x_len2.raw_volume_bytes / 600.0)
        self.assertAlmostEqual(t_v7x_len2.bandwidth_time_ns,
                               expected_len2_bw,
                               places=2)

        # 2) Custom hardware with ICI_LINK_SHARING=2.0 (without tensor_cores_per_chip):
        #    EP=16 spans 8 chips on a 16-chip 4x4 slice -> must NOT inject 16-chip constants
        sp_custom = {
            "backend":
            "analytic_roofline",
            "model":
            "custom",
            "model_overrides": {
                "L": 1,
                "L_dense": 0,
                "L_moe": 1,
                "D": 4096,
                "E": 64,
                "K": 4,
                "F_expert": 2048,
                "H_q": 32,
                "H_kv": 8,
                "D_h": 128,
                "V": 32000,
            },
            "components": [{
                "id": "moe_ffn",
                "component": "ffn/moe",
                "layer_count": "L_moe",
            }],
            "hardware":
            "custom",
            "hw_overrides": {
                "slice_shape": [4, 4]
            },
            "regime":
            "decode",
            "parallelism": {
                "tp": 1,
                "ep": 16,
                "dp": 1
            },
            "serving_config": {
                "batch_size": 1024,
                "context_len": 1024
            },
            "backend_options": {
                "analytic_roofline": {
                    "hardware_overrides": {
                        "Peak_MXU_BF16": 500.0,
                        "Peak_MXU_FP8": 1000.0,
                        "Peak_VPU": 50.0,
                        "BW_HBM": 2000.0,
                        "BW_VMEM": 10000.0,
                        "BW_ICI": 100.0,
                        "BW_DCN": 25.0,
                        "BW_D2D": 600.0,
                        "HBM_CAPACITY_GB": 64.0,
                        "VMEM_CAPACITY_MB": 64.0,
                        "ICI_AXES": 2.0,
                        "ICI_DIRECTIONS_PER_AXIS": 2.0,
                        "ICI_LINK_SHARING": 2.0,
                        "ICI_LATENCY_US": 1.0,
                        "MXU_DIM": 128,
                    }
                }
            },
        }
        r_cust = api.evaluate_roofline_spec(sp_custom)
        self.assertNotIn("_ep_alltoall_mesh_dims",
                         r_cust.engine_spec["parameters"])
        t_cust = self._find_ep_comm_term(r_cust)
        sym_bisect = collective._symmetric_all_to_all_bisection_factor(
            8.0, 2.0, 2.0, slice_chips=16.0)
        expected_cust_bw = (
            (t_cust.raw_volume_bytes * sym_bisect * 2.0 / 100.0) +
            ((1.0 / 16.0) * t_cust.raw_volume_bytes / 600.0))
        self.assertAlmostEqual(t_cust.bandwidth_time_ns,
                               expected_cust_bw,
                               places=4)

        # 3) Conflicting ICI_AXES or ICI_SLICE_CHIPS overrides disable exact-dim injection
        sp_axes = _moe_spec(regime="decode",
                            hardware="v7x_4x4x4",
                            ep=128,
                            batch_size=4096)
        sp_axes["hw_overrides"] = {"ICI_AXES": 2}
        r_axes = api.evaluate_roofline_spec(sp_axes)
        self.assertNotIn("_ep_alltoall_mesh_dims",
                         r_axes.engine_spec["parameters"])

        sp_slice = _moe_spec(regime="decode",
                             hardware="v7x_4x4x4",
                             ep=128,
                             batch_size=4096)
        sp_slice["hw_overrides"] = {"ICI_SLICE_CHIPS": 512}
        r_slice = api.evaluate_roofline_spec(sp_slice)
        self.assertNotIn("_ep_alltoall_mesh_dims",
                         r_slice.engine_spec["parameters"])

        # 4) Echoing a preset's own ICI_DIRECTIONS_PER_AXIS (5/3 on v7x_2x4x4) is idempotent,
        #    while overriding to a different fractional value (1.5) falls back to symmetric
        sp_echo = _moe_spec(regime="decode",
                            hardware="v7x_2x4x4",
                            ep=64,
                            batch_size=4096)
        sp_echo["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        sp_echo["hw_overrides"] = {"ICI_DIRECTIONS_PER_AXIS": 5.0 / 3.0}
        r_echo = api.evaluate_roofline_spec(sp_echo)
        t_echo = self._find_ep_comm_term(r_echo)
        self.assertIn("_ep_alltoall_mesh_dims",
                      r_echo.engine_spec["parameters"])
        self.assertAlmostEqual(t_echo.latency_time_ns, 6_000.0, places=4)

        sp_diff = _moe_spec(regime="decode",
                            hardware="v7x_2x4x4",
                            ep=64,
                            batch_size=4096)
        sp_diff["hw_overrides"] = {"ICI_DIRECTIONS_PER_AXIS": 1.5}
        r_diff = api.evaluate_roofline_spec(sp_diff)
        self.assertNotIn("_ep_alltoall_mesh_dims",
                         r_diff.engine_spec["parameters"])

    def test_trailing_size_one_topology_preserves_ici_axes_and_slice_chips(
            self) -> None:
        spec = _moe_spec(regime="decode",
                         hardware="v6e",
                         ep=16,
                         batch_size=4096)
        spec["tpu"] = {"accelerator_type": "v6e", "topology": "4x4x1"}
        spec["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        res = api.evaluate_roofline_spec(spec)
        t_v6e = self._find_ep_comm_term(res)
        self.assertEqual(res.symbols["ICI_AXES"], 2.0)
        self.assertEqual(res.symbols["ICI_SLICE_CHIPS"], 16.0)
        self.assertAlmostEqual(res.symbols["ICI_DIRECTIONS_PER_AXIS"],
                               1.0,
                               places=12)
        self.assertAlmostEqual(t_v6e.bandwidth_time_ns,
                               t_v6e.raw_volume_bytes * 1.0 / 89.0,
                               places=2)
        self.assertAlmostEqual(t_v6e.latency_time_ns, 6_000.0, places=4)

        # Degenerate 1-chip topologies (1,) / (1, 1, 1) keep pod_chips=1 and ICI_AXES=1
        for topo_str in ("1", "1x1x1"):
            spec_1 = _moe_spec(regime="decode",
                               hardware="v6e",
                               ep=1,
                               batch_size=128)
            spec_1["tpu"] = {"accelerator_type": "v6e", "topology": topo_str}
            spec_1["parallelism"]["attn_dp"] = 1
            res_1 = api.evaluate_roofline_spec(spec_1)
            self.assertEqual(res_1.symbols["ICI_AXES"], 1.0)
            self.assertNotIn("ICI_SLICE_CHIPS", res_1.symbols)

    def test_whole_slice_logical_ep_mesh_matches_int_ep_on_single_slice(
            self) -> None:
        base = _moe_spec(regime="decode",
                         hardware="v7x_4x4x8",
                         ep=128,
                         batch_size=4096)
        base["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        base["parallelism"] = {
            "tp": 1,
            "ep": 128,
            "dp": 1,
            "attn_dp": 128,
            "ep_comm": "all_to_all",
            "device_granularity": "chip",
        }
        res_int = api.evaluate_roofline_spec(base)
        term_int = self._find_ep_comm_term(res_int)

        for mesh in ([128], [8, 16]):
            sp_mesh = _moe_spec(regime="decode",
                                hardware="v7x_4x4x8",
                                ep=128,
                                batch_size=4096)
            sp_mesh["backend_options"]["analytic_roofline"]["conventions"][
                "pricing_model"] = "roofline_with_link_latency"
            sp_mesh["parallelism"] = {
                "tp": 1,
                "ep_mesh": mesh,
                "dp": 1,
                "attn_dp": 128,
                "ep_comm": "all_to_all",
                "device_granularity": "chip",
            }
            res_mesh = api.evaluate_roofline_spec(sp_mesh)
            term_mesh = self._find_ep_comm_term(res_mesh)
            self.assertAlmostEqual(
                term_mesh.bandwidth_time_ns,
                term_int.bandwidth_time_ns,
                places=4,
            )
            self.assertAlmostEqual(
                term_mesh.latency_time_ns,
                term_int.latency_time_ns,
                places=4,
            )

    def test_v7x_2x2x2_decode_tp2_dp8_ep16_has_zero_dcn_traffic(self) -> None:
        spec = _moe_spec(regime="decode",
                         hardware="v7x_2x2x2",
                         ep=16,
                         batch_size=1024,
                         bw_ici=100.0)
        spec["parallelism"] = {
            "tp": 2,
            "dp": 8,
            "ep": 16,
            "attn_dp": 8,
            "ep_comm": "all_to_all",
        }
        spec["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        res = api.evaluate_roofline_spec(spec)
        term = self._find_ep_comm_term(res)
        # 8 chips, 2 cores/chip, tp=2 overlaps with ep=16 on the 8-chip slice:
        # Expert_TP resolves to 1 (ep_share=2), zero DCN traffic, intra-slice ICI
        # (bisect=0.5, c_share=2, diam=3) + intra-chip D2D ((1/16) * raw / 600).
        self.assertEqual(res.symbols["Expert_TP"], 1)
        expected_bw = (term.raw_volume_bytes * 0.5 * 2.0 / 100.0) + (
            (1.0 / 16.0) * term.raw_volume_bytes / 600.0)
        self.assertAlmostEqual(term.bandwidth_time_ns, expected_bw, places=2)
        self.assertAlmostEqual(term.latency_time_ns, 4_000.0, places=2)

        spec_slow_dcn = _moe_spec(regime="decode",
                                  hardware="v7x_2x2x2",
                                  ep=16,
                                  batch_size=1024,
                                  bw_ici=100.0)
        spec_slow_dcn["parallelism"] = dict(spec["parallelism"])
        spec_slow_dcn["hw_overrides"]["BW_DCN"] = 1.0
        spec_slow_dcn["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        res_slow_dcn = api.evaluate_roofline_spec(spec_slow_dcn)
        term_slow_dcn = self._find_ep_comm_term(res_slow_dcn)
        self.assertAlmostEqual(term_slow_dcn.bandwidth_time_ns,
                               term.bandwidth_time_ns,
                               places=4)
        self.assertAlmostEqual(term_slow_dcn.latency_time_ns,
                               term.latency_time_ns,
                               places=4)

        # Same overlapping rank resolution for dcp=8 on v7x_2x2x2 and tp=2, ep=2 on v7x_1
        spec_dcp = _moe_spec(regime="decode",
                             hardware="v7x_2x2x2",
                             ep=16,
                             batch_size=1024,
                             bw_ici=100.0)
        spec_dcp["parallelism"] = {
            "tp": 2,
            "dp": 1,
            "dcp": 8,
            "ep": 16,
            "ep_comm": "all_to_all",
        }
        spec_dcp["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        res_dcp = api.evaluate_roofline_spec(spec_dcp)
        self.assertEqual(res_dcp.symbols["Expert_TP"], 1)
        self.assertAlmostEqual(
            self._find_ep_comm_term(res_dcp).latency_time_ns,
            4_000.0,
            places=2)

        spec_1chip = _moe_spec(regime="decode",
                               hardware="v7x_1",
                               ep=2,
                               batch_size=128,
                               bw_ici=100.0)
        spec_1chip["parallelism"] = {
            "tp": 2,
            "dp": 1,
            "ep": 2,
            "ep_comm": "all_to_all",
        }
        spec_1chip["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        res_1chip = api.evaluate_roofline_spec(spec_1chip)
        self.assertEqual(res_1chip.symbols["Expert_TP"], 1)
        t_1chip = self._find_ep_comm_term(res_1chip)
        self.assertAlmostEqual(t_1chip.bandwidth_time_ns,
                               0.5 * t_1chip.raw_volume_bytes / 600.0,
                               places=2)

    def test_v7x_2x2x2_decode_explicit_attn_dp_ep16_has_zero_dcn_traffic(
            self) -> None:
        spec = _moe_spec(regime="decode",
                         hardware="v7x_2x2x2",
                         ep=16,
                         batch_size=1024,
                         bw_ici=100.0)
        spec["parallelism"] = {
            "tp": 2,
            "dp": 1,
            "attn_dp": 8,
            "ep": 16,
            "ep_comm": "all_to_all",
        }
        spec["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        res = api.evaluate_roofline_spec(spec)
        term = self._find_ep_comm_term(res)
        self.assertEqual(res.symbols["Expert_TP"], 1)
        self.assertEqual(res.symbols["Attn_DP"], 8)
        expected_bw = (term.raw_volume_bytes * 0.5 * 2.0 / 100.0) + (
            (1.0 / 16.0) * term.raw_volume_bytes / 600.0)
        self.assertAlmostEqual(term.bandwidth_time_ns, expected_bw, places=2)
        self.assertAlmostEqual(term.latency_time_ns, 4_000.0, places=2)

        spec_slow_dcn = _moe_spec(regime="decode",
                                  hardware="v7x_2x2x2",
                                  ep=16,
                                  batch_size=1024,
                                  bw_ici=100.0)
        spec_slow_dcn["parallelism"] = dict(spec["parallelism"])
        spec_slow_dcn["hw_overrides"]["BW_DCN"] = 1.0
        spec_slow_dcn["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        res_slow_dcn = api.evaluate_roofline_spec(spec_slow_dcn)
        term_slow_dcn = self._find_ep_comm_term(res_slow_dcn)
        self.assertAlmostEqual(term_slow_dcn.bandwidth_time_ns,
                               term.bandwidth_time_ns,
                               places=4)
        self.assertAlmostEqual(term_slow_dcn.latency_time_ns,
                               term.latency_time_ns,
                               places=4)

    def test_expert_tp_multipod_v7x_4x4x4_ep_64_128_192_256(self) -> None:
        # With tp=2, expert_tp=2 on v7x_4x4x4 (64 chips/pod), each EP rank uses
        # 1 full chip (ep_share=1): EP=64=1 pod, EP=128=2 pods, EP=192=3 pods, EP=256=4 pods.
        results: dict[int, tuple[Any, Any]] = {}
        for ep in (64, 128, 192, 256):
            spec = _moe_spec(regime="training",
                             hardware="v7x_4x4x4",
                             ep=ep,
                             batch_size=4096,
                             seq_len=1024)
            spec["hw_overrides"] = {}
            spec["parallelism"] = {
                "tp": 2,
                "expert_tp": 2,
                "ep": ep,
                "dp": 1,
                "fsdp": 1,
                "cp": 1,
                "pp": 1,
            }
            spec["backend_options"]["analytic_roofline"]["conventions"] = {
                "pricing_model": "roofline_with_link_latency",
            }
            res = api.evaluate_roofline_spec(spec)
            results[ep] = (res, self._find_ep_comm_term(res))

        # Monotonic hop latency across 1..4 pods: (6 + (n_pods - 1)) * 2 calls * 1000 ns
        self.assertAlmostEqual(results[64][1].latency_time_ns,
                               12_000.0,
                               places=2)
        self.assertAlmostEqual(results[128][1].latency_time_ns,
                               14_000.0,
                               places=2)
        self.assertAlmostEqual(results[192][1].latency_time_ns,
                               16_000.0,
                               places=2)
        self.assertAlmostEqual(results[256][1].latency_time_ns,
                               18_000.0,
                               places=2)

        # EP=128 decomposes as 2 pods over DCN (0.5 * raw) + ICI (not 0-DCN single-pod)
        t128 = results[128][1]
        r128 = results[128][0]
        expected_128_bw = (
            (t128.raw_volume_bytes * 0.5) * 0.5 * 2.0 /
            float(r128.symbols["BW_ICI"])) + (
                (t128.raw_volume_bytes * 0.5) / float(r128.symbols["BW_DCN"]))
        self.assertAlmostEqual(t128.bandwidth_time_ns,
                               expected_128_bw,
                               places=2)
        self.assertGreater(t128.bandwidth_time_ns,
                           results[64][1].bandwidth_time_ns)

    def test_multipod_logical_ep_mesh_matches_int_ep(self) -> None:

        def _eval_16k(par: dict[str, Any]) -> tuple[Any, Any]:
            spec = _moe_spec(regime="training",
                             hardware="v7x_2pods_16K",
                             ep=16384,
                             batch_size=4096,
                             seq_len=1024)
            spec["hw_overrides"] = {}
            spec["parallelism"] = par
            spec["backend_options"]["analytic_roofline"]["conventions"] = {
                "pricing_model": "roofline_with_link_latency",
            }
            res = api.evaluate_roofline_spec(spec)
            return res, self._find_ep_comm_term(res)

        res_int_2p, term_int_2p = _eval_16k({
            "tp": 1,
            "ep": 16384,
            "dp": 1,
            "device_granularity": "chip",
        })
        for mesh in ([16384], [128, 128]):
            res_m, term_m = _eval_16k({
                "tp": 1,
                "ep_mesh": mesh,
                "dp": 1,
                "device_granularity": "chip",
            })
            self.assertNotIn("EP_alltoall_bisect_factor", res_m.symbols)
            self.assertNotIn("EP_alltoall_diameter_hops", res_m.symbols)
            self.assertAlmostEqual(term_m.bandwidth_time_ns,
                                   term_int_2p.bandwidth_time_ns,
                                   places=4)
            self.assertAlmostEqual(term_m.latency_time_ns,
                                   term_int_2p.latency_time_ns,
                                   places=4)

        res_int_1p, term_int_1p = _eval_16k({
            "tp": 1,
            "ep": 8192,
            "dp": 2,
            "device_granularity": "chip",
        })
        for mesh in ([8192], [64, 128]):
            res_m, term_m = _eval_16k({
                "tp": 1,
                "ep_mesh": mesh,
                "dp": 2,
                "device_granularity": "chip",
            })
            self.assertNotIn("EP_alltoall_bisect_factor", res_m.symbols)
            self.assertNotIn("EP_alltoall_diameter_hops", res_m.symbols)
            self.assertAlmostEqual(term_m.bandwidth_time_ns,
                                   term_int_1p.bandwidth_time_ns,
                                   places=4)
            self.assertAlmostEqual(term_m.latency_time_ns,
                                   term_int_1p.latency_time_ns,
                                   places=4)

    def test_serving_overlap_expert_tp_detection(self) -> None:
        for hw, par in (
            ("v7x_2x2x2", {
                "tp": 2,
                "dp": 16,
                "ep": 32
            }),
            ("v7x_2x2x2", {
                "tp": 2,
                "dp": 8,
                "ep": 16,
                "device_granularity": "chip"
            }),
            ("v7x_2x2x2", {
                "tp": 2,
                "dp": 4,
                "ep": 8
            }),
            ("v7x_2x4x4", {
                "tp": 2,
                "dp": 16,
                "ep": 32
            }),
            ("v7x_2x2x2", {
                "tp": 4,
                "pp": 4,
                "dp": 1,
                "ep": 4
            }),
                # Clause 3 only (core-rank granularity, effective_slice_ranks=16):
                # serving_attn_ranks=16 <= 16, ep != 16, tp*attn_dp*ctx_p=4 != 8,
                # ep*tp*pp=64 > 16 -> Expert_TP=1.
            ("v7x_2x2x2", {
                "tp": 2,
                "dp": 2,
                "pp": 4,
                "ep": 8
            }),
                # Clause 3 only (device_granularity="chip", effective_slice_ranks=8):
                # serving_attn_ranks=8 <= 8, ep != 8, tp*attn_dp*ctx_p=2 != 4,
                # ep*tp*pp=32 > 8 -> Expert_TP=1.
            ("v7x_2x2x2", {
                "tp": 2,
                "dp": 1,
                "pp": 4,
                "ep": 4,
                "device_granularity": "chip"
            }),
        ):
            spec = _moe_spec(regime="decode",
                             hardware=hw,
                             ep=par["ep"],
                             batch_size=1024)
            spec["hw_overrides"] = {}
            spec["parallelism"] = dict(par)
            res = api.evaluate_roofline_spec(spec)
            self.assertEqual(
                res.symbols["Expert_TP"],
                1,
                msg=f"{hw} {par}: got Expert_TP={res.symbols['Expert_TP']}",
            )

        # Explicit expert_tp=2 is still honored even when overlapping
        spec_explicit = _moe_spec(regime="decode",
                                  hardware="v7x_2x2x2",
                                  ep=16,
                                  batch_size=1024)
        spec_explicit["hw_overrides"] = {}
        spec_explicit["parallelism"] = {
            "tp": 2,
            "dp": 8,
            "ep": 16,
            "expert_tp": 2,
        }
        self.assertEqual(
            api.evaluate_roofline_spec(spec_explicit).symbols["Expert_TP"],
            2,
        )

        # Disjoint serving (tp*dp*ctx_p*pp = 4 < ep = 16) keeps Expert_TP=2
        spec_disjoint = _moe_spec(regime="decode",
                                  hardware="v7x_2x4x4",
                                  ep=16,
                                  batch_size=1024)
        spec_disjoint["hw_overrides"] = {}
        spec_disjoint["parallelism"] = {"tp": 2, "dp": 2, "ep": 16}
        self.assertEqual(
            api.evaluate_roofline_spec(spec_disjoint).symbols["Expert_TP"],
            2,
        )

        # Clause-3 granularity contrast pinning granularity != "chip":
        # v7x_2x2x2 with tp=4, dp=2, ep=4 has serving_attn_ranks=8 (ep != 8,
        # tp*attn_dp*ctx_p=8 != 4) and ep*tp*pp=16. Under "chip"
        # (effective_slice_ranks=8), 16 > 8 triggers Expert_TP=1; under "core"
        # (effective_slice_ranks=16), 16 > 16 is False so Expert_TP=4.
        for gran, exp_expert_tp in (("chip", 1), ("core", 4)):
            spec_gran = _moe_spec(regime="decode",
                                  hardware="v7x_2x2x2",
                                  ep=4,
                                  batch_size=1024)
            spec_gran["hw_overrides"] = {}
            spec_gran["parallelism"] = {
                "tp": 4,
                "dp": 2,
                "ep": 4,
                "device_granularity": gran,
            }
            self.assertEqual(
                api.evaluate_roofline_spec(spec_gran).symbols["Expert_TP"],
                exp_expert_tp,
                msg=f"device_granularity={gran}",
            )

    def test_logical_3d_ep_mesh_single_and_multipod_fallback(self) -> None:
        for hw, ep_mesh, dp, gran, exp_bisect, exp_diam in (
            ("v7x_8x16x64", [2, 64, 64], 1, "chip", 8.0, 44.0),
            ("v7x_2pods_16K", [2, 64, 64], 2, "chip", 8.0, 44.0),
            ("v7x_2pods_16K", [4, 64, 64], 1, "chip", 8.0, 44.0),
            ("v7x_4pods_32K", [4, 2, 64, 64], 1, "chip", 8.0, 44.0),
            ("v7x_4x4x8", [2, 2, 4, 16], 1, None, 1.0, 8.0),
            ("v7x_4x4x8", [2, 4, 16], 1, "chip", 1.0, 8.0),
        ):
            ep_prod = 1
            for d in ep_mesh:
                ep_prod *= d
            spec = _moe_spec(regime="training",
                             hardware=hw,
                             ep=ep_prod,
                             batch_size=16384,
                             seq_len=1024)
            spec["hw_overrides"] = {}
            spec["backend_options"]["analytic_roofline"]["conventions"][
                "pricing_model"] = "roofline_with_link_latency"
            par: dict[str, Any] = {"tp": 1, "dp": dp, "ep_mesh": ep_mesh}
            if gran is not None:
                par["device_granularity"] = gran
            spec["parallelism"] = par
            res = api.evaluate_roofline_spec(spec)
            term = self._find_ep_comm_term(res)
            self.assertNotIn("EP_alltoall_bisect_factor", res.symbols)
            self.assertNotIn("EP_alltoall_diameter_hops", res.symbols)
            slice_chips = float(res.symbols["ICI_SLICE_CHIPS"])
            c_share = float(res.symbols.get("ICI_LINK_SHARING", 1.0))
            n_chips = float(ep_prod) / c_share
            n_pods = n_chips / slice_chips if n_chips > slice_chips else 1.0
            dcn_hops = max(n_pods - 1.0, 1.0) if n_pods > 1.0 else 0.0
            d2d_hops = 1.0 if c_share > 1.0 else 0.0
            expected_lat = (exp_diam + dcn_hops +
                            d2d_hops) * term.num_calls * 1000.0
            self.assertAlmostEqual(term.latency_time_ns,
                                   expected_lat,
                                   places=4,
                                   msg=f"{hw} {ep_mesh}")
            expected_ici_ns = ((term.raw_volume_bytes / n_pods) * exp_bisect *
                               c_share / float(res.symbols["BW_ICI"]))
            expected_dcn_ns = ((term.raw_volume_bytes *
                                ((n_pods - 1.0) / n_pods) /
                                float(res.symbols["BW_DCN"]))
                               if n_pods > 1.0 else 0.0)
            expected_d2d_ns = (((1.0 / float(ep_prod)) *
                                term.raw_volume_bytes /
                                float(res.symbols["BW_D2D"]))
                               if c_share > 1.0 else 0.0)
            self.assertAlmostEqual(
                term.bandwidth_time_ns,
                expected_ici_ns + expected_dcn_ns + expected_d2d_ns,
                places=2,
                msg=f"{hw} {ep_mesh}",
            )

        # 4D chip-level ep_mesh on single-pod 3D v7x_4x4x8 (> 3 ICI axes) stays rejected
        spec_4d_chip = _moe_spec(regime="training",
                                 hardware="v7x_4x4x8",
                                 ep=128,
                                 batch_size=16384,
                                 seq_len=1024)
        spec_4d_chip["hw_overrides"] = {}
        spec_4d_chip["parallelism"] = {
            "tp": 1,
            "dp": 1,
            "ep_mesh": [2, 2, 4, 8],
            "device_granularity": "chip",
        }
        res_4d_chip = api.evaluate_roofline_spec(spec_4d_chip)
        self.assertNotIn("_ep_alltoall_mesh_dims",
                         res_4d_chip.engine_spec["parameters"])

    def test_null_parallelism_fields_fall_back_and_preserve_overlap(
            self) -> None:
        # 1. Disjoint serving with explicit expert_tp=None falls back to tp=4.
        sp_disjoint = _moe_spec(regime="decode",
                                hardware="v7x_2x4x4",
                                ep=16,
                                batch_size=1024)
        sp_disjoint["hw_overrides"] = {}
        sp_disjoint["parallelism"] = {
            "tp": 4,
            "dp": 2,
            "ep": 16,
            "expert_tp": None,
        }
        call_spec.load_and_validate_call_spec(sp_disjoint)
        self.assertEqual(
            api.evaluate_roofline_spec(sp_disjoint).symbols["Expert_TP"],
            4.0,
        )

        # 2. Overlapping serving with explicit expert_tp=None still resolves Expert_TP=1.
        sp_overlap = _moe_spec(regime="decode",
                               hardware="v7x_2x2x2",
                               ep=16,
                               batch_size=1024)
        sp_overlap["hw_overrides"] = {}
        sp_overlap["parallelism"] = {
            "tp": 2,
            "dp": 8,
            "ep": 16,
            "expert_tp": None,
        }
        call_spec.load_and_validate_call_spec(sp_overlap)
        self.assertEqual(
            api.evaluate_roofline_spec(sp_overlap).symbols["Expert_TP"],
            1.0,
        )

        # 3. Schema-valid ep_mesh=None with ep=64 preserves EP=64 and 2x4x4 comm time.
        sp_ep_null = _moe_spec(regime="decode",
                               hardware="v7x_2x4x4",
                               ep=64,
                               batch_size=1024)
        sp_ep_null["hw_overrides"] = {}
        sp_ep_null["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        sp_ep_null["parallelism"] = {
            "tp": 1,
            "dp": 1,
            "ep": 64,
            "ep_mesh": None,
        }
        call_spec.load_and_validate_call_spec(sp_ep_null)
        res_ep_null = api.evaluate_roofline_spec(sp_ep_null)
        self.assertEqual(res_ep_null.symbols["EP"], 64)
        t_ep_null = self._find_ep_comm_term(res_ep_null)
        self.assertAlmostEqual(t_ep_null.latency_time_ns, 6_000.0, places=4)

        # 4. Combining ep_mesh=None + ep=16 + expert_tp=None keeps overlap detection active.
        sp_both_null = _moe_spec(regime="decode",
                                 hardware="v7x_2x2x2",
                                 ep=16,
                                 batch_size=1024)
        sp_both_null["hw_overrides"] = {}
        sp_both_null["parallelism"] = {
            "tp": 2,
            "dp": 8,
            "ep": 16,
            "ep_mesh": None,
            "expert_tp": None,
        }
        call_spec.load_and_validate_call_spec(sp_both_null)
        res_both_null = api.evaluate_roofline_spec(sp_both_null)
        self.assertEqual(res_both_null.symbols["EP"], 16)
        self.assertEqual(res_both_null.symbols["Expert_TP"], 1.0)

        # 5. Nullable mesh/scalar keys fall back cleanly to their scalar counterparts.
        sp_meshes_null = _moe_spec(regime="training",
                                   hardware="v7x_4x4x4",
                                   ep=2,
                                   batch_size=1024,
                                   seq_len=512)
        sp_meshes_null["hw_overrides"] = {}
        sp_meshes_null["parallelism"] = {
            "tp": 4,
            "tp_mesh": None,
            "dp": 2,
            "dp_mesh": None,
            "cp": 2,
            "cp_mesh": None,
            "pp": 2,
            "pp_mesh": None,
            "fsdp": 4,
            "fsdp_mesh": None,
            "ep": 2,
            "ep_mesh": None,
            "expert_tp": None,
        }
        res_meshes_null = api.evaluate_roofline_spec(sp_meshes_null)
        self.assertEqual(res_meshes_null.symbols["TP"], 4)
        self.assertEqual(res_meshes_null.symbols["DP"], 2)
        self.assertEqual(res_meshes_null.symbols["CP"], 2)
        self.assertEqual(res_meshes_null.symbols["PP"], 2)
        self.assertEqual(res_meshes_null.symbols["FSDP"], 4)
        self.assertEqual(res_meshes_null.symbols["EP"], 2)
        self.assertEqual(res_meshes_null.symbols["Expert_TP"], 4)

    def test_parallelism_sweep_strips_stale_ep_alltoall_params(self) -> None:
        base_clean = _moe_spec(regime="training",
                               hardware="v7x_2x4x4",
                               ep=64,
                               batch_size=256,
                               seq_len=512)
        base_clean["hw_overrides"] = {}
        base_clean["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"

        base_stale = _moe_spec(regime="training",
                               hardware="v7x_2x4x4",
                               ep=64,
                               batch_size=256,
                               seq_len=512)
        base_stale["hw_overrides"] = {}
        base_stale["backend_options"]["analytic_roofline"]["conventions"][
            "pricing_model"] = "roofline_with_link_latency"
        base_stale["backend_options"]["analytic_roofline"][
            "parameters"].update({
                "EP": 64,
                "_ep_alltoall_mesh_dims": [99, 99],
                "_ep_alltoall_torus_axes": [False, False],
            })

        candidates = [
            {
                "label": "ep8_fsdp8",
                "tp": 1,
                "ep": 8,
                "fsdp": 8,
                "dp": 1,
            },
            {
                "label": "ep64",
                "tp": 1,
                "ep": 64,
                "fsdp": 1,
                "dp": 1,
            },
        ]

        built_spec, *_ = parallelism_sweep._build_candidate_spec(
            base_stale, candidates[0], "none")
        norm_cand = presets_mod.normalize_to_engine_spec(built_spec)
        self.assertNotIn("_ep_alltoall_mesh_dims", norm_cand["parameters"])
        self.assertNotIn("_ep_alltoall_torus_axes", norm_cand["parameters"])
        self.assertNotIn("EP_alltoall_bisect_factor", norm_cand["parameters"])
        self.assertNotIn("EP_alltoall_diameter_hops", norm_cand["parameters"])

        res_clean = parallelism_sweep.sweep_parallelism(base_clean,
                                                        candidates=candidates)
        res_stale = parallelism_sweep.sweep_parallelism(base_stale,
                                                        candidates=candidates)
        clean_by_label = {
            c["label"]: c
            for c in res_clean["ranked_candidates"]
        }
        stale_by_label = {
            c["label"]: c
            for c in res_stale["ranked_candidates"]
        }
        self.assertEqual(set(clean_by_label.keys()), {"ep8_fsdp8", "ep64"})
        self.assertEqual(set(stale_by_label.keys()), {"ep8_fsdp8", "ep64"})
        for label in ("ep8_fsdp8", "ep64"):
            self.assertAlmostEqual(
                stale_by_label[label]["step_time_ms"],
                clean_by_label[label]["step_time_ms"],
                places=9,
                msg=label,
            )
            self.assertAlmostEqual(
                stale_by_label[label]["comm_overhead_pct"],
                clean_by_label[label]["comm_overhead_pct"],
                places=9,
                msg=label,
            )

    def test_parse_tpu_target_parity_with_normalize_to_engine_spec(
            self) -> None:
        cases = (
            ("v7x_2x4x4", None),
            ("v6e-8", "2x4"),
            ("v6e", "4x4x1"),
            ("v7x_2pods_16K", None),
            ("v7x_1", None),
        )
        for accel, topo in cases:
            parsed = presets_mod.parse_tpu_target(accel, topology=topo)
            spec = _moe_spec(regime="decode",
                             hardware=accel,
                             ep=2,
                             batch_size=128)
            spec["hw_overrides"] = {}
            if topo is not None:
                spec["tpu"] = {"accelerator_type": accel, "topology": topo}
            norm = presets_mod.normalize_to_engine_spec(spec)
            res = api.evaluate_roofline_spec(spec)
            hw_ov = norm["hardware_overrides"]
            parsed_hw = parsed["hw_params"]
            self.assertEqual(parsed_hw["ICI_AXES"], hw_ov["ICI_AXES"])
            self.assertEqual(parsed_hw["ICI_TORUS_MIN_AXIS"],
                             hw_ov["ICI_TORUS_MIN_AXIS"])
            for key in ("ICI_AXES", "ICI_TORUS_MIN_AXIS",
                        "ICI_DIRECTIONS_PER_AXIS"):
                self.assertAlmostEqual(
                    float(parsed_hw[key]),
                    float(res.symbols[key]),
                    places=9,
                    msg=f"{accel} {topo} {key}",
                )
            if "ICI_SLICE_CHIPS" in res.symbols:
                self.assertAlmostEqual(
                    float(parsed_hw["ICI_SLICE_CHIPS"]),
                    float(res.symbols["ICI_SLICE_CHIPS"]),
                    places=9,
                    msg=f"{accel} {topo} ICI_SLICE_CHIPS",
                )
            else:
                self.assertNotIn("ICI_SLICE_CHIPS", parsed_hw)

    def test_dcn_latency_us_override_end_to_end(self) -> None:
        spec = _moe_spec(regime="training",
                         hardware="v7x_2pods_16K",
                         ep=16384,
                         batch_size=32768,
                         seq_len=1024)
        spec["hw_overrides"] = {"DCN_LATENCY_US": 12.0}
        spec["parallelism"] = {
            "tp": 1,
            "ep": 16384,
            "fsdp": 1,
            "dp": 1,
            "cp": 1,
            "pp": 1,
        }
        spec["backend_options"]["analytic_roofline"]["conventions"] = {
            "pricing_model": "roofline_with_link_latency",
        }
        res = api.evaluate_roofline_spec(spec)
        term = self._find_ep_comm_term(res)
        # 44 chip hops * 1 us + 1 DCN hop * 12 us = 56 us * 2 calls = 112000 ns
        self.assertAlmostEqual(term.latency_time_ns, 112_000.0, places=2)
        hw_syms = {
            p["symbol"]
            for p in res.native_result["parameters"]["hardware"]
        }
        exec_syms = {
            p["symbol"]
            for p in res.native_result["parameters"]["execution"]
        }
        self.assertIn("DCN_LATENCY_US", hw_syms)
        self.assertNotIn("DCN_LATENCY_US", exec_syms)
        ir_out = translator_mod.translate_to_roofline_ir(res)
        ir_hw_syms = {p["symbol"] for p in ir_out["parameters"]["hardware"]}
        self.assertIn("DCN_LATENCY_US", ir_hw_syms)

    def test_dcn_latency_us_generic_and_alltoall_bw_dcn_branches(self) -> None:
        """DCN_LATENCY_US applies to both generic BW_DCN collectives and pipe=BW_DCN AllToAll."""
        conv_lat = conventions_mod.parse_modeling_conventions({
            "pricing_model":
            "roofline_with_link_latency",
        })
        sym = {
            "DP": 4.0,
            "EP": 4.0,
            "VOL": 1e9,
            "BW_ICI": 100.0,
            "BW_DCN": 50.0,
            "ICI_AXES": 2.0,
            "ICI_DIRECTIONS_PER_AXIS": 2.0,
            "ICI_LATENCY_US": 1.0,
            "DCN_LATENCY_US": 10.0,
        }
        ar_dcn = collective.evaluate_comm_term(
            types_mod.CommTerm(
                name="DP Grad AllReduce (DCN)",
                collective_type="AllReduce",
                axis="DP",
                volume_formula="VOL",
                pipe="BW_DCN",
            ),
            sym,
            conv_lat,
        )
        ar_ici = collective.evaluate_comm_term(
            types_mod.CommTerm(
                name="DP Grad AllReduce (ICI)",
                collective_type="AllReduce",
                axis="DP",
                volume_formula="VOL",
                pipe="BW_ICI",
            ),
            sym,
            conv_lat,
        )
        a2a_dcn = collective.evaluate_comm_term(
            types_mod.CommTerm(
                name="EP AllToAll (DCN)",
                collective_type="AllToAll",
                axis="EP",
                volume_formula="VOL",
                pipe="BW_DCN",
            ),
            sym,
            conv_lat,
        )
        self.assertAlmostEqual(ar_dcn.latency_time_ns, 30_000.0, places=6)
        self.assertAlmostEqual(ar_ici.latency_time_ns, 3_000.0, places=6)
        self.assertAlmostEqual(a2a_dcn.latency_time_ns, 30_000.0, places=6)

    def test_v6e_4x4_slice_shape_override_reloads_base_hw_params(self) -> None:
        """Overriding an open-mesh preset slice_shape with ICI_DIRECTIONS_PER_AXIS=1 forces open mesh."""
        spec = _moe_spec(
            regime="decode",
            hardware="v6e_4x4",
            ep=16,
            batch_size=16,
            seq_len=1,
        )
        spec["parallelism"] = {"tp": 1, "ep": 16, "dp": 1}
        spec["hw_overrides"] = {
            "slice_shape": [16, 16],
            "ICI_DIRECTIONS_PER_AXIS": 1.0,
        }
        res = api.evaluate_roofline_spec(spec)
        self.assertAlmostEqual(res.symbols["ICI_SLICE_CHIPS"], 256.0, places=6)
        self.assertAlmostEqual(res.symbols["ICI_DIRECTIONS_PER_AXIS"],
                               1.0,
                               places=6)
        term = self._find_ep_comm_term(res)
        # 16 chips across 16x16 open mesh (ICI_DIRECTIONS_PER_AXIS=1.0 -> non-torus):
        # 4x4 open mesh bisection factor = 4 / (4 * 1) = 1.0 -> bw_time_ns = raw / BW_ICI
        expected_bw_ns = term.raw_volume_bytes * 1.0 / float(
            res.symbols["BW_ICI"])
        self.assertAlmostEqual(term.bandwidth_time_ns,
                               expected_bw_ns,
                               places=2)

    def test_4tuple_unit_axis_strips_pod_count_with_ici_slice_chips(
            self) -> None:
        """4-tuple multi-slice with unit slice axis strips pod dim for both ICI_AXES and ICI_SLICE_CHIPS."""
        parsed = presets_mod.parse_tpu_target("tpu7x-8", topology="2x2x2x1")
        self.assertEqual(parsed["slice_shape"], (2, 2, 2, 1))
        self.assertEqual(parsed["hw_params"]["ICI_AXES"], 2.0)
        self.assertEqual(parsed["hw_params"]["ICI_SLICE_CHIPS"], 4.0)
        self.assertAlmostEqual(parsed["hw_params"]["ICI_DIRECTIONS_PER_AXIS"],
                               1.0,
                               places=6)


if __name__ == "__main__":
    unittest.main()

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
"""Unit tests for TPU two-tier collective cost models."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import collective_cost as cc  # pylint: disable=wrong-import-position

# TPU v7x links (hw_config.TPU7X): 2 TensorCores per chip; core link 698.4
# GB/s, 0.859 us; one ICI link per chip pair at 100 x 0.93243 GB/s, 2.515 us.
_TPU_ENV = dict(
    coll_floor_ns=0.0,
    coll_model=2.0,
    coll_wire=1.0,
    coll_ms=0.0,
    tpu_cores_per_chip=2.0,
    tpu_mesh_x=1.0,
    tpu_mesh_y=2.0,
    tpu_mesh_z=1.0,
    ici_core_bw_raw=698.4,
    ici_core_derate=1.0,
    ici_core_hop_ns=858.9,
    ici_chip_bw_raw=100.0,
    ici_chip_derate=0.93243,
    ici_chip_hop_ns=2515.4,
    ici_extra_hop_ns=455.8,
    ici_links_per_pair=1.0,
)
_CORE_BW = 698.4
_PAIR_BW = 100.0 * 0.93243
# Qwen3.6-27B tensor-parallel collectives on TPU v7x (1x2x1 = 4 TensorCores).
_PREFILL_AR_BYTES = 2048 * 5120 * 2  # bf16[2048, 5120]
_DECODE_AR_BYTES = 64 * 5120 * 2  # bf16[64, 5120]
_DECODE_LOGITS_AG_BYTES = 64 * 248320 * 2  # bf16[64, 248320]


def _tpu_env(**overrides: float) -> dict[str, float]:
    env = dict(_TPU_ENV)
    env.update(overrides)
    return env


class TpuCollectiveTest(unittest.TestCase):

    def test_groups_fill_the_cores_of_a_chip_first(self):
        self.assertEqual(cc.tpu_group_shape(4, 2), (2, 2))
        self.assertEqual(cc.tpu_group_shape(2, 2), (2, 1))
        self.assertEqual(cc.tpu_group_shape(3, 2), (2, 2))
        self.assertEqual(cc.tpu_group_shape(8, 2), (2, 4))
        self.assertEqual(cc.tpu_group_shape(1, 2), (1, 1))

    def test_is_tpu_only_with_tensorcores(self):
        self.assertTrue(cc.is_tpu(_TPU_ENV))
        self.assertFalse(cc.is_tpu(_tpu_env(tpu_cores_per_chip=0.0)))
        self.assertFalse(cc.is_tpu({'coll_model': 2.0}))

    def test_mesh_topology_matches_torus_geometry(self):
        cases = (
            dict(
                testcase_name='1x1',
                chips=1,
                slice_dims=(1, 1, 1),
                want=((), 1, 1, 0, 0, 0.0, 0),
            ),
            dict(
                testcase_name='1x2',
                chips=2,
                slice_dims=(1, 2, 1),
                want=((2, ), 1, 1, 1, 1, 1.0, 1),
            ),
            dict(
                testcase_name='2x2',
                chips=4,
                slice_dims=(2, 2, 1),
                want=((2, 2), 4, 2, 2, 2, 4.0 / 3.0, 2),
            ),
            dict(
                testcase_name='2x2x2',
                chips=8,
                slice_dims=(2, 2, 2),
                want=((2, 2, 2), 12, 4, 3, 3, 12.0 / 7.0, 3),
            ),
            dict(
                testcase_name='2x2x4_unwrapped',
                chips=16,
                slice_dims=(2, 2, 4),
                want=((2, 2, 4), 28, 4, 5, 4, 2.4, 3),
            ),
            dict(
                testcase_name='4x4_explicit_2d_unwrapped',
                chips=16,
                slice_dims=(4, 4, 1),
                want=((4, 4), 24, 4, 6, 4, 8.0 / 3.0, 2),
            ),
            dict(
                testcase_name='16x16_2d_wrapped',
                chips=256,
                slice_dims=(16, 16, 1),
                want=((16, 16), 512, 32, 16, 8, 8.0 * 256 / 255, 2),
            ),
            dict(
                testcase_name='4x4x4_auto',
                chips=64,
                slice_dims=(0, 0, 0),
                want=((4, 4, 4), 192, 32, 6, 6, 64.0 / 21.0, 3),
            ),
            dict(
                testcase_name='subslice_fallback_to_1x2',
                chips=2,
                slice_dims=(2, 2, 1),
                want=((2, ), 1, 1, 1, 1, 1.0, 1),
            ),
        )
        for case in cases:
            with self.subTest(case=case['testcase_name']):
                chips = case['chips']
                slice_dims = case['slice_dims']
                want = case['want']
                topo = cc.tpu_mesh_topology(chips, slice_dims)
                axes, links, bisect, max_hops, rhd_hops, mean_hops, dims = want
                self.assertEqual(topo.axes, axes)
                self.assertEqual(topo.links, links)
                self.assertEqual(topo.bisect, bisect)
                self.assertEqual(topo.max_hops, max_hops)
                self.assertEqual(topo.rhd_hops, rhd_hops)
                self.assertAlmostEqual(topo.mean_hops, mean_hops)
                self.assertEqual(topo.dims, dims)

    # Representative golden prices from TPU microbenchmark reference
    # (`golden/algo-prices.json`, measured TPU7x preset, bf16[rows, 4096]),
    # covering 2D (2x2x1) & 3D (2x2x2) torus, dual-die D2D, all 7 schedules,
    # and AllReduce / AllGather / ReduceScatter / AllToAll.
    def test_matches_tpu_microbench_golden_prices(self):
        b64 = 64 * 4096 * 2
        b4096 = 4096 * 4096 * 2
        cases = (
            # 2D torus (2x2x1, g=8) — all 7 AllReduce schedules + AG/RS/A2A.
            ('2x2_ar_dimring', (2, 2, 1), 8, 'AllReduce', 'dimring', b64,
             14.278710131591648),
            ('2x2_ar_rhd', (2, 2, 1), 8, 'AllReduce', 'rhd', b64,
             14.635292033080766),
            ('2x2_ar_nd', (2, 2, 1), 8, 'AllReduce', 'nd', b64,
             10.463392033080765),
            ('2x2_ar_ring', (2, 2, 1), 8, 'AllReduce', 'ring', b64,
             24.79225179923588),
            ('2x2_ar_pairs', (2, 2, 1), 8, 'AllReduce', 'pairs', b64,
             13.639595410277982),
            ('2x2_ar_direct', (2, 2, 1), 8, 'AllReduce', 'direct', b64,
             16.276427017577728),
            ('2x2_ar_oneshot', (2, 2, 1), 8, 'AllReduce', 'oneshot', b64,
             47.49790807031091),
            ('2x2_ag_rhd', (2, 2, 1), 8, 'AllGather', 'rhd', b64,
             7.23319240829296),
            ('2x2_ag_ring', (2, 2, 1), 8, 'AllGather', 'ring', b64,
             10.607492408292961),
            ('2x2_rs_dimring', (2, 2, 1), 8, 'ReduceScatter', 'dimring', b64,
             7.139355065795824),
            ('2x2_a2a', (2, 2, 1), 8, 'AllToAll', 'dimring', b64 / 8,
             3.218251688598608),
            # 3D torus (2x2x2, g=16) — ring vs dimring/nd/oneshot & AllToAll.
            ('2x2x2_ar_dimring', (2, 2, 2), 16, 'AllReduce', 'dimring', b4096,
             225.01077099478425),
            ('2x2x2_ar_nd', (2, 2, 2), 16, 'AllReduce', 'nd', b4096,
             238.14191773017944),
            ('2x2x2_ar_ring', (2, 2, 2), 16, 'AllReduce', 'ring', b4096,
             350.10807846966253),
            ('2x2x2_ar_oneshot', (2, 2, 2), 16, 'AllReduce', 'oneshot', b4096,
             5760.276432999797),
            ('2x2x2_a2a', (2, 2, 2), 16, 'AllToAll', 'dimring', b4096 / 16,
             25.006654035155456),
        )
        for name, mesh, g, kind, algo, nbytes, want_us in cases:
            with self.subTest(case=name):
                env = _tpu_env(
                    tpu_mesh_x=float(mesh[0]),
                    tpu_mesh_y=float(mesh[1]),
                    tpu_mesh_z=float(mesh[2]),
                )
                got_us = cc.tpu_algo_ns(algo, kind, nbytes, g, env) / 1e3
                self.assertAlmostEqual(got_us, want_us, places=9)

    def test_1x2_ring_respects_single_link_cut_set_bound(self):
        # On 1x2 there is only 1 chip-to-chip link, so 1D ring cannot beat the
        # bisection/cut-set bound achieved by dimring.
        for kind, nbytes in (
            ('AllReduce', _PREFILL_AR_BYTES),
            ('AllReduce', _DECODE_AR_BYTES),
            ('AllGather', _DECODE_LOGITS_AG_BYTES),
            ('ReduceScatter', _PREFILL_AR_BYTES),
        ):
            dimring = cc.tpu_algo_ns('dimring', kind, nbytes, 4, _TPU_ENV)
            ring = cc.tpu_algo_ns('ring', kind, nbytes, 4, _TPU_ENV)
            self.assertGreater(ring, dimring, msg=f'{kind} {nbytes}')

    def test_1x2_qwen_collectives_best_schedules(self):
        # Large prefill AR (21 MB): Multi-Dim Ring overlaps core and chip phases.
        key_pf, best_pf = cc.tpu_best_algo_ns('AllReduce', _PREFILL_AR_BYTES,
                                              4, _TPU_ENV)
        self.assertEqual(key_pf, 'dimring')
        self.assertAlmostEqual(best_pf,
                               2 * (2515.4 + _PREFILL_AR_BYTES /
                                    (2 * _PAIR_BW)),
                               places=6)

        # Small decode AR (655 KB): Dim-Ordered ND saves a chip hop vs RHD/dimring,
        # while dependent 1D ring (~16.8 us) tracks the profiled 17.4 us
        # StrategyRing.
        key_dec, best_dec = cc.tpu_best_algo_ns('AllReduce', _DECODE_AR_BYTES,
                                                4, _TPU_ENV)
        self.assertEqual(key_dec, 'nd')
        self.assertLess(
            best_dec,
            cc.tpu_algo_ns('dimring', 'AllReduce', _DECODE_AR_BYTES, 4,
                           _TPU_ENV),
        )
        ring_dec_us = (cc.tpu_algo_ns('ring', 'AllReduce', _DECODE_AR_BYTES, 4,
                                      _TPU_ENV) / 1e3)
        self.assertAlmostEqual(ring_dec_us, 16.77, delta=0.1)

        # Decode logits AG (31.8 MB): dimring overlaps the core phase (~173 us vs
        # 178 us measured on XProf, 1.03x SOL).
        key_ag, best_ag = cc.tpu_best_algo_ns('AllGather',
                                              _DECODE_LOGITS_AG_BYTES, 4,
                                              _TPU_ENV)
        self.assertEqual(key_ag, 'dimring')
        self.assertAlmostEqual(
            best_ag / 1e3,
            (2515.4 + _DECODE_LOGITS_AG_BYTES / (2 * _PAIR_BW)) / 1e3,
            places=6,
        )

    def test_single_chip_group_uses_only_the_core_link(self):
        b = _DECODE_AR_BYTES
        # 2 cores on 1 chip: oneshot and nd pay 1 core hop + B/core_bw; rhd and
        # dimring pay 2 core hops + B/core_bw.
        one_hop = 858.9 + b / _CORE_BW
        two_hop = 2 * 858.9 + b / _CORE_BW
        self.assertAlmostEqual(
            cc.tpu_algo_ns('oneshot', 'AllReduce', b, 2, _TPU_ENV), one_hop)
        self.assertAlmostEqual(
            cc.tpu_algo_ns('nd', 'AllReduce', b, 2, _TPU_ENV), one_hop)
        self.assertAlmostEqual(
            cc.tpu_algo_ns('rhd', 'AllReduce', b, 2, _TPU_ENV), two_hop)
        self.assertAlmostEqual(
            cc.tpu_algo_ns('dimring', 'AllReduce', b, 2, _TPU_ENV), two_hop)
        # 1D ring on 2 cores also respects the single core-link cut-set bound.
        self.assertGreaterEqual(
            cc.tpu_algo_ns('ring', 'AllReduce', b, 2, _TPU_ENV), one_hop)

    def test_all_to_all_uses_bisection_bandwidth(self):
        b = 1e6
        # 1x2: bisect = 1, max_hops = 1 -> chip_hop + (4 * B / 4) / pair_bw.
        self.assertAlmostEqual(
            cc.tpu_algo_ns('dimring', 'AllToAll', b, 4, _TPU_ENV),
            2515.4 + b / _PAIR_BW,
        )
        # Single-chip 2-core all-to-all uses the core-to-core link.
        self.assertAlmostEqual(
            cc.tpu_algo_ns('dimring', 'AllToAll', b, 2, _TPU_ENV),
            858.9 + b / (2 * _CORE_BW),
        )

    def test_more_links_per_pair_speed_up_the_chip_phase(self):
        b = _PREFILL_AR_BYTES
        one = cc.tpu_algo_ns('dimring', 'AllReduce', b, 4, _TPU_ENV)
        two = cc.tpu_algo_ns('dimring', 'AllReduce', b, 4,
                             _tpu_env(ici_links_per_pair=2.0))
        self.assertAlmostEqual(two,
                               2 * (2515.4 + b / (4 * _PAIR_BW)),
                               places=6)
        self.assertLess(two, one)

    def test_call_ms_selects_every_tpu_model(self):
        b = _PREFILL_AR_BYTES
        algos = cc.tpu_all_algos_ns('AllReduce', b, 4, _TPU_ENV)
        self.assertEqual(len(algos), 7)
        self.assertNotIn('sharp', algos)
        _, best = cc.tpu_best_algo_ns('AllReduce', b, 4, _TPU_ENV)
        for key, _, code in cc.TPU_ALGORITHMS:
            self.assertAlmostEqual(
                cc.call_ms('AllReduce', b, 4,
                           _tpu_env(coll_model=float(code))),
                algos[key] / 1e6,
                msg=key,
            )
        # MODEL_AUTO (1) -> RHD (TPU microbenchmark reference default); MODEL_BEST (2) and
        # unrecognized model codes -> best of all 7 TPU schedules.
        self.assertAlmostEqual(
            cc.call_ms('AllReduce', b, 4, _tpu_env(coll_model=1.0)),
            algos['rhd'] / 1e6,
        )
        for model in (2.0, 4.0, 7.0):
            self.assertAlmostEqual(
                cc.call_ms('AllReduce', b, 4, _tpu_env(coll_model=model)),
                best / 1e6,
                msg=f'coll_model={model}',
            )
        sheet = cc.call_ms('AllReduce', b, 4, _tpu_env(coll_model=0.0))
        self.assertAlmostEqual(sheet, b * 2 * 3 / 4 / _PAIR_BW / 1e6)

    def test_group_of_one_is_free(self):
        self.assertEqual(cc.call_ms('AllReduce', 1e6, 1, _TPU_ENV), 0.0)
        self.assertEqual(cc.tpu_best_algo_ns('AllReduce', 1e6, 1, _TPU_ENV),
                         ('none', 0.0))

    def test_sheet_model_charges_the_floor_even_for_one_device(self):
        # Legacy coll_model=0 charges only the base collective floor when g=1.
        env = _tpu_env(coll_model=0.0, coll_ms=0.005)
        self.assertAlmostEqual(cc.call_ms('AllReduce', 1e6, 1, env), 0.005)

    def test_chip_only_forces_inter_chip_ici_with_dual_die_contention(self):
        b = _PREFILL_AR_BYTES
        intra_core = cc.call_ms('AllGather', b, 2, _TPU_ENV, chip_only=False)
        inter_chip = cc.call_ms('AllGather', b, 2, _TPU_ENV, chip_only=True)
        # g=2 intra-chip uses 698.4 GB/s core link; chip_only=True forces 2 chips
        # over 93.2 GB/s inter-chip ICI shared across both chiplets (46.6 GB/s/die).
        self.assertGreater(inter_chip, intra_core * 10.0)
        self.assertAlmostEqual(
            cc.tpu_algo_ns('dimring',
                           'AllGather',
                           b,
                           2,
                           _TPU_ENV,
                           chip_only=True),
            2515.4 + b / _PAIR_BW,
            places=6,
        )
        # On unwrapped 2x2x4 (16 chips, bisect=4), A2A across 32 devices takes
        # (B * 32 / 4) / (4 * pair_bw) = 2 * B / pair_bw (2x slower than wrapped).
        env_224 = _tpu_env(tpu_mesh_x=2.0, tpu_mesh_y=2.0, tpu_mesh_z=4.0)
        self.assertAlmostEqual(
            cc.tpu_algo_ns('dimring', 'AllToAll', 1e6, 32, env_224),
            2515.4 + 2.0 * 1e6 / _PAIR_BW,
            places=5,
        )

    def test_unknown_algorithm_raises(self):
        for bad in ('sharp', 'tree', 'hier'):
            with self.assertRaisesRegex(ValueError, 'Unknown TPU collective'):
                cc.tpu_algo_ns(bad, 'AllReduce', 1e6, 4, _TPU_ENV)


if __name__ == '__main__':
    unittest.main()

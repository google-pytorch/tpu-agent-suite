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
"""Unit tests for wire_proto, xprof_reader helpers, and hlo_collectives."""

from __future__ import annotations

import json
import pathlib
import sys
import unittest

_DIR = str(pathlib.Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

import fixtures_for_test as fx  # noqa: E402
import hf_model  # noqa: E402
import hf_model_test  # noqa: E402
import hlo_collectives  # noqa: E402
import roofline_model  # noqa: E402
import wire_proto  # noqa: E402
import xprof_reader  # noqa: E402


class XprofReaderHelpersTest(unittest.TestCase):

    def test_exclusive_times_earliest(self):
        k_comp = xprof_reader.Kernel(
            start_ns=0,
            end_ns=100,
            name='gmm_v2',
            hlo_op='custom-call.1',
            row='moe_down',
        )
        k_comm = xprof_reader.Kernel(
            start_ns=50,
            end_ns=150,
            name='all_reduce_1_fusion',
            hlo_op='all-reduce.1',
            row='ffn_out_comm',
            coll_key='ffn_out_comm',
        )
        busy = xprof_reader.exclusive_times([k_comp, k_comm])
        self.assertEqual(busy, 150)
        self.assertEqual(k_comp.excl_ns, 100)
        self.assertEqual(k_comm.excl_ns, 50)

    def test_measure_overlap_splits_exposed_vs_hidden_comm(self):
        k_comp = xprof_reader.Kernel(
            start_ns=0,
            end_ns=1_000_000,
            name='dot.1',
            hlo_op='dot.1',
            region='ffn',
            row='mlp_down',
        )
        k_comm = xprof_reader.Kernel(
            start_ns=600_000,
            end_ns=1_400_000,
            name='all_reduce_1_fusion',
            hlo_op='all-reduce.1',
            region='ffn',
            row='mlp_out_comm',
            coll_key='mlp_out_comm',
        )
        ov = xprof_reader.measure_overlap([[k_comp, k_comm]])
        self.assertIn('layer', ov)
        layer = ov['layer']
        self.assertAlmostEqual(layer.compute_ms, 1.0, places=3)
        self.assertAlmostEqual(layer.comm_ms, 0.8, places=3)
        self.assertAlmostEqual(layer.overlapped_ms, 0.4, places=3)

    def test_comparison_dict_computes_row_deltas_and_overhead(self):
        ex = hf_model.extract(
            json.dumps(hf_model_test._QWEN3_6_27B),
            json.dumps({
                'hardware': 'tpu7x=2x2x1',
                'tp': 2,
                'batch': 64,
                'prompt_len': 4096,
            }),
            phase='decode',
        )
        assert ex.program is not None
        roof = roofline_model.evaluate(ex.program)
        first_op = roof.ops_mean[0]
        xr = xprof_reader.XprofResult(
            n_steps=1,
            rows={
                first_op.key:
                xprof_reader.RowMeasure(
                    key=first_op.key,
                    ms=first_op.t_ms + 1.0,
                    kernels=1.0,
                ),
                'ovh_runtime':
                xprof_reader.RowMeasure(
                    key='ovh_runtime',
                    ms=0.5,
                    kernels=2.0,
                ),
            },
            collectives={},
            span_ms=roof.step_ms('mean') + 2.0,
            busy_ms=roof.step_ms('mean') + 1.5,
            sum_ms=roof.step_ms('mean') + 1.5,
            warnings=[],
        )
        comp = xprof_reader.comparison_dict(xr, roof, ex.program.collectives)
        by_key = {r['key']: r for r in comp['rows']}
        self.assertAlmostEqual(by_key[first_op.key]['gap_ms'], 1.0, places=3)
        ovh = {r['key']: r for r in comp['overhead']}
        self.assertAlmostEqual(ovh['ovh_runtime']['measured_ms'],
                               0.5,
                               places=3)


class WireProtoAndCollectivesTest(unittest.TestCase):

    def test_scheduled_collectives_roundtrip_wire_encoding(self):
        inst = wire_proto.HloInstruction(
            id=10,
            name='all-reduce.1',
            opcode='all-reduce',
            shape=wire_proto.Shape(
                element_type=wire_proto.PrimitiveType.BF16,
                dimensions=[128, 5120],
            ),
            metadata=wire_proto.OpMetadata(
                op_name='layer_0/mlp_out/all_reduce'),
            replica_groups=[wire_proto.ReplicaGroup(replica_ids=[0, 1])],
        )
        mod = wire_proto.HloModule(
            name='test_mod',
            entry_computation_id=1,
            computations=[
                wire_proto.HloComputation(id=1,
                                          name='entry',
                                          instructions=[inst])
            ],
            schedule=wire_proto.HloSchedule(
                sequences={1: wire_proto.InstructionSequence([10])}),
        )
        # Include trailing unknown field 3 (buffer_assignment) to verify wire
        # parser skips unknown fields cleanly.
        raw_hlo = fx.encode_hlo_proto(mod,
                                      extra_fields=b'\x1a\x04\xde\xad\xbe\xef')
        decoded = wire_proto.parse_hlo_proto(raw_hlo)
        colls = hlo_collectives.scheduled_collectives(decoded)
        self.assertEqual(len(colls), 1)
        self.assertEqual(colls[0].kind, 'AllReduce')
        self.assertEqual(colls[0].result_bytes, 128 * 5120 * 2)
        self.assertEqual(colls[0].group_size, 2)

    def test_collective_device_list_nested_iota_group_list(self):
        inst = wire_proto.HloInstruction(
            id=11,
            name='all-reduce.2',
            opcode='all-reduce',
            shape=wire_proto.Shape(
                element_type=wire_proto.PrimitiveType.BF16,
                dimensions=[64, 2048],
            ),
            collective_device_list=wire_proto.CollectiveDeviceList(
                iota_replica_group_list=wire_proto.IotaReplicaGroupList(
                    num_replica_groups=2,
                    num_devices_per_group=4,
                )),
        )
        mod = wire_proto.HloModule(
            name='iota_mod',
            entry_computation_id=1,
            computations=[
                wire_proto.HloComputation(id=1,
                                          name='entry',
                                          instructions=[inst])
            ],
            schedule=wire_proto.HloSchedule(
                sequences={1: wire_proto.InstructionSequence([11])}),
        )
        decoded = wire_proto.parse_hlo_proto(fx.encode_hlo_proto(mod))
        colls = hlo_collectives.scheduled_collectives(decoded)
        self.assertEqual(len(colls), 1)
        self.assertEqual(colls[0].group_size, 4)
        self.assertEqual(colls[0].num_groups, 2)

    def test_truncated_varint_raises_value_error(self):
        # Tag with continuation bit set at EOF, varint payload truncated at EOF,
        # length varint truncated at EOF, and packed varint truncated at EOF
        # must all raise ValueError.
        for bad in (b'\x80', b'\x08\x80', b'\x0a\x80'):
            with self.assertRaises(ValueError):
                list(wire_proto._iter_fields(bad))
        with self.assertRaises(ValueError):
            wire_proto._unpack_varints(2, memoryview(b'\x80'))

    def test_xspace_roundtrip_with_hlo_metadata_plane(self):
        mod = wire_proto.HloModule(name='prog_main', entry_computation_id=1)
        raw_hlo = fx.encode_hlo_proto(mod)
        space = wire_proto.XSpace(planes=[
            wire_proto.XPlane(
                name='/host:CPU',
                lines=[wire_proto.XLine(name='ignored')],
            ),
            wire_proto.XPlane(
                name='/host:metadata',
                stat_metadata={
                    1: wire_proto.XStatMetadata(id=1, name='Hlo Proto')
                },
                event_metadata={
                    42:
                    wire_proto.XEventMetadata(
                        id=42,
                        name='prog_main(42)',
                        stats=[
                            wire_proto.XStat(
                                metadata_id=1,
                                value_kind='bytes_value',
                                bytes_value=raw_hlo,
                            )
                        ],
                    )
                },
            ),
            wire_proto.XPlane(
                name='/device:TPU:0',
                lines=[
                    wire_proto.XLine(
                        name='XLA Modules',
                        timestamp_ns=1000,
                        events=[
                            wire_proto.XEvent(
                                metadata_id=1, offset_ps=0, duration_ps=5000)
                        ],
                    )
                ],
                event_metadata={
                    1: wire_proto.XEventMetadata(id=1, name='prog_main(42)')
                },
            ),
        ])
        raw = fx.encode_xspace(space)
        decoded = wire_proto.parse_xspace(
            raw, keep_plane=xprof_reader._is_relevant_plane)
        self.assertEqual([p.name for p in decoded.planes],
                         ['/host:metadata', '/device:TPU:0'])
        mods = xprof_reader.hlo_modules(decoded)
        self.assertIn(42, mods)
        self.assertEqual(mods[42].name, 'prog_main')
        traces = xprof_reader.core_traces(decoded)
        self.assertEqual(len(traces), 1)
        self.assertEqual(traces[0].runs[0].program_id, 42)


if __name__ == '__main__':
    unittest.main()

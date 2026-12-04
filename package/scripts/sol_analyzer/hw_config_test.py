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
"""Unit tests for Cloud TPU hardware specs and slice parsing."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import hw_config  # pylint: disable=wrong-import-position


class HwConfigTest(unittest.TestCase):

    def test_tpu7x_defaults_and_clock_modes(self):
        t7 = hw_config.TPU7X
        self.assertEqual(t7.devices_per_chip, 2)
        self.assertAlmostEqual(t7.hbm_capacity_gib, 96.0)
        self.assertAlmostEqual(t7.matrix_bf16_tflops, 1028.75)
        self.assertAlmostEqual(t7.matrix_fp8_tflops, 2057.5)
        self.assertEqual(t7.clock_source, 'xprof_profiled_clock')

        spec_mode = hw_config.with_clock_mode(t7, 'spec')
        self.assertAlmostEqual(spec_mode.matrix_bf16_tflops, 1153.5)
        self.assertAlmostEqual(spec_mode.matrix_fp8_tflops, 2307.0)
        self.assertAlmostEqual(spec_mode.compute_derate, 0.95)

        l0 = hw_config.with_clock_mode(t7, 'vendor_l0')
        self.assertAlmostEqual(l0.compute_derate, 1.0)
        self.assertAlmostEqual(l0.hbm_derate, 1.0)
        assert l0.tpu is not None
        self.assertAlmostEqual(l0.tpu.chip_derate, 1.0)

    def test_public_tpu_registry_entries(self):
        for gen in ('v4', 'v5e', 'v5p', 'v6e', 'tpu7x'):
            with self.subTest(gen=gen):
                self.assertIn(gen, hw_config.REGISTRY)
                self.assertGreater(hw_config.REGISTRY[gen].hbm_capacity_gib, 0)
        self.assertNotIn('gb300', hw_config.REGISTRY)
        self.assertNotIn('b200', hw_config.REGISTRY)

    def test_mixed_precision_matrix_tflops(self):
        t7 = hw_config.TPU7X
        self.assertEqual(t7.matrix_tflops_for('fp8', 'fp8'),
                         t7.matrix_fp8_tflops)
        self.assertEqual(t7.matrix_tflops_for('bf16', 'fp8'),
                         t7.matrix_bf16_tflops)
        self.assertEqual(t7.matrix_tflops_for('fp8', 'bf16'),
                         t7.matrix_bf16_tflops)

    def test_parse_slice_dims(self):
        spec, devs, mesh = hw_config.parse_slice_dims('tpu7x=2x2x4')
        self.assertIs(spec, hw_config.TPU7X)
        self.assertEqual(devs, 32)
        self.assertEqual(mesh, (2, 2, 4))

        spec2, devs2 = hw_config.parse_slice('v6e=2x4')
        self.assertEqual(spec2.name, 'v6e')
        self.assertEqual(devs2, 8)

        with self.assertRaises(ValueError):
            hw_config.parse_slice('gb300=4x8')


if __name__ == '__main__':
    unittest.main()

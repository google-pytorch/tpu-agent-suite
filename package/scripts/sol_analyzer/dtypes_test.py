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
"""Unit tests for canonical dtype byte-width and pipe-family lookups."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dtypes  # pylint: disable=wrong-import-position


class DtypesTest(unittest.TestCase):

    def test_bytes_and_pipe_families(self):
        cases = [
            ('bfloat16', 2.0, 'bf16'),
            ('jnp.bfloat16', 2.0, 'bf16'),
            ('bf16', 2.0, 'bf16'),
            ('f16', 2.0, 'bf16'),
            ('float8_e4m3fn', 1.0, 'fp8'),
            ('fp8', 1.0, 'fp8'),
            ('f8e4m3fn', 1.0, 'fp8'),
            ('int8', 1.0, 'int8'),
            ('s8', 1.0, 'int8'),
            ('float4_e2m1fn', 0.5, 'fp4'),
            ('mxfp4', 0.5, 'fp4'),
            ('int4', 0.5, 'int4'),
            ('f32', 4.0, 'fp32'),
            ('s64', 8.0, 'fp32'),
            ('pred', 1.0, 'int8'),
        ]
        for spec, exp_b, exp_fam in cases:
            with self.subTest(spec=spec):
                self.assertEqual(dtypes.dtype_bytes(spec), exp_b)
                self.assertEqual(dtypes.dtype_pipe_family(spec), exp_fam)

    def test_unknown_dtype_raises(self):
        with self.assertRaises(KeyError):
            dtypes.dtype_bytes('not_a_dtype')


if __name__ == '__main__':
    unittest.main()

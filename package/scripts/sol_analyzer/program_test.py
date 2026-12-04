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
"""Unit tests for `program` pipe dispatch and `SemanticBlock` assembly."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import program  # pylint: disable=wrong-import-position


class _DummyBlock(program.SemanticBlock):

    def __init__(self, key: str, category: str, mem: tuple[tuple[str, str],
                                                           ...]):
        self.key = key
        self._category = category
        self._mem = mem

    def memory_rows(self) -> tuple[tuple[str, str], ...]:
        return self._mem

    def op_specs(self) -> tuple[program.OpSpec, ...]:
        return (program.OpSpec(key=self.key,
                               category=self._category,
                               label=self.key), )


class ProgramTest(unittest.TestCase):

    def test_pipe_for_family(self):
        cases = [
            ('bf16', 'bf16', 'tf_matrix'),
            ('bf16', 'fp8', 'tf_matrix'),
            ('fp8', 'fp8', 'tf_matrix_fp8'),
            ('fp8', 'fp4', 'tf_matrix_fp8'),
            ('fp4', 'fp4', 'tf_matrix_fp4'),
            ('int8', 'int8', 'tf_matrix_int8'),
            ('fp32', 'bf16', 'tf_alu_fp32'),
        ]
        for lhs, rhs, expected in cases:
            with self.subTest(lhs=lhs, rhs=rhs):
                self.assertEqual(program.pipe_for_family(lhs, rhs), expected)

    def test_assemble_ops_and_memory_ordering(self):
        b1 = _DummyBlock('moe_gate_up', 'moe', (('mem_experts', 'Experts'), ))
        b2 = _DummyBlock('qkv_proj', 'attn', (('mem_attn', 'Attention'), ))
        ops, cats, mem = program.assemble_ops_and_memory([b1, b2])
        self.assertEqual([o.key for o in ops], ['qkv_proj', 'moe_gate_up'])
        self.assertEqual([c[0] for c in cats], ['attn', 'moe'])
        self.assertEqual([m[0] for m in mem],
                         ['mem_attn', 'mem_experts', 'mem_act'])


if __name__ == '__main__':
    unittest.main()

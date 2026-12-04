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
"""Unit tests for the safe AST expression evaluator."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import expr  # pylint: disable=wrong-import-position


class ExprTest(unittest.TestCase):

    def test_arithmetic_and_helpers(self):
        env = {'a': 3.0, 'b': 4.0, 'c': 0.0}
        self.assertAlmostEqual(expr.evaluate('a + 2 * b', env), 11.0)
        self.assertAlmostEqual(expr.evaluate('MIN(a, b) + MAX(a, b)', env),
                               7.0)
        self.assertAlmostEqual(expr.evaluate('IF(a < b, b / 2, 1 / c)', env),
                               2.0)
        self.assertAlmostEqual(expr.evaluate('ROUND(2.5)', env), 3.0)
        self.assertAlmostEqual(expr.evaluate('ROUND(-2.5)', env), -3.0)
        self.assertEqual(expr.names_in('IF(a > 0, a + b, MAX(c, 1))'),
                         {'a', 'b', 'c'})

    def test_rejects_unsafe_constructs(self):
        for bad in (
                '__import__("os")',
                'a ** 2',
                'a // 2',
                'a if True else b',
                'a and b',
                'a.b',
                'MIN(x=1)',
                'MIN()',
                'MAX()',
                'ROUND()',
                'ROUND(1, 2)',
                'IF(1, 2)',
                'IF(1, 2, 3, 4)',
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    expr.validate(bad)

    def test_missing_variable_raises_key_error(self):
        with self.assertRaises(KeyError):
            expr.evaluate('a + missing_var', {'a': 1.0})


if __name__ == '__main__':
    unittest.main()

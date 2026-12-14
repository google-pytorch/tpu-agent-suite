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
"""Tests for the safe AST symbolic formula evaluator."""

from __future__ import annotations

import unittest
from typing import Any

from package.tests.tpu_train_roofline import RooflineImportGuard

_IMPORT_GUARD = RooflineImportGuard()
FormulaEvaluationError: Any = None
eval_formula: Any = None
substitute_formula: Any = None


def setUpModule() -> None:
    global FormulaEvaluationError, eval_formula, substitute_formula
    (eval_mod, ) = _IMPORT_GUARD.enter("core.evaluator")
    FormulaEvaluationError = eval_mod.FormulaEvaluationError
    eval_formula = eval_mod.eval_formula
    substitute_formula = eval_mod.substitute_formula


def tearDownModule() -> None:
    _IMPORT_GUARD.exit()


class EvaluatorTest(unittest.TestCase):
    """Verifies symbolic AST evaluation, substitution, and expression sandboxing."""

    def test_eval_formula_basic_arithmetic_and_functions(self) -> None:
        """Evaluates arithmetic expressions and whitelisted helper functions."""
        symbols: dict[str, float | int] = {
            "B": 4,
            "S": 1024,
            "D": 4096,
            "TP": 8,
        }
        self.assertEqual(
            eval_formula("2 * B * S * D / TP", symbols),
            2 * 4 * 1024 * 4096 / 8,
        )
        self.assertEqual(eval_formula("ceil_div(10, 3) * max(B, 2)", symbols),
                         4 * 4)
        self.assertEqual(eval_formula("pad_to(100, 128)", symbols), 128.0)

    def test_substitute_formula(self) -> None:
        """Substitutes numeric values into symbolic formula strings."""
        symbols: dict[str, float | int] = {"B": 4, "S": 1024, "TP": 8}
        sub = substitute_formula("2 * B * S / TP", symbols)
        self.assertEqual(sub, "2 * 4 * 1024 / 8")

    def test_eval_formula_rejects_unsafe_expressions(self) -> None:
        """Rejects arbitrary imports and undefined symbol names."""
        with self.assertRaises(FormulaEvaluationError):
            eval_formula("__import__('os').system('echo hi')", {})
        with self.assertRaises(FormulaEvaluationError):
            eval_formula("unknown_symbol + 1", {"B": 1})


if __name__ == "__main__":
    unittest.main()

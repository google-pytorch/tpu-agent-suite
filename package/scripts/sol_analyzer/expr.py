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
"""Safe AST-based arithmetic expression evaluator for roofline formulas.

Supported grammar:
  numeric literals, identifiers, unary +/-, binary + - * /, comparisons
  < > <= >= ==, and helper functions MIN, MAX, IF(cond, a, b), ROUND
  (half away from 0).
"""

from __future__ import annotations

import ast
import functools
import math
import operator
from collections.abc import Mapping

_FUNCS = frozenset({'MIN', 'MAX', 'IF', 'ROUND'})

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_CMP_OPS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
}


def _round_half_away(x: float) -> float:
    return math.copysign(math.floor(abs(x) + 0.5), x)


@functools.lru_cache(maxsize=4096)
def _parse_expr(expr: str) -> ast.Expression:
    try:
        tree = ast.parse(expr, mode='eval')
    except SyntaxError as exc:
        raise ValueError(f'Unsupported syntax in {expr!r}: {exc}') from exc
    _validate_node(tree.body, expr)
    return tree


def _validate_node(node: ast.AST, expr: str) -> None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value,
                      bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f'Unsupported literal {node.value!r} in {expr!r}')
        return
    if isinstance(node, ast.Name):
        return
    if isinstance(node, ast.UnaryOp):
        if type(node.op) not in _UNARY_OPS:
            raise ValueError(f'Unsupported unary op in {expr!r}')
        _validate_node(node.operand, expr)
        return
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _BIN_OPS:
            raise ValueError(f'Unsupported operator in {expr!r}')
        _validate_node(node.left, expr)
        _validate_node(node.right, expr)
        return
    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or type(node.ops[0]) not in _CMP_OPS:
            raise ValueError(f'Unsupported comparison in {expr!r}')
        _validate_node(node.left, expr)
        _validate_node(node.comparators[0], expr)
        return
    if isinstance(node, ast.Call):
        if (not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS
                or node.keywords):
            raise ValueError(f'Unsupported call in {expr!r}')
        fn = node.func.id
        argc = len(node.args)
        if fn == 'IF' and argc != 3:
            raise ValueError(f'IF() requires 3 arguments in {expr!r}')
        if fn == 'ROUND' and argc != 1:
            raise ValueError(f'ROUND() requires 1 argument in {expr!r}')
        if fn in ('MIN', 'MAX') and argc < 1:
            raise ValueError(
                f'{fn}() requires at least 1 argument in {expr!r}')
        for arg in node.args:
            _validate_node(arg, expr)
        return
    raise ValueError(f'Unsupported syntax ({type(node).__name__}) in {expr!r}')


def _eval_node(node: ast.AST, env: Mapping[str, float]) -> float:
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise KeyError(f'Undefined name {node.id!r}')
        return float(env[node.id])
    if isinstance(node, ast.UnaryOp):
        return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand, env)))
    if isinstance(node, ast.BinOp):
        return float(_BIN_OPS[type(node.op)](_eval_node(node.left, env),
                                             _eval_node(node.right, env)))
    if isinstance(node, ast.Compare):
        lhs = _eval_node(node.left, env)
        rhs = _eval_node(node.comparators[0], env)
        return 1.0 if _CMP_OPS[type(node.ops[0])](lhs, rhs) else 0.0
    if isinstance(node, ast.Call):
        assert isinstance(node.func, ast.Name)
        fn = node.func.id
        if fn == 'IF':
            cond, a, b = node.args
            return (_eval_node(a, env)
                    if _eval_node(cond, env) else _eval_node(b, env))
        vals = [_eval_node(arg, env) for arg in node.args]
        if fn == 'MIN':
            return float(min(vals))
        if fn == 'MAX':
            return float(max(vals))
        if fn == 'ROUND':
            return _round_half_away(vals[0])
    raise ValueError(f'Unexpected AST node: {type(node).__name__}')


def names_in(expr: str) -> set[str]:
    """Returns the variable identifiers referenced by `expr`."""
    tree = _parse_expr(expr)
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id not in _FUNCS
    }


def validate(expr: str) -> None:
    """Raises ValueError unless `expr` uses only the supported safe grammar."""
    _parse_expr(expr)


def evaluate(expr: str, env: Mapping[str, float]) -> float:
    """Safely evaluates `expr` with variables from `env` using AST walking."""
    tree = _parse_expr(expr)
    missing = names_in(expr) - set(env)
    if missing:
        raise KeyError(f'Undefined names {sorted(missing)} in {expr!r}')
    return float(_eval_node(tree.body, env))


def evaluate_all(exprs: list[tuple[str, str]],
                 env: dict[str, float]) -> dict[str, float]:
    """Evaluates ordered `(name, expr)` pairs, adding each result to `env`."""
    for name, expr in exprs:
        env[name] = evaluate(expr, env)
    return env

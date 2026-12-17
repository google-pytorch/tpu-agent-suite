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
"""Microbenchmark for a tpu-pallas kernel harness on its captured cells.

Copied into an instruments directory alongside `capture_cells.json` by
`gen_kernel_harness.py`.

M1: every (arm, cell) callable is built and compiled before the timing loop.
M2: per-call time is the least-squares slope of an M-sweep on a chained
carry, with the post-optimization compiled custom-call count asserted per unit.
"""

import time

import cells
import incumbent

M_SWEEP = (1, 2, 4, 8)
M_EXTEND = (32, 128, 512)
REPS = 5


def _carried_index(inputs):
    """The smallest float input: the carry feeds it, so no call is hoisted."""
    import jax.numpy as jnp
    floats = [(x.size, i) for i, x in enumerate(inputs)
              if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating)]
    if not floats:
        raise NotImplementedError(
            "TODO(tpu-pallas): no float input to chain the carry through")
    return min(floats)[1]


def _chained(fn, inputs, m):
    import jax
    k = _carried_index(inputs)

    def body(carry, _):
        args = list(inputs)
        args[k] = args[k] + carry.astype(args[k].dtype)
        out = fn(*args)
        leaf = jax.tree_util.tree_leaves(out)[0]
        return leaf.reshape(-1)[0].astype(carry.dtype) * 0, None

    def run(carry):
        return jax.lax.scan(body, carry, None, length=m)[0]

    return jax.jit(run)


def compile_cell(cell, m_sweep=M_SWEEP, **overrides):
    import jax.numpy as jnp
    fn, inputs = incumbent.build(cell, **overrides)
    expected_calls = incumbent.custom_call_count(cell, **overrides)
    units, seconds = {}, {}
    zero = jnp.zeros((), jnp.float32)
    for m in m_sweep:
        start = time.perf_counter()
        unit = _chained(fn, inputs, m)
        compiled = unit.lower(zero).compile()
        if expected_calls > 0:
            compiled_hlo = compiled.as_text()
            got_calls = compiled_hlo.count("tpu_custom_call")
            if got_calls < expected_calls:
                raise AssertionError(
                    f"M2 check failed on {cell.name} (M={m}): expected >="
                    f" {expected_calls} tpu_custom_call in compiled HLO,"
                    f" got {got_calls}")
            if (m > 1 and "while" not in compiled_hlo
                    and got_calls < m * expected_calls):
                raise AssertionError(
                    f"M2 check failed on {cell.name} (M={m}): XLA eliminated"
                    f" the scan loop without unrolling {m} calls"
                    f" (got {got_calls})")
        compiled(zero).block_until_ready()
        seconds[m] = time.perf_counter() - start
        units[m] = compiled
    return units, seconds


def _measure_unit_us(unit):
    import jax.numpy as jnp
    times = []
    for _ in range(REPS + 1):
        start = time.perf_counter()
        unit(jnp.zeros((), jnp.float32)).block_until_ready()
        times.append(time.perf_counter() - start)
    times = sorted(times[1:])
    return times[len(times) // 2] * 1e6


def time_per_call_us(cell, units=None, **overrides):
    """Per-call microseconds: slope of median time over the M-sweep."""
    units = dict(units) if units is not None else compile_cell(
        cell, **overrides)[0]
    xs, ys = [], []
    for m, unit in sorted(units.items()):
        xs.append(m)
        ys.append(_measure_unit_us(unit))
    ratio = ys[-1] / max(ys[0], 1e-9)
    # Fast microsecond kernels can be masked by ~100us TPU host-dispatch
    # overhead at M=8; extend M before declaring an XLA hoist.
    if len(xs) >= 2 and ratio < 1.2 and ys[-1] < 2000.0:
        for m_extra in M_EXTEND:
            if m_extra <= xs[-1]:
                continue
            extra_units, _ = compile_cell(cell,
                                          m_sweep=(m_extra, ),
                                          **overrides)
            units[m_extra] = extra_units[m_extra]
            xs.append(m_extra)
            ys.append(_measure_unit_us(extra_units[m_extra]))
            ratio = ys[-1] / max(ys[0], 1e-9)
            if ratio >= 1.2 or ys[-1] >= 2000.0:
                break
    mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / sum(
        (x - mean_x)**2 for x in xs)
    if len(xs) >= 2 and xs[-1] > xs[0] and ratio < 1.2:
        raise RuntimeError(
            f"M2 hoist suspected on {cell.name}: T(M={xs[-1]})/T({xs[0]}) ="
            f" {ratio:.2f} < 1.2")
    return slope


def main():
    rows = []
    built = {c.name: compile_cell(c) for c in cells.load_cells()}  # M1
    for cell in cells.load_cells():
        units, seconds = built[cell.name]
        count = incumbent.custom_call_count(cell)
        us = time_per_call_us(cell, units)
        rows.append((cell.name, us, count, seconds[M_SWEEP[0]],
                     incumbent.lowered_kernel_names(cell)))
    for name, us, count, compile_s, names in rows:
        print(f"{name}: {us:.2f} us/call, {count} tpu_custom_call,"
              f" compile {compile_s:.1f}s, kernels {names}")


if __name__ == "__main__":
    main()

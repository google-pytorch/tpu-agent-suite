# ruff: noqa: F821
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
"""Fixed, framework-owned test harness for Pallas kernel correctness + benchmarking.

This file is a TEMPLATE. It is never hand-copied by an LLM and never run
standalone -- `tools/assemble_test_harness.py` reads it and concatenates its
contents programmatically (plain file I/O, no LLM in the loop) onto the
`get_inputs()` snippet an LLM *does* write, plus the base kernel's source
embedded as an isolated, exec()'d namespace (see that script for why: two
kernels that both define a module-level `kernel` helper would silently
collide if pasted into one shared namespace).

This file intentionally:
  - ends right after `def main(): ...` -- no trailing
    `if __name__ == "__main__": main()`. That line is appended by
    `tools/assemble_test_run.py` once `opt_computation` has been bound, since
    `main()` cannot run before `opt_computation` exists.
  - never defines `opt_computation`. That is the one piece of this workflow
    that changes every iteration; `tools/assemble_test_run.py` binds it in
    (again via exec()'d namespace isolation, not text substitution) once per
    iteration, while everything below is
    generated ONCE (`tools/assemble_test_harness.py`) and reused unchanged
    for the rest of the run.
"""

# `get_inputs`, `base_computation`, `opt_computation` are never defined in
# this file -- see the docstring above. `assemble_test_harness.py` and
# `assemble_test_run.py` bind them into the *assembled* file's namespace via
# exec(), a mechanism static analysis can't see across the file boundary.
# This is expected, not a bug; suppressed here rather than left as IDE noise.
# pyright: reportUndefinedVariable=false

import math
import sys
import time
import traceback

import jax
import jax.numpy as jnp

# ---------------------------------------------------------------------------
# Tolerances -- the only part of this file a generator/fixer agent may edit.
# Raise these (e.g. 1e-1) for bf16/low-precision kernels.
# ---------------------------------------------------------------------------
ATOL = 1e-2
RTOL = 1e-2


def benchmark(func, args, static_argnums, num_runs=20, num_warmups=5):
    """JIT-compiles `func` (layout-aligned, in-place inputs donated) and times it.

    The compile and warm-up come from `kernel_exec_common`, which the profile
    run uses too -- so the trace handed to the XProf analyst describes the same
    executable this function timed. See `compile_and_align` for why donation
    matters: without it a kernel that updates a cache in place is timed
    together with a full copy of that cache.
    """
    step = compile_and_align(func, args, static_argnums)  # noqa: F821
    warm_up(step, num_warmups)  # noqa: F821

    start = time.perf_counter()
    res = None
    for _ in range(num_runs):
        res = step()
    if res is not None:
        jax.block_until_ready(res)
    end = time.perf_counter()
    return (end - start) / num_runs


def _floats(tree):
    return [
        x for x in jax.tree_util.tree_leaves(tree) if hasattr(x, "dtype")
        and jnp.issubdtype(x.dtype, jnp.floating) and getattr(x, "size", 0) > 0
    ]


def _all_constant(tree):
    """True when `tree` has floating-point arrays and every one is constant.

    A correctness comparison on constant data proves nothing: zeros in, zeros
    out, and any kernel -- correct or not -- matches a base that also returns
    zeros. A ragged kernel handed all-zero lengths and all-zero data does no
    work at all, so its timing is the cost of an empty call. One run tuned a
    decode-attention kernel for 135 minutes on exactly that.

    NaN is left out of the comparison: `nan != nan`, so an all-NaN array
    would otherwise count as varying. An array holding nothing but NaN is
    constant.

    Integer arrays are not judged: an all-zero offset or page table can be
    real, and only `input_provenance.md` says which integers are lengths.
    Checked on the device, and stops at the first array that varies.
    """
    floats = [x for x in _floats(tree) if x.size > 1]
    if not floats:
        return False
    for x in floats:
        varies, _ = _float_stats(x)
        if bool(varies):
            return False
    return True


@jax.jit
def _float_stats(x):
    """(its non-NaN values differ, it holds a NaN), as two device scalars.

    One compiled reduction, so XLA fuses the NaN mask and the min and max into
    a single pass over `x`. Run op by op, each array cost a full-size mask and
    a full-size copy, which for a production KV cache is gigabytes of device
    memory beside the base kernel's outputs.
    """
    real = ~jnp.isnan(x)
    low = jnp.min(jnp.where(real, x, jnp.inf))
    high = jnp.max(jnp.where(real, x, -jnp.inf))
    return jnp.any(real) & (low != high), ~jnp.all(real)


def _has_nan(tree):
    return any(bool(_float_stats(x)[1]) for x in _floats(tree))


def _degenerate(dynamic_args, out_base):
    """Why a config's inputs or base outputs prove nothing, else None."""
    if _all_constant(dynamic_args):
        return "DEGENERATE_INPUT: every floating-point input is constant"
    if _has_nan(dynamic_args):
        return "DEGENERATE_INPUT: a floating-point input contains NaN"
    if _all_constant(out_base):
        return ("DEGENERATE_OUTPUT: every floating-point output of the base"
                " kernel is constant")
    if _has_nan(out_base):
        # NaN never compares equal, so no kernel can match this output; it
        # usually means the inputs send the kernel to memory nothing wrote.
        return "DEGENERATE_OUTPUT: the base kernel returned NaN"
    return None


def main():
    try:
        raw_inputs = get_inputs(
        )  # noqa: F821 -- prepended above this template

        inputs_list = input_configs(raw_inputs)  # noqa: F821

        all_correct = True
        times_opt = []
        speedups = []

        for idx, inputs in enumerate(inputs_list):
            dynamic_args, static_args = inputs
            args = tuple(dynamic_args) + tuple(static_args)
            static_argnums = tuple(range(len(dynamic_args), len(args)))

            jit_base = jax.jit(base_computation,
                               static_argnums=static_argnums)  # noqa: F821
            out_base = jax.block_until_ready(jit_base(*args))

            # Config 0 is the call being optimized (a served call when there
            # is one), so constant or NaN data there fails the run before
            # anything is timed. A later config may be a deliberate edge
            # case, such as an empty batch: it is named, and
            # input_provenance.md must label it.
            degenerate = _degenerate(dynamic_args, out_base)
            if degenerate:
                print(f"DEGENERATE_CASE_{idx}: {degenerate}")
                if idx == 0:
                    print(f"{degenerate.split(':', 1)[0]}: input config 0 --"
                          " a comparison on constant or NaN data proves"
                          " nothing; build get_inputs() from random data and"
                          " real lengths")
                    sys.exit(1)
            out_base = jax.device_get(out_base)

            jit_opt = jax.jit(opt_computation,
                              static_argnums=static_argnums)  # noqa: F821
            out_opt = jax.device_get(jax.block_until_ready(jit_opt(*args)))

            base_leaves = jax.tree_util.tree_leaves(out_base)
            opt_leaves = jax.tree_util.tree_leaves(out_opt)

            is_correct = True
            if len(base_leaves) != len(opt_leaves):
                is_correct = False
                print(
                    f"Output count mismatch for input config {idx}: expected "
                    f"{len(base_leaves)}, got {len(opt_leaves)}")
            else:
                for i, (b, o) in enumerate(zip(base_leaves, opt_leaves)):
                    if b.shape != o.shape:
                        is_correct = False
                        print(
                            f"Mismatch in output tensor {i} for input config {idx}: "
                            f"expected shape {b.shape}, got shape {o.shape}")
                        continue
                    match = bool(jnp.allclose(b, o, atol=ATOL, rtol=RTOL))
                    if not match:
                        is_correct = False
                        max_diff = jnp.max(jnp.abs(b - o))
                        print(
                            f"Mismatch in output tensor {i} for input config {idx}: "
                            f"max absolute difference {max_diff}")

            if not is_correct:
                all_correct = False
                continue

            time_base = benchmark(base_computation, args,
                                  static_argnums)  # noqa: F821
            time_opt = benchmark(opt_computation, args,
                                 static_argnums)  # noqa: F821
            times_opt.append(time_opt)
            speedup = (time_base / time_opt) if time_opt > 0 else 0
            speedups.append(speedup)
            # Per-case absolute times: the geometric mean below hides which
            # case, such as a served decode or prefill call, moved.
            print(f"BASE_TIME_CASE_{idx}: {time_base * 1000:.6f} ms")
            print(f"OPT_TIME_CASE_{idx}: {time_opt * 1000:.6f} ms")
            print(f"SPEEDUP_CASE_{idx}: {speedup:.4f}")

        print(f"CORRECTNESS: {all_correct}")

        if not all_correct:
            sys.exit(1)

        valid_opt = [t for t in times_opt if t > 0]
        valid_speedups = [s for s in speedups if s > 0]
        if valid_opt:
            geo_mean_time_opt = math.exp(
                sum(math.log(t) for t in valid_opt) / len(valid_opt))
            # RESULT_TIME reports absolute optimized-kernel latency -- not
            # speedup. SPEEDUP is reported separately below.
            print(f"RESULT_TIME: {geo_mean_time_opt * 1000:.6f} ms")
        if valid_speedups:
            geo_mean_speedup = math.exp(
                sum(math.log(s) for s in valid_speedups) / len(valid_speedups))
            print(f"SPEEDUP: {geo_mean_speedup:.4f}")

    except Exception as e:  # pylint: disable=broad-except
        print(f"ERROR: {e}")
        traceback.print_exc()
        sys.exit(1)


# NOTE: no `if __name__ == "__main__": main()` here on purpose -- see the
# module docstring. `tools/assemble_test_run.py` appends it after binding
# `opt_computation`.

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
"""The assembled harness refuses to compare kernels on constant data.

A run built its harness from all-zero inputs: zero lengths, zero pages, zero
tensors. The base kernel returned zeros, every candidate matched it, and
every timing measured an empty call. These tests run the real assembled
harness under jax on the CPU (plain jnp kernels, no Pallas) and pin that
config 0 on constant data fails before anything is timed, that a labelled
edge case after it is allowed through, and that a real config runs exactly
as it did before.
"""

import importlib.util
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

scripts_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, scripts_dir)

import assemble_test_harness  # noqa: E402
import assemble_test_run  # noqa: E402

BASE = textwrap.dedent("""
    import jax.numpy as jnp


    def computation(x, w):
        return jnp.tanh(x @ w)
    """)

# Returns zeros for any input: the shape of a ragged kernel with no work.
ZERO_OUT = textwrap.dedent("""
    import jax.numpy as jnp


    def computation(x, w):
        return (x @ w) * 0.0
    """)

NAN_OUT = textwrap.dedent("""
    import jax.numpy as jnp


    def computation(x, w):
        return (x @ w) * jnp.nan
    """)

ONE_NAN_OUT = textwrap.dedent("""
    import jax.numpy as jnp


    def computation(x, w):
        return jnp.tanh(x @ w).at[0, 0].set(jnp.nan)
    """)

# A fully masked row: -inf beside finite values, as a log-sum-exp returns.
NEG_INF_ROW = textwrap.dedent("""
    import jax.numpy as jnp


    def computation(x, w):
        return jnp.tanh(x @ w).at[0].set(-jnp.inf)
    """)

LENGTHS_ONLY = textwrap.dedent("""
    import jax.numpy as jnp


    def computation(lens):
        return jnp.cumsum(lens)
    """)

RANDOM = """
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    x = jax.random.normal(k1, (16, 32), dtype=DTYPE)
    w = jax.random.normal(k2, (32, 8), dtype=DTYPE)
"""
NAN_X = """
    x = x.at[3, 4].set(jnp.nan)
"""
ZEROS = """
    x = jnp.zeros((16, 32), dtype=DTYPE)
    w = jnp.zeros((32, 8), dtype=DTYPE)
"""


def _get_inputs(*configs, dtype="jnp.float32"):
    body = [
        "import jax", "import jax.numpy as jnp", "", "", "def get_inputs():",
        "    cases = []"
    ]
    for config in configs:
        body += [
            "    " + line.strip()
            for line in config.replace("DTYPE", dtype).strip().splitlines()
        ]
        body.append("    cases.append(([x, w], []))")
    body.append("    return cases")
    return "\n".join(body) + "\n"


@unittest.skipUnless(importlib.util.find_spec("jax"), "jax is not installed")
class DegenerateInputsTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _run(self, base_src, get_inputs_src):
        base = os.path.join(self.tmp.name, "base.py")
        inputs = os.path.join(self.tmp.name, "get_inputs.py")
        harness = os.path.join(self.tmp.name, "test_kernel.py")
        run = os.path.join(self.tmp.name, "mock_run.py")
        with open(base, "w") as handle:
            handle.write(base_src)
        with open(inputs, "w") as handle:
            handle.write(get_inputs_src)
        assemble_test_harness.assemble(base, inputs, harness)
        # The Phase 0.10 mock run: the base kernel on both sides.
        assemble_test_run.assemble(harness, base, run)
        env = dict(os.environ, JAX_PLATFORMS="cpu")
        proc = subprocess.run([sys.executable, run],
                              capture_output=True,
                              text=True,
                              env=env,
                              timeout=600,
                              check=False)
        return proc.returncode, proc.stdout

    def test_random_inputs_run_as_before(self):
        code, out = self._run(BASE, _get_inputs(RANDOM))
        self.assertEqual(code, 0, out)
        self.assertNotIn("DEGENERATE", out)
        for line in ("BASE_TIME_CASE_0:", "OPT_TIME_CASE_0:",
                     "SPEEDUP_CASE_0:", "CORRECTNESS: True", "RESULT_TIME:",
                     "SPEEDUP:"):
            self.assertIn(line, out)

    def test_all_zero_inputs_fail_before_timing(self):
        code, out = self._run(BASE, _get_inputs(ZEROS))
        self.assertEqual(code, 1, out)
        self.assertIn("DEGENERATE_CASE_0: DEGENERATE_INPUT", out)
        self.assertIn("DEGENERATE_INPUT: input config 0", out)
        self.assertNotIn("BASE_TIME_CASE_0", out)
        self.assertNotIn("CORRECTNESS: True", out)

    def test_bf16_zero_inputs_fail_too(self):
        code, out = self._run(BASE, _get_inputs(ZEROS, dtype="jnp.bfloat16"))
        self.assertEqual(code, 1, out)
        self.assertIn("DEGENERATE_INPUT: input config 0", out)

    def test_constant_base_output_fails(self):
        """Random data in, zeros out: the kernel did no work."""
        code, out = self._run(ZERO_OUT, _get_inputs(RANDOM))
        self.assertEqual(code, 1, out)
        self.assertIn("DEGENERATE_OUTPUT: input config 0", out)
        self.assertNotIn("BASE_TIME_CASE_0", out)

    def test_all_nan_base_output_fails(self):
        """NaN != NaN, so an all-NaN output must not count as varying."""
        code, out = self._run(NAN_OUT, _get_inputs(RANDOM))
        self.assertEqual(code, 1, out)
        self.assertIn("DEGENERATE_CASE_0: DEGENERATE_OUTPUT: every", out)
        self.assertIn("DEGENERATE_OUTPUT: input config 0", out)
        self.assertNotIn("BASE_TIME_CASE_0", out)

    def test_one_nan_in_the_base_output_fails(self):
        code, out = self._run(ONE_NAN_OUT, _get_inputs(RANDOM))
        self.assertEqual(code, 1, out)
        self.assertIn("DEGENERATE_OUTPUT: the base kernel returned NaN", out)
        self.assertNotIn("BASE_TIME_CASE_0", out)

    def test_nan_inputs_fail(self):
        code, out = self._run(BASE, _get_inputs(RANDOM + NAN_X))
        self.assertEqual(code, 1, out)
        self.assertIn("DEGENERATE_INPUT: a floating-point input contains NaN",
                      out)

    def test_infinities_that_vary_are_real_data(self):
        """A masked row's -inf is a value, not a missing one."""
        code, out = self._run(NEG_INF_ROW, _get_inputs(RANDOM))
        self.assertEqual(code, 0, out)
        self.assertNotIn("DEGENERATE", out)

    def test_a_later_edge_case_is_named_not_fatal(self):
        code, out = self._run(BASE, _get_inputs(RANDOM, ZEROS))
        self.assertEqual(code, 0, out)
        self.assertIn("DEGENERATE_CASE_1: DEGENERATE_INPUT", out)
        self.assertNotIn("DEGENERATE_CASE_0", out)
        self.assertIn("BASE_TIME_CASE_1:", out)
        self.assertIn("CORRECTNESS: True", out)

    def test_integer_only_inputs_are_not_judged(self):
        """An all-zero integer array can be real; provenance judges those."""
        inputs = textwrap.dedent("""
            import jax.numpy as jnp


            def get_inputs():
                return [([jnp.zeros((256,), dtype=jnp.int32)], [])]
            """)
        code, out = self._run(LENGTHS_ONLY, inputs)
        self.assertEqual(code, 0, out)
        self.assertNotIn("DEGENERATE", out)


@unittest.skipUnless(importlib.util.find_spec("jax"), "jax is not installed")
class DegenerateCheckMemoryTest(unittest.TestCase):
    """The check is one compiled reduction per array, not op by op.

    Op by op, each array cost a full-size NaN mask and full-size copies:
    measured on a TPU v6e, 3.0 GiB of extra device memory for a 1 GiB KV
    cache, beside the base kernel's outputs. Fused, it costs none.
    """

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        spec = importlib.util.spec_from_file_location(
            "harness_template",
            os.path.join(os.path.dirname(__file__),
                         "test_harness_template.py"))
        cls.template = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.template)

    def test_the_reduction_is_compiled(self):
        self.assertTrue(hasattr(self.template._float_stats, "lower"),
                        "_float_stats must stay under jax.jit")

    def test_it_reports_variation_and_nan(self):
        import jax.numpy as jnp
        for values, varies, has_nan in (([0.0, 0.0], False,
                                         False), ([0.0, 1.0], True, False),
                                        ([1.0, float("nan")], False,
                                         True), ([1.0, 2.0,
                                                  float("nan")], True, True),
                                        ([float("nan")] * 2, False, True)):
            with self.subTest(values=values):
                got = self.template._float_stats(jnp.array(
                    values, jnp.float32))
                self.assertEqual((bool(got[0]), bool(got[1])),
                                 (varies, has_nan))


if __name__ == "__main__":
    unittest.main()

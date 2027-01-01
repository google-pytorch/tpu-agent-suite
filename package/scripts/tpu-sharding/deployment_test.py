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
"""An arm's env and compile sizes: deployment.merge_env, cover_compile_sizes."""

import json
import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(os.path.dirname(_ROOT), "common"))

# pylint: disable=wrong-import-position
import deployment  # noqa: E402
import propose  # noqa: E402
from serving_analysis import composer  # noqa: E402

CLOCK = "--xla_tpu_dvfs_p_state=7"


def _arm(bench, **change):
    cand = composer.Candidate(cand_id="s-x",
                              skill="serving-optimizer",
                              findings=[],
                              title="t",
                              rationale="r",
                              **change)
    return propose.serving_change(cand, bench)


class MergeEnvTest(unittest.TestCase):

    def test_libtpu_init_args_merge_by_flag_name(self):
        # The image's flags count only when the baseline sets none; after a
        # shell expansion the change is appended.
        for base, change, image, want in (
            (f"{CLOCK} --xla_a=1", "--xla_b=2", None,
             f"{CLOCK} --xla_a=1 --xla_b=2"),
            (f"{CLOCK} --xla_a=1 --c='x y' --z=1", "--xla_a=3 --c='z w'", None,
             f"{CLOCK} --xla_a=3 --c='z w' --z=1"),
            (None, "--xla_b=2", None, "--xla_b=2"),
            (None, "--xla_b=2", f"{CLOCK} --xla_i=1",
             f"{CLOCK} --xla_i=1 --xla_b=2"),
            ("--xla_a=1", "--xla_b=2", CLOCK, "--xla_a=1 --xla_b=2"),
            ("${LIBTPU_INIT_ARGS:-} --xla_a=1", "--xla_a=2", None,
             "${LIBTPU_INIT_ARGS:-} --xla_a=1 --xla_a=2"),
        ):
            with self.subTest(base=base, change=change, image=image):
                bench = {"env": {"KEEP": "1"}, "vllm_args": []}
                if base is not None:
                    bench["env"]["LIBTPU_INIT_ARGS"] = base
                if image is not None:
                    bench["image_env"] = {"LIBTPU_INIT_ARGS": image}
                env = _arm(bench,
                           env_set={
                               "LIBTPU_INIT_ARGS": change,
                               "NEW": "2"
                           })["env"]
                self.assertEqual(env["LIBTPU_INIT_ARGS"], want)
                self.assertEqual((env["KEEP"], env["NEW"]), ("1", "2"))


class CompileSizesTest(unittest.TestCase):

    def test_the_list_covers_every_step_and_is_stable(self):
        # The new list holds the old sizes within the budget, the decode
        # batch (with its drafts) and the budget, nothing above it, and a
        # second pass changes nothing.
        for sizes, seqs, budget, drafts, dotted in (
            ([1, 2, 4, 8, 16, 32, 512], 32, 1024, 0, False),
            ([3, 24, 96], 48, 384, 1, True),
            ([1, 4096, 16384], 100, 2048, 2, False),
            ([8], None, 0, 0, True),
        ):
            with self.subTest(sizes=sizes, seqs=seqs, budget=budget):
                args = (
                    ["--compilation-config.compile_sizes",
                     json.dumps(sizes)] if dotted else [
                         "--compilation-config",
                         json.dumps({"compile_sizes": sizes})
                     ]) + ["--port", "8000"]
                if budget:
                    args += ["--max-num-batched-tokens", str(budget)]
                if drafts:
                    args += [
                        "--speculative-config",
                        json.dumps({"num_speculative_tokens": drafts})
                    ]
                once = deployment.cover_compile_sizes(args, seqs)
                self.assertEqual(deployment.cover_compile_sizes(once, seqs),
                                 once)
                raw = json.loads(once[1])
                got = set(raw if dotted else raw["compile_sizes"])
                cap = budget or max(got)
                self.assertLessEqual({s for s in sizes if s <= cap}, got)
                self.assertTrue(all(s <= cap for s in got))
                if budget:
                    old = max(s for s in sizes if s <= cap)
                    self.assertLessEqual(
                        {budget}
                        | {1 << k
                           for k in range(20) if old < 1 << k <= cap}, got)
                if seqs:
                    self.assertLessEqual({seqs, seqs * (1 + drafts)}, got)

    def test_an_arm_that_changes_the_batch_or_chunk_gets_sizes_for_it(self):
        sizes = json.dumps({"compile_sizes": [1, 2, 4, 512]})
        bench = {
            "vllm_args": ["--compilation-config", sizes],
            "max_num_seqs": 64
        }
        for argv, want in (({
                "--max-num-seqs": "96"
        }, {96, 512}), ({
                "--max-num-batched-tokens": "2048"
        }, {64, 2048}), ({
                "--block-size": "64"
        }, set())):
            with self.subTest(argv=argv):
                args = _arm(bench, argv_set=argv)["vllm_args"]
                got = set(json.loads(args[1])["compile_sizes"])
                self.assertLessEqual(want, got)
                if not want:
                    self.assertEqual(args[1], sizes)


if __name__ == "__main__":
    unittest.main()

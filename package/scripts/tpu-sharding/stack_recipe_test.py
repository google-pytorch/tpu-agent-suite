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
"""After a flags-only layout win, a later round reads the winning layout."""

import json
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

# pylint: disable=g-import-not-at-top,wrong-import-position
import deployment  # noqa: E402
import hc_candidate_adapter  # noqa: E402
import stack_recipe  # noqa: E402

_RECIPE = """#!/bin/bash
export VLLM_SERVER_DEV_MODE=1
bash /app/serve_vllm.sh /model --tensor-parallel-size 4 \\
  --data-parallel-size 2 --max-num-seqs 256 --attention-backend CUSTOM
"""
_WIN = {
    "model_id": "mistralai/Mistral-Small-24B-Instruct-2501",
    "tensor_parallel_size": 2,
    "data_parallel_size": 4,
    "max_num_seqs": 256,
    "env": {
        "NEW_ENV": "1"
    },
}


class StackRecipeTest(unittest.TestCase):

    def test_source_recipe_alone_overrides_the_win(self):
        # The bug this fixes: the source recipe's flags win over the manifest.
        base = deployment.baseline(dict(_WIN), _RECIPE)
        self.assertEqual((base["tp"], base["dp"]), (4, 2))

    def test_the_stack_pair_reads_as_the_winning_layout(self):
        recipe = stack_recipe.render(_RECIPE, dict(_WIN))
        base = deployment.baseline(dict(_WIN), recipe)
        self.assertEqual((base["tp"], base["dp"]), (2, 4))
        self.assertIn("--attention-backend", base["vllm_args"])
        self.assertEqual(base["env"]["NEW_ENV"], "1")
        self.assertEqual(base["env"]["VLLM_SERVER_DEV_MODE"], "1")

    def test_a_flag_the_manifest_turns_off_leaves_the_serve_line(self):
        recipe = (
            "bash /app/serve_vllm.sh /model --enable-expert-parallel \\\n"
            "  --enable-prefix-caching=true --async-scheduling true"
            " --max-num-seqs 256\n")
        out = stack_recipe.render(
            recipe, {
                "enable_expert_parallel": False,
                "enable_prefix_caching": False,
                "async_scheduling": False,
            })
        self.assertNotIn("--enable-expert-parallel", out)
        self.assertNotIn(" --enable-prefix-caching", out)
        self.assertNotIn(" --async-scheduling", out)
        self.assertNotIn("true", out)
        self.assertIn("/model --max-num-seqs 256", out)
        # On by default in vLLM: off is `--no-<flag>`, not a missing flag.
        self.assertIn("--no-enable-prefix-caching", out)
        self.assertIn("--no-async-scheduling", out)
        self.assertNotIn("--no-enable-expert-parallel", out)

    def test_off_matches_either_spelling_and_a_numeric_value(self):
        out = stack_recipe.render(
            "vllm serve /model --enable_expert_parallel 1"
            " --enable_prefix_caching --max-num-seqs 8\n", {
                "enable_expert_parallel": False,
                "enable_prefix_caching": False,
            })
        self.assertEqual(
            out.strip(), "vllm serve /model --max-num-seqs 8"
            " --no-enable-prefix-caching")

    def test_no_flag_is_not_left_beside_its_opposite(self):
        # Already off: one `--no-`; turned on: the `--no-` goes.
        out = stack_recipe.render(
            "vllm serve /model --no-enable-prefix-caching"
            " --no-async-scheduling\n", {
                "enable_prefix_caching": False,
                "async_scheduling": True,
            })
        self.assertEqual(
            out.strip(), "vllm serve /model --async-scheduling"
            " --no-enable-prefix-caching")

    def test_an_explicit_no_flag_off_by_default_stays(self):
        # Not in DEFAULT_ON: nothing adds `--no-enable-log-requests` back,
        # so the one the recipe has stays.
        out = stack_recipe.render(
            "vllm serve /model --no-enable-log-requests --max-num-seqs 8\n",
            {"enable_log_requests": False})
        self.assertEqual(
            out.strip(),
            "vllm serve /model --no-enable-log-requests --max-num-seqs 8")

    def test_a_no_flag_key_takes_the_recipe_flag_off(self):
        # `deployment.apply_change` writes a flag turned off as
        # `no_<flag>: true`: the recipe's own flag must go.
        out = stack_recipe.render(
            "vllm serve /model --async-scheduling true --max-num-seqs 8\n",
            {"no_async_scheduling": True})
        self.assertEqual(
            out.strip(), "vllm serve /model --max-num-seqs 8"
            " --no-async-scheduling")
        base = deployment.baseline({"no_async_scheduling": True}, out)
        self.assertNotIn("--async-scheduling", base["vllm_args"])

    def test_a_no_flag_key_is_written_once(self):
        # Asked twice (`no_<flag>` and `<flag>: false`) over a line that
        # already has it: still one `--no-<flag>`.
        out = stack_recipe.render(
            "vllm serve /model --no-async-scheduling"
            " --enable-expert-parallel\n", {
                "no_async_scheduling": True,
                "async_scheduling": False,
                "no_enable_expert_parallel": True,
            })
        self.assertEqual(
            out.strip(), "vllm serve /model --no-async-scheduling"
            " --no-enable-expert-parallel")

    def test_a_flag_set_on_wins_over_its_no_flag_key(self):
        out = stack_recipe.render("vllm serve /model --no-async-scheduling\n",
                                  {
                                      "no_async_scheduling": True,
                                      "async_scheduling": True,
                                  })
        self.assertEqual(out.strip(), "vllm serve /model --async-scheduling")

    def test_cli_writes_both_files_beside_the_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            win = os.path.join(tmp, "win.json")
            src = os.path.join(tmp, "launch_vllm.sh")
            with open(win, "w", encoding="utf-8") as f:
                json.dump({"deployments": [_WIN]}, f)
            with open(src, "w", encoding="utf-8") as f:
                f.write(_RECIPE)
            out = os.path.join(tmp, "serving", "stack-r1")
            self.assertEqual(
                stack_recipe.main([
                    "--deployments", win, "--launch-recipe", src, "--out-dir",
                    out
                ]), 0)
            dep = deployment.load(os.path.join(out, "deployments.json"))
            with open(os.path.join(out, "launch_vllm.sh"),
                      encoding="utf-8") as f:
                base = deployment.baseline(dep, f.read())
        self.assertEqual((base["tp"], base["dp"]), (2, 4))


class StandardLaunchLineTest(unittest.TestCase):
    """The onboarding reference's launch line passes the checkpoint path as
    "$(cat weights_path.txt)"; the rewritten recipe must still expand it."""

    RECIPE = (
        'export HF_HUB_OFFLINE=1\n'
        'export WEIGHTS_DIR="$(cat weights_path.txt)"\n'
        'exec bash serve_vllm.sh "$(cat weights_path.txt)" \\\n'
        '  --served-model-name "mistralai/Mistral-Small-24B-Instruct-2501" \\\n'
        '  --port 8000 \\\n'
        '  --tensor-parallel-size 4 \\\n'
        '  --data-parallel-size 2 \\\n'
        '  --max-model-len 10240\n')

    def test_shell_expansions_survive_a_layout_win(self):
        out = stack_recipe.render(self.RECIPE, {
            "tensor_parallel_size": 2,
            "data_parallel_size": 4,
        })
        self.assertIn('"$(cat weights_path.txt)"', out)
        self.assertIn('WEIGHTS_DIR="$(cat weights_path.txt)"', out)
        self.assertNotIn("'$(cat weights_path.txt)'", out)
        self.assertIn("--tensor-parallel-size 2", out)
        self.assertIn("--data-parallel-size 4", out)
        self.assertNotIn("--tensor-parallel-size 4", out)

    def test_bash_receives_the_expanded_path(self):
        import shutil
        import subprocess
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("no bash")
        out = stack_recipe.render(self.RECIPE, {"tensor_parallel_size": 2})
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "weights_path.txt"), "w") as f:
                f.write("/ckpt/mistral")
            with open(os.path.join(d, "serve_vllm.sh"), "w") as f:
                f.write('printf "%s\\n" "$1"\n')
            r = subprocess.run(
                [bash, "-c", out.replace("exec ", "")],
                cwd=d,
                capture_output=True,
                text=True,
                check=True)
        self.assertEqual(r.stdout.splitlines()[0], "/ckpt/mistral")


class OnboardingRecordFieldsTest(unittest.TestCase):
    """deployments.json from onboarding records the image, the slice, the
    checkpoint revision and the source job beside the flags; none of them is a
    `vllm serve` flag."""

    def test_record_fields_never_reach_the_serve_line(self):
        out = stack_recipe.render(
            'exec bash serve_vllm.sh "$(cat weights_path.txt)" --tensor-parallel-size 4\n',
            {
                "tensor_parallel_size": 2,
                "data_parallel_size": 4,
                "image": "us-docker.pkg.dev/x/y@sha256:abc",
                "tpu": {
                    "accelerator": "tpu7x",
                    "topology": "2x2x1"
                },
                "hf_revision": "9527884be6e5",
                "source_job": {
                    "job_id": "j-1",
                    "recipe": "recipe.yaml"
                }
            })
        for f in ("--image", "--tpu", "--hf-revision", "--source-job"):
            self.assertNotIn(f, out)
        self.assertIn("--data-parallel-size 4", out)


class RealOnboardingManifestTest(unittest.TestCase):
    """Manifests onboarding wrote in real runs carry records beside the
    flags (image, slice, revision, applied patches, notes); none of them may
    reach `vllm serve`."""

    def test_records_never_become_serve_flags(self):
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "testdata")
        for name in ("onboarding_deployments_gpt_oss.json",
                     "onboarding_deployments_q35.json"):
            with open(os.path.join(here, name), encoding="utf-8") as f:
                dep = json.load(f)["deployments"][0]
            flags = stack_recipe.manifest_flags(dep)
            for bad in ("--image", "--tpu", "--hf-revision", "--source-job",
                        "--measured", "--accelerator",
                        "--vllm-patches-applied", "--revision-note",
                        "--prefix-caching-note", "--candidate-note",
                        "--parallelism", "--env"):
                self.assertNotIn(bad, flags, f"{name}: {bad}")
            self.assertIn("--tensor-parallel-size", flags, name)


class MinimalRenderGuardsTest(unittest.TestCase):

    def test_expansions_kept_verbatim_and_append_stays_live(self):
        recipe = (
            "export SHM=$((760 * 1024 * 1024 * 1024))\n"
            'export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:-} --a=1"\n'
            "export SERVE_SCRIPT=/app/serve_vllm.sh\n"
            "export LIT='$(no)' Q=$(echo \")\") BT=`echo hi`\n"
            "exec bash serve_vllm.sh /m --tensor-parallel-size 2 2>&1 | tee s.log\n"
        )
        p = deployment.parse_recipe(recipe)
        self.assertEqual(p["env"]["SHM"], "$((760 * 1024 * 1024 * 1024))")
        self.assertEqual(p["env"]["Q"], '$(echo ")")')
        self.assertEqual(p["env"]["BT"], "`echo hi`")
        out = stack_recipe.render(
            recipe, {
                "env": {
                    **p["env"],
                    "LIBTPU_INIT_ARGS":
                    p["env"]["LIBTPU_INIT_ARGS"] + " --b=2",
                    "SAFE": "x;y",
                },
                "tensor_parallel_size": 4,
                "enable_prefix_caching": False,
            })
        self.assertEqual(out.count("SHM="), 1)
        self.assertIn("export SHM=$((760 * 1024 * 1024 * 1024))\n", out)
        self.assertIn("export SERVE_SCRIPT=/app/serve_vllm.sh\n", out)
        self.assertIn(
            'export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS}"\' --b=2\'', out)
        # Round-2 round-trip keeps prior flags and ${LIBTPU_INIT_ARGS:-} live.
        p1 = deployment.parse_recipe(out)["env"]
        self.assertEqual(p1["LIBTPU_INIT_ARGS"],
                         "${LIBTPU_INIT_ARGS:-} --a=1 --b=2")
        self.assertEqual(stack_recipe.render(out, {"env": dict(p1)}), out)
        out2 = stack_recipe.render(
            out, {
                "env": {
                    **p1,
                    "LIBTPU_INIT_ARGS":
                    p1["LIBTPU_INIT_ARGS"] + " --c='x y'",
                }
            })
        self.assertNotIn("'${LIBTPU_INIT_ARGS", out2)
        self.assertEqual(
            deployment.parse_recipe(out2)["env"]["LIBTPU_INIT_ARGS"],
            "${LIBTPU_INIT_ARGS:-} --a=1 --b=2 --c='x y'")
        self.assertIn("export SAFE='x;y'", out)
        self.assertIn(
            "--tensor-parallel-size 4 --no-enable-prefix-caching 2>&1 | tee s.log",
            out,
        )

    def test_exec_vllm_serve_and_inline_env_errors(self):
        p = deployment.parse_recipe("exec vllm serve /m --max-num-seqs 32\n")
        self.assertEqual(p["args"], ["--max-num-seqs", "32"])
        for bad in (
                "A=1 bash serve_vllm.sh /m --max-num-seqs 32\n",
                'env "A=1" bash serve_vllm.sh /m --max-num-seqs 32\n',
                "env -u A bash serve_vllm.sh /m --max-num-seqs 32\n",
                'env "${ENVS[@]}" bash serve_vllm.sh /m --max-num-seqs 32\n',
        ):
            with self.assertRaises(ValueError, msg=bad):
                stack_recipe.render(bad, {"env": {"A": "2"}})

    def test_multiline_export_tail_slice_env_unset_and_cli_exit(self):
        recipe = (
            'export OPEN="\n--a=1"\n'
            "env -u KEEP bash serve_vllm.sh /m --no-enable-prefix-caching "
            "--sep '>' 2>&1 | LOG=1 tee s.log\n")
        p = deployment.parse_recipe(recipe)
        self.assertEqual(p["args"],
                         ["--no-enable-prefix-caching", "--sep", ">"])
        self.assertIn(
            "export LOG=2\n",
            stack_recipe.render(recipe, {"env": {
                "LOG": "2"
            }}),
        )
        with tempfile.TemporaryDirectory() as td:
            dp = os.path.join(td, "d.json")
            rp = os.path.join(td, "r.sh")
            od = os.path.join(td, "out")
            with open(dp, "w", encoding="utf-8") as f:
                json.dump({"env": {"A": "2"}}, f)
            with open(rp, "w", encoding="utf-8") as f:
                f.write("env -u A bash serve_vllm.sh /m\n")
            self.assertEqual(
                stack_recipe.main([
                    "--deployments", dp, "--launch-recipe", rp, "--out-dir", od
                ]),
                2,
            )
            self.assertFalse(os.path.exists(od))
            cp = os.path.join(td, "c.json")
            with open(cp, "w", encoding="utf-8") as f:
                json.dump({"flags": {"env": {"A": "2"}}}, f)
            self.assertEqual(
                hc_candidate_adapter.main([
                    "to-deployment",
                    "--candidate-json",
                    cp,
                    "--model",
                    "/m",
                    "--base-launch-recipe",
                    rp,
                    "--out-dir",
                    od,
                ]),
                2,
            )
            self.assertFalse(os.path.exists(od))
        mid = deployment.parse_recipe(
            "vllm serve /m --override-generation-config='{\"a\": 1}' "
            "--foo=\"a\\\"b c\" --port 8000\n")
        self.assertEqual(
            mid["args"],
            [
                '--override-generation-config={"a": 1}', '--foo=a"b c',
                '--port', '8000'
            ],
        )


if __name__ == "__main__":
    unittest.main()

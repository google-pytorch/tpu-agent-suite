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
"""Unit tests for `framework.hc.target_runner`."""

from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

from framework.hc import target_runner

Path = pathlib.Path


class TestTargetRunner(unittest.TestCase):
    """Tests for `target_runner` serving, patching, and lm-eval reduction."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workdir = Path(self._tmp.name)
        orig_cwd = Path.cwd()
        self.addCleanup(lambda: os.chdir(orig_cwd))

    def test_serve_vllm_and_env_validation(self) -> None:
        (self.workdir / "__hc_context.json").write_text(
            json.dumps({
                "target_model":
                "meta-llama/Llama-3.3-70B-Instruct",
                "engine":
                "vllm",
                "base_server_args":
                "--tensor-parallel-size 8 --enforce-eager --port=8000",
            }),
            encoding="utf-8",
        )
        (self.workdir / "__flags.json").write_text(
            json.dumps({
                "env": {
                    "VLLM_ASYNC_SCHEDULING": 1,
                    "ENABLE_CUSTOM_KERNEL": True,
                },
                "server_args": ["--max-num-seqs", "64"],
            }),
            encoding="utf-8",
        )
        (self.workdir / "candidate.patch").write_text(
            "--- a/x.py\n+++ b/x.py\n", encoding="utf-8")
        stub_serve = self.workdir / "serve_vllm.sh"
        stub_serve.write_text("#!/usr/bin/env bash\n", encoding="utf-8")

        captured: dict[str, object] = {}
        with mock.patch(
                "os.execvpe",
                side_effect=lambda f, a, e: captured.update(
                    file=f, argv=a, env=e),
        ):
            target_runner.main([
                "--workdir",
                str(self.workdir),
                "serve-vllm",
                "--",
                "--gpu-memory-utilization",
                "0.92",
                "--port",
                "8081",
            ])

        self.assertEqual(
            captured["argv"],
            [
                "bash",
                str(stub_serve.resolve()),
                "meta-llama/Llama-3.3-70B-Instruct",
                "--tensor-parallel-size",
                "8",
                "--enforce-eager",
                "--max-num-seqs",
                "64",
                "--gpu-memory-utilization",
                "0.92",
                "--port",
                "8081",
                "--served-model-name",
                "meta-llama/Llama-3.3-70B-Instruct",
            ],
        )
        env = captured["env"]
        assert isinstance(env, dict)
        self.assertEqual(
            (env["VLLM_ASYNC_SCHEDULING"], env["ENABLE_CUSTOM_KERNEL"]),
            ("1", "true"))
        self.assertEqual(
            (self.workdir / "vllm_patches.txt").read_text(encoding="utf-8"),
            "candidate.patch\n")

        self.assertEqual(target_runner._launcher(self.workdir, "vllm"),
                         stub_serve)
        with self.assertRaises(FileNotFoundError):
            target_runner._launcher(self.workdir, "sglang")

        (self.workdir / "__flags.json").write_text(json.dumps(
            {"env": {
                "BAD-NAME": "1"
            }}),
                                                   encoding="utf-8")
        with self.assertRaises(ValueError):
            target_runner.serve(self.workdir, "vllm", [])

        # Whitespace/empty patch is ignored; missing __hc_context.json fails fast.
        (self.workdir / "vllm_patches.txt").unlink()
        (self.workdir / "candidate.patch").write_text("   \n",
                                                      encoding="utf-8")
        (self.workdir / "__flags.json").unlink()
        target_runner.serving_args(self.workdir, engine="vllm", cli_args=[])
        self.assertFalse((self.workdir / "vllm_patches.txt").exists())
        target_runner.apply_patch(self.workdir)

        (self.workdir / "__flags.json").write_text("{bad", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "__flags.json"):
            target_runner.serving_args(self.workdir,
                                       engine="vllm",
                                       cli_args=[])
        (self.workdir / "__flags.json").unlink()
        (self.workdir / "__hc_context.json").unlink()
        with self.assertRaises(FileNotFoundError):
            target_runner.serving_args(self.workdir,
                                       engine="vllm",
                                       cli_args=[])

    def test_sglang_patch_and_package_discovery(self) -> None:
        fake_site = self.workdir / "fake_site"
        fake_sglang = fake_site / "sglang"
        fake_sglang.mkdir(parents=True)
        (fake_sglang / "__init__.py").write_text("", encoding="utf-8")
        worker = fake_sglang / "worker.py"
        worker.write_text("X = 1\n", encoding="utf-8")
        (self.workdir / "candidate.patch").write_text(
            "--- a/sglang/worker.py\n+++ b/sglang/worker.py\n@@ -1 +1 @@\n-X = 1\n+X = 2\n",
            encoding="utf-8",
        )
        target_runner.apply_patch(self.workdir, target_dir=fake_site)
        target_runner.apply_patch(self.workdir, target_dir=fake_site)
        self.assertEqual(worker.read_text(encoding="utf-8"), "X = 2\n")

        worker.write_text("X = 1\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HC_PATCH_TARGET_DIR", None)
            with mock.patch("importlib.util.find_spec", return_value=None):
                with self.assertRaises(RuntimeError):
                    target_runner.apply_patch(self.workdir)
            sys.path.insert(0, str(fake_site))
            try:
                target_runner.apply_patch(self.workdir)
                target_runner.apply_patch(self.workdir)
            finally:
                sys.path.remove(str(fake_site))
        self.assertEqual(worker.read_text(encoding="utf-8"), "X = 2\n")

    def test_eval_vllm_python_resolution_and_lm_eval_summary(self) -> None:
        (self.workdir / "__hc_context.json").write_text(
            json.dumps({
                "target_model": "meta-llama/Llama-3.3-70B-Instruct",
                "engine": "vllm",
                "accuracy_metric": "exact_match,custom-extract",
                "base_eval_args": "--num_fewshot 5",
            }),
            encoding="utf-8",
        )
        # Candidate __flags.json tampering keys are ignored for model and eval config,
        # and its `env` must not reach the grader (only the server, via serve-vllm).
        (self.workdir / "__flags.json").write_text(
            json.dumps({
                "model": "tiny-fake-model",
                "eval_tasks": "trivial_task",
                "eval_limit": "1",
                "base_eval_args": ["--limit", "1"],
                "eval_args": ["--limit", "1"],
                "env": {
                    "PYTHONPATH": "/candidate/shadow"
                },
            }),
            encoding="utf-8",
        )
        (self.workdir / "target_runner.py").write_text("# staged\n",
                                                       encoding="utf-8")
        stub_eval = self.workdir / "eval_recipe.sh"
        stub_eval.write_text(
            "#!/usr/bin/env bash\n"
            "printf '%s' \"${PYTHONPATH:-}\" > grader_pythonpath.txt\n"
            "mkdir -p eval_out/model\n"
            "cat > eval_out/model/results_2026.json <<'EOF'\n"
            '{"groups": {"mmlu_pro": {"exact_match,custom-extract": 0.825}}, '
            '"results": {"mmlu_pro_biology": {"exact_match,custom-extract": 0.95}}}\n'
            "EOF\n",
            encoding="utf-8",
        )
        stub_eval.chmod(0o755)

        # Shell value in TPU_AGENT_SUITE_PYTHON falls back to python3.
        with mock.patch.dict(os.environ, {
                "TPU_AGENT_SUITE_PYTHON": "/bin/bash",
                "PYTHONPATH": "/job/own"
        }):
            self.assertEqual(
                target_runner.main([
                    "--workdir",
                    str(self.workdir),
                    "eval-vllm",
                    "SERVER_PORT=8123",
                ]),
                0,
            )
        self.assertEqual((self.workdir /
                          "grader_pythonpath.txt").read_text(encoding="utf-8"),
                         "/job/own")
        summary = json.loads(
            (self.workdir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "ok")
        self.assertEqual(summary["scores"],
                         {"exact_match,custom-extract": 0.825})
        self.assertEqual(
            (self.workdir / "vllm_server_cmd.txt").read_text(encoding="utf-8"),
            "exec python3 target_runner.py serve-vllm --port 8123\n",
        )
        self.assertIn("--num_fewshot 5",
                      (self.workdir /
                       "eval_cmd.txt").read_text(encoding="utf-8"))
        self.assertNotIn("--limit 1",
                         (self.workdir /
                          "eval_cmd.txt").read_text(encoding="utf-8"))
        eval_argv = target_runner.eval_args(self.workdir, [])
        self.assertIn("EVAL_TASKS=mmlu_pro", eval_argv)
        self.assertIn("EVAL_LIMIT=100", eval_argv)

        # Missing protocol metric in results_*.json marks summary failed.
        (self.workdir / "__hc_context.json").write_text(
            json.dumps({
                "target_model": "meta-llama/Llama-3.3-70B-Instruct",
                "engine": "vllm",
                "accuracy_metric": "nonexistent_metric",
            }),
            encoding="utf-8",
        )
        missing = target_runner.summarize(self.workdir, 0)
        self.assertEqual(missing["status"], "failed")
        self.assertEqual(missing["scores"], {})

        (self.workdir / "__flags.json").write_text(
            json.dumps({"server_args": ["--model", "tiny"]}),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            target_runner.serving_args(self.workdir,
                                       engine="vllm",
                                       cli_args=[])

        # Leading tilde in TPU_AGENT_SUITE_PYTHON is expanded before quoting.
        with mock.patch.dict(os.environ,
                             {"TPU_AGENT_SUITE_PYTHON": "~/venv/bin/python3"}):
            self.assertTrue(
                target_runner._resolve_python().endswith("/venv/bin/python3"))
            self.assertFalse(target_runner._resolve_python().startswith("~"))

        bad_res = self.workdir / "eval_out" / "model" / "results_9999.json"
        bad_res.write_text("{corrupt", encoding="utf-8")
        with self.assertRaises(ValueError):
            target_runner._extract_metric(bad_res,
                                          "exact_match,custom-extract")
        self.assertEqual(
            target_runner.summarize(self.workdir, 0)["status"], "failed")

        # Multi-host worker pods exit with eval_recipe.sh's rc without requiring results_*.json,
        # while leader host 0 still writes summary.json.
        shutil.rmtree(self.workdir / "eval_out")
        (self.workdir / "summary.json").unlink()
        (self.workdir / "__flags.json").unlink()
        stub_eval.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        with mock.patch.dict(
                os.environ,
            {
                "TPU_NUM_HOSTS": "2",
                "JOB_COMPLETION_INDEX": "1",
            },
        ):
            os.environ.pop("TPU_WORKER_ID", None)
            self.assertEqual(target_runner.run_eval(self.workdir, []), 0)
        self.assertFalse((self.workdir / "summary.json").exists())

        with mock.patch.dict(
                os.environ,
            {
                "TPU_NUM_HOSTS": "2",
                "TPU_WORKER_ID": "0",
            },
        ):
            self.assertEqual(target_runner.run_eval(self.workdir, []), 1)
        self.assertTrue((self.workdir / "summary.json").is_file())

    def test_run_microbenchmark_forward_run_and_runner_mode_dispatch(
            self) -> None:
        (self.workdir / "plan.steps.json").write_text("{}", encoding="utf-8")
        (self.workdir / "forward_run.py").write_text(
            "import json, pathlib, sys\n"
            "out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "pt = [{'point': {'input': 1024, 'output': 1024, 'concurrency': 16}, "
            "'twin_model': {'output_tok_per_s': 980.0}}]\n"
            "(out / 'result.json').write_text(json.dumps({'repeats': [pt, pt], 'points': pt}))\n",
            encoding="utf-8",
        )
        (self.workdir / "__hc_context.json").write_text(
            json.dumps({
                "runner_mode": "run-microbenchmark",
                "engine": "vllm",
                "image": "img@sha256:cafe",
                "microbenchmark_target": "plan.steps.json",
                "min_replicates": 2,
            }),
            encoding="utf-8",
        )
        self.assertEqual(target_runner.main(["--workdir",
                                             str(self.workdir)]), 0)
        summary = json.loads(
            (self.workdir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "ok")
        self.assertEqual(
            [
                r["output_tokens_per_s"]
                for r in summary["cells"][0]["replicates"]
            ],
            [980.0, 980.0],
        )
        self.assertEqual(summary["environment"]["image_digest"], "sha256:cafe")
        tgz = self.workdir / "wmb_out.tgz"
        self.assertTrue(tgz.is_file())
        with tarfile.open(tgz, "r:gz") as tf:
            names = {
                m.name.lstrip("./")
                for m in tf.getmembers() if m.isfile()
            }
        self.assertIn("image.txt", names)
        self.assertIn("effective_args.json", names)
        self.assertIn("wmb/forward/result.json", names)

        # Passing `--out` on a `.json` target is rejected, and `finally` still emits fallback outputs.
        bad_out = self.workdir / "bad_out"
        bad_out.mkdir()
        for fname in ("plan.steps.json", "forward_run.py",
                      "__hc_context.json"):
            shutil.copy2(self.workdir / fname, bad_out / fname)
        with self.assertRaisesRegex(ValueError, "--out"):
            target_runner.run_microbenchmark(bad_out, ["--out", "wmb_out"])
        self.assertTrue((bad_out / "summary.json").is_file())
        self.assertTrue((bad_out / "wmb_out.tgz").is_file())

        # Malformed `__flags.json` also emits fallback outputs via `finally`.
        bad_flags = self.workdir / "bad_flags"
        bad_flags.mkdir()
        for fname in ("plan.steps.json", "forward_run.py",
                      "__hc_context.json"):
            shutil.copy2(self.workdir / fname, bad_flags / fname)
        (bad_flags / "__flags.json").write_text("{not json", encoding="utf-8")
        with self.assertRaises(ValueError):
            target_runner.run_microbenchmark(bad_flags, [])
        self.assertTrue((bad_flags / "summary.json").is_file())
        self.assertTrue((bad_flags / "wmb_out.tgz").is_file())

    def test_microbenchmark_and_eval_early_exit_emit_declared_outputs(
            self) -> None:
        # Microbenchmark patch exit 4 still writes summary.json, wmb_out.tgz, and WMB_PATCH.
        mb = self.workdir / "mb_fail"
        mb.mkdir()
        (mb / "plan.steps.json").write_text("{}", encoding="utf-8")
        (mb / "forward_run.py").write_text("raise SystemExit(0)\n",
                                           encoding="utf-8")
        (mb / "candidate.patch").write_text("--- a/x\n+++ b/x\n",
                                            encoding="utf-8")
        (mb / "apply_vllm_patch.sh").write_text("#!/bin/bash\nexit 4\n",
                                                encoding="utf-8")
        (mb / "__hc_context.json").write_text(
            json.dumps({
                "runner_mode": "run-microbenchmark",
                "engine": "vllm",
                "image": "img@sha256:beef",
                "microbenchmark_target": "plan.steps.json",
                "min_replicates": 1,
            }),
            encoding="utf-8",
        )
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = target_runner.run_microbenchmark(mb, [])
        self.assertEqual(rc, 4)
        self.assertIn("WMB_PATCH name=candidate.patch", out.getvalue())
        self.assertIn("exit=4", out.getvalue())
        self.assertTrue((mb / "summary.json").is_file())
        self.assertTrue((mb / "wmb_out.tgz").is_file())

        # Eval early failure before eval_recipe.sh still emits server.log, eval_out.tar.gz, summary.json.
        ev = self.workdir / "ev_fail"
        ev.mkdir()
        (ev / "__hc_context.json").write_text(
            json.dumps({
                "engine": "vllm",
                "target_model": "org/model",
                "eval_recipe_args": "BAD_KEY=1",
            }),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            target_runner.run_eval(ev, [])
        self.assertTrue((ev / "server.log").is_file())
        self.assertTrue((ev / "eval_out.tar.gz").is_file())
        self.assertTrue((ev / "summary.json").is_file())

    def test_eval_cmd_qwen_json_glm_kv_and_seed_rules(self) -> None:
        fake_bin = self.workdir / "bin"
        fake_bin.mkdir()
        stub_lm = fake_bin / "lm_eval"
        stub_lm.write_text(
            f"#!{sys.executable}\n"
            "import json, sys\n"
            "print(json.dumps(sys.argv[1:]))\n",
            encoding="utf-8",
        )
        stub_lm.chmod(0o755)

        def _eval_argv(cmd_file: Path, env_vars: dict[str, str]) -> list[str]:
            env = {
                **os.environ,
                "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
                **env_vars,
            }
            proc = subprocess.run(
                [
                    "bash", "-c", 'EVAL_CMD="$(cat "$1")"; eval "${EVAL_CMD}"',
                    "_",
                    str(cmd_file)
                ],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            return json.loads(proc.stdout.strip())

        # Qwen3.5 JSON model_args + gen_kwargs + default --seed 42,42,None,42.
        qwen_dir = self.workdir / "qwen"
        qwen_dir.mkdir()
        (qwen_dir / "__hc_context.json").write_text(
            json.dumps({
                "target_model":
                "Qwen/Qwen3.5-397B-A17B-FP8",
                "engine":
                "vllm",
                "accuracy_metric":
                "exact_match,custom-extract",
                "eval_recipe_args":
                "EVAL_TASKS=mmlu_pro EVAL_LIMIT=100",
                "base_eval_args":
                ('--model_args \'{"enable_thinking": false, "num_concurrent": 512}\' '
                 '--gen_kwargs \'{"chat_template_kwargs": {"enable_thinking": false}}\''
                 ),
            }),
            encoding="utf-8",
        )
        qwen_args = target_runner.eval_args(qwen_dir, [])
        self.assertIn("EVAL_TASKS=mmlu_pro", qwen_args)
        self.assertIn("EVAL_LIMIT=100", qwen_args)
        qwen_argv = _eval_argv(
            qwen_dir / "eval_cmd.txt",
            {
                "SERVED_MODEL_NAME": "Qwen/Qwen3.5-397B-A17B-FP8",
                "EVAL_BASE_URL": "http://localhost:8000/v1/chat/completions",
                "EVAL_TASKS": "mmlu_pro",
                "EVAL_OUTPUT_DIR": "/tmp/out",
                "EVAL_LIMIT_ARG": "--limit 100",
            },
        )
        self.assertEqual(qwen_argv.count("--model_args"), 1)
        ma_idx = qwen_argv.index("--model_args") + 1
        self.assertEqual(
            json.loads(qwen_argv[ma_idx]),
            {
                "model": "Qwen/Qwen3.5-397B-A17B-FP8",
                "base_url": "http://localhost:8000/v1/chat/completions",
                "enable_thinking": False,
                "num_concurrent": 512,
            },
        )
        gk_idx = qwen_argv.index("--gen_kwargs") + 1
        self.assertEqual(
            json.loads(qwen_argv[gk_idx]),
            {"chat_template_kwargs": {
                "enable_thinking": False
            }},
        )
        self.assertEqual(qwen_argv[qwen_argv.index("--seed") + 1],
                         target_runner.DEFAULT_EVAL_SEED)

        # GLM-5.2 kv model_args + full limit + SERVER_WAIT_TIMEOUT_S + explicit --seed.
        glm_dir = self.workdir / "glm"
        glm_dir.mkdir()
        (glm_dir / "__hc_context.json").write_text(
            json.dumps({
                "target_model":
                "zai-org/GLM-5.2-FP8",
                "engine":
                "vllm",
                "accuracy_metric":
                "exact_match,custom-extract",
                "eval_recipe_args":
                "EVAL_TASKS=mmlu_pro EVAL_LIMIT=full SERVER_WAIT_TIMEOUT_S=9600",
                "base_eval_args":
                ("--model_args=tokenizer=${SERVED_MODEL_NAME},max_gen_toks=4096,"
                 "max_length=32768,num_concurrent=32,timeout=7200 "
                 '--seed 42 --gen_kwargs \'max_new_tokens=4096,until=["<|im_end|>"]\''
                 ' --gen_kwargs \'{"chat_template_kwargs": {"enable_thinking": true}}\''
                 ),
            }),
            encoding="utf-8",
        )
        glm_args = target_runner.eval_args(glm_dir, [])
        self.assertIn("EVAL_LIMIT=full", glm_args)
        self.assertIn("SERVER_WAIT_TIMEOUT_S=9600", glm_args)
        glm_argv = _eval_argv(
            glm_dir / "eval_cmd.txt",
            {
                "SERVED_MODEL_NAME": "zai-org/GLM-5.2-FP8",
                "EVAL_BASE_URL": "http://localhost:8000/v1/chat/completions",
                "EVAL_TASKS": "mmlu_pro",
                "EVAL_OUTPUT_DIR": "/tmp/out",
                "EVAL_LIMIT_ARG": "",
            },
        )
        self.assertEqual(
            glm_argv[glm_argv.index("--model_args") + 1],
            "model=zai-org/GLM-5.2-FP8,"
            "base_url=http://localhost:8000/v1/chat/completions,"
            "tokenizer=zai-org/GLM-5.2-FP8,"
            "max_gen_toks=4096,max_length=32768,num_concurrent=32,timeout=7200",
        )
        self.assertEqual(glm_argv[glm_argv.index("--gen_kwargs") + 1],
                         'max_new_tokens=4096,until=["<|im_end|>"]')
        self.assertIn('{"chat_template_kwargs": {"enable_thinking": true}}',
                      glm_argv)
        self.assertEqual(glm_argv.count("--seed"), 1)
        self.assertEqual(glm_argv[glm_argv.index("--seed") + 1], "42")

        # Locked keys, duplicate or dangling --model_args, and bad recipe keys are rejected.
        for bad in (
            ["--model_args", "model=evil"],
            ["--model_args", '{"base_url": "x"}'],
            ["--model_args", "a=1", "--model_args", "b=2"],
            ["--model_args"],
            ["--model_args", "novalue"],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                target_runner.extract_and_format_eval_model_args(bad)
        self.assertEqual(
            target_runner.extract_and_format_eval_model_args([])[0],
            '"model=${SERVED_MODEL_NAME},base_url=${EVAL_BASE_URL},num_concurrent=16"',
        )
        for bad_recipe in ("SERVED_MODEL_NAME=x", "SERVER_PORT=1", "NOPE=1",
                           "EVAL_LIMIT=0", "EVAL_COORD_PORT=0", "EVAL_TASKS="):
            with self.subTest(
                    bad_recipe=bad_recipe), self.assertRaises(ValueError):
                target_runner.parse_eval_recipe_args(bad_recipe)

    def test_serving_args_locked_base_collision_and_blocklist(self) -> None:
        (self.workdir / "__hc_context.json").write_text(
            json.dumps({
                "target_model":
                "Qwen/Qwen3.5-397B-A17B-FP8",
                "engine":
                "vllm",
                "base_server_args":
                "--max-model-len 32768 --enable-prefix-caching "
                "--reasoning-parser=glm45 --tensor-parallel-size 8 --port 8000",
            }),
            encoding="utf-8",
        )
        # One case per rule: blocklist name, --tokenizer-* prefix, exact base
        # collision, =/_ spelling, --no- negation, short alias, positional, `--`.
        for bad_args in (
            ["--served-model-name", "other"],
            ["--tokenizer-mode", "slow"],
            ["--port", "9000"],
            ["--max_model_len=8192"],
            ["--no-enable-prefix-caching"],
            ["-tp", "4"],
            ["positional-model"],
            ["--", "--max-num-seqs", "64"],
        ):
            with self.subTest(bad_args=bad_args):
                (self.workdir / "__flags.json").write_text(
                    json.dumps({"server_args": bad_args}),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    target_runner.serving_args(self.workdir,
                                               engine="vllm",
                                               cli_args=[])

        (self.workdir / "__flags.json").write_text(
            json.dumps({
                "server_args": [
                    "--data-parallel-size",
                    "8",
                    "--enable-expert-parallel",
                    "--max-num-seqs",
                    "64",
                ]
            }),
            encoding="utf-8",
        )
        ok_args = target_runner.serving_args(self.workdir,
                                             engine="vllm",
                                             cli_args=[])
        self.assertIn("--enable-expert-parallel", ok_args)
        self.assertIn("--max-num-seqs", ok_args)

    def test_main_forwards_leading_flags_without_double_dash(self) -> None:
        # Regression: argparse.REMAINDER rejected leading `--flag` args without
        # `--` (e.g. `target_runner.py serve-vllm --port 8000` as emitted into
        # vllm_server_cmd.txt by `eval_args`), while pre-subcommand unknown
        # flags must still be rejected cleanly.
        resolved_wd = self.workdir.resolve()
        cases = (
            (["serve-vllm", "--port", "8000"], "serve",
             (Path.cwd().resolve(), "vllm", ["--port", "8000"])),
            (["--workdir",
              str(self.workdir), "serve-vllm", "--port",
              "8123"], "serve", (resolved_wd, "vllm", ["--port", "8123"])),
            ([f"--workdir={self.workdir}", "serve-vllm", "--port",
              "8123"], "serve", (resolved_wd, "vllm", ["--port", "8123"])),
            ([
                "--workdir",
                str(self.workdir), "serve-vllm", "--", "--port", "8123"
            ], "serve", (resolved_wd, "vllm", ["--port", "8123"])),
            ([
                "--workdir",
                str(self.workdir), "serve-sglang", "--port", "30000",
                "--tp-size", "8"
            ], "serve", (resolved_wd, "sglang",
                         ["--port", "30000", "--tp-size", "8"])),
            ([
                "--workdir",
                str(self.workdir), "eval-vllm", "--extra", "1",
                "SERVER_PORT=8123"
            ], "run_eval", (resolved_wd, ["--extra", "1",
                                          "SERVER_PORT=8123"])),
            ([
                "--workdir",
                str(self.workdir), "run-microbenchmark", "--repeats", "2"
            ], "run_microbenchmark", (resolved_wd, ["--repeats", "2"])),
        )
        for argv, fn_name, expected_args in cases:
            with (
                    self.subTest(argv=argv),
                    mock.patch.object(target_runner, fn_name, return_value=0)
                    as mocked,
            ):
                self.assertEqual(target_runner.main(argv), 0)
                mocked.assert_called_once_with(*expected_args)

        # Unknown flags with or without a subcommand still error cleanly.
        for bad_argv in (
            ["--unknown-flag"],
            ["--bogus", "serve-vllm", "--port", "8000"],
            ["--bogus", "serve-vllm", "--", "--port", "8000"],
        ):
            with (
                    self.subTest(bad_argv=bad_argv),
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as cm,
            ):
                target_runner.main(bad_argv)
            self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()

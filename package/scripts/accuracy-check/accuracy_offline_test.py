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
"""Tests for accuracy_offline.py and its use in eval_recipe.sh."""

import contextlib
import io
import json
import os
import pathlib
import re
import site
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import accuracy_offline  # noqa: E402  # pylint: disable=wrong-import-position

RECIPE = HERE / "eval_recipe.sh"
VERSION = accuracy_offline.default_lm_eval_version()


class Case(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)

    def staged(self, version=VERSION):
        folder = self.root / "staged"
        folder.mkdir()
        (folder / "manifest.json").write_text(
            json.dumps({"lm_eval_version": version}))
        return folder


def _cache(env):
    """What the dataset fetch leaves in HF_HOME."""
    if env and env.get("HF_HOME"):
        data = pathlib.Path(env["HF_HOME"]) / "datasets" / "d"
        data.mkdir(parents=True, exist_ok=True)
        (data / "data.arrow").write_bytes(b"d")


class TestBuild(Case):

    def test_build_downloads_installs_offline_and_caches_datasets(self):
        calls = []

        def runner(cmd, check=False, env=None):
            calls.append((cmd, env))
            _cache(env)
            return subprocess.CompletedProcess(cmd, 0)

        out = self.root / "out"
        with contextlib.redirect_stdout(io.StringIO()):
            manifest = accuracy_offline.build(out,
                                              VERSION, ["mmlu_pro", "gsm8k"],
                                              runner=runner)
        download, _venv, install, fetch = [c for c, _ in calls]
        self.assertIn(f"lm-eval[api]=={VERSION}", download)
        # Wheels, built from any sdist: the cluster's pip cannot build them.
        self.assertEqual(download[1:4], ["-m", "pip", "wheel"])
        self.assertEqual(download[download.index("-w") + 1],
                         str(out / "wheels"))
        # The venv installs from the folder alone: the folder is what the
        # cluster will have.
        self.assertIn("--no-index", install)
        self.assertEqual(install[install.index("--find-links") + 1],
                         str(out / "wheels"))
        self.assertEqual(fetch[-1], "mmlu_pro,gsm8k")
        for name, sub in (("HF_HOME", ""), ("HF_HUB_CACHE", "hub"),
                          ("HF_DATASETS_CACHE",
                           "datasets"), ("HF_MODULES_CACHE", "modules")):
            self.assertEqual(calls[-1][1][name], str(out / "hf_home" / sub))
        self.assertEqual(manifest["tasks"], ["gsm8k", "mmlu_pro"])
        self.assertEqual(
            json.loads((out / "manifest.json").read_text())["lm_eval_version"],
            VERSION)

    def test_another_pythons_wheels_are_binaries_for_it(self):
        calls = []

        def runner(cmd, check=False, env=None):
            calls.append(cmd)
            if "download" in cmd and "--only-binary=:all:" not in cmd:
                # This machine's download finds one dependency as an sdist.
                got = pathlib.Path(cmd[cmd.index("-d") + 1])
                (got / "sqlitedict-2.1.0.tar.gz").write_bytes(b"s")
                (got / "lm_eval-1-py3-none-any.whl").write_bytes(b"w")
            _cache(env)
            return subprocess.CompletedProcess(cmd, 0)

        out = self.root / "o"
        with contextlib.redirect_stdout(io.StringIO()):
            accuracy_offline.build(out,
                                   VERSION, ["mmlu_pro"],
                                   python_version="3.12",
                                   platform="manylinux2014_x86_64",
                                   runner=runner)
        _host, wheel, download, _, install, _ = calls
        # The sdist-only dependency is built into the folder's wheels, and
        # the binaries-only download finds it there.
        self.assertEqual(wheel[3:7],
                         ["wheel", "--no-deps", "-w",
                          str(out / "wheels")])
        self.assertTrue(wheel[-1].endswith("sqlitedict-2.1.0.tar.gz"))
        self.assertEqual(download[download.index("--find-links") + 1],
                         str(out / "wheels"))
        for flag in ("--only-binary=:all:", "--python-version", "3.12",
                     "--platform", "manylinux2014_x86_64"):
            self.assertIn(flag, download)
        self.assertNotIn("--no-index", install)

    def test_a_failed_step_or_an_empty_cache_stops_the_build(self):
        for code, why in ((1, "exited 1"), (0, "no dataset of mmlu_pro")):
            with self.subTest(why), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaisesRegex(RuntimeError, why):
                accuracy_offline.build(self.root / "o",
                                       VERSION, ["mmlu_pro"],
                                       runner=lambda cmd, code=code, **_:
                                       subprocess.CompletedProcess(cmd, code))

    def test_the_fetch_downloads_each_lazy_task(self):
        tasks = [types.SimpleNamespace(dataset=None) for _ in range(2)]
        for t in tasks:
            t.download = (lambda t=t: setattr(t, "dataset", "data"))
        loaded = types.SimpleNamespace(dataset="already")
        fake = types.ModuleType("lm_eval.tasks")
        fake.TaskManager = lambda: None
        fake.get_task_dict = lambda names, _: {
            "group": {
                "a": tasks[0],
                "b": tasks[1]
            },
            "c": loaded
        }
        with mock.patch.dict(sys.modules, {
                "lm_eval": types.ModuleType("lm_eval"),
                "lm_eval.tasks": fake
        }), mock.patch.object(sys, "argv", ["-c", "mmlu_pro"]):
            exec(accuracy_offline.FETCH_DATASETS, {})  # pylint: disable=exec-used
        self.assertEqual([t.dataset for t in tasks], ["data", "data"])
        self.assertEqual(loaded.dataset, "already")


class TestCheck(Case):

    def test_without_a_folder_the_image_or_the_network_has_it(self):
        for image, net, problems in (
            (True, ("huggingface", ), []),
            (False, ("pypi", "huggingface"), []),
            (True, ("pypi", ), ["datasets"]),
            (False, ("huggingface", ), ["lm_eval"]),
            (False, (), ["lm_eval", "datasets"]),
        ):
            with self.subTest(image=image, net=net), \
                    mock.patch.object(accuracy_offline, "_image_has_lm_eval",
                                      return_value=image), \
                    mock.patch.object(
                        accuracy_offline, "reachable",
                        lambda url, net=net: any(n in url for n in net)), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                code = accuracy_offline.main(["check", "--tasks", "mmlu_pro"])
                self.assertEqual(code, int(bool(problems)))
                said = out.getvalue().splitlines()[1:]
                self.assertEqual(len(said), len(problems))
                for line, what in zip(said, problems):
                    self.assertRegex(line, f"CRITICAL ERROR: .*{what}")
                    self.assertIn("accuracy_offline.py build", line)

    def test_the_version_has_one_source(self):
        recipe = re.search(r'(?m)^LM_EVAL_VERSION="([^"]+)"$',
                           RECIPE.read_text())
        with mock.patch.dict(os.environ, {"LM_EVAL_VERSION": ""}):
            # The recipe's own default, not a second pin here.
            self.assertEqual(accuracy_offline.default_lm_eval_version(),
                             recipe.group(1))
            args = accuracy_offline.parse_args(["check", "--tasks", "t"])
            self.assertEqual(args.lm_eval_version, recipe.group(1))
        with mock.patch.dict(os.environ, {"LM_EVAL_VERSION": "9.9"}):
            self.assertEqual(
                accuracy_offline.parse_args(["check", "--tasks",
                                             "t"]).lm_eval_version, "9.9")
            self.assertEqual(
                accuracy_offline.parse_args(
                    ["check", "--tasks", "t", "--lm-eval-version",
                     "1.2"]).lm_eval_version, "1.2")
        # Neither says: the flag is required, never a guess.
        with mock.patch.dict(os.environ, {"LM_EVAL_VERSION": ""}), \
                mock.patch.object(accuracy_offline, "RECIPE",
                                  pathlib.Path(self.root) / "none.sh"), \
                contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit):
            accuracy_offline.parse_args(["check", "--tasks", "t"])


class TestRecipeUsesTheFolder(Case):
    """eval_recipe.sh with ACCURACY_OFFLINE_DIR, up to its model load."""

    def run_recipe(self, folder=None, uv=False, installs=False):
        """(process, the install's arguments, whether the server started)."""
        run = pathlib.Path(tempfile.mkdtemp(dir=self.root))
        work, fake_bin = run / "work", run / "bin"
        work.mkdir()
        fake_bin.mkdir()
        marker, pip_log = run / "server_started", run / "pip_args"
        (work /
         "vllm_server_cmd.txt").write_text(f"echo x > {marker}; sleep 60")
        (work / "eval_cmd.txt").write_text("lm_eval ${EVAL_TASKS}  # base_url")
        # A python3 that cannot import lm_eval, and whose pip writes down its
        # arguments; the lm_eval it installs is a script, or it fails.
        tools = {
            "curl":
            "exit 0",
            "python3":
            f"""
            if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
              echo "$0 $@" > {pip_log}
              cat "${{0%/*}}/../lib/python3.1/site-packages/image.pth" >> {pip_log}
              printf '#!/bin/sh\necho "installed lm_eval: $*"\n' > "${{0%/*}}/lm_eval"
              chmod +x "${{0%/*}}/lm_eval"; exit {int(not installs)}
            fi
            if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then
              shift 2; while [ $# -gt 1 ]; do shift; done
              mkdir -p "$1/bin" "$1/lib/python3.1/site-packages"
              cp "$0" "$1/bin/python3"; exit
            fi
            if [ "$1" = "-c" ] && [ "$2" = "import lm_eval" ]; then exit 1; fi
            exec {sys.executable} "$@"
            """
        }
        if uv:
            # An image with uv: the install goes through it, like pip's.
            tools["uv"] = f"""
            if [ "$1" = venv ]; then
              while [ $# -gt 1 ]; do shift; done
              mkdir -p "$1/lib/python3.1/site-packages"; exit
            fi
            echo "$@" > {pip_log}; exit 1
            """
        for name, text in tools.items():
            (fake_bin / name).write_text("#!/bin/sh\n" + textwrap.dedent(text))
            (fake_bin / name).chmod(0o755)
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("HF_", "TPU_", "TRANSFORMERS_"))
        }
        # Only the fake uv, if any, is on PATH.
        path = [
            d for d in env.get("PATH", "").split(os.pathsep)
            if d and not os.access(os.path.join(d, "uv"), os.X_OK)
        ]
        env["PATH"] = os.pathsep.join([str(fake_bin), *path])
        given = [f"ACCURACY_OFFLINE_DIR={folder}"] if folder else []
        proc = subprocess.run(
            ["bash", str(RECIPE), "SERVED_MODEL_NAME=m", *given],
            cwd=work,
            env=env,
            text=True,
            capture_output=True,
            timeout=30,
            check=False)
        args = pip_log.read_text() if pip_log.exists() else ""
        return proc, args, marker.exists()

    def test_lm_eval_installs_from_the_folder_with_no_index(self):
        folder = self.staged()
        # Into its own environment: the image's packages stay the server's.
        for uv, want in (
            (False, r"\S+/lm_eval/bin/python3 -m pip install "),
            (True, r"pip install --python \S+/lm_eval/bin/python3 "
             "--no-config --offline "),
        ):
            with self.subTest(uv=uv):
                proc, args, started = self.run_recipe(folder, uv=uv)
                self.assertEqual((proc.returncode, started), (1, False))
                self.assertRegex(
                    args, f"^{want}--no-index --find-links {folder}/wheels "
                    rf"lm-eval\[api\]=={VERSION}\n")

    def test_a_folder_it_cannot_use_fails_before_any_install(self):
        for folder, why in ((self.staged(version="0.4.0"),
                             "not LM_EVAL_VERSION"), (self.root,
                                                      "has no manifest.json")):
            with self.subTest(why):
                proc, args, started = self.run_recipe(folder)
                self.assertEqual((proc.returncode, args, started),
                                 (1, "", False))
                self.assertIn(why, proc.stderr)

    def test_without_a_folder_the_eval_runs_the_installed_lm_eval(self):
        proc, args, started = self.run_recipe(installs=True)
        self.assertEqual((proc.returncode, started), (0, True), proc.stderr)
        self.assertIn("installed lm_eval: mmlu_pro", proc.stdout)
        self.assertNotIn("--no-index", args)
        # The install's venv sees the image python3's own packages.
        self.assertEqual(args.splitlines()[1:], site.getsitepackages())


if __name__ == "__main__":
    unittest.main()

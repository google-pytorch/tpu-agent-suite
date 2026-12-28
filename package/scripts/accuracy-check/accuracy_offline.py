#!/usr/bin/env python3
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
"""The accuracy tool and its datasets, staged for a cluster with no internet.

eval_recipe.sh installs lm_eval when the image lacks it, and lm_eval fetches
each task's dataset on first use: with no internet both fail, hours into a
run. A staged folder holds them:

    <dir>/manifest.json   lm_eval version, tasks, python and platform
    <dir>/wheels/         lm-eval[api] and every dependency, as wheels
    <dir>/hf_home/        HF_HOME with each task's dataset cached

Build it with internet, for the image's Python and platform, on a volume the
jobs mount; they install lm_eval from it with no index and run offline:

    accuracy_offline.py build --out <dir> [--lm-eval-version <v>] \\
        --tasks mmlu_pro [--python-version 3.12 \\
        --platform manylinux2014_x86_64]

`check` says early whether an accuracy check could run here: with `--dir`,
eval_recipe.sh (beside this script) `--prove` installs lm_eval from the folder
and builds every task on CPU; without, lm_eval must be in the image or on
PyPI, and the hub must answer. Exit 1, with the reason, when it could not.

    accuracy_offline.py check [--lm-eval-version <v>] --tasks mmlu_pro \\
        [--dir <dir>]
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import urllib.request
from typing import Any, Callable

Path = pathlib.Path

MANIFEST = "manifest.json"
RECIPE = Path(__file__).resolve().parent / "eval_recipe.sh"


def default_lm_eval_version() -> str | None:
    """$LM_EVAL_VERSION, else eval_recipe.sh's own default: one version for
    the recipe that installs lm_eval and the folder staged for it. None when
    neither says (then --lm-eval-version is required)."""
    if os.environ.get("LM_EVAL_VERSION"):
        return os.environ["LM_EVAL_VERSION"]
    try:
        text = RECIPE.read_text(encoding="utf-8")
    except OSError:
        return None
    found = re.search(r'(?m)^LM_EVAL_VERSION="([^"$]+)"$', text)
    return found.group(1) if found else None


PYPI_PROBE = "https://pypi.org/simple/lm-eval/"
HUB_PROBE = "https://huggingface.co/api/datasets?limit=1"
PROBE_TIMEOUT_S = 5.0
# Each task's dataset, fetched now: some lm_eval versions load tasks lazily,
# so building the task dict alone may cache nothing.
FETCH_DATASETS = ("import sys\n"
                  "from lm_eval.tasks import TaskManager, get_task_dict\n"
                  "def leaves(x):\n"
                  "    if isinstance(x, dict):\n"
                  "        for v in x.values():\n"
                  "            yield from leaves(v)\n"
                  "    else:\n"
                  "        yield x\n"
                  "for t in leaves(get_task_dict(sys.argv[1].split(','),"
                  " TaskManager())):\n"
                  "    if getattr(t, 'dataset', None) is None and"
                  " hasattr(t, 'download'):\n"
                  "        t.download()\n")
SDIST_SUFFIXES = (".tar.gz", ".zip", ".tar.bz2")

Runner = Callable[..., subprocess.CompletedProcess]


def requirement(version: str) -> str:
    return f"lm-eval[api]=={version}"


def _run(runner: Runner, cmd: list[str], **kwargs: Any) -> None:
    print("+ " + " ".join(cmd), flush=True)
    done = runner(cmd, check=False, **kwargs)
    if done.returncode:
        raise RuntimeError(f"{cmd[0]} {cmd[1] if len(cmd) > 1 else ''} "
                           f"exited {done.returncode}")


def _sdist_wheels(out: Path, version: str, wheels: Path,
                  runner: Runner) -> None:
    """Build a wheel of every dependency that pip finds only as an sdist."""
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        _run(runner, [
            sys.executable, "-m", "pip", "download",
            requirement(version), "-d", tmp
        ])
        sdists = sorted(
            str(f) for f in Path(tmp).iterdir()
            if f.name.endswith(SDIST_SUFFIXES))
        if sdists:
            _run(runner, [
                sys.executable, "-m", "pip", "wheel", "--no-deps", "-w",
                str(wheels), *sdists
            ])


def build(out: Path,
          version: str,
          tasks: list[str],
          *,
          python_version: str | None = None,
          platform: str | None = None,
          runner: Runner = subprocess.run) -> dict[str, Any]:
    """Download the wheels, cache the datasets, write the manifest."""
    wheels, hf_home = out / "wheels", out / "hf_home"
    wheels.mkdir(parents=True, exist_ok=True)
    hf_home.mkdir(parents=True, exist_ok=True)
    if python_version or platform:
        # Another interpreter's wheels: binaries only, as pip requires. A
        # dependency published only as an sdist is built into a wheel here
        # first, and pip finds it beside the others.
        _sdist_wheels(out, version, wheels, runner)
        download = [
            sys.executable, "-m", "pip", "download",
            requirement(version), "-d",
            str(wheels), "--only-binary=:all:", "--implementation", "cp",
            "--find-links",
            str(wheels)
        ]
        if python_version:
            download += ["--python-version", python_version]
        if platform:
            download += ["--platform", platform]
    else:
        # Same interpreter: download binary wheels and build any sdist-only
        # dependencies into .whl so offline installs need no build isolation.
        download = [
            sys.executable, "-m", "pip", "wheel",
            requirement(version), "-w",
            str(wheels)
        ]
    _run(runner, download)
    with tempfile.TemporaryDirectory() as tmp:
        venv = Path(tmp) / "venv"
        _run(runner, [sys.executable, "-m", "venv", str(venv)])
        py = str(venv / "bin" / "python")
        # This machine's own wheels when the folder is for another Python.
        source = ([] if python_version or platform else
                  ["--no-index", "--find-links",
                   str(wheels)])
        _run(runner,
             [py, "-m", "pip", "install", *source,
              requirement(version)])
        env = dict(os.environ,
                   HF_HOME=str(hf_home),
                   HF_HUB_CACHE=str(hf_home / "hub"),
                   HF_DATASETS_CACHE=str(hf_home / "datasets"),
                   HF_MODULES_CACHE=str(hf_home / "modules"),
                   TORCH_DEVICE_BACKEND_AUTOLOAD="0")
        _run(runner, [py, "-c", FETCH_DATASETS, ",".join(tasks)], env=env)
    if not any(f.is_file() for f in hf_home.rglob("*")):
        raise RuntimeError(f"no dataset of {','.join(tasks)} was cached in "
                           f"{hf_home}: the folder would not run offline")
    manifest = {
        "lm_eval_version": version,
        "tasks": sorted(tasks),
        "python_version": python_version
        or "{}.{}".format(*sys.version_info[:2]),
        "platform": platform,
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n",
                                encoding="utf-8")
    return manifest


def reachable(url: str, timeout: float = PROBE_TIMEOUT_S) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout):
            return True
    except Exception:  # pylint: disable=broad-exception-caught
        return False


def _image_has_lm_eval() -> bool:
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    return subprocess.run([sys.executable, "-c", "import lm_eval"],
                          env=env,
                          capture_output=True,
                          check=False).returncode == 0


def prove(version: str, tasks: list[str], folder: Path) -> tuple[bool, str]:
    """(whether an accuracy job could run from the folder, eval_recipe.sh's
    last line about it), by the code that job runs first."""
    with tempfile.TemporaryDirectory() as work:
        done = subprocess.run([
            "bash",
            str(RECIPE), "--prove", f"EVAL_TASKS={','.join(tasks)}",
            f"LM_EVAL_VERSION={version}", f"ACCURACY_OFFLINE_DIR={folder}"
        ],
                              cwd=work,
                              capture_output=True,
                              text=True,
                              check=False)
    said = (done.stderr if done.returncode else done.stdout).strip()
    return done.returncode == 0, said.splitlines()[-1].removeprefix(
        "ERROR: ") if said else f"eval_recipe.sh exited {done.returncode}"


def check(version: str,
          tasks: list[str],
          folder: Path | None = None) -> dict[str, Any]:
    """Whether an accuracy check could run here, and why not."""
    if folder is not None:
        ok, said = prove(version, tasks, folder.resolve())
        return {"ok": ok, "proof": said, "problems": [] if ok else [said]}
    fix = ("build a folder with `accuracy_offline.py build` on a machine "
           "with internet and pass it as ACCURACY_OFFLINE_DIR")
    problems = []
    if not _image_has_lm_eval() and not reachable(PYPI_PROBE):
        problems.append(f"lm_eval {version} is not in the image and PyPI is "
                        f"unreachable: {fix}")
    if not reachable(HUB_PROBE):
        problems.append(f"the datasets of {','.join(tasks)} are on the "
                        f"Hugging Face hub, which is unreachable: {fix}")
    return {"ok": not problems, "problems": problems}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("build", "check"):
        s = sub.add_parser(name)
        version = default_lm_eval_version()
        s.add_argument("--lm-eval-version",
                       default=version,
                       required=version is None,
                       help="lm_eval to stage or check (default: "
                       "$LM_EVAL_VERSION, else eval_recipe.sh's)")
        s.add_argument("--tasks",
                       required=True,
                       help="comma-separated lm_eval tasks")
        if name == "build":
            s.add_argument("--out", required=True)
            s.add_argument("--python-version", default=None)
            s.add_argument("--platform", default=None)
        else:
            s.add_argument("--dir", default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tasks = [t for t in args.tasks.split(",") if t]
    if args.command == "build":
        try:
            manifest = build(Path(args.out),
                             args.lm_eval_version,
                             tasks,
                             python_version=args.python_version,
                             platform=args.platform)
        except (OSError, RuntimeError) as exc:
            print(json.dumps({"status": "error", "error": str(exc)}))
            return 1
        print(json.dumps({"status": "ok", "dir": args.out, **manifest}))
        return 0
    result = check(args.lm_eval_version, tasks,
                   Path(args.dir) if args.dir else None)
    print(json.dumps(result))
    for problem in result["problems"]:
        print(f"CRITICAL ERROR: {problem}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

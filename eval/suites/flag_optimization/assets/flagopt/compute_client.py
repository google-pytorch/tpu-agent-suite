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
"""Thin standard-library client for `framework/runtime.py compute`.

Used by `flagopt` (for the agent's runs), the flag-optimization verifier
(`measure.py`, running from a tamper-proof copy under `tests/`), and
`record_baseline.py`, so every TPU measurement runs through the active
compute backend (`$COMPUTE_BACKEND`, default `gke_job`).

Each `Compute` instance isolates its job records in its own
`TPU_AGENT_SUITE_HOME`, runs `runtime.py` with `python3 -I` (isolated from
user site-packages and `PYTHONPATH`), and loads only the staged drivers
directory (if any).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# Where `suite_to_harbor` stages a self-contained copy of framework/ and any
# discovered external compute drivers.
COMPUTE_RUNTIME_DIRNAME = "__compute_runtime__"
DEFAULT_BACKEND = "gke_job"

# Exit codes `compute job wait` returns with a structured JSON outcome on
# stdout (0 = reached, 2 = failure_logged, 3 = timed_out, 4 = job_ended).
# Exit code 1 is a runtime error and must raise ComputeError.
WAIT_EXIT_CODES = frozenset({0, 2, 3, 4})


class ComputeError(RuntimeError):
    """A failed `runtime.py` call, carrying its structured `error_code`."""

    def __init__(self, message: str, code: str = "CLI_ERROR"):
        super().__init__(message)
        self.code = code


def detect_backend(env: Mapping[str, str] | None = None) -> str:
    """Backend for this run: `$COMPUTE_BACKEND`, defaulting to `gke_job`."""
    src = os.environ if env is None else env
    return (src.get("COMPUTE_BACKEND") or "").strip() or DEFAULT_BACKEND


def backend_flags(backend: str, cluster: dict[str, str]) -> list[str]:
    """Target flags for `runtime.py compute --backend <backend>`.

    The task spec sets the image, accelerator and topology; on `gke_job` it
    also sets namespace, queue, priority and declared duration (overridable
    from `GKE_*` env vars via `cluster_settings`). Other backends accept
    `--image`, `--tpu-accelerator` and `--tpu-topology` directly and map or
    validate them in their driver.
    """
    flags = [
        "--image",
        cluster["image"],
        "--tpu-accelerator",
        cluster["accelerator"],
        "--tpu-topology",
        cluster["topology"],
    ]
    if backend == "gke_job":
        flags += [
            "--namespace",
            cluster["namespace"],
            "--queue",
            cluster["queue"],
            "--priority",
            cluster["priority"],
            "--declared-duration-minutes",
            str(cluster["declared_duration_minutes"]),
        ]
    return flags


def resolve_runtime(anchor: Path) -> tuple[Path, tuple[Path, ...]]:
    """Locate `framework/runtime.py` and any staged external drivers directory.

    Search order:
      1. `$FLAGOPT_COMPUTE_RUNTIME` (override for tests; pairs with
         `<anchor>/__compute_runtime__/drivers` if present).
      2. `<anchor>/__compute_runtime__/framework/runtime.py` (staged inside
         `/opt/flagopt/` for the agent and inside `tests/` for the verifier).
      3. Repository checkout fallback (`<parent>/framework/runtime.py`), for
         developer tools like `record_baseline.py`.
    """
    staged_root = anchor / COMPUTE_RUNTIME_DIRNAME
    staged_drivers = staged_root / "drivers"
    drivers: tuple[Path,
                   ...] = ((staged_drivers, ) if staged_drivers.is_dir() else
                           ())

    override = os.environ.get("FLAGOPT_COMPUTE_RUNTIME")
    if override:
        return Path(override), drivers

    staged_rt = staged_root / "framework" / "runtime.py"
    if staged_rt.is_file():
        return staged_rt, drivers

    for parent in (anchor, *anchor.parents):
        cand = parent / "framework" / "runtime.py"
        if cand.is_file():
            return cand, ()

    raise ComputeError(
        f"compute runtime not found under {staged_root} or parent directories",
        "CLI_MISSING",
    )


def _last_json(text: str) -> dict[str, Any]:
    """The last JSON object printed (`job wait` prints a status line first)."""
    for line in reversed((text or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                parsed = json.loads(line)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                return parsed
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _last_json_list(text: str) -> list[dict[str, Any]]:
    """The last JSON list of objects printed (`job list --json`)."""
    for line in reversed((text or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("["):
            try:
                parsed = json.loads(line)
            except ValueError:
                continue
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)]
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        return []
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    return []


class Compute:
    """One packageless compute run: submit, wait, status, logs, list, cancel."""

    def __init__(self,
                 runtime: str | os.PathLike[str],
                 backend: str,
                 flags: list[str],
                 home: str | os.PathLike[str],
                 *,
                 drivers: tuple[str | os.PathLike[str], ...] = (),
                 run_id: str | None = None,
                 python: str = sys.executable,
                 call_timeout: float = 600):
        self.runtime = Path(runtime)
        self.backend = backend
        self.flags = list(flags)
        self.home = Path(home)
        self.drivers = tuple(str(d) for d in drivers)
        self.python = python
        self.call_timeout = call_timeout
        self.run_id: str | None = run_id

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["TPU_AGENT_SUITE_HOME"] = str(self.home)
        if self.drivers:
            env["TPU_AGENT_SUITE_COMPUTE_DRIVERS"] = os.pathsep.join(
                self.drivers)
        else:
            env.pop("TPU_AGENT_SUITE_COMPUTE_DRIVERS", None)
        env.pop("TPU_AGENT_SUITE_JOBS_DIR", None)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONSTARTUP", None)
        return env

    def _run(self,
             args: list[str],
             *,
             timeout: float | None = None,
             ok_codes: frozenset[int] | tuple[int, ...] = (0, ),
             what: str = "compute",
             expect_list: bool = False) -> Any:
        cmd = [self.python, "-I", str(self.runtime)] + args
        try:
            proc = subprocess.run(cmd,
                                  capture_output=True,
                                  text=True,
                                  env=self._env(),
                                  timeout=timeout or self.call_timeout,
                                  check=False)
        except subprocess.TimeoutExpired as exc:
            raise ComputeError(f"`{what}` timed out", "CLI_TIMEOUT") from exc
        except OSError as exc:
            raise ComputeError(f"cannot run the compute runtime: {exc}",
                               "CLI_MISSING") from exc
        if proc.returncode not in ok_codes:
            err = _last_json(proc.stderr) or _last_json(proc.stdout)
            code = str(err.get("error_code") or "CLI_ERROR")
            message = err.get("message") or (proc.stderr or proc.stdout
                                             or "").strip()[-1500:]
            raise ComputeError(
                f"`{what}` failed ({code}, exit {proc.returncode}): "
                f"{message}", code)
        if expect_list:
            return _last_json_list(proc.stdout)
        return _last_json(proc.stdout)

    def start(self) -> str:
        """Open the run every job of this Compute belongs to."""
        self.home.mkdir(parents=True, exist_ok=True)
        doc = self._run(["start-run", "--workspace",
                         str(self.home)],
                        what="start-run")
        if not doc.get("run_id"):
            raise ComputeError(f"start-run returned no run_id: {doc}",
                               "CLI_BAD_OUTPUT")
        self.run_id = str(doc["run_id"])
        return self.run_id

    def _compute(self, args: list[str], **kw: Any) -> Any:
        """`runtime.py compute <args>` on this run's backend and target."""
        if self.run_id is None:
            self.start()
        action = " ".join(args[:2] if args[0] == "job" else args[:1])
        return self._run(["compute", "--backend", self.backend] + self.flags +
                         ["--run-id", str(self.run_id)] + args + ["--json"],
                         what=f"compute {action}",
                         **kw)

    def submit(self, recipe: str | os.PathLike[str], name: str) -> str:
        doc = self._compute(
            ["submit", "--recipe",
             str(recipe), "--name", name])
        if not doc.get("job_id"):
            raise ComputeError(f"submit returned no job_id: {doc}",
                               "CLI_BAD_OUTPUT")
        return str(doc["job_id"])

    def wait(self, job_id: str, until: str, timeout_s: int) -> dict[str, Any]:
        """`job wait`: outcome reached | timed_out | job_ended | failure_logged."""
        return self._compute([
            "job",
            "wait",
            "--job-id",
            job_id,
            "--until",
            until,
            "--timeout",
            str(int(timeout_s)),
            "--no-default-fail-patterns",
        ],
                             timeout=timeout_s + 300,
                             ok_codes=WAIT_EXIT_CODES)

    def status(self, job_id: str) -> dict[str, Any]:
        return self._compute(["job", "status", "--job-id", job_id])

    def logs(self, job_id: str) -> str:
        return str(
            self._compute(["job", "logs", "--job-id", job_id]).get("logs")
            or "")

    def cancel(self, job_id: str) -> None:
        self._compute(["job", "cancel", "--job-id", job_id], timeout=300)

    def list_jobs(self, *, refresh: bool = True) -> list[dict[str, Any]]:
        args = ["job", "list"]
        if not refresh:
            args.append("--no-refresh")
        return self._compute(args, expect_list=True)

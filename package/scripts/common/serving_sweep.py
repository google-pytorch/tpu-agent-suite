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
"""One serving sweep, spread over several identical servers at once.

serving_benchmark.py measures one server, one (isl, osl) shape after another.
A sweep of several shapes -- 1k/1k, 1k/8k, 8k/1k -- takes the sum of them.
This script runs the shapes side by side on servers started from one launch
recipe, so it takes about as long as the busiest server's share:

    serving_sweep.py run     --runtime "<runtime>" --package P --run-id R \\
        --name gemma --port 8000 --recipe launch_vllm.sh --server-input ... \\
        [--leader JOB[@PROFILE]] [--max-model-len N] [--patch P ...] \\
        [--hardware KEY] [--role serving|code] [--slot-wait-s SECONDS] \\
        [--keep-servers] --out-dir bench_work \\
        -- <serving_benchmark.py's flags: --isl-osl, --concurrency, --engine,
        --model, --tokenizer, --stop-below-gain-pct, --stop-on-failure, ...>
    serving_sweep.py plan    --out sweep_plan.json [--max-model-len N] \\
        -- <the same client flags>       what `run` would queue, run nothing
    serving_sweep.py merge   --out-dir bench_work
    serving_sweep.py wait    --out-dir bench_work [--out-dir ...] \\
        [--max-secs 540]                one line per run, once all end
    serving_sweep.py cleanup --runtime "<runtime>" --package P --run-id R \\
        --out-dir bench_work

The client flags after `--` are serving_benchmark.py's, read by its own
parser, so they mean and default to what they would in one run. This script
sets `--base-url`, `--output-dir`, and (when resuming finished cells)
`--resume-cells` for each shape's client, and its `--isl-osl` and `--seed`.

The unit of work is a whole shape. serving_benchmark.py stops a shape early
by comparing each concurrency with the ones before it, so one shape's
concurrencies must run in order, in one client, against one server. The
shapes wait in a queue, longest first; each server takes the next one when
it finishes the last, so a shape that stops early frees its server for the
rest.

Each shape is measured as it would be in one unsharded sweep: the same client
flags, the full `--concurrency` list (the client filters it as it would
there), and a base seed that puts every cell at its place in the unsharded
grid. `merge` puts the shapes back into one `summary.json` in
serving_benchmark.py's layout, each shape judged by its `shape_ok`, with a
`shards` list naming the server each shape ran on.

Servers. `--leader` is a server that is already serving the model -- the
deployment onboarding verified, or one an earlier onboarding in this run left
serving with the same deployment -- and is never cancelled here; it may be
given more than once, each as `JOB` or `JOB@PROFILE`. A leader must be a job
of this run submitted with `--serve`: only those get the Service a client
reaches at `http://<job id>:<port>`; one that is not is left out, and so is
one of another kind of TPU than the first. Every other server is started here
from `--recipe`, with `--serve` for the same reason, on a slot `tpu_slots.py`
books in the session's parallel.json, and only after the first server serves,
so the compile cache and weights it leaves on a shared volume are warm for the
rest. They are cancelled however the run ends; a run that died before it could
cancel them is cleaned up with `cleanup`, from its sweep_status.json.

A shape whose server stopped serving on a side-by-side backend goes back in the
queue for another server (unless the server died from a deterministic failure
that would repeat), keeping the cells it finished: its next client is given
them (`serving_benchmark.py --resume-cells`), keeps each at the seed it had,
and runs only the rest. A shape whose client could not start (exit 2 with the
server still serving) fails without one, since it would fail the same way
again.

Failures. Every failed or lost owned server is classified (oom_signatures.py)
from the `job wait` line and its log. On side-by-side backends, a server
started here is replaced on its slot, up to `--server-restarts` times (default
0, opt-in), after a transient infra failure or mid-shape loss; a deterministic
failure (HBM OOM, VMEM OOM, `ShapeSpecializationError`, invalid flag, patch
mismatch) fails cleanly without retrying unchanged, and stops the sweep when no
server has served. Cluster admission wait is tracked separately under
`--admission-timeout` (default 4h) so queue stalls do not burn
`--start-timeout`; `admission_wait_s`, `failure_class`, `failure_kind`, and
`failure_reason` are recorded in `sweep_status.json`, `sweep_result.json`, and
the merged summary.

Every server is one kind of TPU: tpu_slots.py's hardware key (accelerator,
topology, chips per job, image), whichever profiles reach it, since a shape
measured on other hardware is a different measurement. The kind is the first
leader's; without one, the first server goes to the kind with the most free
slots, so the rest find room beside it. Followers book only slots of that
kind, and every one is submitted with the same image (`--server-image`, else
the kind's), so a profile's own image never stands in for the verified one.
`merge` refuses shapes measured on more than one kind. To compare hardware,
run one sweep per kind and compare the summaries.

`--hardware KEY` pins the kind: every server books a slot of that
tpu_slots.py hardware key, and a leader of another kind is left out.
`--role serving|code` passes the lane to `tpu_slots.py`, and `--slot-wait-s`
lets the first server (without `--leader`) wait for a busy slot instead of
refusing right away.

`--patch P`, repeatable, makes the sweep one arm of a patched A/B: every
server it starts gets each patch, apply_vllm_patch.sh and a vllm_patches.txt
naming them in order, which serve_vllm.sh applies before vLLM starts (so the
recipe must start vLLM through serve_vllm.sh). A patch that does not apply
fails its server and stops the sweep: every other server would fail the same
way. A sweep with `--patch` takes no `--leader`: it could not tell what the
leader runs. The summary lists each patch with its sha256.

`--keep-servers` leaves every server started here that served running, its
slot held, after the sweep, so the caller can profile it; sweep_status.json
marks each `kept`, and `cleanup` cancels them.

On a cluster that stops jobs a fixed time after they start, pass
`--server-budget-s`, the part of that limit a server may spend serving shapes:
a server takes no new shape once its budget is spent, and the shapes left go
to the others. The budget counts from the start of its job's current run, as
`job status` reports it before each shape: Kubernetes restarts that clock when
Kueue readmits a job it preempted, as the cluster's limit restarts. When
`job status` reports no start, it counts from the submit (for a leader, as
`job list` records it; `--leader-age-s` when it has none).

Only backends whose compute driver declares `supports_parallel_sweep` (`gke_job`
by default when capability metadata is absent) run servers side by side here; a
server on any other backend is refused. Backends declaring `injob_sweep_client`
run the benchmark client inside the server's own job against its loopback
(127.0.0.1, else [::1] on an IPv6-only pod) rather than colocating a separate
client job; each shape's raw per-replicate results come back with it.

Everything goes through `<runtime> compute`. The threads share one lock, for
the queue and the status file; each writes only its own shape's directory.

`run` writes `<out-dir>/sweep_plan.json` first, `<out-dir>/sweep_status.json`
as it goes and `<out-dir>/sweep_result.json` once it ends, each whole, into an
out-dir no earlier run used. Exit codes: 0 every shape measured cleanly, 1 a
shape failed or was not run, 2 no server could serve the sweep, or the
request ended before running (`invalid_input`, `refused`, `stopped`, or
`needs_input` in `sweep_result.json`).

`wait` blocks until every run named has ended (its sweep_result.json exists)
or died (its process is gone with no result), or `--max-secs` pass, and
prints each run's status and shapes done: exit 0 all ended, 3 wait again.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import enum
import hashlib
import io
import json
import math
import os
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import oom_signatures  # noqa: E402  # pylint: disable=wrong-import-position
import serving_benchmark  # noqa: E402  # pylint: disable=wrong-import-position
import tpu_slots  # noqa: E402  # pylint: disable=wrong-import-position

Path = pathlib.Path
write_atomic = tpu_slots.write_atomic

# The client's: 0 every shape measured, 1 one failed, 2 nothing could run.
EXIT_OK = serving_benchmark.EXIT_OK
EXIT_FAILED = serving_benchmark.EXIT_CELL_FAILED
EXIT_SETUP = serving_benchmark.EXIT_SETUP
EXIT_WAITING = 3


class Wait(enum.IntEnum):
    """`compute job wait`'s exit codes."""
    REACHED = 0
    FAILURE_LOGGED = 2
    TIMED_OUT = 3
    JOB_ENDED = 4
    # Not `job wait`'s: the sweep stopped waiting on a client because the
    # server it was placed beside is no longer running.
    SERVER_GONE = 5


# One `job wait` call; short, so a stop request is seen within a poll or two.
WAIT_CHUNK_S = 120
# Matches `framework/compute/cli.py`'s WAIT_POLL_SEC: `job wait` stops a phase
# once less than one poll interval (plus slowest poll latency) remains, so a
# chunk of this size or smaller exits after one poll (often reporting 0s).
WAIT_POLL_S = 10
# Tries of one shape -- a client submit that failed, or a server lost during
# it -- before the shape counts as failed.
SHAPE_TRIES = 2
# Default replacement servers per slot after transient/unknown infra loss
# (0 keeps default `main` behavior; pass e.g. --server-restarts 2 to opt in).
SERVER_RESTARTS = 0
# A job the cluster takes back and starts again gets a full start window, this
# many times per wait; an attempt after that counts against the last window.
CLUSTER_RESTARTS = 3
# Default parallel backend when `config show --json` capability metadata is
# absent (e.g. direct unit-test calls). Runtime calls use driver-declared
# capabilities (`supports_parallel_sweep`, `injob_sweep_client`,
# `injob_output_dirs`) instead.
PARALLEL_BACKENDS: tuple[str, ...] = ("gke_job", )

# How a server is known to serve, or to have failed to.
SERVER_READY = "Application startup complete"
SERVER_FAILED = (r"WEIGHTS FAILED|Traceback \(most recent call last\)|"
                 r"serve_vllm: patch (does not apply|failed)|"
                 r"RuntimeBufferAllocationFailure|CompileTimeHbmOom|VmemOom|"
                 r"ShapeSpecializationError")
PATCH_FAILED = re.compile(r"patch (does not apply|failed)")
HEALTH_TIMEOUT = re.compile(r"did not answer within \d+s")
PATCHES_APPLIED = "serve_vllm: applied"
INJOB_SHAPES_DONE = "serving_sweep: all_shapes_done"
APPLIER = HERE / "vllm_patches" / "apply_vllm_patch.sh"

# Each shape's client: a job beside its server running CLIENT_RECIPE, which
# keeps serving_benchmark.py's exit code in a file so the job's files come
# back however the shape went.
CLIENT_RECIPE = HERE / "serving_sweep_client.sh"
INJOB_RECIPE = HERE / "serving_sweep_injob.sh"
CLIENT_DIR = "serving_bench"
CLIENT_INPUTS = (
    HERE / "serving_benchmark.py",
    HERE / "benchmark_fastapi_server.py",
    # The client copies a gs:// tokenizer with it.
    HERE.parent / "tpu-model-onboarding" / "fetch_weights.py",
)
CLIENT_OUTPUTS = ("summary.json", "summary.md", "client.json", "exit_code")
# Client flags this script sets: for every shape, and per shape from the
# caller's (one shape each, at its own seed).
SET_HERE = ("--base-url", "--output-dir", "--resume-cells")
PER_SHAPE = ("--isl-osl", "--seed", "--only-cells")
# Total seconds a server may wait for cluster admission without counting
# against --start-timeout; the sweep enforces this cumulative budget across
# WAIT_CHUNK_S (120s) chunks passed to `compute job wait --admission-timeout`.
ADMISSION_TIMEOUT_S = 4 * 3600.0
# The cells a lost shape's next client keeps, shipped beside it.
RESUME_INPUT = "resume_cells.json"
# A server's fields in the merged summary: the first eight always, the rest
# when the sweep recorded them.
SERVER_FIELDS = ("label", "job_id", "profile", "hardware", "resource", "owned",
                 "state", "error", "served", "restarts", "starts", "lost",
                 "admission_wait_s", "failure_kind", "failure_class",
                 "failure_reason")


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(data, indent=1) + "\n")


def mirror_file(out: Path, mirror: Path | None, source: Path) -> None:
    """Copy `source`, a file under `out`, to the same relative path under `mirror`.

    `--mirror-dir` exists for sweeps whose `--out-dir` is somewhere the agent
    cannot read (the Hillclimber's protected campaign storage): the sweep's
    plan, status, result and per-point summaries are duplicated into a
    directory the agent can read, so it can follow progress. The copy is
    best effort -- a failure is reported on stderr and never fails the
    sweep, since `out` keeps the authoritative files -- and a no-op when
    `mirror` is unset or is `out` itself.

    The mirror is the agent's directory and this process is not sandboxed,
    so nothing under it is followed: a symlink at any level of the relative
    path, or a destination that resolves outside the mirror, is refused
    rather than written through. Bytes are copied as they are.
    """
    if mirror is None or not source.is_file():
        return
    try:
        if mirror.is_symlink():
            raise OSError(f"{mirror} is a symlink")
        mirror.mkdir(parents=True, exist_ok=True)
        mirror_root = mirror.resolve()
        if mirror_root == out.resolve():
            return
        rel = source.relative_to(out)
        parent = mirror_root
        for part in rel.parts[:-1]:
            parent = parent / part
            if parent.is_symlink():
                raise OSError(f"{parent} is a symlink")
            parent.mkdir(exist_ok=True)
        dest = parent / rel.name
        if dest.is_symlink():
            raise OSError(f"{dest} is a symlink")
        if not dest.parent.resolve().is_relative_to(mirror_root):
            raise OSError(f"{dest} resolves outside {mirror_root}")
        fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(source.read_bytes())
            os.replace(tmp, dest)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
    except (OSError, ValueError) as exc:
        print(f"serving_sweep: could not mirror {source} to {mirror}: {exc}",
              file=sys.stderr)


def shape_id(isl: int, osl: int) -> str:
    return f"isl{isl}_osl{osl}"


def with_image(kind: str | None, image: str | None) -> str | None:
    """`kind` with its image replaced: the image the servers run."""
    hardware = tpu_slots.Hardware.parse(kind)
    if hardware is None or not image:
        return kind
    return hardware._replace(image=image).key


def image_environment(image: str | None) -> dict[str, str]:
    """Container image fields for `summary.json['environment']`."""
    if not image:
        return {}
    out = {"image": image}
    _, sep, digest = image.partition("@sha256:")
    if sep and digest:
        out["image_digest"] = f"sha256:{digest}"
    return out


def flag_name(arg: str) -> str:
    return arg.split("=", 1)[0]


def without_flags(argv: list[str], names: tuple[str, ...]) -> list[str]:
    """`argv` less every `--name value` and `--name=value` of `names`."""
    out, skip = [], False
    for arg in argv:
        if skip:
            skip = False
            continue
        if arg in names:
            skip = True
            continue
        if flag_name(arg) in names:
            continue
        out.append(arg)
    return out


# ------------------------------------------------------------------ plan


def parse_client(client_args: list[str]) -> argparse.Namespace:
    """The client flags as serving_benchmark.py reads them, or ValueError."""
    clash = [a for a in client_args if flag_name(a) in SET_HERE]
    if clash:
        raise ValueError(f"{', '.join(clash)} are set here for each shape's "
                         "client; leave them out")
    errors = io.StringIO()
    try:
        with contextlib.redirect_stderr(errors):
            client = serving_benchmark.parse_args(
                list(client_args) + ["--output-dir", CLIENT_DIR])
    except SystemExit as exc:
        raise ValueError("the client flags are not serving_benchmark.py's: " +
                         (errors.getvalue().strip().splitlines() or [str(exc)]
                          )[-1]) from exc
    if client.workload != "random":
        raise ValueError(f"--workload {client.workload} is not supported: "
                         "a sweep spreads ISL:OSL shapes over servers, and "
                         "this workload has none. Run serving_benchmark.py "
                         "once against the server instead.")
    return client


def shape_cost(client: argparse.Namespace, isl: int, osl: int,
               c_range: list[int]) -> float:
    """A rough duration, used only to queue the longest shapes first.

    Waves of requests (prompts / concurrency) times the tokens one request
    takes, with a prefill token counted as an eighth of a decode step: a
    guess, but the order it gives (1k/8k before 8k/1k before 1k/1k) is the
    one that matters.
    """
    return sum(
        math.ceil(serving_benchmark.prompts_for(client, c) / c) *
        (osl + isl / 8) for c in c_range)


def shape_only_cells(plan: dict[str, Any], shape: dict[str,
                                                       Any]) -> str | None:
    """The plan's `--only-cells` rules that match at least one cell of `shape`."""
    spec = (plan.get("settings") or {}).get("only_cells")
    if not spec:
        return None
    rules = serving_benchmark.parse_avoid_rules(spec, "--only-cells")
    concs = sorted({
        *shape.get("c_range", ()),
        *(c["concurrency"] for c in shape.get("skipped", ())),
    })
    matched = [
        rule[3] for rule in rules if any(
            serving_benchmark.avoid_rule_for(shape["isl"], shape["osl"], c,
                                             [rule]) is not None
            for c in concs)
    ]
    return ",".join(matched) if matched else None


def make_plan(client_args: list[str],
              max_model_len: int | None) -> dict[str, Any]:
    """The shapes to run, each with what its client will keep, and its seed."""
    client = parse_client(client_args)
    concurrencies = sorted(set(client.concurrencies))
    shapes = []
    for index, (isl, osl) in enumerate(client.cells):
        kept, skipped = serving_benchmark.filter_c_range(
            isl,
            osl,
            concurrencies,
            max_model_len=max_model_len,
            range_ratio=client.range_ratio,
            max_concurrency_limit=client.max_concurrency_limit,
            avoid_rules=client.avoid_rules,
            only_cells=client.only_cells_rules,
        )
        shapes.append({
            "id":
            shape_id(isl, osl),
            "isl":
            isl,
            "osl":
            osl,
            # The shape's place in --isl-osl. The client seeds a cell by its
            # place in its own grid, so a base seed past every earlier
            # shape's cells puts it where the unsharded sweep would.
            "index":
            index,
            "seed":
            client.seed + index * len(concurrencies) * client.replicates,
            # What the client will run, for sizing and ordering only: it is
            # sent the full list and filters it the same way itself.
            "c_range":
            kept,
            "skipped":
            skipped,
            "cost":
            round(shape_cost(client, isl, osl, kept)),
        })
    ids = [s["id"] for s in shapes]
    if len(set(ids)) != len(ids):
        raise ValueError(f"--isl-osl names a shape twice: {client.isl_osl}")
    return {
        "created_at":
        utc_now(),
        "client_args":
        list(client_args),
        "max_model_len":
        max_model_len,
        # What the merged summary says when no shape's client wrote one.
        "settings": {
            "engine": client.engine,
            "num_prompts": client.num_prompts,
            "replicates": client.replicates,
            "range_ratio": client.range_ratio,
            "seed": client.seed,
            "max_concurrency_limit": client.max_concurrency_limit,
            "avoid": client.avoid or None,
            "only_cells": client.only_cells or None,
            "prompts_per_concurrency": client.prompts_per_concurrency,
            "stop_below_gain_pct": client.stop_below_gain_pct,
            "stop_on_failure": client.stop_on_failure,
            "sweep_mode": serving_benchmark.sweep_mode(client),
        },
        # Longest first: the long tail starts early and the short shapes fill
        # in behind it.
        "queue": [
            s["id"]
            for s in sorted(shapes, key=lambda s: (-s["cost"], s["index"]))
            if s["c_range"]
        ],
        "shapes":
        shapes,
    }


# ------------------------------------------------------------------ compute


def _run_in_own_group(argv: list[str], stdout: Any, stderr: Any,
                      timeout: float | None) -> int:
    """Run `argv` in its own session; on timeout kill its whole group.

    `subprocess.run` kills only the direct child on timeout, leaving any
    worker it forked running (and holding its output files open).
    """
    proc = subprocess.Popen(argv,
                            stdin=subprocess.DEVNULL,
                            stdout=stdout,
                            stderr=stderr,
                            start_new_session=True)
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5)
        # A worker that ignores SIGTERM keeps the group alive past its leader.
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        raise
    except BaseException:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        raise


class Compute:
    """`<runtime> compute ...` calls, each with its output in its own files.

    Files, not pipes: a non-serving `submit` starts a watcher process that
    inherits the caller's stdout, and reading a pipe would wait for it. The
    watcher may write to the file later, so the result is the first JSON line,
    which compute printed before it exited; `submit_job` also finds the job by
    its name in `job list` when that line names none.
    """

    def __init__(self,
                 runtime: str,
                 package: str | None,
                 run_id: str | None,
                 calls_dir: Path,
                 workspace: str | None = None):
        self.runtime = runtime
        # A quoted --runtime "python3 ~/..." reaches us with its ~ unexpanded.
        self.base = [os.path.expanduser(t)
                     for t in shlex.split(runtime)] + ["compute"]
        self.package, self.run_id, self.workspace = package, run_id, workspace
        self.calls_dir = calls_dir
        self._n = 0
        self._lock = threading.Lock()

    def __call__(self,
                 *args: str,
                 profile: str | None = None,
                 timeout: float | None = None,
                 tail: list[str] | None = None) -> tuple[int, dict[str, Any]]:
        argv = self.base + list(args) + ["--json"]
        if self.workspace:
            argv += ["--workspace", self.workspace]
        if self.package:
            argv += ["--package", self.package]
        if self.run_id:
            argv += ["--run-id", self.run_id]
        if profile:
            argv += ["--profile", profile]
        argv += tail or []
        with self._lock:
            self._n += 1
            stem = self.calls_dir / f"{self._n:04d}-{args[0]}"
        stem.parent.mkdir(parents=True, exist_ok=True)
        out, err = stem.with_suffix(".out"), stem.with_suffix(".err")
        with open(out,
                  "w", encoding="utf-8") as fo, open(err,
                                                     "w",
                                                     encoding="utf-8") as fe:
            timed_out = False
            try:
                rc = _run_in_own_group(argv, fo, fe, timeout)
            except subprocess.TimeoutExpired:
                rc = -1
                timed_out = True
            except OSError as exc:
                rc = -1
                fe.write(f"{exc}\n")
        body: Any = {}
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                body = json.loads(line)
                break
            except ValueError:
                continue
        if rc and not body:
            err_text = err.read_text(encoding="utf-8").strip()[-600:]
            if timed_out and not err_text:
                err_text = f"command timed out after {timeout}s"
            body = {"error": err_text}
        result = body if isinstance(body, dict) else {"result": body}
        if timed_out:
            result.setdefault("subprocess_timed_out", True)
        return rc, result

    def submit_job(self,
                   *args: str,
                   name: str,
                   profile: str | None,
                   tail: list[str] | None = None) -> tuple[str | None, dict]:
        """`submit`, then the job's id: from its output, else `job list`."""
        rc, body = self("submit",
                        *args,
                        profile=profile,
                        timeout=600,
                        tail=tail)
        if body.get("job_id"):
            return body["job_id"], body
        mine = [
            r for r in self.jobs(profile)
            if r.get("job_name") == name and r.get("status") not in (
                "COMPLETED", "FAILED", "CANCELLED")
        ]
        if rc == 0 and mine:
            latest = max(mine, key=lambda r: r.get("start_time") or "")
            return latest["job_id"], body
        return None, body

    def jobs(self, profile: str | None = None) -> list[dict[str, Any]]:
        """This run's job records, as `job list --no-refresh` has them."""
        _, listed = self("job",
                         "list",
                         "--no-refresh",
                         profile=profile,
                         timeout=120)
        rows = listed.get("result")
        return rows if isinstance(rows, list) else []


def age_s(start_time: str | None) -> float | None:
    """Seconds since an ISO-8601 `start_time`, or None if it cannot be read."""
    try:
        # Kubernetes writes UTC as `Z`, which fromisoformat reads only on
        # Python 3.11 and later.
        started = datetime.datetime.fromisoformat(
            str(start_time).replace("Z", "+00:00"))
    except ValueError:
        return None
    if started.tzinfo is None:
        started = started.replace(tzinfo=datetime.timezone.utc)
    now = datetime.datetime.now(datetime.timezone.utc)
    return max((now - started).total_seconds(), 0.0)


# ------------------------------------------------------------------ run


def _wait_timeout_outcome(
    *,
    timed_out_in: str | None,
    limit_s: float,
    admission_limit_s: float | None,
    has_split: bool,
    saw_split: bool,
    active_used: float = 0.0,
    admission_used: float = 0.0,
    elapsed_s: float = 0.0,
    no_split_progress: bool = False,
) -> str | None:
    """Decide whether a timed-out `job wait` chunk ends the wait.

    Returns `"admission_timed_out"`, `"timed_out"`, or `None` to poll again.
    """
    if timed_out_in == "wall_clock":
        return "timed_out"
    if admission_limit_s is None:
        return "timed_out" if elapsed_s > limit_s else None

    adm_remaining = admission_limit_s - admission_used
    active_remaining = limit_s - active_used
    stalled = has_split and no_split_progress
    min_chunk = WAIT_POLL_S + 1

    # Admission phase exhausted, or remaining tail is too short to poll again.
    if timed_out_in == "admission":
        if adm_remaining < min_chunk or stalled:
            return "admission_timed_out"
    elif has_split and timed_out_in is None and admission_limit_s > 0:
        if adm_remaining <= 0 or (stalled and adm_remaining < min_chunk):
            return "admission_timed_out"

    # Active phase exhausted, stalled without a phase label, or wall-clock
    # fallback when the backend never emits split timing fields.
    if active_remaining <= 0:
        return "timed_out"
    if timed_out_in == "run" and (active_remaining < min_chunk or stalled):
        return "timed_out"
    if timed_out_in is None and stalled:
        return "timed_out"
    if not saw_split and elapsed_s > limit_s:
        return "timed_out"

    # Unconditional wall-clock ceiling so under-reported split chunks cannot
    # spin unboundedly.
    if elapsed_s > limit_s + admission_limit_s:
        return ("admission_timed_out"
                if timed_out_in == "admission" else "timed_out")
    return None


class Sweep:
    """The servers, the queue of shapes, and what each shape returned."""

    def __init__(self,
                 args: argparse.Namespace,
                 plan: dict[str, Any],
                 compute: Callable[..., tuple[int, dict[str, Any]]],
                 profiles: dict[str, dict[str, Any]],
                 active_profile: str | None,
                 backend_capabilities: dict[str, dict[str, Any]] | None = None,
                 profile_hardware: dict[str, str | None] | None = None):
        self.args, self.plan, self.compute = args, plan, compute
        self.profiles, self.active_profile = profiles, active_profile
        self.backend_capabilities = backend_capabilities or {}
        self.profile_hardware = profile_hardware or {}
        self.backends = {
            name: (prof or {}).get("backend")
            for name, prof in profiles.items()
        }
        self.out = Path(args.out_dir)
        mirror_arg = getattr(args, "mirror_dir", None)
        self.mirror = Path(mirror_arg) if mirror_arg else None
        self.lock = threading.Lock()
        # Held from snapshot to write, so a later state is never overwritten
        # by an earlier one.
        self.status_lock = threading.Lock()
        self.stop = threading.Event()
        self.stop_requested = False
        self.first_ready = threading.Event()
        self.queue = list(plan["queue"])
        self.by_id = {s["id"]: s for s in plan["shapes"]}
        self.shapes: dict[str, dict[str, Any]] = {
            sid: {
                "state": "queued",
                "attempts": 0
            }
            for sid in self.queue
        }
        self.servers: list[dict[str, Any]] = []
        self.ignored: list[dict[str, str]] = []
        self.client_jobs: set[tuple[str, str | None]] = set()
        # Found in plan_servers, inside run's error handling.
        self.slots_path: Path | None = None
        self.image: str | None = args.server_image
        self._patch_inputs: list[str] = []
        self.patch_sha256: list[str] = []
        # The failure that decides the sweep's `failure_class`: the first
        # deterministic one, else the last.
        self.failure: dict[str, Any] | None = None
        # Each lost shape's finished cells, which its next client keeps.
        self.resume: dict[str, list[dict[str, Any]]] = {}
        self._injob_shapes: set[str] = set()

    def submit(self,
               *args: str,
               name: str,
               profile: str | None,
               tail: list[str] | None = None) -> tuple[str | None, dict]:
        return self.compute.submit_job(*args,
                                       name=name,
                                       profile=profile,
                                       tail=tail)

    # -------------------------------------------------- status

    def save_status(self) -> None:
        with self.status_lock:
            with self.lock:
                snapshot = {
                    "updated_at":
                    utc_now(),
                    "pid":
                    os.getpid(),
                    "slots":
                    str(self.slots_path) if self.slots_path else None,
                    "servers": [{
                        k: v
                        for k, v in s.items() if not k.startswith("_")
                    } for s in self.servers],
                    "ignored_leaders":
                    list(self.ignored),
                    "queue":
                    list(self.queue),
                    "shapes":
                    copy.deepcopy(self.shapes),
                    **({
                        "image": self.image
                    } if self.image else {}),
                    **({
                        "failure": dict(self.failure)
                    } if self.failure else {}),
                    **self.pinned(),
                }
            status_path = self.out / "sweep_status.json"
            write_json(status_path, snapshot)
            mirror_file(self.out, self.mirror, status_path)

    def pinned(self) -> dict[str, Any]:
        """--patch (with each file's sha256) and --hardware, as given."""
        out: dict[str, Any] = {}
        if self.args.patch:
            out["patches"] = list(self.args.patch)
            out["patch_sha256"] = list(self.patch_sha256)
        if self.args.hardware:
            out["hardware"] = self.args.hardware
        return out

    def patch_inputs(self) -> list[str]:
        """Each patch, the applier and the list naming them, as --input."""
        if not self.args.patch:
            return []
        missing = [p for p in self.args.patch if not Path(p).is_file()]
        if missing:
            raise ValueError(f"--patch {', '.join(missing)}: no such file")
        # Hashed once: what every server is sent is what the summary records.
        self.patch_sha256 = [
            hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in self.args.patch
        ]
        names = [Path(p).name for p in self.args.patch]
        # As compute reads --input: LOCAL[:REMOTE], REMOTE defaulting to
        # LOCAL's name.
        taken = {"vllm_patches.txt"}
        for spec in self.args.server_input:
            local, sep, remote = spec.partition(":")
            taken.add(remote if sep and remote else Path(local).name)
        twice = {n for n in names if names.count(n) > 1}
        clash = sorted(twice | (set(names) & taken))
        if clash:
            raise ValueError(f"--patch names {', '.join(clash)} twice, or as "
                             "a --server-input: rename one")
        listing = self.out / "vllm_patches.txt"
        # World-readable: compute's kubectl may run as another user, and it
        # reads every --input to build the server's ConfigMap.
        write_atomic(listing, "".join(n + "\n" for n in names), mode=0o644)
        inputs = [f"{p}:{n}" for p, n in zip(self.args.patch, names)]
        if "apply_vllm_patch.sh" not in taken - {"vllm_patches.txt"}:
            inputs.append(f"{APPLIER}:apply_vllm_patch.sh")
        return inputs + [f"{listing}:vllm_patches.txt"]

    def note(self, server: dict[str, Any], **fields: Any) -> None:
        with self.lock:
            server.update(fields)
        self.save_status()

    def next_shape(self, server: dict[str, Any]) -> str | None:
        """The next shape for `server`, or None when it should take no more."""
        budget = self.args.server_budget_s
        if budget and self.queue and not self.stop.is_set():
            self.count_from_start(server)
        with self.lock:
            if self.stop.is_set() or not self.queue:
                return None
            if budget and time.monotonic() - server.get("_since", 0) > budget:
                server["state"] = "budget spent"
                return None
            return self.queue.pop(0)

    def count_from_start(self, server: dict[str, Any]) -> None:
        """Count `server`'s budget from its job's start, as `job status` has it.

        That is the start of the job's current run (gke_job reports the Job's
        startTime, which Kubernetes resets when Kueue readmits a job it
        preempted), so a requeued server is not taken for one that has spent
        its budget. Unread, the count stays as it was.
        """
        rc, body = self.compute("job",
                                "status",
                                "--job-id",
                                server["job_id"],
                                profile=server["profile"],
                                timeout=300)
        age = age_s(body.get("start_time")) if rc == 0 else None
        if age is not None:
            with self.lock:
                server["_since"] = time.monotonic() - age

    def set_shape(self, sid: str, **fields: Any) -> None:
        with self.lock:
            self.shapes[sid].update(fields)
        self.save_status()

    def requeue(self, sid: str, why: str, lost: bool = False) -> bool:
        """Put a shape back for another try; False when it has had its tries.

        A try its server was lost in counts apart from the rest: up to
        max(1, --server-restarts) tries, so a lost shape still gets one retry
        onto another healthy server even when --server-restarts is 0.
        """
        with self.lock:
            if sid in self._injob_shapes:
                return False
            shape = self.shapes[sid]
            if lost:
                shape["lost"] = shape.get("lost", 0) + 1
            shape.setdefault("causes", []).append(why[:300])
            spent = (shape.get("lost", 0) > max(1, self.args.server_restarts)
                     if lost else shape["attempts"] -
                     shape.get("lost", 0) >= SHAPE_TRIES)
            if spent or self.stop.is_set():
                return False
            shape.update(state="queued", error=why)
            self.queue.insert(0, sid)
        self.save_status()
        return True

    def retry_or_fail(self, sid: str, why: str, lost: bool = False) -> None:
        if not self.requeue(sid, why, lost):
            self.set_shape(sid, state="failed", error=why)

    def keep_cells(self, sid: str, summary: dict[str, Any] | None) -> None:
        """Keep the cells a lost try of `sid` finished, for its next client."""
        if not isinstance(summary, dict):
            return
        with self.lock:
            kept = {c["cell"]: c for c in self.resume.get(sid, [])}
            for cell in summary.get("cells") or []:
                if (isinstance(cell, dict) and cell.get("status") == "ok"
                        and cell.get("cell")):
                    kept[cell["cell"]] = {
                        k: v
                        for k, v in cell.items() if k != "resumed"
                    }
            if not kept:
                return
            ordered = sorted(kept.values(),
                             key=lambda c: c.get("concurrency", 0))
            self.resume[sid] = ordered
            self.shapes[sid]["resumed_cells"] = [c["cell"] for c in ordered]
        # compute's kubectl may run as another user and reads every --input.
        resume_dir = self.out / "resume"
        resume_dir.mkdir(parents=True, exist_ok=True)
        write_atomic(resume_dir / f"{sid}.json",
                     json.dumps({"cells": ordered}, indent=2) + "\n",
                     mode=0o644)
        self.save_status()

    # -------------------------------------------------- servers

    def _supports_parallel(self, backend: str | None) -> bool:
        if isinstance(backend, str) and backend in self.backend_capabilities:
            caps = self.backend_capabilities[backend] or {}
            if "supports_parallel_sweep" in caps:
                return bool(caps["supports_parallel_sweep"])
        return backend in PARALLEL_BACKENDS

    def _parallel_backends(self) -> tuple[str, ...]:
        candidates = set(PARALLEL_BACKENDS) | set(
            self.backend_capabilities) | {
                b
                for b in self.backends.values() if b
            }
        return tuple(
            sorted(b for b in candidates if self._supports_parallel(b)))

    def _uses_injob_client(self, backend: str | None) -> bool:
        if isinstance(backend, str) and backend in self.backend_capabilities:
            return bool((self.backend_capabilities[backend]
                         or {}).get("injob_sweep_client"))
        return False

    def _injob_output_dirs(self, backend: str | None) -> list[str]:
        if isinstance(backend, str) and backend in self.backend_capabilities:
            return list((self.backend_capabilities[backend]
                         or {}).get("injob_output_dirs") or ())
        return []

    def kind_of(self, profile: str | None) -> str | None:
        if profile and profile in self.profile_hardware:
            return self.profile_hardware[profile]
        return tpu_slots.hardware_key(self.profiles.get(profile or "") or {})

    def leaders(self, want: int) -> list[dict[str, Any]]:
        """The usable `--leader`s: this run's serving jobs, of one kind."""
        records = {r.get("job_id"): r for r in self.compute.jobs()}
        default = self.args.leader_profile or self.active_profile
        found: list[dict[str, Any]] = []
        for spec in self.args.leader:
            job_id, _, profile = spec.partition("@")
            profile = profile or default
            record = records.get(job_id)
            why = None
            if record is None:
                why = "not a job of this run"
            elif self._uses_injob_client(self.backends.get(profile or "")):
                why = (f"backend {self.backends.get(profile or '')!r} runs "
                       "clients in-job and cannot colocate beside a leader")
            elif not record.get("serve"):
                why = ("submitted without --serve, so it has no Service a "
                       "client can reach")
            elif record.get("status") in ("COMPLETED", "FAILED", "CANCELLED"):
                why = f"no longer running ({record.get('status')})"
            elif (self.args.hardware
                  and self.kind_of(profile) != self.args.hardware):
                why = (f"another kind of TPU ({self.kind_of(profile)}) than "
                       f"--hardware {self.args.hardware}")
            elif found and self.kind_of(profile) != found[0]["_kind"]:
                why = (f"another kind of TPU ({self.kind_of(profile)}) than "
                       f"{found[0]['job_id']} ({found[0]['_kind']})")
            elif len(found) >= want:
                why = "more leaders than shapes"
            if why:
                self.ignored.append({"job_id": job_id, "why": why})
                self.log(f"leader {job_id}: not used: {why}")
                continue
            # Its own age, from its record; the flag only when it has none.
            age = age_s(record.get("start_time"))
            found.append({
                "label":
                "leader" if not found else f"leader{len(found) + 1}",
                "job_id":
                job_id,
                "profile":
                profile,
                "owned":
                False,
                "state":
                "serving",
                "_kind":
                self.kind_of(profile),
                "_since":
                time.monotonic() -
                (self.args.leader_age_s if age is None else age),
            })
        return found

    def plan_servers(self) -> None:
        """The leaders, then a follower per slot, up to one server per shape."""
        # Fail fast before creating parallel.json or claiming slots if no
        # profile supports parallel sweeps.
        parallel = self._parallel_backends()
        found = sorted({b for b in self.backends.values() if b})
        if found and not set(found) & set(parallel):
            supported = ", ".join(parallel) or "a parallel-sweep backend"
            raise ValueError(
                f"no compute profile of this session is on "
                f"{supported} (found: {', '.join(found)}): "
                "servers run side by side only there. "
                "Measure the sweep on one server instead: run "
                "serving_benchmark.py once with every shape in its "
                "--isl-osl, beside the server or through a port forward; "
                "it runs them one after another.")
        if not self.args.no_slots:
            self.slots_path = tpu_slots.state_path(self.args.run_id,
                                                   self.args.slots)
            if not self.slots_path.exists():
                # The session's slots, set once from its profiles. A sweep
                # books pool slots, so no TPU VM is inspected.
                tpu_slots.open_slots(
                    self.slots_path,
                    self.profiles,
                    backend_capabilities=self.backend_capabilities or None,
                    profile_hardware=self.profile_hardware or None)
        want = min(len(self.queue), self.args.max_servers)
        self.servers.extend(self.leaders(want))
        # One kind of TPU for every server: the first leader's, else that of
        # the first slot, taken where most slots of its kind are free. A
        # leader whose kind is unknown keeps the followers on its profile.
        kind = (self.servers[0]["_kind"]
                if self.servers else self.args.hardware)
        same_profile = (self.servers[0]["profile"]
                        if self.servers and not kind else None)
        for i in range(len(self.servers), want):
            label = f"s{i + 1}"
            holder = f"serving-sweep:{self.args.name}:{label}"
            profile, resource = same_profile or self.active_profile, None
            got_kind = kind or self.kind_of(profile)
            if self.slots_path is not None:
                wait_s = 0.0 if self.servers else self.args.slot_wait_s
                try:
                    got = self.claim(holder, kind, same_profile, wait_s=wait_s)
                except (tpu_slots.Refused, tpu_slots.NeedsInput) as exc:
                    if not self.servers:
                        raise
                    self.log(f"{label}: no slot ({exc}); "
                             f"running on {len(self.servers)} server(s)")
                    break
                profile, resource = got["profile"], got["resource"]
                got_kind = got.get("hardware")
            if kind is None and same_profile is None:
                kind = got_kind
                same_profile = None if kind else profile
            self.servers.append({
                "label": label,
                "job_id": None,
                "profile": profile,
                "resource": resource,
                "holder": holder,
                "owned": True,
                "state": "waiting",
                "_kind": got_kind,
            })
        # Every follower runs one image: the caller's, else the kind's.
        hardware = tpu_slots.Hardware.parse(kind)
        if not self.image and hardware:
            self.image = hardware.image
        for server in self.servers:
            server["hardware"] = with_image(server["_kind"], self.image)
            backend = self.backends.get(server["profile"] or "")
            if not self._supports_parallel(backend):
                raise ValueError(
                    f"server {server['label']} is on profile "
                    f"{server['profile']!r}, backend {backend!r}: this backend "
                    "does not support parallel serving sweeps. "
                    "Measure the sweep on one server instead: run "
                    "serving_benchmark.py once with every shape in its "
                    "--isl-osl, beside the server or through a port forward; "
                    "it runs them one after another.")
        if self.servers and not self.servers[0]["owned"]:
            self.first_ready.set()
        injob = [
            s for s in self.servers
            if self._uses_injob_client(self.backends.get(s["profile"] or ""))
        ]
        if injob:
            for s in injob:
                s["_assigned_shapes"] = []
            remaining: list[str] = []
            n_servers = len(self.servers)
            for idx, sid in enumerate(self.queue):
                slot = idx % n_servers
                if slot < len(injob):
                    injob[slot]["_assigned_shapes"].append(sid)
                else:
                    remaining.append(sid)
            self.queue[:] = remaining

    def claim(self,
              holder: str,
              kind: str | None,
              same_profile: str | None,
              wait_s: float = 0.0) -> dict[str, Any]:
        """A slot of `kind`, else on `same_profile`, else where most are free."""
        backends = self._parallel_backends()
        role = self.args.role

        def take(**kw: Any) -> dict[str, Any]:
            kw.update(run_id=self.args.run_id, backends=backends, role=role)
            if wait_s <= 0:
                return tpu_slots.claim(self.slots_path, holder, **kw)
            return tpu_slots.claim_waiting(self.slots_path,
                                           holder,
                                           wait_s,
                                           stop_event=self.stop,
                                           **kw)

        if kind:
            return take(hardware=kind)
        if same_profile:
            return take(profile=same_profile)
        try:
            return take(most_available=True)
        except tpu_slots.Refused as exc:
            if exc.reason != tpu_slots.NO_FIT and (role is not None
                                                   or wait_s > 0):
                raise
            # No slot names its kind (or, with default flags, all keyed slots
            # are busy): take any free slot, and keep followers on its profile.
            return take()

    def wait(
        self,
        job_id: str,
        until: str,
        profile: str | None,
        limit_s: float,
        fail_on: str | None = None,
        default_fail: bool = True,
        alive: Callable[[], bool] | None = None,
        admission_limit_s: float | None = None,
        on_admission_wait: Callable[[float], None] | None = None
    ) -> tuple[int, dict]:
        """`job wait` in short calls until it settles, `limit_s` or a stop.

        With `alive`, it is asked between calls; once it says no, the wait
        ends with SERVER_GONE. A client pinned beside a server whose node was
        reclaimed can never be scheduled, so its own wait would run to
        `limit_s` (hours) while nothing is measured. With `admission_limit_s`,
        cluster admission wait reported by `compute job wait --admission-timeout`
        is tracked separately from `limit_s` so shared-queue stalls do not burn
        the startup timeout.
        """
        started = time.monotonic()
        admission_used = 0.0
        active_used = 0.0
        saw_split = False
        # A job the cluster took back (queued again after it ran) reloads from
        # scratch: its start window begins again.
        was_active = False
        restarts = 0
        while True:
            chunk_start = time.monotonic()
            if admission_limit_s is not None:
                active_chunk = max(
                    1, int(min(WAIT_CHUNK_S, max(1.0, limit_s - active_used))))
                adm_chunk = max(
                    0,
                    int(
                        min(WAIT_CHUNK_S,
                            max(0.0, admission_limit_s - admission_used))))
                tail = [
                    "--until", until, "--timeout",
                    str(active_chunk), "--admission-timeout",
                    str(adm_chunk)
                ]
                # `job wait` tracks admission and active spells separately and
                # resets them on preemption, so one call can span both phases.
                wait_timeout = active_chunk + adm_chunk + 120
            else:
                tail = ["--until", until, "--timeout", str(WAIT_CHUNK_S)]
                wait_timeout = WAIT_CHUNK_S + 120
            if fail_on:
                tail += ["--fail-on-log", fail_on]
            if not default_fail:
                tail += ["--no-default-fail-patterns"]
            rc, body = self.compute("job",
                                    "wait",
                                    "--job-id",
                                    job_id,
                                    profile=profile,
                                    timeout=wait_timeout,
                                    tail=tail)
            if rc == -1 and body.get("subprocess_timed_out"):
                rc = Wait.TIMED_OUT
            has_split = (body.get("admission_wait_sec") is not None
                         or body.get("active_sec") is not None)
            adm_sec = 0.0
            act_sec = 0.0
            if admission_limit_s is not None:
                if has_split:
                    saw_split = True
                    adm_sec = float(body.get("admission_wait_sec") or 0.0)
                    act_sec = float(body.get("active_sec") or 0.0)
                    admission_used += adm_sec
                    active_used += act_sec
                    if adm_sec > 0 and on_admission_wait is not None:
                        on_admission_wait(adm_sec)
                else:
                    active_used += max(0.0, time.monotonic() - chunk_start)
            in_adm = (body.get("timed_out_in") == "admission"
                      or (adm_sec > 0 and act_sec == 0))
            again = adm_sec > 0 and (was_active or (act_sec > 0 and in_adm))
            was_active = ((act_sec > 0 and not in_adm)
                          or (was_active and not adm_sec))
            if again and restarts < CLUSTER_RESTARTS:
                restarts += 1
                started += active_used
                active_used = 0.0
            if restarts:
                body = {**body, "cluster_restarts": restarts}
            if rc != Wait.TIMED_OUT:
                return rc, body
            if self.stop.is_set():
                return Wait.TIMED_OUT, body
            decision = _wait_timeout_outcome(
                timed_out_in=body.get("timed_out_in"),
                limit_s=limit_s,
                admission_limit_s=admission_limit_s,
                active_used=active_used,
                admission_used=admission_used,
                elapsed_s=time.monotonic() - started,
                has_split=has_split,
                saw_split=saw_split,
                no_split_progress=(has_split and adm_sec <= 0
                                   and act_sec <= 0),
            )
            if decision == "admission_timed_out":
                return Wait.TIMED_OUT, {
                    **body,
                    "outcome": "admission_timed_out",
                }
            if decision == "timed_out":
                return Wait.TIMED_OUT, body
            if alive is not None and not alive():
                return Wait.SERVER_GONE, {"outcome": "server_gone"}

    def _wait_first_ready(self, server: dict[str, Any]) -> bool:
        """Block followers until the first server is ready (or stop is set)."""
        if not self.first_ready.is_set() and server is not self.servers[0]:
            self.note(server, state="waiting for the first server")
            while not self.first_ready.wait(10):
                if self.stop.is_set():
                    return False
        return not self.stop.is_set()

    def _wait_server_ready(self, server: dict[str, Any],
                           job_id: str) -> tuple[bool, str]:
        """Wait for a server job to pass running, patch-apply, and ready."""
        stages = [("running", SERVER_FAILED if self.args.patch else None)]
        if self.args.patch:
            # A recipe that skips serve_vllm.sh would serve the bare image.
            stages.append((f"log:{PATCHES_APPLIED}", SERVER_FAILED))
        stages.append((f"log:{SERVER_READY}", SERVER_FAILED))

        def record_admission(seconds: float) -> None:
            total = round(
                float(server.get("admission_wait_s") or 0.0) + seconds, 1)
            self.note(server, admission_wait_s=total)

        for until, fail_on in stages:
            rc, body = self.wait(job_id,
                                 until,
                                 server["profile"],
                                 self.args.start_timeout,
                                 fail_on,
                                 admission_limit_s=self.args.admission_timeout,
                                 on_admission_wait=record_admission)
            if rc != Wait.REACHED:
                why = body.get("line") or body.get("outcome") or body.get(
                    "error") or f"job wait exit {rc}"
                if PATCH_FAILED.search(str(why)):
                    # Every server gets the same patches: none would serve.
                    self.stop.set()
                err = f"did not reach {until}: {why}"
                if rc == Wait.TIMED_OUT and body.get("cluster_restarts"):
                    err += (f" after the cluster restarted the job"
                            f" {body['cluster_restarts']}x")
                self.note(server, state="failed", error=err)
                return False, err
        self.note(server, state="serving", served=True)
        return True, ""

    def _launch_server_job(
            self,
            server: dict[str, Any],
            name: str,
            submit: list[str],
            *,
            include_interpreter: bool = True) -> tuple[str | None, str]:
        """Append common server flags, submit the job, and record its slot."""
        args = self.args
        if include_interpreter and args.interpreter:
            submit = [*submit, "--interpreter", args.interpreter]
        if self.image:
            submit = [*submit, "--image", self.image]
        submit = [*submit, *args.server_submit_arg]
        self.note(server, state="submitting", name=name)
        job_id, body = self.submit(*submit,
                                   name=name,
                                   profile=server["profile"])
        if not job_id:
            why = f"submit failed: {body.get('error') or body}"
            self.note(server, state="failed", error=why)
            return None, why
        with self.lock:
            server["_since"] = time.monotonic()
        self.note(server, job_id=job_id, state="starting")
        if self.slots_path is not None and server.get("resource"):
            with contextlib.suppress(tpu_slots.Refused):
                tpu_slots.set_job(self.slots_path, server["resource"],
                                  server["holder"], job_id)
        return job_id, ""

    def save_log(self, server: dict[str, Any], why: str = "") -> str:
        """Fetch `server`'s log and cancel its job once; returns the log text."""
        job_id = server.get("job_id")
        if not job_id:
            return ""
        with self.lock:
            if server.get("_retired") == job_id:
                return server.get("_log", "")
            server["_retired"] = job_id
        profile = server["profile"]
        rc, body = self.compute("job",
                                "logs",
                                "--job-id",
                                job_id,
                                profile=profile,
                                timeout=300)
        text = body.get("logs") or "" if rc == 0 else ""
        self.compute("job",
                     "cancel",
                     "--job-id",
                     job_id,
                     profile=profile,
                     timeout=300)
        if not text.strip():
            text = (f"[serving_sweep] `job logs` returned nothing for "
                    f"{job_id}; its last state: "
                    f"{why or server.get('error') or server.get('state')}\n")
        servers_dir = self.out / "servers"
        servers_dir.mkdir(parents=True, exist_ok=True)
        tries = sum(1 for s in server.get("starts", []) if s.get("job_id"))
        latest = servers_dir / f"{server['label']}.log"
        if tries > 1:
            before = servers_dir / f"{server['label']}.try{tries - 1}.log"
            if latest.exists() and not before.exists():
                write_atomic(before, latest.read_text(encoding="utf-8"))
            write_atomic(servers_dir / f"{server['label']}.try{tries}.log",
                         text)
        write_atomic(latest, text)
        with self.lock:
            server["_log"] = text
        return text

    def retire(self, server: dict[str, Any],
               why: str) -> oom_signatures.Failure:
        """Cancel `server`'s job, save its log, and classify why it ended."""
        log = self.save_log(server, why) if server.get("job_id") else ""
        text = f"{why}\n{log}" if log else why
        failure = oom_signatures.classify(text)
        with self.lock:
            if server.get("starts"):
                server["starts"][-1].update(outcome="failed",
                                            error=why[:300],
                                            failure_kind=failure.kind,
                                            failure_class=failure.arm_class)
        self.note(server, state="failed", error=why)
        return failure

    def take_restart(self, server: dict[str, Any]) -> bool:
        """Count one more replacement job for `server`, if it has one left."""
        with self.lock:
            if (not server.get("owned") or self.stop.is_set()
                    or server.get("restarts", 0) >= self.args.server_restarts):
                return False
            server["restarts"] = server.get("restarts", 0) + 1
        self.log(f"{server['label']}: restart {server['restarts']} of "
                 f"{self.args.server_restarts}")
        return True

    def record_failure(self, server: dict[str, Any],
                       fields: dict[str, Any]) -> None:
        with self.lock:
            if (self.failure and self.failure["failure_class"]
                    == oom_signatures.DETERMINISTIC):
                return
            self.failure = {**fields, "server": server["label"]}
        self.save_status()

    def fail_server(self,
                    server: dict[str, Any],
                    failure: oom_signatures.Failure,
                    why: str,
                    state: str = "failed") -> None:
        """Fail `server` for good, and record the sweep's failure_class."""
        fields = {
            "failure_kind": failure.kind,
            "failure_class": failure.arm_class,
            "failure_reason": failure.evidence or why[:300],
        }
        self.note(server, state=state, error=why, **fields)
        self.record_failure(server, fields)
        if (failure.arm_class == oom_signatures.DETERMINISTIC and not any(
                s.get("served") or not s.get("owned") for s in self.servers)):
            self.stop.set()

    def start_server(self, server: dict[str, Any]) -> bool:
        """Submit a follower from the recipe and wait until it serves.

        A failed start is classified via oom_signatures.py: transient infra
        failures replace the server on its slot up to --server-restarts;
        deterministic failures (e.g. HBM/VMEM OOM, bad flags) fail cleanly
        without retrying.
        """
        args = self.args
        if not self._wait_first_ready(server):
            return False
        while not self.stop.is_set():
            tries = len(server.get("starts", []))
            name = f"{args.name}-{server['label']}" + (f"-r{tries}"
                                                       if tries else "")
            # --serve for the Service its clients reach it by; it is cancelled
            # here, or by `cleanup` from the status file.
            submit = ["--recipe", args.recipe, "--name", name, "--serve"]
            for spec in args.server_input + self._patch_inputs:
                submit += ["--input", spec]
            job_id, why = self._launch_server_job(server, name, submit)
            if not job_id:
                with self.lock:
                    server["job_id"] = None
                    server.setdefault("starts", []).append({
                        "job_id":
                        None,
                        "recipe":
                        Path(args.recipe).name,
                    })
                ok = False
            else:
                with self.lock:
                    server.setdefault("starts", []).append({
                        "job_id":
                        job_id,
                        "recipe":
                        Path(args.recipe).name,
                    })
                ok, why = self._wait_server_ready(server, job_id)
            if ok:
                return True
            failure = self.retire(server, why)
            if (failure.kind == oom_signatures.TRANSIENT_INFRA
                    and self.take_restart(server)):
                continue
            self.fail_server(server, failure, why)
            return False
        return False

    def recover(self, server: dict[str, Any], sid: str) -> bool:
        """`server` stopped answering during `sid`; True once replaced."""
        why = f"stopped answering during {sid}"
        if not server.get("owned"):
            self.note(server, state="lost", error=why)
            return False
        with self.lock:
            server.setdefault("lost", []).append({"during": sid})
        self.note(server, state="lost", error=why)
        failure = self.retire(server, why)
        infra = failure.kind in (oom_signatures.TRANSIENT_INFRA,
                                 oom_signatures.UNKNOWN)
        if infra and self.take_restart(server):
            return self.start_server(server)
        self.fail_server(server, failure, why, "lost" if infra else "failed")
        return False

    def server_running(self, server: dict[str, Any]) -> bool:
        rc, body = self.compute("job",
                                "status",
                                "--job-id",
                                server["job_id"],
                                profile=server["profile"],
                                timeout=300)
        return rc == 0 and body.get("status") == "RUNNING"

    def stop_server(self, server: dict[str, Any]) -> None:
        """Cancel a server started here and free its slot, once; keep its log."""
        with self.lock:
            if not server.get("owned") or server.get("released"):
                return
            if (self.args.keep_servers and server.get("served")
                    and server.get("state") not in ("failed", "lost")
                    and not self.stop_requested):
                server["kept"] = True
                return
            server["released"] = True
        if server.get("job_id"):
            self.save_log(server)
        if self.slots_path is not None and server.get("resource"):
            tpu_slots.release(self.slots_path, server["resource"],
                              server["holder"])
        self.note(server,
                  state=("stopped" if server.get("state") == "serving" else
                         server.get("state")))

    # -------------------------------------------------- shapes

    def _shape_argv(self, shape: dict[str, Any], base_url: str,
                    output_dir: str) -> list[str]:
        """The caller's client flags, scoped to one shape and target URL."""
        argv = without_flags(self.plan["client_args"], PER_SHAPE) + [
            "--base-url",
            base_url,
            "--isl-osl",
            f"{shape['isl']}:{shape['osl']}",
            "--seed",
            str(shape["seed"]),
            "--output-dir",
            output_dir,
        ]
        only_cells = shape_only_cells(self.plan, shape)
        if only_cells:
            argv += ["--only-cells", only_cells]
        return argv

    def client_argv(self, server: dict[str, Any],
                    shape: dict[str, Any]) -> list[str]:
        """The caller's client flags, for this shape and this server."""
        return self._shape_argv(shape,
                                f"http://{server['job_id']}:{self.args.port}",
                                CLIENT_DIR)

    def run_shape(self, server: dict[str, Any], sid: str) -> bool:
        """One shape's client beside `server`. False when the server is gone."""
        shape = self.by_id[sid]
        shard = self.out / "shards" / sid
        # An earlier try's files must not pass for this one's.
        shutil.rmtree(shard, ignore_errors=True)
        name = f"{self.args.name}-{shape['isl']}x{shape['osl']}"
        with self.lock:
            self.shapes[sid]["attempts"] += 1
        self.set_shape(sid, state="running", server=server["label"])
        submit = [
            "--recipe",
            str(CLIENT_RECIPE), "--name", name, "--colocate-with",
            server["job_id"], "--colocate-requests",
            self.args.colocate_requests
        ]
        for path in CLIENT_INPUTS:
            submit += ["--input", f"{path}:{path.name}"]
        argv = self.client_argv(server, shape)
        resume_file = self.out / "resume" / f"{sid}.json"
        with self.lock:
            has_resume = bool(self.resume.get(sid))
        if has_resume and resume_file.is_file():
            submit += ["--input", f"{resume_file}:{RESUME_INPUT}"]
            argv += ["--resume-cells", RESUME_INPUT]
        for f in CLIENT_OUTPUTS:
            submit += ["--output", f"{CLIENT_DIR}/{f}"]
        job_id, body = self.submit(*submit,
                                   name=name,
                                   profile=server["profile"],
                                   tail=["--"] + argv)
        if not job_id:
            self.retry_or_fail(
                sid, "client submit failed: "
                f"{body.get('error') or body}")
            return self.server_running(server)
        key = (job_id, server["profile"])
        with self.lock:
            self.client_jobs.add(key)
        self.set_shape(sid, job_id=job_id)
        # The client's log is its own: a server failure line quoted there
        # must not end the wait while the client still runs.
        rc, body = self.wait(job_id,
                             "done",
                             server["profile"],
                             self.args.shape_timeout,
                             default_fail=False,
                             alive=lambda: self.server_running(server))
        if rc == Wait.SERVER_GONE:
            self.set_shape(sid,
                           note="its server stopped running while the "
                           "client waited; the client was cancelled")
        if rc not in (Wait.REACHED, Wait.JOB_ENDED):
            # Still running, or its state unknown: it must not load the
            # server beside the next shape's client.
            self.compute("job",
                         "cancel",
                         "--job-id",
                         job_id,
                         profile=server["profile"],
                         timeout=300)
        self.compute("job",
                     "artifacts",
                     "--job-id",
                     job_id,
                     "--out-dir",
                     str(shard),
                     profile=server["profile"],
                     timeout=900)
        lrc, logs = self.compute("job",
                                 "logs",
                                 "--job-id",
                                 job_id,
                                 profile=server["profile"],
                                 timeout=300)
        if lrc == 0 and logs.get("logs"):
            shard.mkdir(parents=True, exist_ok=True)
            write_atomic(shard / "client.log", logs["logs"])
        with self.lock:
            self.client_jobs.discard(key)
        return self.settle(server, sid, shard, rc, body)

    def settle(self, server: dict[str, Any], sid: str, shard: Path, rc: int,
               body: dict[str, Any]) -> bool:
        """Record how a shape's client ended. False when its server is gone.

        A shape whose server stopped serving goes back for another server;
        one whose client could not start fails, since it would again.
        """
        summary_path = shard / CLIENT_DIR / "summary.json"
        client = shard / CLIENT_DIR / "client.json"
        code_path = shard / CLIENT_DIR / "exit_code"
        code = (int(code_path.read_text(encoding="utf-8").strip() or -1)
                if code_path.is_file() else None)
        if summary_path.is_file():
            mirror_file(self.out, self.mirror, summary_path)
            mirror_file(self.out, self.mirror,
                        shard / CLIENT_DIR / "summary.md")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("error"):
                # It gave up on a server that stopped answering /health.
                self.keep_cells(sid, summary)
                self.retry_or_fail(sid,
                                   f"server lost: {summary['error']}",
                                   lost=True)
                return False
            if summary.get("status") == "partial":
                # The client's job ended mid-sweep (its node was lost, or it
                # timed out): the cells it finished came back, not the shape.
                why = "the client ended before its last cell"
                self.keep_cells(sid, summary)
                if not self.server_running(server):
                    self.retry_or_fail(sid, f"server lost: {why}", lost=True)
                    return False
                self.retry_or_fail(sid, why)
                return True
            self.set_shape(sid,
                           state="done",
                           status=summary.get("status"),
                           summary=str(summary_path))
            return True
        why = ("timed out" if rc == Wait.TIMED_OUT else body.get("line")
               or body.get("outcome") or f"job wait exit {rc}")
        if client.is_file():
            why = client.read_text(encoding="utf-8").strip()[-400:] or why
        if not self.server_running(server) or HEALTH_TIMEOUT.search(why):
            self.retry_or_fail(sid, f"server lost: {why}", lost=True)
            return False
        if code == serving_benchmark.EXIT_SETUP:
            why = f"the client could not start: {why}"
        self.set_shape(sid,
                       state="failed",
                       error=f"no summary.json came back: {why}")
        return True

    def serve_injob(self, server: dict[str, Any]) -> None:
        """Run a server and its assigned shapes inside a single job."""
        args = self.args
        assigned: list[str] = list(server.get("_assigned_shapes") or [])
        if not assigned:
            return
        if not self._wait_first_ready(server):
            for sid in assigned:
                self.set_shape(sid,
                               state="not_run",
                               error="stopped before server started")
            return

        name = f"{args.name}-{server['label']}"
        recipe_suffix = ".py" if Path(args.recipe).suffix == ".py" else ".sh"
        recipe_remote = f"_server_recipe{recipe_suffix}"
        plan_file = self.out / "servers" / f"{server['label']}_injob_plan.json"
        write_json(
            plan_file, {
                "port":
                args.port,
                "keep_server":
                bool(args.keep_servers),
                "output_dirs":
                self._injob_output_dirs(
                    self.backends.get(server["profile"] or "")),
                "recipe":
                recipe_remote,
                "interpreter":
                args.interpreter or "",
                "shapes": [{
                    "id":
                    sid,
                    "argv":
                    self._shape_argv(
                        self.by_id[sid],
                        f"http://127.0.0.1:{args.port}",
                        f"shards/{sid}/{CLIENT_DIR}",
                    ),
                } for sid in assigned],
            })
        seen_inputs: set[str] = set()
        submit = ["--recipe", str(INJOB_RECIPE), "--name", name]
        if args.keep_servers:
            submit.append("--serve")
        for spec in [
                f"{args.recipe}:{recipe_remote}",
                f"{plan_file}:sweep_injob_plan.json",
                *args.server_input,
                *self._patch_inputs,
                *(f"{p}:{p.name}" for p in CLIENT_INPUTS),
        ]:
            remote = spec.split(":", 1)[1] if ":" in spec else Path(spec).name
            if remote not in seen_inputs:
                seen_inputs.add(remote)
                submit += ["--input", spec]
        for sid in assigned:
            for f in CLIENT_OUTPUTS:
                submit += ["--output", f"shards/{sid}/{CLIENT_DIR}/{f}"]
            # Each replicate's raw result and log (serving_benchmark.py's
            # <output-dir>/raw), declared as a directory: a job's undeclared
            # files do not come back.
            submit += ["--output", f"shards/{sid}/{CLIENT_DIR}/raw"]

        job_id, why = self._launch_server_job(server,
                                              name,
                                              submit,
                                              include_interpreter=False)
        if not job_id:
            failure = self.retire(server, why)
            self.fail_server(server, failure, why)
            for sid in assigned:
                self.set_shape(sid,
                               state="failed",
                               server=server["label"],
                               error=why)
            return
        for sid in assigned:
            with self.lock:
                # In-job shapes are not requeued onto self.queue on failure.
                self._injob_shapes.add(sid)
                self.shapes[sid]["attempts"] = 1
            self.set_shape(sid,
                           state="running",
                           server=server["label"],
                           job_id=job_id)

        ok, err = self._wait_server_ready(server, job_id)
        if not ok:
            failure = self.retire(server, err)
            self.fail_server(server, failure, err)
            for sid in assigned:
                self.set_shape(sid, state="failed", error=f"server {err}")
            return
        self.first_ready.set()

        until = f"log:{INJOB_SHAPES_DONE}" if args.keep_servers else "done"
        rc, body = self.wait(job_id,
                             until,
                             server["profile"],
                             args.shape_timeout * max(1, len(assigned)),
                             default_fail=False)
        if rc != Wait.REACHED:
            self.note(server,
                      state="lost",
                      error=body.get("outcome") or f"job wait exit {rc}")
        server_out = self.out / "servers" / server["label"] / "artifacts"
        server_out.mkdir(parents=True, exist_ok=True)
        self.compute("job",
                     "artifacts",
                     "--job-id",
                     job_id,
                     "--out-dir",
                     str(server_out),
                     profile=server["profile"],
                     timeout=900)
        for sid in assigned:
            src_shard = server_out / "shards" / sid
            shard = self.out / "shards" / sid
            if src_shard.is_dir():
                shutil.copytree(src_shard, shard, dirs_exist_ok=True)
            if (shard / CLIENT_DIR / "summary.json").is_file():
                self.settle(server, sid, shard, rc, body)
            else:
                client = shard / CLIENT_DIR / "client.json"
                why = ("timed out"
                       if rc == Wait.TIMED_OUT else body.get("line")
                       or body.get("outcome") or f"job wait exit {rc}")
                if client.is_file():
                    why = client.read_text(
                        encoding="utf-8").strip()[-400:] or why
                self.set_shape(sid,
                               state="failed",
                               error=f"no summary.json came back: {why}")

    def serve(self, server: dict[str, Any]) -> None:
        """A server's thread: start it if it is ours, then take shapes."""
        sid = None
        try:
            if self._uses_injob_client(
                    self.backends.get(server["profile"] or "")):
                self.serve_injob(server)
                return
            if server.get("owned"):
                ok = self.start_server(server)
                if ok:
                    self.first_ready.set()
                if not ok:
                    return
            while (sid := self.next_shape(server)) is not None:
                if not self.run_shape(server, sid):
                    if not self.recover(server, sid):
                        return
        except Exception as exc:  # noqa: BLE001 - recorded, then cleaned up
            why = f"{type(exc).__name__}: {exc}"
            # The shape(s) in hand are failed, not left looking like they run.
            if sid is not None and self.shapes[sid]["state"] == "running":
                self.set_shape(sid, state="failed", error=why)
            for asid in server.get("_assigned_shapes") or ():
                if self.shapes[asid]["state"] in ("queued", "running"):
                    self.set_shape(asid, state="failed", error=why)
            self.note(server, state="failed", error=why)
        finally:
            # However the first server ended, the others wait no longer.
            if self.servers and server is self.servers[0]:
                self.first_ready.set()
            self.stop_server(server)

    def log(self, text: str) -> None:
        print(f"[{utc_now()}] {text}", file=sys.stderr, flush=True)

    def run(self) -> dict[str, Any]:
        used = [
            f for f in ("sweep_status.json", "sweep_result.json")
            if (self.out / f).exists()
        ]
        if used:
            raise ValueError(f"{self.out} holds an earlier run's {used[0]}: "
                             "give each run a new --out-dir")
        self.out.mkdir(parents=True, exist_ok=True)
        plan_path = self.out / "sweep_plan.json"
        write_json(plan_path, self.plan)
        mirror_file(self.out, self.mirror, plan_path)
        try:
            self._patch_inputs = self.patch_inputs()
            self.plan_servers()
        except BaseException:
            for server in self.servers:
                self.stop_server(server)
            raise
        self.save_status()
        threads = [
            threading.Thread(target=self.serve, args=(s, ), daemon=True)
            for s in self.servers
        ]
        for t in threads:
            t.start()
        try:
            while any(t.is_alive() for t in threads):
                for t in threads:
                    t.join(1)
        finally:
            self.stop.set()
            with self.lock:
                left = list(self.client_jobs)
            for job_id, profile in left:
                self.compute("job",
                             "cancel",
                             "--job-id",
                             job_id,
                             profile=profile,
                             timeout=300)
            # Every compute call has a timeout, so the threads end; waiting
            # for them is what lets their own cleanup run.
            for t in threads:
                t.join()
            for server in self.servers:
                self.stop_server(server)
            with self.lock:
                failure = self.failure or {}
                for sid in self.queue:
                    why = ("no server was left to run it"
                           if not self.stop_requested else
                           "the sweep was stopped")
                    extra = {}
                    if failure and not self.stop_requested:
                        extra["failure_class"] = failure.get("failure_class")
                    self.shapes[sid].update(state="not_run",
                                            error=why,
                                            **extra)
                self.queue.clear()
            self.save_status()
        merged = merge(self.plan,
                       self.out,
                       self.shapes,
                       self.servers,
                       self.pinned(),
                       image=self.image,
                       failure=self.failure)
        mirror_file(self.out, self.mirror,
                    self.out / CLIENT_DIR / "summary.json")
        mirror_file(self.out, self.mirror,
                    self.out / CLIENT_DIR / "summary.md")
        return merged

    def exit_code(self, merged: dict[str, Any]) -> int:
        """0 ok, 1 a shape failed or was not run, 2 no server ever served."""
        if merged["status"] == "ok":
            return EXIT_OK
        served = any(not s["owned"] or s.get("served") for s in self.servers)
        return EXIT_FAILED if served else EXIT_SETUP


# ------------------------------------------------------------------ merge


def _resumed(out: Path, sid: str) -> dict[str, dict[str, Any]]:
    """The cells a lost try of `sid` finished, by name, as the sweep kept."""
    try:
        kept = json.loads(
            (out / "resume" / f"{sid}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {
        c["cell"]: c
        for c in kept.get("cells") or []
        if isinstance(c, dict) and c.get("cell")
    }


def merge(plan: dict[str, Any],
          out: Path,
          shapes: dict[str, dict[str, Any]] | None = None,
          servers: list[dict[str, Any]] | None = None,
          pinned: dict[str, Any] | None = None,
          image: str | None = None,
          failure: dict[str, Any] | None = None) -> dict[str, Any]:
    """The shapes' summaries as one serving_benchmark.py summary.json.

    Each shape is judged as the client judges it, by `shape_ok`; the sweep is
    ok when every shape is, no client lost its server, and every shape ran
    with the same settings, on the same model, on one kind of TPU.
    """
    shapes = shapes if shapes is not None else {}
    servers = servers or []
    by_label = {s["label"]: s for s in servers}
    cells: list[dict[str, Any]] = []
    shards, errors, warnings = [], [], []
    base: dict[str, Any] | None = None
    base_sid = None
    shard_env: dict[str, Any] = {}
    for shape in sorted(plan["shapes"], key=lambda s: s["index"]):
        sid = shape["id"]
        got = shapes.get(sid, {})
        path = out / "shards" / sid / CLIENT_DIR / "summary.json"
        summary = (json.loads(path.read_text(encoding="utf-8"))
                   if path.is_file() and got.get("state") == "done" else None)
        if summary is not None:
            # The client was sent every concurrency and reports each one,
            # the ones its own filter skipped included.
            shape_cells = list(summary.get("cells", []))
            warnings += [f"{sid}: {w}" for w in summary.get("warnings") or []]
            if not shard_env and isinstance(summary.get("environment"), dict):
                shard_env = dict(summary["environment"])
            if base is None:
                base, base_sid = summary, sid
            elif _comparable(summary) != _comparable(base):
                errors.append(f"{sid} ran with other settings than "
                              f"{base_sid}: not merged as one sweep")
            stop_on_failure = bool((summary.get("settings")
                                    or {}).get("stop_on_failure"))
            if not serving_benchmark.shape_ok(shape_cells, stop_on_failure):
                errors.append(f"{sid}: no cell passed")
        else:
            shape_cells = list(shape["skipped"])
            if shape["c_range"]:
                # A shape whose client failed is failed; one no server
                # reached was not run. Cells a lost try finished are kept.
                reason = got.get("error") or "the sweep ended before it ran"
                failed = got.get("state") == "failed"
                kept = _resumed(out, sid)
                for c in shape["c_range"]:
                    name = serving_benchmark.cell_name(shape["isl"],
                                                       shape["osl"], c)
                    if name in kept:
                        shape_cells.append({**kept[name], "resumed": True})
                        continue
                    cell = serving_benchmark.skipped_cell(
                        shape["isl"], shape["osl"], c,
                        reason if failed else f"not run: {reason}")
                    if failed:
                        cell["status"] = "failed"
                    shape_cells.append(cell)
            else:
                reason = "the plan left no concurrency to run"
            # As in one sweep: a shape with no measured cell fails it,
            # unless --only-cells screened every cell of this shape out.
            if not serving_benchmark.screened_out(shape_cells):
                errors.append(f"{sid}: {reason}")
        shape_cells.sort(key=lambda c: c["concurrency"])
        cells += shape_cells
        server = by_label.get(got.get("server", ""), {})
        shards.append({
            "shape":
            sid,
            "server":
            got.get("server"),
            "server_job_id":
            server.get("job_id"),
            "profile":
            server.get("profile"),
            "hardware":
            server.get("hardware"),
            "client_job_id":
            got.get("job_id"),
            "seed":
            shape["seed"],
            "tries":
            got.get("attempts"),
            "lost":
            got.get("lost", 0),
            "state":
            got.get("state") or ("skipped" if not shape["c_range"] else None),
            "base_url":
            summary.get("base_url") if summary else None,
        })
    # A server of unknown kind counts as its profile: never merged with
    # another unless they share it.
    kinds = sorted({
        by_label[sh["server"]].get("hardware")
        or f"profile {by_label[sh['server']].get('profile')}"
        for sh in shards if sh["server"] in by_label and sh["state"] == "done"
    })
    if len(kinds) > 1:
        errors.append(f"shapes were measured on more than one kind of TPU "
                      f"({'; '.join(kinds)}): not one sweep")
    ok = not errors and any(c["status"] == "ok" for c in cells)
    # The plan's settings when no shape's client wrote any.
    settings = {
        **plan.get("settings", {}),
        **((base or {}).get("settings") or {})
    }
    settings["seed"] = plan["settings"]["seed"]
    if "only_cells" in plan.get("settings", {}):
        settings["only_cells"] = plan["settings"]["only_cells"]
    resolved_image = image
    if not resolved_image:
        for s in servers:
            hw = tpu_slots.Hardware.parse(s.get("hardware"))
            if hw and hw.image:
                resolved_image = hw.image
                break
    environment = {**shard_env, **image_environment(resolved_image)}
    failure_info = failure if not ok and failure else {}
    merged = {
        "status":
        "ok" if ok else "failed",
        "error":
        "; ".join(errors) or None,
        "failure_kind":
        failure_info.get("failure_kind"),
        "failure_class":
        failure_info.get("failure_class"),
        "failure_reason":
        failure_info.get("failure_reason"),
        "warnings":
        warnings,
        "created_at":
        utc_now(),
        "base_url":
        None,
        "model": (base or {}).get("model"),
        "client": (base or {}).get("client"),
        "environment":
        environment,
        "settings":
        settings,
        "cells":
        cells,
        "shards":
        shards,
        "servers": [{
            k: s.get(k)
            for k in SERVER_FIELDS if k in SERVER_FIELDS[:8] or k in s
        } for s in servers],
        **(pinned or {}),
    }
    write_json(out / CLIENT_DIR / "summary.json", merged)
    write_atomic(out / CLIENT_DIR / "summary.md",
                 serving_benchmark.format_table(cells) + "\n")
    return merged


def _comparable(summary: dict[str, Any]) -> tuple:
    """What must match across shapes for them to be one sweep."""
    settings = {
        k: v
        for k, v in (summary.get("settings") or {}).items()
        if k not in ("seed", "only_cells")
    }
    return (json.dumps(settings, sort_keys=True),
            json.dumps(summary.get("model"),
                       sort_keys=True), summary.get("client"))


# ------------------------------------------------------------------ cleanup


def run_state(out: Path) -> dict[str, Any]:
    """One run's progress: shapes done of all, and whether it ended or died."""
    result, status = out / "sweep_result.json", out / "sweep_status.json"
    if result.is_file():
        got = json.loads(result.read_text(encoding="utf-8"))
        return {"ended": True, "status": got.get("status")}
    if not status.is_file():
        # A run that died before its first status: the pid its launcher saved.
        pid = out / "pid"
        if pid.is_file() and not _alive(pid.read_text().strip()):
            return {"ended": True, "status": "died"}
        return {"ended": False, "status": "starting"}
    state = json.loads(status.read_text(encoding="utf-8"))
    shapes = list((state.get("shapes") or {}).values())
    row = {
        "ended": False,
        "status": "running",
        "shapes_done": sum(1 for s in shapes if s.get("state") == "done"),
        "shapes": len(shapes),
    }
    if not _alive(state.get("pid")):
        row.update(ended=True, status="died")
    return row


def _alive(pid: Any) -> bool:
    """Whether `pid` still runs; a zombie (exited, never reaped) does not."""
    try:
        os.kill(int(pid), 0)
    except (TypeError, ValueError, ProcessLookupError):
        return False
    except PermissionError:
        pass
    # A detached run whose shell exited belongs to PID 1, which in a container
    # may never reap it, and `kill -0` still finds the zombie.
    with contextlib.suppress(OSError):
        stat = pathlib.Path(f"/proc/{int(pid)}/stat").read_text(
            encoding="utf-8")
        return stat.rsplit(")", 1)[-1].split()[0] != "Z"
    return True


def wait(outs: list[Path],
         max_secs: float,
         poll_s: float = 10.0) -> dict[str, Any]:
    """Each run's state once every one has ended or died, or `max_secs` on."""
    deadline = time.monotonic() + max_secs
    while True:
        runs = {str(o): run_state(o) for o in outs}
        ended = all(r["ended"] for r in runs.values())
        if ended or time.monotonic() >= deadline:
            return {"status": "ended" if ended else "running", "runs": runs}
        time.sleep(poll_s)


def cleanup(out: Path, compute: Callable[..., tuple[int, dict[str, Any]]],
            slots: Path | None) -> dict[str, Any]:
    """Cancel the servers a run started and left, and free their slots.

    For a run that died before its own cleanup: its sweep_status.json names
    every server it started, its job and its slot. Servers it was handed are
    never touched.
    """
    status_path = out / "sweep_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    slots = slots or (Path(status["slots"]) if status.get("slots") else None)
    done, failed, changed = [], {}, False
    for server in status.get("servers", []):
        if not server.get("owned") or server.get("released"):
            continue
        label = server.get("job_id") or server.get("label")
        if server.get("job_id"):
            # A kept server's log was never fetched; keep it before it goes.
            log = out / "servers" / f"{server.get('label')}.log"
            rc, body = (1, {}) if log.exists() else compute(
                "job",
                "logs",
                "--job-id",
                server["job_id"],
                profile=server.get("profile"),
                timeout=300)
            if rc == 0 and body.get("logs"):
                log.parent.mkdir(parents=True, exist_ok=True)
                write_atomic(log, body["logs"])
            crc, cbody = compute("job",
                                 "cancel",
                                 "--job-id",
                                 server["job_id"],
                                 profile=server.get("profile"),
                                 timeout=300)
            if crc != 0:
                failed[str(label)] = str(cbody.get("error") or f"exit {crc}")
                continue
        if slots is not None and server.get("resource"):
            tpu_slots.release(slots, server["resource"], server.get("holder"))
        server["released"] = True
        changed = True
        done.append(label)
    if changed:
        write_json(status_path, status)
    res: dict[str, Any] = {
        "status": "error" if failed else "ok",
        "cancelled": done,
    }
    if failed:
        res["failed"] = failed
    return res


# ------------------------------------------------------------------ cli


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    client = argparse.ArgumentParser(add_help=False)
    client.add_argument("--max-model-len",
                        type=int,
                        default=None,
                        help="the server's; shapes that cannot fit get none")
    client.add_argument("client_args",
                        nargs=argparse.REMAINDER,
                        help="after --: serving_benchmark.py's flags")

    compute_args = argparse.ArgumentParser(add_help=False)
    compute_args.add_argument("--runtime",
                              required=True,
                              help="the command that invokes the runtime")
    compute_args.add_argument("--package", default=None)
    compute_args.add_argument("--run-id", default=None)
    compute_args.add_argument("--workspace", default=None)
    compute_args.add_argument(
        "--slots",
        default=None,
        help="parallel.json to book from instead of the run's")

    pl = sub.add_parser("plan",
                        parents=[client],
                        help="what `run` would queue; runs nothing")
    pl.add_argument("--out", required=True)

    r = sub.add_parser("run",
                       parents=[compute_args, client],
                       help="run a sweep on servers side by side")
    r.add_argument("--plan",
                   default=None,
                   help="a plan `plan` wrote, instead of the flags after --")
    r.add_argument("--name",
                   required=True,
                   help="names the sweep's jobs and slot claims")
    r.add_argument("--port", type=int, required=True)
    r.add_argument("--recipe",
                   required=True,
                   help="the verified launch recipe, e.g. launch_vllm.sh")
    r.add_argument("--server-input",
                   action="append",
                   default=[],
                   metavar="LOCAL[:REMOTE]",
                   help="an --input of the recipe's own submit; repeatable")
    r.add_argument("--interpreter",
                   default=None,
                   help="the recipe's own --interpreter, if it had one")
    r.add_argument("--server-image",
                   default=None,
                   help="the image the recipe was submitted with; default: "
                   "the kind's")
    r.add_argument("--server-submit-arg",
                   action="append",
                   default=[],
                   metavar="FLAG",
                   help="another flag of the recipe's own submit, verbatim, "
                   "e.g. --server-submit-arg=--shm-size-gb=128; repeatable")
    r.add_argument("--leader",
                   action="append",
                   default=[],
                   metavar="JOB[@PROFILE]",
                   help="a server of this run already serving this recipe, "
                   "submitted with --serve; used, never cancelled; repeatable")
    r.add_argument("--leader-profile",
                   default=None,
                   help="profile of a --leader that names none; default: the "
                   "active one")
    r.add_argument("--patch",
                   action="append",
                   default=[],
                   metavar="PATCH",
                   help="a vllm_torchtpu patch every started server applies "
                   "through serve_vllm.sh; repeatable, in apply order")
    r.add_argument("--hardware",
                   default=None,
                   metavar="KEY",
                   help="the tpu_slots.py hardware key every server books")
    r.add_argument("--role",
                   choices=tpu_slots.ROLES,
                   default=None,
                   help="slot lane booked via tpu_slots.py --role; default: "
                   "none, booked as before")
    r.add_argument("--slot-wait-s",
                   type=float,
                   default=0.0,
                   help="seconds the first server waits for a busy slot in "
                   "tpu_slots.py before refusing (default: 0)")
    r.add_argument("--keep-servers",
                   action="store_true",
                   help="leave the servers started here running, slots "
                   "held, after the sweep; `cleanup` cancels them")
    r.add_argument("--max-servers",
                   type=int,
                   default=8,
                   help="servers at most, the leaders included")
    r.add_argument("--no-slots",
                   action="store_true",
                   help="book nothing: every server uses the active profile")
    r.add_argument("--colocate-requests", default="cpu=4,memory=16Gi")
    r.add_argument(
        "--start-timeout",
        type=float,
        default=3600.0,
        help="seconds a server may take to serve once admitted; "
        "cluster admission wait is tracked under --admission-timeout")
    r.add_argument("--admission-timeout",
                   type=float,
                   default=ADMISSION_TIMEOUT_S,
                   help="seconds a server may wait for cluster admission "
                   "without counting against --start-timeout")
    r.add_argument("--server-restarts",
                   type=int,
                   default=SERVER_RESTARTS,
                   help="replacement servers per slot after transient or "
                   "unknown infra loss (default: 0, disables replacement)")
    r.add_argument("--server-budget-s",
                   type=float,
                   default=None,
                   help="seconds a server may serve shapes before it takes "
                   "no more; for clusters that stop jobs after a fixed time")
    r.add_argument("--leader-age-s",
                   type=float,
                   default=0.0,
                   help="a leader's time running when neither its record nor "
                   "`job status` has its start")
    r.add_argument("--shape-timeout", type=float, default=4 * 3600.0)
    r.add_argument("--out-dir", required=True)
    r.add_argument(
        "--mirror-dir",
        default=None,
        help="a readable directory to copy the sweep's progress into "
        "(sweep_plan.json, sweep_status.json, sweep_result.json, and the "
        "summary files), for an --out-dir the caller cannot read, such as "
        "the Hillclimber's protected campaign storage",
    )

    m = sub.add_parser("merge", help="merge a run's shapes again")
    m.add_argument("--out-dir", required=True)

    w = sub.add_parser("wait",
                       help="block until the runs end or die, or --max-secs")
    w.add_argument("--out-dir", action="append", required=True)
    w.add_argument("--max-secs", type=float, default=540)

    c = sub.add_parser("cleanup",
                       parents=[compute_args],
                       help="cancel what a dead run left serving")
    c.add_argument("--out-dir", required=True)

    args = p.parse_args(argv)
    if getattr(args, "client_args", None) is not None:
        if args.client_args[:1] == ["--"]:
            args.client_args = args.client_args[1:]
    if args.command == "run":
        if args.max_servers < 1:
            p.error("--max-servers must be at least 1")
        if args.server_restarts < 0:
            p.error("--server-restarts must be >= 0")
        if not (math.isfinite(args.slot_wait_s) and args.slot_wait_s >= 0):
            p.error("--slot-wait-s must be a finite number >= 0")
        if args.admission_timeout < 0:
            p.error("--admission-timeout must be >= 0")
        if re.search(r"[^a-z0-9-]", args.name.lower()):
            p.error("--name may hold only letters, digits and '-'")
        if not args.plan and not args.client_args:
            p.error("give the client's flags after --, or --plan")
        if args.patch and args.leader:
            p.error(
                "--patch takes no --leader: a leader's patches are unknown")
        if args.hardware and args.no_slots:
            p.error("--hardware pins the slots it books: not with --no-slots")
    return args


def load_plan(args: argparse.Namespace) -> dict[str, Any]:
    if args.plan:
        return json.loads(Path(args.plan).read_text(encoding="utf-8"))
    return make_plan(args.client_args, args.max_model_len)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if hasattr(args, "run_id"):
        args.run_id = args.run_id or tpu_slots.active_run_id()
    if args.command == "plan":
        try:
            plan = make_plan(args.client_args, args.max_model_len)
        except ValueError as exc:
            print(json.dumps({"status": "invalid_input", "error": str(exc)}))
            return EXIT_SETUP
        write_json(Path(args.out), plan)
        print(
            json.dumps({
                "status":
                "ok",
                "plan":
                args.out,
                "queue":
                plan["queue"],
                "skipped_shapes":
                [s["id"] for s in plan["shapes"] if not s["c_range"]],
            }))
        return EXIT_OK

    if args.command == "wait":
        result = wait([Path(d) for d in args.out_dir], args.max_secs)
        print(json.dumps(result))
        return EXIT_OK if result["status"] == "ended" else EXIT_WAITING

    out = Path(args.out_dir)
    if args.command == "cleanup":
        compute = Compute(args.runtime,
                          args.package,
                          args.run_id,
                          out / "calls",
                          workspace=args.workspace)
        try:
            result = cleanup(out, compute,
                             Path(args.slots) if args.slots else None)
        except (OSError, ValueError) as exc:
            result = {"status": "error", "error": str(exc)}
        print(json.dumps(result))
        return EXIT_OK if result["status"] == "ok" else EXIT_SETUP

    if args.command == "merge":
        plan = json.loads(
            (out / "sweep_plan.json").read_text(encoding="utf-8"))
        status = out / "sweep_status.json"
        state = (json.loads(status.read_text(
            encoding="utf-8")) if status.is_file() else {})
        merged = merge(
            plan,
            out,
            state.get("shapes"),
            state.get("servers"),
            {
                k: state[k]
                for k in ("patches", "patch_sha256", "hardware") if k in state
            },
            image=state.get("image"),
            failure=state.get("failure"),
        )
        print(
            json.dumps({
                "status": merged["status"],
                "error": merged["error"]
            }))
        return EXIT_OK if merged["status"] == "ok" else EXIT_FAILED

    sweep: Sweep | None = None
    result: dict[str, Any]
    try:
        plan = load_plan(args)
        compute = Compute(args.runtime,
                          args.package,
                          args.run_id,
                          out / "calls",
                          workspace=args.workspace)
        shown = tpu_slots.read_config(args.runtime, args.package, args.run_id)
        sweep = Sweep(args,
                      plan,
                      compute,
                      shown.get("profiles") or {},
                      shown.get("active_profile"),
                      backend_capabilities=shown.get("backend_capabilities"),
                      profile_hardware=shown.get("profile_hardware"))

        def on_signal(signum, _frame):
            sweep.stop_requested = True
            sweep.stop.set()
            sweep.log(f"signal {signum}: stopping after cleanup")

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, on_signal)
        merged = sweep.run()
        result = {
            "status": merged["status"],
            "error": merged["error"],
            "failure_kind": merged.get("failure_kind"),
            "failure_class": merged.get("failure_class"),
            "failure_reason": merged.get("failure_reason"),
            "warnings": merged["warnings"],
            "summary": str(out / CLIENT_DIR / "summary.json"),
            "shards": merged["shards"],
            "servers": merged["servers"],
            "ignored_leaders": sweep.ignored,
        }
        code = sweep.exit_code(merged)
    except (ValueError, RuntimeError, tpu_slots.Refused,
            tpu_slots.NeedsInput) as exc:
        if isinstance(exc, tpu_slots.Refused):
            stopped = bool(exc.details.get("stopped"))
            result = {
                **exc.payload(),
                "status": "stopped" if stopped else "refused",
                "ignored_leaders": sweep.ignored if sweep else [],
            }
        else:
            status = ("needs_input" if isinstance(exc, tpu_slots.NeedsInput)
                      else "invalid_input")
            result = {
                "status": status,
                "error": str(exc),
                "ignored_leaders": sweep.ignored if sweep else [],
            }
        code = EXIT_SETUP
    # An out-dir an earlier run used keeps that run's result.
    target = out / "sweep_result.json"
    if result["status"] != "invalid_input" or not target.exists():
        write_json(target, result)
        mirror = (sweep.mirror if sweep is not None else (Path(
            args.mirror_dir) if getattr(args, "mirror_dir", None) else None))
        if mirror is not None:
            mirror_file(out, mirror, target)
    print(
        json.dumps({k: result.get(k)
                    for k in ("status", "error", "summary")}))
    return code


if __name__ == "__main__":
    sys.exit(main())

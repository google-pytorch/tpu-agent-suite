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
"""The one measurement every rewardkit criterion of this task reads.

rewardkit runs the criteria under tests/ concurrently, in threads of one
process. This module and flagopt.py are staged once, in tests/ itself; each
criterion (tests/<criterion>/<criterion>.py) puts tests/ on sys.path and
imports it, so they all share one `evaluate()`, which measures the agent's
config once and caches the result:

  1. Validate <workspace>/output/best_config.json against the task's spec:
     $FLAGOPT_TASK in tests/tasks.json, read with flagopt.py. Both reach the
     container only after the agent's session, like the rest of tests/.
  2. Pick the trial's compute backend ($COMPUTE_BACKEND from the config's
     verifier.env, default gke_job) and free the slice: on gke_job, delete any
     Job, Service or ConfigMap the agent left behind in this trial.
  3. Baseline: tests/baselines/<task>.json, recorded once per task
     (eval/suites/flag_optimization/record_baseline.py). A task without a
     recording measures the baseline live (TODO: record them).
  4. Run the agent's config as a fresh batch job through the compute backend
     (compute_client.py: the same `runtime.py compute` the agent uses, from a
     root-owned copy staged in tests/__compute_runtime__/), measured by
     flagopt (one retry if its step time is noisy; one retry with random init,
     against the recorded random-init baseline, if it fails with checkpoint
     weights).
  5. Accuracy gate: per-step loss and gradient norm over the first
     `gate_steps` steps must match the baseline's within tolerance.
  6. speedup = baseline p50 step time / candidate p50 step time; the reward
     is the improvement, speedup - 1 (`improvement_score`).

It never raises: an unexpected error is recorded as an infrastructure error,
so every criterion still gets an answer. verification.json and
verification.md under the verifier log dir hold every detail.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
TESTS = HERE  # staged in tests/, next to flagopt.py, compute_client.py, tasks.json and baselines/
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if not (HERE / "flagopt.py").is_file():
    # Direct source-tree import (e.g. unit tests outside a compiled tests/ dir).
    _repo_flagopt = (HERE.parents[1] / "suites" / "flag_optimization" /
                     "assets" / "flagopt")
    if _repo_flagopt.is_dir() and str(_repo_flagopt) not in sys.path:
        sys.path.insert(0, str(_repo_flagopt))
import compute_client  # noqa: E402
import flagopt  # noqa: E402

# A root-owned copy of the agent suite's compute runtime (framework/, the
# package version file and the external drivers/), staged after the agent's
# session by the suite's `verifier_compute_runtime` (suite_to_harbor's
# COMPUTE_RUNTIME_DIRNAME).
COMPUTE_RUNTIME = TESTS / "__compute_runtime__"

BASELINES_DIR = TESTS / "baselines"
# Resources the agent may leave behind: its Jobs, their headless Services, and
# the per-Job ConfigMap the compute backend's gke_job driver creates (it has
# no owner reference, so deleting the Job does not remove it).
LEFTOVER_KINDS = ("jobs", "services", "configmaps")
# eval/adapter/kube_gate_setup.sh installs this in every trial and puts
# /usr/local/bin/kubectl in front of it: every kubectl call is scoped to the
# trial's own resources (the `eval-trial-id` label).
KUBE_GATE_WRAPPER = Path("/usr/libexec/kubectl-wrapper")
# Offline regrade gate marker: flag optimization launches live MaxText TPU jobs.
REQUIRES_LIVE_TPU = True  # REQUIRES_LIVE_TPU=1

_LOCK = threading.Lock()
_RESULT: dict | None = None


def log(msg: str) -> None:
    print(f"[measure {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def log_dir() -> Path:
    return Path(os.environ.get("FLAGOPT_LOG_DIR", "/logs/verifier"))


def improvement_score(result: dict) -> float:
    """The reward: the throughput improvement over the baseline.

    speedup - 1 (0.25 for 25% more tokens/s, i.e. a step time 1/1.25 of the
    baseline's) for a config that is valid, ran and passed the accuracy gate;
    0 for anything else, including a config slower than the baseline. There
    is no cap and no pass threshold: more improvement, more reward.
    """
    sp = result.get("speedup")
    if not (result.get("config_valid") and result.get("candidate_ran")
            and result.get("accuracy_gate")) or sp is None:
        return 0.0
    return float(max(0.0, sp - 1.0))


def evaluate(workspace: Path) -> dict:
    """Measure once per process; every criterion gets the same result."""
    global _RESULT
    with _LOCK:
        if _RESULT is None:
            try:
                _RESULT = _measure(Path(workspace))
            except Exception:  # noqa: BLE001 - criteria must still get an answer
                _RESULT = {
                    "config_valid": False,
                    "candidate_ran": False,
                    "accuracy_gate": False,
                    "infra_error": True,
                    "error": traceback.format_exc(),
                }
            _RESULT.setdefault("improvement_score", improvement_score(_RESULT))
            _write_report(_RESULT, Path(workspace))
        return _RESULT


def _kubectl_cmd() -> list[str]:
    env = os.environ.get("FLAGOPT_VERIFIER_KUBECTL")
    return env.split() if env else ["kubectl"]


def _kube_gated() -> bool:
    return KUBE_GATE_WRAPPER.is_file(
    ) and not os.environ.get("FLAGOPT_VERIFIER_KUBECTL")


def cleanup_leftovers(namespace: str) -> None:
    """Delete this trial's leftover workloads; only call it under the gate."""
    for kind in LEFTOVER_KINDS:
        try:
            subprocess.run(
                _kubectl_cmd() +
                ["delete", kind, "--all", "--wait=false", "-n", namespace],
                capture_output=True,
                text=True,
                timeout=180,
                check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            log(f"cleanup of leftover {kind} failed: {exc}")


def _staged_runtime() -> tuple[Path, tuple[Path, ...]]:
    """The verifier's tamper-proof staged runtime (or $FLAGOPT_COMPUTE_RUNTIME)."""
    runtime = Path(
        os.environ.get("FLAGOPT_COMPUTE_RUNTIME")
        or COMPUTE_RUNTIME / "framework" / "runtime.py")
    drivers_dir = COMPUTE_RUNTIME / "drivers"
    drivers = (drivers_dir, ) if drivers_dir.is_dir() else ()
    return runtime, drivers


def make_compute(backend: str, flags: list[str]) -> compute_client.Compute:
    """A Compute on the staged runtime, in a fresh root-owned home.

    The home is world-readable (not writable): gke_job hands files under it to
    kubectl, which runs as the kube-gate user. $FLAGOPT_COMPUTE_RUNTIME
    replaces the runtime (the tests' fake).
    """
    runtime, drivers = _staged_runtime()
    home = Path(tempfile.mkdtemp(prefix="flagopt-compute-"))
    home.chmod(0o755)
    # The run's job records live there; nothing reads them after this
    # process (rewardkit, one per trial) ends.
    atexit.register(shutil.rmtree, home, ignore_errors=True)
    return compute_client.Compute(runtime,
                                  backend,
                                  flags,
                                  home,
                                  drivers=drivers)


def _find_agent_compute_homes(workspace: Path,
                              max_depth: int = 3) -> list[Path]:
    """Locate `.compute_home` directories with a valid `flagopt_run_id`."""
    candidates: list[Path] = []
    runs_dir = Path(os.environ.get("FLAGOPT_RUNS_DIR") or (workspace / "runs"))
    candidates.append(runs_dir / ".compute_home")
    skip_dirs = frozenset({
        ".git",
        ".claude",
        ".tpu-agent-suite",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
    })
    if workspace.is_dir() and not workspace.is_symlink():
        base_depth = len(workspace.parts)
        for root, dirs, _ in os.walk(workspace, followlinks=False):
            root_path = Path(root)
            if ".compute_home" in dirs:
                candidates.append(root_path / ".compute_home")
                dirs.remove(".compute_home")
            if len(root_path.parts) - base_depth >= max_depth:
                dirs[:] = []
                continue
            dirs[:] = [
                d for d in dirs
                if d not in skip_dirs and not (root_path / d).is_symlink()
            ]
    homes: list[Path] = []
    seen: set[Path] = set()
    for home in candidates:
        if home.is_symlink() or not home.is_dir():
            continue
        rid_file = home / "flagopt_run_id"
        if rid_file.is_symlink() or not rid_file.is_file():
            continue
        resolved = home.resolve()
        if resolved not in seen:
            seen.add(resolved)
            homes.append(home)
    return homes


def _read_active_agent_jobs(agent_home: Path, backend: str,
                            run_id: str) -> list[dict[str, Any]]:
    """Read untrusted job records from `agent_home/runs/jobs/` safely.

    Returns only sanitized non-terminal records matching `backend` and
    `run_id`, refusing symlinks and malformed IDs so the verifier never
    points `TPU_AGENT_SUITE_HOME` at an agent-writable directory.
    """
    terminal = frozenset({"COMPLETED", "FAILED", "CANCELLED"})
    runs_dir = agent_home / "runs"
    if runs_dir.is_symlink() or not runs_dir.is_dir():
        return []
    jobs_dir = runs_dir / "jobs"
    if jobs_dir.is_symlink() or not jobs_dir.is_dir():
        return []
    active: list[dict[str, Any]] = []
    try:
        entries = sorted(jobs_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return []
    for entry in entries:
        if (entry.is_symlink() or not entry.is_dir()
                or not flagopt._SAFE_ID_RE.fullmatch(entry.name)):
            continue
        job_file = entry / "job.json"
        if job_file.is_symlink() or not job_file.is_file():
            continue
        try:
            data = json.loads(job_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        jid = data.get("job_id")
        if (not isinstance(jid, str) or jid != entry.name
                or not flagopt._SAFE_ID_RE.fullmatch(jid)):
            continue
        if data.get("backend") != backend:
            continue
        if data.get("run_id") != run_id:
            continue
        if str(data.get("status") or "").upper() in terminal:
            continue
        active.append({
            "job_id": jid,
            "job_name": str(data.get("job_name") or ""),
            "status": str(data.get("status") or "RUNNING"),
            "run_id": run_id,
            "backend": backend,
        })
    return active


# Bounds on reaping agent-recorded jobs so a failing agent cannot exhaust the
# verifier's deadline (and turn a 0 score into an infra_error) by planting
# dozens of fake active job.json records.
MAX_REAP_JOBS_PER_HOME = 8
MAX_REAP_JOBS_TOTAL = 16
REAP_BUDGET_S = 180.0
REAP_CANCEL_TIMEOUT_S = 60.0


def reap_agent_flagopt_jobs(
    workspace: Path,
    backend: str,
    flags: list[str],
    *,
    max_per_home: int = MAX_REAP_JOBS_PER_HOME,
    max_total: int = MAX_REAP_JOBS_TOTAL,
    budget_s: float = REAP_BUDGET_S,
) -> list[str]:
    """Cancel unfinished `flagopt` jobs from the agent's compute homes.

    Used on non-`gke_job` backends where `kube-gate` does not reach the
    backend's jobs. Scans `<runs_dir>/.compute_home` and any custom
    `--runs-dir` `.compute_home` under `workspace`, copies only validated
    non-terminal job records into a fresh verifier-owned home (never using
    an agent-writable directory as `TPU_AGENT_SUITE_HOME`, which would load
    `<home>/drivers/`), and cancels them through the verifier's own staged
    compute runtime, bounded by job-count caps and `budget_s`.
    """
    homes = _find_agent_compute_homes(workspace)
    if not homes:
        return []
    runtime, drivers = _staged_runtime()
    reaped: list[str] = []
    attempted = 0
    reap_deadline = time.monotonic() + budget_s
    for agent_home in homes:
        if attempted >= max_total:
            log(f"reaper reached max total job cap ({max_total}); "
                "skipping remaining compute homes")
            break
        if time.monotonic() >= reap_deadline:
            log(f"reaper reached time budget ({budget_s:.0f}s); "
                "skipping remaining compute homes")
            break
        rid_file = agent_home / "flagopt_run_id"
        try:
            run_id = rid_file.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            continue
        if not flagopt._SAFE_ID_RE.fullmatch(run_id):
            continue
        all_records = _read_active_agent_jobs(agent_home, backend, run_id)
        if not all_records:
            continue
        limit = min(max_per_home, max_total - attempted)
        records = all_records[:limit]
        if len(all_records) > len(records):
            log(f"capping agent job reap in {agent_home} to {len(records)} "
                f"of {len(all_records)} active records")
        reap_home = Path(tempfile.mkdtemp(prefix="flagopt-reap-"))
        reap_home.chmod(0o755)
        try:
            for rec in records:
                jid = rec["job_id"]
                job_dir = reap_home / "runs" / "jobs" / jid
                job_dir.mkdir(parents=True, exist_ok=True)
                (job_dir / "job.json").write_text(json.dumps(rec, indent=2),
                                                  encoding="utf-8")
            reap_compute = compute_client.Compute(
                runtime,
                backend,
                flags,
                reap_home,
                drivers=drivers,
                run_id=run_id,
                call_timeout=REAP_CANCEL_TIMEOUT_S,
            )
            for rec in records:
                if attempted >= max_total:
                    break
                left = reap_deadline - time.monotonic()
                if left <= 0:
                    log(f"reaper reached time budget ({budget_s:.0f}s); "
                        "skipping remaining agent jobs")
                    break
                reap_compute.call_timeout = min(REAP_CANCEL_TIMEOUT_S,
                                                max(1.0, left))
                jid = rec["job_id"]
                attempted += 1
                try:
                    reap_compute.cancel(jid)
                    reaped.append(jid)
                    log(f"reaped leftover agent flagopt job {jid} on {backend}"
                        )
                except compute_client.ComputeError as exc:
                    log(f"could not reap agent flagopt job {jid} on {backend}: "
                        f"{exc}")
        finally:
            shutil.rmtree(reap_home, ignore_errors=True)
    return reaped


def load_recorded_baseline(spec: dict, steps: int) -> dict | None:
    """{weights: {"metrics", "summary", ...}} from tests/baselines/, if valid.

    A recording made for different steps, warmup or image is ignored rather
    than compared against, since its step time would not be comparable.
    """
    baseline_file = BASELINES_DIR / f"{spec['task_id']}.json"
    if not baseline_file.is_file():
        return None
    try:
        data = json.loads(baseline_file.read_text(encoding="utf-8"))
    except ValueError as exc:
        log(f"ignoring unreadable {baseline_file.name}: {exc}")
        return None
    meas = spec["measurement"]
    expect = {
        "task_id": spec["task_id"],
        "steps": steps,
        "warmup_steps": meas["warmup_steps"],
        "image": spec["cluster"]["image"],
    }
    mismatch = {
        k: (data.get(k), v)
        for k, v in expect.items() if data.get(k) != v
    }
    if mismatch:
        log(f"ignoring {baseline_file.name}: recorded for {mismatch}")
        return None
    runs = {
        w: r
        for w, r in (data.get("runs") or {}).items()
        if r.get("metrics") and (r.get("summary") or {}).get("step_time_p50_s")
    }
    return runs or None


def _stable(spec: dict, res: dict) -> bool:
    cv = res.get("summary", {}).get("step_time_cv")
    return cv is not None and cv <= float(
        os.environ.get("MAX_STEP_TIME_CV",
                       spec["measurement"]["max_step_time_cv"]))


def _infra_failure(res: dict) -> bool:
    """Whether a failed run says nothing about the config it ran.

    Its slice never had every host running (worker 0 can start, and even
    fail, while it waits for the others), it errored without a sign of
    MaxText failing, the verifier's own deadline cut it short, or its log
    could not be read.
    """
    status = res.get("status")
    diag = res.get("diagnosis") or {}
    return bool(status == "QUEUE_TIMEOUT"
                or (isinstance(diag, dict) and diag.get("never_started"))
                or (status == "ERROR" and not res.get("error_signatures"))
                or (status == "RUN_TIMEOUT" and res.get("timeout_shortened"))
                or (res.get("log_error") and not res.get("metrics")))


def _brief(res: dict) -> dict:
    keep = ("name", "job_id", "backend", "status", "job_status", "ok",
            "weights", "steps", "exit_code", "error_signatures", "diagnosis",
            "summary", "wall_time_s", "queued_s", "ran_s", "detail", "error",
            "error_code", "log_error", "cancel_error")
    out = {k: res[k] for k in keep if k in res}
    out["metrics_head"] = res.get("metrics", [])[:20]
    return out


def _measure(workspace: Path) -> dict:
    spec = flagopt.load_spec(TESTS / "tasks.json",
                             os.environ.get("FLAGOPT_TASK"))
    meas = spec["measurement"]
    gate_enabled = flagopt.parse_gate_enabled(
        os.environ.get("ACCURACY_GATE"),
        default=flagopt.parse_gate_enabled(meas.get("accuracy_gate_enabled"),
                                           default=True),
    )
    loss_rtol = flagopt.parse_rtol(
        os.environ.get("LOSS_RTOL"),
        default=flagopt.parse_rtol(meas.get("loss_rtol")),
    )
    gn_rtol = flagopt.parse_rtol(
        os.environ.get("GRAD_NORM_RTOL"),
        default=flagopt.parse_rtol(meas.get("grad_norm_rtol")),
    )
    steps = int(os.environ.get("VERIFY_STEPS", meas["steps"]))
    weights = os.environ.get("VERIFY_WEIGHTS",
                             meas.get("weights", "checkpoint"))
    deadline = time.time() + float(
        os.environ.get("VERIFY_DEADLINE_SEC",
                       spec["verifier_timeout_sec"] - 600))
    out: dict = {
        "task_id": spec["task_id"],
        "steps": steps,
        "accuracy_gate_enabled": gate_enabled,
        "loss_rtol": loss_rtol if gate_enabled else None,
        "grad_norm_rtol": gn_rtol if gate_enabled else None,
        "config_valid": False,
        "candidate_ran": False,
        "accuracy_gate": False,
        "infra_error": False,
    }

    # 1. The deliverable.
    deliverable = Path(
        os.environ.get("FLAGOPT_DELIVERABLE",
                       workspace / "output" / "best_config.json"))
    try:
        cand = json.loads(deliverable.read_text(encoding="utf-8"))
        resolved, xla = flagopt.validate_candidate(spec, cand)
    except FileNotFoundError:
        out["error"] = f"{deliverable} not found"
    except (ValueError, flagopt.ConfigError) as exc:
        out["error"] = f"invalid config: {exc}"
    else:
        out["config_valid"] = True
        out["candidate"] = cand
        out["xla_flags"] = xla
        out["changed_from_baseline"] = {
            k: v
            for k, v in resolved.items()
            if spec["baseline"]["maxtext_overrides"].get(k) != v
        }
    if not out["config_valid"]:
        log(out["error"])
        return out

    runs_dir = log_dir() / "runs"
    cluster = flagopt.cluster_settings(spec)

    # 2. The trial's compute backend, and a run of the verifier's own on it.
    try:
        backend = compute_client.detect_backend()
        flags = compute_client.backend_flags(backend, cluster)
        out["backend"] = backend
        compute = make_compute(backend, flags)
        compute.start()
    except compute_client.ComputeError as exc:
        out["infra_error"] = True
        out["error"] = f"{exc.code}: {exc}"
        log(out["error"])
        return out
    log(f"compute backend {backend}, verifier run {compute.run_id}")

    # Free the slice before running verification jobs.
    # - On `gke_job` under the kube-gate wrapper, `--all` is rewritten to this
    #   trial's label, so it removes every Job/Service/ConfigMap the agent
    #   launched and nothing else. Without the wrapper (local testing with
    #   FLAGOPT_VERIFIER_KUBECTL), `--all` would reach other people's
    #   workloads, so nothing is deleted.
    # - On other backends (where kubectl does not reach the backend's jobs and
    #   `flagopt` keeps its own `<runs_dir>/.compute_home` run), reap any
    #   unfinished jobs recorded under `flagopt`'s run ID using the verifier's
    #   own staged runtime.
    if backend != "gke_job":
        reap_agent_flagopt_jobs(workspace, backend, flags)
    elif _kube_gated():
        cleanup_leftovers(cluster["namespace"])
    else:
        log("no kube-gate wrapper: not deleting leftovers")

    def remaining() -> float:
        return deadline - time.time()

    def run(label: str, c: dict, w: str, runs_left: int) -> dict:
        # Share what is left of the deadline between the runs still to come:
        # all of it for the last run, half while a live baseline is pending.
        budget = max(600.0, remaining() / max(1, runs_left))
        run_timeout = int(min(meas["run_timeout_sec"], budget))
        res = flagopt.run_candidate(spec,
                                    c,
                                    label=label,
                                    steps=steps,
                                    weights=w,
                                    out_dir=runs_dir,
                                    role="verifier",
                                    compute=compute,
                                    queue_timeout_s=int(
                                        min(meas["queue_timeout_sec"] * 2,
                                            budget * 0.6)),
                                    run_timeout_s=run_timeout,
                                    log=log)
        res["run_timeout_s"] = run_timeout
        # A run cut short by the verifier's own deadline, rather than by the
        # task's run timeout, says nothing about the config.
        res["timeout_shortened"] = run_timeout < int(meas["run_timeout_sec"])
        return res

    def run_steady(label: str, c: dict, w: str, runs_left: int) -> dict:
        res = run(label, c, w, runs_left)
        if res["ok"] and not _stable(spec, res) and remaining() > 1800:
            log(f"{label}: step time noisy (cv={res['summary'].get('step_time_cv')}); re-running once"
                )
            again = run(label + "n", c, w, runs_left)
            inf = float("inf")
            if again["ok"] and again["summary"].get("step_time_cv",
                                                    inf) < res["summary"].get(
                                                        "step_time_cv", inf):
                res = again
        return res

    baseline_cand = flagopt.baseline_candidate(spec)
    stamp = time.strftime("%H%M%S")

    # 3. Baseline: recorded once when the task was built, so every trial is
    # scored against the same measurement and spends no TPU time on it.
    recorded = load_recorded_baseline(spec, steps)
    if recorded and weights in recorded:
        base = dict(recorded[weights], ok=True)
        out["baseline_source"] = "recorded"
        log(f"using the recorded {weights}-weights baseline "
            f"(p50 {base['summary']['step_time_p50_s']:.4f}s)")
    else:
        out["baseline_source"] = "live"
        log("no recorded baseline for this task; measuring it live")
        base = run_steady(f"vb{stamp}", baseline_cand, weights, 2)
        if not base["ok"] and weights == "checkpoint" and remaining() > 1800:
            log("baseline with checkpoint weights failed; using random init for both runs"
                )
            out["baseline_checkpoint_attempt"] = _brief(base)
            weights = "random"
            base = run_steady(f"vbr{stamp}", baseline_cand, weights, 2)
        if not base["ok"]:
            out["infra_error"] = True
            out["baseline_run"] = _brief(base)
            out["error"] = "baseline run failed: " + str(base.get("status"))
            log(out["error"])
            return out

    # 4. Candidate.
    if remaining() < 900:
        out["infra_error"] = True
        out["error"] = "verifier deadline reached before the candidate run"
        return out
    cand_res = run_steady(f"vc{stamp}", cand, weights, 1)
    if (not cand_res["ok"] and weights == "checkpoint"
            and out["baseline_source"] == "recorded"
            and "random" in (recorded or {}) and remaining() > 1800):
        log("candidate failed with checkpoint weights; retrying with random init against the recorded random-init baseline"
            )
        out["candidate_checkpoint_attempt"] = _brief(cand_res)
        weights = "random"
        base = dict(recorded["random"], ok=True)
        cand_res = run_steady(f"vcr{stamp}", cand, weights, 1)
    out["weights_used"] = weights
    out["baseline_run"] = _brief(base)
    out["candidate_run"] = _brief(cand_res)
    out["candidate_ran"] = bool(cand_res["ok"])
    if not cand_res["ok"]:
        out["error"] = (
            f"candidate run did not complete: status={cand_res.get('status')} "
            f"errors={cand_res.get('error_signatures')} detail={cand_res.get('detail') or cand_res.get('error')}"
        )
        if _infra_failure(cand_res):
            out["infra_error"] = True
        log(out["error"])
        return out

    # 5. Accuracy gate.
    gate = flagopt.accuracy_gate(spec,
                                 base.get("metrics", []),
                                 cand_res["metrics"],
                                 enabled=gate_enabled,
                                 loss_rtol=loss_rtol,
                                 grad_norm_rtol=gn_rtol)
    out["gate"] = gate
    out["accuracy_gate"] = bool(gate["pass"])

    # 6. Speedup.
    bs, cs = base["summary"], cand_res["summary"]
    if not (bs.get("step_time_p50_s") and cs.get("step_time_p50_s")):
        out["infra_error"] = True
        out["error"] = (f"no steady-state step time to compare "
                        f"({steps} steps, warmup {meas['warmup_steps']})")
        log(out["error"])
        return out
    sp = bs["step_time_p50_s"] / cs["step_time_p50_s"]
    out.update({
        "speedup": sp,
        "throughput_improvement_pct": (sp - 1.0) * 100.0,
        "baseline_step_time_p50_s": bs["step_time_p50_s"],
        "baseline_step_time_p90_s": bs.get("step_time_p90_s"),
        "candidate_step_time_p50_s": cs["step_time_p50_s"],
        "candidate_step_time_p90_s": cs.get("step_time_p90_s"),
        "candidate_step_time_cv": cs.get("step_time_cv"),
        "baseline_tokens_per_sec": bs.get("tokens_per_sec"),
        "candidate_tokens_per_sec": cs.get("tokens_per_sec"),
    })
    gate_status = ("FAIL" if not gate["pass"] else
                   ("DISABLED" if not gate_enabled else "PASS"))
    log(f"speedup {sp:.4f} ({(sp - 1) * 100:+.2f}% throughput), "
        f"gate={gate_status}")
    return out


def _json_safe(obj: Any) -> Any:
    """Replace non-finite floats so verification.json is always strict JSON."""
    if isinstance(obj, float):
        return str(obj) if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return [_json_safe(v) for v in obj]
    return obj


def _write_report(result: dict, workspace: Path) -> None:
    """verification.json / .md for humans, and the agent's own records."""
    try:
        d = log_dir()
        d.mkdir(parents=True, exist_ok=True)
        (d / "verification.json").write_text(
            json.dumps(_json_safe(result),
                       indent=2,
                       allow_nan=False,
                       default=str))
        lines = [f"# Verification: {result.get('task_id')}", ""]
        for k in ("improvement_score", "speedup", "throughput_improvement_pct",
                  "config_valid", "candidate_ran", "accuracy_gate_enabled",
                  "accuracy_gate", "infra_error", "baseline_source",
                  "baseline_step_time_p50_s", "candidate_step_time_p50_s",
                  "candidate_step_time_p90_s"):
            if k in result:
                lines.append(f"- **{k}**: {result[k]}")
        if result.get("error"):
            lines += ["", f"**Error:** {result['error']}"]
        gate = result.get("gate")
        if gate:
            lines += [
                "", "## Accuracy gate", "",
                f"enabled={gate['enabled']} pass={gate['pass']} reasons={gate['reasons']}",
                "",
                "| step | loss base | loss cand | rel diff | gnorm base | gnorm cand | rel diff |",
                "|---|---|---|---|---|---|---|"
            ]
            for r in gate["per_step"]:
                lines.append(
                    f"| {r['step']} | {r['loss_base']:.6f} | {r['loss_cand']:.6f} | {r['loss_rel_diff']:.2e} | "
                    f"{r.get('grad_norm_base', float('nan')):.5f} | {r.get('grad_norm_cand', float('nan')):.5f} | "
                    f"{r.get('grad_norm_rel_diff', float('nan')):.2e} |")
        if result.get("changed_from_baseline") is not None:
            lines += [
                "", "## Agent config (changed from baseline)", "", "```json",
                json.dumps(
                    {
                        "maxtext_overrides": result["changed_from_baseline"],
                        "xla_flags": result.get("xla_flags")
                    },
                    indent=2), "```"
            ]
        (d / "verification.md").write_text("\n".join(lines) + "\n")
        artifacts = Path(
            os.environ.get("FLAGOPT_ARTIFACTS_DIR", "/logs/artifacts"))
        for name in ("output", "runs"):
            src = workspace / name
            if src.exists():
                ignore = (shutil.ignore_patterns(".compute_home")
                          if name == "runs" else None)
                shutil.copytree(src,
                                artifacts / "agent" / name,
                                ignore=ignore,
                                dirs_exist_ok=True)
    except OSError as exc:
        log(f"could not write the verification report: {exc}")

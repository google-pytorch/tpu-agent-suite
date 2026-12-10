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
"""On-disk record of asynchronous compute jobs.

A job's record and everything a driver keeps beside it (its log, exit code,
declared outputs) live in one directory, `<root>/<job_id>/`. The root is
`~/.tpu-agent-suite/runs/jobs/` unless `TPU_AGENT_SUITE_JOBS_DIR` names
another. The Hillclimber (`hc.py`) sets that variable, for the `compute`
commands it runs, to `~/.tpu-agent-suite/campaigns/sealed_jobs/`, a directory
its agents cannot write: a job it submits is a *sealed job*, born in protected
storage, with no agent-writable copy anywhere. Reads need no variable: `load`
and `list_jobs` look in every root, protected first, so a record an agent
forged under `runs/jobs/` can never stand in for a sealed one.

Once a sealed job is terminal, `seal_artifacts` copies its outputs and log
into `<job_id>/sealed/` exactly once, with SHA-256 digests recorded in the
record, and every later `job artifacts` serves that copy.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import uuid
from typing import Any, Callable

from framework import jsonio, paths, utils

from . import errors

Path = pathlib.Path

# Where `hc.py` points the compute commands it runs, so their jobs are
# created in protected storage (see the module docstring).
JOBS_DIR_ENV = "TPU_AGENT_SUITE_JOBS_DIR"
# The write-once copy of a sealed job's outputs, under its directory.
SEALED_ARTIFACTS_DIRNAME = "sealed"
SEAL_LOCK_FILENAME = ".seal.lock"


def default_jobs_dir() -> Path:
    """The root ordinary jobs are created under: `runs/jobs/`."""
    return paths.get_runs_root() / "jobs"


def jobs_dir() -> Path:
    """Return the root new job records are created under, creating it if needed.

    `$TPU_AGENT_SUITE_JOBS_DIR` when set, else `runs/jobs/`. Only creation
    reads this; `load` and `list_jobs` look in every root.
    """
    override = os.environ.get(JOBS_DIR_ENV, "").strip()
    path = (Path(override).expanduser().resolve()
            if override else default_jobs_dir())
    path.mkdir(parents=True, exist_ok=True)
    return path


def job_roots() -> list[Path]:
    """Every root a job record may be under, protected storage first.

    The sealed root comes first so that, for a job id present in both, the
    copy agents cannot write is the one found.
    """
    roots = [paths.get_sealed_jobs_root(), default_jobs_dir()]
    override = os.environ.get(JOBS_DIR_ENV, "").strip()
    if override:
        extra = Path(override).expanduser().resolve()
        if extra not in roots:
            roots.insert(1, extra)
    return roots


# Single path segment: no `/` or `\`, no `.` or `..`, no leading dot.
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_job_id(job_id: str) -> str:
    """Require `job_id` to be a single non-path identifier segment."""
    if not isinstance(job_id, str) or not _JOB_ID_RE.match(job_id):
        raise utils.TpuAgentSuiteError(f"invalid job_id: {job_id!r}")
    return job_id


def job_directory(job_id: str) -> Path:
    """The directory of `job_id`, in whichever root holds its record.

    For a job with no record yet, the directory it would be created in.
    """
    validate_job_id(job_id)
    record = JobRecord.load(job_id)
    return record.directory if record else jobs_dir() / job_id


def utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def timing_extra(
    *,
    admitted_at: str | None = None,
    container_started_at: str | None = None,
    container_finished_at: str | None = None,
) -> dict[str, str]:
    """Non-empty raw cluster-timestamp keys for `JobRecord.extra`.

    Returns only newly observed values so updating `extra` under lock lets the
    latest attempt overwrite prior attempts (e.g. after preemption retry) while
    preserving earlier timestamps when a later poll omits them.
    """
    pairs = (
        ("admitted_at", admitted_at),
        ("container_started_at", container_started_at),
        ("container_finished_at", container_finished_at),
    )
    return {k: v for k, v in pairs if v}


# Statuses a job does not come back from. A record in one of these is left
# alone by later status reads and by cancel.
TERMINAL_STATUSES = frozenset({"COMPLETED", "FAILED", "CANCELLED"})


def new_job_id() -> str:
    """Mint a sortable, collision-resistant job identifier."""
    stamp = datetime.datetime.now(
        datetime.timezone.utc).strftime("%Y%m%d%H%M%S")
    return f"job-{stamp}-{uuid.uuid4().hex[:6]}"


def read_exit_code(path: Path) -> int | None:
    """The exit code a launch wrapper wrote to `path`.

    None while the file is missing; 1 when it cannot be read or holds no
    number, so a mangled file never reads as success.
    """
    if not path.is_file():
        return None
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return 1


class ProcessUnknown(OSError):
    """`ps` could not say whether a process is running; never read as gone."""


def process_info(pid: int) -> tuple[int, str, str] | None:
    """(parent pid, start-time token, name) of a live process, else None.

    The start-time token is opaque, only ever compared with an earlier token
    for the same pid: equal means the same process, and anything else means
    the kernel has since handed the pid to something new. Reads /proc where
    there is one and falls back to `ps` elsewhere (macOS), raising
    ProcessUnknown when `ps` fails rather than calling the process gone.
    """
    if pid <= 0:
        return None
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        raw = ""
    if raw:
        # The name is parenthesized and may hold spaces; after the last ')'
        # come state, ppid, ..., starttime (field 22 of stat).
        fields = raw[raw.rfind(")") + 2:].split()
        if fields[0] == "Z":
            return None
        return int(fields[1]), fields[19], raw[raw.find("(") +
                                               1:raw.rfind(")")]
    if Path("/proc/self").is_dir():
        return None  # /proc is authoritative: no entry, no process.
    try:
        proc = subprocess.run(
            ["ps", "-o", "ppid=,lstart=,comm=", "-p",
             str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProcessUnknown(str(exc)) from exc
    out = proc.stdout.split()
    if proc.returncode and not out:
        return None  # ps found no such pid
    # lstart is always five words: "Thu Sep 24 05:53:38 2026".
    if len(out) < 7:
        raise ProcessUnknown(f"unreadable ps output: {proc.stdout!r}")
    return int(out[0]), " ".join(out[1:6]), " ".join(out[6:])


def process_started(pid: int) -> str | None:
    """The start-time token of a live process, or None (see process_info).

    None too when `ps` cannot tell, leaving later checks to the pid alone.
    """
    try:
        info = process_info(pid)
    except ProcessUnknown:
        return None
    return info[1] if info else None


def process_is_alive(pid: int, started: str | None = None) -> bool:
    """Report whether a submitted process is still running.

    The job is a direct child, so it must be reaped: a zombie still answers
    `kill -0` and would otherwise be reported as running forever. With
    `started`, a pid now running a different process is not alive either --
    that process is not the job, and must not be signalled as though it were.
    """
    try:
        reaped, _ = os.waitpid(pid, os.WNOHANG)
        if reaped == pid:
            return False
    except (ChildProcessError, OSError):
        pass

    try:
        os.kill(pid, 0)
    except OSError:
        return False

    # process_info reads a zombie as not running, as it must be here.
    try:
        info = process_info(pid)
    except ProcessUnknown:
        return True  # `kill -0` found it; unverified, it is judged by pid alone
    return info is not None and started in (None, info[1])


@dataclasses.dataclass
class JobRecord:
    """Metadata a driver persists about one submitted job.

    Drivers write this once at submit time and update it as the job reaches a
    terminal state, so `get_status`, `fetch_logs`, `fetch_artifacts`, and
    `cancel` can recover what they need (remote directory, backend identifiers)
    without re-deriving it.
    """
    job_id: str
    job_name: str = ""
    status: str = "PENDING"
    run_id: str = ""
    backend: str = ""
    pid: int | None = None
    # Start-time token of `pid` (see `process_info`), so a reused pid is not
    # mistaken for the job. None on records written before it was kept.
    pid_started: str | None = None
    start_time: str = dataclasses.field(default_factory=utc_now)
    end_time: str | None = None
    exit_code: int | None = None
    recipe_path: str = ""
    log_path: str = ""
    remote_dir: str = ""
    serve: bool = False
    # The compute profile the job was submitted under, so later commands for
    # it reach its target even after the run switches profile. None on
    # records written before it was kept.
    compute_profile: str | None = None
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        # The root this record lives under. Not a dataclass field: it is
        # where the record was found, not part of it, and must stay out of
        # `asdict` (job.json, `job list --json`). Set by `create` and `load`.
        self._root: Path | None = None

    @property
    def directory(self) -> Path:
        """This job's directory: `<root>/<job_id>/`."""
        return (self._root or jobs_dir()) / self.job_id

    @property
    def is_sealed(self) -> bool:
        """Whether this job lives in protected storage (see the module docstring)."""
        return self._root is not None and self._root == paths.get_sealed_jobs_root(
        )

    @classmethod
    def create(cls,
               job_name: str = "",
               job_id: str | None = None,
               run_id: str = "",
               backend: str = "",
               serve: bool = False,
               **fields: Any) -> JobRecord:
        """Create a record with a fresh id and its on-disk directory."""
        resolved_id = (validate_job_id(job_id)
                       if job_id is not None else new_job_id())
        record = cls(
            job_id=resolved_id,
            job_name=job_name,
            run_id=run_id or "",
            backend=backend,
            serve=serve,
            **fields,
        )
        record._root = jobs_dir()
        (record.directory / "artifacts").mkdir(parents=True, exist_ok=True)
        record.save()
        return record

    @classmethod
    def load(cls, job_id: str) -> JobRecord | None:
        """Load a record by id, or None when it was never written.

        Looks in every root (`job_roots`), protected storage first.
        """
        if not isinstance(job_id, str) or not _JOB_ID_RE.match(job_id):
            return None
        for root in job_roots():
            data = jsonio.load_json_or_empty(root / job_id / "job.json")
            if data and data.get("job_id") == job_id:
                record = cls._from_dict(data)
                record._root = root
                return record
        return None

    @classmethod
    def _from_dict(cls, data: dict[str, Any]) -> JobRecord:
        known = {f.name for f in dataclasses.fields(cls)}
        extra = data.pop("extra", {}) or {}
        extra.update({k: v for k, v in data.items() if k not in known})
        return cls(**{
            k: v
            for k, v in data.items() if k in known
        },
                   extra=extra)

    def save(self) -> None:
        """Persist the record to its job directory."""
        # Atomic, and in the same indent=2 layout job.json has always had.
        jsonio.write_text_atomic(
            self.directory / "job.json",
            json.dumps(dataclasses.asdict(self), indent=2))

    def _reload_in_place(self) -> None:
        """Refresh dataclass fields from `job.json` (caller holds `.seal.lock`)."""
        on_disk = jsonio.load_json_or_empty(self.directory / "job.json")
        if on_disk and on_disk.get("job_id") == self.job_id:
            latest = type(self)._from_dict(on_disk)
            for field in dataclasses.fields(self):
                setattr(self, field.name, getattr(latest, field.name))

    def mark(self,
             status: str,
             exit_code: int | None = None,
             error: str | None = None,
             **extra: Any) -> JobRecord:
        """Record a terminal (or updated) status and persist it.

        `error` and `extra` go in `extra`: once the Job is deleted, the record
        is the only place left to say why it ended. Reloads under the job's
        `.seal.lock` so a stale status refresh cannot clobber concurrent writes
        to `extra` (such as `artifacts_sealed` or renewed GCS token fields) or
        downgrade a terminal status. Unsaved in-memory mutations are discarded
        by the reload, so pass updates via `**extra` (or `save()` before
        sharing the record).
        """
        with utils.path_lock(self.directory / SEAL_LOCK_FILENAME):
            self._reload_in_place()
            if (self.status in TERMINAL_STATUSES
                    and status not in TERMINAL_STATUSES):
                return self
            self.status = status
            if exit_code is not None:
                self.exit_code = exit_code
            if error:
                self.extra["error"] = error
            self.extra.update(extra)
            if status in TERMINAL_STATUSES:
                self.end_time = self.end_time or utc_now()
            self.save()
        return self


def record_live_timing(
    job_id: str,
    *,
    admitted_at: str | None = None,
    container_started_at: str | None = None,
) -> None:
    """Best-effort live cluster timestamp update for a non-terminal job."""
    updates = timing_extra(
        admitted_at=admitted_at,
        container_started_at=container_started_at,
    )
    if not updates:
        return
    record = JobRecord.load(job_id)
    if (record is None or record.status in TERMINAL_STATUSES
            or all(record.extra.get(k) == v for k, v in updates.items())):
        return
    try:
        with utils.path_lock(record.directory / SEAL_LOCK_FILENAME):
            record._reload_in_place()
            if (record.status in TERMINAL_STATUSES or all(
                    record.extra.get(k) == v for k, v in updates.items())):
                return
            record.extra.update(updates)
            record.save()
    except OSError:
        pass


def list_jobs(
    run_id: str | None = None,
    status: str | None = None,
) -> list[JobRecord]:
    """Persisted job records from every root, oldest first, optionally filtered.

    Sealed jobs are included, so the session-end reaper sees them too; an
    id present in more than one root is reported once, from the protected
    copy (`load` resolves it the same way).
    """
    seen: set[str] = set()
    records: list[JobRecord] = []
    for base in job_roots():
        if not base.is_dir():
            continue
        for item in base.iterdir():
            if not item.is_dir() or item.name in seen:
                continue
            record = JobRecord.load(item.name)
            if record is None:
                continue
            seen.add(item.name)
            if run_id and record.run_id != run_id:
                continue
            if status and record.status.upper() != status.upper():
                continue
            records.append(record)

    records.sort(key=lambda r: (r.start_time, r.job_id))
    return records


def _reject_symlinks(job_dir: Path, job_id: str) -> None:
    """Refuse to seal `job_id` when `job_dir` or anything inside it is a symlink."""
    links = ([job_dir] if job_dir.is_symlink() else
             []) + [p for p in job_dir.rglob("*") if p.is_symlink()]
    if links:
        raise utils.TpuAgentSuiteError(
            f"refusing to seal {job_id}: its directory holds "
            f"symlinks ({', '.join(str(p) for p in links[:3])})")


def seal_artifacts(driver: Any, record: JobRecord,
                   dest_dir: Path | None) -> list[Path]:
    """Fetch a sealed job's outputs write-once, optionally copying to `dest_dir`.

    The one place artifact sealing happens, wrapped around any backend's
    `fetch_artifacts`. The first call after the job is terminal -- by the
    backend's own account, `driver.get_status`, never the record's -- fetches
    the outputs and the log into `<job_dir>/sealed/`, records their SHA-256
    digests under `extra["sealed_artifacts"]`, and sets
    `extra["artifacts_sealed"]`. From then on nothing is fetched again: when
    `dest_dir` is provided every call copies from that directory into
    `dest_dir`; when `dest_dir` is `None` (the default for sealed jobs when
    `--out-dir` is omitted), outputs stay sealed without writing an extra
    mutable copy into `runs/<run_id>/artifacts/`.
    Before the job is terminal the outputs are fetched straight to `dest_dir`
    (or skipped when `dest_dir` is `None`) and nothing is recorded, so a
    partial file cannot be sealed; the backend's own terminal status is what
    gates it, so a forged `status` in a record cannot either. A symlink
    anywhere in the job directory refuses the seal: the copy would dereference
    it, and a workload (or anyone who could write there) must not be able to
    seal `campaign.db` under an output's name.
    """
    if dest_dir is not None:
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir = record.directory / SEALED_ARTIFACTS_DIRNAME
    if not record.extra.get("artifacts_sealed"):
        lock_path = record.directory / SEAL_LOCK_FILENAME
        if record.directory.is_symlink() or lock_path.is_symlink():
            _reject_symlinks(record.directory, record.job_id)
        fetch_unsealed = False
        with utils.path_lock(lock_path):
            record = JobRecord.load(record.job_id) or record
            sealed_dir = record.directory / SEALED_ARTIFACTS_DIRNAME
            if not record.extra.get("artifacts_sealed"):
                live = driver.get_status(record.job_id).status
                if live not in TERMINAL_STATUSES:
                    fetch_unsealed = True
                else:
                    _reject_symlinks(record.directory, record.job_id)
                    if sealed_dir.exists():
                        shutil.rmtree(sealed_dir)
                    sealed_dir.mkdir(parents=True, exist_ok=True)
                    deferred_err: errors.NotConfigured | None = None
                    try:
                        driver.fetch_artifacts(record.job_id, sealed_dir)
                    except errors.NotConfigured as exc:
                        cur = JobRecord.load(record.job_id) or record
                        if (exc.error_code == "STAGING_NOT_CONFIGURED"
                                and cur.extra.get("outputs_in_log")):
                            deferred_err = exc
                        else:
                            raise
                    try:
                        _reject_symlinks(record.directory, record.job_id)
                    except utils.TpuAgentSuiteError:
                        shutil.rmtree(sealed_dir, ignore_errors=True)
                        raise
                    log_file = sealed_dir / f"{record.job_id}.log"
                    if not log_file.is_file():
                        try:
                            log_file.write_text(driver.fetch_logs(
                                record.job_id),
                                                encoding="utf-8")
                        except Exception as exc:  # noqa: BLE001 - the outputs still seal
                            print(
                                f"compute: could not seal the log of {record.job_id}: "
                                f"{exc}",
                                file=sys.stderr)
                    # Reload after `driver.get_status` above settled status/exit_code/extra
                    # on disk; saving the caller's pre-status copy would revert job.json.
                    record = JobRecord.load(record.job_id) or record
                    declared = record.extra.get("outputs") or []
                    record.extra["sealed_artifacts"] = {
                        spec["remote"]:
                        utils.compute_digest(sealed_dir / spec["remote"])
                        for spec in declared
                        if (sealed_dir / spec["remote"]).is_file()
                    }
                    record.extra["artifacts_sealed"] = True
                    record.save()
                    if deferred_err is not None:
                        raise deferred_err
        if fetch_unsealed:
            if dest_dir is None:
                return []
            return driver.fetch_artifacts(record.job_id, dest_dir)
    if dest_dir is None:
        return ([
            p for p in sorted(sealed_dir.rglob("*"))
            if p.is_file() and not p.is_symlink()
        ] if sealed_dir.is_dir() else [])
    return copy_tree(sealed_dir, dest_dir)


def copy_tree(source: Path, dest: Path) -> list[Path]:
    """Copy every file under `source` into `dest`, returning the copies.

    Intra-tree hardlinks within `source` are recreated as hardlinks within
    `dest` so mirrored artifact views do not multiply disk usage, while never
    sharing an inode with `source` itself (preserving sealed-store isolation).
    """
    copied: list[Path] = []
    if not source.is_dir():
        return copied
    same = dest.resolve() == source.resolve()
    copied_inodes: dict[tuple[int, int], Path] = {}
    for item in sorted(source.rglob("*")):
        if item.is_symlink() or not item.is_file():
            continue
        target = dest / item.relative_to(source)
        if not same:
            cur = dest
            for part in item.relative_to(source).parts[:-1]:
                cur = cur / part
                if cur.is_symlink() or (cur.exists() and not cur.is_dir()):
                    cur.unlink()
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            elif target.is_symlink() or target.exists():
                target.unlink()
            try:
                st = item.stat()
            except OSError:
                st = None
            key = ((st.st_dev, st.st_ino) if
                   (st is not None and st.st_nlink > 1) else None)
            prior = copied_inodes.get(key) if key is not None else None
            if prior is not None:
                try:
                    os.link(prior, target)
                except OSError:
                    shutil.copy2(item, target)
            else:
                shutil.copy2(item, target)
                if key is not None:
                    copied_inodes[key] = target
        copied.append(target)
    return copied


def serving_jobs(run_id: str) -> list[str]:
    """Ids of a run's live serving jobs -- the ones a session reap leaves."""
    return [
        record.job_id for record in list_jobs(run_id=run_id)
        if record.serve and record.status not in TERMINAL_STATUSES
    ]


def _reap_hc_sweeps(run_id: str) -> tuple[list[str], dict[str, str]]:
    """Best-effort reap of detached `hc` sweep wrappers owned by `run_id`."""
    if not paths.get_campaigns_root().is_dir():
        return [], {}
    try:
        from framework.hc import sweep_runner

        return sweep_runner.reap_run_sweeps(run_id)
    except Exception as exc:  # noqa: BLE001 - never block regular job reaping
        return [], {"hc_sweeps": str(exc)}


def reap_jobs(
    run_id: str,
    driver_resolver: Callable[[str], Any],
    include_serving: bool = False,
) -> tuple[list[str], dict[str, str]]:
    """Cancel every job of `run_id` that is not already over.

    Detached `hc` sweep wrappers and the servers they own are terminated and
    cleaned up first (regardless of `include_serving`) so they cannot launch
    subsequent child jobs while existing jobs are being reaped.

    Each job is cancelled by its own backend's driver, resolved from its job
    id (the record names its backend and profile), so the driver decides
    what cancelling means there
    (process group, Kubernetes Job) and what the record ends
    up saying. Returns the reaped ids (cancelled compute jobs and sweep
    wrappers) and, separately, the ids whose cancel raised with the reason:
    a job the reaper could not stop is the one thing the caller must not be
    left to assume is gone.

    Standalone serving jobs outlive the session that started them, so the
    run-end hook leaves them alone. `include_serving` is for a caller that
    means it -- an explicit `job reap` is a decision to clear the run, and a
    serving job it refused to stop would hold TPU chips with nothing left to
    point at it.
    """
    reaped, failed = _reap_hc_sweeps(run_id)
    for record in list_jobs(run_id=run_id):
        if record.status in TERMINAL_STATUSES:
            continue
        if record.serve and not include_serving:
            continue
        try:
            driver_resolver(record.job_id).cancel(record.job_id)
        except Exception as exc:  # noqa: BLE001 - reported per job
            failed[record.job_id] = str(exc)
            continue
        after = JobRecord.load(record.job_id)
        if after is not None and after.status == "CANCELLED":
            reaped.append(record.job_id)
    return reaped, failed

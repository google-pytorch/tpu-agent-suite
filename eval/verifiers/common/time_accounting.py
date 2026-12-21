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
"""Splits trial wall-clock time using staged compute `job.json` records.

Reads `job.json` files under `$LOGS_DIR/artifacts/jobs/` (with fallbacks for
archived trial layouts) and merges overlapping intervals into wall-clock
buckets:

  total_wall_clock_s == infra_wait_time_s + active_time_s
  active_time_s      == active_breakdown.tpu_execution_time_s
                      + active_breakdown.agent_local_time_s

Writes `$LOGS_DIR/verifier/time_accounting.json` and returns `0.0` when
`infra_wait_ratio > 0.70`, or `1.0` otherwise.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rewardkit import criterion

Span = tuple[float, float]
JobRecord = Mapping[str, Any]

_SUMMARY_RELATIVE_PATH = Path("verifier") / "time_accounting.json"
_INFRA_BOTTLENECK_THRESHOLD = 0.70
_PENDING_STATUSES = frozenset({"PENDING", "QUEUED"})
_CLUSTER_TIMESTAMP_KEYS = (
    "admitted_at",
    "container_started_at",
    "container_finished_at",
)

# Job-record roots in priority order; first root with job.json files wins.
_JOB_ROOT_CANDIDATES: tuple[Path, ...] = (
    Path("artifacts") / "jobs",
    Path("artifacts") / "logs" / "artifacts" / "jobs",
    Path("artifacts") / "tpu_agent_suite_runs" / "jobs",
)


def parse_iso_timestamp(value: Any) -> float | None:
    """Parses an ISO-8601 timestamp string into UTC epoch seconds."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = dt.datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if parsed.year <= 1:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.timestamp()


def merge_spans(spans: Iterable[Span]) -> list[Span]:
    """Merges overlapping or contiguous `(start, end)` intervals."""
    valid = sorted((start, end) for start, end in spans if end > start)
    if not valid:
        return []
    merged = [valid[0]]
    for start, end in valid[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def subtract_spans(base: Iterable[Span],
                   subtract: Iterable[Span]) -> list[Span]:
    """Returns `base` intervals with all intervals in `subtract` removed."""
    current = merge_spans(base)
    for sub_start, sub_end in merge_spans(subtract):
        if not current:
            break
        next_spans: list[Span] = []
        for start, end in current:
            if sub_end <= start or sub_start >= end:
                next_spans.append((start, end))
                continue
            if start < sub_start:
                next_spans.append((start, sub_start))
            if sub_end < end:
                next_spans.append((sub_end, end))
        current = next_spans
    return current


def _clamp_spans(spans: Iterable[Span], low: float, high: float) -> list[Span]:
    clipped = [(max(start, low), min(end, high)) for start, end in spans
               if min(end, high) > max(start, low)]
    return merge_spans(clipped)


def _read_json_file(path: Path) -> dict[str, Any] | None:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _extra(record: JobRecord) -> Mapping[str, Any]:
    extra = record.get("extra")
    return extra if isinstance(extra, Mapping) else {}


def load_job_records(logs_dir: Path) -> list[dict[str, Any]]:
    """Loads `job.json` records from the highest-priority root with files."""
    for rel_root in _JOB_ROOT_CANDIDATES:
        root = logs_dir / rel_root
        if root.is_symlink() or not root.is_dir():
            continue
        records: list[dict[str, Any]] = []
        try:
            entries = sorted(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith(
                    ".") or entry.is_symlink() or not entry.is_dir():
                continue
            record = _read_json_file(entry / "job.json")
            if record is not None:
                records.append(record)
        if records:
            return records
    return []


def _span_from_timestamps(timestamps: Iterable[float]) -> Span | None:
    values = list(timestamps)
    if len(values) < 2:
        return None
    earliest, latest = min(values), max(values)
    return (earliest, latest) if latest > earliest else None


def resolve_wall_clock_bounds(logs_dir: Path,
                              jobs: Sequence[JobRecord]) -> Span | None:
    """Resolves trial `(start_s, end_s)` from result.json, trajectory.json, or jobs."""
    result = _read_json_file(logs_dir / "result.json")
    if result is not None:
        for section in (result.get("agent_execution"), result):
            if not isinstance(section, Mapping):
                continue
            start_s = parse_iso_timestamp(section.get("started_at"))
            end_s = parse_iso_timestamp(section.get("finished_at"))
            if start_s is not None and end_s is not None and end_s > start_s:
                return (start_s, end_s)

    timestamps: list[float] = []
    trajectory = _read_json_file(logs_dir / "agent" / "trajectory.json")
    if trajectory is not None and isinstance(trajectory.get("steps"), list):
        for step in trajectory["steps"]:
            if isinstance(step, Mapping):
                ts = parse_iso_timestamp(step.get("timestamp"))
                if ts is not None:
                    timestamps.append(ts)

    for record in jobs:
        extra = _extra(record)
        for raw_ts in (
                record.get("start_time"),
                record.get("end_time"),
                *(extra.get(key) for key in _CLUSTER_TIMESTAMP_KEYS),
        ):
            ts = parse_iso_timestamp(raw_ts)
            if ts is not None:
                timestamps.append(ts)
    return _span_from_timestamps(timestamps)


def _status(record: JobRecord) -> str:
    raw = record.get("status")
    return raw.strip().upper() if isinstance(raw, str) else ""


def _is_unstarted_job(job: JobRecord) -> bool:
    extra = _extra(job)
    if parse_iso_timestamp(extra.get("container_started_at")) is not None:
        return False
    return (extra.get("never_started") is True
            or _status(job) in _PENDING_STATUSES)


def _has_cluster_timing(tpu_records: Sequence[JobRecord]) -> bool:
    """True when any TPU job has cluster timestamps or none ever started."""
    for record in tpu_records:
        extra = _extra(record)
        status = _status(record)
        if status == "COMPLETED":
            if parse_iso_timestamp(
                    extra.get("container_started_at")) is not None:
                return True
        elif any(
                parse_iso_timestamp(extra.get(key)) is not None
                for key in _CLUSTER_TIMESTAMP_KEYS):
            return True
    # All-unstarted trials cannot have container_started_at, so allow them.
    return all(_is_unstarted_job(record) for record in tpu_records)


def _build_summary(
    *,
    source: str,
    total_wall_clock_s: float = 0.0,
    infra_wait_time_s: float = 0.0,
    tpu_execution_time_s: float = 0.0,
    tpu_job_count: int = 0,
) -> dict[str, Any]:
    # Subtract after rounding so JSON buckets sum exactly.
    total_wall_s = round(max(0.0, total_wall_clock_s), 2)
    infra_s = round(min(total_wall_s, max(0.0, infra_wait_time_s)), 2)
    active_s = round(max(0.0, total_wall_s - infra_s), 2)
    tpu_exec_s = round(min(active_s, max(0.0, tpu_execution_time_s)), 2)
    agent_local_s = round(max(0.0, active_s - tpu_exec_s), 2)
    ratio = round(min(1.0, max(0.0, infra_s / total_wall_s)),
                  4) if total_wall_s > 0.0 else 0.0
    return {
        "source": source,
        "total_wall_clock_s": total_wall_s,
        "infra_wait_time_s": infra_s,
        "active_time_s": active_s,
        "active_breakdown": {
            "tpu_execution_time_s": tpu_exec_s,
            "agent_local_time_s": agent_local_s,
        },
        "infra_wait_ratio": ratio,
        "infra_bottlenecked": ratio > _INFRA_BOTTLENECK_THRESHOLD,
        "tpu_job_count": tpu_job_count,
    }


def summarize_logs_dir(logs_dir: Path) -> dict[str, Any]:
    """Computes wall-clock time accounting from staged `job.json` records."""
    jobs = load_job_records(logs_dir)
    wall_bounds = resolve_wall_clock_bounds(logs_dir, jobs)
    if wall_bounds is None:
        return _build_summary(source="unavailable")

    run_start_s, run_end_s = wall_bounds
    total_wall_s = run_end_s - run_start_s
    if not jobs:
        return _build_summary(source="unavailable",
                              total_wall_clock_s=total_wall_s)

    tpu_records = [
        record for record in jobs if _extra(record).get("cpu_only") is not True
    ]
    if not tpu_records:
        return _build_summary(source="job_json",
                              total_wall_clock_s=total_wall_s)
    if not _has_cluster_timing(tpu_records):
        return _build_summary(
            source="unavailable",
            total_wall_clock_s=total_wall_s,
            tpu_job_count=len(tpu_records),
        )

    pending_spans: list[Span] = []
    running_spans: list[Span] = []
    for record in tpu_records:
        start_s = parse_iso_timestamp(record.get("start_time"))
        if start_s is None:
            continue
        extra = _extra(record)
        status = _status(record)
        end_s = parse_iso_timestamp(record.get("end_time"))
        container_start_s = parse_iso_timestamp(
            extra.get("container_started_at"))
        container_end_s = parse_iso_timestamp(
            extra.get("container_finished_at"))

        # Unfinished jobs extend until trial end.
        resolved_end_s = (container_end_s if container_end_s is not None else
                          (end_s if end_s is not None else run_end_s))
        # Prefer container_started_at over never_started: GKE stamps
        # never_started=True on Kueue deactivation/preemption after running.
        stayed_pending = container_start_s is None and (
            extra.get("never_started") is True
            or status not in ("COMPLETED", "RUNNING", "CANCELLED"))
        if stayed_pending:
            if resolved_end_s > start_s:
                pending_spans.append((start_s, resolved_end_s))
        elif container_start_s is not None:
            if container_start_s > start_s:
                pending_spans.append((start_s, container_start_s))
            if resolved_end_s > container_start_s:
                running_spans.append((container_start_s, resolved_end_s))

    # Running wins over pending so an active TPU job is never billed as wait.
    tpu_spans = _clamp_spans(running_spans, run_start_s, run_end_s)
    tpu_exec_s = sum(end - start for start, end in tpu_spans)
    pending_clamped = _clamp_spans(pending_spans, run_start_s, run_end_s)
    infra_spans = subtract_spans(pending_clamped, tpu_spans)
    infra_s = sum(end - start for start, end in infra_spans)

    return _build_summary(
        source="job_json",
        total_wall_clock_s=total_wall_s,
        infra_wait_time_s=infra_s,
        tpu_execution_time_s=tpu_exec_s,
        tpu_job_count=len(tpu_records),
    )


@criterion(description=(
    "Wall-clock time breakdown from staged compute job.json records separating "
    "cluster infra wait from active time (TPU execution + agent local work)"))
def time_accounting(workspace: Path) -> float:
    """Writes verifier/time_accounting.json; returns 0.0 if >70% infra wait."""
    del workspace
    logs_dir = Path(os.environ.get("LOGS_DIR") or "/logs")
    try:
        summary = summarize_logs_dir(logs_dir)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"time_accounting: unexpected error: {exc}", file=sys.stderr)
        summary = _build_summary(source="unavailable")

    output_path = logs_dir / _SUMMARY_RELATIVE_PATH
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2) + "\n",
                               encoding="utf-8")
    except OSError as exc:
        print(f"time_accounting: could not write {output_path}: {exc}",
              file=sys.stderr)

    breakdown = summary["active_breakdown"]
    print(f"time_accounting: source={summary['source']} "
          f"total={summary['total_wall_clock_s']:.1f}s "
          f"infra_wait={summary['infra_wait_time_s']:.1f}s "
          f"({summary['infra_wait_ratio'] * 100:.1f}%) "
          f"active={summary['active_time_s']:.1f}s "
          f"(tpu_exec={breakdown['tpu_execution_time_s']:.1f}s + "
          f"agent_local={breakdown['agent_local_time_s']:.1f}s)")
    return 0.0 if summary["infra_bottlenecked"] else 1.0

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
"""Shared Cloud Logging access for the diagnostic scripts.

Three properties every diagnostic query needs, and that each script used to
re-implement (or skip):

1. A failed query is never an empty result. `gcloud logging read` exits non-zero
   on PERMISSION_DENIED, an ECP proxy fault or a backend 500; scripts that
   mapped that to `[]` reported "no events" / WORKLOAD_NOT_FOUND for a workload
   they were simply not allowed to see. Failures raise `LoggingQueryError`.
2. Transient faults are retried with backoff; permission faults are not.
3. Workloads are selected by the indexed JobSet pod label rather than a
   `pod_name:"<wl>-"` substring match, which forces a full scan of every
   container log in the window. The substring form remains as a fallback for
   workloads whose pods do not carry the label.

Long windows are split into slices queried concurrently (`read_sliced`), and
truncation is reported per slice so a capped slice cannot hide behind an
uncapped total.
"""

import collections.abc
import concurrent.futures
import datetime
import functools
import json
import os
import pathlib
import re
import subprocess
import sys
import time
from typing import Any, NoReturn

JOBSET_LABEL = "k8s-pod/jobset_sigs_k8s_io/jobset-name"
LWS_LABEL = "k8s-pod/leaderworkerset_sigs_k8s_io/name"
LWS_ALT_LABEL = "k8s-pod/leaderworkerset_sigs_k8s_io/lws-name"
JOB_LABEL = "k8s-pod/batch_kubernetes_io/job-name"
SUPPORTED_WORKLOAD_KINDS = frozenset({
    "jobset",
    "lws",
    "leaderworkerset",
    "job",
    "pod",
})
_TS_FMT = "%Y-%m-%dT%H:%M:%SZ"

# sysexits.h: a script that cannot read the logs exits with one of these, so
# callers can tell "no access" from "looked and found nothing".
EXIT_ACCESS_DENIED = 77  # EX_NOPERM
EXIT_QUERY_FAILED = 75  # EX_TEMPFAIL

_PERMISSION_MARKERS = (
    "PERMISSION_DENIED",
    "does not have permission",
    "Permission denied for all log views",
    "logging.logViews.access",
    "logging.entries.list",
    "TICKET_NOT_OPENED",
    "is closed (See http",
    "UNAUTHENTICATED",
    "Reauthentication required",
    "Unable to read file",  # authorization_token_file removed or expired
)
_INVALID_ARG_MARKERS = (
    "INVALID_ARGUMENT",
    "does not match any log view",
    "view does not exist",
    "bucket does not exist",
)
_TRANSIENT_MARKERS = (
    "ECP Proxy",
    "ECPProxyError",
    "Internal error encountered",
    "'status': 500",
    "'status': 502",
    "'status': 503",
    'status": 500',
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
    "RESOURCE_EXHAUSTED",
    "Quota exceeded",
    "code=429",
    "Too Many Requests",
    "Connection reset",
    "timed out",
)


class LoggingQueryError(Exception):
  """A Cloud Logging query failed; its result is unknown, not empty.

  `kind` is "access" (permission/auth -- retrying will not help), "transient"
  (retries exhausted), "invalid_argument" (bad filter or missing log
  bucket/view), or "error" (anything else).
  """

  def __init__(self, kind: str, message: str):
    super().__init__(message)
    self.kind = kind

  @property
  def exit_code(self) -> int:
    return EXIT_ACCESS_DENIED if self.kind == "access" else EXIT_QUERY_FAILED


def classify_error(stderr: str) -> str:
  text = stderr or ""
  if any(marker in text for marker in _PERMISSION_MARKERS):
    return "access"
  if any(marker in text for marker in _INVALID_ARG_MARKERS):
    return "invalid_argument"
  if any(marker in text for marker in _TRANSIENT_MARKERS):
    return "transient"
  return "error"


def _summarize(stderr: str, limit: int = 300) -> str:
  """First meaningful stderr line, without gcloud's x-google header dump."""
  for line in (stderr or "").splitlines():
    line = line.strip()
    if line and "x-google" not in line:
      return line[:limit]
  return (stderr or "").strip()[:limit]


def run_gcloud_read(
    project_id: str,
    log_filter: str,
    limit: int,
    order: str = "desc",
    fmt: str = "json",
    extra_args: list[str] | None = None,
    retries: int = 3,
    base_delay: float = 2.0,
    timeout: float | None = None,
) -> str:
  """Runs `gcloud logging read` and returns stdout, or raises LoggingQueryError.

  Exit 0 with empty stdout is a genuine empty result. Any non-zero exit is a
  failure, even if some stdout was produced.

  Args:
    project_id: GCP project ID to read from.
    log_filter: Cloud Logging filter.
    limit: Maximum number of entries (`--limit`).
    order: Sort order (`--order`), "asc" or "desc".
    fmt: gcloud output format (`--format`).
    extra_args: Additional gcloud arguments appended verbatim.
    retries: Total attempts; only transient failures are retried.
    base_delay: Initial backoff in seconds, doubled per retry.
    timeout: Per-attempt timeout in seconds; None for no timeout.

  Returns:
    gcloud's stdout.

  Raises:
    LoggingQueryError: gcloud could not be run, was refused, or failed (after
      retries, for transient failures).
  """
  cmd = [
      "gcloud",
      "logging",
      "read",
      log_filter,
      "--project",
      project_id,
      "--limit",
      str(limit),
      "--order",
      order.lower(),
      "--format",
      fmt,
  ] + list(extra_args or [])
  last_err = ""
  for attempt in range(retries):
    try:
      proc = subprocess.run(
          cmd, capture_output=True, text=True, check=False, timeout=timeout
      )
    except subprocess.TimeoutExpired:
      last_err, kind = (
          f"gcloud logging read timed out after {timeout}s",
          "transient",
      )
    except OSError as exc:
      raise LoggingQueryError("error", f"cannot run gcloud: {exc}") from exc
    else:
      if proc.returncode == 0:
        return proc.stdout
      last_err = proc.stderr
      kind = classify_error(proc.stderr)
    if kind != "transient" or attempt == retries - 1:
      raise LoggingQueryError(kind, _summarize(last_err))
    time.sleep(base_delay * (2**attempt))
  raise LoggingQueryError("transient", _summarize(last_err))


def read_entries(
    project_id: str, log_filter: str, limit: int, order: str = "desc", **kwargs
) -> list[dict[str, Any]]:
  """Reads log entries as parsed JSON via `run_gcloud_read`.

  Args:
    project_id: GCP project ID to read from.
    log_filter: Cloud Logging filter.
    limit: Maximum number of entries.
    order: Sort order, "asc" or "desc".
    **kwargs: Passed through to `run_gcloud_read`.

  Returns:
    The entries; an empty list when the query matched nothing.
  """
  out = run_gcloud_read(project_id, log_filter, limit, order, "json", **kwargs)
  return json.loads(out) if out.strip() else []


def preflight(project_id: str, extra_args: list[str] | None = None) -> None:
  """Fails fast if the project's logs cannot be read at all.

  A one-minute window keeps this cheap; it is the permission check, not the
  data, that matters. Without it a long run discovers an expired token only
  after it has already written partial results.

  Args:
    project_id: GCP project ID whose logs must be readable.
    extra_args: Optional view/bucket gcloud flags (--bucket/--location/--view).

  Raises:
    LoggingQueryError: the probe query was refused or failed.
  """
  # An explicit recent window, not --freshness: gcloud ignores --freshness
  # whenever the filter carries its own timestamp clause, which turned a
  # one-minute probe into a scan of the project's whole retention.
  since = fmt_ts(
      datetime.datetime.now(datetime.timezone.utc)
      - datetime.timedelta(minutes=5)
  )
  run_gcloud_read(
      project_id,
      f'timestamp>="{since}"',
      1,
      extra_args=extra_args,
      retries=2,
      fmt="value(timestamp)",
      timeout=120,
  )


def substring_selector(workload: str) -> str:
  _, clean_name = parse_workload_spec(workload)
  return f'resource.labels.pod_name:"{clean_name}-"'


def label_selector(workload: str) -> str:
  _, clean_name = parse_workload_spec(workload)
  return f'labels."{JOBSET_LABEL}"="{clean_name}"'


def lws_label_selector(workload: str) -> str:
  """Builds a Cloud Logging label selector for a LeaderWorkerSet workload.

  Args:
    workload: Workload identifier (plain name or `<kind>:<name>` specifier).

  Returns:
    A Cloud Logging filter clause matching either `LWS_LABEL` or
    `LWS_ALT_LABEL` against the normalized workload name.
  """
  _, clean_name = parse_workload_spec(workload)
  return (
      f'(labels."{LWS_LABEL}"="{clean_name}" OR '
      f'labels."{LWS_ALT_LABEL}"="{clean_name}")'
  )


def job_label_selector(workload: str) -> str:
  """Builds a Cloud Logging label selector for a Kubernetes Job workload.

  Args:
    workload: Workload identifier (plain name or `<kind>:<name>` specifier).

  Returns:
    A Cloud Logging filter clause matching `JOB_LABEL` against the normalized
    workload name.
  """
  _, clean_name = parse_workload_spec(workload)
  return f'labels."{JOB_LABEL}"="{clean_name}"'


def parse_workload_spec(
    workload: str, default_kind: str = ""
) -> tuple[str, str]:
  """Parses a `<kind>:<name>` workload specifier or plain workload name.

  Args:
    workload: Workload identifier, optionally prefixed with `<kind>:` where
      `<kind>` is one of `jobset`, `lws`, `leaderworkerset`, `job`, or `pod`.
    default_kind: Optional default kind when `workload` has no `<kind>:` prefix.

  Returns:
    A `(kind, name)` tuple where `kind` is normalized lowercase (or `""` if
    unspecified) and `name` is the stripped workload name.

  Raises:
    ValueError: If a `<kind>:<name>` prefix uses an unsupported kind or empty
      name.
  """
  raw = (workload or "").strip()
  norm_default = default_kind.strip().lower() if default_kind else ""
  if norm_default == "leaderworkerset":
    norm_default = "lws"
  if ":" in raw:
    kind_part, _, name_part = raw.partition(":")
    kind = kind_part.strip().lower()
    name = name_part.strip()
    if kind not in SUPPORTED_WORKLOAD_KINDS or not name:
      supported = ", ".join(sorted(SUPPORTED_WORKLOAD_KINDS))
      raise ValueError(
          f"Invalid workload specifier {workload!r}; expected <kind>:<name> "
          f"with kind one of {supported}."
      )
    if kind == "leaderworkerset":
      kind = "lws"
    return kind, name
  if norm_default and norm_default not in SUPPORTED_WORKLOAD_KINDS:
    supported = ", ".join(sorted(SUPPORTED_WORKLOAD_KINDS))
    raise ValueError(
        f"Invalid workload_kind {default_kind!r}; expected one of {supported}."
    )
  return norm_default, raw


def scope_clauses(cluster: str = "", namespace: str = "") -> list[str]:
  """Exact resource-label clauses; these are indexed and narrow every scan."""
  clauses = []
  if cluster:
    clauses.append(f'resource.labels.cluster_name="{cluster}"')
  if namespace:
    clauses.append(f'resource.labels.namespace_name="{namespace}"')
  return clauses


def time_clause(start: str, end: str, end_inclusive: bool = True) -> str:
  """Returns a Cloud Logging timestamp filter for [start, end] or [start, end).

  Args:
    start: Window start (RFC3339), always inclusive.
    end: Window end (RFC3339).
    end_inclusive: Whether `end` itself is included. Adjacent slices use an
      exclusive end so an entry exactly on a shared boundary is read once.

  Returns:
    The filter clause.
  """
  parts = []
  if start:
    parts.append(f'timestamp>="{start}"')
  if end:
    op = "<=" if end_inclusive else "<"
    parts.append(f'timestamp{op}"{end}"')
  return " AND ".join(parts)


def choose_workload_selector(
    project_id: str,
    workload: str,
    start: str,
    end: str,
    cluster: str = "",
    namespace: str = "",
    workload_kind: str = "",
    timeout: float | None = 60.0,
) -> tuple[str, str]:
  """Returns (selector_clause, mode) for JobSet, LWS, Job, or Pod workloads.

  Probes the indexed pod label first (limit 1, cheap when it matches), then
  the indexed LeaderWorkerSet label for serving/inference workloads. Only if
  neither label matches does it fall back to the substring scan -- a workload
  not launched with that controller has no such label, and silently querying a
  label nobody carries would return a false negative.

  Args:
    project_id: GCP project identifier.
    workload: Name of workload to probe, or `<kind>:<name>` specifier.
    start: Start timestamp in UTC ISO format.
    end: End timestamp in UTC ISO format.
    cluster: Optional GKE cluster name filter.
    namespace: Optional Kubernetes namespace filter.
    workload_kind: Optional workload kind (`jobset`, `lws`, `job`, `pod`).
    timeout: Probe timeout in seconds (defaults to 60s to avoid hangs).

  Returns:
    Tuple of (filter_clause, selector_mode).
  """
  kind, clean_name = parse_workload_spec(workload, default_kind=workload_kind)
  if kind == "pod":
    return substring_selector(clean_name), "substring"

  scope = scope_clauses(cluster, namespace)
  time_filter = time_clause(start, end)

  if kind == "lws":
    candidates = [(lws_label_selector(clean_name), "lws_label")]
  elif kind == "job":
    candidates = [(job_label_selector(clean_name), "job_label")]
  elif kind == "jobset" and workload_kind == "jobset":
    candidates = [(label_selector(clean_name), "label")]
  else:
    candidates = [
        (label_selector(clean_name), "label"),
        (lws_label_selector(clean_name), "lws_label"),
    ]

  for cand_selector, cand_mode in candidates:
    parts = ['resource.type="k8s_container"', cand_selector] + scope
    if time_filter:
      parts.append(time_filter)
    probe = " AND ".join(parts)
    if run_gcloud_read(
        project_id, probe, 1, fmt="value(timestamp)", timeout=timeout
    ).strip():
      return cand_selector, cand_mode
  return substring_selector(clean_name), "substring"


_TS_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(\.\d+)?(Z|[+-]\d{2}:?\d{2})?"
)


def parse_ts(value: str) -> datetime.datetime:
  """Parses an RFC3339 timestamp into an aware UTC datetime.

  Keeps fractional seconds (Cloud Logging emits up to nanoseconds; precision
  beyond microseconds is truncated) and honours non-UTC offsets. A timestamp
  without an offset is taken as UTC.

  Args:
    value: The timestamp string.

  Returns:
    The timestamp converted to UTC.

  Raises:
    ValueError: `value` does not start with an RFC3339 timestamp.
  """
  match = _TS_RE.match(value.strip())
  if not match:
    raise ValueError(f"unparseable timestamp: {value!r}")
  base, frac, offset = match.groups()
  frac = (frac or "")[:7]  # The dot plus at most 6 digits.
  if not offset or offset == "Z":
    offset = "+00:00"
  elif ":" not in offset:
    offset = offset[:3] + ":" + offset[3:]
  dt = datetime.datetime.fromisoformat(base + frac + offset)
  return dt.astimezone(datetime.timezone.utc)


def fmt_ts(dt: datetime.datetime) -> str:
  return dt.astimezone(datetime.timezone.utc).strftime(_TS_FMT)


def split_window(
    start: str, end: str, slice_minutes: int
) -> collections.abc.Iterator[tuple[str, str]]:
  """Splits [start, end] time range into smaller minute intervals.

  Args:
    start: Beginning timestamp ISO string.
    end: Ending timestamp ISO string.
    slice_minutes: Duration of each slice in minutes.

  Yields:
    Tuples of (slice_start, slice_end) formatted timestamp strings.
  """
  start_ts, end_ts = parse_ts(start), parse_ts(end)
  if slice_minutes <= 0 or end_ts <= start_ts:
    yield start, end
    return
  step = datetime.timedelta(minutes=slice_minutes)
  cursor = start_ts
  while cursor < end_ts:
    next_cursor = min(cursor + step, end_ts)
    # The outer bounds are the caller's strings, so sub-second precision on
    # `start` / `end` is never truncated away.
    yield (
        start if cursor == start_ts else fmt_ts(cursor),
        end if next_cursor == end_ts else fmt_ts(next_cursor),
    )
    cursor = next_cursor


def _read_one_slice(
    indexed_window: tuple[int, tuple[str, str]],
    *,
    project_id: str,
    base_filter: str,
    limit_per_slice: int,
    order: str,
    last: int,
    read_kwargs: dict[str, Any],
) -> tuple[tuple[str, str], list[dict[str, Any]]]:
  """Reads one (index, window) slice for `read_sliced`.

  Args:
    indexed_window: (index, (slice_start, slice_end)) from `enumerate`.
    project_id: GCP project identifier.
    base_filter: Logging query filter expression.
    limit_per_slice: Maximum log entries per slice.
    order: Direction of results ("asc" or "desc").
    last: Index of the final slice, the only one that includes its end.
    read_kwargs: Additional keyword arguments passed to read_entries.

  Returns:
    The slice window and the entries read for it.
  """
  index, window = indexed_window
  # Only the final slice includes its end: slices share boundaries.
  clause = time_clause(window[0], window[1], end_inclusive=index == last)
  slice_filter = f"({base_filter}) AND {clause}"
  rows = read_entries(
      project_id, slice_filter, limit_per_slice, order, **read_kwargs
  )
  return window, rows


def read_sliced(
    project_id: str,
    base_filter: str,
    start: str,
    end: str,
    slice_minutes: int,
    limit_per_slice: int,
    max_workers: int = 8,
    order: str = "asc",
    **kwargs,
) -> dict[str, Any]:
  """Reads [start, end] as concurrent slices and merges them in time order.

  Args:
    project_id: GCP project identifier.
    base_filter: Logging query filter expression.
    start: Start timestamp string.
    end: End timestamp string.
    slice_minutes: Minute granularity per query slice.
    limit_per_slice: Maximum log entries per slice.
    max_workers: Concurrency thread pool limit.
    order: Direction of results ("asc" or "desc").
    **kwargs: Additional keyword arguments passed to read_entries.

  Returns:
    Dictionary containing combined log entries and slicing status summary.
  """
  windows = list(split_window(start, end, slice_minutes))
  read_one_slice = functools.partial(
      _read_one_slice,
      project_id=project_id,
      base_filter=base_filter,
      limit_per_slice=limit_per_slice,
      order=order,
      last=len(windows) - 1,
      read_kwargs=kwargs,
  )
  slices, entries = [], []
  with concurrent.futures.ThreadPoolExecutor(
      max_workers=max(1, min(max_workers, len(windows)))
  ) as pool:
    try:
      for (slice_start, slice_end), rows in pool.map(
          read_one_slice, enumerate(windows)
      ):
        slices.append({
            "start": slice_start,
            "end": slice_end,
            "count": len(rows),
            "truncated": len(rows) >= limit_per_slice,
        })
        entries.extend(rows)
    except LoggingQueryError:
      # Don't let the pool's exit wait for every queued slice (and its retry
      # back-off) before the caller can report the failure.
      pool.shutdown(wait=False, cancel_futures=True)
      raise
  entries.sort(
      key=lambda entry: entry.get("timestamp", ""),
      reverse=order.lower() == "desc",
  )
  slices.sort(key=lambda slice_info: slice_info["start"])
  return {
      "entries": entries,
      "slices": slices,
      "truncated": any(slice_info["truncated"] for slice_info in slices),
  }


def resolve_scratch_path(path_or_default: str) -> str:
  """Resolves output paths within `WIKI_SCRATCH_DIR` when set."""
  if not path_or_default:
    return path_or_default
  env_scratch = os.environ.get("WIKI_SCRATCH_DIR", "").strip()
  if not env_scratch:
    return path_or_default
  scratch_root = pathlib.Path(env_scratch).resolve()
  if os.path.isabs(path_or_default):
    candidate = pathlib.Path(path_or_default).resolve()
  else:
    norm = path_or_default.replace("\\", "/")
    if norm in ("scratch", "_wiki/scratch"):
      return str(scratch_root)
    rel = norm
    for prefix in ("_wiki/scratch/", "scratch/"):
      if norm.startswith(prefix):
        rel = norm[len(prefix) :]
        break
    candidate = (scratch_root / rel).resolve()
  try:
    candidate.relative_to(scratch_root)
  except ValueError as exc:
    raise ValueError(
        f"Path escapes scratch directory: {path_or_default!r}"
    ) from exc
  return str(candidate)


def fail(exc: LoggingQueryError, context: str = "") -> NoReturn:
  """Prints a machine-readable failure record and exits with its code."""
  status = "ACCESS_DENIED" if exc.kind == "access" else "QUERY_FAILED"
  record = {"status": status, "error_kind": exc.kind, "error": str(exc)}
  if context:
    record["context"] = context
  if exc.kind == "access":
    record["hint"] = (
        "Cloud Logging access was refused. Verify IAM permissions "
        "(roles/logging.viewer / logging.logViews.access or "
        "roles/logging.privateLogViewer for data-access views), refresh "
        "credentials or the access justification, and re-run."
    )
  elif exc.kind == "invalid_argument":
    record["hint"] = (
        "Cloud Logging rejected the query arguments (INVALID_ARGUMENT). "
        "Verify --bucket/--location/--view flags are valid and coupled, or "
        "re-run against the default _Default log view."
    )
  print(json.dumps(record, indent=2))
  print(
      f"\n--- SUMMARY REPORT (summary_fields) ---\nstatus: {status}",
      file=sys.stderr,
  )
  sys.exit(exc.exit_code)

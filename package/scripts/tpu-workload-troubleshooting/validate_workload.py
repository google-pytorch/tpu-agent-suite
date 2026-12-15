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
"""Workload Pre-flight Validation Tool.

Verifies if a workload initialized, failed startup, or was never
submitted.
"""

import argparse
import concurrent.futures
import datetime
import importlib
import json
import os
import re
import subprocess
import sys
from typing import Any

if __package__:
  log_query = importlib.import_module(".log_query", __package__)
  _pull_mod = importlib.import_module(".pull_and_format_logs", __package__)
else:
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  log_query = importlib.import_module("log_query")
  _pull_mod = importlib.import_module("pull_and_format_logs")
execute_logging_query = _pull_mod.execute_logging_query

_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_CONTAINER_LOG_RETENTION = datetime.timedelta(days=30)
_LARGE_RANGE_THRESHOLD = datetime.timedelta(days=35)
_PROBE_CHUNK_SIZE = datetime.timedelta(days=14)
_CLUSTER_GAP_THRESHOLD = datetime.timedelta(days=7)
_POD_SUFFIX_RE = re.compile(r"-[a-z0-9]{5}$")
_COLOCATED_PYTHON_REPO = (
    "us-docker.pkg.dev/cloud-tpu-v2-images/pathways/colocated_python_server"
)
_UNPUBLISHED_COLOCATED_JAX_TAGS = ("jax-0.5.0", "jax-0.5.1", "jax-0.5.2")


def _str_to_bool(val: Any) -> bool:
  if isinstance(val, bool):
    return val
  return str(val).strip().lower() in ("1", "true", "yes", "y")


def _extract_pod_spec_images(
    audit_logs: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]], list[str]]:
  """Extracts images, native-sidecar initContainers, and event errors."""
  images: list[str] = []
  native_sidecars: list[dict[str, Any]] = []
  event_errors: list[str] = []
  seen_images: set[str] = set()

  def _walk_pod_spec(pod_spec: Any) -> None:
    if not isinstance(pod_spec, dict):
      return
    for init_c in pod_spec.get("initContainers") or []:
      if not isinstance(init_c, dict):
        continue
      img = str(init_c.get("image") or "").strip()
      if img and img not in seen_images:
        seen_images.add(img)
        images.append(img)
      if str(init_c.get("restartPolicy") or "") == "Always":
        native_sidecars.append({
            "name": str(init_c.get("name") or ""),
            "image": img,
            "restartPolicy": "Always",
        })
    for c in pod_spec.get("containers") or []:
      if not isinstance(c, dict):
        continue
      img = str(c.get("image") or "").strip()
      if img and img not in seen_images:
        seen_images.add(img)
        images.append(img)

  for entry in audit_logs:
    proto = entry.get("protoPayload") or {}
    req = proto.get("request") or {}
    spec = req.get("spec") if isinstance(req, dict) else {}
    if isinstance(spec, dict):
      _walk_pod_spec(spec)
      template_spec = (spec.get("template") or {}).get("spec")
      _walk_pod_spec(template_spec)
      for replicated in spec.get("replicatedJobs") or []:
        if isinstance(replicated, dict):
          rj_tmpl = (replicated.get("template") or {}).get("spec") or {}
          if isinstance(rj_tmpl, dict):
            _walk_pod_spec((rj_tmpl.get("template") or {}).get("spec"))
      for worker_spec in spec.get("workers") or []:
        if isinstance(worker_spec, dict):
          _walk_pod_spec((worker_spec.get("template") or {}).get("spec"))
    payload = entry.get("payload") or entry.get("jsonPayload") or {}
    if isinstance(payload, dict):
      reason = str(payload.get("reason") or "")
      msg = str(payload.get("message") or "")
      if (
          reason in (
              "Failed",
              "ErrImagePull",
              "ImagePullBackOff",
              "FailedScheduling",
              "FailedMount",
          )
          or "ImagePull" in msg
      ):
        text = f"[{reason}] {msg}" if reason else msg
        if text and text not in event_errors:
          event_errors.append(text)
  return images, native_sidecars, event_errors


def _check_single_artifact_image(
    image: str, timeout_seconds: float
) -> dict[str, Any]:
  """Checks whether a container image exists in Artifact Registry."""
  if "pkg.dev/" not in image:
    return {"image": image, "status": "SKIPPED_NON_ARTIFACT_REGISTRY"}
  # Strip @sha256:... or :tag to query repository/package.
  repo_ref = image.split("@", 1)[0]
  tag = ""
  last_segment = repo_ref.rsplit("/", 1)[-1]
  if ":" in last_segment:
    repo_base, tag = repo_ref.rsplit(":", 1)
  else:
    repo_base = repo_ref
  cmd = [
      "gcloud",
      "artifacts",
      "docker",
      "tags",
      "list",
      repo_base,
      "--format=json",
  ]

  def _run_ar_query(
      filter_expr: str | None,
  ) -> tuple[int, list[Any], str, str]:
    run_cmd = list(cmd)
    if filter_expr:
      run_cmd.extend(["--filter", filter_expr])
    try:
      proc = subprocess.run(
          run_cmd,
          capture_output=True,
          text=True,
          timeout=min(30.0, max(5.0, float(timeout_seconds))),
          check=False,
      )
    except (OSError, subprocess.SubprocessError) as exc:
      return -1, [], "CHECK_ERROR", str(exc)
    if proc.returncode != 0:
      return (
          proc.returncode,
          [],
          "NOT_FOUND_OR_DENIED",
          (proc.stderr or proc.stdout).strip()[:300],
      )
    try:
      parsed = json.loads(proc.stdout or "[]")
    except ValueError:
      parsed = []
    return 0, parsed if isinstance(parsed, list) else [], "", ""

  if tag:
    rc, tags_data, err_status, err_detail = _run_ar_query(f"tag~/{tag}$")
    if rc != 0 or not tags_data:
      fb_rc, fb_data, fb_status, fb_detail = _run_ar_query(None)
      if fb_rc == 0:
        rc, tags_data, err_status, err_detail = fb_rc, fb_data, "", ""
      elif rc != 0:
        err_status = fb_status or err_status
        err_detail = fb_detail or err_detail
  else:
    rc, tags_data, err_status, err_detail = _run_ar_query(None)

  if rc != 0:
    return {"image": image, "status": err_status, "detail": err_detail}
  if tag:
    found = any(
        isinstance(item, dict) and str(item.get("tag", "")).endswith(f"/{tag}")
        for item in tags_data
    )
    return {
        "image": image,
        "tag": tag,
        "status": "FOUND" if found else "TAG_NOT_FOUND",
    }
  return {"image": image, "status": "FOUND" if tags_data else "EMPTY"}


def _inspect_colocated_python_server_tags(
    timeout_seconds: float,
) -> dict[str, Any]:
  """Checks us-docker.pkg.dev/cloud-tpu-v2-images/pathways/colocated_python_server tags."""
  cmd = [
      "gcloud",
      "artifacts",
      "docker",
      "tags",
      "list",
      _COLOCATED_PYTHON_REPO,
      "--format=json",
  ]
  published_tags: list[str] = []
  try:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=min(30.0, max(5.0, float(timeout_seconds))),
        check=False,
    )
    if proc.returncode == 0:
      parsed = json.loads(proc.stdout or "[]")
      if isinstance(parsed, list):
        for item in parsed:
          if isinstance(item, dict):
            raw_tag = str(item.get("tag") or "")
            short_tag = raw_tag.rsplit("/", 1)[-1] if raw_tag else ""
            if short_tag and short_tag not in published_tags:
              published_tags.append(short_tag)
  except (OSError, subprocess.SubprocessError, ValueError):
    pass

  jax_05_tags = sorted(t for t in published_tags if t.startswith("jax-0.5."))
  earliest_jax_05 = jax_05_tags[0] if jax_05_tags else "jax-0.5.3"
  missing_tags = [
      t for t in _UNPUBLISHED_COLOCATED_JAX_TAGS if t not in published_tags
  ]
  return {
      "repository": _COLOCATED_PYTHON_REPO,
      "unpublished_tags": missing_tags,
      "earliest_jax_0_5_tag": earliest_jax_05,
      "published_jax_0_5_tags": jax_05_tags,
      "symptom": "manifest unknown / ErrImagePull / ImagePullBackOff",
      "finding": (
          f"In {_COLOCATED_PYTHON_REPO}, tags {', '.join(missing_tags)} were "
          "never published (the earliest published jax-0.5.x tag is "
          f"`{earliest_jax_05}`). Copying `{_COLOCATED_PYTHON_REPO}:jax-0.5.1` "
          "(or `jax-0.5.0` / `jax-0.5.2`) from public documentation causes "
          "`manifest unknown` / `ErrImagePull` / `ImagePullBackOff`. Switch "
          f"to `{_COLOCATED_PYTHON_REPO}:{earliest_jax_05}` (or a published "
          "tag matching your JAX version)."
      ),
  }


def _located(log: dict[str, Any], project: str) -> dict[str, Any]:
  res_labels = log.get("resource", {}).get("labels", {})
  return {
      "cluster_name": res_labels.get("cluster_name"),
      "location": res_labels.get("location"),
      "namespace_name": res_labels.get("namespace_name", "default"),
      "project_id": res_labels.get("project_id", project),
  }


def _candidate_workload_names(clean_name: str) -> list[str]:
  """Returns [clean_name] plus parent controller prefix if 5-char pod suffix."""
  names = [clean_name]
  if _POD_SUFFIX_RE.search(clean_name):
    parent = clean_name[:-6]
    if parent and parent not in names:
      names.append(parent)
  return names


def _build_audit_and_event_query(
    project: str,
    workload: str,
    start: str,
    end: str,
    cluster: str = "",
    namespace: str = "",
) -> str:
  """Builds combined cloudaudit activity + k8s_cluster event filter."""
  _, clean_name = log_query.parse_workload_spec(workload)
  names = _candidate_workload_names(clean_name)
  scope = log_query.scope_clauses(cluster, namespace)
  scope_suffix = f' AND {" AND ".join(scope)}' if scope else ""
  time_part = log_query.time_clause(start, end)
  time_suffix = f" AND {time_part}" if time_part else ""
  audit_name_clauses: list[str] = []
  event_name_clauses: list[str] = []
  for name in names:
    audit_name_clauses.extend([
        f'protoPayload.resourceName:"{name}"',
        f'protoPayload.request.metadata.generateName:"{name}"',
        f'protoPayload.request.metadata.name:"{name}"',
    ])
    event_name_clauses.extend([
        f'jsonPayload.involvedObject.name:"{name}"',
        f'jsonPayload.regarding.name:"{name}"',
    ])
  return (
      f'((logName="projects/{project}/logs/'
      'cloudaudit.googleapis.com%2Factivity" '
      'AND (protoPayload.methodName:"io.k8s.core.v1.pods.create" OR '
      'protoPayload.methodName:"io.k8s.batch.v1.jobs.create" OR '
      'protoPayload.methodName:"jobsets.create" OR '
      'protoPayload.methodName:"pathwaysjobs.create") '
      f'AND ({" OR ".join(audit_name_clauses)})) OR '
      '(resource.type="k8s_cluster" AND '
      f'({" OR ".join(event_name_clauses)})'
      f"{scope_suffix}))"
      f"{time_suffix}"
  )


def _active_windows_time_clause(active_windows: list[dict[str, str]]) -> str:
  """Builds a Cloud Logging timestamp clause covering active_windows."""
  clauses = []
  for win in active_windows:
    tc = log_query.time_clause(win["start"], win["end"])
    if tc:
      clauses.append(f"({tc})" if len(active_windows) > 1 else tc)
  if not clauses:
    return ""
  if len(clauses) == 1:
    return clauses[0]
  return "(" + " OR ".join(clauses) + ")"


def _cluster_active_windows(
    timestamps: list[datetime.datetime],
    range_start: datetime.datetime,
    range_end: datetime.datetime,
) -> list[dict[str, str]]:
  """Clusters discovered timestamps into merged [first-2h, last+48h] windows."""
  if not timestamps:
    return []
  ordered = sorted(timestamps)
  clusters: list[tuple[datetime.datetime, datetime.datetime]] = []
  cur_first = ordered[0]
  cur_last = ordered[0]
  for ts in ordered[1:]:
    if ts - cur_last <= _CLUSTER_GAP_THRESHOLD:
      cur_last = ts
    else:
      clusters.append((cur_first, cur_last))
      cur_first = ts
      cur_last = ts
  clusters.append((cur_first, cur_last))

  expanded: list[tuple[datetime.datetime, datetime.datetime]] = []
  for c_first, c_last in clusters:
    w_start = max(range_start, c_first - datetime.timedelta(hours=2))
    w_end = min(range_end, c_last + datetime.timedelta(hours=48))
    if expanded and w_start <= expanded[-1][1]:
      prev_s, prev_e = expanded[-1]
      expanded[-1] = (prev_s, max(prev_e, w_end))
    else:
      expanded.append((w_start, w_end))
  return [
      {"start": log_query.fmt_ts(s), "end": log_query.fmt_ts(e)}
      for s, e in expanded
  ]


def _discover_active_windows(
    project: str,
    workload: str,
    start: str,
    end: str,
    cluster: str = "",
    namespace: str = "",
    max_concurrent_workers: int = 8,
    timeout_seconds: float = 90.0,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
  """Two-stage fast active-window discovery for >35d ranges.

  Runs:
    (a) Stage 1: cloudaudit activity + k8s_cluster events across [start, end]
        (limit=100, order=asc). If timestamps are found, returns immediately
        without launching chunked k8s_container probes.
    (b) Stage 2 fallback: 14-day k8s_container probes (limit=1, order=asc) in
        parallel via ThreadPoolExecutor, followed by DESC limit=1 on hit chunks
        to bound each active run's end timestamp.

  Args:
    project: GCP project ID to query in Cloud Logging.
    workload: Workload identifier or kind-prefixed spec (e.g. "jobset:foo").
    start: Inclusive ISO-8601 UTC start timestamp of the search window.
    end: Inclusive ISO-8601 UTC end timestamp of the search window.
    cluster: Optional GKE cluster name filter.
    namespace: Optional Kubernetes namespace filter.
    max_concurrent_workers: Maximum parallel worker threads for Stage 2 probes.
    timeout_seconds: Per-query timeout in seconds for Cloud Logging calls.

  Returns:
    Tuple of (active_windows, audit_and_event_logs).
  """
  start_dt = log_query.parse_ts(start)
  end_dt = log_query.parse_ts(end)
  kind, clean_name = log_query.parse_workload_spec(workload)
  if kind == "pod":
    probe_selector = (
        f'(resource.labels.pod_name="{clean_name}" OR '
        f'resource.labels.pod_name:"{clean_name}-")'
    )
  else:
    if kind == "lws":
      lbl = log_query.lws_label_selector(clean_name)
    elif kind == "job":
      lbl = log_query.job_label_selector(clean_name)
    else:
      lbl = log_query.label_selector(clean_name)
    probe_selector = f"({lbl} OR {log_query.substring_selector(clean_name)})"

  audit_q = _build_audit_and_event_query(
      project, workload, start, end, cluster=cluster, namespace=namespace
  )
  timestamps: list[datetime.datetime] = []
  audit_logs: list[dict[str, Any]] = []
  errors: list[log_query.LoggingQueryError] = []

  try:
    audit_logs = (
        execute_logging_query(
            project_id=project,
            query_filter=audit_q,
            limit=100,
            order="asc",
            timeout=min(45.0, float(timeout_seconds)),
        )
        or []
    )
  except log_query.LoggingQueryError as exc:
    if exc.exit_code == log_query.EXIT_ACCESS_DENIED:
      raise
    errors.append(exc)

  if len(audit_logs) >= 100:
    try:
      desc_logs = (
          execute_logging_query(
              project_id=project,
              query_filter=audit_q,
              limit=100,
              order="desc",
              timeout=min(45.0, float(timeout_seconds)),
          )
          or []
      )
      audit_logs.extend(desc_logs)
    except log_query.LoggingQueryError as exc:
      if exc.exit_code == log_query.EXIT_ACCESS_DENIED:
        raise
      errors.append(exc)

  for entry in audit_logs:
    ts_str = entry.get("timestamp", "")
    if ts_str:
      try:
        timestamps.append(log_query.parse_ts(ts_str))
      except ValueError:
        pass

  if timestamps:
    return (
        _cluster_active_windows(sorted(set(timestamps)), start_dt, end_dt),
        audit_logs,
    )

  chunks: list[tuple[str, str]] = []
  cur = start_dt
  while cur < end_dt:
    nxt = min(cur + _PROBE_CHUNK_SIZE, end_dt)
    chunks.append((log_query.fmt_ts(cur), log_query.fmt_ts(nxt)))
    cur = nxt

  scope = log_query.scope_clauses(cluster, namespace)

  def _probe_chunk(
      c_start: str, c_end: str, order: str = "asc"
  ) -> list[dict[str, Any]]:
    parts = ['resource.type="k8s_container"', probe_selector] + scope
    parts.append(log_query.time_clause(c_start, c_end))
    return execute_logging_query(
        project_id=project,
        query_filter=" AND ".join(parts),
        limit=1,
        order=order,
        timeout=min(30.0, float(timeout_seconds)),
    )

  workers = max(1, int(max_concurrent_workers or 8))
  hit_chunks: list[tuple[str, str]] = []

  with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
    chunk_futs = [
        (c_start, c_end, pool.submit(_probe_chunk, c_start, c_end, "asc"))
        for c_start, c_end in chunks
    ]
    for c_start, c_end, fut in chunk_futs:
      try:
        rows = fut.result() or []
      except log_query.LoggingQueryError as exc:
        if exc.exit_code == log_query.EXIT_ACCESS_DENIED:
          raise
        errors.append(exc)
        continue
      if rows:
        hit_chunks.append((c_start, c_end))
        for row in rows:
          ts_str = row.get("timestamp", "")
          if ts_str:
            try:
              timestamps.append(log_query.parse_ts(ts_str))
            except ValueError:
              pass

    if hit_chunks:
      desc_futs = [
          pool.submit(_probe_chunk, c_start, c_end, "desc")
          for c_start, c_end in hit_chunks
      ]
      for fut in desc_futs:
        try:
          rows = fut.result() or []
        except log_query.LoggingQueryError as exc:
          if exc.exit_code == log_query.EXIT_ACCESS_DENIED:
            raise
          continue
        for row in rows:
          ts_str = row.get("timestamp", "")
          if ts_str:
            try:
              timestamps.append(log_query.parse_ts(ts_str))
            except ValueError:
              pass

  if not timestamps and not audit_logs and errors:
    raise errors[0]

  return (
      _cluster_active_windows(sorted(set(timestamps)), start_dt, end_dt),
      audit_logs,
  )


def _should_check_colocated_python_ar(
    workload: str,
    project: str,
    check_artifact_registry: bool,
    status: str = "",
    images: list[str] | None = None,
) -> bool:
  """Returns True if colocated_python_server AR tags should be inspected."""
  wl_lower = (workload or "").lower()
  has_coloc_hint = (
      project == "cloud-tpu-v2-images"
      or "colocated-python" in wl_lower
      or "colocated_python" in wl_lower
      or any("colocated_python_server" in img for img in images or [])
  )
  return has_coloc_hint and (
      check_artifact_registry or status == "WORKLOAD_NOT_FOUND"
  )


def validate_workload(
    workload: str,
    start: str,
    end: str,
    project: str,
    cluster: str = "",
    namespace: str = "",
    max_concurrent_workers: int = 8,
    check_artifact_registry: bool = False,
    timeout_seconds: float = 90.0,
) -> dict[str, Any]:
  """Classifies a workload's launch state from Cloud Logging.

  Args:
    workload: Target workload name or prefix.
    start: Start UTC timestamp (YYYY-MM-DDTHH:MM:SSZ).
    end: End UTC timestamp (YYYY-MM-DDTHH:MM:SSZ).
    project: GCP project ID to query.
    cluster: Optional GKE cluster name to scope the queries to.
    namespace: Optional Kubernetes namespace to scope the queries to.
    max_concurrent_workers: Worker threads for concurrent checks.
    check_artifact_registry: Verify extracted Artifact Registry tags.
    timeout_seconds: Per-query timeout in seconds (prevents 5m+ hangs).

  Returns:
    A dict with a `status` of INITIALIZED, INITIALIZED_AUDIT_ONLY_LOGS_EXPIRED,
    FAILED_STARTUP, or WORKLOAD_NOT_FOUND plus supporting details.

  Raises:
    log_query.LoggingQueryError: a query was refused or failed. The workload's
      state is then unknown; it is never reported as WORKLOAD_NOT_FOUND.
  """
  if not project:
    return {
        "status": "FAILED_VALIDATION",
        "message": (
            "GCP project ID is required but was not provided, and no active "
            "project is configured in gcloud."
        ),
    }
  active_windows: list[dict[str, str]] | None = None
  discovered_audit_logs: list[dict[str, Any]] | None = None
  if start and end:
    try:
      span = log_query.parse_ts(end) - log_query.parse_ts(start)
    except ValueError:
      span = datetime.timedelta(0)
    if span > _LARGE_RANGE_THRESHOLD:
      active_windows, discovered_audit_logs = _discover_active_windows(
          project=project,
          workload=workload,
          start=start,
          end=end,
          cluster=cluster,
          namespace=namespace,
          max_concurrent_workers=max_concurrent_workers,
          timeout_seconds=timeout_seconds,
      )
      if not active_windows:
        not_found_payload: dict[str, Any] = {
            "status": "WORKLOAD_NOT_FOUND",
            "message": (
                "No launch attempts or initialization logs found for workload "
                f"'{workload}' in specified timeframe."
            ),
            "selector_mode": "active_window_probe",
            "active_windows": [],
        }
        if _should_check_colocated_python_ar(
            workload,
            project,
            check_artifact_registry,
            status="WORKLOAD_NOT_FOUND",
        ):
          not_found_payload["artifact_registry_findings"] = (
              _inspect_colocated_python_server_tags(timeout_seconds)
          )
        return not_found_payload

  def _with_windows(payload: dict[str, Any]) -> dict[str, Any]:
    if active_windows is not None:
      payload["active_windows"] = active_windows
    return payload

  probe_start = active_windows[0]["start"] if active_windows else start
  probe_end = active_windows[-1]["end"] if active_windows else end

  # The workload selector replaces a bare full-text `"<workload>"` term, which
  # searched every field of every container log in the window.
  selector, selector_mode = log_query.choose_workload_selector(
      project,
      workload,
      probe_start,
      probe_end,
      cluster=cluster,
      namespace=namespace,
      timeout=timeout_seconds,
  )
  wl_kind, wl_clean = log_query.parse_workload_spec(workload)
  if wl_kind == "pod":
    selector = (
        f'(resource.labels.pod_name="{wl_clean}" OR '
        f'resource.labels.pod_name:"{wl_clean}-")'
    )
    selector_mode = "pod_exact_or_prefix"
  base_parts = [
      'resource.type="k8s_container"',
      selector,
  ] + log_query.scope_clauses(cluster, namespace)
  time_filter = (
      _active_windows_time_clause(active_windows)
      if active_windows
      else log_query.time_clause(start, end)
  )
  if time_filter:
    base_parts.append(time_filter)
  base = " AND ".join(base_parts)
  # Existence first: the earliest container log from the workload's own pods
  # is one indexed lookup and proves the workload launched, whatever framework
  # it runs. Searching the whole window for the initialization marker
  # first scanned every text payload of a non-Pathways workload end to end.
  container_logs = execute_logging_query(
      project_id=project,
      query_filter=base,
      limit=1,
      order="asc",
      timeout=timeout_seconds,
  )
  if container_logs:
    first = container_logs[0]
    first_ts = first.get("timestamp", "")
    # The marker, when present, is written at process start, so it is only
    # looked for shortly after the first container log.
    init_logs = []
    try:
      marker_end = log_query.fmt_ts(
          log_query.parse_ts(first_ts) + datetime.timedelta(hours=2)
      )
    except ValueError:
      marker_end = ""
    if marker_end:
      effective_end = (
          min(marker_end, end) if (marker_end and end) else (marker_end or end)
      )
      marker_parts = [
          'resource.type="k8s_container"',
          selector,
      ] + log_query.scope_clauses(cluster, namespace)
      marker_time_filter = log_query.time_clause(
          log_query.fmt_ts(log_query.parse_ts(first_ts)),
          effective_end,
      )
      if marker_time_filter:
        marker_parts.append(marker_time_filter)
      marker_base = " AND ".join(marker_parts)
      init_logs = execute_logging_query(
          project_id=project,
          query_filter=(
              f"{marker_base} AND "
              'textPayload:"Logging before InitGoogle() is written to"'
          ),
          limit=1,
          timeout=timeout_seconds,
      )
    if init_logs:
      return _with_windows({
          "status": "INITIALIZED",
          **_located(init_logs[0], project),
          "first_init_timestamp": init_logs[0].get("timestamp"),
          "first_log_timestamp": first_ts,
          "evidence": "workload_init_marker",
          "selector_mode": selector_mode,
      })
    return _with_windows({
        "status": "INITIALIZED",
        **_located(first, project),
        "first_init_timestamp": first_ts,
        "first_log_timestamp": first_ts,
        "evidence": "container_logs",
        "message": (
            "No Pathways init marker within 2h of the first container "
            "log (expected for non-Pathways workloads), but the workload's "
            "containers logged; first_init_timestamp is the earliest entry."
        ),
        "selector_mode": selector_mode,
    })

  if discovered_audit_logs is not None:
    audit_logs = discovered_audit_logs[:20]
  else:
    audit_query = _build_audit_and_event_query(
        project, workload, start, end, cluster=cluster, namespace=namespace
    )
    audit_logs = execute_logging_query(
        project_id=project,
        query_filter=audit_query,
        limit=20,
        timeout=timeout_seconds,
    )

  if audit_logs:
    images, native_sidecars, event_errors = _extract_pod_spec_images(audit_logs)
    ar_checks: list[dict[str, Any]] = []
    if check_artifact_registry and images:
      workers = max(1, int(max_concurrent_workers or 1))
      with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        ar_checks = list(
            pool.map(
                lambda img: _check_single_artifact_image(img, timeout_seconds),
                images,
            )
        )
    ar_findings: dict[str, Any] | None = None
    if _should_check_colocated_python_ar(
        workload,
        project,
        check_artifact_registry,
        images=images,
    ):
      ar_findings = _inspect_colocated_python_server_tags(timeout_seconds)

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    has_audit_record = any(
        "cloudaudit" in str(entry.get("logName") or "")
        or bool(entry.get("protoPayload"))
        for entry in audit_logs
    )
    oldest_audit_expired = False
    if has_audit_record and not event_errors:
      for entry in audit_logs:
        ts_raw = entry.get("timestamp", "")
        if not ts_raw:
          continue
        try:
          if now_utc - log_query.parse_ts(ts_raw) > _CONTAINER_LOG_RETENTION:
            oldest_audit_expired = True
            break
        except ValueError:
          pass

    if oldest_audit_expired:
      res_expired: dict[str, Any] = {
          "status": "INITIALIZED_AUDIT_ONLY_LOGS_EXPIRED",
          "message": (
              "Audit logs confirm workload creation >30 days ago; k8s_container"
              " logs have expired past 30-day Cloud Logging retention. Check"
              " Cloud Logging history or 400-day cloudaudit/Artifact Registry"
              " tags rather than assuming failure to start."
          ),
          "audit_attempt": audit_logs[0].get("timestamp"),
          "selector_mode": selector_mode,
      }
      if images:
        res_expired["images"] = images
      if native_sidecars:
        res_expired["native_sidecars"] = native_sidecars
      if ar_checks:
        res_expired["artifact_registry_checks"] = ar_checks
      if ar_findings:
        res_expired["artifact_registry_findings"] = ar_findings
      return _with_windows(res_expired)

    res_failed: dict[str, Any] = {
        "status": "FAILED_STARTUP",
        "message": (
            "Pod/Job creation attempts or startup events found, but the "
            "workload's containers never logged."
        ),
        "audit_attempt": audit_logs[0].get("timestamp"),
        "selector_mode": selector_mode,
    }
    if images:
      res_failed["images"] = images
    if native_sidecars:
      res_failed["native_sidecars"] = native_sidecars
    if event_errors:
      res_failed["startup_failure_events"] = event_errors
    if ar_checks:
      res_failed["artifact_registry_checks"] = ar_checks
    if ar_findings:
      res_failed["artifact_registry_findings"] = ar_findings
    return _with_windows(res_failed)

  not_found_res: dict[str, Any] = {
      "status": "WORKLOAD_NOT_FOUND",
      "message": (
          "No launch attempts or initialization logs found for workload "
          f"'{workload}' in specified timeframe."
      ),
      "selector_mode": selector_mode,
  }
  if _should_check_colocated_python_ar(
      workload,
      project,
      check_artifact_registry,
      status="WORKLOAD_NOT_FOUND",
  ):
    not_found_res["artifact_registry_findings"] = (
        _inspect_colocated_python_server_tags(timeout_seconds)
    )
  return _with_windows(not_found_res)


def _active_gcloud_project() -> str:
  """Returns the active gcloud project, or "" if unset or unavailable."""
  try:
    p_res = subprocess.run(
        ["gcloud", "config", "get-value", "project"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
  except (OSError, subprocess.SubprocessError):
    return ""
  value = p_res.stdout.strip()
  if p_res.returncode == 0 and value and value != "(unset)":
    return value
  return ""


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Validate workload initialization state."
  )
  parser.add_argument(
      "--workload", required=True, help="Target workload name or prefix"
  )
  parser.add_argument(
      "--start", default="", help="Start UTC timestamp (YYYY-MM-DDTHH:MM:SSZ)"
  )
  parser.add_argument(
      "--end", default="", help="End UTC timestamp (YYYY-MM-DDTHH:MM:SSZ)"
  )
  parser.add_argument(
      "--lookback-days",
      "--lookback_days",
      type=int,
      default=30,
      help="Lookback window in days when --start is omitted",
  )
  parser.add_argument("--project", default="", help="GCP Project ID")
  parser.add_argument("--cluster", default="", help="Optional GKE cluster")
  parser.add_argument("--namespace", default="", help="Optional namespace")
  parser.add_argument(
      "--max_concurrent_workers",
      type=int,
      default=8,
      help=(
          "Maximum concurrent workers for Artifact Registry checks (default 8)"
      ),
  )
  parser.add_argument(
      "--check_artifact_registry",
      nargs="?",
      const=True,
      default=False,
      type=_str_to_bool,
      help=(
          "Verify extracted pkg.dev images via gcloud artifacts docker tags"
          " list"
      ),
  )
  parser.add_argument(
      "--timeout_seconds",
      type=float,
      default=90.0,
      help="Bounded per-query timeout in seconds (default 90)",
  )

  args = parser.parse_args()

  now = datetime.datetime.now(datetime.timezone.utc)
  end = args.end or now.strftime(_TIMESTAMP_FORMAT)
  start = args.start or (
      now - datetime.timedelta(days=args.lookback_days)
  ).strftime(_TIMESTAMP_FORMAT)

  proj = args.project or _active_gcloud_project()
  if not proj:
    result = {
        "status": "FAILED_VALIDATION",
        "message": (
            "GCP project ID is required but was not provided via --project and"
            " no active project is set in gcloud config (`gcloud config set"
            " project <PROJECT_ID>`)."
        ),
    }
    print(json.dumps(result, indent=2))
    sys.exit(1)

  try:
    log_query.preflight(proj)
    result = validate_workload(
        args.workload,
        start,
        end,
        proj,
        cluster=args.cluster,
        namespace=args.namespace,
        max_concurrent_workers=args.max_concurrent_workers,
        check_artifact_registry=args.check_artifact_registry,
        timeout_seconds=args.timeout_seconds,
    )
  except log_query.LoggingQueryError as exc:
    log_query.fail(exc, context=f"validate_workload {args.workload}")
    return
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()

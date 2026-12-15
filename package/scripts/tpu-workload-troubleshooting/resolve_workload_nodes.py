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
"""Resolves the complete set of GKE nodes that hosted a workload's pods.

A single Cloud Logging query silently truncates at its entry limit, which
yields a partial node set. Downstream hardware analysis then renders a verdict
over only part of the fleet without any indication that it did so.

This script slices the window, unions the results, and then keeps halving the
slice width until the node set stops growing. Convergence -- not the absence of
entry-cap saturation -- is the completeness signal: a chatty workload saturates
on log volume long after every node has been seen, so treating saturation alone
as failure produces permanent false alarms.

If no container ever logged (pods rejected at admission / scheduling / mount /
image pull), it falls back to the pods' Kubernetes events: `Scheduled`
messages and kubelet `source.host` give the node set, and
`pre_start_failures` counts the reasons (`node_source` says which path ran).

It also emits two ready-made scoping clauses so downstream queries cannot
accidentally run unscoped: `node_filter_clause` for audit logs
(`protoPayload.resourceName`) and `node_name_filter_clause` for `k8s_node`
queries (`resource.labels.node_name`). They are not interchangeable -- each
field exists only on its own log shape.
"""

from __future__ import annotations

import argparse
import collections
import collections.abc
from collections.abc import Callable, Sequence
import concurrent.futures
import datetime
import importlib
import json
import logging
import os
import random
import re
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

if __package__:
  log_query = importlib.import_module(".log_query", __package__)
else:
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  log_query = importlib.import_module("log_query")

NODE_LABEL = "compute.googleapis.com/resource_name"
_TS_FMT = "%Y-%m-%dT%H:%M:%SZ"

# Cloud Logging read quota (~60 entries.list/min/project) is shared by every
# script running in parallel; a 429 is transient. Same policy as
# extract_culprit_hosts.py: backoff + jitter on quota/unavailable only.
_RETRYABLE_RE = re.compile(
    r"429|RESOURCE_EXHAUSTED|Quota exceeded|503|UNAVAILABLE", re.IGNORECASE
)
_HTTP_STATUS_RE = re.compile(
    r"(?i)(?:http\w*|status|code)[^0-9\n]{0,20}\b([45]\d\d)\b"
)
_BACKOFF_SECONDS = (5, 10, 20)
_QUERY_TIMEOUT_SECONDS = 600
_ERROR_EXCERPT_CHARS = 200
_SAMPLE_MESSAGE_CHARS = 300
# Final (post-retry) failures of every query in this run, surfaced in the
# report so a failed query can never pass for an empty node set.
_query_errors: list[dict[str, object]] = []


def _normalize_labels(labels: dict[str, Any] | None) -> dict[str, str]:
  """Normalizes pod/metric/log labels into a uniform key-value map.

  Strips `k8s-pod/` prefixes and converts underscored Cloud Logging label keys
  (e.g. `jobset_sigs_k8s_io/jobset-name`) back to standard Kubernetes label keys
  while retaining the original keys for lookup convenience.

  Args:
    labels: Raw label dictionary from K8s metadata, Cloud Logging, or Monitoring
      time series.

  Returns:
    Normalized string-to-string label dictionary.
  """
  if not labels or not isinstance(labels, dict):
    return {}
  out: dict[str, str] = {}
  for raw_k, raw_v in labels.items():
    if raw_v is None:
      continue
    val = str(raw_v).strip()
    if not val:
      continue
    k = str(raw_k).strip()
    out[k] = val
    for prefix in ("k8s-pod/", "label.", "metadata.user_labels."):
      if k.startswith(prefix):
        k = k[len(prefix) :]
        out[k] = val
    if "/" in k:
      domain, name = k.split("/", 1)
      dotted_domain = domain.replace("_", ".")
      out[f"{dotted_domain}/{name}"] = val
      out[name] = out.get(name, val)
  return out


def classify_orchestrator_and_metadata(
    labels: dict[str, Any] | None,
    controller_kind: str = "",
    controller_name: str = "",
    pod_name: str = "",
) -> dict[str, str]:
  """Classifies orchestrator type and pod identity matching Workload Monitor gke_pods.sqlm.

  Supports:
  - JOBSET (`jobset.sigs.k8s.io/jobset-name`)
  - LEADER_WORKER_SET (`leaderworkerset.sigs.k8s.io/name`)
  - RAY (`app.kubernetes.io/name == "kuberay"` or `ray.io/cluster`)
  - SLURM (`app.kubernetes.io/name == "slurm"` or `slurm.SchedMD.com/job-id` or
    `slinky.slurm.net/job-id` or `tpu.google.com/slurm-job-id`)
  - KUEUE (`kueue.x-k8s.io/queue-name` or `kueue.x-k8s.io/workload`)
  - BATCH_JOB (`batch.kubernetes.io/job-name` or `job-name`)

  Args:
    labels: Pod or log/metric labels.
    controller_kind: Optional K8s ownerReference kind.
    controller_name: Optional K8s ownerReference name.
    pod_name: Optional pod name.

  Returns:
    Dictionary with `orchestrator_type`, `workload_group_id`, `workload_role`,
    `replica_index`, and `worker_index`.
  """
  norm = _normalize_labels(labels)
  ckind = controller_kind.strip().lower()

  jobset_name = norm.get("jobset.sigs.k8s.io/jobset-name", "")
  lws_name = norm.get("leaderworkerset.sigs.k8s.io/name", "")
  app_name = (
      norm.get("app.kubernetes.io/name", "") or norm.get("app", "")
  ).lower()
  ray_cluster = norm.get("ray.io/cluster", "")
  ray_node_type = norm.get("ray.io/node-type", "") or norm.get(
      "ray.io/group", ""
  )
  slurm_job_id = (
      norm.get("slurm.SchedMD.com/job-id", "")
      or norm.get("slinky.slurm.net/job-id", "")
      or norm.get("tpu.google.com/slurm-job-id", "")
      or norm.get("slurm-job-id", "")
  )
  kueue_workload = (
      norm.get("kueue.x-k8s.io/prebuilt-workload-name", "")
      or norm.get("kueue.x-k8s.io/workload", "")
      or norm.get("kueue.x-k8s.io/queue-name", "")
  )
  batch_job = norm.get("batch.kubernetes.io/job-name", "") or norm.get(
      "job-name", ""
  )

  if jobset_name or ckind == "jobset":
    orchestrator_type = "JOBSET"
  elif lws_name or ckind == "leaderworkerset":
    orchestrator_type = "LEADER_WORKER_SET"
  elif (
      app_name == "kuberay"
      or ray_cluster
      or ray_node_type
      or norm.get("ray.io/is-ray-node", "")
      or ckind in ("raycluster", "rayjob")
  ):
    orchestrator_type = "RAY"
  elif (
      app_name in ("slurm", "slinky")
      or slurm_job_id
      or norm.get("slurm.SchedMD.com/role", "")
      or norm.get("slinky.slurm.net/role", "")
  ):
    orchestrator_type = "SLURM"
  elif kueue_workload:
    orchestrator_type = "KUEUE"
  elif batch_job or ckind == "job":
    orchestrator_type = "BATCH_JOB"
  else:
    orchestrator_type = "OTHER"

  workload_group_id = (
      jobset_name
      or lws_name
      or ray_cluster
      or kueue_workload
      or slurm_job_id
      or batch_job
      or norm.get("app.kubernetes.io/instance", "")
      or controller_name.strip()
      or pod_name.strip()
  )

  lws_worker_idx = norm.get("leaderworkerset.sigs.k8s.io/worker-index", "")
  lws_role = ""
  if lws_name or lws_worker_idx:
    lws_role = "LEADER" if lws_worker_idx == "0" else "WORKER"

  workload_role = (
      norm.get("jobset.sigs.k8s.io/replicatedjob-name", "")
      or ray_node_type
      or norm.get("slurm.SchedMD.com/role", "")
      or norm.get("slinky.slurm.net/role", "")
      or norm.get("tpu.google.com/slurm-role", "")
      or lws_role
      or norm.get("kueue.x-k8s.io/podset", "")
  )

  replica_index = (
      norm.get("jobset.sigs.k8s.io/job-index", "")
      or norm.get("leaderworkerset.sigs.k8s.io/group-index", "")
      or lws_worker_idx
      or norm.get("ray.io/worker-group-replica-index", "")
      or norm.get("replicaIndex", "")
  )

  worker_index = (
      norm.get("batch.kubernetes.io/job-completion-index", "")
      or lws_worker_idx
      or norm.get("kueue.x-k8s.io/pod-group-pod-index", "")
      or norm.get("apps.kubernetes.io/pod-index", "")
  )

  return {
      "orchestrator_type": orchestrator_type,
      "workload_group_id": workload_group_id,
      "workload_role": workload_role,
      "replica_index": replica_index,
      "worker_index": worker_index,
  }


def build_multi_orchestrator_log_selector(
    workload_name: str, cluster_name: str = "", namespace: str = ""
) -> str:
  """Builds a Cloud Logging selector matching any supported orchestrator label."""
  escaped = workload_name.replace('"', '\\"')
  clauses = [
      f'labels."k8s-pod/jobset_sigs_k8s_io/jobset-name"="{escaped}"',
      f'labels."k8s-pod/leaderworkerset_sigs_k8s_io/name"="{escaped}"',
      f'labels."k8s-pod/ray_io/cluster"="{escaped}"',
      f'labels."k8s-pod/slurm_SchedMD_com/job-id"="{escaped}"',
      f'labels."k8s-pod/slinky_slurm_net/job-id"="{escaped}"',
      f'labels."k8s-pod/tpu_google_com/slurm-job-id"="{escaped}"',
      f'labels."k8s-pod/kueue_x-k8s_io/workload"="{escaped}"',
      f'labels."k8s-pod/kueue_x-k8s_io/prebuilt-workload-name"="{escaped}"',
      f'labels."k8s-pod/kueue_x-k8s_io/queue-name"="{escaped}"',
      f'labels."k8s-pod/batch_kubernetes_io/job-name"="{escaped}"',
      f'labels."k8s-pod/job-name"="{escaped}"',
  ]
  core = "(" + " OR ".join(clauses) + ")"
  scopes = log_query.scope_clauses(cluster_name, namespace)
  if scopes:
    return "(" + " AND ".join([core] + scopes) + ")"
  return core


_CACHED_MONITORING_TOKEN: str = ""


def _get_monitoring_access_token() -> str:
  """Returns an OAuth2 access token via gcloud for Cloud Monitoring REST API."""
  global _CACHED_MONITORING_TOKEN
  if _CACHED_MONITORING_TOKEN:
    return _CACHED_MONITORING_TOKEN
  for cmd in (
      ["gcloud", "auth", "print-access-token"],
      ["gcloud", "auth", "application-default", "print-access-token"],
  ):
    try:
      proc = subprocess.run(
          cmd,
          capture_output=True,
          text=True,
          timeout=15,
          check=False,
      )
    except (OSError, subprocess.SubprocessError):
      continue
    token = proc.stdout.strip() if proc.stdout else ""
    if proc.returncode == 0 and token:
      _CACHED_MONITORING_TOKEN = token
      return token
  return ""


def _query_monitoring_rest_api(
    project_id: str,
    filter_str: str,
    start_time: str,
    end_time: str,
) -> list[dict[str, Any]]:
  """Queries Cloud Monitoring v3 timeSeries REST endpoint with pagination."""
  token = _get_monitoring_access_token()
  if not token:
    return []
  base_url = (
      f"https://monitoring.googleapis.com/v3/projects/{project_id}/timeSeries"
  )
  all_series: list[dict[str, Any]] = []
  page_token = ""
  for _ in range(20):
    params: dict[str, Any] = {
        "filter": filter_str,
        "interval.startTime": start_time,
        "interval.endTime": end_time,
        "view": "FULL",
        "pageSize": "1000",
    }
    if page_token:
      params["pageToken"] = page_token
    qs = urllib.parse.urlencode(params, doseq=True)
    req = urllib.request.Request(
        f"{base_url}?{qs}",
        headers={"Authorization": f"Bearer {token}"},
    )
    try:
      with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    except (
        urllib.error.URLError,
        TimeoutError,
        json.JSONDecodeError,
        OSError,
        UnicodeDecodeError,
    ) as err:
      logging.warning("Cloud Monitoring REST API request failed: %s", err)
      return []
    if not isinstance(data, dict):
      return []
    series = data.get("timeSeries", [])
    if isinstance(series, list):
      all_series.extend(series)
    page_token = str(data.get("nextPageToken", "") or "")
    if not page_token:
      break
  return all_series


def discover_nodes_via_monitoring(
    project_id: str,
    workload_name: str,
    start: datetime.datetime,
    end: datetime.datetime,
    cluster_name: str = "",
    namespace: str = "",
    rest_fetcher: (
        Callable[[str, str, str, str], list[dict[str, Any]]] | None
    ) = None,
) -> dict[str, Any]:
  """Discovers workload nodes and pod-to-node topology via Cloud Monitoring v3.

  Queries `kubernetes.io/container/uptime` over the window via the Cloud
  Monitoring REST API
  (`monitoring.googleapis.com/v3/projects/{project}/timeSeries`)
  to resolve `node_name`, `pod_name`, `gce_instance_id`, and orchestrator
  labels without hitting Cloud Logging entry caps.

  Args:
    project_id: GCP project ID.
    workload_name: Workload or JobSet/LWS/Ray/Slurm/Kueue/Job name (supports
      `<kind>:<name>` specifiers).
    start: Window start (UTC).
    end: Window end (UTC).
    cluster_name: Optional GKE cluster filter.
    namespace: Optional K8s namespace filter.
    rest_fetcher: Optional callable `(project_id, filter_str, start_str,
      end_str) -> list[dict[str, Any]]` for testing.

  Returns:
    Dictionary with `nodes`, `pod_to_node`, `orchestrator_type`,
    `workload_group_id`, and `gce_instance_ids`.
  """
  result: dict[str, Any] = {
      "nodes": set(),
      "pod_to_node": [],
      "orchestrator_type": "",
      "workload_group_id": "",
      "gce_instance_ids": set(),
  }
  if not project_id or not workload_name:
    return result

  try:
    kind, clean_name = log_query.parse_workload_spec(workload_name)
  except ValueError as err:
    logging.warning("Invalid workload_name %r: %s", workload_name, err)
    return result
  if not clean_name:
    return result

  start_str = start.strftime(_TS_FMT)
  end_str = end.strftime(_TS_FMT)
  match kind:
    case "pod":
      workload_clause = f'resource.labels.pod_name="{clean_name}"'
    case "jobset":
      workload_clause = f'metadata.user_labels."jobset.sigs.k8s.io/jobset-name"="{clean_name}"'
    case "lws" | "leaderworkerset":
      workload_clause = f'metadata.user_labels."leaderworkerset.sigs.k8s.io/name"="{clean_name}"'
    case "job":
      workload_clause = (
          f'metadata.user_labels."batch.kubernetes.io/job-name"="{clean_name}"'
      )
    case _:
      workload_clause = (
          f'(resource.labels.pod_name="{clean_name}" OR '
          f'resource.labels.pod_name=starts_with("{clean_name}-"))'
      )
  scope_parts = [
      'metric.type="kubernetes.io/container/uptime"',
      workload_clause,
  ]
  if cluster_name:
    scope_parts.append(f'resource.labels.cluster_name="{cluster_name}"')
  if namespace:
    scope_parts.append(f'resource.labels.namespace_name="{namespace}"')
  ts_filter = " AND ".join(scope_parts)

  fetch_fn = rest_fetcher or _query_monitoring_rest_api
  series_list = fetch_fn(project_id, ts_filter, start_str, end_str)
  if not isinstance(series_list, list):
    return result

  seen_pods: dict[str, dict[str, Any]] = {}
  for ts in series_list:
    if not isinstance(ts, dict):
      continue
    res_labels = (ts.get("resource") or {}).get("labels") or {}
    sys_labels = (ts.get("metadata") or {}).get("systemLabels") or {}
    user_labels = (ts.get("metadata") or {}).get("userLabels") or {}
    metric_labels = (ts.get("metric") or {}).get("labels") or {}

    combined_labels: dict[str, Any] = {}
    combined_labels.update(user_labels)
    combined_labels.update(sys_labels)
    combined_labels.update(metric_labels)
    combined_labels.update(res_labels)

    pod_name = str(
        res_labels.get("pod_name") or metric_labels.get("pod_name") or ""
    ).strip()
    node_name = str(
        sys_labels.get("node_name")
        or res_labels.get("node_name")
        or metric_labels.get("node_name")
        or sys_labels.get(NODE_LABEL)
        or ""
    ).strip()
    instance_id = str(
        sys_labels.get("instance_id")
        or res_labels.get("instance_id")
        or metric_labels.get("instance_id")
        or ""
    ).strip()

    if node_name:
      result["nodes"].add(node_name)
    if instance_id:
      result["gce_instance_ids"].add(instance_id)

    orch_meta = classify_orchestrator_and_metadata(
        combined_labels, pod_name=pod_name
    )
    if orch_meta["orchestrator_type"] != "OTHER" and not result.get(
        "orchestrator_type"
    ):
      result["orchestrator_type"] = orch_meta["orchestrator_type"]
      result["workload_group_id"] = orch_meta["workload_group_id"]

    if pod_name or node_name:
      key = f"{pod_name}:{node_name}"
      if key not in seen_pods:
        seen_pods[key] = {
            "pod_name": pod_name,
            "node_name": node_name,
            "gce_instance_id": instance_id,
            "orchestrator_type": orch_meta["orchestrator_type"],
            "workload_group_id": (
                orch_meta["workload_group_id"] or workload_name
            ),
            "workload_role": orch_meta["workload_role"],
            "replica_index": orch_meta["replica_index"],
            "worker_index": orch_meta["worker_index"],
        }

  result["pod_to_node"] = sorted(
      seen_pods.values(),
      key=lambda x: (x.get("node_name", ""), x.get("pod_name", "")),
  )
  return result


def query_telemetry_pods_and_nodes_fallback(
    workload_name: str,
    start: datetime.datetime,
    end: datetime.datetime,
    project_id: str = "",
    cluster_name: str = "",
    namespace: str = "",
    runner: Callable[[Sequence[str]], tuple[int, str, str]] | None = None,
) -> dict[str, Any]:
  """Unsupported internal telemetry fallback stub in external release."""
  del workload_name, start, end, project_id, cluster_name, namespace, runner
  raise NotImplementedError(
      "Internal telemetry fallback is not available in the external release."
  )


def gcloud_read(command: Sequence[str], label: str) -> str | None:
  """Runs a gcloud read, retrying on quota/unavailable errors.

  Args:
    command: The gcloud argv.
    label: Query name recorded in the report if the read fails.

  Returns:
    The command's stdout, or None after recording the final error in
    `_query_errors`.
  """
  query_error: dict[str, object] = {}
  for attempt in range(len(_BACKOFF_SECONDS) + 1):
    try:
      completed = subprocess.run(
          command,
          capture_output=True,
          text=True,
          check=False,
          timeout=_QUERY_TIMEOUT_SECONDS,
      )
    except subprocess.TimeoutExpired:
      stderr = f"gcloud timed out after {_QUERY_TIMEOUT_SECONDS}s"
    except (subprocess.SubprocessError, OSError) as e:
      stderr = f"gcloud execution failed: {e}"
    else:
      if completed.returncode == 0:
        return completed.stdout
      stderr = completed.stderr or f"gcloud exited {completed.returncode}"
    status = _HTTP_STATUS_RE.search(stderr)
    query_error = {
        "query": label,
        "attempts": attempt + 1,
        "http_status": int(status.group(1)) if status else None,
        "error": " ".join(stderr.split())[:_ERROR_EXCERPT_CHARS],
    }
    if not _RETRYABLE_RE.search(stderr) or attempt == len(_BACKOFF_SECONDS):
      break
    delay = _BACKOFF_SECONDS[attempt]
    time.sleep(delay + random.uniform(0, delay / 2))
  _query_errors.append(query_error)
  print(
      f"Warning: query {label} FAILED: {query_error['error']}",
      file=sys.stderr,
  )
  return None


def parse_ts(value: str) -> datetime.datetime:
  return datetime.datetime.strptime(value.strip(), _TS_FMT).replace(
      tzinfo=datetime.timezone.utc
  )


def slice_window(
    start: datetime.datetime, end: datetime.datetime, minutes: int
) -> collections.abc.Iterator[tuple[datetime.datetime, datetime.datetime]]:
  """Splits [start, end] into <=minutes-long slices to dodge the entry cap."""
  step = datetime.timedelta(minutes=minutes)
  cursor = start
  while cursor < end:
    nxt = min(cursor + step, end)
    yield cursor, nxt
    cursor = nxt


def query_nodes(
    project_id: str,
    base_filter: str,
    start: datetime.datetime,
    end: datetime.datetime,
    limit: int,
) -> tuple[set[str], int]:
  """Returns the distinct node names seen in one time slice.

  `base_filter` is the workload selector plus scope clauses (no time bound).
  Access and exhausted-transient failures raise LoggingQueryError so main()
  aborts the run: no node set built on a refused query is worth reporting.

  Args:
    project_id: GCP project ID to read from.
    base_filter: Workload selector plus scope clauses.
    start: Slice start (inclusive).
    end: Slice end (inclusive).
    limit: Maximum number of log entries to read.

  Returns:
    A (nodes, line_count) tuple: the distinct node names and the number of
    non-empty output lines read, or (set(), -1) if the query failed for a
    reason other than access or an exhausted transient error.

  Raises:
    log_query.LoggingQueryError: the query was refused, or failed transiently
      after retries.
  """
  log_filter = (
      f"{base_filter} AND "
      f'timestamp>="{start.strftime(_TS_FMT)}" AND '
      f'timestamp<="{end.strftime(_TS_FMT)}"'
  )
  try:
    out = log_query.run_gcloud_read(
        project_id, log_filter, limit, fmt=f'value(labels."{NODE_LABEL}")'
    )
  except log_query.LoggingQueryError as exc:
    if exc.kind in ("access", "transient"):
      raise
    status = _HTTP_STATUS_RE.search(str(exc))
    _query_errors.append({
        "query": (
            f"container_logs:{start.strftime(_TS_FMT)}..{end.strftime(_TS_FMT)}"
        ),
        "attempts": 1,
        "http_status": int(status.group(1)) if status else None,
        "error": str(exc)[:_ERROR_EXCERPT_CHARS],
    })
    print(
        f"Warning: node query failed for slice {start}-{end}: {exc}",
        file=sys.stderr,
    )
    # Signal failure distinctly. Returning (set(), 0) would be indistinguishable
    # from a clean under-cap slice, letting one failed query produce a silently
    # truncated node set reported as COMPLETE -- precisely the failure this
    # module exists to prevent.
    return set(), -1
  lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
  return {ln for ln in lines if ln}, len(lines)


def group_of(node_name: str) -> str:
  """Strips the per-instance suffix to get the node-pool group prefix."""
  return re.sub(r"-[a-z0-9]+$", "", node_name)


def make_clauses(
    nodes: set[str], groups: dict[str, list[str]]
) -> tuple[str, str]:
  """Constructs audit-log and k8s_node scoping filter clauses."""
  _clause = " OR ".join(
      f'protoPayload.resourceName:"{group}"' for group in sorted(groups)
  )
  node_filter_clause = f"({_clause})" if _clause else ""
  _node_clause = " OR ".join(
      f'resource.labels.node_name="{node}"' for node in sorted(nodes)
  )
  node_name_filter_clause = f"({_node_clause})" if _node_clause else ""
  return node_filter_clause, node_name_filter_clause


# Pods that failed BEFORE any container started (admission, scheduling, mount,
# image pull, eviction) emit no k8s_container logs, so the slice queries above
# find no nodes. Their Kubernetes events still exist. Filter shape is the one
# pull_and_format_logs.py (pod-analyzer stages 1/2) already uses:
# logName:"/logs/events" AND resource.type="k8s_pod" + jsonPayload.reason.
PRE_START_REASONS = (
    "FailedScheduling",
    "UntoleratedTaint",
    "Inadmissible",
    "UnexpectedAdmissionError",
    "FailedMount",
    "Failed",
    "BackOff",
    "ErrImagePull",
    "ImagePullBackOff",
    "Evicted",
)
# Scheduler `Scheduled` event message, e.g. (verbatim in
# tests/test_cases/tc-my-training-job-multi-workload-mock/mock_data/
# run_6_pod_events.txt): "Successfully assigned default/<pod> to <node>".
SCHEDULED_RE = re.compile(
    r"Successfully assigned (?P<ns>[^/\s]+)/(?P<pod>\S+) to (?P<node>\S+)"
)


def query_pod_events(
    project_id: str,
    workload_name: str,
    start: datetime.datetime,
    end: datetime.datetime,
    limit: int,
) -> tuple[list[dict[str, str]], int]:
  """Returns (events, returned) for the workload's pod events; -1 on failure.

  Each event is {timestamp, pod, reason, message, source_host}. source_host is
  the k8s Event `source.host` (core/v1 EventSource.Host): set by the kubelet,
  i.e. the node, on kubelet-emitted events such as UnexpectedAdmissionError.

  Args:
    project_id: GCP project ID.
    workload_name: Pod-name prefix of the workload.
    start: Window start (UTC).
    end: Window end (UTC).
    limit: Entry cap for the read.

  Returns:
    (events, returned): returned is the raw entry count, or -1 on failure.
  """
  reasons = " OR ".join(
      f'jsonPayload.reason="{reason}"'
      for reason in ("Scheduled", *PRE_START_REASONS)
  )
  log_filter = (
      'logName:"/logs/events" AND resource.type="k8s_pod" AND '
      f'resource.labels.pod_name:"{workload_name}-" AND '
      f'timestamp>="{start.strftime(_TS_FMT)}" AND '
      f'timestamp<="{end.strftime(_TS_FMT)}" AND ({reasons})'
  )
  command = [
      "gcloud",
      "logging",
      "read",
      log_filter,
      "--project",
      project_id,
      "--limit",
      str(limit),
      "--order",
      "ASC",
      "--format",
      "json",
  ]
  stdout = gcloud_read(command, "pod_events")
  if stdout is None:
    return [], -1
  try:
    raw = json.loads(stdout or "[]")
  except json.JSONDecodeError as exc:
    _query_errors.append({
        "query": "pod_events",
        "attempts": 1,
        "http_status": None,
        "error": f"unparseable gcloud JSON: {exc}"[:_ERROR_EXCERPT_CHARS],
    })
    return [], -1
  events = []
  for entry in raw:
    payload = entry.get("jsonPayload") or {}
    labels = (entry.get("resource") or {}).get("labels") or {}
    events.append({
        "timestamp": entry.get("timestamp", ""),
        "pod": labels.get("pod_name", ""),
        "reason": payload.get("reason", ""),
        "message": payload.get("message", ""),
        "source_host": (payload.get("source") or {}).get("host", ""),
    })
  return events, len(raw)


def summarize_pod_events(
    events: Sequence[dict[str, str]], max_samples: int = 2
) -> tuple[set[str], dict[str, Any]]:
  """Returns (nodes, pre_start_failures) from pod events.

  Nodes come from `Scheduled` messages and from kubelet `source.host`; both
  identify the node a pod was bound to even if no container ever started.

  Args:
    events: Dicts from query_pod_events().
    max_samples: Distinct sample messages kept per reason.

  Returns:
    (nodes, pre_start_failures).
  """
  nodes = set()
  counts = collections.Counter()
  samples = {}
  scheduled_pods = set()
  for event in events:
    reason = event["reason"]
    if reason == "Scheduled":
      match = SCHEDULED_RE.search(event["message"] or "")
      if match:
        nodes.add(match.group("node"))
        scheduled_pods.add(match.group("pod"))
      continue
    if event.get("source_host"):
      nodes.add(event["source_host"])
    counts[reason] += 1
    reason_samples = samples.setdefault(reason, [])
    message = (event["message"] or "")[:_SAMPLE_MESSAGE_CHARS]
    if len(reason_samples) < max_samples and message not in reason_samples:
      reason_samples.append(message)
  return nodes, {
      "pods_scheduled": len(scheduled_pods),
      "counts": dict(counts.most_common()),
      "samples": samples,
  }


def query_audit_pod_bindings(
    project_id: str,
    workload_name: str,
    start: datetime.datetime,
    end: datetime.datetime,
    limit: int,
    namespace: str = "",
) -> tuple[set[str], int]:
  """400-day Cloud Audit fallback resolving nodes via pods.bind / pods.create.

  When >30d `k8s_container` and pod-event logs have expired, Cloud Audit
  (`cloudaudit.googleapis.com/activity`) preserves scheduler binding and pod
  creation requests for 400 days.

  Args:
    project_id: GCP project ID.
    workload_name: Name of the workload.
    start: Window start timestamp.
    end: Window end timestamp.
    limit: Maximum log entries to fetch.
    namespace: Optional Kubernetes namespace filter.

  Returns:
    A tuple of (set of resolved node names, number of entries returned).
  """
  ns_clause = (
      f' AND protoPayload.resourceName:"namespaces/{namespace}/"'
      if namespace
      else ""
  )
  _, clean_name = log_query.parse_workload_spec(workload_name)
  log_filter = (
      'logName:"cloudaudit.googleapis.com%2Factivity" AND '
      '(protoPayload.methodName="io.k8s.core.v1.pods.bind" OR '
      'protoPayload.methodName="io.k8s.core.v1.pods.create") AND '
      f'protoPayload.resourceName:"{clean_name}-"'
      f"{ns_clause} AND "
      f'timestamp>="{start.strftime(_TS_FMT)}" AND '
      f'timestamp<="{end.strftime(_TS_FMT)}"'
  )
  command = [
      "gcloud",
      "logging",
      "read",
      log_filter,
      "--project",
      project_id,
      "--limit",
      str(limit),
      "--order",
      "ASC",
      "--format",
      "json",
  ]
  stdout = gcloud_read(command, "audit_pod_bindings")
  if stdout is None:
    return set(), -1
  try:
    raw = json.loads(stdout or "[]")
  except json.JSONDecodeError as exc:
    _query_errors.append({
        "query": "audit_pod_bindings",
        "attempts": 1,
        "http_status": None,
        "error": f"unparseable gcloud JSON: {exc}"[:_ERROR_EXCERPT_CHARS],
    })
    return set(), -1
  nodes: set[str] = set()
  for entry in raw:
    req = (entry.get("protoPayload") or {}).get("request") or {}
    if isinstance(req, dict):
      target = req.get("target")
      if isinstance(target, dict) and target.get("name"):
        nodes.add(str(target["name"]).strip())
      spec = req.get("spec")
      if isinstance(spec, dict) and spec.get("nodeName"):
        nodes.add(str(spec["nodeName"]).strip())
  return {n for n in nodes if n}, len(raw)


def _extract_nodes_from_obj(
    obj: Any,
    nodes: set[str],
    metadata: dict[str, Any] | None = None,
) -> None:
  """Recursively extracts node names and metadata from pre-resolved JSON."""
  if isinstance(obj, dict):
    node_name = obj.get("node_name")
    if isinstance(node_name, str) and node_name.strip():
      nodes.add(node_name.strip())
    if metadata is not None:
      orch = obj.get("orchestrator_type")
      if (
          isinstance(orch, str)
          and orch.strip()
          and not metadata.get("orchestrator_type")
      ):
        metadata["orchestrator_type"] = orch.strip()
      wlg = obj.get("workload_group_id")
      if (
          isinstance(wlg, str)
          and wlg.strip()
          and not metadata.get("workload_group_id")
      ):
        metadata["workload_group_id"] = wlg.strip()
      bcell = obj.get("zone_cell")
      if (
          isinstance(bcell, str)
          and bcell.strip()
          and not metadata.get("zone_cell")
      ):
        metadata["zone_cell"] = bcell.strip()
      bhost = obj.get("compute_host")
      if isinstance(bhost, str) and bhost.strip():
        metadata.setdefault("compute_hosts", set()).add(bhost.strip())
      inst_id = obj.get("gce_instance_id")
      if isinstance(inst_id, (str, int)) and str(inst_id).strip():
        metadata.setdefault("gce_instance_ids", set()).add(str(inst_id).strip())
      if isinstance(node_name, str) and node_name.strip():
        pod_name = str(obj.get("pod_name") or "").strip()
        metadata.setdefault("pod_to_node", []).append({
            "pod_name": pod_name,
            "node_name": node_name.strip(),
            "slice_index": obj.get("slice_index", obj.get("replica_index", "")),
            "worker_index": obj.get("worker_index", ""),
            "compute_host": str(bhost or "").strip(),
        })
    for key in (
        "node_to_host_map",
        "node_mapping",
        "pod_to_node",
        "nodes",
        "attempts",
    ):
      val = obj.get(key)
      if isinstance(val, list):
        for item in val:
          if isinstance(item, str) and item.strip():
            nodes.add(item.strip())
          elif isinstance(item, dict):
            _extract_nodes_from_obj(item, nodes, metadata)
      elif isinstance(val, dict):
        for k, v in val.items():
          if isinstance(k, str) and k.startswith("gke-"):
            nodes.add(k.strip())
          elif isinstance(v, dict):
            _extract_nodes_from_obj(v, nodes, metadata)
  elif isinstance(obj, list):
    for item in obj:
      if isinstance(item, str) and item.strip():
        nodes.add(item.strip())
      elif isinstance(item, dict):
        _extract_nodes_from_obj(item, nodes, metadata)


def load_metadata_from_timestamps_json(json_path: str) -> dict[str, Any]:
  """Extracts GKE nodes and orchestrator/cluster metadata from timestamps JSON."""
  path = json_path.lstrip("@").strip()
  empty: dict[str, Any] = {
      "nodes": set(),
      "orchestrator_type": "",
      "workload_group_id": "",
      "zone_cell": "",
      "compute_hosts": set(),
      "gce_instance_ids": set(),
      "pod_to_node": [],
  }
  if not path or not os.path.isfile(path):
    return empty
  try:
    with open(path, encoding="utf-8") as f:
      raw_text = f.read().strip()
  except OSError:
    return empty
  if not raw_text:
    return empty
  nodes: set[str] = set()
  try:
    parsed = json.loads(raw_text)
    _extract_nodes_from_obj(parsed, nodes, empty)
  except json.JSONDecodeError:
    for line in raw_text.splitlines():
      line = line.strip()
      if not line:
        continue
      try:
        row = json.loads(line)
      except json.JSONDecodeError:
        continue
      _extract_nodes_from_obj(row, nodes, empty)
  empty["nodes"] = nodes
  return empty


def load_nodes_from_timestamps_json(json_path: str) -> set[str]:
  """Extracts distinct GKE node names from pre-resolved mapping JSON file."""
  return load_metadata_from_timestamps_json(json_path)["nodes"]


def _parse_bool_flag(val: str | bool | None) -> bool:
  if isinstance(val, bool):
    return val
  if val is None:
    return True
  return str(val).strip().lower() in ("1", "true", "yes", "y", "on")


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Resolve the complete node set for a workload."
  )
  parser.add_argument("--workload_name", required=True)
  parser.add_argument("--project_id", required=True)
  parser.add_argument("--start", required=True, help="UTC YYYY-MM-DDTHH:MM:SSZ")
  parser.add_argument("--end", required=True, help="UTC YYYY-MM-DDTHH:MM:SSZ")
  parser.add_argument("--output_file", default="scratch/workload_nodes.json")
  parser.add_argument(
      "--expected_hosts",
      type=int,
      default=0,
      help=(
          "Expected TPU host count (slices x hosts_per_slice). 0 disables the"
          " check."
      ),
  )
  parser.add_argument("--slice_minutes", type=int, default=30)
  parser.add_argument(
      "--min_slice_minutes",
      type=int,
      default=5,
      help="Finest slice width to refine down to.",
  )
  parser.add_argument(
      "--max_refinements",
      type=int,
      default=4,
      help="How many times to halve the width of saturated intervals.",
  )
  parser.add_argument(
      "--max_workers",
      "--max_concurrent_workers",
      dest="max_workers",
      type=int,
      default=8,
      help="Concurrent Cloud Logging queries.",
  )
  parser.add_argument("--limit", type=int, default=5000)
  parser.add_argument(
      "--cluster_name", default="", help="Optional exact cluster scope."
  )
  parser.add_argument(
      "--namespace", default="", help="Optional exact namespace scope."
  )
  parser.add_argument(
      "--timestamps_json",
      default="",
      help=(
          "Optional pre-resolved timestamps and node-mapping JSON path."
          " When populated with GKE nodes, skips Cloud Logging slice queries."
      ),
  )
  parser.add_argument(
      "--use_telemetry_fallback",
      "--use-telemetry-fallback",
      dest="use_telemetry_fallback",
      nargs="?",
      const=True,
      default=False,
      type=_parse_bool_flag,
      help=(
          "Reserved for internal environments (unsupported in the external"
          " release)."
      ),
  )
  args = parser.parse_args()

  _query_errors.clear()
  start, end = parse_ts(args.start), parse_ts(args.end)
  if end <= start:
    print("Error: --end must be after --start", file=sys.stderr)
    sys.exit(1)

  ts_candidate = args.timestamps_json.strip()
  candidate_is_public = False
  if not ts_candidate:
    for default_candidate, is_pub in (
        (
            log_query.resolve_scratch_path(
                f"scratch/timestamps_{args.workload_name}.json"
            ),
            True,
        ),
        (
            log_query.resolve_scratch_path(
                f"scratch/workload_timestamps_{args.workload_name}.json"
            ),
            False,
        ),
    ):
      if os.path.isfile(default_candidate):
        ts_candidate = default_candidate
        candidate_is_public = is_pub
        break
  else:
    candidate_is_public = "legacy_timestamps" not in os.path.basename(
        ts_candidate
    )

  preloaded_meta: dict[str, Any] = (
      load_metadata_from_timestamps_json(ts_candidate)
      if ts_candidate
      else {"nodes": set()}
  )
  ts_nodes: set[str] = set(preloaded_meta.get("nodes") or ())
  orchestrator_type = str(preloaded_meta.get("orchestrator_type") or "")
  workload_group_id = str(
      preloaded_meta.get("workload_group_id") or args.workload_name
  )
  pod_to_node: list[dict[str, Any]] = list(
      preloaded_meta.get("pod_to_node") or ()
  )
  gce_instance_ids: set[str] = set(preloaded_meta.get("gce_instance_ids") or ())
  compute_hosts: list[str] = sorted(
      set(preloaded_meta.get("compute_hosts") or ())
  )
  zone_cell = str(preloaded_meta.get("zone_cell") or "")

  mon_res: dict[str, Any] = {"nodes": set()}
  if not ts_nodes:
    mon_res = discover_nodes_via_monitoring(
        project_id=args.project_id,
        workload_name=args.workload_name,
        start=start,
        end=end,
        cluster_name=args.cluster_name,
        namespace=args.namespace,
    )

  if ts_nodes:
    nodes = ts_nodes
    selector_mode = (
        "public_timestamps" if candidate_is_public else "timestamps_json"
    )
    node_source = (
        "public_timestamps_json" if candidate_is_public else "task_mapping"
    )
    converged = True
    passes = []
    total_failed = 0
    saturated_slices = 0
    total_queries = 0
    warnings = []
    pre_start_failures = {}
  elif mon_res.get("nodes"):
    nodes = set(mon_res["nodes"])
    pod_to_node = list(mon_res.get("pod_to_node") or pod_to_node)
    gce_instance_ids |= set(mon_res.get("gce_instance_ids") or ())
    orchestrator_type = str(
        mon_res.get("orchestrator_type") or orchestrator_type
    )
    workload_group_id = str(
        mon_res.get("workload_group_id") or workload_group_id
    )
    selector_mode = "monitoring"
    node_source = "cloud_monitoring"
    tpu_nodes = [node for node in nodes if "-tpu-" in node]
    converged = not (
        args.expected_hosts and len(tpu_nodes) < args.expected_hosts
    )
    passes = []
    total_failed = 0
    saturated_slices = 0
    total_queries = 1
    warnings = []
    pre_start_failures = {}
  else:
    access_denied_exc: log_query.LoggingQueryError | None = None
    selector = ""
    selector_mode = "label"
    try:
      log_query.preflight(args.project_id)
      selector, selector_mode = log_query.choose_workload_selector(
          args.project_id,
          args.workload_name,
          args.start,
          args.end,
          args.cluster_name,
          args.namespace,
      )
      if selector_mode == "substring":
        multi_sel = build_multi_orchestrator_log_selector(
            args.workload_name, args.cluster_name, args.namespace
        )
        selector = f"({selector} OR {multi_sel})"
    except log_query.LoggingQueryError as exc:
      if args.use_telemetry_fallback and exc.kind == "access":
        access_denied_exc = exc
      else:
        log_query.fail(exc, "resolve-workload-nodes pre-flight")

    nodes = set()
    passes = []
    total_failed = 0
    saturated_slices = 0
    total_queries = 0
    warnings = []
    node_source = "none"
    pre_start_failures = {}
    converged = False

    if access_denied_exc is None:
      base_filter = " AND ".join(
          ['resource.type="k8s_container"', selector]
          + log_query.scope_clauses(args.cluster_name, args.namespace)
      )

      # Adaptive subdivision, executed concurrently.
      #
      # Only intervals that actually saturated the entry cap are subdivided --
      # re-slicing the whole window on every pass repeats work already done and
      # grows the call count geometrically (uniform refinement over this window
      # issued 35 queries where adaptive subdivision needs a fraction of that).
      # A slice that came back under the cap was not truncated, so every node in
      # it has already been seen and it never needs revisiting.
      pending = list(slice_window(start, end, args.slice_minutes))
      minutes = args.slice_minutes

      for _ in range(args.max_refinements + 1):
        if not pending:
          converged = True
          break

        results = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=args.max_workers
        ) as pool:
          futures = {
              pool.submit(
                  query_nodes,
                  args.project_id,
                  base_filter,
                  start_ts,
                  end_ts,
                  args.limit,
              ): (start_ts, end_ts)
              for start_ts, end_ts in pending
          }
          for fut in concurrent.futures.as_completed(futures):
            start_ts, end_ts = futures[fut]
            try:
              found, returned = fut.result()
            except log_query.LoggingQueryError as exc:
              if exc.kind in ("access", "transient"):
                pool.shutdown(wait=False, cancel_futures=True)
                if args.use_telemetry_fallback and exc.kind == "access":
                  access_denied_exc = exc
                  break
                log_query.fail(
                    exc, f"resolve-workload-nodes slice {start_ts}-{end_ts}"
                )
              print(
                  f"Warning: slice {start_ts}-{end_ts} failed: {exc}",
                  file=sys.stderr,
              )
              found, returned = set(), -1
            except (
                subprocess.SubprocessError,
                OSError,
                json.JSONDecodeError,
                KeyError,
                ValueError,
            ) as exc:
              print(
                  f"Warning: slice {start_ts}-{end_ts} raised {exc}",
                  file=sys.stderr,
              )
              found, returned = set(), -1
            results.append((start_ts, end_ts, found, returned))

        if access_denied_exc is not None:
          break

        before = len(nodes)
        saturated_intervals = []
        failed_intervals = []
        for start_ts, end_ts, found, returned in results:
          nodes |= found
          if returned < 0:
            failed_intervals.append((start_ts, end_ts))
          elif returned >= args.limit:
            saturated_intervals.append((start_ts, end_ts))

        added = len(nodes) - before
        passes.append({
            "slice_minutes": minutes,
            "intervals_queried": len(pending),
            "nodes_total": len(nodes),
            "nodes_added": added,
            "saturated_intervals": len(saturated_intervals),
            "failed_intervals": len(failed_intervals),
        })
        total_failed += len(failed_intervals)

        if not saturated_intervals:
          converged = True
          break
        if added == 0 and len(passes) > 1:
          converged = True
          break
        if minutes <= args.min_slice_minutes:
          break

        minutes = max(args.min_slice_minutes, minutes // 2)
        pending = []
        for start_ts, end_ts in saturated_intervals:
          pending.extend(slice_window(start_ts, end_ts, minutes))

      saturated_slices = passes[-1]["saturated_intervals"] if passes else 0
      total_queries = sum(
          refinement_pass["intervals_queried"] for refinement_pass in passes
      )
      node_source = "container_logs" if nodes else "none"

      if not nodes and access_denied_exc is None:
        # No container ever logged: fall back to pod events so the agent still
        # gets a scoped node set AND sees why the containers never started.
        events, returned = query_pod_events(
            args.project_id, args.workload_name, start, end, args.limit
        )
        total_queries += 1
        event_nodes, pre_start_failures = summarize_pod_events(events)
        pre_start_failures["events_examined"] = len(events)
        if returned < 0:
          warnings.append(
              "Pod event fallback query FAILED; containers logged nothing and"
              " the node set could not be derived from events either."
          )
        elif returned >= args.limit:
          warnings.append(
              f"Pod event fallback hit --limit ({args.limit}); node set and"
              " pre_start_failures may be truncated. Raise --limit."
          )
        if event_nodes:
          nodes = event_nodes
          node_source = "pod_events"
        elif returned >= 0:
          audit_nodes, audit_returned = query_audit_pod_bindings(
              args.project_id,
              args.workload_name,
              start,
              end,
              args.limit,
              namespace=args.namespace,
          )
          total_queries += 1
          if audit_returned < 0:
            warnings.append(
                "Cloud Audit pod-binding fallback query FAILED after container"
                " logs and pod events returned empty."
            )
          elif audit_nodes:
            nodes = audit_nodes
            node_source = "cloudaudit_bindings"
            warnings.append(
                "Container logs and pod events were empty/expired (>30d); "
                "resolved nodes from 400-day Cloud Audit pod bindings."
            )

    if not nodes and args.use_telemetry_fallback:
      try:
        telemetry_res = query_telemetry_pods_and_nodes_fallback(
            workload_name=args.workload_name,
            start=start,
            end=end,
            project_id=args.project_id,
            cluster_name=args.cluster_name,
            namespace=args.namespace,
        )
      except NotImplementedError as exc:
        warnings.append(str(exc))
        telemetry_res = None
      if telemetry_res and telemetry_res["nodes"]:
        nodes = telemetry_res["nodes"]
        node_source = "telemetry_pods_and_nodes"
        selector_mode = "telemetry_fallback"
        converged = True
        total_failed = 0
        warnings = [
            w for w in warnings if "Pod event fallback query FAILED" not in w
        ]
        orchestrator_type = (
            telemetry_res.get("orchestrator_type") or orchestrator_type
        )
        workload_group_id = (
            telemetry_res.get("workload_group_id") or workload_group_id
        )
        pod_to_node = telemetry_res.get("pod_to_node") or pod_to_node
        gce_instance_ids |= set(telemetry_res.get("gce_instance_ids") or ())
        compute_hosts = sorted(
            set(compute_hosts) | set(telemetry_res.get("compute_hosts") or ())
        )
        zone_cell = telemetry_res.get("zone_cell") or zone_cell
      elif access_denied_exc is not None:
        log_query.fail(
            access_denied_exc,
            "resolve-workload-nodes pre-flight (Cloud Logging empty)",
        )

  if not orchestrator_type:
    orchestrator_type = "JOBSET" if selector_mode == "label" else "UNKNOWN"

  groups = {}
  for node in sorted(nodes):
    groups.setdefault(group_of(node), []).append(node)

  if total_failed:
    warnings.append(
        f"{total_failed} slice quer(y/ies) FAILED to execute. The node set is "
        "not verifiable and must not be treated as complete; re-run once the "
        "underlying gcloud error is resolved."
    )
  if not nodes:
    warnings.append(
        "No nodes resolved from container logs or pod events. Check the"
        " workload name prefix, window and project before scoping by node."
    )
  if saturated_slices and not converged:
    warnings.append(
        f"Node set may be incomplete: {saturated_slices} interval(s) still hit"
        f" the entry cap at {passes[-1]['slice_minutes']}m width. Lower"
        " --min_slice_minutes or raise --limit."
    )
  if args.expected_hosts:
    # The head/CPU node is not a TPU host, so compare on TPU groups only.
    tpu_nodes = [node for node in nodes if "-tpu-" in node]
    if len(tpu_nodes) < args.expected_hosts:
      warnings.append(
          f"INCOMPLETE: resolved {len(tpu_nodes)} TPU nodes but expected "
          f"{args.expected_hosts}. Downstream hardware analysis MUST NOT be "
          "treated as fleet-wide until this is reconciled."
      )

  node_filter_clause, node_name_filter_clause = make_clauses(nodes, groups)

  report = {
      "workload_name": args.workload_name,
      "project_id": args.project_id,
      "window": {"start": args.start, "end": args.end},
      "selector_mode": selector_mode,
      "orchestrator_type": orchestrator_type,
      "workload_group_id": workload_group_id,
      "total_nodes": len(nodes),
      "node_source": node_source,
      "pre_start_failures": pre_start_failures,
      "node_groups": {
          group: len(members) for group, members in sorted(groups.items())
      },
      "converged": converged,
      "queries_issued": total_queries,
      "refinement_passes": passes,
      "node_filter_clause": node_filter_clause,
      "node_name_filter_clause": node_name_filter_clause,
      "nodes": sorted(nodes),
      "pod_to_node": pod_to_node,
      "gce_instance_ids": sorted(gce_instance_ids),
      "compute_hosts": compute_hosts,
      "zone_cell": zone_cell,
      "completeness_warnings": warnings,
      "query_errors": list(_query_errors),
      "status": "INCOMPLETE" if warnings else "COMPLETE",
  }

  output_file = log_query.resolve_scratch_path(args.output_file)
  out_dir = os.path.dirname(os.path.abspath(output_file))
  if out_dir:
    os.makedirs(out_dir, exist_ok=True)
  with open(output_file, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

  print(json.dumps({k: v for k, v in report.items() if k != "nodes"}, indent=2))
  print(f"\nFull node list written to {output_file}", file=sys.stderr)
  for warning in warnings:
    print(f"WARNING: {warning}", file=sys.stderr)


if __name__ == "__main__":
  main()

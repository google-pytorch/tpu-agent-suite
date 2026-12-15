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
"""Queries workload timestamps via Cloud Logging."""

import argparse
from collections.abc import Mapping, Sequence
import concurrent.futures
import datetime
import functools
import importlib
import json
import logging
import os
import re
import subprocess
import sys
from typing import Any, TypedDict
import urllib.error
import urllib.parse
import urllib.request

if __package__:
  log_query = importlib.import_module(".log_query", __package__)
else:
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  log_query = importlib.import_module("log_query")

_TS_FMT = "%Y-%m-%dT%H:%M:%SZ"
_DEFAULT_WINDOW_DAYS = 30
_LARGE_RANGE_THRESHOLD = datetime.timedelta(days=35)
_PROBE_CHUNK_SIZE = datetime.timedelta(days=14)
_CLUSTER_GAP_THRESHOLD = datetime.timedelta(days=7)
_POD_SUFFIX_RE = re.compile(r"-[a-z0-9]{5}$")
_TWO_DIGIT_TZ_RE = re.compile(r"([+-]\d{2})$")
_SUBSECOND_RE = re.compile(r"\.\d+")
_YYYYMMDD_TOKEN_RE = re.compile(r"(?:^|-)(\d{4})(\d{2})(\d{2})(?=-|$)")
_MMDD_TOKEN_RE = re.compile(r"(?:^|-)(\d{2})(\d{2})(?=-|$)")
_NON_DATE_4DIGIT_TOKENS = frozenset({
    "0064",
    "0128",
    "0256",
    "0512",
    "1024",
    "2048",
    "4096",
    "8192",
})


def _infer_date_window_from_name(
    jobset_name: str, now: datetime.datetime
) -> tuple[str, str] | None:
  """Infers narrow [date - 1d, date + 7d] window if name encodes a date.

  Args:
    jobset_name: Workload or JobSet name that may contain a hyphen-delimited
      YYYYMMDD or MMDD date token.
    now: Current UTC datetime used to bound the inferred window and resolve the
      year for MMDD tokens.

  Returns:
    A `(start_timestamp, end_timestamp)` tuple of UTC RFC3339 strings covering
    `[date - 1d, min(now, date + 7d)]`, or `None` if `jobset_name` does not
    contain a valid date token or if the inferred start date is not before
    `now`.
  """
  m8 = _YYYYMMDD_TOKEN_RE.search(jobset_name or "")
  if m8:
    year, month, day = int(m8.group(1)), int(m8.group(2)), int(m8.group(3))
    try:
      dt = datetime.datetime(year, month, day, tzinfo=datetime.timezone.utc)
      start_dt = dt - datetime.timedelta(days=1)
      end_dt = min(now, dt + datetime.timedelta(days=7))
      if start_dt < end_dt:
        return start_dt.strftime(_TS_FMT), end_dt.strftime(_TS_FMT)
    except ValueError:
      pass
  for m4 in reversed(list(_MMDD_TOKEN_RE.finditer(jobset_name or ""))):
    token = m4.group(1) + m4.group(2)
    if token in _NON_DATE_4DIGIT_TOKENS:
      continue
    month, day = int(m4.group(1)), int(m4.group(2))
    if not (1 <= month <= 12 and 1 <= day <= 31):
      continue
    for year in (now.year, now.year - 1):
      try:
        dt = datetime.datetime(year, month, day, tzinfo=datetime.timezone.utc)
      except ValueError:
        continue
      start_dt = dt - datetime.timedelta(days=1)
      if start_dt <= now:
        end_dt = min(now, dt + datetime.timedelta(days=7))
        if start_dt < end_dt:
          return start_dt.strftime(_TS_FMT), end_dt.strftime(_TS_FMT)
  return None


def format_timestamp(ts_str: str) -> str:
  """Formats timestamp string to standard UTC RFC3339 (YYYY-MM-DDTHH:MM:SSZ)."""
  ts_str = ts_str.strip().strip('"').strip("'")
  if not ts_str or ts_str.upper() in ("NULL", "NONE"):
    return ""

  # Standardize separators
  ts_str = ts_str.replace(" ", "T")

  # Standardize trailing Z to +00:00
  if ts_str.endswith("Z"):
    ts_str = ts_str[:-1] + "+00:00"

  # If it ends with -XX or +XX (2-digit timezone), pad it to -XX:00
  if _TWO_DIGIT_TZ_RE.search(ts_str):
    ts_str = ts_str + ":00"

  # Remove subseconds (anything after dot up to the timezone offset or end)
  ts_str = _SUBSECOND_RE.sub("", ts_str)

  try:
    parsed_dt = datetime.datetime.fromisoformat(ts_str)
    if parsed_dt.tzinfo is not None:
      parsed_dt = parsed_dt.astimezone(datetime.timezone.utc)
    else:
      parsed_dt = parsed_dt.replace(tzinfo=datetime.timezone.utc)
    return parsed_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
  except (ValueError, TypeError, OverflowError):
    for time_format in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
      try:
        parsed_dt = datetime.datetime.strptime(ts_str, time_format).replace(
            tzinfo=datetime.timezone.utc
        )
        return parsed_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
      except ValueError:
        # Try the next candidate timestamp format.
        pass
    print(f"Failed to parse timestamp '{ts_str}'", file=sys.stderr)
    return ts_str


def parse_utc_timestamp(ts_str: str) -> datetime.datetime | None:
  """Parses RFC3339/ISO UTC timestamp string into a datetime object."""
  if not ts_str:
    return None
  normalized_ts = ts_str.strip()
  if normalized_ts.endswith("Z"):
    normalized_ts = normalized_ts[:-1] + "+00:00"
  try:
    parsed_dt = datetime.datetime.fromisoformat(normalized_ts)
    if parsed_dt.tzinfo is not None:
      return parsed_dt.astimezone(datetime.timezone.utc)
    return parsed_dt.replace(tzinfo=datetime.timezone.utc)
  except (ValueError, TypeError):
    for time_format in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
      try:
        return datetime.datetime.strptime(normalized_ts, time_format).replace(
            tzinfo=datetime.timezone.utc
        )
      except ValueError:
        # Try the next candidate timestamp format.
        pass
    return None


def _get_mapping_value(mapping: Any, key: str, default: str = "") -> str:
  """Safely extracts a string value from a dict, proto map, or Struct."""
  if mapping is None:
    return default
  if isinstance(mapping, dict):
    val = mapping.get(key, default)
    return str(val) if val is not None else default
  if hasattr(mapping, "fields") and key in mapping.fields:
    field = mapping.fields[key]
    for attr in ("string_value", "number_value", "bool_value"):
      if hasattr(field, attr):
        val = getattr(field, attr)
        if val not in ("", None):
          return str(val)
  try:
    if key in mapping:
      val = mapping[key]
      if hasattr(val, "string_value"):
        return str(val.string_value)
      return str(val) if val is not None else default
  except (TypeError, KeyError):
    pass
  if hasattr(mapping, "get"):
    try:
      val = mapping.get(key, default)
      return str(val) if val is not None else default
    except TypeError:
      pass
  return default


def _extract_series_resource_labels(ts: Any) -> dict[str, str]:
  """Extracts resource.labels from a TimeSeries proto or JSON dict."""
  if isinstance(ts, dict):
    res = ts.get("resource", {})
    labels = res.get("labels", {}) if isinstance(res, dict) else {}
    return {str(k): str(v) for k, v in labels.items() if v is not None}
  res = getattr(ts, "resource", None)
  labels = getattr(res, "labels", None) if res is not None else None
  if labels is not None and hasattr(labels, "items"):
    return {str(k): str(v) for k, v in labels.items() if v is not None}
  return {}


def _extract_series_user_labels(ts: Any) -> dict[str, str]:
  """Extracts metadata.user_labels from a TimeSeries proto or JSON dict."""
  if isinstance(ts, dict):
    meta = ts.get("metadata", {})
    if not isinstance(meta, dict):
      return {}
    ul = meta.get("userLabels", meta.get("user_labels", {}))
    if isinstance(ul, dict):
      return {str(k): str(v) for k, v in ul.items() if v is not None}
    return {}
  meta = getattr(ts, "metadata", None)
  ul = getattr(meta, "user_labels", None) if meta is not None else None
  if ul is not None and hasattr(ul, "items"):
    return {str(k): str(v) for k, v in ul.items() if v is not None}
  return {}


def _extract_series_system_labels(ts: Any) -> dict[str, str]:
  """Extracts metadata.system_labels from a TimeSeries proto or JSON dict."""
  if isinstance(ts, dict):
    meta = ts.get("metadata", {})
    if not isinstance(meta, dict):
      return {}
    sl = meta.get("systemLabels", meta.get("system_labels", {}))
    if isinstance(sl, dict):
      if "fields" in sl and isinstance(sl["fields"], dict):
        out = {}
        for k, v in sl["fields"].items():
          if isinstance(v, dict):
            for vk in ("stringValue", "string_value", "numberValue"):
              if vk in v and v[vk] is not None:
                out[str(k)] = str(v[vk])
                break
          elif v is not None:
            out[str(k)] = str(v)
        return out
      return {str(k): str(v) for k, v in sl.items() if v is not None}
    return {}
  meta = getattr(ts, "metadata", None)
  sl = getattr(meta, "system_labels", None) if meta is not None else None
  if sl is None:
    return {}
  if hasattr(sl, "fields"):
    out = {}
    for k in sl.fields:
      out[str(k)] = _get_mapping_value(sl, k)
    return out
  if hasattr(sl, "items"):
    out = {}
    for k, v in sl.items():
      if hasattr(v, "string_value"):
        out[str(k)] = str(v.string_value)
      elif v is not None:
        out[str(k)] = str(v)
    return out
  return {}


def _extract_point_timestamps(ts: Any) -> list[str]:
  """Extracts formatted UTC RFC3339 timestamps from TimeSeries points."""
  points = (
      ts.get("points", [])
      if isinstance(ts, dict)
      else getattr(ts, "points", [])
  )
  timestamps: list[str] = []
  for pt in points or []:
    raw_end = ""
    if isinstance(pt, dict):
      interval = pt.get("interval", {})
      if isinstance(interval, dict):
        raw_end = str(interval.get("endTime") or interval.get("end_time") or "")
    else:
      interval = getattr(pt, "interval", None)
      end_time = getattr(interval, "end_time", None) if interval else None
      if end_time is not None:
        if hasattr(end_time, "isoformat"):
          raw_end = end_time.isoformat()
        elif hasattr(end_time, "ToJsonString"):
          raw_end = end_time.ToJsonString()
        elif hasattr(end_time, "seconds"):
          dt = datetime.datetime.fromtimestamp(
              end_time.seconds, tz=datetime.timezone.utc
          )
          raw_end = dt.strftime(_TS_FMT)
        else:
          raw_end = str(end_time)
    if raw_end:
      formatted = format_timestamp(raw_end)
      if formatted:
        timestamps.append(formatted)
  return timestamps


def _extract_point_values(ts: Any) -> list[tuple[str, float]]:
  """Extracts (formatted_utc_timestamp, numeric_value) pairs from TimeSeries."""
  points = (
      ts.get("points", [])
      if isinstance(ts, dict)
      else getattr(ts, "points", [])
  )
  pairs: list[tuple[str, float]] = []
  for pt in points or []:
    raw_end = ""
    num_val: float | None = None
    if isinstance(pt, dict):
      interval = pt.get("interval", {})
      if isinstance(interval, dict):
        raw_end = str(interval.get("endTime") or interval.get("end_time") or "")
      val_obj = pt.get("value", {})
      if isinstance(val_obj, dict):
        for vk in ("doubleValue", "double_value", "int64Value", "int64_value"):
          if vk in val_obj and val_obj[vk] is not None:
            try:
              num_val = float(val_obj[vk])
            except (ValueError, TypeError):
              num_val = None
            break
    else:
      interval = getattr(pt, "interval", None)
      end_time = getattr(interval, "end_time", None) if interval else None
      if end_time is not None:
        if hasattr(end_time, "isoformat"):
          raw_end = end_time.isoformat()
        elif hasattr(end_time, "ToJsonString"):
          raw_end = end_time.ToJsonString()
        elif hasattr(end_time, "seconds"):
          dt = datetime.datetime.fromtimestamp(
              end_time.seconds, tz=datetime.timezone.utc
          )
          raw_end = dt.strftime(_TS_FMT)
        else:
          raw_end = str(end_time)
      val_obj = getattr(pt, "value", None)
      if val_obj is not None:
        pb_obj = getattr(val_obj, "_pb", val_obj)
        which_fn = getattr(pb_obj, "WhichOneof", None)
        active_field = which_fn("value") if callable(which_fn) else None
        if active_field in ("double_value", "int64_value"):
          raw_v = getattr(val_obj, active_field, None)
          if raw_v is not None:
            try:
              num_val = float(raw_v)
            except (ValueError, TypeError):
              num_val = None
        else:
          for attr in ("double_value", "int64_value"):
            if hasattr(val_obj, attr):
              raw_v = getattr(val_obj, attr)
              if raw_v is not None:
                try:
                  num_val = float(raw_v)
                except (ValueError, TypeError):
                  num_val = None
                break
    if num_val is not None:
      formatted = format_timestamp(raw_end)
      if formatted:
        pairs.append((formatted, num_val))
  pairs.sort(key=lambda item: item[0])
  return pairs


_CACHED_MONITORING_TOKEN: str = ""
_PRIMARY_CONTAINERS = frozenset(
    {"jax-tpu", "user-workload", "pathways-worker", "worker", "main"}
)


def _get_monitoring_access_token() -> str:
  """Returns an OAuth2 access token for Cloud Monitoring REST calls."""
  global _CACHED_MONITORING_TOKEN
  if _CACHED_MONITORING_TOKEN:
    return _CACHED_MONITORING_TOKEN
  for cmd in (
      [
          "gcloud",
          "auth",
          "application-default",
          "print-access-token",
          "--quiet",
      ],
      ["gcloud", "auth", "print-access-token", "--quiet"],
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
    aggregation: dict[str, Any] | None = None,
) -> list[dict[str, Any]] | None:
  """Queries Cloud Monitoring v3 timeSeries REST endpoint with pagination.

  Args:
    project_id: GCP project ID or numeric identifier.
    filter_str: Cloud Monitoring metric and resource filter string.
    start_time: RFC3339 start timestamp for the query window.
    end_time: RFC3339 end timestamp for the query window.
    aggregation: Optional alignment and reduction parameters.

  Returns:
    List of time series dicts on success (empty list `[]` means zero matching
    series), or `None` if token retrieval or the REST request failed (prompting
    fallback to the SDK or CLI runner).
  """
  token = _get_monitoring_access_token()
  if not token:
    return None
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
    if aggregation:
      if aggregation.get("alignmentPeriod"):
        params["aggregation.alignmentPeriod"] = aggregation["alignmentPeriod"]
      if aggregation.get("perSeriesAligner"):
        params["aggregation.perSeriesAligner"] = aggregation["perSeriesAligner"]
      if aggregation.get("crossSeriesReducer"):
        params["aggregation.crossSeriesReducer"] = aggregation[
            "crossSeriesReducer"
        ]
      if aggregation.get("groupByFields"):
        params["aggregation.groupByFields"] = list(aggregation["groupByFields"])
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
      return None
    if not isinstance(data, dict):
      return None
    series = data.get("timeSeries", [])
    if isinstance(series, list):
      all_series.extend(series)
    page_token = str(data.get("nextPageToken", "") or "")
    if not page_token:
      break
  return all_series


def _query_monitoring_time_series(
    project_id: str,
    filter_str: str,
    start_time: str,
    end_time: str,
    aggregation: dict[str, Any] | None = None,
    client: Any = None,
) -> list[Any]:
  """Queries Cloud Monitoring time series via client, REST API, or SDK."""
  if client is not None:
    start_dt = parse_utc_timestamp(start_time)
    end_dt = parse_utc_timestamp(end_time)
    interval_dict: dict[str, Any] = {}
    if start_dt is not None:
      interval_dict["start_time"] = start_dt
    if end_dt is not None:
      interval_dict["end_time"] = end_dt
    request: dict[str, Any] = {
        "name": f"projects/{project_id}",
        "filter": filter_str,
        "interval": interval_dict,
        "view": 0,  # FULL view
    }
    if aggregation is not None:
      request["aggregation"] = aggregation
    return list(client.list_time_series(request=request))

  rest_series = _query_monitoring_rest_api(
      project_id=project_id,
      filter_str=filter_str,
      start_time=start_time,
      end_time=end_time,
      aggregation=aggregation,
  )
  if rest_series is not None:
    return rest_series
  try:
    monitoring_v3 = importlib.import_module("google.cloud.monitoring_v3")
  except ImportError:
    return []
  google_api_error: type[Exception] = RuntimeError
  try:
    api_exceptions = importlib.import_module("google.api_core.exceptions")
    candidate_error = getattr(api_exceptions, "GoogleAPIError", None)
    if isinstance(candidate_error, type) and issubclass(
        candidate_error, Exception
    ):
      google_api_error = candidate_error
  except ImportError:
    pass
  try:
    sdk_client = monitoring_v3.MetricServiceClient()
    start_dt = parse_utc_timestamp(start_time)
    end_dt = parse_utc_timestamp(end_time)
    interval = monitoring_v3.TimeInterval(start_time=start_dt, end_time=end_dt)
    sdk_req: dict[str, Any] = {
        "name": f"projects/{project_id}",
        "filter": filter_str,
        "interval": interval,
        "view": monitoring_v3.ListTimeSeriesRequest.TimeSeriesView.FULL,
    }
    if aggregation is not None:
      sdk_req["aggregation"] = aggregation
    results = sdk_client.list_time_series(request=sdk_req)
    return list(results)
  except (
      OSError,
      TimeoutError,
      RuntimeError,
      ValueError,
      google_api_error,
  ) as err:
    logging.warning("Cloud Monitoring SDK request failed: %s", err)
    return []


def _parse_node_series(
    series: Sequence[Any],
    meta_by_node: dict[tuple[str, str], dict[str, str]],
) -> None:
  """Extracts GKE node pool, accelerator, topology, and zone labels from series.

  Args:
    series: Sequence of `k8s_node` TimeSeries dicts or protos.
    meta_by_node: Mutable dictionary keyed by `(cluster_name, node_name)` to
      populate with discovered node metadata fields.
  """
  for ts in series:
    r_labels = _extract_series_resource_labels(ts)
    u_labels = _extract_series_user_labels(ts)
    s_labels = _extract_series_system_labels(ts)
    c_name = r_labels.get("cluster_name", "")
    n_name = r_labels.get("node_name", "")
    if not n_name:
      continue
    node_pool = u_labels.get("cloud.google.com/gke-nodepool", "")
    accel = u_labels.get(
        "cloud.google.com/gke-tpu-accelerator",
        u_labels.get("cloud.google.com/gke-accelerator", ""),
    )
    tpu_topo = u_labels.get("cloud.google.com/gke-tpu-topology", "")
    prov = u_labels.get("cloud.google.com/gke-provisioning", "")
    m_type = s_labels.get(
        "machine_type", u_labels.get("node.kubernetes.io/instance-type", "")
    )
    n_zone = s_labels.get(
        "node_zone", u_labels.get("topology.kubernetes.io/zone", "")
    )
    entry = meta_by_node.setdefault(
        (c_name, n_name),
        {
            "node_pool": "",
            "accelerator_type": "",
            "tpu_topology": "",
            "provisioning": "",
            "machine_type": "",
            "zone": "",
        },
    )
    if node_pool and not entry["node_pool"]:
      entry["node_pool"] = node_pool
    if accel and not entry["accelerator_type"]:
      entry["accelerator_type"] = accel
    if tpu_topo and not entry["tpu_topology"]:
      entry["tpu_topology"] = tpu_topo
    if prov and not entry["provisioning"]:
      entry["provisioning"] = prov
    if m_type and not entry["machine_type"]:
      entry["machine_type"] = m_type
    if n_zone and not entry["zone"]:
      entry["zone"] = n_zone


def _node_name_clause(names: Sequence[str]) -> str:
  """Builds a Cloud Monitoring filter clause matching `resource.label.node_name`.

  Args:
    names: Non-empty sequence of GKE node names to match.

  Returns:
    A Cloud Monitoring filter fragment starting with ` AND `.
  """
  if len(names) == 1:
    return f' AND resource.label."node_name" = "{names[0]}"'
  quoted = ", ".join(f'"{n}"' for n in names)
  return f' AND resource.label."node_name" = one_of({quoted})'


class JobSetNodeMappingRecord(TypedDict):
  """Pod and node mapping record discovered via public Cloud Monitoring."""

  first_occurrence: str
  last_occurrence: str
  jobset_name: str
  restart_attempt: int
  pod_name: str
  slice_index: int
  worker_index: int
  project: str
  accelerator_type: str
  node_name: str
  node_pool: str
  node_pool_name: str
  cluster_name: str
  location: str
  zone: str
  namespace_name: str
  replicatedjob_name: str
  container_name: str
  machine_type: str
  tpu_topology: str
  provisioning: str
  gce_instance_id: str


def fetch_jobset_mapping_public(
    project_id: str,
    jobset_name: str,
    start_time: str,
    end_time: str,
    restart_attempt: int | None = None,
    client: Any = None,
) -> list[JobSetNodeMappingRecord]:
  """Queries public Cloud Monitoring metrics to reconstruct JobSet pod/node mapping.

  even after the GKE cluster is deleted) by joining three public Cloud
  Monitoring time series:
    1. `k8s_container` (`kubernetes.io/container/uptime`)
    2. `k8s_node` (`kubernetes.io/node/cpu/core_usage_time`)
    3. `gce_instance` (`compute.googleapis.com/instance/uptime`)

  Args:
    project_id: GCP project ID or number.
    jobset_name: JobSet workload name.
    start_time: Window start timestamp (RFC3339).
    end_time: Window end timestamp (RFC3339).
    restart_attempt: Optional restart attempt filter (when >= 0).
    client: Optional `MetricServiceClient` instance for testing or SDK calls.

  Returns:
    List of per-pod/node mapping dictionaries sorted by
    `(restart_attempt, slice_index, worker_index, pod_name)`.
  """
  container_filter = (
      'resource.type = "k8s_container" AND '
      'metric.type = "kubernetes.io/container/uptime" AND '
      f'metadata.user_labels."jobset.sigs.k8s.io/jobset-name" = "{jobset_name}"'
  )
  if restart_attempt is not None and restart_attempt >= 0:
    container_filter += (
        ' AND metadata.user_labels."jobset.sigs.k8s.io/restart-attempt" ='
        f' "{restart_attempt}"'
    )

  container_agg: dict[str, Any] = {
      "alignmentPeriod": "300s",
      "perSeriesAligner": "ALIGN_MAX",
      "crossSeriesReducer": "REDUCE_MAX",
      "groupByFields": [
          'resource.label."project_id"',
          'resource.label."cluster_name"',
          'resource.label."location"',
          'resource.label."namespace_name"',
          'resource.label."pod_name"',
          'resource.label."container_name"',
          'metadata.system_labels."node_name"',
          'metadata.user_labels."jobset.sigs.k8s.io/jobset-name"',
          'metadata.user_labels."jobset.sigs.k8s.io/restart-attempt"',
          'metadata.user_labels."jobset.sigs.k8s.io/job-index"',
          'metadata.user_labels."batch.kubernetes.io/job-completion-index"',
          'metadata.user_labels."jobset.sigs.k8s.io/replicatedjob-name"',
      ],
  }

  container_series = _query_monitoring_time_series(
      project_id=project_id,
      filter_str=container_filter,
      start_time=start_time,
      end_time=end_time,
      aggregation=container_agg,
      client=client,
  )
  if not container_series:
    return []

  pod_records: dict[tuple[str, int], dict[str, Any]] = {}
  clusters: set[str] = set()
  node_names: set[str] = set()

  for ts in container_series:
    r_labels = _extract_series_resource_labels(ts)
    u_labels = _extract_series_user_labels(ts)
    s_labels = _extract_series_system_labels(ts)
    pts = _extract_point_timestamps(ts)
    if not pts:
      continue

    pod_name = r_labels.get("pod_name", "")
    cluster_name = r_labels.get("cluster_name", "")
    node_name = s_labels.get("node_name", "")
    container_name = r_labels.get("container_name", "")
    raw_attempt = u_labels.get("jobset.sigs.k8s.io/restart-attempt", "0")
    try:
      att_int = int(raw_attempt)
    except (ValueError, TypeError):
      att_int = 0

    raw_slice = u_labels.get("jobset.sigs.k8s.io/job-index", "0")
    try:
      slice_int = int(raw_slice)
    except (ValueError, TypeError):
      slice_int = 0

    raw_worker = u_labels.get("batch.kubernetes.io/job-completion-index", "0")
    try:
      worker_int = int(raw_worker)
    except (ValueError, TypeError):
      worker_int = 0

    first_ts = min(pts)
    last_ts = max(pts)

    if cluster_name:
      clusters.add(cluster_name)
    if node_name:
      node_names.add(node_name)

    key = (pod_name, att_int)
    existing = pod_records.get(key)
    if existing is None:
      pod_records[key] = {
          "first_occurrence": first_ts,
          "last_occurrence": last_ts,
          "jobset_name": u_labels.get(
              "jobset.sigs.k8s.io/jobset-name", jobset_name
          ),
          "restart_attempt": att_int,
          "pod_name": pod_name,
          "slice_index": slice_int,
          "worker_index": worker_int,
          "project": r_labels.get("project_id", project_id),
          "cluster_name": cluster_name,
          "location": r_labels.get("location", ""),
          "namespace_name": r_labels.get("namespace_name", ""),
          "container_name": container_name,
          "node_name": node_name,
          "replicatedjob_name": u_labels.get(
              "jobset.sigs.k8s.io/replicatedjob-name", ""
          ),
      }
    else:
      if first_ts and (
          not existing["first_occurrence"]
          or first_ts < existing["first_occurrence"]
      ):
        existing["first_occurrence"] = first_ts
      if last_ts and (
          not existing["last_occurrence"]
          or last_ts > existing["last_occurrence"]
      ):
        existing["last_occurrence"] = last_ts
      if not existing["node_name"] and node_name:
        existing["node_name"] = node_name
      if (
          container_name in _PRIMARY_CONTAINERS
          and existing["container_name"] not in _PRIMARY_CONTAINERS
      ):
        existing["container_name"] = container_name

  if not pod_records:
    return []

  def _fetch_node_metadata() -> dict[tuple[str, str], dict[str, str]]:
    node_filter = (
        'resource.type = "k8s_node" AND '
        'metric.type = "kubernetes.io/node/cpu/core_usage_time"'
    )
    if len(clusters) == 1:
      only_cluster = next(iter(clusters))
      node_filter += f' AND resource.label."cluster_name" = "{only_cluster}"'
    tpu_filter = node_filter
    if client is None and 1 <= len(node_names) <= 100:
      tpu_filter += _node_name_clause(sorted(node_names))
    tpu_node_agg: dict[str, Any] = {
        "alignmentPeriod": "3600s",
        "perSeriesAligner": "ALIGN_RATE",
        "crossSeriesReducer": "REDUCE_SUM",
        "groupByFields": [
            'resource.label."cluster_name"',
            'resource.label."node_name"',
            'metadata.user_labels."cloud.google.com/gke-nodepool"',
            'metadata.user_labels."cloud.google.com/gke-tpu-accelerator"',
            'metadata.user_labels."cloud.google.com/gke-tpu-topology"',
            'metadata.user_labels."cloud.google.com/gke-provisioning"',
            'metadata.user_labels."node.kubernetes.io/instance-type"',
            'metadata.user_labels."topology.kubernetes.io/zone"',
        ],
    }
    series = _query_monitoring_time_series(
        project_id=project_id,
        filter_str=tpu_filter,
        start_time=start_time,
        end_time=end_time,
        aggregation=tpu_node_agg,
        client=client,
    )
    meta_by_node: dict[tuple[str, str], dict[str, str]] = {}
    _parse_node_series(series, meta_by_node)

    # CPU head nodes (e.g. Pathways coordinator nodes) lack `gke-tpu-*` user
    # labels and are omitted when `gke-tpu-*` is in `groupByFields`. Query base
    # node labels for any remaining discovered nodes in live REST mode.
    if client is None and node_names:
      found_names = {k[1] for k in meta_by_node}
      missing_nodes = sorted(node_names - found_names)
      if missing_nodes:
        base_filter = node_filter
        if len(missing_nodes) <= 100:
          base_filter += _node_name_clause(missing_nodes)
        base_node_agg: dict[str, Any] = {
            "alignmentPeriod": "3600s",
            "perSeriesAligner": "ALIGN_RATE",
            "crossSeriesReducer": "REDUCE_SUM",
            "groupByFields": [
                'resource.label."cluster_name"',
                'resource.label."node_name"',
                'metadata.user_labels."cloud.google.com/gke-nodepool"',
                'metadata.user_labels."cloud.google.com/gke-provisioning"',
                'metadata.user_labels."node.kubernetes.io/instance-type"',
                'metadata.user_labels."topology.kubernetes.io/zone"',
            ],
        }
        base_series = _query_monitoring_time_series(
            project_id=project_id,
            filter_str=base_filter,
            start_time=start_time,
            end_time=end_time,
            aggregation=base_node_agg,
            client=client,
        )
        _parse_node_series(base_series, meta_by_node)
    return meta_by_node

  def _fetch_gce_instance_info() -> dict[str, dict[str, str]]:
    if not node_names:
      return {}
    vm_filter = (
        'resource.type = "gce_instance" AND '
        'metric.type = "compute.googleapis.com/instance/uptime"'
    )
    if client is None and len(node_names) <= 50:
      vm_clauses = " OR ".join(
          f'metadata.system_labels."name" = "{n}"' for n in sorted(node_names)
      )
      vm_filter += f" AND ({vm_clauses})"
    vm_agg: dict[str, Any] = {
        "alignmentPeriod": "3600s",
        "perSeriesAligner": "ALIGN_MAX",
        "crossSeriesReducer": "REDUCE_MAX",
        "groupByFields": [
            'resource.label."instance_id"',
            'resource.label."zone"',
            'metadata.system_labels."name"',
            'metadata.system_labels."machine_type"',
        ],
    }
    series = _query_monitoring_time_series(
        project_id=project_id,
        filter_str=vm_filter,
        start_time=start_time,
        end_time=end_time,
        aggregation=vm_agg,
        client=client,
    )
    vm_by_name: dict[str, dict[str, str]] = {}
    for ts in series:
      r_labels = _extract_series_resource_labels(ts)
      s_labels = _extract_series_system_labels(ts)
      vm_name = s_labels.get("name", "")
      inst_id = r_labels.get("instance_id", "")
      if vm_name:
        vm_by_name[vm_name] = {
            "instance_id": inst_id,
            "machine_type": s_labels.get("machine_type", ""),
            "zone": r_labels.get("zone", ""),
        }
    return vm_by_name

  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
    node_future = executor.submit(_fetch_node_metadata)
    vm_future = executor.submit(_fetch_gce_instance_info)
    node_meta = node_future.result()
    vm_map = vm_future.result()

  rows: list[JobSetNodeMappingRecord] = []
  for rec in pod_records.values():
    c_name = rec["cluster_name"]
    n_name = rec["node_name"]
    n_info = (
        node_meta.get((c_name, n_name)) or node_meta.get(("", n_name)) or {}
    )
    vm_info = vm_map.get(n_name, {})
    node_pool = n_info.get("node_pool", "")
    zone = n_info.get("zone", "") or vm_info.get("zone", "") or rec["location"]
    machine_type = n_info.get("machine_type", "") or vm_info.get(
        "machine_type", ""
    )
    rows.append({
        "first_occurrence": rec["first_occurrence"],
        "last_occurrence": rec["last_occurrence"],
        "jobset_name": rec["jobset_name"],
        "restart_attempt": rec["restart_attempt"],
        "pod_name": rec["pod_name"],
        "slice_index": rec["slice_index"],
        "worker_index": rec["worker_index"],
        "project": rec["project"],
        "accelerator_type": n_info.get("accelerator_type", ""),
        "node_name": n_name,
        "node_pool": node_pool,
        "node_pool_name": node_pool,
        "cluster_name": c_name,
        "location": rec["location"],
        "zone": zone,
        "namespace_name": rec["namespace_name"],
        "replicatedjob_name": rec["replicatedjob_name"],
        "container_name": rec["container_name"],
        "machine_type": machine_type,
        "tpu_topology": n_info.get("tpu_topology", ""),
        "provisioning": n_info.get("provisioning", ""),
        "gce_instance_id": vm_info.get("instance_id", ""),
    })

  rows.sort(
      key=lambda r: (
          r["restart_attempt"],
          r["slice_index"],
          r["worker_index"],
          r["pod_name"],
      )
  )
  return rows


def fetch_slice_state_series_public(
    project_id: str,
    jobset_name: str,
    start_time: str,
    end_time: str,
    node_names: Sequence[str] = (),
    client: Any = None,
) -> tuple[list[Any], list[Any]]:
  """Queries public Cloud Monitoring for TPU utilization and container restarts.

  Used to classify workload intervals into the 5 Workload Monitor
  `StatusMetrics.SimpleState` states (`WAIT`, `SETUP`, `RUN`,
  `IN_PLACE_RESTART`, `STOP`).

  Args:
    project_id: GCP project ID or number.
    jobset_name: JobSet workload name.
    start_time: Window start timestamp (RFC3339).
    end_time: Window end timestamp (RFC3339).
    node_names: Optional sequence of discovered GKE node names for scoping TPU
      utilization queries.
    client: Optional `MetricServiceClient` instance for testing or SDK calls.

  Returns:
    A `(utilization_series, restart_series)` tuple of TimeSeries lists.
  """
  restart_filter = (
      'resource.type = "k8s_container" AND '
      'metric.type = "kubernetes.io/container/restart_count" AND '
      f'metadata.user_labels."jobset.sigs.k8s.io/jobset-name" = "{jobset_name}"'
  )
  restart_agg: dict[str, Any] = {
      "alignmentPeriod": "300s",
      "perSeriesAligner": "ALIGN_MAX",
      "crossSeriesReducer": "REDUCE_SUM",
      "groupByFields": [
          'metadata.user_labels."jobset.sigs.k8s.io/restart-attempt"',
      ],
  }

  util_filter = (
      'resource.type = "k8s_node" AND '
      'metric.type = "kubernetes.io/node/accelerator/tensorcore_utilization"'
  )
  cleaned_nodes = sorted({str(n) for n in node_names if n})
  if 1 <= len(cleaned_nodes) <= 50:
    if len(cleaned_nodes) == 1:
      util_filter += f' AND resource.label."node_name" = "{cleaned_nodes[0]}"'
    else:
      quoted = ", ".join(f'"{n}"' for n in cleaned_nodes)
      util_filter += f' AND resource.label."node_name" = one_of({quoted})'
  util_agg: dict[str, Any] = {
      "alignmentPeriod": "60s",
      "perSeriesAligner": "ALIGN_MEAN",
      "crossSeriesReducer": "REDUCE_MEAN",
      "groupByFields": ['resource.label."project_id"'],
  }

  def _fetch_util() -> list[Any]:
    if not cleaned_nodes and client is None:
      return []
    return _query_monitoring_time_series(
        project_id=project_id,
        filter_str=util_filter,
        start_time=start_time,
        end_time=end_time,
        aggregation=util_agg,
        client=client,
    )

  def _fetch_restarts() -> list[Any]:
    return _query_monitoring_time_series(
        project_id=project_id,
        filter_str=restart_filter,
        start_time=start_time,
        end_time=end_time,
        aggregation=restart_agg,
        client=client,
    )

  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
    util_fut = executor.submit(_fetch_util)
    restart_fut = executor.submit(_fetch_restarts)
    return util_fut.result(), restart_fut.result()


def compute_slice_state_summary_via_monitoring(
    attempts: Sequence[dict[str, Any]],
    monitoring_rows: Sequence[JobSetNodeMappingRecord | Mapping[str, Any]] = (),
    utilization_series: Sequence[Any] = (),
    restart_series: Sequence[Any] = (),
    source: str = "cloud_monitoring_slice_states",
) -> dict[str, Any]:
  """Computes the Workload Monitor `cloud_slice_states` lifecycle state breakdown.

  Replicates
  `telemetry_analytics.workload_monitoring.cloud_slice_states.all`
  (`StatusMetrics.SimpleState`: `WAIT`, `SETUP`, `RUN`, `IN_PLACE_RESTART`,
  `STOP`, `seconds_in_state`, and `slice_vm_counts: {total_vms, running_vms}`)
  using public Cloud Monitoring time series and per-attempt pod/node bounds.

  Args:
    attempts: Per-attempt dictionaries from `_summarize_monitoring_rows` or
      Cloud Logging discovery.
    monitoring_rows: Optional per-pod/node rows from
      `fetch_jobset_mapping_public`.
    utilization_series: Optional TPU TensorCore utilization TimeSeries list.
    restart_series: Optional container `restart_count` TimeSeries list.
    source: Attribution source label.

  Returns:
    Dictionary containing `seconds_in_state`, `total_tracked_seconds`,
    `productive_run_ratio`, `slice_vm_counts`, `dominant_non_run_state`,
    `per_attempt_states`, and `source`.
  """
  util_points: list[tuple[datetime.datetime, float]] = []
  for ts in utilization_series or []:
    for ts_str, val in _extract_point_values(ts):
      dt = parse_utc_timestamp(ts_str)
      if dt is not None:
        util_points.append((dt, val))
  util_points.sort(key=lambda item: item[0])

  restart_points: list[tuple[datetime.datetime, float]] = []
  for ts in restart_series or []:
    for ts_str, val in _extract_point_values(ts):
      dt = parse_utc_timestamp(ts_str)
      if dt is not None:
        restart_points.append((dt, val))
  restart_points.sort(key=lambda item: item[0])

  rows_by_attempt: dict[int, list[Any]] = {}
  distinct_worker_nodes: set[str] = set()
  for r in monitoring_rows or []:
    if _is_coordinator_head_row(r):
      continue
    att_idx = int(r.get("restart_attempt", 0) or 0)
    rows_by_attempt.setdefault(att_idx, []).append(r)
    if r.get("node_name"):
      distinct_worker_nodes.add(str(r["node_name"]))

  chronological_attempts = sorted(
      attempts or [],
      key=lambda a: (
          str(a.get("attempt_start") or a.get("first_occurrence") or ""),
          int(a.get("restart_attempt", 0) or 0),
      ),
  )

  totals: dict[str, float] = {
      "WAIT": 0.0,
      "SETUP": 0.0,
      "RUN": 0.0,
      "IN_PLACE_RESTART": 0.0,
      "STOP": 0.0,
  }
  per_attempt_states: list[dict[str, Any]] = []
  max_expected_vms = len(distinct_worker_nodes)
  latest_running_vms = 0
  prev_end_dt: datetime.datetime | None = None

  for idx, att in enumerate(chronological_attempts):
    att_id = int(att.get("restart_attempt", idx) or 0)
    att_start_str = str(
        att.get("attempt_start") or att.get("first_occurrence") or ""
    )
    att_end_str = str(att.get("last_occurrence") or "")
    att_start_dt = parse_utc_timestamp(att_start_str)
    att_end_dt = parse_utc_timestamp(att_end_str)

    att_total_nodes = int(att.get("total_nodes", 0) or 0)
    slice_cnt = int(att.get("slice_count", 0) or 0)
    exp_per_slice = int(att.get("expected_nodes_per_slice", 0) or 0)
    att_expected_vms = max(att_total_nodes, slice_cnt * exp_per_slice)
    if att_expected_vms > max_expected_vms:
      max_expected_vms = att_expected_vms
    if att_total_nodes > 0:
      latest_running_vms = att_total_nodes
    elif max_expected_vms > 0:
      latest_running_vms = max_expected_vms
    elif chronological_attempts:
      latest_running_vms = 1

    att_states: dict[str, float] = {
        "WAIT": 0.0,
        "SETUP": 0.0,
        "RUN": 0.0,
        "IN_PLACE_RESTART": 0.0,
        "STOP": 0.0,
    }

    if (
        prev_end_dt is not None
        and att_start_dt is not None
        and att_start_dt > prev_end_dt
    ):
      gap_sec = max(0.0, (att_start_dt - prev_end_dt).total_seconds())
      att_states["STOP"] += gap_sec

    if (
        att_start_dt is not None
        and att_end_dt is not None
        and att_end_dt >= att_start_dt
    ):
      att_duration = max(0.0, (att_end_dt - att_start_dt).total_seconds())
      wait_sec = 0.0
      outliers = att.get("outlier_nodes") or []
      late_deltas = [
          float(o.get("delta_seconds", 0) or 0)
          for o in outliers
          if isinstance(o, dict) and o.get("outlier_type") == "LATE_START"
      ]
      if late_deltas:
        wait_sec = min(att_duration, max(late_deltas))
      else:
        att_rows = rows_by_attempt.get(att_id, [])
        row_starts = sorted(
            dt
            for dt in (
                parse_utc_timestamp(str(r.get("first_occurrence", "")))
                for r in att_rows
            )
            if dt is not None
        )
        if len(row_starts) >= 2:
          skew_sec = max(0.0, (row_starts[-1] - row_starts[0]).total_seconds())
          wait_sec = min(att_duration, skew_sec)

      remaining = max(0.0, att_duration - wait_sec)

      # Check for in-place container restarts within this attempt window.
      ip_restart_sec = 0.0
      att_restarts = [
          (dt, val)
          for dt, val in restart_points
          if att_start_dt <= dt <= att_end_dt
      ]
      if len(att_restarts) >= 2:
        for r_idx in range(1, len(att_restarts)):
          prev_r_dt, prev_r_val = att_restarts[r_idx - 1]
          curr_r_dt, curr_r_val = att_restarts[r_idx]
          if curr_r_val > prev_r_val:
            ip_restart_sec += max(0.0, (curr_r_dt - prev_r_dt).total_seconds())
      elif len(att_restarts) == 1 and att_restarts[0][1] > 0:
        ip_restart_sec = min(remaining, 60.0 * att_restarts[0][1])
      ip_restart_sec = min(remaining, ip_restart_sec)
      remaining = max(0.0, remaining - ip_restart_sec)

      # Split remaining active container time into SETUP vs RUN using TPU
      # utilization series when available.
      setup_sec = 0.0
      run_sec = remaining
      att_utils = [
          (dt, val)
          for dt, val in util_points
          if att_start_dt <= dt <= att_end_dt
      ]
      if att_utils and remaining > 0:
        raw_setup = 0.0
        raw_run = 0.0
        cursor_dt = att_start_dt
        for u_dt, u_val in att_utils:
          seg_sec = max(0.0, (u_dt - cursor_dt).total_seconds())
          if u_val < 1.0:
            raw_setup += seg_sec
          else:
            raw_run += seg_sec
          cursor_dt = u_dt
        if att_end_dt > cursor_dt:
          tail_sec = max(0.0, (att_end_dt - cursor_dt).total_seconds())
          if att_utils[-1][1] < 1.0:
            raw_setup += tail_sec
          else:
            raw_run += tail_sec
        raw_total = raw_setup + raw_run
        if raw_total > 0:
          setup_sec = round(remaining * (raw_setup / raw_total), 1)
          run_sec = max(0.0, round(remaining - setup_sec, 1))

      att_states["WAIT"] = round(wait_sec, 1)
      att_states["SETUP"] = round(setup_sec, 1)
      att_states["RUN"] = round(run_sec, 1)
      att_states["IN_PLACE_RESTART"] = round(ip_restart_sec, 1)
      prev_end_dt = att_end_dt

    for state_key, sec_val in att_states.items():
      totals[state_key] = round(totals[state_key] + sec_val, 1)

    per_attempt_states.append({
        "restart_attempt": att_id,
        "seconds_in_state": {k: round(v, 1) for k, v in att_states.items()},
        "running_vms": (
            att_total_nodes
            if att_total_nodes > 0
            else (1 if chronological_attempts else 0)
        ),
        "total_vms": (
            max_expected_vms
            if max_expected_vms > 0
            else (1 if chronological_attempts else 0)
        ),
    })

  if max_expected_vms == 0 and chronological_attempts:
    max_expected_vms = 1
  if latest_running_vms == 0 and chronological_attempts:
    latest_running_vms = max_expected_vms

  total_tracked = round(sum(totals.values()), 1)
  productive_ratio = (
      round(totals["RUN"] / total_tracked, 4) if total_tracked > 0 else 0.0
  )
  non_run_candidates = ("WAIT", "SETUP", "IN_PLACE_RESTART", "STOP")
  best_non_run = max(non_run_candidates, key=lambda k: totals[k])
  dominant_non_run = best_non_run if totals[best_non_run] > 0 else "NONE"

  return {
      "seconds_in_state": totals,
      "total_tracked_seconds": total_tracked,
      "productive_run_ratio": productive_ratio,
      "slice_vm_counts": {
          "total_vms": int(max_expected_vms),
          "running_vms": int(latest_running_vms),
      },
      "dominant_non_run_state": dominant_non_run,
      "per_attempt_states": per_attempt_states,
      "source": source,
  }


def _str_to_bool(val: Any) -> bool:
  if isinstance(val, bool):
    return val
  return str(val).strip().lower() in ("1", "true", "yes", "y")


def main() -> None:
  """Main CLI entrypoint for querying workload timestamps."""
  parser = argparse.ArgumentParser(
      description="Query workload timestamps via Cloud Logging."
  )
  parser.add_argument(
      "--jobset_name",
      "--workload_name",
      "--workload",
      dest="jobset_name",
      required=True,
      help="JobSet workload name.",
  )
  parser.add_argument(
      "--project_id", default="", help="GCP project ID (optional)."
  )
  parser.add_argument(
      "--project_number", default="", help="GCP project number (optional)."
  )
  parser.add_argument(
      "--namespace",
      default="default",
      help="Kubernetes namespace (default 'default').",
  )
  parser.add_argument(
      "--restart_attempt",
      type=int,
      default=-1,
      help=(
          "JobSet restart attempt index (default -1 to query across all"
          " attempts)."
      ),
  )
  parser.add_argument(
      "--latest_attempts",
      "--latest-attempts",
      type=int,
      default=0,
      help=(
          "If > 0, return only the latest N restart attempts discovered across"
          " the workload in reverse chronological order."
      ),
  )
  parser.add_argument(
      "--window_minutes",
      type=int,
      default=5,
      help=(
          "Trailing triage window duration in minutes prior to"
          " last_occurrence (default 5). Set <= 0 for full run window."
      ),
  )
  parser.add_argument(
      "--start", default="", help="Optional window start timestamp (RFC3339)."
  )
  parser.add_argument(
      "--end", default="", help="Optional window end timestamp (RFC3339)."
  )
  parser.add_argument(
      "--bucket", default="", help="Cloud Logging bucket (optional)."
  )
  parser.add_argument(
      "--location", default="", help="Cloud Logging location (optional)."
  )
  parser.add_argument(
      "--view", default="", help="Cloud Logging view (optional)."
  )
  parser.add_argument(
      "--output_file", default="", help="Optional output JSON file path."
  )
  parser.add_argument(
      "--lookback_days",
      "--lookback-days",
      type=int,
      default=0,
      help=(
          "Number of days to look back for workload logs (default 0, which uses"
          f" the standard {_DEFAULT_WINDOW_DAYS}-day window or date inference)."
      ),
  )
  parser.add_argument(
      "--include_node_mapping",
      "--include-node-mapping",
      dest="include_node_mapping",
      nargs="?",
      const=True,
      default=True,
      type=_str_to_bool,
      help=(
          "Queries public Cloud Monitoring metrics (k8s_container, k8s_node,"
          " gce_instance) to populate per-pod/node mapping (node_mapping) even"
          " after GKE cluster deletion (default: True)."
      ),
  )
  parser.add_argument(
      "--no_include_node_mapping",
      "--no-include-node-mapping",
      dest="include_node_mapping",
      action="store_false",
      help="Disable node_mapping lookup in Cloud Monitoring.",
  )
  parser.add_argument(
      "--use_monitoring",
      "--use-monitoring",
      dest="use_monitoring",
      nargs="?",
      const=True,
      default=True,
      type=_str_to_bool,
      help=(
          "Discovers workload timestamps, restart attempts, and pod/node"
          " mapping via public Cloud Monitoring metrics first, falling back to"
          " Cloud Logging if no monitoring series are found (default: True)."
      ),
  )
  parser.add_argument(
      "--no_use_monitoring",
      "--no-use-monitoring",
      dest="use_monitoring",
      action="store_false",
      help="Disable primary Cloud Monitoring lookup and query Cloud Logging.",
  )
  parser.add_argument(
      "--include_slice_states",
      "--include-slice-states",
      dest="include_slice_states",
      nargs="?",
      const=True,
      default=True,
      type=_str_to_bool,
      help=(
          "Computes the Workload Monitor cloud_slice_states lifecycle state"
          " breakdown (WAIT, SETUP, RUN, IN_PLACE_RESTART, STOP seconds,"
          " productive_run_ratio, slice_vm_counts) via public Cloud Monitoring"
          " metrics (default: True)."
      ),
  )
  parser.add_argument(
      "--no_include_slice_states",
      "--no-include-slice-states",
      dest="include_slice_states",
      action="store_false",
      help="Disable slice_state_summary calculation.",
  )
  parser.add_argument(
      "--max_concurrent_workers",
      type=int,
      default=8,
      help="Maximum concurrent gcloud Logging queries (default 8).",
  )

  args = parser.parse_args()

  jobset_name = args.jobset_name.strip() if args.jobset_name else ""
  if not jobset_name or jobset_name in ("None", "null"):
    print(
        "Error: --jobset_name must be a non-empty workload name.",
        file=sys.stderr,
    )
    sys.exit(1)
  args.jobset_name = jobset_name

  project_id = (
      args.project_id.strip()
      if args.project_id and args.project_id.strip() not in ("", "None")
      else ""
  )
  if (
      not project_id
      and args.project_number
      and args.project_number.strip() not in ("", "0", "None")
  ):
    project_id = args.project_number.strip()
  # The project_id resource-label clause is only added when the caller named a
  # project; a project resolved from gcloud config is used for --project only.
  explicit_project = bool(project_id)
  if not project_id:
    project_id = _active_gcloud_project()
  if not project_id:
    print(
        "Error: no GCP project given (--project_id/--project_number) and no"
        " active gcloud project is configured.",
        file=sys.stderr,
    )
    sys.exit(1)

  try:
    _lookup(args, project_id, explicit_project)
  except log_query.LoggingQueryError as exc:
    log_query.fail(exc, context="lookup-workload-timestamps")


def _active_gcloud_project() -> str:
  """Returns the active gcloud project, or "" if unset or unavailable."""
  try:
    result = subprocess.run(
        ["gcloud", "config", "get-value", "project"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
  except (OSError, subprocess.SubprocessError):
    return ""
  value = result.stdout.strip()
  if result.returncode == 0 and value and value != "(unset)":
    return value
  return ""


def _run_logging_query(
    project_id: str,
    extra_args: Sequence[str],
    filter_arg: str,
    order: str = "DESC",
    limit: int = 1,
    format_str: str = "value(timestamp)",
) -> str:
  """Returns stdout; a failed query raises LoggingQueryError.

  Args:
    project_id: GCP project identifier.
    extra_args: Extra gcloud arguments (bucket/location/view).
    filter_arg: Logging query filter expression.
    order: Result order ("DESC" or "ASC").
    limit: Maximum number of entries to read.
    format_str: gcloud --format expression.

  Returns:
    The query's stdout.
  """
  return log_query.run_gcloud_read(
      project_id,
      filter_arg,
      limit,
      order=order,
      fmt=format_str,
      extra_args=list(extra_args),
  )


def _first_line(out: str) -> str:
  """Returns the first stripped line of `out`, or "" when it is blank."""
  return out.strip().splitlines()[0].strip() if out.strip() else ""


def _is_coordinator_head_row(row: Mapping[str, Any]) -> bool:
  """Returns True if row is a CPU coordinator/head pod rather than a worker."""
  rjob = str(row.get("replicatedjob_name", "")).lower()
  pod = str(row.get("pod_name", "")).lower()
  if "head" in rjob or "-pathways-head-" in pod or "-pwhd-" in pod:
    return True
  return False


def _summarize_monitoring_rows(
    rows: Sequence[JobSetNodeMappingRecord | Mapping[str, Any]],
    window_minutes: int,
    explicit_start: str = "",
    latest_attempts: int = 0,
    outlier_threshold_seconds: int = 60,
) -> dict[str, Any]:
  """Summarizes per-pod monitoring rows into attempts, timestamps, and anomalies."""
  by_attempt: dict[int, list[Any]] = {}
  accelerator_type = ""
  machine_type = ""
  accel_machine_type = ""
  cluster_name = ""
  location = ""
  for row in rows:
    att = int(row.get("restart_attempt", 0) or 0)
    by_attempt.setdefault(att, []).append(row)
    if not accelerator_type and row.get("accelerator_type"):
      accelerator_type = str(row["accelerator_type"])
    if (
        not accel_machine_type
        and row.get("accelerator_type")
        and row.get("machine_type")
    ):
      accel_machine_type = str(row["machine_type"])
    if not machine_type and row.get("machine_type"):
      machine_type = str(row["machine_type"])
    if not cluster_name and row.get("cluster_name"):
      cluster_name = str(row["cluster_name"])
    if not location and row.get("location"):
      location = str(row["location"])
  if accel_machine_type:
    machine_type = accel_machine_type

  # Build per-slot history across all attempts for missing/replaced/outlier
  # node detection. When a JobSet has both a CPU head job (e.g. pathways-head)
  # and worker jobs (which share (slice_index=0, worker_index=0)), exclude the
  # coordinator head rows from worker slot grid analysis so they do not collide
  # with worker (0, 0).
  has_non_head_rows = any(not _is_coordinator_head_row(r) for r in rows)
  slot_history: dict[tuple[int, int], dict[int, Any]] = {}
  all_slots_by_slice: dict[int, set[int]] = {}
  slots_by_attempt: dict[int, dict[tuple[int, int], Any]] = {}

  for row in rows:
    if has_non_head_rows and _is_coordinator_head_row(row):
      continue
    att = int(row.get("restart_attempt", 0) or 0)
    s_idx = int(row.get("slice_index", 0) or 0)
    w_idx = int(row.get("worker_index", 0) or 0)
    slot_key = (s_idx, w_idx)
    all_slots_by_slice.setdefault(s_idx, set()).add(w_idx)
    att_slots = slots_by_attempt.setdefault(att, {})
    prev = att_slots.get(slot_key)
    if prev is None or (
        str(row.get("last_occurrence", ""))
        >= str(prev.get("last_occurrence", ""))
    ):
      att_slots[slot_key] = row
      slot_history.setdefault(slot_key, {})[att] = row

  expected_workers_per_slice = max(
      (len(workers) for workers in all_slots_by_slice.values()), default=0
  )
  all_expected_slots: set[tuple[int, int]] = set()
  for s_idx, workers in all_slots_by_slice.items():
    for w_idx in workers:
      all_expected_slots.add((s_idx, w_idx))
    if (
        expected_workers_per_slice > 0
        and len(workers) < expected_workers_per_slice
    ):
      if max(workers, default=-1) + 1 == expected_workers_per_slice:
        for w_idx in range(expected_workers_per_slice):
          all_expected_slots.add((s_idx, w_idx))

  all_attempts_sorted = sorted(by_attempt.keys())
  all_firsts: list[str] = []
  all_lasts: list[str] = []
  for att in all_attempts_sorted:
    att_rows = by_attempt[att]
    firsts = [
        str(r["first_occurrence"])
        for r in att_rows
        if r.get("first_occurrence")
    ]
    lasts = [
        str(r["last_occurrence"]) for r in att_rows if r.get("last_occurrence")
    ]
    if firsts:
      all_firsts.append(min(firsts))
    if lasts:
      all_lasts.append(max(lasts))

  if latest_attempts > 0:
    sorted_attempts = sorted(by_attempt.keys(), reverse=True)[:latest_attempts]
  else:
    sorted_attempts = list(all_attempts_sorted)

  attempts: list[dict[str, Any]] = []

  for att in sorted_attempts:
    att_rows = by_attempt[att]
    firsts = [
        str(r["first_occurrence"])
        for r in att_rows
        if r.get("first_occurrence")
    ]
    lasts = [
        str(r["last_occurrence"]) for r in att_rows if r.get("last_occurrence")
    ]
    att_start = min(firsts) if firsts else ""
    att_last = max(lasts) if lasts else ""

    att_first = att_start
    if window_minutes > 0 and att_start and att_last:
      s_dt = parse_utc_timestamp(att_start)
      l_dt = parse_utc_timestamp(att_last)
      if s_dt and l_dt:
        att_first = max(
            s_dt, l_dt - datetime.timedelta(minutes=window_minutes)
        ).strftime(_TS_FMT)

    att_slots = slots_by_attempt.get(att, {})
    node_records = list(att_slots.values())
    stop_strs = sorted(
        str(n["last_occurrence"])
        for n in node_records
        if n.get("last_occurrence")
    )
    tpu_metric_stop = stop_strs[len(stop_strs) // 2] if stop_strs else att_last

    # 1. Missing nodes in this attempt compared to expected slots across slices
    missing_nodes: list[dict[str, Any]] = []
    if len(all_expected_slots) > 1:
      for s_idx, w_idx in sorted(all_expected_slots):
        if (s_idx, w_idx) not in att_slots:
          hist = slot_history.get((s_idx, w_idx), {})
          ref_att: int | None = None
          for prev_a in reversed(all_attempts_sorted):
            if prev_a < att and prev_a in hist:
              ref_att = prev_a
              break
          if ref_att is None:
            for other_a in all_attempts_sorted:
              if other_a in hist:
                ref_att = other_a
                break
          ref_node = hist.get(ref_att, {}) if ref_att is not None else {}
          missing_nodes.append({
              "slice_index": s_idx,
              "worker_index": w_idx,
              "reference_attempt": ref_att,
              "node_name": ref_node.get("node_name", ""),
              "node_pool_name": ref_node.get(
                  "node_pool_name", ref_node.get("node_pool", "")
              ),
              "gce_instance_id": ref_node.get("gce_instance_id", ""),
          })

    # 2. Outlier nodes (LATE_START / EARLY_STOP relative to attempt median)
    outlier_nodes: list[dict[str, Any]] = []
    if len(node_records) >= 2:
      start_dts = [
          parse_utc_timestamp(str(n.get("first_occurrence", "")))
          for n in node_records
      ]
      stop_dts = [
          parse_utc_timestamp(str(n.get("last_occurrence", "")))
          for n in node_records
      ]
      valid_starts = sorted(dt for dt in start_dts if dt is not None)
      valid_stops = sorted(dt for dt in stop_dts if dt is not None)
      med_start = valid_starts[len(valid_starts) // 2] if valid_starts else None
      med_stop = valid_stops[len(valid_stops) // 2] if valid_stops else None

      for s_idx, w_idx in sorted(att_slots.keys()):
        n_rec = att_slots[(s_idx, w_idx)]
        n_start = parse_utc_timestamp(str(n_rec.get("first_occurrence", "")))
        n_stop = parse_utc_timestamp(str(n_rec.get("last_occurrence", "")))
        if med_start is not None and n_start is not None:
          start_delta = (n_start - med_start).total_seconds()
          if start_delta >= outlier_threshold_seconds:
            outlier_nodes.append({
                "outlier_type": "LATE_START",
                "delta_seconds": int(start_delta),
                "slice_index": s_idx,
                "worker_index": w_idx,
                "node_name": n_rec.get("node_name", ""),
                "node_pool_name": n_rec.get(
                    "node_pool_name", n_rec.get("node_pool", "")
                ),
                "gce_instance_id": n_rec.get("gce_instance_id", ""),
                "first_occurrence": n_rec.get("first_occurrence", ""),
                "last_occurrence": n_rec.get("last_occurrence", ""),
            })
        if med_stop is not None and n_stop is not None:
          stop_delta = (med_stop - n_stop).total_seconds()
          if stop_delta >= outlier_threshold_seconds:
            outlier_nodes.append({
                "outlier_type": "EARLY_STOP",
                "delta_seconds": int(stop_delta),
                "slice_index": s_idx,
                "worker_index": w_idx,
                "node_name": n_rec.get("node_name", ""),
                "node_pool_name": n_rec.get(
                    "node_pool_name", n_rec.get("node_pool", "")
                ),
                "gce_instance_id": n_rec.get("gce_instance_id", ""),
                "first_occurrence": n_rec.get("first_occurrence", ""),
                "last_occurrence": n_rec.get("last_occurrence", ""),
            })

    # 3. Replaced nodes across consecutive attempts for the same (slice, worker)
    replaced_nodes: list[dict[str, Any]] = []
    for s_idx, w_idx in sorted(att_slots.keys()):
      curr_node = att_slots[(s_idx, w_idx)]
      hist = slot_history.get((s_idx, w_idx), {})
      prev_att_idx: int | None = None
      for prev_a in reversed(all_attempts_sorted):
        if prev_a < att and prev_a in hist:
          prev_att_idx = prev_a
          break
      if prev_att_idx is not None:
        prev_node = hist[prev_att_idx]
        prev_node_name = str(prev_node.get("node_name", ""))
        curr_node_name = str(curr_node.get("node_name", ""))
        prev_gce_id = str(prev_node.get("gce_instance_id", ""))
        curr_gce_id = str(curr_node.get("gce_instance_id", ""))
        if (
            prev_node_name
            and curr_node_name
            and prev_node_name != curr_node_name
        ) or (prev_gce_id and curr_gce_id and prev_gce_id != curr_gce_id):
          replaced_nodes.append({
              "slice_index": s_idx,
              "worker_index": w_idx,
              "previous_attempt": prev_att_idx,
              "previous_node_name": prev_node_name,
              "previous_gce_instance_id": prev_gce_id,
              "new_node_name": curr_node_name,
              "new_gce_instance_id": curr_gce_id,
          })

    attempts.append({
        "restart_attempt": att,
        "first_occurrence": att_first,
        "last_occurrence": att_last,
        "attempt_start": att_start,
        "tpu_metric_stop": tpu_metric_stop,
        "total_nodes": len(att_slots),
        "slice_count": len(all_slots_by_slice),
        "expected_nodes_per_slice": expected_workers_per_slice,
        "missing_nodes": missing_nodes,
        "outlier_nodes": outlier_nodes,
        "replaced_nodes": replaced_nodes,
    })

  workload_start = min(all_firsts) if all_firsts else ""
  overall_last = max(all_lasts) if all_lasts else ""
  if explicit_start:
    overall_first = format_timestamp(explicit_start)
  elif window_minutes > 0 and workload_start and overall_last:
    s_dt = parse_utc_timestamp(workload_start)
    l_dt = parse_utc_timestamp(overall_last)
    if s_dt and l_dt:
      overall_first = max(
          s_dt, l_dt - datetime.timedelta(minutes=window_minutes)
      ).strftime(_TS_FMT)
    else:
      overall_first = workload_start
  else:
    overall_first = workload_start

  return {
      "first_occurrence": overall_first,
      "last_occurrence": overall_last,
      "workload_start": workload_start,
      "attempts": attempts,
      "accelerator_type": accelerator_type,
      "machine_type": machine_type,
      "cluster_name": cluster_name,
      "location": location,
  }


def _clean_opt(val: str) -> str:
  cleaned = (val or "").strip()
  return "" if cleaned in ("", "None", "null") else cleaned


def _audit_fallback_timestamps(
    run_logging_query: Any,
    jobset_name: str,
    audit_start: str,
    audit_end: str,
    explicit_project: bool,
    project_id: str,
    workers: int,
) -> tuple[str, str]:
  """Falls back to 400-day cloudaudit logs when k8s_container has expired."""
  _, clean_name = log_query.parse_workload_spec(jobset_name)
  names = _candidate_workload_names(clean_name)
  name_clauses: list[str] = []
  for name in names:
    name_clauses.extend([
        f'protoPayload.resourceName:"{name}"',
        (
            "protoPayload.request.metadata.labels."
            f'"jobset.sigs.k8s.io/jobset-name"="{name}"'
        ),
        f'protoPayload.request.metadata.name:"{name}"',
    ])
  clauses = [
      f'logName="projects/{project_id}/logs/cloudaudit.googleapis.com%2Factivity"',
      f'({" OR ".join(name_clauses)})',
      f'timestamp >= "{audit_start}"',
      f'timestamp <= "{audit_end}"',
  ]
  if explicit_project:
    clauses.append(f'resource.labels.project_id="{project_id}"')
  audit_filter = " AND ".join(clauses)
  with concurrent.futures.ThreadPoolExecutor(
      max_workers=max(1, min(2, workers))
  ) as pool:
    desc_fut = pool.submit(run_logging_query, audit_filter, order="DESC")
    asc_fut = pool.submit(run_logging_query, audit_filter, order="ASC")
    last_line = _first_line(desc_fut.result())
    first_line = _first_line(asc_fut.result())
  return format_timestamp(first_line), format_timestamp(last_line)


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
      {"start": s.strftime(_TS_FMT), "end": e.strftime(_TS_FMT)}
      for s, e in expanded
  ]


def _active_window_time_clauses(
    active_windows: list[dict[str, str]],
) -> list[str]:
  """Builds time filter clauses covering active_windows."""
  if not active_windows:
    return []
  if len(active_windows) == 1:
    w = active_windows[0]
    return [
        f'timestamp >= "{w["start"]}"',
        f'timestamp <= "{w["end"]}"',
    ]
  joined = " OR ".join(
      f'(timestamp >= "{w["start"]}" AND timestamp <= "{w["end"]}")'
      for w in active_windows
  )
  return [f"({joined})"]


def _candidate_workload_names(clean_name: str) -> list[str]:
  """Returns [clean_name] plus parent controller prefix if 5-char pod suffix."""
  names = [clean_name]
  if _POD_SUFFIX_RE.search(clean_name):
    parent = clean_name[:-6]
    if parent and parent not in names:
      names.append(parent)
  return names


def _build_audit_and_event_query(
    project_id: str,
    jobset_name: str,
    window_start: str,
    window_end: str,
    namespace: str = "",
    explicit_project: bool = False,
) -> str:
  """Builds cloudaudit activity + k8s_cluster event filter."""
  _, clean_name = log_query.parse_workload_spec(jobset_name)
  names = _candidate_workload_names(clean_name)
  ns_event = (
      f' AND jsonPayload.involvedObject.namespace="{namespace}"'
      if namespace
      else ""
  )
  audit_name_clauses: list[str] = []
  event_name_clauses: list[str] = []
  for name in names:
    audit_name_clauses.extend([
        f'protoPayload.resourceName:"{name}"',
        f'protoPayload.request.metadata.generateName:"{name}"',
        f'protoPayload.request.metadata.name:"{name}"',
        (
            "protoPayload.request.metadata.labels."
            f'"jobset.sigs.k8s.io/jobset-name"="{name}"'
        ),
    ])
    event_name_clauses.extend([
        f'jsonPayload.involvedObject.name:"{name}"',
        f'jsonPayload.regarding.name:"{name}"',
    ])
  audit_event_clauses = [
      (
          f'((logName="projects/{project_id}/logs/'
          'cloudaudit.googleapis.com%2Factivity" '
          'AND (protoPayload.methodName:"io.k8s.core.v1.pods.create" OR '
          'protoPayload.methodName:"io.k8s.batch.v1.jobs.create" OR '
          'protoPayload.methodName:"jobsets.create" OR '
          'protoPayload.methodName:"pathwaysjobs.create") '
          f'AND ({" OR ".join(audit_name_clauses)})) OR '
          '(resource.type="k8s_cluster" AND '
          f'({" OR ".join(event_name_clauses)}){ns_event}))'
      ),
      f'timestamp >= "{window_start}"',
      f'timestamp <= "{window_end}"',
  ]
  if explicit_project:
    audit_event_clauses.append(f'resource.labels.project_id="{project_id}"')
  return " AND ".join(audit_event_clauses)


def _discover_active_windows(
    run_logging_query: Any,
    jobset_name: str,
    window_start: str,
    window_end: str,
    namespace: str,
    explicit_project: bool,
    project_id: str,
    workers: int,
) -> list[dict[str, str]]:
  """Two-stage fast active-window discovery for >35d ranges.

  Runs:
    (a) Stage 1: cloudaudit activity (pods/jobs/jobsets/pathwaysjobs.create) +
        k8s_cluster events (involvedObject.name / regarding.name) across
        [window_start, window_end] (limit=100, order=ASC). If timestamps are
        found, returns immediately without launching chunked k8s_container
        probes.
    (b) Stage 2 fallback: parallel 14-day k8s_container probes (limit=1,
        order=ASC) followed by DESC limit=1 on hit chunks.

  Args:
    run_logging_query: Callable executing logging queries.
    jobset_name: Name of the JobSet / workload.
    window_start: Query window start timestamp string.
    window_end: Query window end timestamp string.
    namespace: Kubernetes namespace.
    explicit_project: Whether the project was explicitly specified.
    project_id: GCP project ID.
    workers: Concurrency worker limit.

  Returns:
    List of active window dicts with start and end timestamps.
  """
  start_dt = parse_utc_timestamp(window_start)
  end_dt = parse_utc_timestamp(window_end)
  if not start_dt or not end_dt or end_dt <= start_dt:
    return []

  kind, clean_name = log_query.parse_workload_spec(jobset_name)
  if kind == "pod":
    probe_selector = log_query.substring_selector(clean_name)
  else:
    if kind == "lws":
      lbl = log_query.lws_label_selector(clean_name)
    elif kind == "job":
      lbl = log_query.job_label_selector(clean_name)
    else:
      lbl = log_query.label_selector(clean_name)
    probe_selector = f"({lbl} OR {log_query.substring_selector(clean_name)})"

  audit_event_filter = _build_audit_and_event_query(
      project_id=project_id,
      jobset_name=jobset_name,
      window_start=window_start,
      window_end=window_end,
      namespace=namespace,
      explicit_project=explicit_project,
  )

  timestamps: list[datetime.datetime] = []
  errors: list[log_query.LoggingQueryError] = []

  try:
    audit_out = run_logging_query(audit_event_filter, order="ASC", limit=100)
  except log_query.LoggingQueryError as exc:
    if exc.exit_code == log_query.EXIT_ACCESS_DENIED:
      raise
    errors.append(exc)
    audit_out = ""

  for line in (audit_out or "").splitlines():
    line = line.strip()
    if line:
      dt = parse_utc_timestamp(line)
      if dt:
        timestamps.append(dt)

  if len(timestamps) >= 100:
    try:
      audit_desc_out = run_logging_query(
          audit_event_filter, order="DESC", limit=100
      )
      for line in (audit_desc_out or "").splitlines():
        line = line.strip()
        if line:
          dt = parse_utc_timestamp(line)
          if dt:
            timestamps.append(dt)
    except log_query.LoggingQueryError as exc:
      if exc.exit_code == log_query.EXIT_ACCESS_DENIED:
        raise
      errors.append(exc)

  if timestamps:
    return _cluster_active_windows(sorted(set(timestamps)), start_dt, end_dt)

  container_base = [
      'resource.type="k8s_container"',
      probe_selector,
  ]
  if namespace:
    container_base.append(f'resource.labels.namespace_name="{namespace}"')
  if explicit_project:
    container_base.append(f'resource.labels.project_id="{project_id}"')

  chunks: list[tuple[str, str]] = []
  cur = start_dt
  while cur < end_dt:
    nxt = min(cur + _PROBE_CHUNK_SIZE, end_dt)
    chunks.append((cur.strftime(_TS_FMT), nxt.strftime(_TS_FMT)))
    cur = nxt

  def _probe_chunk(c_start: str, c_end: str, order: str = "ASC") -> str:
    flt = " AND ".join(
        container_base
        + [f'timestamp >= "{c_start}"', f'timestamp <= "{c_end}"']
    )
    return run_logging_query(flt, order=order, limit=1)

  hit_chunks: list[tuple[str, str]] = []

  with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
    chunk_futs = [
        (c_start, c_end, pool.submit(_probe_chunk, c_start, c_end, "ASC"))
        for c_start, c_end in chunks
    ]
    for c_start, c_end, fut in chunk_futs:
      try:
        out = fut.result()
      except log_query.LoggingQueryError as exc:
        if exc.exit_code == log_query.EXIT_ACCESS_DENIED:
          raise
        errors.append(exc)
        continue
      first = _first_line(out)
      if first:
        hit_chunks.append((c_start, c_end))
        dt = parse_utc_timestamp(first)
        if dt:
          timestamps.append(dt)

    if hit_chunks:
      desc_futs = [
          pool.submit(_probe_chunk, c_start, c_end, "DESC")
          for c_start, c_end in hit_chunks
      ]
      for fut in desc_futs:
        try:
          out = fut.result()
        except log_query.LoggingQueryError as exc:
          if exc.exit_code == log_query.EXIT_ACCESS_DENIED:
            raise
          continue
        last = _first_line(out)
        if last:
          dt = parse_utc_timestamp(last)
          if dt:
            timestamps.append(dt)

  if not timestamps and len(errors) >= len(chunks) and errors:
    raise errors[0]
  return _cluster_active_windows(sorted(set(timestamps)), start_dt, end_dt)


def _lookup(
    args: argparse.Namespace, project_id: str, explicit_project: bool
) -> None:
  """Runs the timestamp discovery; LoggingQueryError propagates to main()."""
  now = datetime.datetime.now(datetime.timezone.utc)
  default_window_applied = False
  inferred_window_applied = False
  effective_lookback_days = (
      args.lookback_days
      if args.lookback_days and args.lookback_days > 0
      else _DEFAULT_WINDOW_DAYS
  )
  if args.start and args.end:
    window_start, window_end = args.start, args.end
  elif args.start:
    window_start, window_end = args.start, now.strftime(_TS_FMT)
  elif args.end:
    end_dt = parse_utc_timestamp(args.end) or now
    window_start = (
        end_dt - datetime.timedelta(days=effective_lookback_days)
    ).strftime(_TS_FMT)
    window_end = args.end
  else:
    # A bounded default window, never an unbounded scan: an unbounded query
    # over a long-lived, many-host workload is what timed out and returned
    # backend 500s. If lookback_days is explicitly set > 0, use it. Otherwise,
    # if the workload name encodes a date (e.g. -0827- or -20260827-), scope
    # the window around that date first.
    if args.lookback_days and args.lookback_days > 0:
      default_window_applied = True
      window_start = (
          now - datetime.timedelta(days=effective_lookback_days)
      ).strftime(_TS_FMT)
      window_end = now.strftime(_TS_FMT)
    else:
      inferred = _infer_date_window_from_name(args.jobset_name, now)
      if inferred is not None:
        inferred_window_applied = True
        window_start, window_end = inferred
      else:
        default_window_applied = True
        window_start = (
            now - datetime.timedelta(days=_DEFAULT_WINDOW_DAYS)
        ).strftime(_TS_FMT)
        window_end = now.strftime(_TS_FMT)

  bucket = _clean_opt(args.bucket)
  location = _clean_opt(args.location)
  view = _clean_opt(args.view)
  if view and not bucket:
    print(
        "Error: --view requires --bucket (and --location).",
        file=sys.stderr,
    )
    sys.exit(2)
  if location and not bucket:
    print(
        "Error: --location requires --bucket.",
        file=sys.stderr,
    )
    sys.exit(2)
  if view and bucket and not location:
    location = "global"

  include_node_mapping = bool(getattr(args, "include_node_mapping", True))
  use_monitoring = bool(getattr(args, "use_monitoring", True))
  monitoring_rows: list[JobSetNodeMappingRecord] = []
  monitoring_summary: dict[str, Any] | None = None

  if use_monitoring or include_node_mapping:
    monitoring_rows = fetch_jobset_mapping_public(
        project_id=project_id,
        jobset_name=args.jobset_name,
        start_time=window_start,
        end_time=window_end,
        restart_attempt=(
            args.restart_attempt if args.restart_attempt >= 0 else None
        ),
    )
    if not monitoring_rows and inferred_window_applied:
      fallback_start = (
          now - datetime.timedelta(days=effective_lookback_days)
      ).strftime(_TS_FMT)
      fallback_end = now.strftime(_TS_FMT)
      monitoring_rows = fetch_jobset_mapping_public(
          project_id=project_id,
          jobset_name=args.jobset_name,
          start_time=fallback_start,
          end_time=fallback_end,
          restart_attempt=(
              args.restart_attempt if args.restart_attempt >= 0 else None
          ),
      )
      if monitoring_rows:
        inferred_window_applied = False
        default_window_applied = True
        window_start = fallback_start
        window_end = fallback_end
    if monitoring_rows:
      monitoring_summary = _summarize_monitoring_rows(
          monitoring_rows,
          window_minutes=args.window_minutes,
          explicit_start=args.start,
          latest_attempts=args.latest_attempts,
      )

  attempts: list[dict[str, Any]] = []
  active_windows: list[dict[str, str]] | None = None

  if use_monitoring and monitoring_summary and monitoring_summary["attempts"]:
    overall_first = monitoring_summary["first_occurrence"]
    overall_last = monitoring_summary["last_occurrence"]
    workload_start = monitoring_summary["workload_start"]
    attempts = list(monitoring_summary["attempts"])
    selector_mode = "monitoring"
    used_fast_path = True
  else:
    extra_args = []
    if bucket:
      extra_args.extend(["--bucket", bucket])
    if location:
      extra_args.extend(["--location", location])
    if view:
      extra_args.extend(["--view", view])

    workers = max(1, int(getattr(args, "max_concurrent_workers", 8) or 8))

    log_query.preflight(project_id, extra_args=extra_args or None)

    run_logging_query = functools.partial(
        _run_logging_query, project_id, extra_args
    )

    time_clauses = [
        f'timestamp >= "{window_start}"',
        f'timestamp <= "{window_end}"',
    ]

    w_start_dt = parse_utc_timestamp(window_start)
    w_end_dt = parse_utc_timestamp(window_end)
    if (
        w_start_dt
        and w_end_dt
        and (w_end_dt - w_start_dt) > _LARGE_RANGE_THRESHOLD
    ):
      active_windows = _discover_active_windows(
          run_logging_query=run_logging_query,
          jobset_name=args.jobset_name,
          window_start=window_start,
          window_end=window_end,
          namespace=args.namespace,
          explicit_project=explicit_project,
          project_id=project_id,
          workers=workers,
      )
      if active_windows:
        time_clauses = _active_window_time_clauses(active_windows)

    probe_start = (
        active_windows[-1]["start"] if active_windows else window_start
    )
    probe_end = active_windows[-1]["end"] if active_windows else window_end

    if extra_args:
      selector = log_query.substring_selector(args.jobset_name)
      selector_mode = "substring"
    else:
      selector, selector_mode = log_query.choose_workload_selector(
          project_id,
          args.jobset_name,
          probe_start,
          probe_end,
          cluster="",
          namespace=args.namespace,
      )

    base_clauses = [
        'resource.type="k8s_container"',
        f'resource.labels.namespace_name="{args.namespace}"',
        selector,
    ]
    if explicit_project:
      base_clauses.append(f'resource.labels.project_id="{project_id}"')
    if args.restart_attempt >= 0:
      base_clauses.append(
          'labels."k8s-pod/jobset_sigs_k8s_io/restart-attempt":'
          f' "{args.restart_attempt}"'
      )

    _, clean_jobset_name = log_query.parse_workload_spec(args.jobset_name)
    head_filter = (
        '(resource.labels.pod_name:"-0-0-" OR'
        ' resource.labels.pod_name:"-pathways-head" OR'
        ' resource.labels.pod_name:"-pwhd" OR '
        f'resource.labels.pod_name="{clean_jobset_name}-0")'
    )
    fast_clauses = base_clauses + [head_filter]
    broad_clauses = list(base_clauses)

    used_fast_path = False
    if active_windows is not None and not active_windows:
      last_occ_line = ""
      active_clauses = broad_clauses
    else:
      last_occ_line = _first_line(
          run_logging_query(" AND ".join(fast_clauses + time_clauses))
      )
      if last_occ_line:
        used_fast_path = True
        active_clauses = fast_clauses
      else:
        last_occ_line = _first_line(
            run_logging_query(" AND ".join(broad_clauses + time_clauses))
        )
        active_clauses = broad_clauses

    if not last_occ_line and inferred_window_applied:
      inferred_window_applied = False
      default_window_applied = True
      window_start = (
          now - datetime.timedelta(days=effective_lookback_days)
      ).strftime(_TS_FMT)
      window_end = now.strftime(_TS_FMT)
      time_clauses = [
          f'timestamp >= "{window_start}"',
          f'timestamp <= "{window_end}"',
      ]
      last_occ_line = _first_line(
          run_logging_query(" AND ".join(fast_clauses + time_clauses))
      )
      if last_occ_line:
        used_fast_path = True
        active_clauses = fast_clauses
      else:
        last_occ_line = _first_line(
            run_logging_query(" AND ".join(broad_clauses + time_clauses))
        )
        active_clauses = broad_clauses

    if not last_occ_line:
      audit_start = (
          active_windows[0]["start"] if active_windows else window_start
      )
      audit_end = active_windows[-1]["end"] if active_windows else window_end
      if (
          default_window_applied
          and not args.start
          and not (args.lookback_days and args.lookback_days > 0)
      ):
        audit_start = (now - datetime.timedelta(days=400)).strftime(_TS_FMT)
      if active_windows is not None and not active_windows:
        audit_first, audit_last = "", ""
      else:
        audit_first, audit_last = _audit_fallback_timestamps(
            run_logging_query,
            args.jobset_name,
            audit_start,
            audit_end,
            explicit_project,
            project_id,
            workers,
        )
      if audit_last:
        audit_start_ts = audit_first or audit_last
        overall_first_audit = audit_start_ts
        if args.start:
          overall_first_audit = format_timestamp(args.start)
        elif args.window_minutes > 0 and audit_start_ts and audit_last:
          a_start_dt = parse_utc_timestamp(audit_start_ts)
          a_last_dt = parse_utc_timestamp(audit_last)
          if a_start_dt and a_last_dt:
            overall_first_audit = max(
                a_start_dt,
                a_last_dt - datetime.timedelta(minutes=args.window_minutes),
            ).strftime(_TS_FMT)
        attempt_idx = args.restart_attempt if args.restart_attempt >= 0 else 0
        attempts_audit = [{
            "restart_attempt": attempt_idx,
            "first_occurrence": overall_first_audit,
            "last_occurrence": audit_last,
            "attempt_start": audit_start_ts,
        }]
        output_data = {
            "first_occurrence": overall_first_audit,
            "last_occurrence": audit_last,
            "workload_start": audit_start_ts,
            "window_minutes": args.window_minutes,
            "attempts": attempts_audit,
            "search_window": {"start": audit_start, "end": audit_end},
            "default_window_applied": default_window_applied,
            "selector_mode": selector_mode,
            "used_fast_path": used_fast_path,
            "audit_only_logs_expired": True,
            "data_source": "cloudaudit",
        }
        if args.restart_attempt >= 0:
          output_data["restart_attempt"] = args.restart_attempt
        if args.lookback_days and args.lookback_days > 0:
          output_data["lookback_days"] = args.lookback_days
        if active_windows is not None:
          output_data["active_windows"] = active_windows
        if args.output_file:
          file_payload = dict(output_data)
          file_payload["output_file"] = args.output_file
          output_dir = os.path.dirname(os.path.abspath(args.output_file))
          if output_dir:
            os.makedirs(output_dir, exist_ok=True)
          with open(args.output_file, "w", encoding="utf-8") as output_file:
            json.dump(file_payload, output_file, indent=2)
        print(
            "Warning: k8s_container logs expired (>30d retention) or absent;"
            " recovered workload lifecycle timestamps from 400-day"
            " cloudaudit logs.",
            file=sys.stderr,
        )
        print(json.dumps(output_data))
        print("\n--- SUMMARY REPORT (summary_fields) ---")
        print(f"  first_occurrence: {overall_first_audit}")
        print(f"  last_occurrence: {audit_last}")
        print(f"  workload_start: {audit_start_ts}")
        print(f"  attempts: {len(attempts_audit)}")
        print(f"  selector_mode: {selector_mode}")
        print(f"  used_fast_path: {used_fast_path}")
        print("  audit_only_logs_expired: True")
        if args.output_file:
          print(f"  output_file: {args.output_file}")
        print("---------------------------------------")
        sys.exit(0)

      scope = (
          f"default {effective_lookback_days}-day window"
          if default_window_applied
          else f"window {window_start} .. {window_end}"
      )
      print(
          f"Error: No logs found for workload {args.jobset_name} in Cloud"
          f" Logging ({scope}).",
          file=sys.stderr,
      )
      sys.exit(1)

    overall_last = format_timestamp(last_occ_line)

    workload_start_raw = _first_line(
        run_logging_query(
            " AND ".join(active_clauses + time_clauses), order="ASC"
        )
    )
    if not workload_start_raw and used_fast_path:
      workload_start_raw = _first_line(
          run_logging_query(
              " AND ".join(broad_clauses + time_clauses), order="ASC"
          )
      )
    if not workload_start_raw:
      workload_start_raw = last_occ_line

    workload_start = format_timestamp(workload_start_raw)

    if args.start:
      overall_first = format_timestamp(args.start)
    elif args.window_minutes > 0 and workload_start and overall_last:
      start_dt = parse_utc_timestamp(workload_start)
      last_dt = parse_utc_timestamp(overall_last)
      if start_dt and last_dt:
        first_dt = max(
            start_dt, last_dt - datetime.timedelta(minutes=args.window_minutes)
        )
        overall_first = first_dt.strftime(_TS_FMT)
      else:
        overall_first = workload_start
    else:
      overall_first = workload_start

    if args.restart_attempt >= 0:
      attempts = [{
          "restart_attempt": args.restart_attempt,
          "first_occurrence": overall_first,
          "last_occurrence": overall_last,
          "attempt_start": workload_start,
      }]
    else:
      attempt_base_clauses = [
          clause for clause in active_clauses if "restart-attempt" not in clause
      ]
      attempt_filter = " AND ".join(
          attempt_base_clauses
          + ['labels."k8s-pod/jobset_sigs_k8s_io/restart-attempt":*']
          + time_clauses
      )
      attempt_out = run_logging_query(
          attempt_filter,
          order="DESC",
          limit=1000,
          format_str=(
              'value(labels."k8s-pod/jobset_sigs_k8s_io/restart-attempt",'
              "timestamp)"
          ),
      )

      discovered_attempts = set()
      attempt_lines = [
          line.strip()
          for line in attempt_out.strip().splitlines()
          if line.strip()
      ]
      for line in attempt_lines:
        for token in line.split():
          try:
            discovered_attempts.add(int(token))
            break
          except ValueError:
            pass

      # If the DESC attempt sample is dense or starts above attempt 0, an
      # earlier restart attempt may have been pushed past the sample cap. Probe
      # ASC plus any missing indices [0..max_attempt) concurrently so attempts
      # are never undercounted.
      if discovered_attempts and (
          len(attempt_lines) >= 100
          or min(discovered_attempts) > 0
          or len(discovered_attempts) != (max(discovered_attempts) + 1)
      ):
        asc_attempt_out = run_logging_query(
            attempt_filter,
            order="ASC",
            limit=1000,
            format_str=(
                'value(labels."k8s-pod/jobset_sigs_k8s_io/restart-attempt",'
                "timestamp)"
            ),
        )
        for line in asc_attempt_out.strip().splitlines():
          for token in line.strip().split():
            try:
              discovered_attempts.add(int(token))
              break
            except ValueError:
              pass
        max_attempt = max(discovered_attempts)
        missing_indices = [
            idx for idx in range(max_attempt) if idx not in discovered_attempts
        ]
        if missing_indices:
          with concurrent.futures.ThreadPoolExecutor(
              max_workers=workers
          ) as probe_pool:
            probe_futures = {
                probe_pool.submit(
                    run_logging_query,
                    " AND ".join(
                        attempt_base_clauses
                        + [
                            'labels."k8s-pod/jobset_sigs_k8s_io/restart-attempt":'
                            f' "{idx}"'
                        ]
                        + time_clauses
                    ),
                    order="DESC",
                    limit=1,
                ): idx
                for idx in missing_indices
            }
            for fut, idx in probe_futures.items():
              if _first_line(fut.result()):
                discovered_attempts.add(idx)

      if args.latest_attempts > 0:
        sorted_attempts = sorted(discovered_attempts, reverse=True)[
            : args.latest_attempts
        ]
      else:
        sorted_attempts = sorted(discovered_attempts)

      if len(discovered_attempts) <= 1:
        attempts = [{
            "restart_attempt": sorted_attempts[0] if sorted_attempts else 0,
            "first_occurrence": overall_first,
            "last_occurrence": overall_last,
            "attempt_start": workload_start,
        }]
      else:
        min_attempt = min(discovered_attempts)

        def _resolve_attempt(attempt: int) -> dict[str, Any]:
          per_attempt_filter = " AND ".join(
              attempt_base_clauses
              + [
                  'labels."k8s-pod/jobset_sigs_k8s_io/restart-attempt":'
                  f' "{attempt}"'
              ]
              + time_clauses
          )
          last_line = _first_line(
              run_logging_query(per_attempt_filter, order="DESC")
          )
          first_line = _first_line(
              run_logging_query(per_attempt_filter, order="ASC")
          )
          attempt_last = (
              format_timestamp(last_line) if last_line else overall_last
          )
          if first_line:
            attempt_start = format_timestamp(first_line)
          else:
            attempt_start = (
                workload_start if attempt == min_attempt else attempt_last
            )

          attempt_first = attempt_start
          if args.window_minutes > 0 and attempt_start and attempt_last:
            attempt_start_dt = parse_utc_timestamp(attempt_start)
            attempt_last_dt = parse_utc_timestamp(attempt_last)
            if attempt_start_dt and attempt_last_dt:
              attempt_first = max(
                  attempt_start_dt,
                  attempt_last_dt
                  - datetime.timedelta(minutes=args.window_minutes),
              ).strftime(_TS_FMT)

          return {
              "restart_attempt": attempt,
              "first_occurrence": attempt_first,
              "last_occurrence": attempt_last,
              "attempt_start": attempt_start,
          }

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=workers
        ) as attempt_pool:
          attempts = list(attempt_pool.map(_resolve_attempt, sorted_attempts))

  include_slice_states = bool(getattr(args, "include_slice_states", True))
  slice_state_summary: dict[str, Any] | None = None
  if include_slice_states:
    util_series: list[Any] = []
    restart_series: list[Any] = []
    state_source = "cloud_logging_attempt_bounds"
    if use_monitoring and monitoring_rows:
      discovered_nodes = sorted({
          str(r.get("node_name", ""))
          for r in monitoring_rows
          if r.get("node_name") and not _is_coordinator_head_row(r)
      })
      util_series, restart_series = fetch_slice_state_series_public(
          project_id=project_id,
          jobset_name=args.jobset_name,
          start_time=window_start,
          end_time=window_end,
          node_names=discovered_nodes,
      )
      state_source = "cloud_monitoring_slice_states"
    slice_state_summary = compute_slice_state_summary_via_monitoring(
        attempts=attempts,
        monitoring_rows=monitoring_rows,
        utilization_series=util_series,
        restart_series=restart_series,
        source=state_source,
    )
  output_data: dict[str, Any] = {}
  if args.restart_attempt >= 0:
    output_data["restart_attempt"] = args.restart_attempt
  if args.latest_attempts > 0:
    output_data["latest_attempts"] = args.latest_attempts
  output_data["first_occurrence"] = overall_first
  output_data["last_occurrence"] = overall_last
  output_data["workload_start"] = workload_start
  output_data["window_minutes"] = args.window_minutes
  output_data["attempts"] = attempts
  if slice_state_summary is not None:
    output_data["slice_state_summary"] = slice_state_summary
  output_data["search_window"] = {"start": window_start, "end": window_end}
  output_data["default_window_applied"] = default_window_applied
  if args.lookback_days and args.lookback_days > 0:
    output_data["lookback_days"] = args.lookback_days
  output_data["selector_mode"] = selector_mode
  output_data["used_fast_path"] = used_fast_path
  if active_windows is not None:
    output_data["active_windows"] = active_windows

  if include_node_mapping or use_monitoring:
    output_data["node_mapping"] = monitoring_rows
    if monitoring_summary:
      for meta_key in (
          "accelerator_type",
          "machine_type",
          "cluster_name",
          "location",
      ):
        if monitoring_summary.get(meta_key):
          output_data[meta_key] = monitoring_summary[meta_key]

  if args.output_file:
    file_payload = dict(output_data)
    file_payload["output_file"] = args.output_file
    output_dir = os.path.dirname(os.path.abspath(args.output_file))
    if output_dir:
      os.makedirs(output_dir, exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as output_file:
      json.dump(file_payload, output_file, indent=2)

  print(json.dumps(output_data))
  print("\n--- SUMMARY REPORT (summary_fields) ---")
  print(f"  first_occurrence: {overall_first}")
  print(f"  last_occurrence: {overall_last}")
  print(f"  workload_start: {workload_start}")
  print(f"  attempts: {len(attempts)}")
  if slice_state_summary is not None:
    sec_map = slice_state_summary["seconds_in_state"]
    print(
        "  slice_state_summary:"
        f" RUN={sec_map['RUN']}s,"
        f" SETUP={sec_map['SETUP']}s,"
        f" WAIT={sec_map['WAIT']}s,"
        f" IN_PLACE_RESTART={sec_map['IN_PLACE_RESTART']}s,"
        f" STOP={sec_map['STOP']}s"
        f" (productive_run_ratio={slice_state_summary['productive_run_ratio']},"
        " dominant_non_run_state="
        f"{slice_state_summary['dominant_non_run_state']})"
    )
  if args.latest_attempts > 0:
    print(f"  latest_attempts: {args.latest_attempts}")
  print(f"  selector_mode: {selector_mode}")
  print(f"  used_fast_path: {used_fast_path}")
  if include_node_mapping or use_monitoring:
    print(f"  node_mapping_count: {len(monitoring_rows)}")
    if monitoring_summary:
      for meta_key in (
          "cluster_name",
          "location",
          "accelerator_type",
          "machine_type",
      ):
        if monitoring_summary.get(meta_key):
          print(f"  {meta_key}: {monitoring_summary[meta_key]}")
  if default_window_applied:
    print(
        f"  default_window_applied: last {effective_lookback_days} days"
        f" ({window_start} .. {window_end}); pass --start/--end for older runs"
    )
  if len(attempts) > 1 or (len(attempts) == 1 and args.latest_attempts > 0):
    for attempt_entry in attempts:
      extras: list[str] = []
      missing_nodes = attempt_entry.get("missing_nodes")
      if isinstance(missing_nodes, Sequence) and missing_nodes:
        extras.append(f"missing_nodes={len(missing_nodes)}")
      outlier_nodes = attempt_entry.get("outlier_nodes")
      if isinstance(outlier_nodes, Sequence) and outlier_nodes:
        extras.append(f"outlier_nodes={len(outlier_nodes)}")
      replaced_nodes = attempt_entry.get("replaced_nodes")
      if isinstance(replaced_nodes, Sequence) and replaced_nodes:
        extras.append(f"replaced_nodes={len(replaced_nodes)}")
      extra_str = f" [{', '.join(extras)}]" if extras else ""
      print(
          f"    attempt {attempt_entry['restart_attempt']}:"
          f" {attempt_entry['first_occurrence']} ->"
          f" {attempt_entry['last_occurrence']} (attempt_start:"
          f" {attempt_entry['attempt_start']}){extra_str}"
      )
  if args.output_file:
    print(f"  output_file: {args.output_file}")
  print("---------------------------------------")
  sys.exit(0)


if __name__ == "__main__":
  main()

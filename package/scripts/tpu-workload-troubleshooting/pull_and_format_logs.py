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
"""Pulls logs in 5-minute increments, formats and masks them."""

import argparse
from collections.abc import Sequence
from concurrent import futures
import datetime
import importlib
import json
import os
import re
import sys
import time
import types
from typing import Any

if __package__:
  build_log_graph = importlib.import_module(".build_log_graph", __package__)
  log_query = importlib.import_module(".log_query", __package__)
  mask_segment_tool = importlib.import_module(".mask_segment_tool", __package__)
else:
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  build_log_graph = importlib.import_module("build_log_graph")
  log_query = importlib.import_module("log_query")
  mask_segment_tool = importlib.import_module("mask_segment_tool")


class DummyLoggingError(Exception):
  """Fallback error when optional Google Cloud libraries are unavailable."""


class GoogleAPICallError(DummyLoggingError):
  """Fallback GoogleAPICallError."""


class _ResourceExhaustedError(GoogleAPICallError):
  """Fallback ResourceExhaustedError."""


class _ServiceUnavailableError(GoogleAPICallError):
  """Fallback ServiceUnavailableError."""


class _InternalServerError(GoogleAPICallError):
  """Fallback InternalServerError."""


class _DeadlineExceededError(GoogleAPICallError):
  """Fallback DeadlineExceededError."""


class _TooManyRequestsError(GoogleAPICallError):
  """Fallback TooManyRequestsError."""


class _PermissionDeniedError(GoogleAPICallError):
  """Fallback PermissionDeniedError."""


class _UnauthenticatedError(GoogleAPICallError):
  """Fallback UnauthenticatedError."""


class _ForbiddenError(GoogleAPICallError):
  """Fallback ForbiddenError."""


class _InvalidArgumentError(GoogleAPICallError):
  """Fallback InvalidArgumentError."""


class _GoogleAPIError(DummyLoggingError):
  """Fallback GoogleAPIError."""


class _RetryError(_GoogleAPIError):
  """Fallback RetryError."""

  def __init__(self, message: str, cause: BaseException | None = None) -> None:
    super().__init__(message)
    self.cause = cause


class GoogleAuthError(DummyLoggingError):
  """Fallback GoogleAuthError."""


class DummyLoggingClient:
  """Fallback Logging Client stub."""

  def __init__(self, *unused_args: Any, **unused_kwargs: Any) -> None:
    pass

  def list_entries(self, *unused_args: Any, **unused_kwargs: Any) -> list[Any]:
    return []


_DummyGapiExcModule = types.SimpleNamespace(
    GoogleAPIError=_GoogleAPIError,
    GoogleAPICallError=GoogleAPICallError,
    RetryError=_RetryError,
    ResourceExhausted=_ResourceExhaustedError,
    ServiceUnavailable=_ServiceUnavailableError,
    InternalServerError=_InternalServerError,
    DeadlineExceeded=_DeadlineExceededError,
    TooManyRequests=_TooManyRequestsError,
    PermissionDenied=_PermissionDeniedError,
    Unauthenticated=_UnauthenticatedError,
    Forbidden=_ForbiddenError,
    InvalidArgument=_InvalidArgumentError,
)

_DummyGauthExcModule = types.SimpleNamespace(
    GoogleAuthError=GoogleAuthError,
)

_DummyLoggingModule = types.SimpleNamespace(
    Client=DummyLoggingClient,
)

_DummyCloudModule = types.SimpleNamespace(
    logging=_DummyLoggingModule,
)

_DummyGoogleModule = types.SimpleNamespace(
    cloud=_DummyCloudModule,
)

gauth_exc: Any = _DummyGauthExcModule
gauth_requests: Any = None
google: Any = _DummyGoogleModule
gapi_exc: Any = _DummyGapiExcModule
gapi_client_options: Any = None
_HAS_GCLOUD_SDK: bool = False

try:
  google = importlib.import_module("google")
  cloud = importlib.import_module("google.cloud")
  importlib.import_module("google.cloud.logging")
  logging_v2 = importlib.import_module("google.cloud.logging_v2")
  gauth_exc = importlib.import_module("google.auth.exceptions")
  gapi_exc = importlib.import_module("google.api_core.exceptions")
  try:
    gauth_requests = importlib.import_module("google.auth.transport.requests")
  except ImportError:
    gauth_requests = None
  try:
    gapi_client_options = importlib.import_module(
        "google.api_core.client_options"
    )
  except ImportError:
    gapi_client_options = None
  _HAS_GCLOUD_SDK = os.environ.get("USE_GCLOUD_CLI") != "1"
except ImportError:
  gauth_exc = _DummyGauthExcModule
  gauth_requests = None
  google = _DummyGoogleModule
  gapi_exc = _DummyGapiExcModule
  gapi_client_options = None
  _HAS_GCLOUD_SDK = False


# Windows longer than this are read as concurrent slices (see read_sliced).
_SLICE_THRESHOLD = datetime.timedelta(hours=6)


def get_known_hostnames(workload_name: str) -> list[str]:
  """Returns known hostnames for the workload.

  hostnames are now dynamically extracted from pod logs.

  Args:
    workload_name: Name of the workload.

  Returns:
    List of known hostnames.
  """
  del workload_name  # Unused.
  return []


def _str_to_bool(val: Any) -> bool:
  if isinstance(val, bool):
    return val
  return str(val).strip().lower() in ("1", "true", "yes", "y")


def _has_matching_outer_parens(expr: str) -> bool:
  """Returns True if expr is enclosed by a single pair of outer parentheses."""
  if not (expr.startswith("(") and expr.endswith(")")):
    return False
  depth = 0
  in_quotes = False
  escape = False
  for idx, ch in enumerate(expr):
    if escape:
      escape = False
      continue
    if ch == "\\":
      escape = True
      continue
    if ch == '"':
      in_quotes = not in_quotes
      continue
    if in_quotes:
      continue
    if ch == "(":
      depth += 1
    elif ch == ")":
      depth -= 1
      if depth == 0 and idx < len(expr) - 1:
        return False
  return depth == 0


_MAX_FILTER_EXTRA_CHARS = 18000
_MAX_NODE_CLAUSE_COUNT = 400
_NODE_OR_BLOCK_RE = re.compile(
    r'\(?resource\.labels\.node_name="[^"]+"'
    r'(?:\s+OR\s+resource\.labels\.node_name="[^"]+")+\)?'
)
_NODE_NAME_ITEM_RE = re.compile(r'resource\.labels\.node_name="([^"]+)"')

CONTAINER_ROLES = (
    "all",
    "user-workload",
    "pathways-rm",
    "proxy",
    "workers",
    "leader-workers",
    "colocated-python-sidecar",
)

_CLOUD_LOGGING_SEVERITIES = frozenset({
    "DEFAULT",
    "DEBUG",
    "INFO",
    "NOTICE",
    "WARNING",
    "ERROR",
    "CRITICAL",
    "ALERT",
    "EMERGENCY",
})

_ROLE_CONTAINER_CLAUSES = types.MappingProxyType({
    "user-workload": (
        'resource.labels.container_name!="pathways-rm" AND '
        'resource.labels.container_name!="pathways-proxy" AND '
        'resource.labels.container_name!="pathways-worker" AND '
        'resource.labels.container_name!="colocated-python-sidecar"'
    ),
    "pathways-rm": (
        '(resource.labels.container_name="pathways-rm" OR '
        'resource.labels.pod_name:"-rm-0")'
    ),
    "proxy": (
        '(resource.labels.container_name="pathways-proxy" OR '
        'resource.labels.pod_name:"-proxy-0")'
    ),
    "workers": (
        '(resource.labels.container_name="pathways-worker" OR '
        'resource.labels.container_name="worker")'
    ),
    "leader-workers": (
        '(resource.labels.container_name="pathways-worker" OR '
        'resource.labels.container_name="worker") AND '
        'labels."k8s-pod/batch_kubernetes_io/job-completion-index"="0"'
    ),
    "colocated-python-sidecar": (
        'resource.labels.container_name="colocated-python-sidecar"'
    ),
})

_ROLE_DEFAULT_TERMS = types.MappingProxyType({
    "user-workload": (
        '"completed step" OR "XPK Start" OR "XPK End" OR "started goodput" OR '
        '"Final goodput" OR "Restoring checkpoint" OR '
        '"[process=0] [sync] Finished load" OR '
        '"Shutting down cumulative goodput process" OR "commit_success" OR '
        '"removing existing directory" OR '
        "\"Specified 'force': removing existing directory\" OR "
        '"Specified `force`: removing existing directory" OR '
        '"Profile has already been started" OR "sidecar._get_next" OR '
        '"PlacementDataLoss" OR "insufficient unused quota" OR '
        '"Fatal Python error:" OR "Dict key mismatch" OR "zarr" OR '
        '"step-timebomb" OR "RemoteIterator" OR "DATA_LOSS" OR '
        '"Cannot access content" OR "403" OR '
        '"jax.errors.JaxRuntimeError" OR "Unable to initialize backend" OR '
        '"Connecting to IFRT proxy server" OR "RESOURCE_EXHAUSTED" OR '
        '"Check failed:" OR "CivetException" OR "Connection refused" OR '
        '"Traceback (most recent call last)" OR "SIGSEGV" OR "SIGABRT" OR '
        '"SIGILL"'
    ),
    "pathways-rm": (
        '"Build label" OR "Pathways Server serving on" OR "now ready" OR '
        '"slice ready" OR "Slices Now Ready" OR "New slice available" OR '
        '"slices available" OR "is unplaced" OR '
        '"Sufficient slices active" OR "Setting new slice event" OR '
        '"remaining assignable" OR "Job cancelled due to" OR '
        '"expected topology" OR "Expected slice size" OR '
        '"Newly added slice topology" OR "Unable to init placement" OR '
        '"PlacementDataLoss" OR "Executing zero-RAM scale-up" OR '
        '"PlaceSlice() failed" OR "insufficient unused quota" OR '
        '"Megascale detects a hang" OR "HANG_DETECTED" OR '
        '"CivetException" OR "Connection refused" OR '
        '"Memory cgroup out of memory" OR "Killed process" OR '
        '"SIGSEGV" OR "SIGABRT" OR "Check failed" OR "RET_CHECK failure"'
    ),
    "proxy": (
        '"IFRT proxy server started" OR "IFRT proxy server was terminated" OR '
        '"Starting new IFRT session" OR "Connection refused" OR '
        '"not yet heard from" OR "Build label" OR "EADDRINUSE" OR '
        '"Still waiting to acquire semaphore" OR "GOAWAY" OR '
        '"failed to agree on the protocol version" OR '
        '"UpdateAffectedComponent" OR "Unable to init placement" OR '
        '"slices available" OR "is unplaced" OR '
        '"PlacementDataLoss" OR "Executing zero-RAM scale-up" OR '
        '"Megascale detects a hang" OR "HANG_DETECTED" OR '
        '"RESOURCE_EXHAUSTED" OR "CompileTimeHbmOom" OR '
        '"FAILED_PRECONDITION" OR "RET_CHECK failure" OR '
        '"CivetException" OR "SIGSEGV" OR "SIGABRT" OR "Check failed"'
    ),
    "workers": (
        '"The host that have no TPU program running:" OR '
        '"Megascale hang detected" OR "Megascale detects a hang" OR '
        '"HANG_DETECTED" OR "FAILED_PRECONDITION" OR '
        '"jax.errors.JaxRuntimeError" OR "Recv completion error" OR '
        '"RET_CHECK failure" OR "Check failed:" OR "CivetException" OR '
        '"Connection refused" OR "EADDRINUSE" OR '
        '"Memory cgroup out of memory" OR "Killed process" OR '
        '"SIGSEGV" OR "SIGABRT" OR "SIGILL" OR "RESOURCE_EXHAUSTED"'
    ),
    "leader-workers": (
        '"The host that have no TPU program running:" OR '
        '"Megascale hang detected" OR "Megascale detects a hang" OR '
        '"HANG_DETECTED" OR "FAILED_PRECONDITION" OR '
        '"jax.errors.JaxRuntimeError" OR "Recv completion error" OR '
        '"RET_CHECK failure" OR "Check failed:" OR "CivetException" OR '
        '"Connection refused" OR "EADDRINUSE" OR '
        '"Memory cgroup out of memory" OR "Killed process" OR '
        '"SIGSEGV" OR "SIGABRT" OR "SIGILL" OR "RESOURCE_EXHAUSTED"'
    ),
    "colocated-python-sidecar": (
        '"sidecar._get_next" OR "Profile has already been started" OR '
        '"Fatal Python error:" OR "Traceback (most recent call last)" OR '
        '"SIGSEGV" OR "SIGABRT" OR "SIGILL" OR "Check failed:" OR '
        '"Memory cgroup out of memory" OR "Killed process" OR '
        '"RESOURCE_EXHAUSTED"'
    ),
})


def _compact_large_filter_extra(
    cleaned_extra: str,
    max_chars: int = _MAX_FILTER_EXTRA_CHARS,
    max_nodes: int = _MAX_NODE_CLAUSE_COUNT,
) -> str:
  """Compacts or truncates oversized node/OR filter clauses under max_chars."""
  node_matches = _NODE_NAME_ITEM_RE.findall(cleaned_extra)
  if len(cleaned_extra) <= max_chars and len(node_matches) <= max_nodes:
    return cleaned_extra

  def _replace_node_block(match: re.Match[str]) -> str:
    block = match.group(0)
    nodes = _NODE_NAME_ITEM_RE.findall(block)
    if len(nodes) <= max_nodes and len(cleaned_extra) <= max_chars:
      return block
    clause_set: set[str] = set()
    for node in nodes:
      pool_prefix = re.sub(r"-[a-z0-9]+$", "-", node)
      if pool_prefix != node:
        clause_set.add(f'resource.labels.node_name:"{pool_prefix}"')
      else:
        clause_set.add(f'resource.labels.node_name="{node}"')
    sorted_clauses = sorted(clause_set)
    kept: list[str] = []
    running_len = 2  # outer parens
    budget = max(256, max_chars - (len(cleaned_extra) - len(block)))
    for clause in sorted_clauses:
      sep_len = 4 if kept else 0
      if kept and running_len + sep_len + len(clause) > budget:
        break
      kept.append(clause)
      running_len += sep_len + len(clause)
    return f"({' OR '.join(kept)})"

  compacted = _NODE_OR_BLOCK_RE.sub(_replace_node_block, cleaned_extra)
  if len(compacted) <= max_chars:
    return compacted

  inner = (
      compacted[1:-1] if _has_matching_outer_parens(compacted) else compacted
  )
  or_parts = inner.split(" OR ")
  if len(or_parts) > 1:
    kept_parts: list[str] = []
    running_len = 2
    for part in or_parts:
      sep_len = 4 if kept_parts else 0
      if kept_parts and running_len + sep_len + len(part) > max_chars:
        break
      kept_parts.append(part)
      running_len += sep_len + len(part)
    return f"({' OR '.join(kept_parts)})"
  return compacted[:max_chars]


_FIELD_PAREN_OR_RE = re.compile(
    r'([A-Za-z0-9_.:"-]+)(=|:)\(\s*("(?:[^"\\]|\\.)*"'
    r'(?:\s+OR\s+"(?:[^"\\]|\\.)*")+)\s*\)'
)


def _expand_field_paren(match: re.Match[str]) -> str:
  """Expands `field=(a OR b)` shorthand into `(field=a OR field=b)`."""
  field, op, inner = match.group(1), match.group(2), match.group(3)
  vals = [part.strip() for part in inner.split(" OR ") if part.strip()]
  if len(vals) <= 1:
    return match.group(0)
  return "(" + " OR ".join(f"{field}{op}{v}" for v in vals) + ")"


def _normalize_filter_extra(raw_extra: str) -> str:
  """Sanitizes common Cloud Logging filter_extra syntax hazards."""
  cleaned = re.sub(r"\s+AND\s+\(\s*\)", "", raw_extra or "").strip()
  cleaned = re.sub(r"^(?:AND\s+)+|(?:\s+AND)+$", "", cleaned).strip()
  if not cleaned or cleaned == "()":
    return ""
  return _FIELD_PAREN_OR_RE.sub(_expand_field_paren, cleaned)


def build_logging_filter(
    project_id: str,
    resource_type: str = "k8s_container",
    workload_name: str = "",
    start_time_str: str = "",
    end_time_str: str = "",
    filter_extra: str = "",
    coordinator_only: bool = False,
    restart_attempt: int = -1,
    selector: str = "",
    cluster: str = "",
    namespace: str = "default",
    container_role: str = "all",
    severity_filter: str = "",
) -> str:
  """Builds a Cloud Logging filter.

  `selector` is the workload-selection clause, normally from
  log_query.choose_workload_selector (the indexed JobSet/LWS label, or the
  substring fallback). Without one the substring form is used.

  Args:
    project_id: GCP project ID the logs belong to.
    resource_type: Cloud Logging monitored resource type.
    workload_name: Workload (JobSet/LWS) name; empty for no workload clause.
    start_time_str: Inclusive lower timestamp bound; empty for none.
    end_time_str: Inclusive upper timestamp bound; only applied together with
      `start_time_str`.
    filter_extra: Additional raw filter clause, parenthesized and ANDed in.
    coordinator_only: Restrict k8s_container logs to the coordinator pod.
    restart_attempt: JobSet restart attempt to match; negative for any.
    selector: Workload-selection clause (see above).
    cluster: GKE cluster name to scope k8s_container logs to.
    namespace: Kubernetes namespace to scope k8s_container logs to.
    container_role: Optional Pathways container role preset (`all`,
      `user-workload`, `pathways-rm`, `proxy`, `workers`, `leader-workers`,
      `colocated-python-sidecar`).
    severity_filter: Optional minimum Cloud Logging severity (e.g. `ERROR`).

  Returns:
    The clauses joined with ` AND `.
  """
  filter_parts = [
      f'resource.type="{resource_type}"',
      f'resource.labels.project_id="{project_id}"',
  ]
  norm_role = (container_role or "all").strip().lower()
  if resource_type == "k8s_container" and workload_name:
    filter_parts.extend(log_query.scope_clauses(cluster, namespace))
    filter_parts.append(selector or log_query.substring_selector(workload_name))
    if coordinator_only:
      filter_parts.append(
          '(resource.labels.pod_name:"-0-0-" OR'
          ' resource.labels.pod_name:"-pathways-head" OR'
          ' resource.labels.pod_name:"-pwhd" OR'
          ' resource.labels.pod_name:"-slice-0-job-0" OR'
          ' resource.labels.pod_name:"-job-0-" OR'
          f' resource.labels.pod_name="{workload_name}-0")'
      )
    if norm_role in _ROLE_CONTAINER_CLAUSES:
      filter_parts.append(_ROLE_CONTAINER_CLAUSES[norm_role])
  if restart_attempt >= 0 and log_query.LWS_LABEL not in selector:
    filter_parts.append(
        'labels."k8s-pod/jobset_sigs_k8s_io/restart-attempt":'
        f' "{restart_attempt}"'
    )
  if severity_filter:
    sev_upper = severity_filter.strip().upper()
    if sev_upper in _CLOUD_LOGGING_SEVERITIES:
      filter_parts.append(f"severity>={sev_upper}")
    elif sev_upper == "FATAL":
      filter_parts.append("severity>=CRITICAL")

  effective_extra = filter_extra
  if not effective_extra and norm_role in _ROLE_DEFAULT_TERMS:
    effective_extra = _ROLE_DEFAULT_TERMS[norm_role]

  if effective_extra:
    cleaned_extra = _normalize_filter_extra(effective_extra)
    if cleaned_extra and cleaned_extra != "()":
      cleaned_extra = _compact_large_filter_extra(cleaned_extra)
      if not _has_matching_outer_parens(cleaned_extra):
        cleaned_extra = f"({cleaned_extra})"
      filter_parts.append(cleaned_extra)
  if start_time_str and end_time_str:
    filter_parts.append(f'timestamp >= "{start_time_str}"')
    filter_parts.append(f'timestamp <= "{end_time_str}"')
  elif start_time_str:
    filter_parts.append(f'timestamp >= "{start_time_str}"')

  return " AND ".join(filter_parts)


def _normalize_cli_entries(raw_entries):
  """Adds the `payload` key the SDK path produces to raw gcloud JSON entries."""
  results = []
  for item in raw_entries:
    json_payload = item.get("jsonPayload", {})
    text_payload = item.get("textPayload")
    if json_payload:
      payload = json_payload
    elif text_payload:
      payload = {"message": text_payload}
    else:
      payload = {"message": json.dumps(item)}
    item["payload"] = payload
    results.append(item)
  return results


def _sdk_entry_to_dict(entry):
  """Converts a Cloud Logging SDK entry to the gcloud JSON entry shape.

  Args:
    entry: A log entry yielded by `google.cloud.logging.Client.list_entries`.

  Returns:
    A dict with timestamp, payload, jsonPayload, textPayload, labels and
    resource labels.
  """
  if isinstance(entry.payload, dict):
    json_payload = entry.payload
    text_payload = None
    payload = entry.payload
  else:
    json_payload = {}
    text_payload = str(entry.payload)
    payload = {"message": text_payload}
  ts_str = (
      entry.timestamp.isoformat()
      if isinstance(entry.timestamp, datetime.datetime)
      else str(entry.timestamp)
  )
  # SDK LogEntry objects always define `resource` (a Resource with `labels`,
  # or None) and `labels` (a dict or None).
  resource_labels = {}
  if entry.resource is not None and isinstance(entry.resource.labels, dict):
    resource_labels = entry.resource.labels
  entry_labels = entry.labels if isinstance(entry.labels, dict) else {}
  return {
      "timestamp": ts_str,
      "severity": str(getattr(entry, "severity", "") or ""),
      "payload": payload,
      "jsonPayload": json_payload,
      "textPayload": text_payload,
      "labels": entry_labels,
      "resource": {"labels": resource_labels},
  }


def _build_logging_client(project_id: str) -> Any:
  """Constructs a Cloud Logging SDK client billed to `project_id` quota."""
  if gapi_client_options is not None and project_id:
    try:
      opts = gapi_client_options.ClientOptions(quota_project_id=project_id)
      return google.cloud.logging.Client(
          project=project_id, client_options=opts
      )
    except TypeError:
      pass
  return google.cloud.logging.Client(project=project_id)


def _default_raw_output_path(output_file: str) -> str:
  """Returns the sibling `.raw.json` path beside `output_file`."""
  stem, _ = os.path.splitext(output_file)
  return f"{stem}.raw.json"


def _resolve_raw_output_path(output_file: str, raw_output_file: str) -> str:
  """Resolves the companion raw JSON path inside the active scratch dir."""
  candidate = (raw_output_file or "").strip() or _default_raw_output_path(
      output_file
  )
  return log_query.resolve_scratch_path(candidate)


def _write_raw_logs_json(
    raw_output_path: str, raw_entries: Sequence[dict[str, Any]]
) -> None:
  """Writes raw unmasked/un-deduplicated Cloud Logging entries to JSON."""
  sorted_entries = sorted(
      list(raw_entries or []),
      key=lambda e: str(e.get("timestamp", "")) if isinstance(e, dict) else "",
  )
  os.makedirs(
      os.path.dirname(os.path.abspath(raw_output_path)), exist_ok=True
  )
  with open(raw_output_path, "w", encoding="utf-8") as rf:
    json.dump(sorted_entries, rf, indent=2, default=str)


_CREDENTIAL_ERROR_MARKERS = (
    "getting metadata from plugin failed",
    "reauthentication is needed",
    "account restricted",
    "access_denied",
)


def _is_sdk_credential_error(
    exc: BaseException,
    credential_exceptions: tuple[type[BaseException], ...],
) -> bool:
  """Returns True when `exc` or a wrapped cause indicates an auth failure."""
  stack: list[BaseException] = [exc]
  seen: set[int] = set()
  while stack:
    cur = stack.pop()
    if id(cur) in seen:
      continue
    seen.add(id(cur))
    if isinstance(cur, credential_exceptions):
      return True
    msg = str(cur).lower()
    if any(marker in msg for marker in _CREDENTIAL_ERROR_MARKERS):
      return True
    for attr in ("cause", "last_exception", "__cause__", "__context__"):
      nested = getattr(cur, attr, None)
      if isinstance(nested, BaseException) and id(nested) not in seen:
        stack.append(nested)
  return False


def _ensure_sdk_credentials(client: Any) -> None:
  """Refreshes invalid SDK credentials up front to avoid 60s gRPC retries."""
  if gauth_requests is None:
    return
  creds = getattr(client, "_credentials", None)
  if creds is None or getattr(creds, "valid", True):
    return
  refresh = getattr(creds, "refresh", None)
  if callable(refresh):
    refresh(gauth_requests.Request())


def _execute_via_sdk(project_id, query_filter, limit, order):
  """Reads through the Python client. Returns None to fall back to gcloud.

  Falling back is reserved for credential problems: the client authenticates
  with Application Default Credentials while gcloud may carry different ones
  (an account, or an `auth/authorization_token_file` inspection token), so an
  SDK permission refusal says nothing about what gcloud can read. The gcloud
  result is authoritative and raises on failure. Every other SDK failure
  raises LoggingQueryError -- never an empty list.

  Args:
    project_id: GCP project ID to read from.
    query_filter: Cloud Logging filter.
    limit: Maximum number of entries to return.
    order: "asc" for oldest first; anything else for newest first.

  Returns:
    The matching entries as dicts, or None when gcloud should be used instead.

  Raises:
    log_query.LoggingQueryError: the SDK read failed for a reason other than
      credentials.
  """
  transient_exceptions = (
      gapi_exc.ResourceExhausted,
      gapi_exc.ServiceUnavailable,
      gapi_exc.InternalServerError,
      gapi_exc.DeadlineExceeded,
      gapi_exc.TooManyRequests,
  )
  credential_exceptions = (
      gapi_exc.PermissionDenied,
      gapi_exc.Unauthenticated,
      gapi_exc.Forbidden,
      gauth_exc.GoogleAuthError,
  )
  retry_error_cls = getattr(gapi_exc, "RetryError", None)
  retry_exceptions: tuple[type[BaseException], ...] = (
      (retry_error_cls,) if isinstance(retry_error_cls, type) else ()
  )
  try:
    client = _build_logging_client(project_id)
  except (gauth_exc.GoogleAuthError, OSError, ValueError):
    # Client construction fails on missing/unusable ADC; gcloud may still work.
    return None
  try:
    _ensure_sdk_credentials(client)
  except credential_exceptions:
    return None
  order_by = "timestamp asc" if order.lower() == "asc" else "timestamp desc"
  max_retries, base_delay = 3, 2
  for attempt in range(max_retries):
    try:
      page_size = max(500, min(1000, limit)) if limit > 0 else 500
      entries = client.list_entries(
          filter_=query_filter,
          page_size=page_size,
          max_results=limit,
          order_by=order_by,
      )
      results = []
      for i, entry in enumerate(entries):
        if i >= limit:
          break
        results.append(_sdk_entry_to_dict(entry))
      return results
    except credential_exceptions:
      return None
    except retry_exceptions as exc:
      if _is_sdk_credential_error(exc, credential_exceptions):
        return None
      raise log_query.LoggingQueryError("transient", str(exc)) from exc
    except transient_exceptions as exc:
      if _is_sdk_credential_error(exc, credential_exceptions):
        return None
      if attempt == max_retries - 1:
        raise log_query.LoggingQueryError("transient", str(exc)) from exc
      time.sleep(base_delay * (2**attempt))
    except gapi_exc.GoogleAPICallError as exc:
      if _is_sdk_credential_error(exc, credential_exceptions):
        return None
      raise log_query.LoggingQueryError("error", str(exc)) from exc
  return None


def execute_logging_query(
    project_id: str,
    query_filter: str,
    limit: int = 500,
    bucket: str = "",
    location: str = "",
    view: str = "",
    order: str = "asc",
    timeout: float | None = None,
) -> list[dict[str, Any]]:
  """Returns matching entries; raises log_query.LoggingQueryError on failure.

  An empty list means the query ran and matched nothing. A refused or failed
  query is never reported as empty -- that is how an expired token used to
  surface as "no events" / WORKLOAD_NOT_FOUND.

  Args:
    project_id: GCP project ID to read from.
    query_filter: Cloud Logging filter.
    limit: Maximum number of entries to return.
    bucket: Optional log bucket to read from instead of the default view.
    location: Location of `bucket`.
    view: Log view within `bucket`.
    order: "asc" for oldest first, "desc" for newest first.
    timeout: Optional per-query subprocess timeout in seconds.

  Returns:
    The matching log entries, each with a `payload` key.
  """
  if _HAS_GCLOUD_SDK and not (bucket or location or view) and timeout is None:
    sdk_results = _execute_via_sdk(project_id, query_filter, limit, order)
    if sdk_results is not None:
      return sdk_results

  read_kwargs: dict[str, Any] = {
      "extra_args": _bucket_args(bucket, location, view),
  }
  if timeout is not None:
    read_kwargs["timeout"] = timeout
  raw_entries = log_query.read_entries(
      project_id,
      query_filter,
      limit,
      order,
      **read_kwargs,
  )
  return _normalize_cli_entries(raw_entries)


def _bucket_args(bucket="", location="", view=""):
  extra = []
  if bucket:
    extra.append(f"--bucket={bucket}")
  if location:
    extra.append(f"--location={location}")
  if view:
    extra.append(f"--view={view}")
  return extra


def auto_slice_minutes(start: str, end: str, requested: int = 0) -> int:
  """Slice width for [start, end]; 0 means read the window in one query."""
  if requested > 0:
    return requested
  span = log_query.parse_ts(end) - log_query.parse_ts(start)
  if span <= _SLICE_THRESHOLD:
    return 0
  return 360 if span > datetime.timedelta(days=1) else 120


def analyze_workload(
    workload_name: str,
    project_id: str,
    start_time: str | None = None,
    end_time: str | None = None,
    limit: int = 500,
    cluster: str = "",
    namespace: str = "",
    verify_when_empty: bool = False,
) -> dict[str, Any]:
  """Analyzes workload logs and extracts error events."""
  _, clean_workload = log_query.parse_workload_spec(workload_name)
  time_filter = ""
  if start_time and end_time:
    time_filter = (
        f' AND timestamp >= "{start_time}" AND timestamp <= "{end_time}"'
    )
  elif start_time:
    time_filter = f' AND timestamp >= "{start_time}"'

  scope_parts = log_query.scope_clauses(cluster, namespace)
  scope_filter = (" AND " + " AND ".join(scope_parts)) if scope_parts else ""

  now_ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
  report: dict[str, Any] = {
      "workload_name": clean_workload,
      "project_id": project_id,
      "timestamp_analyzed": now_ts,
      "stage_1_scheduling_admitted": True,
      "stage_2_pods_running": True,
      # Seeded as INCONCLUSIVE, never ALL_PODS_SCHEDULED_AND_RUNNING when 0
      # failure events are returned unless positive container-log evidence
      # confirms the pods actually logged.
      "overall_status": "INCONCLUSIVE_NO_EVENTS_FOUND",
      "window_applied": bool(start_time or end_time),
      "events_examined": 0,
      "failure_stage": None,
      "primary_root_cause": None,
      "failure_counts": {},
      "image_pull_failures": {},
      "sample_errors": [],
  }

  stage1_reasons = (
      'jsonPayload.reason="FailedScheduling" OR '
      'jsonPayload.reason="UntoleratedTaint" OR '
      'jsonPayload.reason="QuotaReserved" OR '
      'jsonPayload.reason="Inadmissible" OR '
      'jsonPayload.reason="Evicted"'
  )
  stage1_query = (
      'logName:"/logs/events" AND resource.type="k8s_pod" '
      f'AND resource.labels.pod_name:"{clean_workload}-"'
      f"{scope_filter} AND ({stage1_reasons}){time_filter}"
  )
  stage2_reasons = (
      '(jsonPayload.reason="Failed" OR jsonPayload.reason="BackOff" OR '
      'jsonPayload.reason="FailedMount" OR '
      'jsonPayload.reason="ErrImagePull" OR '
      'jsonPayload.reason="ImagePullBackOff" OR '
      'jsonPayload.message:"Init:ImagePullBackOff" OR '
      'jsonPayload.message:"pull" OR '
      'jsonPayload.message:"ImagePull" OR jsonPayload.message:"FailedMount") '
      'AND -jsonPayload.reason="Pulled" AND -jsonPayload.reason="Pulling"'
  )
  stage2_query = (
      'logName:"/logs/events" AND resource.type="k8s_pod" '
      f'AND resource.labels.pod_name:"{clean_workload}-"'
      f"{scope_filter} AND ({stage2_reasons}){time_filter}"
  )

  with futures.ThreadPoolExecutor(max_workers=2) as executor:
    stage1_future = executor.submit(
        execute_logging_query, project_id, stage1_query, limit
    )
    stage2_future = executor.submit(
        execute_logging_query, project_id, stage2_query, limit
    )

    stage1_entries = stage1_future.result()
    stage2_entries = stage2_future.result()

  stage1_counts = {}
  stage1_samples = []
  if stage1_entries:
    report["stage_1_scheduling_admitted"] = False
    for entry in stage1_entries:
      payload = entry.get("payload", {})
      reason = payload.get("reason", "UnknownSchedulingError")
      msg = payload.get("message", str(payload))
      stage1_counts[reason] = stage1_counts.get(reason, 0) + 1
      if len(stage1_samples) < 5 and msg not in stage1_samples:
        stage1_samples.append(f"[{reason}] {msg}")
  stage2_counts = {}
  stage2_samples = []
  image_failures = {}
  if stage2_entries:
    report["stage_2_pods_running"] = False
    for entry in stage2_entries:
      payload = entry.get("payload", {})
      reason = payload.get("reason", "UnknownStartupError")
      msg = payload.get("message", str(payload))
      if (
          "pull" in msg.lower()
          or "image" in msg.lower()
          or "init:imagepullbackoff" in msg.lower()
      ):
        cat = f"ImagePull_{reason}"
        img_name = None
        img_match = re.search(r'image\s+"([^"]+)"', msg)
        if img_match:
          img_name = img_match.group(1)
        else:
          inv_obj = payload.get("involvedObject", {})
          field_path = inv_obj.get("fieldPath", "")
          cont_match = re.search(r"{(.*)}", field_path)
          img_name = (
              f"container:{cont_match.group(1)}"
              if cont_match
              else "unknown_image"
          )
        if img_name:
          if img_name not in image_failures:
            image_failures[img_name] = {"count": 0, "reasons": {}}
          image_failures[img_name]["count"] += 1
          image_failures[img_name]["reasons"][reason] = (
              image_failures[img_name]["reasons"].get(reason, 0) + 1
          )
      elif "mount" in msg.lower() or "forbidden" in msg.lower():
        cat = f"VolumeMount_{reason}"
      else:
        cat = reason

      stage2_counts[cat] = stage2_counts.get(cat, 0) + 1
      if len(stage2_samples) < 8 and msg not in stage2_samples:
        stage2_samples.append(f"[{cat}] {msg}")
    report["image_pull_failures"] = image_failures

  report["events_examined"] = len(stage1_entries) + len(stage2_entries)

  if report["stage_1_scheduling_admitted"] and report["stage_2_pods_running"]:
    # Zero failure events alone is ambiguous: Kubernetes events expire quickly
    # (~1h) and k8s_container logs expire after 30d. Only upgrade to
    # ALL_PODS_SCHEDULED_AND_RUNNING if verify_when_empty confirms positive
    # container-log activity; otherwise report INCONCLUSIVE or expired audit.
    container_seen = False
    audit_entries: list[dict[str, Any]] = []
    if verify_when_empty:
      container_query = (
          'resource.type="k8s_container" '
          f'AND resource.labels.pod_name:"{clean_workload}-"'
          f"{scope_filter}{time_filter}"
      )
      audit_query = (
          f'logName:"projects/{project_id}/logs/'
          'cloudaudit.googleapis.com%2Factivity" '
          'AND (protoPayload.methodName:"pods.create" OR '
          'protoPayload.methodName:"jobs.create" OR '
          'protoPayload.methodName:"jobsets.create" OR '
          'protoPayload.methodName:"pathwaysjobs.create") '
          f'AND (protoPayload.resourceName:"{clean_workload}" OR '
          f'protoPayload.request.metadata.name:"{clean_workload}")'
          f"{time_filter}"
      )
      with futures.ThreadPoolExecutor(max_workers=2) as executor:
        c_fut = executor.submit(
            execute_logging_query, project_id, container_query, 1
        )
        a_fut = executor.submit(
            execute_logging_query, project_id, audit_query, 5
        )
        container_seen = bool(c_fut.result())
        audit_entries = a_fut.result()

    if container_seen:
      report["overall_status"] = "ALL_PODS_SCHEDULED_AND_RUNNING"
      report["primary_root_cause"] = (
          "No scheduling or startup failure events detected, and container "
          "logs confirm pods ran."
      )
    elif audit_entries:
      now_dt = datetime.datetime.now(datetime.timezone.utc)
      is_expired = False
      for a_entry in audit_entries:
        ts_raw = a_entry.get("timestamp", "")
        if ts_raw:
          try:
            if (now_dt - log_query.parse_ts(ts_raw)).days >= 30:
              is_expired = True
              break
          except ValueError:
            pass
      if is_expired:
        report["overall_status"] = "EXPIRED_CONTAINER_LOGS_AUDIT_ONLY"
        report["primary_root_cause"] = (
            "No events or k8s_container logs found, but 400-day cloudaudit"
            " records exist >30d ago. Container logs expired; check Cloud"
            " Logging or cloudaudit/Artifact Registry rather than assuming pods"
            " ran."
        )
      else:
        report["overall_status"] = "FAILED_STARTUP_NO_CONTAINER_LOGS"
        report["failure_stage"] = "Stage 2a (Sandbox / ImagePull / Init)"
        report["primary_root_cause"] = (
            "Pod/Job creation found in cloudaudit without k8s_container logs "
            "or retained failure events. Check Artifact Registry image tags "
            "and native-sidecar initContainers."
        )
    else:
      report["overall_status"] = "INCONCLUSIVE_NO_EVENTS_FOUND"
      if not report["window_applied"]:
        report["primary_root_cause"] = (
            "No scheduling or startup failure events returned, and no time "
            "window was supplied (gcloud defaulted to 1-day freshness). "
            "Re-run with explicit --start and --end."
        )
      else:
        report["primary_root_cause"] = (
            "No scheduling or startup failure events matched"
            " (events_examined=0). Zero events does not prove pods ran (k8s"
            " event TTL or 30d retention may have expired); verify"
            " k8s_container logs and 400-day cloudaudit."
        )

  if (
      not report["stage_1_scheduling_admitted"]
      and not report["stage_2_pods_running"]
  ):
    report["overall_status"] = "POD_SCHEDULING_AND_STARTUP_FAILURE"
    report["failure_stage"] = (
        "Stage 1a & Stage 2a (Scheduling/Admission + Startup/Initialization)"
    )
    report["failure_counts"] = {**stage1_counts, **stage2_counts}
    report["sample_errors"] = stage1_samples + stage2_samples
    top_s1 = (
        max(stage1_counts, key=lambda k: stage1_counts[k])
        if stage1_counts
        else "Unknown"
    )
    top_s2 = (
        max(stage2_counts, key=lambda k: stage2_counts[k])
        if stage2_counts
        else "Unknown"
    )
    report["primary_root_cause"] = (
        "Workload encountered both Stage 1 scheduling/admission errors (Top:"
        f" {top_s1}) and Stage 2 container startup/initialization errors"
        f" (Top: {top_s2})."
    )
  elif not report["stage_1_scheduling_admitted"]:
    report["overall_status"] = "POD_SCHEDULING_OR_ADMISSION_FAILURE"
    report["failure_stage"] = "Stage 1a (Kueue Admission or Kube-Scheduler)"
    report["failure_counts"] = stage1_counts
    report["sample_errors"] = stage1_samples
    top_s1 = (
        max(stage1_counts, key=lambda k: stage1_counts[k])
        if stage1_counts
        else "Unknown"
    )
    report["primary_root_cause"] = (
        f"Workload pods failed to schedule or admit. Top reason: {top_s1}"
    )
  elif not report["stage_2_pods_running"]:
    report["overall_status"] = "POD_STARTUP_OR_INITIALIZATION_FAILURE"
    report["failure_stage"] = (
        "Stage 2a (Kubelet Sandbox, ImagePull, or Volume Mount)"
    )
    report["failure_counts"] = stage2_counts
    report["sample_errors"] = stage2_samples
    top_s2 = (
        max(stage2_counts, key=lambda k: stage2_counts[k])
        if stage2_counts
        else "Unknown"
    )
    report["primary_root_cause"] = (
        f"Pods scheduled but failed to reach Running state due to {top_s2}."
        " Total startup errors detected:"
        f" {sum(stage2_counts.values())}."
    )

  return report


def parse_logs(entries: Any) -> list[dict[str, Any]]:
  """Parses raw log entries into structured dictionaries."""
  parsed_entries = []
  if not isinstance(entries, list):
    return parsed_entries
  for item in entries:
    resource = item.get("resource", {}) if isinstance(item, dict) else {}
    res_labels = (
        resource.get("labels", {}) if isinstance(resource, dict) else {}
    )
    pod_name = res_labels.get("pod_name", "unknown-pod")
    container_name = res_labels.get("container_name", "unknown-container")

    labels = item.get("labels", {}) if isinstance(item, dict) else {}
    if not isinstance(labels, dict):
      labels = {}
    if not isinstance(res_labels, dict):
      res_labels = {}

    attempt = (
        labels.get("k8s-pod/jobset_sigs_k8s_io/restart-attempt")
        or labels.get("jobset.sigs.k8s.io/restart-attempt")
        or labels.get("jobset_sigs_k8s_io/restart-attempt")
        or labels.get("restart-attempt")
        or labels.get("restart_attempt")
        or res_labels.get("k8s-pod/jobset_sigs_k8s_io/restart-attempt")
        or res_labels.get("jobset.sigs.k8s.io/restart-attempt")
        or res_labels.get("jobset_sigs_k8s_io/restart-attempt")
        or res_labels.get("restart-attempt")
        or res_labels.get("restart_attempt")
        or "0"
    )

    payload = item.get("payload", {}) if isinstance(item, dict) else {}
    message = payload.get("message") if isinstance(payload, dict) else None
    if not message:
      message = item.get("textPayload") or (
          json.dumps(item) if isinstance(item, dict) else str(item)
      )

    parsed_entries.append({
        "pod_name": pod_name,
        "container_name": container_name,
        "attempt": str(attempt),
        "message": message,
    })
  return parsed_entries


def apply_first_per_pod(
    entries: list[dict[str, Any]], n: int
) -> list[dict[str, Any]]:
  """Keeps the first `n` entries and the last entry of each pod/container.

  The last entry is always kept because a pod's fatal error is often its final
  matching line, logged after routine or cascade lines.

  Args:
    entries: Parsed log entries in chronological/query order.
    n: Number of leading entries to keep per (attempt, pod_name, container).

  Returns:
    Filtered list of entries in original order.
  """
  if n <= 0 or not entries:
    return entries
  indices_by_pod: dict[tuple[str, str, str], list[int]] = {}
  for idx, entry in enumerate(entries):
    key = (
        str(entry.get("attempt", "0")),
        str(entry.get("pod_name", "unknown-pod")),
        str(entry.get("container_name", "unknown-container")),
    )
    indices_by_pod.setdefault(key, []).append(idx)
  keep: set[int] = set()
  for idx_list in indices_by_pod.values():
    keep.update(idx_list[:n])
    if len(idx_list) > n:
      keep.add(idx_list[-1])
  return [entries[i] for i in sorted(keep)]


def mask_message(
    message_str: str,
    known_hostnames: list[str],
    mask_counters: dict[str, int] | None = None,
) -> tuple[str, dict[str, Any]]:
  """Masks sensitive tokens in a log message."""
  spans = []
  for line in message_str.splitlines():
    tokens = mask_segment_tool.tokenize_line(line, known_hostnames)
    if tokens:
      spans.append(tokens)
  if not spans:
    return "", {}
  masked_str, tokens_map = mask_segment_tool.mask_segment(
      spans, mask_segment_tool.DEFAULT_MASKED_TYPES, mask_counters
  )
  return masked_str, tokens_map


_COORDINATOR_POD_RE = re.compile(
    r"(-0-0(?:-|$)|-pathways-head|-pwhd|-slice-0-job-0|-job-0-|-head-|-orch-)",
    re.IGNORECASE,
)

_NUMERIC_EXIT_CODE_RES = (
    re.compile(r"\bEXIT_CODE\s*[=:]\s*(-?\d+)\b", re.IGNORECASE),
    re.compile(r"\bexited\s*\(?code\s*[=:]?\s*(-?\d+)\)?", re.IGNORECASE),
    re.compile(r"\bexit[ _]code\s*[=:]?\s*(-?\d+)\b", re.IGNORECASE),
    re.compile(r"\breturncode\s*[=:]?\s*(-?\d+)\b", re.IGNORECASE),
    re.compile(
        r"\bProcess exited with (?:code |status )?(-?\d+)\b", re.IGNORECASE
    ),
    re.compile(r"\bterminated with exit code\s+(-?\d+)\b", re.IGNORECASE),
    re.compile(r"\bexiting\s+(\d+)\b", re.IGNORECASE),
)

_SIGNAL_EXIT_PATTERNS = (
    (re.compile(r"\bSIGILL\b|Signal 4\b", re.IGNORECASE), "132(SIGILL)"),
    (
        re.compile(
            r"\bSIGABRT\b|Signal 6\b|Check failed:|WatchDog Timebomb",
            re.IGNORECASE,
        ),
        "134(SIGABRT)",
    ),
    (
        re.compile(
            r"\bSIGKILL\b|Signal 9\b|OOMKilled|Stopping container",
            re.IGNORECASE,
        ),
        "137(SIGKILL)",
    ),
    (
        re.compile(
            r"\bSIGSEGV\b|Signal 11\b|Segmentation fault", re.IGNORECASE
        ),
        "139(SIGSEGV)",
    ),
    (re.compile(r"\bSIGTERM\b|Signal 15\b", re.IGNORECASE), "143(SIGTERM)"),
)


def is_coordinator_pod(pod_name: str) -> bool:
  """Returns True if pod_name matches a coordinator / Pathways head pod."""
  return bool(_COORDINATOR_POD_RE.search(pod_name or ""))


def extract_exit_codes_from_message(message: str) -> list[str]:
  """Extracts numeric exit codes and POSIX signal codes from a log message."""
  if not message:
    return []
  found: list[str] = []
  for rx in _NUMERIC_EXIT_CODE_RES:
    for m in rx.finditer(message):
      code_str = m.group(1)
      if code_str not in found:
        found.append(code_str)
  for sig_rx, sig_code in _SIGNAL_EXIT_PATTERNS:
    if sig_rx.search(message) and sig_code not in found:
      found.append(sig_code)
  return found


def extract_exit_codes_by_role(
    entries: list[dict[str, Any]],
) -> dict[str, list[str]]:
  """Extracts exit codes split into coordinator vs culprit worker hosts/pods."""
  coord_codes: list[str] = []
  culprit_codes: list[str] = []
  for entry in entries:
    pod_name = str(entry.get("pod_name", ""))
    msg = str(entry.get("message", ""))
    codes = extract_exit_codes_from_message(msg)
    if not codes:
      continue
    target = coord_codes if is_coordinator_pod(pod_name) else culprit_codes
    for c in codes:
      if c not in target:
        target.append(c)
  return {
      "coordinator_exit_codes": coord_codes,
      "culprit_host_exit_codes": culprit_codes,
  }


def main():
  parser = argparse.ArgumentParser(
      description="Pull, format, mask and group workload logs."
  )
  parser.add_argument("--project_id", required=True)
  parser.add_argument("--workload_name", default="")
  parser.add_argument("--last_occurrence", default="")
  parser.add_argument(
      "--start",
      default="",
      help=(
          "Window start (RFC3339). With --end, queries the whole window instead"
          " of stepping back from --last_occurrence."
      ),
  )
  parser.add_argument("--end", default="", help="Window end (RFC3339).")
  parser.add_argument("--output_file", required=True)
  parser.add_argument(
      "--raw_output_file",
      default="",
      help=(
          "Optional JSON path for raw unmasked, un-deduplicated Cloud Logging"
          " entries (defaults to <output_stem>.raw.json beside --output_file)"
      ),
  )
  parser.add_argument("--mappings_file", default="")
  parser.add_argument("--deduplicate", default="False")
  parser.add_argument("--bucket", default="")
  parser.add_argument("--location", default="")
  parser.add_argument("--view", default="")
  parser.add_argument(
      "--severity_filter",
      default="",
      help="Filter logs by minimum severity (e.g. ERROR, FATAL)",
  )
  parser.add_argument(
      "--max_lines",
      type=int,
      default=5000,
      help="Maximum number of output lines",
  )
  parser.add_argument(
      "--unmask", default="False", help="Automatically unmask output if True"
  )
  parser.add_argument(
      "--filter_extra", default="", help="Additional log filter expressions"
  )
  parser.add_argument("--limit", type=int, default=5000, help="Log read limit")
  parser.add_argument(
      "--duration_minutes",
      type=int,
      default=5,
      help="Log lookback duration in minutes (default 5)",
  )
  parser.add_argument(
      "--lookback_days",
      type=int,
      default=0,
      help="Lookback duration in days when --start is omitted (e.g. 180)",
  )
  parser.add_argument(
      "--freshness",
      default="",
      help="Log freshness/lookback duration (e.g. 180d, 30d, 7d)",
  )
  parser.add_argument(
      "--coordinator_only",
      nargs="?",
      const=True,
      default=False,
      type=_str_to_bool,
      help="Only query coordinator logs",
  )
  parser.add_argument(
      "--full_window",
      nargs="?",
      const=True,
      default=False,
      type=_str_to_bool,
      help=(
          "Allow multi-day query windows without clamping to trailing"
          " duration_minutes."
      ),
  )
  parser.add_argument(
      "--resource_type",
      default="k8s_container",
      help="GCP resource type filter, e.g. k8s_container, gce_instance",
  )
  parser.add_argument(
      "--pod_analyzer_mode",
      action="store_true",
      help="Run 2-stage pod startup logic instead of standard parsing",
  )
  parser.add_argument(
      "--restart_attempt",
      type=int,
      default=-1,
      help=(
          "JobSet restart attempt index to filter by (default -1 for no filter)"
      ),
  )
  parser.add_argument(
      "--slice_minutes",
      type=int,
      default=0,
      help=(
          "Read an explicit --start/--end window as concurrent slices of this"
          " width. 0 (default) = auto: windows over 6h are sliced (120 min, or"
          " 360 min beyond 1 day); --limit then applies per slice."
      ),
  )
  parser.add_argument(
      "--cluster",
      "--cluster_name",
      dest="cluster",
      default="",
      help="Optional GKE cluster name to scope to",
  )
  parser.add_argument(
      "--namespace", default="default", help="Kubernetes namespace"
  )
  parser.add_argument(
      "--max_concurrent_workers",
      type=int,
      default=8,
      help=(
          "Maximum concurrent workers for sliced Cloud Logging queries"
          " (default 8)"
      ),
  )
  parser.add_argument(
      "--lws_name",
      default="",
      help=(
          "Optional LeaderWorkerSet name (shorthand for "
          "--workload_name=lws:<name>)"
      ),
  )
  parser.add_argument(
      "--container_role",
      default="all",
      choices=CONTAINER_ROLES,
      help=(
          "Optional Pathways container role filter: all, user-workload, "
          "pathways-rm, proxy, workers, leader-workers, "
          "colocated-python-sidecar"
      ),
  )
  parser.add_argument(
      "--first_per_pod",
      type=int,
      default=0,
      help=(
          "If > 0, keep only the first N matching entries and the last "
          "matching entry per pod/container."
      ),
  )

  args = parser.parse_args()
  if args.lws_name and not args.workload_name:
    args.workload_name = f"lws:{args.lws_name}"
  elif (
      args.lws_name
      and ":" not in args.workload_name
      and args.workload_name == args.lws_name
  ):
    args.workload_name = f"lws:{args.lws_name}"
  try:
    _run(args)
  except log_query.LoggingQueryError as exc:
    log_query.fail(
        exc,
        context=(
            f"pull_and_format_logs project={args.project_id}"
            f" workload={args.workload_name}"
        ),
    )


def _normalize_ts_input(raw: str) -> str:
  """Normalizes common timestamp strings to strict RFC3339 UTC when needed."""
  val = (raw or "").strip()
  if not val:
    return ""
  if re.fullmatch(r"\d{4}-\d{2}-\d{2}", val):
    return f"{val}T00:00:00Z"
  candidate = val.replace(" ", "T", 1) if " " in val and "T" not in val else val
  if re.fullmatch(
      r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})",
      candidate,
  ):
    return candidate
  try:
    return log_query.fmt_ts(log_query.parse_ts(candidate))
  except ValueError:
    return val


def _parse_freshness_to_timedelta(
    freshness_str: str,
) -> datetime.timedelta | None:
  """Parses a freshness string like '180d', '30d', '12h' into a timedelta.

  Args:
    freshness_str: Duration string with optional trailing unit (`d`, `h`, `m`,
      or `s`). Unitless integers default to days.

  Returns:
    The parsed `datetime.timedelta`, or `None` if `freshness_str` is empty or
    does not match a valid `<integer>[d|h|m|s]` duration format.
  """
  if not freshness_str:
    return None
  val = freshness_str.strip().lower()
  m = re.match(r"^(\d+)([dhms]?)$", val)
  if not m:
    return None
  num, unit = int(m.group(1)), m.group(2)
  if unit == "d" or not unit:
    return datetime.timedelta(days=num)
  elif unit == "h":
    return datetime.timedelta(hours=num)
  elif unit == "m":
    return datetime.timedelta(minutes=num)
  elif unit == "s":
    return datetime.timedelta(seconds=num)
  return None


def _query_window(args):
  """The window the run will read, or None if only gcloud's default applies."""
  start_norm = _normalize_ts_input(args.start)
  end_norm = _normalize_ts_input(args.end)
  if start_norm:
    end = end_norm or log_query.fmt_ts(
        datetime.datetime.now(datetime.timezone.utc)
    )
    try:
      start_dt = log_query.parse_ts(start_norm)
      end_dt = log_query.parse_ts(end)
      if end_dt == start_dt:
        end = log_query.fmt_ts(end_dt + datetime.timedelta(seconds=1))
        end_dt = log_query.parse_ts(end)
    except (ValueError, TypeError):
      start_dt = None
      end_dt = None
    if not args.full_window and start_dt and end_dt:
      if (end_dt - start_dt).total_seconds() > 86400:
        mins = args.duration_minutes or 5
        clamped_start = end_dt - datetime.timedelta(minutes=mins)
        sys.stderr.write(
            f"WARNING: Requested window ({start_norm} to {end}) spans > 1"
            f" day; clamping to trailing {mins} minutes ("
            f"{log_query.fmt_ts(clamped_start)} to {end})."
            " --full_window=true is required for multi-day spans.\n"
        )
        return log_query.fmt_ts(clamped_start), end
    return start_norm, end
  if args.last_occurrence:
    last = log_query.parse_ts(_normalize_ts_input(args.last_occurrence))
    mins = args.duration_minutes or 5
    start = last - datetime.timedelta(minutes=max(mins, 5))
    return log_query.fmt_ts(start), log_query.fmt_ts(last)
  lookback_delta = None
  if getattr(args, "lookback_days", 0) and args.lookback_days > 0:
    lookback_delta = datetime.timedelta(days=args.lookback_days)
  elif getattr(args, "freshness", ""):
    lookback_delta = _parse_freshness_to_timedelta(args.freshness)

  if lookback_delta is not None:
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    if end_norm:
      try:
        end_dt = log_query.parse_ts(end_norm)
      except (ValueError, TypeError):
        end_dt = now_utc
    else:
      end_dt = now_utc
    start_dt = end_dt - lookback_delta
    return log_query.fmt_ts(start_dt), log_query.fmt_ts(end_dt)

  if end_norm:
    try:
      end_dt = log_query.parse_ts(end_norm)
      mins = max(args.duration_minutes or 60, 5)
      return (
          log_query.fmt_ts(end_dt - datetime.timedelta(minutes=mins)),
          end_norm,
      )
    except (ValueError, TypeError):
      pass
  return None


def _run_filter(
    args: argparse.Namespace,
    selector: str,
    start_time_str: str = "",
    end_time_str: str = "",
) -> str:
  """Builds the logging filter for `_run` from its parsed arguments.

  Args:
    args: Parsed command-line arguments.
    selector: Workload selector clause chosen by `_run`.
    start_time_str: Optional window start timestamp.
    end_time_str: Optional window end timestamp.

  Returns:
    The Cloud Logging filter expression.
  """
  return build_logging_filter(
      args.project_id,
      args.resource_type,
      args.workload_name,
      start_time_str,
      end_time_str,
      args.filter_extra,
      args.coordinator_only,
      restart_attempt=args.restart_attempt,
      selector=selector,
      cluster=args.cluster,
      namespace=args.namespace,
      container_role=args.container_role,
      severity_filter=args.severity_filter,
  )


def _split_top_level_or_terms(expr: str) -> list[str]:
  """Splits a filter_extra expression on top-level OR operators."""
  cleaned = (expr or "").strip()
  if _has_matching_outer_parens(cleaned):
    cleaned = cleaned[1:-1].strip()
  if " OR " not in cleaned:
    return [cleaned] if cleaned else []
  parts: list[str] = []
  cur: list[str] = []
  depth = 0
  in_quotes = False
  escape = False
  i = 0
  while i < len(cleaned):
    ch = cleaned[i]
    if escape:
      cur.append(ch)
      escape = False
      i += 1
      continue
    if ch == "\\":
      cur.append(ch)
      escape = True
      i += 1
      continue
    if ch == '"':
      in_quotes = not in_quotes
      cur.append(ch)
      i += 1
      continue
    if not in_quotes:
      if ch == "(":
        depth += 1
      elif ch == ")":
        depth = max(0, depth - 1)
      elif depth == 0 and cleaned[i : i + 4] == " OR ":
        term = "".join(cur).strip()
        if term:
          parts.append(term)
        cur = []
        i += 4
        continue
    cur.append(ch)
    i += 1
  tail = "".join(cur).strip()
  if tail:
    parts.append(tail)
  return parts


def _fetch_window_with_fallback(
    args: argparse.Namespace,
    selector: str,
    truncation: dict[str, Any],
    win_start: str,
    win_end: str,
) -> list[dict[str, Any]]:
  """Queries [win_start, win_end], retrying with smaller slices/limits on exit 75."""
  slice_minutes = auto_slice_minutes(win_start, win_end, args.slice_minutes)
  workers = max(1, args.max_concurrent_workers or 8)
  extra_args = _bucket_args(args.bucket, args.location, args.view)
  try:
    if slice_minutes:
      sliced = log_query.read_sliced(
          args.project_id,
          _run_filter(args, selector),
          win_start,
          win_end,
          slice_minutes,
          args.limit,
          max_workers=workers,
          order="asc",
          extra_args=extra_args,
      )
      truncation["truncated"] = sliced["truncated"]
      truncation["slices"] = sliced["slices"]
      return _normalize_cli_entries(sliced["entries"])
    return _fetch_logs_with_filter(
        args,
        selector,
        truncation,
        start_time_str=win_start,
        end_time_str=win_end,
    )
  except log_query.LoggingQueryError as exc:
    if exc.exit_code != log_query.EXIT_QUERY_FAILED:
      raise
    try:
      span = log_query.parse_ts(win_end) - log_query.parse_ts(win_start)
    except ValueError:
      span = datetime.timedelta(0)
    if span <= datetime.timedelta(minutes=30) and args.limit < 1000:
      raise

    fb_configs: list[tuple[int, int]] = []
    if span > datetime.timedelta(minutes=30):
      first_slice = 30 if (slice_minutes == 0 or slice_minutes > 30) else 15
      fb_configs.append((first_slice, min(args.limit, 1000)))
      fb_configs.append((15, min(args.limit, 500)))
    else:
      fb_configs.append((0, min(args.limit, 1000)))
      fb_configs.append((15, min(args.limit, 500)))

    last_exc = exc
    for fb_slice, fb_limit in fb_configs:
      if fb_slice == slice_minutes and fb_limit == args.limit:
        continue
      sys.stderr.write(
          f"WARNING: Query failed ({exc}); retrying with"
          f" slice_minutes={fb_slice}, limit={fb_limit}.\n"
      )
      try:
        if fb_slice > 0:
          sliced = log_query.read_sliced(
              args.project_id,
              _run_filter(args, selector),
              win_start,
              win_end,
              fb_slice,
              fb_limit,
              max_workers=workers,
              order="asc",
              extra_args=extra_args,
          )
          truncation["truncated"] = bool(sliced["truncated"])
          truncation["slices"] = sliced["slices"]
          return _normalize_cli_entries(sliced["entries"])
        fb_filter = _run_filter(args, selector, win_start, win_end)
        rows = execute_logging_query(
            args.project_id,
            fb_filter,
            limit=fb_limit,
            bucket=args.bucket,
            location=args.location,
            view=args.view,
        )
        if len(rows) >= fb_limit:
          truncation["truncated"] = True
        return rows
      except log_query.LoggingQueryError as retry_exc:
        if retry_exc.exit_code != log_query.EXIT_QUERY_FAILED:
          raise
        last_exc = retry_exc

    # If a large filter_extra OR list still triggers exit 75 / invalid_argument,
    # query smaller OR-term batches and merge deduplicated entries.
    extra_clause = args.filter_extra or _ROLE_DEFAULT_TERMS.get(
        (args.container_role or "").strip().lower(), ""
    )
    or_terms = _split_top_level_or_terms(extra_clause)
    if len(or_terms) > 8:
      batch_slice = 30 if span > datetime.timedelta(minutes=30) else 0
      batch_limit = min(args.limit, 500)
      combined_entries: list[dict[str, Any]] = []
      seen_keys: set[tuple[str, str, str]] = set()
      for idx in range(0, len(or_terms), 8):
        batch_expr = "(" + " OR ".join(or_terms[idx : idx + 8]) + ")"
        orig_extra = args.filter_extra
        args.filter_extra = batch_expr
        try:
          if batch_slice > 0:
            sliced = log_query.read_sliced(
                args.project_id,
                _run_filter(args, selector),
                win_start,
                win_end,
                batch_slice,
                batch_limit,
                max_workers=workers,
                order="asc",
                extra_args=extra_args,
            )
            batch_rows = _normalize_cli_entries(sliced["entries"])
            if sliced["truncated"]:
              truncation["truncated"] = True
          else:
            batch_rows = execute_logging_query(
                args.project_id,
                _run_filter(args, selector, win_start, win_end),
                limit=batch_limit,
                bucket=args.bucket,
                location=args.location,
                view=args.view,
            )
            if len(batch_rows) >= batch_limit:
              truncation["truncated"] = True
        finally:
          args.filter_extra = orig_extra
        for row in batch_rows:
          pod = row.get("resource", {}).get("labels", {}).get("pod_name", "")
          msg = row.get("payload", "") or row.get("textPayload", "")
          key = (row.get("timestamp", ""), pod, str(msg))
          if key not in seen_keys:
            seen_keys.add(key)
            combined_entries.append(row)
      combined_entries.sort(key=lambda r: r.get("timestamp", ""))
      return combined_entries
    raise last_exc from exc


def _fetch_logs_with_filter(
    args: argparse.Namespace,
    selector: str,
    truncation: dict[str, Any],
    start_time_str: str = "",
    end_time_str: str = "",
) -> list[dict[str, Any]]:
  """Runs one logging query for `_run`, flagging truncation at the limit.

  Args:
    args: Parsed command-line arguments.
    selector: Workload selector clause chosen by `_run`.
    truncation: `_run`'s truncation record; "truncated" is set to True when the
      query returns `args.limit` or more rows.
    start_time_str: Optional window start timestamp.
    end_time_str: Optional window end timestamp.

  Returns:
    The rows returned by `execute_logging_query`.
  """
  query_filter = _run_filter(args, selector, start_time_str, end_time_str)
  rows = execute_logging_query(
      args.project_id,
      query_filter,
      limit=args.limit,
      bucket=args.bucket,
      location=args.location,
      view=args.view,
  )
  if len(rows) >= args.limit:
    truncation["truncated"] = True
  return rows


def _run(args):
  """Runs the pull/format pipeline (or pod analyzer mode) for parsed flags.

  Args:
    args: The parsed command-line arguments.
  """
  args.output_file = log_query.resolve_scratch_path(args.output_file)
  if args.mappings_file:
    args.mappings_file = log_query.resolve_scratch_path(args.mappings_file)

  log_query.preflight(
      args.project_id,
      extra_args=_bucket_args(args.bucket, args.location, args.view) or None,
  )

  if args.pod_analyzer_mode:
    report = analyze_workload(
        args.workload_name,
        args.project_id,
        start_time=args.start,
        end_time=args.end,
        limit=args.limit,
        cluster=args.cluster,
        namespace=args.namespace,
        verify_when_empty=True,
    )
    os.makedirs(
        os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True
    )
    with open(args.output_file, "w", encoding="utf-8") as f:
      json.dump(report, f, indent=2)
    print(f"Successfully generated pod analyzer report to {args.output_file}")
    print("\n--- SUMMARY REPORT (summary_fields) ---")
    print(f"  overall_status: {report['overall_status']}")
    print(f"  failure_stage: {report.get('failure_stage')}")
    print(f"  events_examined: {report['events_examined']}")
    print(f"  window_applied: {report['window_applied']}")
    print(f"  output_file: {args.output_file}")
    print("---------------------------------------")
    return

  deduplicate_bool = args.deduplicate.lower() in ("true", "1", "yes")
  unmask_bool = args.unmask.lower() in ("true", "1", "yes")

  known_hostnames = (
      get_known_hostnames(args.workload_name) if args.workload_name else []
  )
  raw_output: list[dict[str, Any]] = []
  target_entries = []

  # Choose the workload selector once. The indexed JobSet label avoids a full
  # scan of every container log in the window; the probe falls back to the
  # substring match for workloads whose pods do not carry the label. A custom
  # bucket/view is not probed (the probe reads _Default) and keeps substring.
  selector, selector_mode = "", "substring"
  window = _query_window(args)
  if (
      args.resource_type == "k8s_container"
      and args.workload_name
      and not args.coordinator_only
      and window
      and not (args.bucket or args.location or args.view)
  ):
    selector, selector_mode = log_query.choose_workload_selector(
        args.project_id,
        args.workload_name,
        window[0],
        window[1],
        cluster=args.cluster,
        namespace=args.namespace,
    )
  elif args.coordinator_only:
    selector_mode = "coordinator_regex"

  truncation = {"truncated": False, "slices": []}

  # An explicit window wins: it is the only mode that can reach a historical
  # incident. Without one, gcloud applies its default freshness (1 day), so a
  # sweep over an older run returns zero hits and still reports success -- the
  # failure mode is silent, and it defeats the whole-window crash sweep that
  # Milestone 1 mandates.
  if window and (
      args.start
      or args.end
      or (
          not args.last_occurrence
          and (
              getattr(args, "lookback_days", 0)
              or getattr(args, "freshness", "")
          )
      )
  ):
    win_start, win_end = window
    raw_output = _fetch_window_with_fallback(
        args, selector, truncation, win_start, win_end
    )
    target_entries = parse_logs(raw_output)
  elif not args.last_occurrence:
    try:
      raw_output = _fetch_logs_with_filter(args, selector, truncation)
    except log_query.LoggingQueryError as exc:
      if exc.exit_code == log_query.EXIT_QUERY_FAILED and args.limit >= 1000:
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        fb_end = log_query.fmt_ts(now_utc)
        lookback_delta = (
            datetime.timedelta(days=args.lookback_days)
            if getattr(args, "lookback_days", 0) > 0
            else _parse_freshness_to_timedelta(getattr(args, "freshness", ""))
        ) or datetime.timedelta(hours=24)
        fb_start = log_query.fmt_ts(now_utc - lookback_delta)
        raw_output = _fetch_window_with_fallback(
            args, selector, truncation, fb_start, fb_end
        )
      else:
        raise
    target_entries = parse_logs(raw_output)
  else:
    last_occurrence_str = args.last_occurrence
    if last_occurrence_str.endswith("Z"):
      last_occurrence_str = last_occurrence_str[:-1] + "+00:00"
    last_occurrence_dt = datetime.datetime.fromisoformat(last_occurrence_str)

    match_pattern = re.compile(
        r"error|fatal|segfault|ret_check|exit_code", re.IGNORECASE
    )

    num_steps = max(1, args.duration_minutes // 5)
    found_matches = False
    for i in range(num_steps):
      end_dt = last_occurrence_dt - datetime.timedelta(minutes=5 * i)
      start_dt = last_occurrence_dt - datetime.timedelta(minutes=5 * (i + 1))

      start_time_str = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
      end_time_str = end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

      raw_output = _fetch_logs_with_filter(
          args,
          selector,
          truncation,
          start_time_str=start_time_str,
          end_time_str=end_time_str,
      )
      parsed_entries = parse_logs(raw_output)

      if not parsed_entries:
        continue

      for entry in parsed_entries:
        if match_pattern.search(entry["message"]):
          found_matches = True
          break

      if found_matches:
        target_entries = parsed_entries
        break

    if not found_matches:
      start_dt = last_occurrence_dt - datetime.timedelta(
          minutes=args.duration_minutes
      )
      start_time_str = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
      end_time_str = last_occurrence_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

      raw_output = _fetch_logs_with_filter(
          args,
          selector,
          truncation,
          start_time_str=start_time_str,
          end_time_str=end_time_str,
      )
      target_entries = parse_logs(raw_output)

  total_found = len(target_entries)
  first_per_pod = args.first_per_pod or 0
  if first_per_pod > 0:
    target_entries = apply_first_per_pod(target_entries, first_per_pod)

  # Dynamic Hostname Extension
  for entry in target_entries:
    pod_name = entry["pod_name"]
    if pod_name not in known_hostnames:
      known_hostnames.append(pod_name)

  # Group by attempt, pod_name, and container
  grouped = {}
  error_pattern = re.compile(
      r"error|fatal|segfault|ret_check|exception|unavailable|refused|"
      r"check\s+failed:|civetexception|unable\s+to\s+init\s+placement|"
      r"jaxruntimeerror|cannot\s+access\s+content|memory\s+cgroup\s+out\s+of\s+memory|"
      r"killed\s+process|data_loss|failed_precondition|resource_exhausted|"
      r"megascale\s+detects\s+a\s+hang|hang_detected|eaddrinuse|sigsegv|sigabrt|sigkill|"
      r"\b403\b|forbidden|removing\s+existing\s+directory|"
      r"profile\s+has\s+already\s+been\s+started|is\s+unplaced|"
      r"sidecar\._get_next|placementdataloss|executing\s+zero-ram\s+scale-up|"
      r"placeslice\(\)\s+failed|insufficient\s+unused\s+quota",
      re.IGNORECASE,
  )
  exit_zero_pattern = re.compile(
      r"EXIT_CODE\s*=\s*0|\bexit\s+code[:\s]+0\b|\[\s*OK\s*\]", re.IGNORECASE
  )
  saw_exit_zero = False
  error_logs_count = 0

  for entry in target_entries:
    message = entry["message"]
    if error_pattern.search(message):
      error_logs_count += 1
    if exit_zero_pattern.search(message):
      saw_exit_zero = True

    if args.severity_filter:
      sev_upper = args.severity_filter.strip().upper()
      if sev_upper not in _CLOUD_LOGGING_SEVERITIES and sev_upper != "FATAL":
        if sev_upper not in message.upper():
          continue

    attempt = entry["attempt"]
    if args.restart_attempt >= 0 and str(args.restart_attempt) != str(attempt):
      continue

    pod_name = entry["pod_name"]
    container = entry["container_name"]

    if attempt not in grouped:
      grouped[attempt] = {}
    if pod_name not in grouped[attempt]:
      grouped[attempt][pod_name] = {}
    if container not in grouped[attempt][pod_name]:
      grouped[attempt][pod_name][container] = []

    grouped[attempt][pod_name][container].extend(message.splitlines())

  # Run build_log_graph re-assembly per container/attempt, then mask and label
  global_id = 1
  output_lines = []
  seen_templates = set()
  all_mappings = {}
  global_mask_counters = {}

  for attempt in sorted(grouped.keys()):
    for pod_name in sorted(grouped[attempt].keys()):
      for container in sorted(grouped[attempt][pod_name].keys()):
        lines = grouped[attempt][pod_name][container]
        if not lines:
          continue

        assembled_msgs = build_log_graph.build_and_render_tree(lines)
        for msg in assembled_msgs:
          masked_pod, pod_mappings = mask_message(
              pod_name, known_hostnames, global_mask_counters
          )
          masked_msg, msg_mappings = mask_message(
              msg, known_hostnames, global_mask_counters
          )
          if not masked_msg:
            continue

          if deduplicate_bool:
            template = re.sub(r"_\d+\]", "]", masked_msg)
            if template in seen_templates:
              continue
            seen_templates.add(template)

          all_mappings.update(pod_mappings)
          all_mappings.update(msg_mappings)

          labeled_msg = f"[ID: {global_id}] [{masked_pod}] {masked_msg}"
          output_lines.append(labeled_msg)
          global_id += 1

          if len(output_lines) >= args.max_lines:
            break
        if len(output_lines) >= args.max_lines:
          break
      if len(output_lines) >= args.max_lines:
        break

  combined_messages_count = len(output_lines)
  final_output_text = "\n\n".join(output_lines) + "\n"

  if unmask_bool and all_mappings:
    sorted_tokens = sorted(all_mappings.keys(), key=len, reverse=True)
    for token in sorted_tokens:
      orig_value = all_mappings[token].get("value", "")
      if orig_value:
        final_output_text = final_output_text.replace(token, orig_value)

  # Ensure target directory exists
  os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
  with open(args.output_file, "w", encoding="utf-8") as f:
    f.write(final_output_text)

  raw_output_path = _resolve_raw_output_path(
      args.output_file, getattr(args, "raw_output_file", "")
  )
  _write_raw_logs_json(raw_output_path, raw_output)

  if args.mappings_file:
    os.makedirs(
        os.path.dirname(os.path.abspath(args.mappings_file)), exist_ok=True
    )
    with open(args.mappings_file, "w", encoding="utf-8") as mf:
      json.dump(all_mappings, mf, indent=2)

  role_exit_codes = extract_exit_codes_by_role(target_entries)
  coord_exit_str = ",".join(role_exit_codes["coordinator_exit_codes"]) or "NONE"
  culprit_exit_str = (
      ",".join(role_exit_codes["culprit_host_exit_codes"]) or "NONE"
  )

  print(
      f"Successfully pulled and formatted {combined_messages_count} logs to"
      f" {args.output_file}"
  )
  print("\n--- SUMMARY REPORT (summary_fields) ---")
  truncated_slices = [
      f"{slice_stat['start']}..{slice_stat['end']}"
      for slice_stat in truncation["slices"]
      if slice_stat["truncated"]
  ]
  swallowed_errors_despite_exit_zero = saw_exit_zero and error_logs_count > 0
  print(f"  original_count: {total_found}")
  print(f"  deduplicated_count: {combined_messages_count}")
  print(f"  error_fatal_count: {error_logs_count}")
  print(f"  coordinator_exit_codes: {coord_exit_str}")
  print(f"  culprit_host_exit_codes: {culprit_exit_str}")
  print(
      "  swallowed_errors_despite_exit_zero:"
      f" {swallowed_errors_despite_exit_zero}"
  )
  if swallowed_errors_despite_exit_zero:
    print(
        "  WARNING: EXIT_CODE=0 / [ OK ] observed alongside"
        f" {error_logs_count} fatal/error log lines; container may have"
        " swallowed an earlier exception."
    )
  print(f"  selector_mode: {selector_mode}")
  print(f"  slices: {len(truncation['slices']) or 1}")
  print(f"  truncated: {truncation['truncated']}")
  if truncated_slices:
    print(f"  truncated_slices: {', '.join(truncated_slices)}")
  if truncation["truncated"]:
    print(
        "  WARNING: at least one query hit --limit; results are TRUNCATED and"
        " prove nothing negative. Narrow the window or raise --limit."
    )
  print(f"  output_file: {args.output_file}")
  print(f"  raw_output_file: {raw_output_path}")
  print("---------------------------------------")


if __name__ == "__main__":
  main()

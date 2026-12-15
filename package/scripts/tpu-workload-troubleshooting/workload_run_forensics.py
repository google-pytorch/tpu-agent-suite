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
"""Read-only run forensics analyzers for multi-run GKE TPU JobSet triage.

Provides deterministic subcommands for the `workload-run-forensics` workflow:
  - classify-workload-state
  - list-jobset-runs
  - recover-jobset-spec
  - scheduled-events-by-pool
  - decode-tas-message
  - cube-ledger
  - check-failure-observability

All operations are strictly read-only (Cloud Logging queries, cluster/pod
state/log lookups, or offline fixture files). No cluster mutations are
performed.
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
import zoneinfo

if __package__:
  log_query = importlib.import_module(".log_query", __package__)
else:
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  log_query = importlib.import_module("log_query")

NODES_PER_TPU7X_CUBE = 16
# FATAL (tensorflow/compiler/xla/runtime/common_lib.cc)
DEFAULT_STDERR_LOG_LEVEL = 3
DEFAULT_MIN_LOG_LEVEL = 0  # INFO (local /tmp/tpu_logs only)

_TAS_RE = re.compile(
    r'topology\s+"(?P<topology>[^"]+)"\s+allows\s+to\s+fit\s+only\s+'
    r"(?P<fit>\d+)\s+out\s+of\s+(?P<needed>\d+)\s+slice\(s\).*?"
    r"Total\s+nodes\s+(?P<total_nodes>\d+);\s*excluded:\s*(?P<excluded>.*)",
    re.DOTALL,
)
_QUOTA_RE = re.compile(
    r"(?:to\s+pod\s+set\s+(?P<pod_set>[^\s:]+):\s*)?"
    r"insufficient\s+unused\s+quota(?:\s+in\s+cohort)?\s+for\s+"
    r"(?P<resource>[^\s,]+)\s+in\s+flavor\s+(?P<flavor>[^\s,]+),\s*"
    r"(?P<needed_amount>\d+)(?P<needed_unit>[A-Za-z]+)?\s+more\s+needed",
    re.IGNORECASE,
)
_ASSIGNED_NODE_RE = re.compile(
    r"Successfully\s+assigned\s+(?P<namespace>[^\s/]+)/(?P<pod>[^\s]+)\s+to\s+"
    r"(?P<node>[^\s]+)"
)


def parse_utc(ts: str) -> datetime.datetime:
  """Parses an ISO-8601 UTC timestamp string."""
  cleaned = ts.strip()
  if cleaned.endswith("Z"):
    cleaned = cleaned[:-1] + "+00:00"
  dt = datetime.datetime.fromisoformat(cleaned)
  if dt.tzinfo is None:
    dt = dt.replace(tzinfo=datetime.timezone.utc)
  return dt.astimezone(datetime.timezone.utc)


def format_pdt(ts: str) -> str:
  """Formats an ISO-8601 UTC timestamp string into America/Los_Angeles."""
  if not ts:
    return ""
  try:
    dt = parse_utc(ts).astimezone(zoneinfo.ZoneInfo("America/Los_Angeles"))
    return dt.strftime("%Y-%m-%d %H:%M:%S %Z")
  except ValueError:
    return ts


def _load_json_file(path: str) -> Any:
  with open(path, "r", encoding="utf-8") as fh:
    content = fh.read().strip()
    if not content:
      return []
    return json.loads(content)


def _run_readonly_cmd(cmd: list[str]) -> str:
  """Executes a read-only gcloud or kubectl command and returns stdout."""
  res = subprocess.run(
      cmd,
      capture_output=True,
      text=True,
      check=False,
      timeout=120,
  )
  if res.returncode != 0:
    raise RuntimeError(
        f"Read-only command failed (exit {res.returncode}): {' '.join(cmd)}\n"
        f"{res.stderr.strip()}"
    )
  return res.stdout


def _fetch_logging_json(
    project_id: str,
    log_filter: str,
    limit: int = 1000,
    order: str = "asc",
) -> list[dict[str, Any]]:
  """Runs a read-only `gcloud logging read` command returning JSON entries."""
  return log_query.read_entries(
      project_id,
      log_filter,
      limit,
      order=order,
      timeout=120,
  )


def _write_output_and_summary(
    result: dict[str, Any],
    summary_fields: list[str],
    output_file: str,
) -> None:
  """Writes full JSON result to `output_file` and prints summary fields."""
  output_file = log_query.resolve_scratch_path(output_file)
  if output_file:
    out_dir = os.path.dirname(os.path.abspath(output_file))
    if out_dir:
      os.makedirs(out_dir, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as fh:
      json.dump(result, fh, indent=2)
    result["output_file"] = output_file

  print(json.dumps(result, indent=2))
  print("\n--- SUMMARY REPORT (summary_fields) ---")
  for field in summary_fields:
    val = result.get(field)
    if isinstance(val, (dict, list)):
      print(f"  {field}: {json.dumps(val)}")
    else:
      print(f"  {field}: {val}")
  print("---------------------------------------")


def _clean_prefix(workload_prefix: str) -> str:
  """Strips an optional `<kind>:` prefix from a workload prefix."""
  raw = (workload_prefix or "").strip()
  if ":" in raw:
    _, _, name = raw.partition(":")
    return name.strip()
  return raw


def _extract_jobset_name(raw_name: str, workload_prefix: str) -> str:
  """Extracts the JobSet/LWS name (e.g. `train-8k-5`) from a Job or Pod."""
  if not raw_name:
    return ""
  clean_prefix = _clean_prefix(workload_prefix)
  match = re.search(
      rf"^({re.escape(clean_prefix)}-\d+)\b",
      raw_name,
  )
  if match:
    return match.group(1)
  if raw_name.startswith(clean_prefix):
    parts = raw_name.split("-")
    prefix_parts = clean_prefix.split("-")
    if len(parts) > len(prefix_parts):
      return "-".join(parts[: len(prefix_parts) + 1])
    return raw_name
  return raw_name


def extract_nodepool_from_node(node_name: str, cluster_name: str = "") -> str:
  """Extracts the GKE node pool name from a node hostname."""
  if not node_name:
    return ""
  name = node_name.strip()
  if cluster_name and name.startswith(f"gke-{cluster_name}-"):
    rest = name[len(f"gke-{cluster_name}-") :]
    parts = rest.split("-")
    if len(parts) >= 3:
      return "-".join(parts[:-2])
  # Generic GKE pattern: gke-<cluster>-<nodepool>-<8charhash>-<4charsuffix>
  match = re.fullmatch(
      r"gke-[a-z0-9-]+?-(np-[a-z0-9-]+)-[a-f0-9]{6,10}-[a-z0-9]+", name
  )
  if match:
    return match.group(1)
  parts = name.split("-")
  if len(parts) >= 4 and parts[0] == "gke":
    return "-".join(parts[2:-2])
  return name


def _detect_run_config_anomalies(
    run_doc: dict[str, Any],
    workload_prefix: str = "",
    project_id: str = "",
) -> list[dict[str, Any]]:
  """Detects common Pathways/JobSet/hostNetwork configuration anomalies."""
  del workload_prefix, project_id
  anomalies: list[dict[str, Any]] = []
  containers = run_doc.get("containers") or []
  env = run_doc.get("env") or {}
  extracted = run_doc.get("extracted_flags") or {}
  max_slice_restarts = run_doc.get("max_slice_restarts") or []

  proxy_containers = [
      c for c in containers if "pathways-proxy" in (c.get("name") or "")
  ]
  rm_present = any("pathways-rm" in (c.get("name") or "") for c in containers)
  proxy_has_virtual_slices = bool(extracted.get("virtual_slices")) or any(
      re.search(r"--virtual[_-]slices", c.get("command") or "")
      for c in proxy_containers
  )
  has_elastic_signal = (
      bool(max_slice_restarts)
      or any(
          "elastic_enable" in k.lower()
          or "num_elastic_slices" in k.lower()
          or "elastic" in k.lower()
          or "elastic" in str(v).lower()
          for k, v in env.items()
      )
      or any(
          "elastic_enable" in (c.get("command") or "").lower()
          or "num_elastic_slices" in (c.get("command") or "").lower()
          for c in containers
      )
  )
  if proxy_containers and not proxy_has_virtual_slices:
    if has_elastic_signal or rm_present:
      run_doc["virtual_slices_missing_on_proxy"] = True
    if has_elastic_signal:
      anomalies.append({
          "code": "MISSING_VIRTUAL_SLICES_FLAG",
          "detail": (
              "pathways-proxy container is missing --virtual_slices while "
              "elastic flags/env or workers.maxSliceRestarts are present."
          ),
      })

  sidecar_flags = extracted.get("sidecar_name") or []
  has_colocated_sidecar = any(
      "colocated-python-sidecar" in (c.get("name") or "") for c in containers
  )
  if sidecar_flags and not has_colocated_sidecar:
    anomalies.append({
        "code": "DANGLING_SIDECAR_NAME_FLAG",
        "detail": (
            f"--sidecar_name={sidecar_flags} is set, but no "
            "colocated-python-sidecar container exists in the pod spec."
        ),
    })

  collisions = list(run_doc.get("_prom_collisions") or [])
  if not collisions and run_doc.get("host_network"):
    port_re = re.compile(
        r"--(?:temporary_flag_for_debugging_prometheus_exporter_port|"
        r"(?:prometheus|metrics|monitoring)[a-z0-9_-]*port)[=\s]+(\d+)",
        re.IGNORECASE,
    )
    by_port: dict[str, list[str]] = {}
    for c in containers:
      for m in port_re.finditer(c.get("command") or ""):
        by_port.setdefault(m.group(1), []).append(c.get("name") or "container")
    for port, cnames in by_port.items():
      if len(cnames) >= 2:
        collisions.append((port, cnames))
  for port, cnames in collisions:
    anomalies.append({
        "code": "HOSTNETWORK_PROMETHEUS_PORT_COLLISION",
        "detail": (
            f"Multiple containers ({', '.join(cnames)}) share Prometheus/"
            f"exporter port {port} on hostNetwork or a shared pod."
        ),
    })

  low_restarts = []
  for val in max_slice_restarts:
    try:
      if int(val) <= 1:
        low_restarts.append(int(val))
    except (TypeError, ValueError):
      pass
  if low_restarts:
    anomalies.append({
        "code": "LOW_MAX_SLICE_RESTARTS_BUDGET",
        "detail": (
            f"workers.maxSliceRestarts={low_restarts} (<= 1); a single slice "
            "failure can exhaust the budget and trigger a full JobSet restart "
            "before elastic recovery completes."
        ),
    })

  now_utc = datetime.datetime.now(datetime.timezone.utc)
  created_at = str(run_doc.get("created_at") or "")
  logs_expired = bool(run_doc.get("audit_only_logs_expired"))
  if not logs_expired and created_at:
    try:
      if now_utc - parse_utc(created_at) > datetime.timedelta(days=30):
        logs_expired = True
    except ValueError:
      pass

  return anomalies


def _extract_pod_status_signals(
    entry: dict[str, Any],
) -> tuple[int | None, int, bool]:
  """Extracts pod termination and log-expiry signals from a log/audit entry.

  Args:
    entry: A Cloud Logging or Kubernetes audit entry dictionary containing
      optional `protoPayload` / `status` container status fields.

  Returns:
    A `(workload_container_exit_code, worker_rm_proxy_failures, logs_expired)`
    tuple where:
      - `workload_container_exit_code`: Integer exit code of the primary
        workload container (`workload`, `main`, `jax-tpu`, or `user-workload`),
        or `None` if no terminated workload container status with a valid
        integer `exitCode` is present in `entry`.
      - `worker_rm_proxy_failures`: Count of non-zero exit codes observed across
        infrastructure containers (`worker`, `pathways-rm`, `pathways-proxy`).
      - `logs_expired`: `True` if `entry` is flagged as
        `audit_only_logs_expired`, `False` otherwise.
  """
  proto = entry.get("protoPayload") or {}
  req = proto.get("request") or {}
  resp = proto.get("response") or {}
  status_obj = (
      req.get("status") or resp.get("status") or entry.get("status") or {}
  )
  wl_exit_code: int | None = None
  infra_failures = 0
  if isinstance(status_obj, dict):
    all_statuses = list(status_obj.get("containerStatuses") or []) + list(
        status_obj.get("initContainerStatuses") or []
    )
    for cs in all_statuses:
      if not isinstance(cs, dict):
        continue
      cname = str(cs.get("name") or "").lower()
      state = cs.get("state") or {}
      last_state = cs.get("lastState") or {}
      term = (
          state.get("terminated")
          or last_state.get("terminated")
          or cs.get("terminated")
          or {}
      )
      if isinstance(term, dict) and "exitCode" in term:
        try:
          ecode = int(term["exitCode"])
        except (TypeError, ValueError):
          continue
        if "workload" in cname or cname in ("main", "jax-tpu", "user-workload"):
          wl_exit_code = ecode
        elif ecode != 0 and any(
            k in cname for k in ("worker", "pathways-rm", "pathways-proxy")
        ):
          infra_failures += 1
  logs_expired = bool(entry.get("audit_only_logs_expired"))
  return wl_exit_code, infra_failures, logs_expired


def recover_specs_from_audit_entries(
    entries: list[dict[str, Any]],
    workload_prefix: str,
    project_id: str = "",
) -> dict[str, Any]:
  """Extracts per-run JobSet specs from `io.k8s.batch.v1.jobs.create` audit logs.

  Groups child Job creations belonging to the same JobSet instance (within a
  5-minute creation window) into a single run record, and distinguishes
  recreated JobSets that reuse the same name later.

  Args:
    entries: Audit log entries (`io.k8s.batch.v1.jobs.create`).
    workload_prefix: Workload name prefix (e.g. `train-8k`).
    project_id: Optional GCP project ID.

  Returns:
    Dict containing `runs` (ordered chronologically), `exclusion_counts_by_run`,
    `exclusion_list_drift`, and `pins_healthy_only`.
  """
  clean_prefix = _clean_prefix(workload_prefix)
  sorted_entries = sorted(entries, key=lambda entry: entry.get("timestamp", ""))
  raw_runs: list[dict[str, Any]] = []

  for entry in sorted_entries:
    ts = entry.get("timestamp", "")
    res_proj = (
        ((entry.get("resource") or {}).get("labels") or {}).get("project_id")
        or project_id
        or ""
    )
    wl_exit, infra_fails, entry_expired = _extract_pod_status_signals(entry)
    proto = entry.get("protoPayload") or {}
    req = proto.get("request") or {}
    meta = req.get("metadata") or {}
    labels = meta.get("labels") or {}
    annotations = meta.get("annotations") or {}

    jobset_name = (
        labels.get("jobset.sigs.k8s.io/jobset-name")
        or annotations.get("jobset.sigs.k8s.io/jobset-name")
        or labels.get("leaderworkerset.sigs.k8s.io/name")
        or labels.get("leaderworkerset.sigs.k8s.io/lws-name")
        or _extract_jobset_name(
            meta.get("name", "")
            or proto.get("resourceName", "").rsplit("/", 1)[-1],
            clean_prefix,
        )
    )
    if not jobset_name or not jobset_name.startswith(clean_prefix):
      continue

    spec = req.get("spec") or {}
    tmpl = spec.get("template") or {}
    tmpl_meta = tmpl.get("metadata") or {}
    tmpl_labels = tmpl_meta.get("labels") or {}
    tmpl_ann = tmpl_meta.get("annotations") or {}
    pod_specs: list[dict[str, Any]] = []
    if isinstance(tmpl.get("spec"), dict) and tmpl.get("spec"):
      pod_specs.append(tmpl["spec"])
    for rj in spec.get("replicatedJobs") or []:
      if isinstance(rj, dict):
        rj_pod = (
            ((rj.get("template") or {}).get("spec") or {})
            .get("template", {})
            .get("spec")
        )
        if isinstance(rj_pod, dict) and rj_pod:
          pod_specs.append(rj_pod)
    for w_spec in spec.get("workers") or []:
      if isinstance(w_spec, dict):
        w_pod = (w_spec.get("template") or {}).get("spec")
        if isinstance(w_pod, dict) and w_pod:
          pod_specs.append(w_pod)
    ctrl_pod = (spec.get("controllerTemplate") or {}).get("spec")
    if isinstance(ctrl_pod, dict) and ctrl_pod:
      pod_specs.append(ctrl_pod)
    pod_spec = pod_specs[0] if pod_specs else {}

    failure_policy = spec.get("failurePolicy")
    backoff_limit = spec.get("backoffLimit")
    backoff_limit_per_index = spec.get("backoffLimitPerIndex")
    for rj in spec.get("replicatedJobs") or []:
      if isinstance(rj, dict):
        rj_job_spec = (rj.get("template") or {}).get("spec") or {}
        if isinstance(rj_job_spec, dict):
          if (
              backoff_limit is None
              and rj_job_spec.get("backoffLimit") is not None
          ):
            backoff_limit = rj_job_spec.get("backoffLimit")
          if (
              backoff_limit_per_index is None
              and rj_job_spec.get("backoffLimitPerIndex") is not None
          ):
            backoff_limit_per_index = rj_job_spec.get("backoffLimitPerIndex")
    max_slice_restarts: list[Any] = [
        w.get("maxSliceRestarts")
        for w in spec.get("workers") or []
        if isinstance(w, dict) and "maxSliceRestarts" in w
    ]

    queue_name = (
        labels.get("kueue.x-k8s.io/queue-name")
        or annotations.get("kueue.x-k8s.io/queue-name")
        or tmpl_labels.get("kueue.x-k8s.io/queue-name")
        or tmpl_ann.get("kueue.x-k8s.io/queue-name")
        or ""
    )
    node_selector = dict(pod_spec.get("nodeSelector") or {})

    excluded_pools: list[str] = []
    partition_states: list[str] = []
    affinity = (
        (pod_spec.get("affinity") or {})
        .get("nodeAffinity", {})
        .get("requiredDuringSchedulingIgnoredDuringExecution", {})
    )
    for term in affinity.get("nodeSelectorTerms") or []:
      for expr in term.get("matchExpressions") or []:
        key = expr.get("key", "")
        op = expr.get("operator", "")
        vals = list(expr.get("values") or [])
        if key == "cloud.google.com/gke-nodepool" and op == "NotIn":
          for val in vals:
            if val not in excluded_pools:
              excluded_pools.append(val)
        elif "partition" in key and key.endswith("-state") and op == "In":
          for val in vals:
            if val not in partition_states:
              partition_states.append(val)

    for label_key, label_val in node_selector.items():
      if (
          "partition" in label_key
          and label_key.endswith("-state")
          and label_val not in partition_states
      ):
        partition_states.append(label_val)

    pins_healthy_only = partition_states == ["HEALTHY"] or (
        "HEALTHY" in partition_states and "DEGRADED" not in partition_states
    )

    # Extract all containers and initContainers (including native sidecars)
    env_map: dict[str, str] = {}
    image = ""
    command_str = ""
    all_containers_summary: list[dict[str, Any]] = []
    native_sidecars: list[dict[str, Any]] = []
    host_network = any(bool(ps.get("hostNetwork")) for ps in pod_specs)
    shared_prom_collisions: list[tuple[str, list[str]]] = []
    extracted_flags: dict[str, Any] = {
        "virtual_slices": [],
        "sidecar_name": [],
        "prometheus_flags": [],
    }

    primary_containers = pod_spec.get("containers") or []
    if primary_containers:
      container_zero = primary_containers[0]
      image = container_zero.get("image", "")
      cmd_parts = list(container_zero.get("command") or []) + list(
          container_zero.get("args") or []
      )
      command_str = " ".join(str(part) for part in cmd_parts)

    prom_port_re = re.compile(
        r"--(?:temporary_flag_for_debugging_prometheus_exporter_port|"
        r"(?:prometheus|metrics|monitoring)[a-z0-9_-]*port)[=\s]+(\d+)",
        re.IGNORECASE,
    )
    for ps in pod_specs:
      ps_host_net = bool(ps.get("hostNetwork"))
      ps_ports: dict[str, list[str]] = {}
      ps_container_count = 0
      for section, is_init in (("initContainers", True), ("containers", False)):
        for c in ps.get(section) or []:
          if not isinstance(c, dict):
            continue
          ps_container_count += 1
          c_name = str(c.get("name") or "")
          c_cmd = " ".join(
              str(p)
              for p in list(c.get("command") or []) + list(c.get("args") or [])
          )
          c_env = {
              str(e["name"]): str(e["value"])
              for e in c.get("env") or []
              if isinstance(e, dict) and "name" in e and "value" in e
          }
          env_map.update(c_env)
          rec: dict[str, Any] = {
              "name": c_name,
              "image": str(c.get("image") or ""),
              "section": section,
              "command": c_cmd,
          }
          if is_init and c.get("restartPolicy"):
            rec["restartPolicy"] = str(c.get("restartPolicy"))
          all_containers_summary.append(rec)
          if is_init and str(c.get("restartPolicy") or "") == "Always":
            native_sidecars.append(rec)
          for match_vs in re.finditer(r"--virtual[_-]slices[=\s]+(\S+)", c_cmd):
            val = match_vs.group(1)
            if val not in extracted_flags["virtual_slices"]:
              extracted_flags["virtual_slices"].append(val)
          for match_sc in re.finditer(r"--sidecar[_-]name[=\s]+(\S+)", c_cmd):
            val = match_sc.group(1)
            if val not in extracted_flags["sidecar_name"]:
              extracted_flags["sidecar_name"].append(val)
          for match_prom in re.finditer(
              r"--[a-z0-9_-]*(?:prometheus|metrics|monitoring)[a-z0-9_-]*(?:[=\s]+\S+)?",
              c_cmd,
              re.IGNORECASE,
          ):
            val = match_prom.group(0)
            if val not in extracted_flags["prometheus_flags"]:
              extracted_flags["prometheus_flags"].append(val)
          for match_pport in prom_port_re.finditer(c_cmd):
            ps_ports.setdefault(match_pport.group(1), []).append(
                c_name or section
            )
      if ps_host_net or ps_container_count >= 2:
        for port, cnames in ps_ports.items():
          if len(cnames) >= 2:
            shared_prom_collisions.append((port, cnames))

    # Merge into an existing run if same jobset_name within 5 minutes
    merged = False
    for existing in reversed(raw_runs):
      if existing["jobset_name"] == jobset_name:
        try:
          delta = abs(
              (
                  parse_utc(ts) - parse_utc(existing["created_at"])
              ).total_seconds()
          )
        except ValueError:
          delta = 0.0
        if delta <= 300:
          for pool in excluded_pools:
            if pool not in existing["excluded_pools"]:
              existing["excluded_pools"].append(pool)
          existing["excluded_pools_count"] = len(existing["excluded_pools"])
          existing["child_jobs_count"] += 1
          if failure_policy and not existing.get("failure_policy"):
            existing["failure_policy"] = failure_policy
          if (
              backoff_limit is not None
              and existing.get("backoff_limit") is None
          ):
            existing["backoff_limit"] = backoff_limit
          if (
              backoff_limit_per_index is not None
              and existing.get("backoff_limit_per_index") is None
          ):
            existing["backoff_limit_per_index"] = backoff_limit_per_index
          if max_slice_restarts and not existing.get("max_slice_restarts"):
            existing["max_slice_restarts"] = max_slice_restarts
          if host_network:
            existing["host_network"] = True
          if env_map:
            existing.setdefault("env", {}).update(env_map)
          for c_rec in all_containers_summary:
            if c_rec not in existing.get("containers", []):
              existing.setdefault("containers", []).append(c_rec)
          for sc in native_sidecars:
            if sc not in existing.get("native_sidecars", []):
              existing.setdefault("native_sidecars", []).append(sc)
          for fk, fvals in extracted_flags.items():
            for fv in fvals:
              if fv not in existing.setdefault(
                  "extracted_flags", {}
              ).setdefault(fk, []):
                existing["extracted_flags"][fk].append(fv)
          for coll in shared_prom_collisions:
            if coll not in existing.setdefault("_prom_collisions", []):
              existing["_prom_collisions"].append(coll)
          if wl_exit is not None:
            existing["workload_container_exit_code"] = wl_exit
          if infra_fails:
            existing["worker_rm_proxy_failures"] = (
                existing.get("worker_rm_proxy_failures", 0) + infra_fails
            )
          if entry_expired:
            existing["audit_only_logs_expired"] = True
          if res_proj and not existing.get("project_id"):
            existing["project_id"] = res_proj
          merged = True
        break

    if not merged:
      run_doc: dict[str, Any] = {
          "jobset_name": jobset_name,
          "created_at": ts,
          "created_pdt": format_pdt(ts),
          "queue_name": queue_name,
          "node_selector": node_selector,
          "excluded_pools": excluded_pools,
          "excluded_pools_count": len(excluded_pools),
          "partition_state_pin": partition_states or ["HEALTHY", "DEGRADED"],
          "pins_healthy_only": pins_healthy_only,
          "host_network": host_network,
          "image": image,
          "command": command_str,
          "env": env_map,
          "containers": all_containers_summary,
          "native_sidecars": native_sidecars,
          "extracted_flags": extracted_flags,
          "child_jobs_count": 1,
          "_prom_collisions": list(shared_prom_collisions),
      }
      if res_proj:
        run_doc["project_id"] = res_proj
      if wl_exit is not None:
        run_doc["workload_container_exit_code"] = wl_exit
      if infra_fails:
        run_doc["worker_rm_proxy_failures"] = infra_fails
      if entry_expired:
        run_doc["audit_only_logs_expired"] = True
      if failure_policy is not None:
        run_doc["failure_policy"] = failure_policy
      if backoff_limit is not None:
        run_doc["backoff_limit"] = backoff_limit
      if backoff_limit_per_index is not None:
        run_doc["backoff_limit_per_index"] = backoff_limit_per_index
      if max_slice_restarts:
        run_doc["max_slice_restarts"] = max_slice_restarts
      raw_runs.append(run_doc)

  # Disambiguate recreated runs that share a jobset_name
  name_totals: dict[str, int] = {}
  for run in raw_runs:
    name_totals[run["jobset_name"]] = name_totals.get(run["jobset_name"], 0) + 1

  name_seen: dict[str, int] = {}
  for run in raw_runs:
    jname = run["jobset_name"]
    idx = name_seen.get(jname, 0) + 1
    name_seen[jname] = idx
    if name_totals[jname] > 1:
      suffix = (
          "first" if idx == 1 else ("recreated" if idx == 2 else f"run-{idx}")
      )
      run["run_id"] = f"{jname} ({suffix})"
    else:
      run["run_id"] = jname
    run["config_anomalies"] = _detect_run_config_anomalies(
        run,
        workload_prefix=clean_prefix,
        project_id=run.get("project_id") or project_id,
    )
    run.pop("_prom_collisions", None)

  exclusion_counts = {
      run["run_id"]: run["excluded_pools_count"] for run in raw_runs
  }
  config_anomalies_by_run = {
      run["run_id"]: run["config_anomalies"]
      for run in raw_runs
      if run["config_anomalies"]
  }
  audit_only_diagnosis_by_run = {
      run["run_id"]: run["audit_only_diagnosis"]
      for run in raw_runs
      if run.get("audit_only_diagnosis")
  }
  distinct_lists = {tuple(sorted(run["excluded_pools"])) for run in raw_runs}
  drift = len(distinct_lists) > 1

  result_payload: dict[str, Any] = {
      "runs_recovered": len(raw_runs),
      "runs": raw_runs,
      "exclusion_counts_by_run": exclusion_counts,
      "exclusion_list_drift": drift,
      "pins_healthy_only": any(run["pins_healthy_only"] for run in raw_runs),
      "config_anomalies_by_run": config_anomalies_by_run,
  }
  if audit_only_diagnosis_by_run:
    result_payload["audit_only_diagnosis_by_run"] = audit_only_diagnosis_by_run
    result_payload["audit_only_diagnosis"] = next(
        iter(audit_only_diagnosis_by_run.values())
    )
  return result_payload


def group_scheduled_events_by_pool(
    events: list[dict[str, Any]],
    workload_prefix: str,
    cluster_name: str = "",
    suspect_pools: list[str] | None = None,
    runs_spec: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
  """Groups Kubernetes `Scheduled` events by `(run_id, node_pool)`."""
  clean_prefix = _clean_prefix(workload_prefix)
  suspect_set = set(suspect_pools or [])
  pools_by_run: dict[str, dict[str, int]] = {}
  suspect_hits_by_run: dict[str, dict[str, int]] = {}

  sorted_events = sorted(events, key=lambda event: event.get("timestamp", ""))
  for ev in sorted_events:
    payload = ev.get("jsonPayload") or ev
    reason = payload.get("reason", "")
    if reason and reason != "Scheduled":
      continue
    msg = payload.get("message", "")
    obj = payload.get("involvedObject") or {}
    pod_name = obj.get("name", "")
    node_name = payload.get("node", "") or payload.get("reportingInstance", "")
    match = _ASSIGNED_NODE_RE.search(msg)
    if match:
      if not pod_name:
        pod_name = match.group("pod")
      node_name = match.group("node")
    if not pod_name or not pod_name.startswith(clean_prefix):
      continue

    base_jobset = _extract_jobset_name(pod_name, clean_prefix)
    run_id = base_jobset
    ev_ts = ev.get("timestamp", "")

    # Match to disambiguated run_id (e.g. `train-8k-6 (first)` vs recreated).
    if runs_spec and ev_ts:
      candidates = [
          run for run in runs_spec if run.get("jobset_name") == base_jobset
      ]
      if len(candidates) > 1:
        chosen = candidates[0]
        for cand in candidates:
          if cand.get("created_at", "") <= ev_ts:
            chosen = cand
        run_id = chosen["run_id"]
      elif len(candidates) == 1:
        run_id = candidates[0]["run_id"]

    pool = payload.get("nodepool") or extract_nodepool_from_node(
        node_name, cluster_name=cluster_name
    )
    if not pool:
      continue

    run_pools = pools_by_run.setdefault(run_id, {})
    run_pools[pool] = run_pools.get(pool, 0) + 1
    if pool in suspect_set:
      shits = suspect_hits_by_run.setdefault(run_id, {})
      shits[pool] = shits.get(pool, 0) + 1

  return {
      "runs_with_scheduled_pods": len(pools_by_run),
      "pools_by_run": pools_by_run,
      "suspect_pool_hits": suspect_hits_by_run,
  }


def decode_tas_messages(
    entries: list[dict[str, Any]],
    nodes_per_cube: int = NODES_PER_TPU7X_CUBE,
) -> dict[str, Any]:
  """Decodes Kueue TAS pending/QuotaReserved messages into 4x4x4 cube counts."""
  sorted_entries = sorted(entries, key=lambda e: e.get("timestamp", ""))
  history: list[dict[str, Any]] = []
  quota_messages: list[dict[str, Any]] = []
  tas_decoded: list[dict[str, Any]] = []

  for entry in sorted_entries:
    ts = entry.get("timestamp", "")
    payload = entry.get("jsonPayload") or entry
    msg = payload.get("message", "") or entry.get("textPayload", "")
    if not msg:
      continue

    qm = _QUOTA_RE.search(msg)
    if qm:
      rec = {
          "timestamp": ts,
          "type": "INSUFFICIENT_QUOTA",
          "resource": qm.group("resource"),
          "flavor": qm.group("flavor"),
          "needed_amount": int(qm.group("needed_amount")),
          "message": msg,
      }
      if qm.group("pod_set"):
        rec["pod_set"] = qm.group("pod_set")
      if qm.group("needed_unit"):
        rec["needed_unit"] = qm.group("needed_unit")
      quota_messages.append(rec)
      history.append(rec)

    tm = _TAS_RE.search(msg)
    if tm:
      fit_slices = int(tm.group("fit"))
      needed_slices = int(tm.group("needed"))
      total_nodes = int(tm.group("total_nodes"))
      excl_str = tm.group("excluded")

      aff_match = re.search(r"affinity\s+(\d+)", excl_str)
      res_match = re.search(r"resource\s+[^\s,]+\s+(\d+)", excl_str)
      taint_matches = re.findall(r"taint\s+[^\s,]+\s+(\d+)", excl_str)
      if not taint_matches:
        taint_generic = re.search(r"taint\s+(\d+)", excl_str)
        taint_nodes = int(taint_generic.group(1)) if taint_generic else 0
      else:
        taint_nodes = sum(int(x) for x in taint_matches)

      aff_nodes = int(aff_match.group(1)) if aff_match else 0
      res_nodes = int(res_match.group(1)) if res_match else 0

      rec = {
          "timestamp": ts,
          "type": "TAS_TOPOLOGY_UNFIT",
          "topology": tm.group("topology"),
          "fit_slices": fit_slices,
          "needed_slices": needed_slices,
          "shortfall_cubes": needed_slices - fit_slices,
          "total_nodes": total_nodes,
          "excluded_affinity_nodes": aff_nodes,
          "excluded_affinity_cubes": aff_nodes // nodes_per_cube,
          "excluded_resource_nodes": res_nodes,
          "excluded_resource_cubes": res_nodes // nodes_per_cube,
          "excluded_taint_nodes": taint_nodes,
          "excluded_taint_full_cubes": taint_nodes // nodes_per_cube,
          "message": msg,
      }
      tas_decoded.append(rec)
      history.append(rec)

  latest_tas = tas_decoded[-1] if tas_decoded else {}
  two_pass_masking = bool(quota_messages and tas_decoded)

  return {
      "fit_slices": latest_tas.get("fit_slices", 0),
      "needed_slices": latest_tas.get("needed_slices", 0),
      "shortfall_cubes": latest_tas.get("shortfall_cubes", 0),
      "total_nodes": latest_tas.get("total_nodes", 0),
      "excluded_affinity_nodes": latest_tas.get("excluded_affinity_nodes", 0),
      "excluded_affinity_cubes": latest_tas.get("excluded_affinity_cubes", 0),
      "excluded_resource_nodes": latest_tas.get("excluded_resource_nodes", 0),
      "excluded_resource_cubes": latest_tas.get("excluded_resource_cubes", 0),
      "excluded_taint_nodes": latest_tas.get("excluded_taint_nodes", 0),
      "two_pass_quota_masking": two_pass_masking,
      "quota_messages_count": len(quota_messages),
      "tas_messages_count": len(tas_decoded),
      "history": history,
  }


def compute_cube_ledger(
    nodes_data: list[dict[str, Any]],
    excluded_pools: list[str],
    needed_cubes: int,
    pins_healthy_only: bool = False,
    known_bad_pools: list[str] | None = None,
    held_cubes_records: list[dict[str, Any]] | None = None,
    nodes_per_cube: int = NODES_PER_TPU7X_CUBE,
) -> dict[str, Any]:
  """Computes the per-run TPU7x cube ledger and known-bad cube visibility."""
  pools: dict[str, dict[str, Any]] = {}
  for node in nodes_data:
    meta = node.get("metadata") or {}
    labels = meta.get("labels") or {}
    spec = node.get("spec") or {}
    status = node.get("status") or {}

    pool_name = (
        labels.get("cloud.google.com/gke-nodepool")
        or node.get("nodepool")
        or ""
    )
    if not pool_name:
      continue

    part_state = (
        labels.get("cloud.google.com/gke-tpu-partition-4x4x4-state")
        or node.get("partition_state")
        or "HEALTHY"
    )
    taints = list(spec.get("taints") or node.get("taints") or [])
    unschedulable = bool(
        spec.get("unschedulable") or node.get("unschedulable", False)
    )
    ready = True
    for cond in status.get("conditions") or []:
      if cond.get("type") == "Ready":
        ready = cond.get("status") == "True"

    weight = int(node.get("node_count", 1))
    info = pools.setdefault(
        pool_name,
        {
            "pool": pool_name,
            "node_count": 0,
            "ready_nodes": 0,
            "partition_state": part_state,
            "tainted": False,
            "taints": [],
            "unschedulable": False,
        },
    )
    info["node_count"] += weight
    if ready:
      info["ready_nodes"] += weight
    if part_state in ("UNHEALTHY", "DEGRADED"):
      info["partition_state"] = part_state
    if taints:
      info["tainted"] = True
      info["taints"].extend(taints)
    if unschedulable:
      info["unschedulable"] = True

  healthy_pools: list[str] = []
  degraded_pools: list[str] = []
  broken_pools: list[str] = []

  for pname, pinfo in sorted(pools.items()):
    is_full = pinfo["ready_nodes"] >= nodes_per_cube
    state = pinfo["partition_state"]
    if (
        not is_full
        or state == "UNHEALTHY"
        or pinfo["tainted"]
        or pinfo["unschedulable"]
    ):
      broken_pools.append(pname)
    elif state == "DEGRADED":
      degraded_pools.append(pname)
    else:
      healthy_pools.append(pname)

  usable_set = set(healthy_pools) | set(degraded_pools)
  usable_cubes = len(usable_set)
  degraded_subtracted = len(degraded_pools) if pins_healthy_only else 0

  allowed_usable = set(healthy_pools) if pins_healthy_only else usable_set
  self_excluded_usable = [
      pool for pool in excluded_pools if pool in allowed_usable
  ]

  holders = list(held_cubes_records or [])
  if not holders:
    seen_holder_pools: set[str] = set()
    for node in nodes_data:
      hb = node.get("held_by")
      if isinstance(hb, dict):
        meta = node.get("metadata") or {}
        labels = meta.get("labels") or {}
        pname = (
            labels.get("cloud.google.com/gke-nodepool")
            or node.get("nodepool")
            or ""
        )
        if pname and pname not in seen_holder_pools:
          seen_holder_pools.add(pname)
          holders.append({"pool": pname, **hb})
  held_pools = [
      holder["pool"]
      for holder in holders
      if holder.get("pool") in allowed_usable
      and holder.get("pool") not in self_excluded_usable
  ]

  free_cubes = (
      usable_cubes
      - degraded_subtracted
      - len(self_excluded_usable)
      - len(held_pools)
  )
  fits = free_cubes >= needed_cubes

  # Check known-bad cube scheduler visibility
  known_bad = list(known_bad_pools or [])
  visibility: dict[str, dict[str, Any]] = {}
  invisible_known_bad: list[str] = []
  for kb_pool in known_bad:
    pinfo = pools.get(kb_pool, {})
    scheduler_visible = bool(pinfo.get("tainted") or pinfo.get("unschedulable"))
    visibility[kb_pool] = {
        "pool": kb_pool,
        "partition_state": pinfo.get("partition_state", "UNKNOWN"),
        "tainted": bool(pinfo.get("tainted")),
        "unschedulable": bool(pinfo.get("unschedulable")),
        "scheduler_visible": scheduler_visible,
        "only_avoided_by_user_notin": (
            not scheduler_visible and kb_pool in excluded_pools
        ),
    }
    if not scheduler_visible:
      invisible_known_bad.append(kb_pool)

  # "Would the remediation help?" math check
  only_known_bad_excluded = [
      pool for pool in known_bad if pool in allowed_usable
  ]
  free_if_only_known_bad_excluded = (
      usable_cubes
      - degraded_subtracted
      - len(only_known_bad_excluded)
      - len(held_pools)
  )
  free_if_holders_reclaimed = free_cubes + len(held_pools)

  holder_desc = (
      f"{len(held_pools)} held ({', '.join(held_pools)})"
      if held_pools
      else "0 held"
  )
  if self_excluded_usable:
    excl_desc = (
        f"{len(self_excluded_usable)} self-excluded"
        f" ({', '.join(self_excluded_usable)})"
    )
  else:
    excl_desc = "0 self-excluded"
  deg_desc = (
      f" - {degraded_subtracted} DEGRADED (job pins HEALTHY)"
      if degraded_subtracted
      else ""
  )
  cmp_sym = ">=" if fits else "<"
  formula = (
      f"{usable_cubes} usable ({len(healthy_pools)} HEALTHY + "
      f"{len(degraded_pools)} DEGRADED){deg_desc} - {excl_desc} - "
      f"{holder_desc} = {free_cubes} free {cmp_sym} {needed_cubes} needed"
  )

  recommendations: list[dict[str, Any]] = []
  if invisible_known_bad:
    recommendations.append({
        "action": "taint-node",
        "requires_approval": True,
        "approval_note": "Ask the user before running any taint or cordon.",
        "target_pools": invisible_known_bad,
        "reason": (
            "Known-bad pools report HEALTHY in GKE and have no cluster taint, "
            "so Kueue quota math still counts them while per-user NotIn lists "
            "hide the exclusion and drift between runs."
        ),
    })

  return {
      "total_cubes": len(pools),
      "broken_or_unhealthy_cubes": len(broken_pools),
      "broken_pools": broken_pools,
      "usable_cubes": usable_cubes,
      "healthy_cubes": len(healthy_pools),
      "degraded_cubes": len(degraded_pools),
      "degraded_pools": degraded_pools,
      "pins_healthy_only": pins_healthy_only,
      "degraded_subtracted": degraded_subtracted,
      "self_excluded_pools": self_excluded_usable,
      "self_excluded_cubes": len(self_excluded_usable),
      "held_by_other_queues": holders,
      "held_by_other_queues_cubes": len(held_pools),
      "free_cubes_for_run": free_cubes,
      "needed_cubes": needed_cubes,
      "fits": fits,
      "shortfall_cubes": max(0, needed_cubes - free_cubes),
      "formula": formula,
      "known_bad_cube_visibility": visibility,
      "invisible_known_bad_pools": invisible_known_bad,
      "remediation_math_check": {
          "free_if_holders_reclaimed": free_if_holders_reclaimed,
          "fits_if_holders_reclaimed": (
              free_if_holders_reclaimed >= needed_cubes
          ),
          "free_if_only_known_bad_excluded": free_if_only_known_bad_excluded,
          "fits_if_only_known_bad_excluded": (
              free_if_only_known_bad_excluded >= needed_cubes
          ),
      },
      "recommendations": recommendations,
  }


def evaluate_failure_observability(
    spec_data: dict[str, Any],
    log_lines: list[str] | None = None,
    known_bug_signature: str = "",
) -> dict[str, Any]:
  """Evaluates framework, effective TPU log levels, and coordinator branch."""
  image = str(spec_data.get("image", ""))
  command = str(spec_data.get("command", ""))
  env = dict(spec_data.get("env") or {})

  combined_spec = f"{image} {command} {json.dumps(env)}".lower()
  if "pathways" in combined_spec or "ifrt_proxy" in combined_spec:
    framework = "pathways"
    coordinator_pod_pattern = "pathways-rm / completion-index=0"
  elif (
      "torch" in combined_spec
      or "torchtitan" in combined_spec
      or "pjrt_device" in combined_spec
  ):
    framework = "pytorch_xla"
    coordinator_pod_pattern = (
        "<jobset>-<replicated-job>-0-0 (slice 0, worker 0)"
    )
  else:
    framework = "jax"
    coordinator_pod_pattern = (
        "<jobset>-<replicated-job>-0-0 (slice 0, worker 0)"
    )

  # Check env and command exports for TPU_STDERR_LOG_LEVEL and TPU_MIN_LOG_LEVEL
  stderr_raw = env.get("TPU_STDERR_LOG_LEVEL")
  if stderr_raw is None:
    m_stderr = re.search(r"TPU_STDERR_LOG_LEVEL\s*=\s*(\d+)", command)
    if m_stderr:
      stderr_raw = m_stderr.group(1)

  min_raw = env.get("TPU_MIN_LOG_LEVEL")
  if min_raw is None:
    m_min = re.search(r"TPU_MIN_LOG_LEVEL\s*=\s*(\d+)", command)
    if m_min:
      min_raw = m_min.group(1)

  effective_stderr = (
      int(stderr_raw) if stderr_raw is not None else DEFAULT_STDERR_LOG_LEVEL
  )
  effective_min = int(min_raw) if min_raw is not None else DEFAULT_MIN_LOG_LEVEL
  digest_visible = effective_stderr <= 2

  lines = list(log_lines or [])
  joined_logs = "\n".join(lines)
  if (
      "Megascale detects a hang" in joined_logs
      or "HANG_DETECTED" in joined_logs
  ):
    coordinator_branch = "HANG_DETECTED"
  elif (
      "Aborting the coordinator as an unrecoverable error is reported from one"
      " or more workers"
      in joined_logs
  ):
    coordinator_branch = "UNRECOVERABLE_WORKER_ERROR"
  else:
    coordinator_branch = "NONE_FOUND"

  worker_stack_signatures: list[str] = []
  for sig in (
      "SendRpcContext::CompleteRpc",
      "DebugManager::ErrorDetected",
      "TpuChipCommonImpl::GetCore",
      "raw_hash_map::at",
  ):
    if sig in joined_logs:
      worker_stack_signatures.append(sig)

  sig_hits = 0
  if known_bug_signature:
    sig_hits = sum(1 for ln in lines if known_bug_signature in ln)
    attribution_strength = (
        "DIRECT_LOG_MATCH" if sig_hits > 0 else "CIRCUMSTANTIAL"
    )
  else:
    attribution_strength = "NOT_CHECKED"

  observability_gap = ""
  if not digest_visible:
    observability_gap = (
        f"TPU_STDERR_LOG_LEVEL is {effective_stderr} (default 3=FATAL from "
        "tensorflow/compiler/xla/runtime/common_lib.cc). Megascale's "
        "'Megascale detects a hang' and 'Full error digest' lines are emitted "
        "with LOG(ERROR) (severity 2) in megascale_error_aggregator.cc before "
        "LOG(FATAL) in error_reporter.cc, so they are invisible in Cloud "
        "Logging while local /tmp/tpu_logs files are lost when pods terminate."
    )

  return {
      "framework": framework,
      "coordinator_pod_pattern": coordinator_pod_pattern,
      "tpu_stderr_log_level_configured": stderr_raw is not None,
      "effective_tpu_stderr_log_level": effective_stderr,
      "effective_tpu_min_log_level": effective_min,
      "megascale_digest_visible": digest_visible,
      "observability_gap": observability_gap,
      "coordinator_branch": coordinator_branch,
      "worker_stack_signatures": worker_stack_signatures,
      "known_bug_signature": known_bug_signature,
      "known_bug_signature_hits": sig_hits,
      "known_bug_attribution_strength": attribution_strength,
      "recommended_flags": {
          "TPU_STDERR_LOG_LEVEL": "2",
          "TPU_MIN_LOG_LEVEL": "0",
      },
  }


def analyze_controller_logs(
    entries: list[dict[str, Any]],
    workload_prefix: str,
) -> dict[str, Any]:
  """Analyzes jobset-system, lws-system, and kueue-system controller logs."""
  clean_prefix = _clean_prefix(workload_prefix)
  name_length_errors: list[str] = []
  webhook_errors: list[str] = []
  sample_messages: list[str] = []

  for entry in entries:
    msg = (
        entry.get("textPayload")
        or (entry.get("jsonPayload") or {}).get("message", "")
        or ""
    )
    if not msg or (clean_prefix and clean_prefix not in msg):
      continue
    if len(sample_messages) < 5 and msg not in sample_messages:
      sample_messages.append(msg[:300])
    lower_msg = msg.lower()
    if (
        "no more than 63 characters" in lower_msg
        or "must be no more than" in lower_msg
        or "dns-1035" in lower_msg
        or "dns-1123" in lower_msg
        or "name is too long" in lower_msg
    ):
      name_length_errors.append(msg[:300])
    elif (
        "webhook" in lower_msg
        or "forbidden" in lower_msg
        or "invalid value" in lower_msg
    ):
      webhook_errors.append(msg[:300])

  return {
      "controller_logs_examined": len(entries),
      "forever_suspended_name_too_long": bool(name_length_errors),
      "name_length_errors_count": len(name_length_errors),
      "webhook_errors_count": len(webhook_errors),
      "sample_controller_messages": sample_messages,
  }


def discover_neighbor_workloads(
    entries: list[dict[str, Any]],
    workload_prefix: str,
    namespace: str = "default",
) -> dict[str, Any]:
  """Identifies co-tenant pods and containers sharing the workload's nodes."""
  clean_prefix = _clean_prefix(workload_prefix)
  own_containers: dict[str, int] = {}
  neighbor_containers: dict[str, int] = {}
  neighbor_workloads: set[str] = set()

  for entry in entries:
    res_labels = (entry.get("resource") or {}).get("labels") or {}
    labels = entry.get("labels") or {}
    ns = res_labels.get("namespace_name", "") or "default"
    pod = res_labels.get("pod_name", "")
    container = res_labels.get("container_name", "")
    if not pod:
      continue
    key = f"{ns}/{pod}/{container}"
    is_own = (
        ns == namespace and bool(clean_prefix) and pod.startswith(clean_prefix)
    )
    if is_own:
      own_containers[key] = own_containers.get(key, 0) + 1
    else:
      neighbor_containers[key] = neighbor_containers.get(key, 0) + 1
      owner = (
          labels.get("k8s-pod/jobset_sigs_k8s_io/jobset-name")
          or labels.get("k8s-pod/leaderworkerset_sigs_k8s_io/name")
          or labels.get("k8s-pod/leaderworkerset_sigs_k8s_io/lws-name")
          or labels.get("k8s-pod/batch_kubernetes_io/job-name")
          or f"{ns}/{pod}"
      )
      neighbor_workloads.add(owner)

  return {
      "own_pod_containers_count": len(own_containers),
      "neighbor_pod_containers_count": len(neighbor_containers),
      "neighbor_workloads": sorted(neighbor_workloads),
      "own_pod_containers": own_containers,
      "neighbor_pod_containers": neighbor_containers,
  }


def classify_runs_and_timeline(
    workload_prefix: str,
    audit_entries: list[dict[str, Any]],
    event_entries: list[dict[str, Any]],
    suspect_pools: list[str] | None = None,
    controller_entries: list[dict[str, Any]] | None = None,
    neighbor_entries: list[dict[str, Any]] | None = None,
    namespace: str = "default",
) -> dict[str, Any]:
  """Combines audit specs, Scheduled events, and TAS/JobSet events per run."""
  clean_prefix = _clean_prefix(workload_prefix)
  recovered = recover_specs_from_audit_entries(audit_entries, clean_prefix)
  runs = recovered["runs"]
  sched = group_scheduled_events_by_pool(
      event_entries,
      clean_prefix,
      suspect_pools=suspect_pools,
      runs_spec=runs,
  )
  tas = decode_tas_messages(event_entries)

  # Map failure/pending events to runs
  sorted_events = sorted(event_entries, key=lambda e: e.get("timestamp", ""))
  run_records: list[dict[str, Any]] = []
  started_count = 0
  unscheduled_count = 0
  startup_failed_count = 0
  admitted_not_placed_count = 0

  for run in runs:
    rid = run["run_id"]
    jname = run["jobset_name"]
    pools_map = sched["pools_by_run"].get(rid, {})
    suspect_map = sched["suspect_pool_hits"].get(rid, {})
    placed_pods = sum(pools_map.values())

    tas_reason = ""
    startup_failure_reasons: list[str] = []
    admitted_evidence = False
    crashed_after_placement = False

    for ev in sorted_events:
      payload = ev.get("jsonPayload") or ev
      reason = str(payload.get("reason") or "")
      msg = str(payload.get("message") or "")
      obj = payload.get("involvedObject") or {}
      obj_name = str(obj.get("name") or "")
      if jname in obj_name or jname in msg:
        if "allows to fit only" in msg:
          tas_reason = msg
        if "Aborting the coordinator" in msg or "BackoffLimitExceeded" in msg:
          crashed_after_placement = True
        if reason in (
            "ErrImagePull",
            "ImagePullBackOff",
            "FailedMount",
            "BackOff",
        ) or (
            reason == "Failed"
            and (
                "pull" in msg.lower()
                or "image" in msg.lower()
                or "init:" in msg.lower()
                or "mount" in msg.lower()
            )
        ):
          admitted_evidence = True
          entry_txt = f"[{reason}] {msg[:200]}"
          if entry_txt not in startup_failure_reasons:
            startup_failure_reasons.append(entry_txt)
        elif reason in (
            "Pulled",
            "Pulling",
            "Created",
            "Started",
            "SuccessfulCreate",
            "Admitted",
        ) or (
            reason == "QuotaReserved"
            and "quota reserved" in msg.lower()
            and "couldn't" not in msg.lower()
        ):
          admitted_evidence = True

    if placed_pods > 0 or crashed_after_placement:
      started_count += 1
      outcome = "PLACED_THEN_CRASHED"
    elif startup_failure_reasons:
      startup_failed_count += 1
      outcome = "ADMITTED_STARTUP_FAILED"
    elif admitted_evidence:
      admitted_not_placed_count += 1
      outcome = "ADMITTED_NOT_PLACED"
    else:
      unscheduled_count += 1
      outcome = "NEVER_ADMITTED"

    rec_item: dict[str, Any] = {
        **run,
        "placed_pods": placed_pods,
        "placed_pools": pools_map,
        "suspect_pool_pods": suspect_map,
        "outcome": outcome,
        "tas_message": tas_reason,
    }
    if startup_failure_reasons:
      rec_item["startup_failure_reasons"] = startup_failure_reasons
    run_records.append(rec_item)

  admitted_runs_total = (
      started_count + startup_failed_count + admitted_not_placed_count
  )
  if not run_records:
    overall_state = "WORKLOAD_NOT_FOUND"
  elif (
      started_count > 0
      or startup_failed_count > 0
      or admitted_not_placed_count > 0
  ) and unscheduled_count > 0:
    overall_state = "MIXED_UNSCHEDULED_AND_CRASHED"
  elif startup_failed_count > 0 and started_count == 0:
    overall_state = "ADMITTED_STARTUP_FAILED"
  elif admitted_not_placed_count > 0 and started_count == 0:
    overall_state = "ADMITTED_NOT_PLACED"
  elif started_count > 0:
    overall_state = "PLACED_THEN_CRASHED"
  else:
    overall_state = "NEVER_ADMITTED"

  result: dict[str, Any] = {
      "workload_state": overall_state,
      "total_runs": len(run_records),
      "runs_classified": len(run_records),
      "started_runs": started_count,
      "admitted_runs": admitted_runs_total,
      "admitted_not_placed_runs": admitted_not_placed_count,
      "startup_failed_runs": startup_failed_count,
      "unscheduled_runs": unscheduled_count,
      "pending_runs": unscheduled_count,
      "run_names": [run["run_id"] for run in run_records],
      "runs": run_records,
      "tas_summary": {k: v for k, v in tas.items() if k != "history"},
  }
  if controller_entries is not None:
    ctrl_summary = analyze_controller_logs(controller_entries, clean_prefix)
    result["controller_summary"] = ctrl_summary
    if (
        overall_state in ("WORKLOAD_NOT_FOUND", "NEVER_ADMITTED")
        and ctrl_summary["forever_suspended_name_too_long"]
    ):
      result["workload_state"] = "NEVER_ADMITTED"
  if neighbor_entries is not None:
    result["neighbors_summary"] = discover_neighbor_workloads(
        neighbor_entries, clean_prefix, namespace=namespace
    )
  return result


def _load_or_query_audit(args: argparse.Namespace) -> list[dict[str, Any]]:
  """Loads audit entries from `--audit-file` or queries Cloud Audit Logs."""
  arg_dict = vars(args)
  audit_file = arg_dict.get("audit_file", "")
  if audit_file and os.path.exists(audit_file):
    return _load_json_file(audit_file)
  time_clauses = []
  if arg_dict.get("start", ""):
    time_clauses.append(f'timestamp>="{args.start}"')
  if arg_dict.get("end", ""):
    time_clauses.append(f'timestamp<="{args.end}"')
  ns_clause = (
      f' AND protoPayload.resourceName:"namespaces/{args.namespace}/"'
      if arg_dict.get("namespace", "")
      else ""
  )
  t_str = (" AND " + " AND ".join(time_clauses)) if time_clauses else ""
  clean_prefix = _clean_prefix(args.workload_prefix)
  q = (
      'logName:"cloudaudit.googleapis.com%2Factivity" AND '
      '(protoPayload.methodName="io.k8s.batch.v1.jobs.create" OR '
      'protoPayload.methodName:"jobsets.create" OR '
      'protoPayload.methodName:"pathwaysjobs.create") AND '
      f'protoPayload.resourceName:"{clean_prefix}"'
      f"{ns_clause}{t_str}"
  )
  return _fetch_logging_json(args.project_id, q, limit=500, order="asc")


def _load_or_query_events(args: argparse.Namespace) -> list[dict[str, Any]]:
  """Loads Kubernetes event entries from `--events-file` or Cloud Logging."""
  arg_dict = vars(args)
  events_file = arg_dict.get("events_file", "")
  if events_file and os.path.exists(events_file):
    return _load_json_file(events_file)
  time_clauses = []
  if arg_dict.get("start", ""):
    time_clauses.append(f'timestamp>="{args.start}"')
  if arg_dict.get("end", ""):
    time_clauses.append(f'timestamp<="{args.end}"')
  ns_clause = (
      f' AND jsonPayload.involvedObject.namespace="{args.namespace}"'
      if arg_dict.get("namespace", "")
      else ""
  )
  t_str = (" AND " + " AND ".join(time_clauses)) if time_clauses else ""
  clean_prefix = _clean_prefix(args.workload_prefix)
  q = (
      'resource.type="k8s_cluster" AND '
      f'jsonPayload.involvedObject.name:"{clean_prefix}"'
      f"{ns_clause}{t_str}"
  )
  return _fetch_logging_json(args.project_id, q, limit=2000, order="asc")


def _load_or_query_controller_logs(
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
  """Queries jobset-system, lws-system, and kueue-system controller logs."""
  clean_prefix = _clean_prefix(args.workload_prefix)
  time_clauses = []
  if vars(args).get("start", ""):
    time_clauses.append(f'timestamp>="{args.start}"')
  if vars(args).get("end", ""):
    time_clauses.append(f'timestamp<="{args.end}"')
  cluster_clause = (
      f' AND resource.labels.cluster_name="{args.cluster_name}"'
      if vars(args).get("cluster_name", "")
      else ""
  )
  t_str = (" AND " + " AND ".join(time_clauses)) if time_clauses else ""
  q = (
      'resource.type="k8s_container"'
      f"{cluster_clause} AND "
      "resource.labels.namespace_name=("
      '"jobset-system" OR "lws-system" OR "kueue-system") AND '
      f'(textPayload:"{clean_prefix}" OR jsonPayload.message:"{clean_prefix}")'
      f"{t_str}"
  )
  return _fetch_logging_json(args.project_id, q, limit=500, order="asc")


def _add_common_args(sub: argparse.ArgumentParser) -> None:
  """Adds common CLI flags to a subcommand parser."""
  sub.add_argument("--workload_prefix", required=True)
  sub.add_argument("--project_id", required=True)
  sub.add_argument("--cluster_name", default="")
  sub.add_argument("--namespace", default="default")
  sub.add_argument("--start", default="")
  sub.add_argument("--end", default="")
  sub.add_argument("--audit_file", default="")
  sub.add_argument("--events_file", default="")
  sub.add_argument("--output_file", default="")
  sub.add_argument("--max_concurrent_workers", type=int, default=8)


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Read-only multi-run forensics tool for GKE TPU workloads."
  )
  subparsers = parser.add_subparsers(dest="subcommand", required=True)

  # 0. classify-workload-state
  p_cls = subparsers.add_parser("classify-workload-state")
  _add_common_args(p_cls)
  p_cls.add_argument(
      "--include_controller_logs",
      default="false",
      help=(
          "If true, concurrently query jobset-system/lws-system/kueue-system "
          "controller logs."
      ),
  )

  # 1. list-jobset-runs
  p_list = subparsers.add_parser("list-jobset-runs")
  _add_common_args(p_list)

  # 2. recover-jobset-spec
  p_spec = subparsers.add_parser("recover-jobset-spec")
  _add_common_args(p_spec)

  # 3. scheduled-events-by-pool
  p_sched = subparsers.add_parser("scheduled-events-by-pool")
  _add_common_args(p_sched)
  p_sched.add_argument(
      "--suspect_pools",
      default="",
      help="Comma-separated list of suspect node pools (e.g. np-a,np-b).",
  )

  # 4. decode-tas-message
  p_tas = subparsers.add_parser("decode-tas-message")
  _add_common_args(p_tas)
  p_tas.add_argument("--nodes_per_cube", type=int, default=NODES_PER_TPU7X_CUBE)

  # 5 & 6. cube-ledger
  p_ledger = subparsers.add_parser("cube-ledger")
  _add_common_args(p_ledger)
  p_ledger.add_argument("--nodes_file", default="")
  p_ledger.add_argument("--holders_file", default="")
  p_ledger.add_argument(
      "--excluded_pools",
      default="",
      help="Comma-separated pools excluded by the run.",
  )
  p_ledger.add_argument(
      "--known_bad_pools",
      default="",
      help="Comma-separated known-bad pools (e.g. np-a,np-b).",
  )
  p_ledger.add_argument("--needed_cubes", type=int, default=128)
  p_ledger.add_argument(
      "--pins_healthy_only",
      default="false",
      help="Whether the run pins 4x4x4-state=HEALTHY only (true/false).",
  )

  # 8 & 10. check-failure-observability
  p_obs = subparsers.add_parser("check-failure-observability")
  _add_common_args(p_obs)
  p_obs.add_argument("--logs_file", default="")
  p_obs.add_argument("--known_bug_signature", default="")

  args = parser.parse_args()
  workers = max(1, int(args.max_concurrent_workers or 8))

  try:
    _dispatch(args, workers)
  except log_query.LoggingQueryError as exc:
    log_query.fail(exc, context=f"workload_run_forensics {args.subcommand}")


def _dispatch(args: argparse.Namespace, workers: int) -> None:
  """Executes the chosen forensics subcommand."""
  if args.subcommand in ("classify-workload-state", "list-jobset-runs"):
    include_ctrl = str(
        vars(args).get("include_controller_logs", "false")
    ).lower() in ("true", "1", "yes")
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(3, workers)
    ) as pool:
      f_aud = pool.submit(_load_or_query_audit, args)
      f_ev = pool.submit(_load_or_query_events, args)
      f_ctrl = (
          pool.submit(_load_or_query_controller_logs, args)
          if include_ctrl
          else None
      )
      audit_entries = f_aud.result()
      event_entries = f_ev.result()
      ctrl_entries: list[dict[str, Any]] | None = (
          f_ctrl.result() if f_ctrl is not None else None
      )
    res = classify_runs_and_timeline(
        args.workload_prefix,
        audit_entries,
        event_entries,
        controller_entries=ctrl_entries,
        namespace=args.namespace,
    )
    if args.subcommand == "classify-workload-state":
      fields = [
          "workload_state",
          "runs_classified",
          "admitted_runs",
          "pending_runs",
          "output_file",
      ]
      out = args.output_file or "scratch/workload_state.json"
    else:
      fields = [
          "total_runs",
          "started_runs",
          "unscheduled_runs",
          "run_names",
          "output_file",
      ]
      out = args.output_file or "scratch/jobset_runs.json"
    _write_output_and_summary(res, fields, out)

  elif args.subcommand == "recover-jobset-spec":
    audit_entries = _load_or_query_audit(args)
    res = recover_specs_from_audit_entries(
        audit_entries,
        args.workload_prefix,
        project_id=args.project_id,
    )
    fields = [
        "runs_recovered",
        "exclusion_counts_by_run",
        "exclusion_list_drift",
        "pins_healthy_only",
        "config_anomalies_by_run",
        "output_file",
    ]
    if "audit_only_diagnosis" in res:
      fields.insert(5, "audit_only_diagnosis")
    out = args.output_file or "scratch/recovered_jobset_specs.json"
    _write_output_and_summary(res, fields, out)

  elif args.subcommand == "scheduled-events-by-pool":
    has_audit_file = bool(vars(args).get("audit_file", ""))
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(2, workers)
    ) as pool:
      f_aud = (
          pool.submit(_load_or_query_audit, args) if has_audit_file else None
      )
      f_ev = pool.submit(_load_or_query_events, args)
      audit_entries = f_aud.result() if f_aud is not None else []
      event_entries = f_ev.result()
    runs_spec = None
    if audit_entries:
      runs_spec = recover_specs_from_audit_entries(
          audit_entries, _clean_prefix(args.workload_prefix)
      )["runs"]
    suspect = [
        pool.strip() for pool in args.suspect_pools.split(",") if pool.strip()
    ]
    res = group_scheduled_events_by_pool(
        event_entries,
        _clean_prefix(args.workload_prefix),
        cluster_name=args.cluster_name,
        suspect_pools=suspect,
        runs_spec=runs_spec,
    )
    fields = [
        "runs_with_scheduled_pods",
        "pools_by_run",
        "suspect_pool_hits",
        "output_file",
    ]
    out = args.output_file or "scratch/scheduled_events_by_pool.json"
    _write_output_and_summary(res, fields, out)

  elif args.subcommand == "decode-tas-message":
    event_entries = _load_or_query_events(args)
    res = decode_tas_messages(event_entries, nodes_per_cube=args.nodes_per_cube)
    fields = [
        "fit_slices",
        "needed_slices",
        "excluded_affinity_cubes",
        "excluded_resource_cubes",
        "excluded_taint_nodes",
        "two_pass_quota_masking",
        "output_file",
    ]
    out = args.output_file or "scratch/tas_decoded.json"
    _write_output_and_summary(res, fields, out)

  elif args.subcommand == "cube-ledger":
    raw_nodes: Any = {}
    if args.nodes_file and os.path.exists(args.nodes_file):
      raw_nodes = _load_json_file(args.nodes_file)
      nodes_list = (
          raw_nodes.get("items", [])
          if isinstance(raw_nodes, dict)
          else raw_nodes
      )
    else:
      kubectl_out = _run_readonly_cmd(["kubectl", "get", "nodes", "-o", "json"])
      raw_nodes = json.loads(kubectl_out) if kubectl_out.strip() else {}
      nodes_list = (
          raw_nodes.get("items", [])
          if isinstance(raw_nodes, dict)
          else raw_nodes
      )

    holders_list: list[dict[str, Any]] = []
    if args.holders_file and os.path.exists(args.holders_file):
      holders_list = _load_json_file(args.holders_file)
    elif isinstance(raw_nodes, dict) and isinstance(
        raw_nodes.get("holders"), list
    ):
      holders_list = raw_nodes["holders"]

    excl = [
        pool.strip() for pool in args.excluded_pools.split(",") if pool.strip()
    ]
    kbad = [
        pool.strip() for pool in args.known_bad_pools.split(",") if pool.strip()
    ]
    if not excl or not kbad:
      rec_runs: list[dict[str, Any]] = []
      try:
        audit_entries = _load_or_query_audit(args)
        rec = recover_specs_from_audit_entries(
            audit_entries, _clean_prefix(args.workload_prefix)
        )
        rec_runs = rec.get("runs", [])
      except (
          OSError,
          RuntimeError,
          ValueError,
          KeyError,
          log_query.LoggingQueryError,
      ):
        rec_runs = []
      if rec_runs:
        excl_lists: list[list[str]] = [
            list(run.get("excluded_pools", [])) for run in rec_runs
        ]
        max_excl: list[str] = max(excl_lists, key=len)
        min_excl: list[str] = min(excl_lists, key=len)
        if not excl and max_excl:
          excl = list(max_excl)
        if not kbad and len(max_excl) > len(min_excl):
          min_set = set(min_excl)
          kbad = [pool for pool in max_excl if pool not in min_set]
    pins_healthy = str(args.pins_healthy_only).lower() in ("true", "1", "yes")

    res = compute_cube_ledger(
        nodes_data=nodes_list,
        excluded_pools=excl,
        needed_cubes=args.needed_cubes,
        pins_healthy_only=pins_healthy,
        known_bad_pools=kbad,
        held_cubes_records=holders_list,
    )
    fields = [
        "usable_cubes",
        "self_excluded_cubes",
        "held_by_other_queues_cubes",
        "free_cubes_for_run",
        "needed_cubes",
        "formula",
        "invisible_known_bad_pools",
        "output_file",
    ]
    out = args.output_file or "scratch/cube_ledger.json"
    _write_output_and_summary(res, fields, out)

  elif args.subcommand == "check-failure-observability":
    has_logs_file = bool(args.logs_file and os.path.exists(args.logs_file))
    if has_logs_file:
      audit_entries = _load_or_query_audit(args)
      with open(args.logs_file, "r", encoding="utf-8") as fh:
        log_lines = fh.read().splitlines()
    else:
      clauses = ['resource.type="k8s_container"']
      if vars(args).get("cluster_name", ""):
        clauses.append(f'resource.labels.cluster_name="{args.cluster_name}"')
      if vars(args).get("namespace", ""):
        clauses.append(f'resource.labels.namespace_name="{args.namespace}"')
      clean_prefix = _clean_prefix(args.workload_prefix)
      clauses.append(f'resource.labels.pod_name:"{clean_prefix}"')
      if vars(args).get("start", ""):
        clauses.append(f'timestamp>="{args.start}"')
      if vars(args).get("end", ""):
        clauses.append(f'timestamp<="{args.end}"')
      log_filter = " AND ".join(clauses)

      def _query_logs() -> list[str]:
        try:
          entries = _fetch_logging_json(
              args.project_id,
              log_filter,
              limit=200,
              order="desc",
          )
        except (RuntimeError, log_query.LoggingQueryError):
          return []
        lines_out: list[str] = []
        for entry in entries:
          txt = entry.get("textPayload") or json.dumps(
              entry.get("jsonPayload") or {}
          )
          if txt:
            lines_out.append(txt)
        return lines_out

      with concurrent.futures.ThreadPoolExecutor(
          max_workers=min(2, workers)
      ) as pool:
        f_aud = pool.submit(_load_or_query_audit, args)
        f_logs = pool.submit(_query_logs)
        audit_entries = f_aud.result()
        log_lines = f_logs.result()

    recovered = recover_specs_from_audit_entries(
        audit_entries, args.workload_prefix
    )
    spec_data = recovered["runs"][-1] if recovered["runs"] else {}

    res = evaluate_failure_observability(
        spec_data=spec_data,
        log_lines=log_lines,
        known_bug_signature=args.known_bug_signature,
    )
    fields = [
        "framework",
        "effective_tpu_stderr_log_level",
        "megascale_digest_visible",
        "coordinator_branch",
        "known_bug_attribution_strength",
        "recommended_flags",
        "output_file",
    ]
    out = args.output_file or "scratch/failure_observability.json"
    _write_output_and_summary(res, fields, out)


if __name__ == "__main__":
  main()

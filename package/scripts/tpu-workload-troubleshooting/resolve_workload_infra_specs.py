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
"""Resolves workload infrastructure specifications and GkeNode topology metadata.

Extracts machine_type, accelerator_type, accelerator_family, chips_per_host,
topology, node_pool, gce_instance_id, gke_version, placement_group,
tpu_slice_name, tpu_slice_topology, topology_block, topology_subblock,
topology_host, network_block, reservation_name, reservation_project,
reservation_blocks, reservation_subblocks, and slice_hierarchy_ids from:
1. Public `kubectl get node -o json`
2. Public Compute Engine instance metadata JSON
3. Public `gcloud container node-pools describe`
4. Public Cloud Monitoring `k8s_node` time-series metadata
5. Log telemetry / node-pool naming convention fallback
"""

import argparse
from collections.abc import Callable, Sequence
import importlib
import json
import os
import re
import subprocess
import sys
from typing import Any

if __package__:
  log_query = importlib.import_module(".log_query", __package__)
else:
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  log_query = importlib.import_module("log_query")

_CHIPS_PER_HOST_PATTERN = re.compile(r"-(\d+)t(?:-tpu)?$")
_AUDIT_MACHINE_TYPE_PATTERN = re.compile(
    r'(?:protoPayload\.request\.machineType|machineType)["\':\s]+'
    r"([a-zA-Z0-9_\-\.\/]+)"
)
_JAX_HBM_PATTERN = re.compile(
    r"Total HBM memory:\s*([\d\.]+)\s*(?:GB|GiB|B)", re.IGNORECASE
)
_TOPOLOGY_PATTERN = re.compile(
    r"(?:topology|topology:)\s*([0-9]+x[0-9]+(?:x[0-9]+)?)", re.IGNORECASE
)


def run_cmd(cmd: list[str], timeout: int = 15) -> tuple[int, str, str]:
  """Runs a shell command safely, returning (returncode, stdout, stderr)."""
  try:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr
  except (subprocess.SubprocessError, OSError) as e:
    return -1, "", str(e)


def _infer_accelerator_type(machine_type: str) -> str:
  """Infers GKE TPU accelerator label from machine_type."""
  mt = machine_type.lower()
  if "tpu7x" in mt or "ct7x" in mt:
    return "tpu7x"
  if "v6e" in mt or "ct6e" in mt:
    return "tpu-v6e-slice"
  if "v5p" in mt or "ct5p" in mt:
    return "tpu-v5p-slice"
  if "v5e" in mt or "ct5e" in mt or "ct5lp" in mt or "v5lite" in mt:
    return "tpu-v5-lite-podslice"
  return ""


def _infer_accelerator_family(
    machine_type: str = "",
    accelerator_type: str = "",
    labels: dict[str, Any] | None = None,
) -> str:
  """Infers Workload Monitor accelerator_family (TPU, GPU, or UNKNOWN)."""
  lbls = labels or {}
  if lbls.get("cloud.google.com/gke-tpu-accelerator") or lbls.get(
      "cloud.google.com/gke-tpu-topology"
  ):
    return "TPU"
  if lbls.get("cloud.google.com/gke-accelerator"):
    return "GPU"
  combined = f"{machine_type} {accelerator_type}".lower()
  if any(
      tok in combined
      for tok in ("tpu", "ct7x", "ct6e", "ct5p", "ct5e", "v5lite", "v6e", "v5p")
  ):
    return "TPU"
  if any(
      tok in combined
      for tok in ("gpu", "a3-", "a2-", "g2-", "a4-", "nvidia", "h100", "b200")
  ):
    return "GPU"
  return "UNKNOWN"


def build_slice_hierarchy_ids(
    placement_group: str = "",
    tpu_slice_name: str = "",
    network_block: str = "",
    topology_block: str = "",
    topology_subblock: str = "",
    topology_host: str = "",
) -> str:
  """Builds comma-separated slice_hierarchy_ids matching Workload Monitor GkeNode."""
  parts: list[str] = []
  for val in (
      placement_group,
      tpu_slice_name,
      network_block,
      topology_block,
      topology_subblock,
      topology_host,
  ):
    cleaned = str(val or "").strip()
    if cleaned and cleaned != "NULL" and cleaned not in parts:
      parts.append(cleaned)
  return ",".join(parts)


def _extract_reservation_fields_from_affinity(
    affinity: dict[str, Any] | None,
) -> dict[str, str]:
  """Extracts reservation_name, reservation_project, blocks, subblocks."""
  out = {
      "reservation_name": "",
      "reservation_project": "",
      "reservation_blocks": "",
      "reservation_subblocks": "",
  }
  if not affinity or not isinstance(affinity, dict):
    return out
  values = affinity.get("values") or []
  if not isinstance(values, list) or not values:
    return out
  raw_val = str(values[0]).strip()
  if not raw_val:
    return out
  # Format examples:
  # projects/<proj>/reservations/<res>/reservationBlocks/<b>/reservationSubBlocks/<sb>
  # or <res>/reservationBlocks/<b>/reservationSubBlocks/<sb>
  # or simple <res>
  proj_match = re.search(r"projects/([^/]+)/reservations/([^/]+)", raw_val)
  if proj_match:
    out["reservation_project"] = proj_match.group(1)
    out["reservation_name"] = proj_match.group(2)
  block_match = re.search(r"reservationBlocks/([^/]+)", raw_val)
  if block_match:
    out["reservation_blocks"] = block_match.group(1)
  subblock_match = re.search(r"reservationSubBlocks/([^/]+)", raw_val)
  if subblock_match:
    out["reservation_subblocks"] = subblock_match.group(1)
  if not out["reservation_name"]:
    first_seg = raw_val.split("/")[0].strip()
    if first_seg and first_seg != "projects":
      out["reservation_name"] = first_seg
  return out


def parse_kubectl_node(node_json: dict[str, Any]) -> dict[str, Any]:
  """Extracts infra specs and GkeNode topology from a kubectl node JSON."""
  metadata = node_json.get("metadata") or {}
  labels = metadata.get("labels") or {}
  annotations = metadata.get("annotations") or {}
  status = node_json.get("status") or {}
  node_info = status.get("nodeInfo") or {}

  machine_type = str(
      labels.get("node.kubernetes.io/instance-type")
      or labels.get("beta.kubernetes.io/instance-type")
      or ""
  ).strip()
  accelerator_type = str(
      labels.get("cloud.google.com/gke-tpu-accelerator")
      or labels.get("cloud.google.com/gke-accelerator")
      or ""
  ).strip()
  if not accelerator_type and machine_type:
    accelerator_type = _infer_accelerator_type(machine_type)

  topology = str(
      labels.get("cloud.google.com/gke-tpu-topology")
      or labels.get("cloud.google.com/gke-tpu-slice-topology")
      or ""
  ).strip()
  node_pool = str(labels.get("cloud.google.com/gke-nodepool") or "").strip()

  chips_per_host = 0
  if machine_type:
    match = _CHIPS_PER_HOST_PATTERN.search(machine_type)
    if match:
      chips_per_host = int(match.group(1))

  gce_instance_id = str(
      annotations.get("container.googleapis.com/instance_id")
      or labels.get("container.googleapis.com/instance_id")
      or labels.get("node.kubernetes.io/instance-id")
      or ""
  ).strip()
  gke_version = str(node_info.get("kubeletVersion") or "").strip()
  accelerator_family = _infer_accelerator_family(
      machine_type, accelerator_type, labels
  )

  placement_group = str(
      labels.get("cloud.google.com/gce-placement-group")
      or labels.get("cloud.google.com/gke-placement-group")
      or ""
  ).strip()
  tpu_slice_name = str(
      labels.get("cloud.google.com/gke-tpu-slice") or node_pool or ""
  ).strip()
  tpu_slice_topology = str(
      labels.get("cloud.google.com/gke-tpu-slice-topology") or topology or ""
  ).strip()

  topology_block = str(
      labels.get("cloud.google.com/gce-topology-block") or ""
  ).strip()
  topology_subblock = str(
      labels.get("cloud.google.com/gce-topology-subblock") or ""
  ).strip()
  topology_host = str(
      labels.get("cloud.google.com/gce-topology-host") or ""
  ).strip()
  network_block = str(
      labels.get("cloud.google.com/gce-network-block-jupiter") or ""
  ).strip()

  reservation_name = str(
      labels.get("cloud.google.com/gce-reservation-name")
      or labels.get("cloud.google.com/reservation-name")
      or ""
  ).strip()
  reservation_project = str(
      labels.get("cloud.google.com/gce-reservation-project")
      or labels.get("cloud.google.com/reservation-project")
      or ""
  ).strip()
  reservation_blocks = str(
      labels.get("cloud.google.com/gce-reservation-block")
      or labels.get("cloud.google.com/reservation-blocks")
      or ""
  ).strip()
  reservation_subblocks = str(
      labels.get("cloud.google.com/gce-reservation-subblock")
      or labels.get("cloud.google.com/reservation-subblocks")
      or ""
  ).strip()

  slice_hierarchy_ids = build_slice_hierarchy_ids(
      placement_group=placement_group,
      tpu_slice_name=tpu_slice_name,
      network_block=network_block,
      topology_block=topology_block,
      topology_subblock=topology_subblock,
      topology_host=topology_host,
  )

  return {
      "machine_type": machine_type,
      "accelerator_type": accelerator_type,
      "accelerator_family": accelerator_family,
      "chips_per_host": chips_per_host,
      "topology": topology,
      "node_pool": node_pool,
      "gce_instance_id": gce_instance_id,
      "gke_version": gke_version,
      "placement_group": placement_group,
      "tpu_slice_name": tpu_slice_name,
      "tpu_slice_topology": tpu_slice_topology,
      "topology_block": topology_block,
      "topology_subblock": topology_subblock,
      "topology_host": topology_host,
      "network_block": network_block,
      "reservation_name": reservation_name,
      "reservation_project": reservation_project,
      "reservation_blocks": reservation_blocks,
      "reservation_subblocks": reservation_subblocks,
      "slice_hierarchy_ids": slice_hierarchy_ids,
  }


def parse_gcloud_compute_instance(raw_output: str) -> dict[str, Any]:
  """Parses Compute Engine instance metadata output (JSON or string)."""
  raw = raw_output.strip()
  if not raw:
    return {}

  if raw.startswith("{"):
    try:
      inst = json.loads(raw)
      if isinstance(inst, dict):
        raw_mt = str(inst.get("machineType") or "").strip()
        machine_type = raw_mt.split("/")[-1].strip() if raw_mt else ""
        labels = inst.get("labels") or {}
        if not machine_type:
          machine_type = str(
              labels.get("node.kubernetes.io/instance-type") or ""
          ).strip()

        chips_per_host = 0
        if machine_type:
          match = _CHIPS_PER_HOST_PATTERN.search(machine_type)
          if match:
            chips_per_host = int(match.group(1))

        accelerator_type = str(
            labels.get("cloud.google.com/gke-tpu-accelerator")
            or _infer_accelerator_type(machine_type)
        ).strip()
        accelerator_family = _infer_accelerator_family(
            machine_type, accelerator_type, labels
        )
        gce_instance_id = str(inst.get("id") or "").strip()

        res_status = inst.get("resourceStatus") or {}
        phys_topo = res_status.get("physicalHostTopology") or {}
        if not phys_topo and isinstance(inst.get("physicalHostTopology"), dict):
          phys_topo = inst.get("physicalHostTopology") or {}

        topology_block = str(
            phys_topo.get("block")
            or labels.get("cloud.google.com/gce-topology-block")
            or ""
        ).strip()
        topology_subblock = str(
            phys_topo.get("subblock")
            or labels.get("cloud.google.com/gce-topology-subblock")
            or ""
        ).strip()
        topology_host = str(
            phys_topo.get("host")
            or labels.get("cloud.google.com/gce-topology-host")
            or ""
        ).strip()
        network_block = str(
            labels.get("cloud.google.com/gce-network-block-jupiter") or ""
        ).strip()

        placement_group = str(
            labels.get("cloud.google.com/gce-placement-group")
            or labels.get("cloud.google.com/gke-placement-group")
            or (
                (inst.get("resourcePolicies") or [""])[0].split("/")[-1].strip()
                if inst.get("resourcePolicies")
                else ""
            )
        ).strip()
        node_pool = str(
            labels.get("cloud.google.com/gke-nodepool") or ""
        ).strip()
        tpu_slice_name = str(
            labels.get("cloud.google.com/gke-tpu-slice") or node_pool or ""
        ).strip()
        topology = str(
            labels.get("cloud.google.com/gke-tpu-topology")
            or labels.get("cloud.google.com/gke-tpu-slice-topology")
            or ""
        ).strip()

        aff_fields = _extract_reservation_fields_from_affinity(
            inst.get("reservationAffinity")
        )
        reservation_name = str(
            labels.get("cloud.google.com/gce-reservation-name")
            or labels.get("cloud.google.com/reservation-name")
            or aff_fields["reservation_name"]
        ).strip()
        reservation_project = str(
            labels.get("cloud.google.com/gce-reservation-project")
            or labels.get("cloud.google.com/reservation-project")
            or aff_fields["reservation_project"]
        ).strip()
        reservation_blocks = str(
            labels.get("cloud.google.com/gce-reservation-block")
            or labels.get("cloud.google.com/reservation-blocks")
            or aff_fields["reservation_blocks"]
        ).strip()
        reservation_subblocks = str(
            labels.get("cloud.google.com/gce-reservation-subblock")
            or labels.get("cloud.google.com/reservation-subblocks")
            or aff_fields["reservation_subblocks"]
        ).strip()

        slice_hierarchy_ids = build_slice_hierarchy_ids(
            placement_group=placement_group,
            tpu_slice_name=tpu_slice_name,
            network_block=network_block,
            topology_block=topology_block,
            topology_subblock=topology_subblock,
            topology_host=topology_host,
        )

        return {
            "machine_type": machine_type,
            "accelerator_type": accelerator_type,
            "accelerator_family": accelerator_family,
            "chips_per_host": chips_per_host,
            "topology": topology,
            "node_pool": node_pool,
            "gce_instance_id": gce_instance_id,
            "placement_group": placement_group,
            "tpu_slice_name": tpu_slice_name,
            "tpu_slice_topology": topology,
            "topology_block": topology_block,
            "topology_subblock": topology_subblock,
            "topology_host": topology_host,
            "network_block": network_block,
            "reservation_name": reservation_name,
            "reservation_project": reservation_project,
            "reservation_blocks": reservation_blocks,
            "reservation_subblocks": reservation_subblocks,
            "slice_hierarchy_ids": slice_hierarchy_ids,
        }
    except json.JSONDecodeError:
      pass

  # Legacy string output (`--format=value(machineType)`):
  machine_type = raw.split("/")[-1].strip()
  chips_per_host = 0
  match = _CHIPS_PER_HOST_PATTERN.search(machine_type)
  if match:
    chips_per_host = int(match.group(1))

  accelerator_type = _infer_accelerator_type(machine_type)
  accelerator_family = _infer_accelerator_family(machine_type, accelerator_type)

  return {
      "machine_type": machine_type,
      "accelerator_type": accelerator_type,
      "accelerator_family": accelerator_family,
      "chips_per_host": chips_per_host,
  }


def parse_gcloud_nodepool(nodepool_json: dict[str, Any]) -> dict[str, Any]:
  """Parses output from gcloud container node-pools describe JSON."""
  config = (
      nodepool_json.get("config", {})
      if "config" in nodepool_json
      else nodepool_json
  )
  machine_type = config.get("machineType", "")
  if "/" in machine_type:
    machine_type = machine_type.split("/")[-1]

  accelerators = config.get("accelerators", [])
  accelerator_type = ""
  if accelerators and isinstance(accelerators, list):
    accelerator_type = accelerators[0].get("acceleratorType", "")

  chips_per_host = 0
  if machine_type:
    match = _CHIPS_PER_HOST_PATTERN.search(machine_type)
    if match:
      chips_per_host = int(match.group(1))

  if not accelerator_type and machine_type:
    accelerator_type = _infer_accelerator_type(machine_type)

  labels = config.get("labels") or config.get("resourceLabels") or {}
  accelerator_family = _infer_accelerator_family(
      machine_type, accelerator_type, labels
  )
  placement_policy = nodepool_json.get("placementPolicy") or {}
  topology = str(
      placement_policy.get("tpuTopology")
      or labels.get("cloud.google.com/gke-tpu-topology")
      or ""
  ).strip()
  placement_group = str(placement_policy.get("policyName") or "").strip()
  res_aff = config.get("reservationAffinity") or {}
  aff_fields = _extract_reservation_fields_from_affinity(res_aff)

  return {
      "machine_type": machine_type,
      "accelerator_type": accelerator_type,
      "accelerator_family": accelerator_family,
      "chips_per_host": chips_per_host,
      "topology": topology,
      "tpu_slice_topology": topology,
      "placement_group": placement_group,
      "reservation_name": aff_fields["reservation_name"],
      "reservation_project": aff_fields["reservation_project"],
      "reservation_blocks": aff_fields["reservation_blocks"],
      "reservation_subblocks": aff_fields["reservation_subblocks"],
  }


def parse_log_fallback(
    node_pool_name: str = "",
    log_content: str = "",
) -> dict[str, Any]:
  """Extracts infra specs using naming conventions and log patterns."""
  machine_type = ""
  accelerator_type = ""
  chips_per_host = 0
  topology = ""

  combined_text = f"{node_pool_name}\n{log_content}"

  # 1. GCE audit logs: protoPayload.request.machineType
  audit_match = _AUDIT_MACHINE_TYPE_PATTERN.search(combined_text)
  if audit_match:
    val = audit_match.group(1).split("/")[-1]
    if "standard" in val or "tpu" in val or "highgpu" in val:
      machine_type = val

  # 2. JAX HBM allocation: Total HBM memory: 65.5GB or similar
  if not machine_type:
    hbm_match = _JAX_HBM_PATTERN.search(combined_text)
    if hbm_match:
      hbm_gb = float(hbm_match.group(1))
      # 32GB per chip on v6e/v5p, 16GB on v5e, 65.5GB or 64GB on tpu7x/v6e
      if hbm_gb > 60:
        machine_type = "tpu7x-standard-4t"
        accelerator_type = "tpu7x"
        chips_per_host = 4

  # 3. Node pool naming convention: tpu7x-... -> tpu7x-standard-4t
  if not machine_type and node_pool_name:
    np_lower = node_pool_name.lower()
    if "tpu-7x" in np_lower or "tpu7x" in np_lower or "ct7x" in np_lower:
      machine_type = "tpu7x-standard-4t"
      accelerator_type = "tpu7x"
      chips_per_host = 4
    elif "v6e" in np_lower or "ct6e" in np_lower:
      machine_type = "ct6e-standard-4t"
      accelerator_type = "tpu-v6e-slice"
      chips_per_host = 4
    elif "v5p" in np_lower or "ct5p" in np_lower:
      machine_type = "ct5p-hightpu-4t"
      accelerator_type = "tpu-v5p-slice"
      chips_per_host = 4
    elif (
        "v5e" in np_lower
        or "ct5e" in np_lower
        or "ct5lp" in np_lower
        or "v5lite" in np_lower
    ):
      machine_type = "ct5lp-hightpu-4t"
      accelerator_type = "tpu-v5-lite-podslice"
      chips_per_host = 4

  # Extract topology if mentioned
  topo_match = _TOPOLOGY_PATTERN.search(combined_text)
  if topo_match:
    topology = topo_match.group(1)

  if machine_type and not chips_per_host:
    chips_match = _CHIPS_PER_HOST_PATTERN.search(machine_type)
    if chips_match:
      chips_per_host = int(chips_match.group(1))

  if machine_type and not accelerator_type:
    accelerator_type = _infer_accelerator_type(machine_type)

  accelerator_family = _infer_accelerator_family(machine_type, accelerator_type)

  return {
      "machine_type": machine_type,
      "accelerator_type": accelerator_type,
      "accelerator_family": accelerator_family,
      "chips_per_host": chips_per_host,
      "topology": topology,
      "tpu_slice_topology": topology,
  }


def query_telemetry_gke_nodes_fallback(
    project_id: str = "",
    cluster_name: str = "",
    node_name: str = "",
    node_pool: str = "",
    runner: Callable[[Sequence[str]], tuple[int, str, str]] | None = None,
) -> dict[str, Any]:
  """Unsupported internal telemetry fallback stub in external release."""
  del project_id, cluster_name, node_name, node_pool, runner
  raise NotImplementedError(
      "Internal telemetry fallback is not available in the external release."
  )


def resolve_workload_infra_specs(
    workload_name: str = "",
    project_id: str = "",
    cluster_name: str = "",
    location: str = "",
    node_name: str = "",
    node_pool: str = "",
    log_content: str = "",
    use_telemetry_fallback: bool = False,
    runner: Callable[[Sequence[str]], tuple[int, str, str]] | None = None,
) -> dict[str, Any]:
  """Resolves workload infra specs through public queries with Cloud Logging fallback.

  Args:
    workload_name: Name of the workload (unused, preserved for compatibility).
    project_id: GCP project ID.
    cluster_name: GKE cluster name.
    location: Region or zone for GKE cluster or GCE instances.
    node_name: GKE node name or GCE instance name.
    node_pool: GKE node pool name.
    log_content: Optional log content containing telemetry hints.
    use_telemetry_fallback: Whether to attempt internal Workload Monitor Cloud
      Logging query if public lookups fail.
    runner: Optional callable `(cmd) -> (returncode, stdout, stderr)` used to
      execute external commands. Defaults to `None`, which uses `run_cmd`
      (invoking `subprocess.run`).

  Returns:
    Dictionary containing resolved infrastructure specifications including
    `status`, `machine_type`, `accelerator_type`, `accelerator_family`,
    `chips_per_host`, `topology`, `node_pool`, `gce_instance_id`, `gke_version`,
    `placement_group`, `tpu_slice_name`, `tpu_slice_topology`, `topology_block`,
    `topology_subblock`, `topology_host`, `network_block`, `reservation_name`,
    `reservation_project`, `reservation_blocks`, `reservation_subblocks`,
    `slice_hierarchy_ids`, and `source`.
  """
  del workload_name  # Unused.
  exec_fn = runner if runner is not None else run_cmd
  result: dict[str, Any] = {
      "status": "UNRESOLVED",
      "machine_type": "",
      "accelerator_type": "",
      "accelerator_family": "UNKNOWN",
      "chips_per_host": 0,
      "topology": "",
      "node_pool": node_pool,
      "gce_instance_id": "",
      "gke_version": "",
      "placement_group": "",
      "tpu_slice_name": "",
      "tpu_slice_topology": "",
      "topology_block": "",
      "topology_subblock": "",
      "topology_host": "",
      "network_block": "",
      "reservation_name": "",
      "reservation_project": "",
      "reservation_blocks": "",
      "reservation_subblocks": "",
      "slice_hierarchy_ids": "",
      "source": "",
  }

  # Strategy a) Try kubectl if node_name is provided
  if node_name:
    rc, stdout, _ = exec_fn(["kubectl", "get", "node", node_name, "-o", "json"])
    if rc == 0 and stdout.strip():
      try:
        node_json = json.loads(stdout)
        parsed = parse_kubectl_node(node_json)
        if parsed.get("machine_type") or parsed.get("accelerator_type"):
          result.update(
              {k: v for k, v in parsed.items() if v or k == "chips_per_host"}
          )
          result["source"] = "kubectl"
          result["status"] = "RESOLVED"
          return result
      except (json.JSONDecodeError, KeyError, TypeError):
        pass

  # Strategy b) Try Compute Engine instance lookup when node/project provided.
  if node_name and project_id:
    cmd = [
        "gcloud",
        "compute",
        "instances",
        "describe",
        node_name,
        f"--project={project_id}",
    ]
    if location:
      cmd.append(f"--zone={location}")
    cmd.append("--format=json")

    rc, stdout, _ = exec_fn(cmd)
    if rc == 0 and stdout.strip():
      parsed = parse_gcloud_compute_instance(stdout)
      if parsed.get("machine_type"):
        result.update(
            {k: v for k, v in parsed.items() if v or k == "chips_per_host"}
        )
        result["source"] = "gcloud_compute"
        result["status"] = "RESOLVED"
        return result

  # Strategy c) Try gcloud container node-pools if node_pool & cluster provided
  if node_pool and cluster_name and project_id:
    cmd = [
        "gcloud",
        "container",
        "node-pools",
        "describe",
        node_pool,
        f"--cluster={cluster_name}",
        f"--project={project_id}",
    ]
    if location:
      cmd.append(f"--location={location}")
    cmd.append(
        "--format=json(config.machineType, config.accelerators, config.labels,"
        " config.reservationAffinity, placementPolicy)"
    )

    rc, stdout, _ = exec_fn(cmd)
    if rc == 0 and stdout.strip():
      try:
        nodepool_json = json.loads(stdout)
        parsed = parse_gcloud_nodepool(nodepool_json)
        if parsed.get("machine_type") or parsed.get("accelerator_type"):
          result.update(
              {k: v for k, v in parsed.items() if v or k == "chips_per_host"}
          )
          if not result["tpu_slice_name"]:
            result["tpu_slice_name"] = node_pool
          result["slice_hierarchy_ids"] = build_slice_hierarchy_ids(
              placement_group=result["placement_group"],
              tpu_slice_name=result["tpu_slice_name"],
              network_block=result["network_block"],
              topology_block=result["topology_block"],
              topology_subblock=result["topology_subblock"],
              topology_host=result["topology_host"],
          )
          result["source"] = "gcloud_nodepool"
          result["status"] = "RESOLVED"
          return result
      except (json.JSONDecodeError, KeyError, TypeError):
        pass

  # Strategy d) Optional telemetry fallback (unsupported in external release)
  if use_telemetry_fallback:
    try:
      telemetry_parsed = query_telemetry_gke_nodes_fallback(
          project_id=project_id,
          cluster_name=cluster_name,
          node_name=node_name,
          node_pool=node_pool,
          runner=runner,
      )
    except NotImplementedError as exc:
      print(f"[Infra Specs] {exc}", file=sys.stderr)
      telemetry_parsed = {}
    if telemetry_parsed.get("machine_type") or telemetry_parsed.get(
        "accelerator_type"
    ):
      result.update({
          k: v
          for k, v in telemetry_parsed.items()
          if v or k == "chips_per_host"
      })
      result["source"] = "telemetry_gke_nodes"
      result["status"] = "RESOLVED"
      return result

  # Strategy e) Fallback from log telemetry / node pool name
  fallback = parse_log_fallback(
      node_pool_name=node_pool,
      log_content=log_content,
  )
  if fallback.get("machine_type") or fallback.get("accelerator_type"):
    result.update({k: v for k, v in fallback.items() if v})
    if not result["tpu_slice_name"] and node_pool:
      result["tpu_slice_name"] = node_pool
    result["slice_hierarchy_ids"] = build_slice_hierarchy_ids(
        placement_group=result["placement_group"],
        tpu_slice_name=result["tpu_slice_name"],
        network_block=result["network_block"],
        topology_block=result["topology_block"],
        topology_subblock=result["topology_subblock"],
        topology_host=result["topology_host"],
    )
    result["source"] = "log_telemetry"
    result["status"] = "RESOLVED"
    return result

  return result


def print_summary_report(data: dict[str, Any]) -> None:
  """Prints formatted summary report block adhering to glue runner conventions."""
  print("\n--- SUMMARY REPORT (summary_fields) ---")
  print(f"  machine_type: {data.get('machine_type', '')}")
  print(f"  accelerator_type: {data.get('accelerator_type', '')}")
  print(f"  accelerator_family: {data.get('accelerator_family', 'UNKNOWN')}")
  print(f"  chips_per_host: {data.get('chips_per_host', 0)}")
  print(f"  topology: {data.get('topology', '')}")
  print(f"  gce_instance_id: {data.get('gce_instance_id', '')}")
  print(f"  gke_version: {data.get('gke_version', '')}")
  print(f"  placement_group: {data.get('placement_group', '')}")
  print(f"  tpu_slice_name: {data.get('tpu_slice_name', '')}")
  print(f"  tpu_slice_topology: {data.get('tpu_slice_topology', '')}")
  print(f"  topology_block: {data.get('topology_block', '')}")
  print(f"  topology_subblock: {data.get('topology_subblock', '')}")
  print(f"  topology_host: {data.get('topology_host', '')}")
  print(f"  network_block: {data.get('network_block', '')}")
  print(f"  reservation_name: {data.get('reservation_name', '')}")
  print(f"  slice_hierarchy_ids: {data.get('slice_hierarchy_ids', '')}")
  print(f"  source: {data.get('source', '')}")
  print(f"  status: {data.get('status', 'UNRESOLVED')}")
  print("---------------------------------------")


def _parse_bool_flag(val: str | bool | None) -> bool:
  if isinstance(val, bool):
    return val
  if val is None:
    return True
  return str(val).strip().lower() in ("1", "true", "yes", "y", "on")


def main(argv: Sequence[str] | None = None) -> None:
  """Runs the CLI to resolve workload infrastructure specifications."""
  parser = argparse.ArgumentParser(
      description="Resolve workload infrastructure specifications."
  )
  parser.add_argument(
      "--workload_name", default="", help="Workload or JobSet name"
  )
  parser.add_argument("--project_id", default="", help="GCP project ID")
  parser.add_argument("--cluster_name", default="", help="GKE cluster name")
  parser.add_argument("--location", default="", help="Zone or region")
  parser.add_argument("--node_name", default="", help="Target GKE node name")
  parser.add_argument("--node_pool", default="", help="GKE node pool name")
  parser.add_argument(
      "--log_content",
      default="",
      help="Log snippet or file path for fallback parsing",
  )
  parser.add_argument(
      "--output_file", default="", help="Optional JSON output file path"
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

  args = parser.parse_args(argv)

  log_text = args.log_content
  if log_text and os.path.isfile(log_text):
    try:
      with open(log_text, "r", encoding="utf-8") as f:
        log_text = f.read()
    except (OSError, UnicodeDecodeError):
      pass

  result = resolve_workload_infra_specs(
      workload_name=args.workload_name,
      project_id=args.project_id,
      cluster_name=args.cluster_name,
      location=args.location,
      node_name=args.node_name,
      node_pool=args.node_pool,
      log_content=log_text,
      use_telemetry_fallback=args.use_telemetry_fallback,
  )

  if args.output_file:
    output_file = log_query.resolve_scratch_path(args.output_file)
    out_dir = os.path.dirname(os.path.abspath(output_file))
    if out_dir:
      os.makedirs(out_dir, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
      json.dump(result, f, indent=2)

  print(json.dumps(result, indent=2))
  print_summary_report(result)


if __name__ == "__main__":
  main()

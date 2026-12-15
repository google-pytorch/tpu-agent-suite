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
"""Scoped Cloud Audit Log query for GCE VM termination / host events."""

import argparse
import importlib
import json
import os
import sys
from typing import Any

if __package__:
  log_query = importlib.import_module(".log_query", __package__)
else:
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  log_query = importlib.import_module("log_query")

_VM_METHODS = (
    'protoPayload.methodName:"compute.instances.hostError"',
    'protoPayload.methodName:"compute.instances.terminate"',
    'protoPayload.methodName:"compute.instances.terminateOnHostMaintenance"',
    'protoPayload.methodName:"compute.instances.preempted"',
    'protoPayload.methodName:"compute.instances.repair.recreateInstance"',
    'protoPayload.methodName:"compute.instances.guestTerminate"',
)


def resolve_effective_node_filter(
    node_filter: str = "", node_filter_clause: str = ""
) -> str:
  """Resolves node scoping filter from --node_filter or --node_filter_clause."""
  normalized_node_filter = (node_filter or "").strip()
  normalized_node_filter_clause = (node_filter_clause or "").strip()
  valid_clause = (
      normalized_node_filter_clause
      if "resource.labels.node_name" not in normalized_node_filter_clause
      else ""
  )
  if valid_clause and (
      not normalized_node_filter
      or "resource.labels.node_name" in normalized_node_filter
  ):
    return valid_clause
  if "resource.labels.node_name" in normalized_node_filter:
    return ""
  return normalized_node_filter or valid_clause


def build_vm_termination_filter(
    start: str,
    end: str,
    effective_node_filter: str,
) -> str:
  """Builds the node-scoped Cloud Audit Log filter for VM events."""
  methods_clause = " OR ".join(_VM_METHODS)
  return (
      'logName:"cloudaudit.googleapis.com%2Fsystem_event" AND '
      f'timestamp>="{start}" AND timestamp<="{end}" AND '
      f"({methods_clause}) AND ({effective_node_filter})"
  )


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Query node-scoped GCE VM termination and host events."
  )
  parser.add_argument("--project_id", required=True)
  parser.add_argument("--start", required=True)
  parser.add_argument("--end", required=True)
  parser.add_argument("--node_filter", default="")
  parser.add_argument("--node_filter_clause", default="")
  parser.add_argument(
      "--output_file", default="scratch/vm_termination_events.json"
  )
  parser.add_argument("--limit", type=int, default=200)
  args = parser.parse_args()

  effective_filter = resolve_effective_node_filter(
      args.node_filter, args.node_filter_clause
  )
  if not effective_filter:
    print(
        json.dumps(
            {
                "status": "FAILED_VALIDATION",
                "error": (
                    "Missing required node scoping filter (--node_filter or "
                    "--node_filter_clause). Refusing to run an unscoped "
                    "project-wide VM termination query."
                ),
            },
            indent=2,
        ),
        file=sys.stderr,
    )
    sys.exit(1)

  query_filter = build_vm_termination_filter(
      args.start, args.end, effective_filter
  )
  entries: list[dict[str, Any]] = []
  try:
    log_query.preflight(args.project_id)
    entries = log_query.read_entries(
        args.project_id,
        query_filter,
        limit=args.limit,
        order="asc",
    )
  except log_query.LoggingQueryError as exc:
    log_query.fail(
        exc, context=f"query-vm-termination-events project={args.project_id}"
    )

  out_dir = os.path.dirname(os.path.abspath(args.output_file))
  output_file = log_query.resolve_scratch_path(args.output_file)
  out_dir = os.path.dirname(os.path.abspath(output_file))
  if out_dir:
    os.makedirs(out_dir, exist_ok=True)
  with open(output_file, "w", encoding="utf-8") as f:
    json.dump(entries, f, indent=2)

  summary = {
      "event_count": len(entries),
      "methods": sorted({
          entry.get("protoPayload", {}).get("methodName", "?")
          for entry in entries
          if isinstance(entry, dict)
      }),
      "nodes": sorted({
          str(entry.get("protoPayload", {}).get("resourceName", "?")).split(
              "/"
          )[-1]
          for entry in entries
          if isinstance(entry, dict)
      }),
      "output_file": output_file,
      "verdict_hint": (
          "No VM Termination" if not entries else "VM/host events found"
      ),
  }
  print(json.dumps(summary, indent=2))
  print("\n--- SUMMARY REPORT (summary_fields) ---")
  for field_name, field_value in summary.items():
    print(f"  {field_name}: {field_value}")
  print("---------------------------------------")


if __name__ == "__main__":
  main()

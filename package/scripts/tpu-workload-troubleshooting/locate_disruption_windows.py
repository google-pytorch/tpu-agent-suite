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
"""Locates a workload's disruption windows from JobSet/Job Kubernetes events.

Container logs for a long-lived, many-host workload are enormous; scanning all
of them to find where it restarted is what makes a naive investigation slow.
The JobSet controller already records every disruption as a handful of small
`k8s_cluster` events (BackoffLimitExceeded, RestartJobSetFailurePolicyAction,
SliceDeleted, ...). Reading those first yields padded time windows that the
expensive container-log queries (node resolution, culprit extraction) can then
be confined to.

This does NOT replace the full-window crash sweep: a disruption the workload
recovered from without a JobSet restart leaves no event here.
"""

import argparse
import concurrent.futures
import datetime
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

JOBSET_REASONS = (
    "BackoffLimitExceeded",
    "RestartJobSetFailurePolicyAction",
    "SliceDeleted",
    "JobSetSuspended",
    "JobSetUnsuspended",
    "SuspendedJobs",
    "ResumeJobs",
    "SliceCreated",
    "Recreating",
    "DeletingPods",
    "BackOff",
    "Evicted",
    "Killing",
    "QuotaReserved",
    "Preempted",
    "StoppedByKueue",
)
# Reasons that mark a disruption, as opposed to routine lifecycle churn.
DISRUPTION_REASONS = (
    "BackoffLimitExceeded",
    "RestartJobSetFailurePolicyAction",
    "Recreating",
    "DeletingPods",
    "BackOff",
    "Evicted",
    "Preempted",
)
RESTART_REASONS = (
    "RestartJobSetFailurePolicyAction",
    "Recreating",
    "DeletingPods",
)
TEARDOWN_REASONS = ("SliceDeleted", "Killing")


def build_filter(workload: str, namespace: str) -> str:
  _, clean_wl = log_query.parse_workload_spec(workload)
  reasons = " OR ".join(
      f'jsonPayload.reason="{reason}"' for reason in JOBSET_REASONS
  )
  ns = (
      f' AND jsonPayload.involvedObject.namespace="{namespace}"'
      if namespace
      else ""
  )
  return (
      'resource.type="k8s_cluster" AND ('
      '(jsonPayload.involvedObject.kind="JobSet" AND '
      f'jsonPayload.involvedObject.name="{clean_wl}") OR '
      '(jsonPayload.involvedObject.kind="LeaderWorkerSet" AND '
      f'jsonPayload.involvedObject.name="{clean_wl}") OR '
      '((jsonPayload.involvedObject.kind="Job" OR '
      'jsonPayload.involvedObject.kind="StatefulSet" OR '
      'jsonPayload.involvedObject.kind="Pod") AND '
      f'jsonPayload.involvedObject.name:"{clean_wl}-")'
      f"){ns} AND ({reasons})"
  )


def build_controller_filter(workload: str, cluster_name: str = "") -> str:
  """Builds a filter for jobset-system, lws-system, and kueue-system logs."""
  _, clean_wl = log_query.parse_workload_spec(workload)
  cluster_clause = (
      f' AND resource.labels.cluster_name="{cluster_name}"'
      if cluster_name
      else ""
  )
  return (
      'resource.type="k8s_container"'
      f"{cluster_clause} AND "
      '(resource.labels.namespace_name="jobset-system" OR '
      'resource.labels.namespace_name="lws-system" OR '
      'resource.labels.namespace_name="kueue-system") AND '
      f'(textPayload:"{clean_wl}" OR jsonPayload.message:"{clean_wl}" OR '
      f'jsonPayload.msg:"{clean_wl}")'
  )


def normalize(entry: dict[str, Any]) -> dict[str, Any]:
  payload = entry.get("jsonPayload") or {}
  obj = payload.get("involvedObject") or {}
  return {
      "timestamp": entry.get("timestamp", ""),
      "kind": obj.get("kind", ""),
      "name": obj.get("name", ""),
      "reason": payload.get("reason", ""),
      "message": payload.get("message", ""),
  }


def merge_windows(
    points: list[tuple[str, str]], padding_minutes: int
) -> list[dict[str, Any]]:
  """Pads each (timestamp, reason) point and merges overlapping windows."""
  pad = datetime.timedelta(minutes=padding_minutes)
  spans = sorted(
      (log_query.parse_ts(ts) - pad, log_query.parse_ts(ts) + pad, reason)
      for ts, reason in points
  )
  merged = []
  for span_start, span_end, reason in spans:
    if merged and span_start <= merged[-1]["_end"]:
      merged[-1]["_end"] = max(merged[-1]["_end"], span_end)
      merged[-1]["reasons"].add(reason)
      merged[-1]["events"] += 1
    else:
      merged.append({
          "_start": span_start,
          "_end": span_end,
          "reasons": {reason},
          "events": 1,
      })
  return [
      {
          "start": log_query.fmt_ts(window["_start"]),
          "end": log_query.fmt_ts(window["_end"]),
          "reasons": sorted(window["reasons"]),
          "events": window["events"],
      }
      for window in merged
  ]


def analyze(
    events: list[dict[str, Any]], padding_minutes: int
) -> dict[str, Any]:
  """Extracts restarts, backoffs, teardown and padded disruption windows.

  Args:
    events: Normalized events (see `normalize`).
    padding_minutes: Minutes to pad each disruption point on both sides.

  Returns:
    A dict with restart, backoff and teardown timestamps, the merged
    disruption windows, and per-reason event counts.
  """
  restarts = [
      event["timestamp"]
      for event in events
      if event["reason"] in RESTART_REASONS
  ]
  backoffs = [
      event["timestamp"]
      for event in events
      if event["reason"] in ("BackoffLimitExceeded", "BackOff", "Evicted")
  ]
  # A SliceDeleted/Killing after the last restart/backoff is the workload being
  # torn down; earlier ones are part of a restart cycle and already covered.
  last_disruption = max(restarts + backoffs, default="")
  teardown_events = [
      (event["timestamp"], event["reason"])
      for event in events
      if event["reason"] in TEARDOWN_REASONS
      and event["timestamp"] >= last_disruption
  ]
  teardown = [ts for ts, _ in teardown_events]
  points = [
      (event["timestamp"], event["reason"])
      for event in events
      if event["reason"] in DISRUPTION_REASONS
  ]
  points += teardown_events
  counts = {}
  for event in events:
    counts[event["reason"]] = counts.get(event["reason"], 0) + 1
  return {
      "restarts": restarts,
      "backoffs": backoffs,
      "teardown": teardown,
      "windows": merge_windows(points, padding_minutes) if points else [],
      "counts": counts,
  }


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Locate disruption windows from JobSet/Job events."
  )
  parser.add_argument("--workload_name", required=True)
  parser.add_argument("--project_id", required=True)
  parser.add_argument("--start", required=True, help="UTC YYYY-MM-DDTHH:MM:SSZ")
  parser.add_argument("--end", required=True, help="UTC YYYY-MM-DDTHH:MM:SSZ")
  parser.add_argument("--namespace", default="default")
  parser.add_argument("--padding_minutes", type=int, default=15)
  parser.add_argument(
      "--output_file", default="scratch/disruption_windows.json"
  )
  parser.add_argument(
      "--limit", type=int, default=2000, help="Entry cap per one-day slice."
  )
  parser.add_argument(
      "--cluster_name",
      default="",
      help="Optional GKE cluster name for controller log queries.",
  )
  parser.add_argument(
      "--include_controller_logs",
      default="false",
      help=(
          "If true, concurrently query jobset-system/lws-system/kueue-system "
          "controller logs for webhook or suspended-workload errors."
      ),
  )
  parser.add_argument(
      "--max_workers",
      "--max_concurrent_workers",
      dest="max_workers",
      type=int,
      default=8,
      help="Maximum concurrent workers for sliced Cloud Logging queries.",
  )
  args = parser.parse_args()
  include_ctrl = str(args.include_controller_logs).strip().lower() in (
      "true",
      "1",
      "yes",
  )

  try:
    log_query.preflight(args.project_id)
    if include_ctrl:
      with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        ev_fut = pool.submit(
            log_query.read_sliced,
            args.project_id,
            build_filter(args.workload_name, args.namespace),
            args.start,
            args.end,
            slice_minutes=24 * 60,
            limit_per_slice=args.limit,
            max_workers=args.max_workers,
            order="asc",
        )
        ctrl_fut = pool.submit(
            log_query.read_sliced,
            args.project_id,
            build_controller_filter(args.workload_name, args.cluster_name),
            args.start,
            args.end,
            slice_minutes=24 * 60,
            limit_per_slice=min(args.limit, 500),
            max_workers=args.max_workers,
            order="asc",
        )
        res = ev_fut.result()
        ctrl_res = ctrl_fut.result()
    else:
      res = log_query.read_sliced(
          args.project_id,
          build_filter(args.workload_name, args.namespace),
          args.start,
          args.end,
          slice_minutes=24 * 60,
          limit_per_slice=args.limit,
          max_workers=args.max_workers,
          order="asc",
      )
      ctrl_res = None
  except log_query.LoggingQueryError as exc:
    log_query.fail(exc, context="locate-disruption-windows")
    return

  events = [normalize(entry) for entry in res["entries"]]
  result: dict[str, Any] = {
      "status": "OK",
      "workload_name": args.workload_name,
      "project_id": args.project_id,
      "search_window": {"start": args.start, "end": args.end},
      "padding_minutes": args.padding_minutes,
      "total_events": len(events),
      "truncated": res["truncated"],
      "truncated_slices": [
          slice_stat for slice_stat in res["slices"] if slice_stat["truncated"]
      ],
      **analyze(events, args.padding_minutes),
      "events": events,
  }
  if ctrl_res is not None:
    ctrl_msgs = []
    for entry in ctrl_res["entries"]:
      msg = entry.get("textPayload") or (entry.get("jsonPayload") or {}).get(
          "message", ""
      )
      if msg:
        ctrl_msgs.append({
            "timestamp": entry.get("timestamp", ""),
            "namespace": (
                (entry.get("resource") or {})
                .get("labels", {})
                .get("namespace_name", "")
            ),
            "message": str(msg)[:300],
        })
    result["controller_logs_count"] = len(ctrl_msgs)
    result["controller_logs"] = ctrl_msgs
  if res["truncated"]:
    result["warning"] = (
        "At least one one-day slice hit --limit; events (and windows) may be "
        "missing. Re-run with a higher --limit."
    )
  elif (
      not result["restarts"]
      and not result["teardown"]
      and not result["windows"]
  ):
    result["warning"] = (
        "No JobSet disruption or teardown events found; this does NOT rule "
        "out in-place hangs, silent step stalls, or swallowed fatal errors — "
        "inspect pod/container logs and Kueue events."
    )

  output_file = log_query.resolve_scratch_path(args.output_file)
  if output_file:
    out_dir = os.path.dirname(os.path.abspath(output_file))
    os.makedirs(out_dir, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
      json.dump(result, f, indent=2)

  print(
      json.dumps({k: v for k, v in result.items() if k != "events"}, indent=2)
  )
  print("\n--- SUMMARY REPORT (summary_fields) ---")
  print(f"  status: {result['status']}")
  print(f"  total_events: {result['total_events']}")
  print(f"  restarts: {len(result['restarts'])}")
  print(f"  teardown: {', '.join(result['teardown']) or 'none'}")
  print(f"  windows: {len(result['windows'])}")
  for window in result["windows"]:
    print(
        f"    {window['start']} -> {window['end']}"
        f" ({', '.join(window['reasons'])})"
    )
  print(f"  truncated: {result['truncated']}")
  if output_file:
    print(f"  output_file: {output_file}")
  print("---------------------------------------")


if __name__ == "__main__":
  main()

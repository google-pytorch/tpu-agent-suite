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
"""Read a `gke_job` Job's status from the cluster, and wait for it."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any, Callable

from .. import base, jobs
from ..base import TPU_RESOURCE
from ..kubectl import KUBECTL_READ_TIMEOUT_SEC
from .gke_common import (POLL_INTERVAL_SEC, QUEUE_LABEL, is_not_found,
                         parse_time, pod_index)
from .kueue_admission import kueue_admission
from .pod_diagnostics import (failed, first_failures, image_pull_problem,
                              pod_end, termination_error)

if TYPE_CHECKING:
    from ..kubectl import Kubectl

# A Job read right after it is created can come back NotFound. A Job whose
# record is younger than FRESH_JOB_SEC is read again after each delay.
FRESH_JOB_SEC = 60
NOT_FOUND_RETRY_DELAYS_SEC = (1, 2, 4)

# `wait`'s latest poll: (status, seconds since submit, ever RUNNING).
LastPoll = tuple[base.AsynchronousExecutionResult, int, bool]


def _just_submitted(record: jobs.JobRecord | None) -> bool:
    """Whether a live record is young enough that NotFound may be a lag."""
    if record is None or record.status in jobs.TERMINAL_STATUSES:
        return False
    started = parse_time(record.start_time)
    return started is not None and time.time() - started < FRESH_JOB_SEC


def live_status_retrying_new_job(
        kube: Kubectl,
        job_id: str) -> tuple[base.AsynchronousExecutionResult, bool]:
    """Read cluster status and whether the Job should be deleted, retrying new NotFound."""
    delays = list(NOT_FOUND_RETRY_DELAYS_SEC)
    while True:
        try:
            return _live_status(kube, job_id)
        except base.ComputeConfigError as exc:
            if not (delays and is_not_found(exc)
                    and _just_submitted(jobs.JobRecord.load(job_id))):
                raise
            time.sleep(delays.pop(0))


def _container_time_bounds(
        pods: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    """Earliest workload container `startedAt` and latest `finishedAt`."""
    started: list[tuple[float, str]] = []
    finished: list[tuple[float, str]] = []
    for pod in pods:
        statuses = (pod.get("status") or {}).get("containerStatuses") or []
        targets = [cs for cs in statuses if cs.get("name") == "workload"]
        for cs in targets or statuses:
            state = cs.get("state") or {}
            active = state.get("running") or state.get("terminated") or {}
            s_stamp = active.get("startedAt")
            s_ts = parse_time(s_stamp)
            if s_stamp and s_ts is not None:
                started.append((s_ts, s_stamp))
            f_stamp = (state.get("terminated") or {}).get("finishedAt")
            f_ts = parse_time(f_stamp)
            if f_stamp and f_ts is not None:
                finished.append((f_ts, f_stamp))
    earliest = min(started, key=lambda p: p[0])[1] if started else None
    latest = max(finished, key=lambda p: p[0])[1] if finished else None
    return earliest, latest


def live_status(kube: Kubectl,
                job_id: str) -> base.AsynchronousExecutionResult:
    """The driver's `get_status` from the cluster, without the record write."""
    return _live_status(kube, job_id)[0]


def _live_status(kube: Kubectl,
                 job_id: str) -> tuple[base.AsynchronousExecutionResult, bool]:
    """Read cluster status and whether `read_and_record_status` should delete the Job."""
    job = kube.get_json(["get", "job", job_id] + kube.ns())
    spec = job.get("spec", {})
    job_status = job.get("status", {})
    details: dict[str, Any] = {"namespace": kube.namespace}
    queued = bool(job.get("metadata", {}).get("labels", {}).get(QUEUE_LABEL))

    all_pods = job_pods(kube, job_id)
    pods = current_pods(all_pods)
    live_pod = pick_live_pod(pods)
    if live_pod:
        pod_name = live_pod.get("metadata", {}).get("name")
        if pod_name:
            details["pod_name"] = pod_name
        node_name = live_pod.get("spec", {}).get("nodeName")
        if node_name:
            details["node_name"] = node_name

    start_time = job_status.get("startTime")
    end_time = job_status.get("completionTime")

    def _set_timing(
        target_pods: list[dict[str, Any]],
        *,
        finished_fallback: str | None = None,
        include_finished: bool = True,
    ) -> None:
        started, finished = _container_time_bounds(target_pods)
        if started:
            details["container_started_at"] = started
        if include_finished and (finished or finished_fallback):
            details["container_finished_at"] = finished or finished_fallback

    def _set_prior_timing(candidates: list[dict[str, Any]]) -> None:
        started = [p for p in candidates if _container_time_bounds([p])[0]]
        if started:
            _set_timing(current_pods(started), include_finished=False)

    # A multi-host Job is one pod per node, and is done when all are.
    hosts = (int(spec.get("completions") or 1)
             if spec.get("completionMode") == "Indexed" else 1)
    if hosts > 1:
        details["hosts"] = hosts

    if job_status.get("succeeded", 0) >= hosts:
        _set_timing(pods, finished_fallback=end_time)
        return (base.AsynchronousExecutionResult(
            job_id=job_id,
            status="COMPLETED",
            start_time=start_time,
            end_time=end_time,
            exit_code=0,
            details=details,
        ), False)

    if job_status.get("failed", 0):
        failed_pods = first_failures(pods)
        has_current_failure = bool(failed_pods and failed(failed_pods[0]))
        if not has_current_failure:
            # A --serve Job with backoffLimit > 0 can spawn a replacement pod
            # before status is read; fall back to all pods for the exit reason.
            failed_pods = first_failures(all_pods)
        end = pod_end(failed_pods)
        if end.pod_reason:
            details["pod_reason"] = end.pod_reason
        error = termination_error(**end._asdict())
        if hosts > 1 and failed_pods and failed(failed_pods[0]):
            # The other hosts are stopped with it; theirs isn't the failure.
            details["failed_host"] = pod_index(failed_pods[0])
            error = f"host {details['failed_host']} of {hosts}: {error}"
        # `first_failures` sorts rather than filters; exclude live replacement
        # pods and older failed attempts when falling back to `all_pods`.
        timing_pods = (pods if has_current_failure else current_pods([
            p for p in failed_pods
            if failed(p) or (p.get("status") or {}).get("phase") == "Failed"
        ]))
        _set_timing(timing_pods, finished_fallback=end_time)
        return (base.AsynchronousExecutionResult(
            job_id=job_id,
            status="FAILED",
            start_time=start_time,
            end_time=end_time,
            exit_code=end.exit_code,
            error=error,
            details=details,
        ), False)

    if spec.get("suspend"):
        refused, kueue = kueue_admission(kube, job_id, job)
        details.update(kueue)
        if kueue.get("eviction_reason"):
            # The time limit stopped it after it ran. Keep the Job for logs.
            _set_timing(pods, finished_fallback=kueue.get("evicted_at"))
            return (base.AsynchronousExecutionResult(
                job_id=job_id,
                status="FAILED",
                start_time=start_time,
                error=("The cluster stopped the Job after it ran: "
                       f"{kueue['eviction_message']}. Kueue will not "
                       "requeue it; split the work into shorter jobs or "
                       "resume from a checkpoint."),
                details=details,
            ), False)
        if refused:
            _set_timing(pods, finished_fallback=end_time)
            # Waiting won't help. `get_status` deletes the Job so it can't
            # run unwatched once the cluster is fixed or reactivated.
            if not (start_time or details.get("container_started_at")):
                details["never_started"] = True
            return (base.AsynchronousExecutionResult(
                job_id=job_id,
                status="FAILED",
                start_time=start_time,
                error=(f"Kueue will not admit the Job "
                       f"({kueue['kueue_reason']}): "
                       f"{kueue['kueue_message']}"),
                details=details,
            ), True)
        _set_prior_timing(all_pods)
        details["suspended"] = True
        details["pending_reason"] = base.PENDING_QUEUED
        if kueue.get("kueue_reason") == "Preempted":
            error = ("Kueue preempted the Job to make room for another "
                     "workload and requeued it; it runs again when quota "
                     "frees up.")
        elif kueue.get("kueue_reason") == "Deactivated":
            error = ("Job is suspended: the cluster admits work through "
                     "a queue. Kueue deactivated this Job's Workload without "
                     "a terminal reason; it stays PENDING until reactivated "
                     "or the caller's wait times out.")
        else:
            error = ("Job is suspended: the cluster admits work through "
                     "a queue and has not admitted this one. Free chips, not "
                     "configuration, is the usual cause.")
        if kueue.get("kueue_message"):
            error += f" Kueue says: {kueue['kueue_message']}"
        return (base.AsynchronousExecutionResult(
            job_id=job_id,
            status="PENDING",
            start_time=start_time,
            error=error,
            details=details,
        ), False)

    if job_status.get("active", 0):
        # `active` also counts pending pods, including ones that will never
        # schedule. Check the pod phase to tell them from running ones.
        pull_error, final = image_pull_problem(kube, pods)
        if final:
            # Still live and holding a TPU node: `get_status` deletes it.
            details["pod_reason"] = pull_error
            details["never_started"] = True
            return (base.AsynchronousExecutionResult(
                job_id=job_id,
                status="FAILED",
                start_time=start_time,
                error=f"The image could not be pulled: {pull_error}",
                details=details,
            ), True)
        phase, reason = _pod_phase(kube, job_id, pods)
        # A scheduled pod with a retrying pull: the pull is the reason.
        reason = reason or pull_error
        lag = _lagging_host(pods, hosts) if hosts > 1 else None
        if phase == "Running" and lag:
            # The leader running isn't the slice running: libtpu waits for
            # every host, so nothing has started yet.
            index, pod = lag
            details["lagging_host"] = index
            phase = "Pending"
            node = (pod or {}).get("spec", {}).get("nodeName")
            if node:
                details["node_name"] = node
            else:
                details.pop("node_name", None)
            reason = (f"host {index} of {hosts} is not running yet" +
                      (f": {_pod_phase(kube, job_id, [pod])[1]}"
                       if pod and not node else "."))
        if phase == "Pending":
            # On multi-host staggered startup (whichever host is lagging),
            # keep container_started_at unset for current pods until every
            # host is up, while still recording earlier attempts' pods.
            if lag:
                current_ids = {id(p) for p in pods}
                _set_prior_timing(
                    [p for p in all_pods if id(p) not in current_ids])
                if _container_time_bounds(pods)[0]:
                    details.setdefault("lagging_host", lag[0])
            else:
                _set_prior_timing(all_pods)
            details["pod_phase"] = phase
            if reason:
                details["pod_reason"] = reason
            # On a node: starting. Off one, with a queue: quota held but
            # no node. Without a queue: unscheduled.
            details["pending_reason"] = (base.PENDING_STARTING
                                         if "node_name" in details else
                                         base.PENDING_ADMITTED_NO_NODE if
                                         queued else base.PENDING_UNSCHEDULED)
            if not reason:
                reason = (f"Pod is on node {details['node_name']} but not yet "
                          "running: the image is still pulling or the "
                          "container is starting." if "node_name" in details
                          else "Pod is not scheduled yet: no node matches the "
                          "selector, or the chips are taken.")
            return (base.AsynchronousExecutionResult(
                job_id=job_id,
                status="PENDING",
                start_time=start_time,
                error=reason,
                details=details,
            ), False)
        _set_timing(pods, include_finished=False)
        return (base.AsynchronousExecutionResult(
            job_id=job_id,
            status="RUNNING",
            start_time=start_time,
            details=details,
        ), False)

    _set_prior_timing(all_pods)
    return (base.AsynchronousExecutionResult(
        job_id=job_id,
        status="PENDING",
        start_time=start_time,
        details=details,
    ), False)


def job_pods(kube: Kubectl, job_id: str) -> list[dict[str, Any]]:
    """The Job's pods, or an empty list if they cannot be read."""
    proc = kube.run(
        ["get", "pods"] + kube.ns() +
        ["-l", f"job-name={job_id}", "-o", "json"],
        check=False,
        timeout=KUBECTL_READ_TIMEOUT_SEC,
    )
    if proc.returncode != 0:
        return []
    try:
        return json.loads(proc.stdout).get("items", [])
    except ValueError:
        return []


def is_deleting(pod: dict[str, Any]) -> bool:
    """Return whether Kubernetes has marked `pod` for deletion."""
    return bool(pod.get("metadata", {}).get("deletionTimestamp"))


def pick_live_pod(pods: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The pod to read: Running, else Pending, else the first one.

    In a multi-host Job, the leader's (index 0), which serves and prints the
    result. Superseded pods from earlier runs are ignored.
    """
    ranked = {"Running": 0, "Pending": 1}
    return min(
        current_pods(pods),
        key=lambda p: (
            pod_index(p) not in (None, 0),
            is_deleting(p),
            ranked.get(p.get("status", {}).get("phase"), 2),
        ),
        default=None,
    )


def current_pods(pods: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The pods of the Job's latest run: the newest pod of each index.

    A pod outlives its run until it is reaped: one Kueue preempted, whose
    Job it restarts with new pods when it readmits it, or one that failed
    and was replaced. Its log is not the Job's any more.
    """
    newest: dict[int | None, dict[str, Any]] = {}
    for pod in pods:
        index = pod_index(pod)
        if index not in newest or _recency(pod) > _recency(newest[index]):
            newest[index] = pod
    return list(newest.values())


def _recency(pod: dict[str, Any]) -> tuple[float, bool, int]:
    """Created later, then not being deleted, then Running or Pending."""
    meta = pod.get("metadata", {})
    created = parse_time(meta.get("creationTimestamp")) or 0.0
    phase = pod.get("status", {}).get("phase")
    live = {"Running": 2, "Pending": 1}.get(phase, 0)
    return created, not is_deleting(pod), live


def _lagging_host(pods: list[dict[str, Any]],
                  hosts: int) -> tuple[int, dict[str, Any] | None] | None:
    """The first of `hosts` indexes with no pod Running (or done), and its pod.

    The pod is None if the index has none; the result is None when every
    host is up.
    """
    up = {
        pod_index(pod)
        for pod in pods if pod.get("status", {}).get("phase") in (
            "Running", "Succeeded") and not is_deleting(pod)
    }
    for index in range(hosts):
        if index not in up:
            pod = next((p for p in pods
                        if pod_index(p) == index and not is_deleting(p)), None)
            return index, pod
    return None


def _pod_phase(
    kube: Kubectl,
    job_id: str,
    pods: list[dict[str, Any]] | None = None,
) -> tuple[str | None, str | None]:
    """The pod's phase and, if unscheduled, the scheduler's reason."""
    pod = pick_live_pod(job_pods(kube, job_id) if pods is None else pods)
    if pod is None:
        return None, None
    status = pod.get("status", {})
    reason = None
    for cond in status.get("conditions", []):
        if cond.get("type") == "PodScheduled" and cond.get(
                "status") == "False":
            reason = cond.get("message") or cond.get("reason")
            break
    return status.get("phase"), reason


def chips_in_use(kube: Kubectl) -> tuple[list[str], int | None]:
    """Pods holding TPU chips and the chip total, or `([], None)` if unread."""
    proc = kube.run(
        ["get", "pods", "--all-namespaces", "-o", "json"],
        check=False,
    )
    if proc.returncode != 0:
        return [], None
    try:
        payload = json.loads(proc.stdout)
    except ValueError:
        return [], None

    held: list[str] = []
    total = 0
    for pod in payload.get("items", []):
        phase = pod.get("status", {}).get("phase", "")
        if phase in ("Succeeded", "Failed"):
            continue
        # Only a pod on a node holds chips. Unscheduled ones are waiting.
        if not pod.get("spec", {}).get("nodeName"):
            continue
        requested = 0
        for container in pod.get("spec", {}).get("containers", []):
            limits = container.get("resources", {}).get("limits", {})
            requested += int(limits.get(TPU_RESOURCE, 0) or 0)
        if requested:
            meta = pod.get("metadata", {})
            held.append(f"{meta.get('namespace')}/{meta.get('name')}")
            total += requested
    return held, total


def wait(
        get_status: Callable[[str], base.AsynchronousExecutionResult],
        job_id: str, timeout: int,
        on_poll: Callable[[LastPoll],
                          None]) -> base.AsynchronousExecutionResult:
    """Poll until the Job settles, or return its last state at timeout.

    Polls instead of `kubectl wait` so a failure returns at once.
    `timeout` counts from when the pod starts running. Queue time gets
    its own `timeout` budget. Each poll goes to `on_poll` as a `LastPoll`.
    """
    submitted = time.monotonic()
    running_since: float | None = None
    wait_since = submitted
    ran_sec = 0.0
    queued_sec = 0.0
    ever_ran = False
    status = get_status(job_id)
    while status.status in ("PENDING", "RUNNING"):
        now = time.monotonic()
        if status.status == "RUNNING":
            if running_since is None:
                queued_sec += now - wait_since
                running_since = now
                ever_ran = True
            elapsed = ran_sec + (now - running_since)
        else:
            if running_since is not None and status.details.get("suspended"):
                # Kueue preempted and requeued a running Job: bank its run
                # time and start a fresh queue-wait budget until re-admitted.
                ran_sec += now - running_since
                running_since = None
                wait_since = now
            elapsed = (ran_sec + (now - running_since)
                       if running_since is not None else now - wait_since)
        on_poll((status, round(now - submitted), ever_ran))
        if elapsed >= timeout:
            total_queued = (queued_sec if running_since is not None else
                            queued_sec + (now - wait_since))
            return _timed_out(job_id,
                              status,
                              timeout,
                              total_queued,
                              ever_ran,
                              is_running=(running_since is not None),
                              ran_sec=ran_sec)
        time.sleep(POLL_INTERVAL_SEC)
        status = get_status(job_id)
    return status


def _timed_out(job_id: str,
               status: base.AsynchronousExecutionResult,
               timeout: int,
               queued: float,
               started: bool,
               *,
               is_running: bool = True,
               ran_sec: float = 0.0) -> base.AsynchronousExecutionResult:
    """Mark `status` timed out, noting queue time and whether it ran."""
    status.details["timed_out_after_sec"] = timeout
    status.details["queued_sec"] = round(queued)
    if started and is_running:
        message = (f"Job {job_id} was still {status.status} after "
                   f"running for {timeout}s. It had also waited "
                   f"{round(queued)}s in the queue, which does not count "
                   "toward --timeout.")
    elif started:
        message = (f"Job {job_id} was still {status.status} after "
                   f"waiting {timeout}s in the queue (it had previously run "
                   f"for {round(ran_sec)}s; total queued {round(queued)}s).")
    else:
        # No container ran: `run` and `read_logs` skip the pod.
        status.details["never_started"] = True
        message = (f"Job {job_id} was still {status.status} after "
                   f"waiting {timeout}s in the queue. It never ran, so "
                   "no work was lost.")
    status.error = (f"{message} {status.error}" if status.error else message)
    return status


def killed_message(job_id: str, last_poll: LastPoll | None) -> str:
    """One line for a `run` killed from outside, from its last poll."""
    if last_poll is None:
        return (f"gke_job: stopped before Job {job_id}'s first status "
                "read; deleting it.")
    status, since, ever_ran = last_poll
    why = f" {status.error.rstrip('.')}." if status.error else ""
    tail = ("Logs so far are saved for `job logs` if the pod can still be "
            "read." if ever_ran else
            "Nothing ran. A resubmit would wait the same way; check "
            "`compute inspect` first.")
    return (f"gke_job: stopped while Job {job_id} was {status.status}, "
            f"{since}s after submission; deleting it.{why} {tail}")

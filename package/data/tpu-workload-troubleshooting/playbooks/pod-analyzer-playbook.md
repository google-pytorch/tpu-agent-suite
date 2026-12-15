---
title: Pod Analyzer Playbook
type: playbook
internal_only: false
tags: [tpu, pathways, triage, methodology, scheduling]
created: 2026-07-16
updated: 2026-11-11
contested: false
contradictions: []
---


# Pod Analyzer Playbook (2-Stage Workload Verification)

## Overview

When troubleshooting multi-pod ML workloads (e.g., 2x7k / 14,336-chip JobSets),
automated agents and engineers must execute this **2-Stage Pod Lifecycle &
Scheduling SOP** before inspecting application code, framework barriers, or TPU
hardware execution halts (`TPU_EXECUTE_ERROR`). A single pod stuck in scheduling
or image pull backoff prevents collective barrier synchronization, causing
running pods to time out downstream.

The primary tool for executing this check is our dedicated Python utility via
the pod-analyzer action:

```bash
python3 tools/scripts/pull_and_format_logs.py --pod_analyzer_mode --workload_name <workload_name> --project_id <project_id> --output_file <output_path>
```

--------------------------------------------------------------------------------

## 2-Stage Decision Flowchart

```mermaid
graph TD
    Start([Execute pod-analyzer on Target Workload]) --> S1{Stage 1: All Pods Scheduled?}
    S1 -->|No| S1a[Stage 1a: Inspect Kueue Admission vs Kube-Scheduler]
    S1 -->|Yes| S2{Stage 2: All Pods Running?}
    S2 -->|No| S2a[Stage 2a: Inspect Kubelet ImagePull & Volume Mount Stalls]
    S2 -->|Yes| Done([All Pods Scheduled & Running - Pivot to Application/Hardware Debugging])

    S1a --> S1_Kueue[Kueue: QuotaReserved / Inadmissible / WorkloadEvicted]
    S1a --> S1_Sched[Scheduler: FailedScheduling / UntoleratedTaint / Insufficient TPU]

    S2a --> S2_Pull[ImagePull: reason='BackOff' / ErrImagePull / dial tcp i/o timeout]
    S2a --> S2_Mount[VolumeMount: FailedMount / RBAC forbidden / ConfigMap timeout]
    S2a --> S2_CSI[CSI Sidecar: gke-gcsfuse-sidecar initialization stall]
```

--------------------------------------------------------------------------------

## Stage 1: Verify All Pods Are Scheduled

Check if all requested global replicas successfully scheduled onto nodes. If any
pods failed to schedule, `pod-analyzer` returns
`status: POD_SCHEDULING_OR_ADMISSION_FAILURE`.

### Stage 1a: Triage Admission vs Placement

1.  **Kueue Admission Blocks**: Look for `QuotaReserved`, `Inadmissible`, or
    `WorkloadEvicted`. Verify ClusterQueue quota and resource limits
    (`[[get-cluster-queues]]`).
2.  **Kube-Scheduler Placement Blocks**: Look for `FailedScheduling`
    (`Insufficient cpu/memory/tpu`), `UntoleratedTaint`, or node
    affinity/selector mismatches (`[[get-nodes-taints]]`).

--------------------------------------------------------------------------------

## Stage 2: Verify All Pods Are Running

If 100% of pods scheduled, verify that all pods transitioned cleanly from
`ContainerCreating` to `Running`. If any pods stalled or entered backoff loops,
`pod-analyzer` returns `status: POD_STARTUP_OR_INITIALIZATION_FAILURE`.

### Stage 2a: Triage Startup & Initialization Errors (Cloud Logging `--order asc` Gotchas)

1.  **Image Pull Failures (`reason: "BackOff"` / `"ImagePullBackOff"` /
    `"ErrImagePull"`)**: In GKE and Cloud Logging, Kubelet logs container pull
    backoffs under `jsonPayload.reason: "BackOff"` or `"Failed"` with message
    `Back-off pulling image...`. Because containers in `ImagePullBackOff` or
    `ErrImagePull` never start, their container logs are completely empty—do not
    look for the root cause in application logs. Instead, follow these 3 steps
    in order:

    1.  Read the exact pull error in the pod events (`--action=pod-events` in
        [[debug-workload-script]], [[pod-analyzer]], or `kubectl describe pod`):
        distinguish a missing tag/manifest (`manifest unknown`, `not found`), an
        IAM permission error, or a network timeout (e.g. during 14,336-chip
        bursts when simultaneous pulls saturate Cloud NAT / registry TCP tables
        with `dial tcp ... i/o timeout`). Note two gotchas:

        -   If `pod-analyzer` returns `ALL_PODS_SCHEDULED_AND_RUNNING` when **0
            events** were returned, verify raw pod status and `pod-events`
            directly before concluding pods are healthy.

        -   On `pathways-head` pods using GKE native sidecars (`initContainers`
            with `restartPolicy: Always`), `Init:ImagePullBackOff` on an earlier
            container (such as a nonexistent `pathways-proxy` tag) starts
            sequentially and can mask bad image tags on later containers.

    2.  For a missing tag or manifest, list the published tags in Artifact
        Registry (`gcloud artifacts docker tags list <repository>/<image>` or
        `gcloud artifacts docker images list <repository>`; for example,
        `colocated_python_server:jax-0.5.1` was never published—use
        `jax-0.5.3`).

    3.  Switch to a published tag matching the workload's JAX version
        (`jax-0.x.y`), or grant the node service account pull permissions on the
        repository if the error is `403 Forbidden` / permission denied.
2.  **Volume Mount & RBAC Failures (`FailedMount`)**: During massive pod
    assignment bursts, `NodeAuthorizer` object relationship graph propagation
    lag causes Kubelet to log `serviceaccounts "default" is forbidden... no
    relationship found between node and this object` and
    `persistentvolumeclaims ... is forbidden`.
3.  **Ascending Order Requirement**: All manual or automated verification
    queries must enforce `--order asc` from job submission so early startup
    stalls are not truncated by downstream teardown noise (`Killing` /
    `EXIT_CODE=143`).

--------------------------------------------------------------------------------

## Connections

-   **Workflows**:
    -   [[k8s-workload-verification]]
-   **Actions**:
    -   [[pod-analyzer]]
-   **Playbooks**:
    -   [[pathways-debugging-principles]]
    -   [[workload-disruption-orchestration]]
-   **Tools**:
    -   [[debug-workload-script]]

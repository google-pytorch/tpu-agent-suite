---
title: debug_workload Script
description: Pathways on Cloud GKE log query builder and diagnostic reference covering 13 action modes (preflight, errors, summary, user-workload, proxy, pathways-rm, workers, colocated-python-sidecar, pod-events, node-ooms, interruptions, neighbors, elastic) and multi-kind workload targets (JobSet, LeaderWorkerSet, Job, bare pods).
type: tool
internal_only: false
tags:
- tpu
- pathways
- training
- inference
- gke
- triage
created: 2026-05-13
updated: 2026-11-11
---


## Overview

The `debug_workload` script (`scripts/debug_workload.py` in the public
`pathways-workload` skill) is a Cloud Logging query builder and CLI helper for
troubleshooting Pathways on Cloud GKE workloads across `JobSet`,
`LeaderWorkerSet` (`LWS`), `PathwaysJob`, plain `Job`, and bare pod deployments.
Agents locate and execute these queries in two ways depending on the runtime
environment:

1.  **Standalone `pathways-workload` skill**: invoked directly as
    `python3 scripts/debug_workload.py`.
2.  **Inside the Debug Wiki (`_wiki/`)**: where
    `_agents/scripts/boundary_gate.py` scopes execution to the wiki directory,
    all 13 `debug_workload` action modes and flags
    (`--workload=jobset|lws|job|pod:<name>`, `--container_role`,
    `--first_per_pod`, `neighbors`, `node-ooms`, etc.) are built directly into
    `_wiki/tools/scripts/pull_and_format_logs.py`,
    `_wiki/tools/scripts/validate_workload.py`, and
    `_wiki/tools/scripts/log_query.py`, and are invoked by the agent via
    `python3 _wiki/tools/scripts/python_glue_runner.py <action>`
    ([[query-workload-logs]], [[query-crash-signatures]],
    [[query-node-health-events]], [[query-vm-termination-events]], and
    [[validate-workload]]).

## Usage & Commands

### Workload Target Flags (`_KIND_LABELS`)

Cloud Logging stores Kubernetes pod label keys with `.` replaced by `_`. Select
the flag matching the object that created the workload's pods:

Workload Kind                            | Flag / Shorthand                                    | Cloud Logging Pod Selector
:--------------------------------------- | :-------------------------------------------------- | :-------------------------
**JobSet** (training, XPK)               | `--jobset_name=<name>` (`--workload=jobset:<name>`) | `labels."k8s-pod/jobset_sigs_k8s_io/jobset-name"="<name>"`
**LeaderWorkerSet** (Pathways inference) | `--lws_name=<name>` (`--workload=lws:<name>`)       | `labels."k8s-pod/leaderworkerset_sigs_k8s_io/name"="<name>"`
**Plain Job** (not part of a JobSet)     | `--job_name=<name>` (`--workload=job:<name>`)       | `labels."k8s-pod/batch_kubernetes_io/job-name"="<name>"`
**Bare Pods / Custom Controller**        | `--pod_prefix=<prefix>` (`--workload=pod:<prefix>`) | `resource.labels.pod_name:"<prefix>"`

-   **Split Deployments (`--workload` repeatable):** When the JAX client or IFRT
    proxy runs in its own Kubernetes `Job` alongside a Pathways `JobSet`, pass
    both targets:
    `--workload=jobset:<jobset_name> --workload=job:<client_job_name>`.
-   **Custom Colocated Python Sidecar (`--sidecar_container`):** Defaults to
    `colocated-python-sidecar`. Pass `--sidecar_container=<name>` when the
    worker pod uses a custom sidecar container name (which also excludes that
    container from `user-workload` queries).

### Time Window, Ordering & Cascade Filtering Flags

-   `--start_time`, `--end_time`, `--duration` (`30s`, `30m`, `1h`, `1h30m`):
    Always bound queries to `[issue_time - 30m, issue_time + 30m]`
    (`--duration=1h`).
-   `--order=asc|desc`: Defaults to `asc` to surface the earliest error; use
    `desc` to find the latest completed step or progress marker.
-   `--extra_terms=<term>` (repeatable) and
    `--min_severity=DEFAULT|WARNING|ERROR`: OR-ed with built-in terms on
    `errors`, `user-workload`, `proxy`, `pathways-rm`, and `workers`.
-   `--first_per_pod=<N>` and `--fetch_limit=<M>` (default `1000`): Keeps the
    first `N` matching entries plus the **last** matching entry per
    `(pod_name, container_name)` so cascades across hundreds of pods do not hide
    later pods or a pod's final fatal line.
-   `--node_names=<node1>,<node2>`: Explicit GKE node names for `node-ooms` and
    `neighbors` (auto-discovered from `Scheduled` pod events over a 24h lookback
    when omitted, queried in batches of up to 200 nodes).

## Troubleshooting Scenarios: 13 `--action` Modes & Wiki Action Mapping

| `--action` Mode                | What It Queries in Cloud Logging                                | Equivalent Wiki Action / Workflow |
| :----------------------------- | :-------------------------------------------------------------- | :-------------------------------- |
| **`preflight`** | Checks `roles/logging.viewer` permission, warns if `start_time` > 30 days old, verifies cluster container logs exist, and probes each target for container logs vs pod events. | [[validate-workload]], Manage Access Approval |
| **`errors`** | Ascending crash and fatal-error sweep across all workload containers (`SIGSEGV`, `SIGABRT`, `SIGBUS`, `SIGILL`, `SIGFPE`, `Check failed`, `RET_CHECK failure`, `Raising signal`, `Fatal Python error`, `Traceback (most recent call last)`, `terminate called`, `OOMKilled`, `Killed process`, `Memory cgroup out of memory`, `Check failure stack trace`, `Unknown command line flag`, `Address already in use`, `incarnation ID mismatch`, `PermissionDenied`, `403 Forbidden`). | [[query-crash-signatures]] |
| **`summary`** | Kubernetes cluster events (`jsonPayload.involvedObject.name`) and controller manager logs in `jobset-system` or `lws-system`. | [[get-jobset-events]], [[get-system-pods]], [[locate-disruption-windows]] |
| **`user-workload`** | User Python container logs (excluding `pathways-rm`, `pathways-proxy`, `pathways-worker`, and `sidecar_container`): step progress (`completed step`, `Final goodput`, `Restoring checkpoint`, `commit_success`), Orbax `Dict key mismatch` / `zarr`, `step-timebomb`, `RemoteIterator`, `JaxRuntimeError`, `Unable to initialize backend`, `RESOURCE_EXHAUSTED`, plus crash terms. | [[query-workload-logs]] |
| **`proxy`** | `container_name="pathways-proxy"`: `IFRT proxy server started`, `IFRT proxy server was terminated`, `Starting new IFRT session`, `Connection refused`, `not yet heard from`, `Build label`, `Still waiting to acquire semaphore`, `GOAWAY`, plus crash terms. | [[check-proxy-readiness]], [[query-workload-logs]] |
| **`pathways-rm`** | `container_name="pathways-rm"`: `Build label` (restarts), `Pathways Server serving on`, `now ready`, `slice ready`, `New slice available`, `Sufficient slices active`, `Setting new slice event`, `remaining assignable`, `reason: "Job cancelled due to`, `expected topology`, `Newly added slice topology`, plus crash terms. | [[check-rm-readiness]], [[query-workload-logs]] |
| **`workers`** | `container_name="pathways-worker"` (filtered to `labels."k8s-pod/batch_kubernetes_io/job-completion-index"="0"` for `jobset`/`job`; all workers for `lws`/`pod`): `The host that have no TPU program running:`, `Megascale hang detected`, `Megascale detects a hang`, `HANG_DETECTED`, `FAILED_PRECONDITION`, `JaxRuntimeError`, `Recv completion error`, plus crash terms. | [[query-workload-logs]], [[extract-culprit-hosts]] |
| **`colocated-python-sidecar`** | `container_name="<sidecar_container>"` logs on TPU worker pods (`Registering remote Python CPU backend`, `Installed shared memory allocator for remote Python`, sidecar exceptions). | [[query-workload-logs]] |
| **`pod-events`** | `k8s_pod` `log_id("events")` excluding routine `Pulling`, `Pulled`, `Created`, `Started`, and `Scheduled` events (retains `Killing`, `BackOff`, `OOMKilling`, `Evicted`, `FailedScheduling`, `Preempted`, `Unhealthy`, `FailedMount`). | [[pod-analyzer]], [[query-workload-logs]] |
| **`node-ooms`** | `k8s_node` (`OOMKilling`, `SystemOOM`, `Memory cgroup out of memory`, `Out of memory`, `oom_reaper`, `oom-kill`) and `gce_instance` `serialconsole.googleapis.com/serial_port_1_output` (`Memory cgroup out of memory`) scoped to the workload's nodes. | [[query-node-health-events]], [[tpu-coordinator-oom]] |
| **`interruptions`** | `gke_nodepool`, `k8s_node` (`NodeNotReady`, `Rebooted`, `NodeShutdown`, `TerminationEvent`, `PreemptionEvent`, `MaintenanceEvent`), and `gce_instance` `system_event` (`compute.instances.preempted`, `hostError`, `automaticRestart`, `terminateOnHostMaintenance`). | [[query-vm-termination-events]], [[query-node-health-events]] |
| **`neighbors`** | Lists all `namespace/pod/container` combinations that logged on the workload's nodes (`labels."compute.googleapis.com/resource_name"`), marking non-workload pods with `*` to expose `hostNetwork` port conflicts and custom sidecar names. | [[resolve-workload-nodes]], [[query-workload-logs]] |
| **`elastic`** | Rebuilds elastic slice loss, snapshot, and checkpoint restore timelines across the JAX client, `pathways-rm`, and `pathways-proxy` (`Slices Now Ready`, `placed -> unplaced`, `Unassigning`, `Elastic attempt`, `New slices found`, `in-memory snapshot`, `Falling back to persistent checkpoint`, `Restoring`, `Resuming`, `commit_success`, `completed step`). | [[elastic-vs-permanent-failure]], [[query-workload-logs]] |

## Connections

-   **Workflows**:
    -   [[pathways-cluster-readiness]]
    -   [[pathways-debugging-playbook]]
-   **Actions**:
    -   [[check-proxy-readiness]]
    -   [[check-rm-readiness]]
    -   [[extract-culprit-hosts]]
    -   [[pod-analyzer]]
    -   [[query-crash-signatures]]
    -   [[query-node-health-events]]
    -   [[query-vm-termination-events]]
    -   [[query-workload-logs]]
    -   [[resolve-workload-nodes]]
    -   [[validate-workload]]
-   **Playbooks**:
    -   [[elastic-vs-permanent-failure]]
    -   [[pathways-debugging-principles]]
-   **Symptoms**:
    -   [[ifrt-proxy-terminated]]
    -   [[proxy-connection-failed]]
    -   [[tpu-coordinator-oom]]
-   **Concepts**:
    -   [[pathways]]
    -   [[pathways-sidecar]]

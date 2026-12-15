---
title: False Preemption Signal (SIGTERM reported as preemption)
description: Pathways RM and containers report any SIGTERM (SIGTERM received by PID 1, eviction, kubelet sidecar stop, or JobSet teardown after a worker/head crash or OOM) as a preemption notification.
type: symptom
internal_only: false
tags: [tpu, pathways, training, triage, scheduling]
created: 2026-09-02
updated: 2026-11-11
---


# False Preemption Signal (SIGTERM reported as preemption)

## Symptom signature

The Pathways resource manager (RM) and containers report *any* `SIGTERM` as a
preemption or shutdown signal. All of these appear for an ordinary `SIGTERM` and
are **not** independent evidence of GCE preemption:

```
SIGTERM received by PID 1
Got SIGTERM signal, forwarding to Pathways as a preemption notification
Resource manager is being preempted. Shutting down at ...
exit_type: EXIT_TYPE_QUICKLY_DURING_PREEMPTION
reason: "Received SIGTERM in cloud environment, forwarding as a preemption notification
         with death time constructed from command-line argument."
Removing job ... because: Received SIGTERM in cloud environment, forwarding as a preemption notification...
```

Read the wording as "something sent SIGTERM", nothing more. The project audit
log usually holds dozens of unrelated preemptions, which reinforces the wrong
reading.

## Triage

Both checks must pass before recording a preemption.

1.  **Ordering.** Real preemption: infrastructure signal first, then the app
    shuts down. Artifact: the app exits on its own (or a worker/head container
    crashes or OOMs), kubelet or the JobSet controller stops the remaining
    containers/pods, and then the RM prints preemption wording. Example
    (artifact):

    ```
    08:50:45  jax-tpu   XPK End ... EXIT_CODE=1        <- application already gone
    08:50:46  kubelet   Killing: Stopping container pathways-rm / pathways-proxy
    08:51:16  pathways-rm  "Resource manager is being preempted"
    ```

    Kubelet stopping only the *sidecars* means the main container had already
    exited.

2.  **Node-scoped audit (`--action=interruptions`).** Require a
    `compute.instances.preempted`,
    `compute.instances.terminateOnHostMaintenance`,
    `compute.instances.hostError`, or `k8s_node` `PreemptionEvent` /
    `MaintenanceEvent` / `NodeShutdown` on one of **this workload's own nodes**:
    [[resolve-workload-nodes]], then [[query-vm-termination-events]] with its
    `node_filter_clause` (or `--action=interruptions` in
    [[debug-workload-script]]). One 2-hour window: node-scoped **0** events;
    unscoped **111** (76 `preempted`, 32 `repair.recreateInstance`, 3
    `terminateOnHostMaintenance`), all from other workloads.

3.  **Eviction & Pod Event Check (`--action=pod-events`).** Kubelet eviction
    also sends SIGTERM and nothing in the signal tells it apart. Before writing
    `VM termination`, `SIGTERM` or `preempted` as a cause:

    ```bash
    kubectl get events --field-selector reason=Evicted
    # or, in Cloud Logging (--action=pod-events)
    "Evicted" OR "ephemeral-storage" OR "DiskPressure" OR "The node was low on resource"
    ```

    Eviction is node resource pressure (often ephemeral storage). An evicted pod
    dies too fast to print an exit code, so a missing exit code plus SIGTERM
    wording points at eviction ([[missing-exit-codes-eviction]]).

4.  **Trace Upstream Worker Failure or Head Container OOM
    (`SIGTERM received by PID 1`).** If no infrastructure event explains the
    `SIGTERM`:

    -   Check whether a container on the head pod (`jax-tpu`, `pathways-proxy`,
        or `pathways-rm`) was OOM-killed in the host kernel or GCE serial
        console (`--action=node-ooms` / [[query-node-health-events]], searching
        `oom-kill` on `serialconsole.googleapis.com/serial_port_1_output`).
        Ensure head containers have at least **JAX Client `100 GiB` /
        `16 CPU`**, **Pathways Proxy `100 GiB` / `16 CPU`**, and **RM `32 GiB` /
        `16 CPU`** ([[tpu-coordinator-oom]]).
    -   Otherwise, trace back from `user-workload` (time of last completed step
        or first error) -> `pathways-rm` (first slice leaving ready state or
        `Job cancelled due to ...`) -> `pathways-worker` (`--action=workers`
        with `--min_severity=WARNING`) to find the first TPU worker that failed.

5.  **XPK `--max-slice-restarts` Exhausted:** If `pathwaysutils` elastic manager
    logs healthy slice-loss waiting (e.g.,
    `1/2 slices available. Wanting at least 2/2`) right before the JobSet sends
    `SIGTERM` (`EXIT_CODE=143`), check `PathwaysJob workers.maxSliceRestarts` /
    XPK `--max-slice-restarts` (historically defaulted to `1`, later raised to
    `100`). `terminationGracePeriodSeconds` is unrelated—pass a larger
    `--max-slice-restarts`.

6.  **Defrag `SIGTERM` Native-Sidecar In-Place Restart Wedge:** If node
    defragmentation `SIGTERM` kills a worker and `pathways-rm` /
    `pathways-proxy` (`initContainers` with `restartPolicy=Always`) restart
    in-place with fresh empty state while the main JAX / serving container
    remains up, client array reads wedge forever on
    `_single_device_array_to_np_array_did_copy`. Mitigate with
    `--num_elastic_slices=<N>` on `pathways-proxy` or use LeaderWorkerSet (LWS)
    whole-workload restart.

## Routing

-   App or worker died first: the wording is noise; find what killed the app or
    worker ([[pathways-debugging-principles]], [[sigill-worker-kill]]).
-   Head or worker host OOM: [[tpu-coordinator-oom]].
-   Eviction found: [[missing-exit-codes-eviction]].

## Connections

-   **Actions**:
    -   [[query-node-health-events]]
    -   [[query-vm-termination-events]]
    -   [[resolve-workload-nodes]]
-   **Playbooks**:
    -   [[pathways-debugging-principles]]
    -   [[workload-disruption-orchestration]]
-   **Symptoms**:
    -   [[missing-exit-codes-eviction]]
    -   [[sigill-worker-kill]]
    -   [[tpu-coordinator-oom]]
-   **Tools**:
    -   [[debug-workload-script]]

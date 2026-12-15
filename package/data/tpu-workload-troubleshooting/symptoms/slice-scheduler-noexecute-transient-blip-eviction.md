---
title: "Slice-Scheduler 5s NoExecute Whole-Slice Eviction on Transient Node NotReady Blip"
description: "A single node's ~10-11s Ready=False (KubeletNotReady / anetd CiliumNode fatal crash) blip on TPU7x dynamic slicing causes slice-scheduler to evict an entire multi-cube slice after --reschedule-unhealthy-delay (5s default), ignoring 300s pod NoExecute tolerationSeconds and logging only the cube partitionTree without the offending nodeName."
type: symptom
internal_only: false
tags:
- tpu
- ironwood
- gke
- kubernetes
- networking
- scheduling
- triage
created: 2026-11-03
updated: 2026-11-03
---


# Slice-Scheduler 5s NoExecute Whole-Slice Eviction on Transient Node NotReady Blip

## Overview

On TPU7x dynamic slicing (`slice-scheduler` running with
`--enable-taint-filtering`), a single node's transient ~10–11s `Ready=False`
(`KubeletNotReady`) blip causes `slice-scheduler` to mark an entire multi-cube
slice (e.g., 40 `4x4x4` cubes / 640 nodes / 2,560 chips) for eviction after
`--reschedule-unhealthy-delay` (`5s` default), ignoring the workload pods'
`300s` `NoExecute` `tolerationSeconds` for `node.kubernetes.io/not-ready` and
`node.kubernetes.io/unreachable`.

This failure mode operates as a two-layer compound trigger + amplifier:

1.  **Layer 1 (Trigger — GKE 1.35 `anetd` In-Place Crash on Startup Label
    Churn)**: Within `2-7s` of a large multi-cube slice starting up,
    `evictability-monitor` sets `UninterruptiblePodPresent=True` and
    `node-lifecycle-controller` applies back-to-back label patches on each
    `Node` (`npd-uninterruptible-include` unlabeling and
    `npd-uninterruptible-exclude` setting
    `cloud.google.com/gke-upgrade-excluded=true`). When `cilium-agent`
    (`kube-system/anetd-*`, `cilium:v1.18.7-gke1.35-gke.3`) attempts to sync
    those `Node` label updates onto its `CiliumNode` custom resource via
    `kube-apiserver` (`updateCiliumNodeResource` in
    `pkg/nodediscovery/nodediscovery.go:268-275`), it only retries
    `409 Conflict` (`k8serrors.IsConflict(err)`) and calls
    `logging.Fatal("Unable to update CiliumNode resource")` on any transient
    apiserver error (`code = Unavailable` keepalive timeout or
    `code = Unknown`). While `kubelet` restarts `cilium-agent` in-place
    (~11–14s), `/var/run/cilium/cilium.sock` is unavailable, causing GKE 1.35's
    2s CNI Status API check (`DaemonHealthzFailed`) to mark the node
    `Ready=False` (`KubeletNotReady`) for **11s**. Because `kubelet` actively
    posts `Ready=False` (rather than stopping heartbeats into `Ready=Unknown`),
    `node-lifecycle-controller` applies `0s` grace period
    (`--node-monitor-grace-period=50s` only applies to `Ready=Unknown`), adding
    `node.kubernetes.io/not-ready:NoSchedule` in `~1.0s` and
    `node.kubernetes.io/not-ready:NoExecute` on the next
    `--node-monitor-period=5s` poll tick (`~3.5s`).
2.  **Layer 2 (Amplifier — `slice-scheduler` 5s Whole-Slice Eviction &
    Observability Blind Spot)**: `partition-tree` mirrors
    `node.kubernetes.io/not-ready:NoExecute` onto the leaf `2x2x1` partition,
    and `PartitionCache.buildNodeTree` (`partition_cache.go:382`) unions leaf
    taints up to the root `4x4x4` cube partition.
    `requeueSlicesOnNoExecutePartitions` (`taint.go:74`) requeues the slice
    after `--reschedule-unhealthy-delay` (`5s` default), and
    `markSliceForEviction` (`taint.go:201`) stamps
    `cloud.google.com/evict-pods: "true"` (`taint.go:192`) at `+5s` (`~8s` into
    the 11s blip). Once `cloud.google.com/evict-pods: "true"` is stamped,
    `PodReconciler` irreversibly drains all 640 pods even though the node
    recovers to `Ready=True` (`KubeletReady`) just `3s` later. Furthermore,
    `taint.go:74` and `taint.go:201` only log the root cube `partitionTree` name
    (e.g., `p1b1-sb142-4x4x4-00`) and root cube `partitionIds`, omitting the
    offending leaf `partitionId`, Kubernetes `nodeName`, and taint `key:effect`.

## Log Signatures

1.  **`slice-scheduler` (`slice-controller-system` namespace) — 5s Requeue to
    Whole-Slice Eviction**:

    ```text
    INFO    Requeued slice holding a NoExecute partition    {"controller": "slice", "namespace": "default", "name": "train-c2560-v3-slice-0", "partitionTree": "p1b1-sb142-4x4x4-00", "requeueAfter": "5s"}
    ... (+5.0s later) ...
    INFO    Marked slice for eviction    {"controller": "slice", "namespace": "default", "name": "train-c2560-v3-slice-0", "partitionTree": "p1b1-sb142-4x4x4-00", "partitionIds": ["..."]}
    ```

    Followed immediately by `PodReconciler` evicting all workload pods across
    the slice because label `cloud.google.com/evict-pods: "true"` is stamped on
    the `Slice`.

2.  **`kube-apiserver` Audit Logs & Node Events on 1 of the 16 Nodes in
    `<partitionTree>`**:

    *   `NodeNotReady` (`KubeletNotReady`):

        ```text
        container runtime network not ready: NetworkReady=false reason:DaemonHealthzFailed message:Get "http://localhost/healthz": dial unix /var/run/cilium/cilium.sock: connect: no such file or directory
        ```

        (or `connect: connection refused`)
    *   `node-controller` taint patches (`cloudaudit.googleapis.com/activity`
        `io.k8s.core.v1.nodes.patch`):

        *   `+1.0s`: `node.kubernetes.io/not-ready:NoSchedule` added
        *   `+3.5s`: `node.kubernetes.io/not-ready:NoExecute` added
    *   `+11.3s`: `NodeReady` (`KubeletReady`) restored and `not-ready` taints
        removed.

3.  **`kube-system/anetd-*` (`cilium-agent`) Container Logs on the Offending
    Node**:

    ```text
    level=fatal msg="Unable to update CiliumNode resource" error="failed to update CiliumNode: rpc error: code = Unavailable desc = keepalive ping failed to receive ACK within timeout" subsys=nodediscovery
    ```

    or:

    ```text
    level=fatal msg="Unable to update CiliumNode resource" error="failed to update CiliumNode: rpc error: code = Unknown desc = Unknown Error." subsys=nodediscovery
    ```

    preceded `2-7s` earlier by `UninterruptiblePodPresent=True` and
    `node-lifecycle-controller` node label events (`K8sNodeUnlabel`
    `npd-uninterruptible-include`, `K8sNodeLabel` `npd-uninterruptible-exclude`:
    `cloud.google.com/gke-upgrade-excluded=true`).

## Verification Steps

1.  **Locate the `slice-scheduler` Eviction and Extract `<partitionTree>`**:
    Query `slice-controller-system` (`slice-scheduler`) container logs
    ([[query-workload-logs]] or [[get-slices]]) around the workload teardown
    timestamp for `"Requeued slice holding a NoExecute partition"` and
    `"Marked slice for eviction"`. Record the `partitionTree` cube / node-pool
    name (e.g., `p1b1-sb142-4x4x4-00`) and the exact `"Requeued slice"`
    timestamp $T_0$.
2.  **Isolate the Offending Node Inside `<partitionTree>`**: Because
    `slice-scheduler` omits the offending `nodeName` in `taint.go:74` and
    `taint.go:201`, query `k8s_node` health events
    ([[query-node-health-events]]) or `cloudaudit.googleapis.com/activity` node
    taint patches scoped to the 16 nodes in `<partitionTree>`
    (`resource.labels.node_name:"gke-tpu-"`) within $[T_0 - 15\text{s}, T_0 +
    15\text{s}]$ to find the single node that transitioned `NodeNotReady`
    (`DaemonHealthzFailed` on `/var/run/cilium/cilium.sock`) ->
    `node.kubernetes.io/not-ready:NoExecute` -> `NodeReady` (~11s total blip).
3.  **Verify `anetd` In-Place Fatal Crash and Rule Out Hardware / VM Faults**:
    *   Query `kube-system/anetd-*` (`cilium-agent`) container logs on that node
        for `level=fatal msg="Unable to update CiliumNode resource"`
        (`subsys=nodediscovery`) and confirm the container restarted in-place
        (`restartCount` incremented, 0 DaemonSet pod delete/create events).
    *   Check [[query-vm-termination-events]] and node conditions/labels to
        verify `bootID` is unchanged (no VM reboot), `NPDTpuHalFatal=False`, and
        all `cloud.google.com/gke-tpu-partition-*-state` labels (`2x2x1` through
        `4x4x4`) remained `HEALTHY`.

## Playbooks & Root Causes

*   **Attribution & Node Replacement Rule (Do NOT Node Replacement or R&R)**:
    *   Following [[rca-invariants]] and Tpu7X Cube Machine Health, attribute
        `culprit_host` to the single node in `<partitionTree>` (e.g.,
        `gke-tpu-pool142-node01`) that suffered the `anetd` `CiliumNode` fatal
        crash and `11s` `NodeNotReady` blip — never to workload code or
        worker 0.
    *   **Do NOT isolate, cordon, or R&R the node** (`isolate_recommended: []`):
        the TPU chips, ICI links, and VM are healthy, and the transient
        `NotReady` blip was caused by a GKE 1.35 `cilium-agent` control-plane
        crash during startup label churn.
*   **GKE / Cilium Fix (`cilium/cilium#44526`)**:
    *   Upgrade GKE node pools from `1.35` to **`1.36.0-gke.4447000+` /
        `1.36.2+`** (`cilium:v1.19.4-gke1.36-gke.3+`, available across `STABLE`,
        `REGULAR`, `EXTENDED`, and `RAPID`) or **`1.37`**, or apply a GKE `1.35`
        patch containing upstream `cilium/cilium#44526` (`21550ac67a` / `v1.18`
        backport `60a0e8eb87`) + `f52ebc5d77`, which retries
        `updateCiliumNodeResource` up to `maxRetryCount = 10` times (`500ms`
        backoff) on all apiserver errors instead of calling `logging.Fatal`.
*   **`slice-scheduler` Mitigation**:
    *   Increase `--reschedule-unhealthy-delay` from `5s` to `>= 60s` (or `300s`
        to match pod `NoExecute` `tolerationSeconds` for
        `node.kubernetes.io/not-ready` and `node.kubernetes.io/unreachable`) so
        a 10–15s in-place `anetd` restart heals before `markSliceForEviction`
        stamps `cloud.google.com/evict-pods: "true"`.

## Connections

-   **Actions**:
    -   [[get-slices]]
    -   [[query-node-health-events]]
    -   [[query-workload-logs]]
    -   [[query-vm-termination-events]]
-   **Playbooks**:
    -   [[gotchas-kubernetes-gke]]
    -   [[rca-invariants]]
-   **Symptoms**:
    -   [[tpu-provisioner-slice-recreation]]

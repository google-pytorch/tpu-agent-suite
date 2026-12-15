---
title: Pathways Worker Host RAM OOM (cgroup Kill)
description: Linux cgroup OOM kill (Exit Code 137) on TPU worker hosts hitting pathways-worker or colocated-python-sidecar during TFDS + colocated Python or Orbax /tmp/sidecar checkpoint double-copy.
type: symptom
internal_only: false
tags:
- tpu
- pathways
- training
- out_of_memory
- storage
created: 2026-11-11
updated: 2026-11-11
---


# Pathways Worker Host RAM OOM (cgroup Kill)

## Symptom signature

Unlike TPU Coordinator OOM on `pathways-head` ([[tpu-coordinator-oom]]) or
device accelerator OOM ([[hbm-oom]]), **TPU worker nodes themselves** exhaust
host system RAM and are terminated by the Linux kernel cgroup OOM killer
(`Exit Code 137` / `OOMKilled`):

-   Kernel / `k8s_node` / GCE `serial_port_1_output` logs on TPU worker VMs show
    `cloud_pathways_` killed at hundreds of GiB RSS:

    ```text
    Memory cgroup out of memory: Killed process ... (cloud_pathways_) total-vm:... anon-rss:868...kB
    ```

-   Simultaneous `OOMKilled` across all TPU worker pods specifically aligned
    with an Orbax checkpoint save step (e.g., step 30), even when
    `pathways-head` RAM is healthy.

-   Downstream, `pathways-rm` reports a ~10-second
    `DEADLINE_EXCEEDED: lost connection to peer` and `pathways-proxy` may fail
    with `IFRT proxy server was terminated`, masking the worker-side OOM.

## Root Causes

1.  **Orbax Save `/tmp/sidecar` Double-Copy in Host RAM**: During checkpoint
    saving with Colocated Python ([[pathways-sidecar]]), the worker copies model
    state to host RAM **and** `colocated-python-sidecar` duplicates tens of GB
    (e.g., 35–49 GiB) into RAM-backed `/tmp/sidecar` `tmpfs`. On
    tighter-host-RAM topologies (such as `2x v5p-64` with 441 GiB host RAM per
    node), the combined peak exceeds node host RAM and triggers simultaneous
    `OOMKilled` across all workers at the save step.
2.  **TFDS + Colocated Python + Checkpointing Host RAM Pressure**: Combining
    TFDS input pipelines (`tf.data`) with colocated Python and checkpointing
    inflates worker `anon-rss` (observed up to ~828 GiB) until the cgroup OOM
    killer kills `cloud_pathways_`.

## Diagnostic Steps

1.  Check pod exit codes (`EXIT_CODE=137` / `OOMKilled`) on **worker** pods (not
    just `pathways-head`), and correlate crash timestamps with checkpoint save
    steps.
2.  Query `k8s_node` (`OOMKilling` / `SystemOOM`) and GCE
    `serialconsole.googleapis.com/serial_port_1_output`
    (`Memory cgroup out of memory` / `oom-kill`) on the **TPU worker nodes**
    (using `--action=node-ooms` in [[debug-workload-script]] or
    [[query-node-health-events]]).
3.  Check whether `/tmp/sidecar` (`tmpfs`) or TFDS input buffers are consuming
    host RAM on worker nodes alongside `cloud_pathways_`.

## Mitigation

-   **Orbax `/tmp/sidecar` Double-Copy:** Run on a larger slice topology with
    more aggregate host RAM / smaller per-host shard (e.g., `2x v5p-128` or
    `4x4x4` instead of `2x v5p-64`), or disable/avoid `/tmp/sidecar` tmpfs
    duplication during checkpoint saves.
-   **TFDS + Colocated Python Host RAM Exhaustion:** Migrate from TFDS to Grain
    (`MaxText PR #2824` with `jax >= 0.8.1`), apply `MaxText PR #2847`, or
    ensure TFDS shard count is at least the host count.

## Connections

-   **Symptoms**:
    -   [[tpu-coordinator-oom]]
    -   [[hbm-oom]]
    -   [[ifrt-proxy-terminated]]
-   **Concepts**:
    -   [[pathways-sidecar]]
-   **Tools**:
    -   [[orbax]]
    -   [[debug-workload-script]]

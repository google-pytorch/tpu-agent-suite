---
title: Pathways Fault Tolerance and Error Propagation
type: concept
internal_only: false
tags:
- tpu
- pathways
- training
created: 2026-06-13
updated: 2026-11-23
---


## Overview: error poisoning

When a task fails on a worker (in XLA or in Colocated Python), Pathways marks
its result reference with the error ("poisoned"). Anything that depends on that
reference fails at once with the same error, so the user job fails fast instead
of hanging.

## DATA_LOSS "pipe closed" / "socket closed"

The gRPC connection between the User Job/Proxy and the Pathways backend was cut.
This is almost always downstream of a worker death (hardware error, OOM kill).
Check the pod's Kubernetes events for OOM or Eviction.

## Error Aggregator

The Resource Manager runs an error aggregator that collects error reports from
all workers and tries to deduce the primary failure. Look in the `pathways-rm`
logs.

## Recovery Modes and Resilient Training

Pathways supports three resilient training recovery strategies on GKE alongside
persistent checkpointing:

### 1. Suspend-Resume (Planned Maintenance)

*   **Mechanism**: Enabled by default on Cloud deployments. Pathways listens for
    GKE maintenance preemption notices, suspends the job, saves an HBM snapshot
    to persistent storage (`--gcs_scratch_location`), and restores it once
    maintenance finishes without restarting the training script or reloading
    from an Orbax checkpoint.
*   **Limitation**: Only stateless components (such as XLA computations) are
    restorable. Stateful components (such as [[pathways-sidecar]] / Colocated
    Python via `jax/experimental/colocated_python/api.py`) cannot use
    transparent HBM Suspend-Resume and fall back to Elastic Training or full
    JobSet restart. When elasticity is disabled (`--num_elastic_instances` not
    set), keep the required Kubernetes native-sidecar `initContainers`
    `restartPolicy: Always` on `colocated-python-sidecar`
    ([[pathways-sidecar]]), and prevent indefinite in-place container-restart
    hangs by setting Pod `restartPolicy: Never` and `backoffLimit: 0` on the
    worker Job template or configuring `step-timebomb` to abort `pathways-head`
    (see *Non-Elastic Pathways Interruption Behavior* below).

### 2. Elastic Training (`pathwaysutils.elastic.manager.Manager`)

*   **Mechanism**: Allows a multi-slice training loop to continue when a slice
    fails or is preempted (reshard down) and scale back up when replacement
    slices become healthy (reshard up), keeping both the JAX controller and
    Resource Manager alive so compilation caches remain warm.

*   **In-Memory Host Snapshots (`Snapshotter`)**: `manager.maybe_snapshot()`
    saves fast asynchronous host-memory snapshots at `snapshot_period` (or on a
    preemption signal). On `jax.errors.JaxRuntimeError`,
    `manager.maybe_reshard_down()` restores from the host-memory snapshot if a
    complete replica survives, or falls back to the persistent [[orbax]]
    checkpoint on GCS.

*   **Configuration Requirements**:

    *   Pass `--num_elastic_instances=<NUM_SLICES>` on `pathways-proxy`.
    *   Build the JAX device mesh from `elastic_manager.active_devices` rather
        than `jax.devices()` (which returns all initial devices including
        failed/inactive slices), and construct
        `grain.experimental.ElasticIterator` directly over an unbatched,
        unsharded Grain `MapDataset` or `IterDataset` (it handles sharding and
        batching internally).
    *   Configure `@elastic_manager.elastic_retry` with
        `minimum_slice_count=None` for pause-and-resume or
        `minimum_slice_count < total_slice_count` for replica-axis resize
        (scaling back up via `available_inactive_slices` and
        `active_slice_indices`).
    *   For `ocp.v1.training.pathways.Snapshotter(replica_axis_index=0)`
        (`orbax-checkpoint >= 0.12.6`), ensure arrays are replicated along
        `replica_axis_index` across at least 2 slices and use `jax.lax.scan` for
        repeated layers (~450+ un-scanned PyTree leaves add ~3–4 ms/leaf
        controller dispatch and ~0.3 ms/leaf host-buffer pinning latency during
        snapshotting and restore, which can trip step watchdogs such as
        [[step-timebomb-watchdog]]).

*   **Key Parameters**:

    *   `snapshot_period`: Steps between in-memory host snapshots.
    *   `reshard_check_period`: Steps between checks for newly healthy slices in
        `manager.maybe_reshard_up()`.
    *   `max_reshard_retry_count`: Retry limit for reshard operations.
    *   `max_elastic_down_event_count`: Maximum slice reductions before failing
        the job to trigger a full restart.

*   **Single-Replica Restore**: Pathways can restore one replica from GCS and
    broadcast it to the other replicas over DCN/ICI, cutting checkpoint restore
    time.

### 3. GKE JobSet Hot-Swap (Spare Capacity or Priority Preemption)

*   **Default Mode**: When a TPU slice fails, GKE remaps the failed worker job
    onto an idle spare slice in the cluster (`spare` node pool) without tearing
    down healthy slices.
*   **Priority Mode**: Uses Kubernetes `PriorityClass` (`priorityClassName` on
    the `pathways-worker` Pod spec) so a high-priority production JobSet
    immediately preempts a lower-priority workload on spare slices, recovering
    in under a minute.

## Non-Elastic Pathways Interruption Behavior — Slice Drop to 0 Without JobSet Restart

When a Pathways workload runs with elasticity disabled (`elastic_enabled=False`,
e.g., `example-nonelastic-4x1k` in the recorded incident) and slice coordinator
pods (`worker-job0-*-0`) are interrupted by external signals
(`SIGILL (si_code=0)`, [[sigill-worker-kill]]), active slices can drop
(`N/M Pathways Slices Now Ready` down to `0/4`) without triggering a Kubernetes
JobSet restart:

1.  **In-Place Container Restart Below `backoffLimit`:** Kubelet restarts the
    terminated `pathways-worker` container in-place within the existing pod, so
    the Pod never transitions to `Failed` and the child Kubernetes Job never
    exceeds its `backoffLimit` to trigger `failurePolicy: RestartJobSet`.
2.  **`pathways-head` Continues Running:** With `elastic_enabled=False`,
    `pathways-rm` does not execute elastic resharding or in-process `recover()`,
    and if `jax-tpu` on `pathways-head` remains alive
    (`Error print traceback for thread:` without exiting non-zero), the JobSet
    controller sees all pods as `Running`.
3.  **Configuration Guidance:** If whole-JobSet recreation is desired upon
    worker interruption in non-elastic mode, configure `restartPolicy: Never`
    and `backoffLimit: 0` on the worker Job template, or ensure `step-timebomb`
    aborts `pathways-head` with a non-zero exit code (see
    [[elastic-vs-permanent-failure]] and [[jobset-yaml-structure]]). Note also
    that older MaxText `train.py` caught `DATA_LOSS: Detected dead by scheduler`
    (`JaxRuntimeError`) and exited `EXIT_CODE=0`, causing JobSet to mark the run
    `Completed` instead of restarting (fixed in MaxText commits `7dccd435` /
    `195fb73c`).

## Elastic Configuration & Recovery Pitfalls

-   **XPK `--max-slice-restarts` Exhaustion:** If `PathwaysJob`
    `workers.maxSliceRestarts` (or XPK `--max-slice-restarts`) defaults to `1`,
    the first slice loss triggers a full JobSet `SIGTERM` (`EXIT_CODE=143`) even
    while `pathwaysutils` elastic manager waits healthily
    (`1/2 slices available. Wanting at least 2/2`). Pass a larger
    `--max-slice-restarts` (XPK default was subsequently raised from `1` to
    `100`); `terminationGracePeriodSeconds` is unrelated.

-   **Omitted `--elastic-slices` / `--virtual_slices`:** Omitting
    `elastic_enable` / `--virtual_slices` on `pathways-proxy` leaves elastic
    runs looping on `0/1 slices available. Wanting at least 1/1` and
    `DATA_LOSS: Device ... is unplaced`. Pass `--elastic-slices` and
    `--custom-pathways-proxy-server-args='--virtual_slices=...'`.

-   **Profiler `RuntimeError` After Elastic Slice Loss:** If
    `pathwaysutils.profiling.stop_trace` raises on `DATALOSS` /
    `DEADLINE_EXCEEDED` before calling `jax.profiler.stop_trace`, subsequent
    steps fail with `RuntimeError: Profile has already been started. Only one
    profile may be run at a time.` Disable profiling in elastic runs or upgrade
    to a build with `try/finally` cleanup.

-   **Native-Sidecar In-Place Restart Wedge on Defrag `SIGTERM`:** When worker
    defragmentation `SIGTERM` causes `pathways-rm` and `pathways-proxy`
    (`initContainers` with `restartPolicy: Always`) to restart in-place with
    fresh empty state while the main JAX / serving container stays up, array
    reads wedge indefinitely (`_single_device_array_to_np_array_did_copy`).
    Mitigate with `--num_elastic_slices=<N>` on `pathways-proxy` or use
    LeaderWorkerSet (LWS) whole-workload restart.

## Post-Recovery Elastic `UpdateAffectedComponent` (`load_slices: 1 reincarnate_slices: 2`) & `Checking latest checkpoint` Stall

In elastic replica-resize workloads (`--num_elastic_instances=3`, e.g.,
`example-elastic-3x2k` on $3 \times 2,048$ TPU7x chips in the recorded
incident), a slice lost to a physical host failure
(`compute.instances.hostError`, `insertId: rj19jze192is` on `gke-tpu-node-xxxx`)
is forcefully evicted by Kueue (`KueueForcefullyDeleted`,
`insertId: nwfxv6f138wmv`) and replaced by a new worker
(`example-elastic-3x2k-worker-job0-1-144-f4lnd` on `gke-tpu-node-xxxx`),
restoring `*** 3/3 Pathways Slices Now Ready ***`
(`insertId: d0alx467ncuzjhid`). However, training can still stall indefinitely
due to a dual post-recovery stall:

1.  **Head `elastic_utils.py:108` Checkpoint Verification Stall:** After
    catching `DATA_LOSS` in `pathwaysutils.elastic.manager`, `jax-tpu` on
    `pathways-head` logs `elastic_utils.py:108] Checking latest checkpoint:
    gs://<bucket>/.../checkpoints/20/` (`insertId: 7kdv20c9hk8r36sc`) and blocks
    without emitting any further log lines until `SIGTERM` (`EXIT_CODE=143`).
2.  **Replacement Slice `UpdateAffectedComponent` Load Stall:** When
    `pathways-proxy` triggers `UpdateAffectedComponent: jit_train_step.<id>
    load_slices: 1 reincarnate_slices: 2` (`insertId: 7gylfvmudhakpiby`), the
    replacement slice worker logs
    `Attempting to load component jit_train_step.<id> @ 1 at worker`
    (`insertId: o7xz5zdc2mmdjprz`) and fetches the XLA compilation cache
    (`PERSISTENT_FETCH`), followed by `Device set detected idle`
    (`insertId: e3lid0sybhiuhd8a`). At teardown 45.5 minutes later, the worker
    logs `Component is not loaded yet; deferring unload until load completes:
    jit_train_step.<id> @ 1` (`insertId: z4gsp9x84bvndn8k`), proving the
    post-recovery component load never completed.

## Static `active_slices` Telemetry Caching During External Slice Suspension

In elastic Pathways workloads (`example-elastic-4x1k` on $4 \times 1,024$ TPU7x
chips), `pathwaysutils/elastic/manager.py` initializes
`self.active_slice_indices` statically during `wait_for_slices()` at attempt
startup and its background monitor (`_monitor_new_slices()`) only watches for
new slices scaling up. When a full slice is externally suspended via
Kueue/JobSet, MaxText's `metric_logger.py:221` (via `elastic_utils.py`)
continues logging `completed step: 115, seconds: 49.783, active_slices: 4...`
(`insertId: no53pxjgznizk9yk`) through
`completed step: 134, seconds: 49.889, active_slices: 4...`
(`insertId: yhjqzzaui60a4l65`) until peer TCP connections time out
(`lost connection to peer at http://machine/gke-tpu-node-xxxx/events`,
`insertId: 9enlf71tsf8dm38g`) and force an attempt restart. Reconcile active
slices dynamically via `live_slice_indices()` / `live_devices()` and update
`_monitor_new_slices()` to detect slice suspension.

## Connections

-   **Playbooks**:
    -   [[elastic-vs-permanent-failure]]
    -   [[workload-disruption-orchestration]]
-   **Symptoms**:
    -   [[data-loss-pipe-closed]]
    -   [[elastic-reshard-pytree-mismatch]]
    -   [[false-preemption-sigterm]]
    -   [[incomplete-checkpoint-restore]]
    -   [[sigill-worker-kill]]
    -   [[step-timebomb-watchdog]]
-   **Concepts**:
    -   [[ici-errors]]
    -   [[jobset-yaml-structure]]
    -   [[pathways]]
    -   [[pathways-sidecar]]
-   **Entities**:
    -   [[maxtext]]
-   **Tools**:
    -   [[orbax]]

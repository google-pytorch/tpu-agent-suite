---
title: JobSet YAML Structure
type: concept
internal_only: false
tags: [tpu, pathways, training, scheduling]
created: 2026-05-13
updated: 2026-11-11
---


## Overview: key fields

-   Set `restartPolicy: Never` in the pod template so failed pods keep their
    logs. The replicated job is usually named `slice-job` with
    `replicas: {num_slices}`.
-   Debug flags go in the container `env` or in `LIBTPU_INIT_ARGS`.

## Super-Slicing (Dynamic Slicing)

Required annotations under
`spec.replicatedJobs[0].template.metadata.annotations`:

-   `cloud.google.com/gke-tpu-slice-topology`: {topology} (e.g., 4x8x8)
-   `kueue.x-k8s.io/podset-required-topology`:
    `cloud.google.com/gce-topology-block`
-   `kueue.x-k8s.io/podset-slice-required-topology`:
    `cloud.google.com/gke-tpu-partition-{subblock_size}-id`

Recommended node affinity (skips excluded partitions):

```yaml
            affinity:
              nodeAffinity:
                requiredDuringSchedulingIgnoredDuringExecution:
                  nodeSelectorTerms:
                  - matchExpressions:
                    - key: cloud.google.com/gke-tpu-partition-{subblock_size}-state
                      operator: In
                      values: [HEALTHY, DEGRADED]
```

GKE Warden webhook and Kueue: do **not** add the
`cloud.google.com/gke-tpu-topology` label to `nodeSelector` yourself. Kueue adds
it when it admits the workload, and adding it yourself can conflict.

## Pathways JobSet & Native Sidecar Gotchas

-   **Native Sidecar Startup Ordering (`initContainers` with
    `restartPolicy: Always`):** Because native sidecars initialize sequentially,
    an `Init:ImagePullBackOff` on an earlier container (such as
    `pathways-proxy`) can hide invalid image tags on later containers until
    fixed.
-   **In-Place Sidecar Restart Wedge on Worker `SIGTERM`:** When worker
    defragmentation `SIGTERM` restarts `pathways-rm` and `pathways-proxy`
    (`initContainers` with `restartPolicy: Always`) in-place with fresh empty
    state while the main JAX / serving container stays alive, client array reads
    block indefinitely (`_single_device_array_to_np_array_did_copy`). Mitigate
    with `--num_elastic_slices=<N>` on `pathways-proxy` or use LeaderWorkerSet
    (LWS) whole-workload restart.
-   **`hostNetwork: true` Port Collisions:** When `pathways-rm` and
    `pathways-proxy` share `hostNetwork: true`, configure distinct Prometheus
    metrics ports (e.g., RM `9091`, proxy `9090`) or use images with port-range
    handling to avoid `CivetServer` startup crashes (`EADDRINUSE` on `9090`),
    and verify `hostPort` / port `29001` (`resource_manager_address`) is
    reachable by worker pods so `PlaceSlice()` does not fail with
    `workers are not connecting to the resource manager`.

-   **`replicatedJobs` Topology vs `pathways-rm` `expected_instances`:** Worker
    counts and shapes in `spec.replicatedJobs` must match `pathways-rm`
    `--instance_type` / `expected_instances`, otherwise RM rejects workers with
    `FAILED_PRECONDITION: The newly added instance does not match with the
    expected instances` ([[pathways-expected-topology-mismatch]]).

-   **Elastic Flags (`--max-slice-restarts`, `--elastic-slices`,
    `--virtual_slices`):** Verify `PathwaysJob workers.maxSliceRestarts` (or XPK
    `--max-slice-restarts`, avoiding the old default of `1` that triggers
    `SIGTERM` on the first slice loss) and ensure elastic launchers pass
    `--elastic-slices` and
    `--custom-pathways-proxy-server-args='--virtual_slices=...'`.

-   **Stale `--sidecar_name=external` Flag:** Do not pass
    `--sidecar_name=external` in Pathways args unless the colocated Python
    sidecar container is actually defined in the Pod spec.

## Connections

-   **Playbooks**:
    -   [[multi-workload-triage]]

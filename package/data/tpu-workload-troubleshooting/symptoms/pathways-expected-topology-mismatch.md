---
title: Pathways Expected Topology Mismatch
description: Occurs during Pathways worker initialization when the expected topology
  derived by the Pathways Resource Manager does not match the actual physical topology
  reported by the workers.
type: symptom
internal_only: false
tags: [tpu, pathways, gke]
created: 2026-07-27
updated: 2026-11-11
---


# Pathways Expected Topology Mismatch

## Overview

This symptom occurs during Pathways worker initialization on GKE/TPU clusters
when the expected topology derived by the Pathways Resource Manager
(`pathways-rm`) does not match the actual physical topology reported by the
workers (`pathways-worker`). While McJAX bypasses this strict topology check and
compiles successfully (though potentially with lower performance or a corrupted
mesh), Pathways enforces a strict expected-vs-physical topology check and
crashes during startup.

## Log Signatures

The primary log signature is a precondition failure emitted by the Pathways
Resource Manager and worker during initialization:

```text
ResourceManagerDone: crashing worker due to failed precondition: FAILED_PRECONDITION: The newly added instance does not match with the expected instances; this is currently not allowed.
```

In `pathways-rm` logs (`--action=pathways-rm` in [[debug-workload-script]]), the
Resource Manager also logs the expected and actual slice topology protos
labeled:

-   `"expected topology"`
-   `"Newly added slice topology"`

Additionally, if you check the environment variables of the worker pods, you may
notice that the following critical metadata variables are missing:

-   `TPU_ACCELERATOR_TYPE`
-   `TPU_CHIPS_PER_HOST_BOUNDS`
-   `TPU_HOST_BOUNDS`

## Verification Steps

1.  **Search Worker & RM Logs**: Look for
    `crashing worker due to failed precondition` or
    `The newly added instance does not match with the expected instances`, and
    compare the `"expected topology"` and `"Newly added slice topology"` proto
    blocks in `pathways-rm` logs (`--action=pathways-rm` in
    [[debug-workload-script]]) against the supported Pathways TPU topology
    mappings (`--instance_type=tpu<type>:<topology>`).
2.  **Inspect Pod Environment**: Verify if the `TPU_ACCELERATOR_TYPE`
    environment variable is defined in the worker pod spec
    ([[inspect-pod-env-variables]]). If it is missing, the TPU runtime fails to
    verify the accelerator generation and falls back to an unwrapped topology
    (`wrap=false`), while the expected topology configuration is `wrap=true`.
3.  **Verify GKE Version**: Check if the cluster is running on a version older
    than `1.35.0-gke.2479000` ([[check-gke-version]]).

## Playbooks & Root Causes

1.  **Mismatched `--instance_type`, `replicatedJobs` Topology, or Node Pool
    Topology:** The `--instance_type=tpu<type>:<topology>` argument passed to
    `pathways-rm` (or `expected_instances` derived from the JobSet
    `replicatedJobs` worker topology) does not match the actual GKE TPU node
    pool topology provisioned for the workers. Align `--instance_type` and
    `replicatedJobs` worker counts with the provisioned node pool topology.

2.  **2-Slice `Multislice component cannot be loaded without multislice config
    configured!`:** If 2-slice `pathways-worker` pods fail with
    `FAILED_PRECONDITION: Multislice component cannot be loaded without
    multislice config configured!`, check whether `MEGASCALE_PORT` was omitted
    (a regression caused `GetMegascalePort` to ignore `--megascale_port` / 8080
    when `MEGASCALE_PORT` was unset) or whether the test runner pulled stale
    `:latest` images instead of the candidate tag. Workaround: explicitly export
    `MEGASCALE_PORT` on workers, or upgrade past the regression fix.

3.  **Missing `gke-tpu-topology` VM Metadata Under Incremental Provisioning /
    SuperSlicing**: On GKE versions older than `1.35.0-gke.2479000`, node pools
    provisioned dynamically without the `gke-tpu-topology` VM metadata label
    cause `tpu-device-plugin` to omit `TPU_ACCELERATOR_TYPE`,
    `TPU_CHIPS_PER_HOST_BOUNDS`, and `TPU_HOST_BOUNDS`.

### Recommended Fix: Upgrade GKE or Align `--instance_type`

Upgrade the GKE cluster to version **1.35.0-gke.2479000 or above**
([[upgrade-gke-cluster]]), which automatically injects `TPU_ACCELERATOR_TYPE`
and `--deepsea_wrap=true,true,true` to worker pods, and ensure `pathways-rm`'s
`--instance_type` matches the provisioned node pool topology.

### Workaround (Before GKE Upgrade)

If the cluster cannot be upgraded immediately, manually inject the missing
environment variables into the worker pod specs in the workload configuration
([[patch-workload-tpu-env-workaround]]):

```yaml
            env:
            - name: TPU_CHIPS_PER_HOST_BOUNDS
              value: "2,2,1" # Adjust for the specific node type (e.g. 2,2,1 for v5p, etc.)
            - name: TPU_ACCELERATOR_TYPE
              value: "tpu7x-512" # E.g., tpu7x-512 for TPU7x (Ironwood)
            - name: TPU_HOST_BOUNDS
              value: "2,4,8" # Adjust for the specific topology bounds
```

## Connections

-   **Workflows**:
    -   [[pathways-topology-mismatch-triage]]
-   **Actions**:
    -   [[check-gke-version]]
    -   [[inspect-pod-env-variables]]
    -   [[patch-workload-tpu-env-workaround]]
    -   [[upgrade-gke-cluster]]
-   **Playbooks**:
    -   [[pathways-debugging-principles]]
-   **Concepts**:
    -   [[pathways]]
    -   [[pathways-cluster-readiness-checks]]
-   **Tools**:
    -   [[debug-workload-script]]

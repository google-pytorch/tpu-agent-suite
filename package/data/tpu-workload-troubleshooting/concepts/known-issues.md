---
title: Known Issues and Workarounds
type: concept
internal_only: false
tags: [tpu, pathways, out_of_memory, timeout, hangs, triage]
created: 2026-05-13
updated: 2026-11-11
---


## Overview

This page documents known issues in the TPU ML software stack, including JAX and
Jobset, along with their workarounds and resolution status.

## Memory Leak on Host RAM (Trillium)

-   **Background**: Multi-slice TPU workloads slowly leak host RAM memory,
    ultimately causing the workload to OOM (Out of Memory). This effect is
    exponential over time and increases with the number of chips used.
-   **Affected Versions**: JAX versions between 0.4.36 and before 0.5.
-   **Mitigation**: Set the following environment variable:

    ```bash
    --megascale_grpc_enable_xor_tracer=false
    ```
-   **Status**: Fixed in JAX 0.5.
-   **Reference Bug**: Large memory leak on host 0, pod 0 from
    `--megascale_grpc_enable_xor_tracer`.

## PCIe Overload (Trillium)

-   **Background**: Cloud TPU training jobs consistently fail after
    approximately 5 to 99 steps due to [[deadline-exceeded]] errors and
    [[slice-failure]].
-   **Affected Versions**: JAX versions between 0.4.36 and before 0.5.1.
-   **Mitigation**: Pass `xla_tpu_iova_dma_chunk_size_bytes` through
    `LIBTPU_INIT_ARGS`:

    ```bash
    LIBTPU_INIT_ARGS='--xla_tpu_iova_dma_chunk_size_bytes=104857'
    ```
-   **Status**: Fixed in JAX 0.5.1.
-   **Reference Bug**:
    `[REDACTED_CUSTOMER] v6e training repeatedly fail between step 5 and 99`.

## Jobset Manager Out of Memory (XPK)

-   **Background**: The default memory limits for the jobset manager are too
    small for large Trillium workloads (specifically those using more than 16
    v6e-256 pods in a GKE cluster).
-   **Affected Versions**: Jobset version 0.7.2.
-   **Mitigation**: Remove the memory limits for the jobset manager.
    1.  Go to the `jobset-controller-manager` page in the Google Cloud Console.
    2.  Navigate to Kubernetes Engine -> Workloads -> (Select Cluster) ->
        `jobset-controller-manager` -> Edit.
    3.  Scroll down to "containers" in the YAML file and remove the memory limit
        lines.
-   **Status**: Fixed in Jobset 0.8.0.
-   **Reference Bug**:
    `Jobset manager running out of memory around > 10 slices, not sure why`.

## Pathways Runtime, XLA & Sidecar Known Issues

| Issue / Bug                          | Signature / Symptom            | Workaround / Fix                                                                                |
| :----------------------------------- | :----------------------------- | :---------------------------------------------------------------------------------------------- |
| **SPS Re-run Incarnation Mismatch** | `Dropped requests due to incarnation ID mismatch` on SPS re-run (2026-08-06..2026-10-02 images). | `LIBTPU_INIT_ARGS=--megascale_drop_incarnation_mismatch_requests=false`. |
| **SPS Subslice Allocator** | `INVALID_ARGUMENT: Cannot allocate device set` on subslice. | Upgrade to 20260924+ candidate (`IsPossibleTpuSubslice` fix). |
| **2-Slice `MEGASCALE_PORT` Regression** | `Multislice component cannot be loaded without multislice config configured!` | Export `MEGASCALE_PORT` on workers, or upgrade past the regression. |
| **XLA `hlo_sharding_v3` Data Loader Crash** | `AssertionError: (1, 2)` in `load_next_batch_pre_sharding` (profiler `stop_trace` cascade is noise). | Pass `XLA_FLAGS=--xla_enable_hlo_sharding_v3=false`. |
| **H2D Restore Semaphore Stall** | Proxy `Still waiting to acquire semaphore` + worker `Recv completion error`. | Enable `CloudPathwaysArrayHandler` (`ENABLE_PATHWAYS_PERSISTENCE=1`), or upgrade past the deadlock fix. |
| **Proxy/RM Prometheus Port 9090 Collision** | Proxy startup `CivetServer::CivetServer()` / `Exposer::Exposer()` crash on `hostNetwork: true`. | Use distinct Prometheus ports (RM `9091`, proxy `9090`), or upgrade to images with dynamic port range `9090-9099`. |
| **Worker `HANG_DETECTED` Not Propagated** | Silent job wedge; worker logs `Megascale hang detected` with 0 RM/head errors. | Upgrade to images >= `2026-02-18` (historical fix for known image bug; for general occurrences of worker hangs, check coordinator/worker logs and follow [[megascale-hang]]). |
| **Cross-Slice `pinned_host` `SIGABRT`** | Worker exit `134`: `Attempting to decrease reference on a buffer with zero reference count`. | Flag `temporary_flag_for_debugging_get_scoped_pinned_host_buffer_view_use_external_reference=false`; fixed `cloud_pathways.runtime_20261026_0_RC00`. |
| **Sidecar Concurrent GCS Restore Deadlock** | Sidecar stall/segfault -> `DEADLINE_EXCEEDED: lost connection to peer`. | Throttle concurrent restore/dataloading threads; upgrade to `sidecar:2026_04_13-python_3.12-jax_0.8.3`. |
| **Sidecar Elastic Method Registration Drift** | `Method 'sidecar._get_next.<id>' not found` across elastic reshards. | Upgrade to images >= `2026-02-24` (`cloud_pathways.runtime_20260304_RC00`). |
| **`RemoteIteratorWrapper.save_state` Elastic Crash** | `ValueError: can only convert an array of size 1 to a Python scalar`. | Set `elastic_enabled=False` or disable `colocated_python_data_input`, or upgrade past the fix. |
| **Orbax Force-Overwrite Non-HNS GCS Hang** | 1-2h silent stall at `Specified 'force': removing existing directory.` | `gcloud storage rm -r` incomplete dir, use HNS bucket, or upgrade Orbax past rename-instead-of-delete / HNS auto-detect. |
| **Elastic Profiler `stop_trace` Crash** | `RuntimeError: Profile has already been started.` after slice loss. | Disable profiling in elastic runs, or upgrade to a build with `try/finally` cleanup. |

## Connections

-   **Playbooks**:
    -   [[general-ml-debugging]]
-   **Concepts**:
    -   [[network-and-tpu-stacks]]

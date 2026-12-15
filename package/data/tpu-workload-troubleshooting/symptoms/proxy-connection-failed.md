---
title: Proxy Connection Failed
description: JAX client fails or hangs connecting to the Pathways IFRT proxy server due to uninitialized proxy backend, RM port 29001 crash loop, DNS/ILB timeout, ALTS handshake error from non-GCP VMs, single-client session conflict, or JAX/Pathways/Mosaic version mismatch.
type: symptom
internal_only: false
tags: [tpu, pathways, training, inference, networking, auth]
created: 2026-06-11
updated: 2026-11-23
---


## Symptom signature

The JAX client hangs, times out, or immediately rejects connection to the
Pathways IFRT proxy (`grpc://<proxy>:29000` or `:38681`):

```text
RuntimeError: Unable to initialize backend 'proxy': UNAVAILABLE: Unable to establish connection to ifrt_proxy server, please check provided address 'grpc://...'; detailed error: DNS resolution failed for ...: C-ares status is not ARES_SUCCESS qtype=A ...
```

Missing `'proxy'` backend registration (when `pathwaysutils.initialize()` was
not called):

```text
RuntimeError: Unable to initialize backend 'proxy': Backend 'proxy' is not in the list of known backends: ['cpu', 'tpu', 'cuda']. (set JAX_PLATFORMS='' to automatically choose an available backend)
```

ALTS handshake failure when the JAX client runs outside Google Cloud VMs:

```text
Status 11 from handshaker service: Input frame length is out of range
```

Session conflict or JAX/Pathways/Mosaic version mismatch during
`ifrt_proxy.get_client` or compilation:

```text
RuntimeError: Unable to initialize backend 'proxy': CANCELLED: Connection to IFRT proxy server was terminated: CANCELLED: Cancelled
```

```text
RuntimeError: Unable to initialize backend 'proxy': INVALID_ARGUMENT: IFRT Proxy client and server failed to agree on the protocol version; supported versions: client = [1, 1], server = [3, 14]
```

Or an ALTS handshake failure on startup from a GKE Workload Identity pod or
non-GCP client:

```text
E0000 ... alts_tsi_handshaker.cc:...] Alts handshake failed: TSI_INTERNAL_ERROR
RuntimeError: Unable to initialize backend 'proxy': UNAVAILABLE: Unable to establish connection to ifrt_proxy server ... Socket closed
Status 11 from handshaker service: Input frame length is out of range
```

```text
ValueError: Failed to deserialize the Mosaic module: INTERNAL: Unsupported version: expected <= 7 but got 8
```
## Triage and Causes

1.  **Proxy server not started or `pathways-rm` crash-looping (`:29001`):**
    Check `pathways-proxy` logs (`--action=proxy` in [[debug-workload-script]]
    or [[check-proxy-readiness]]) for `IFRT proxy server started with status OK`
    and verify `--gcs_scratch_location` bucket access. If `pathways-proxy`
    repeats `Connection refused` to the Resource Manager port (`:29001`),
    `not yet heard from ... :29001`, or times out after ~20 minutes while the
    JAX client hangs at `Sending InitRequest and waiting for response` /
    `Unable to initialize backend 'proxy'`, `pathways-rm` is down or
    crash-looping—inspect `pathways-rm` `CRITICAL` / `jsonPayload` logs
    (`--action=pathways-rm`) and check whether `Build label` repeats (one entry
    per RM restart). Common RM startup crash signatures include:

    -   `Check failed: state.status() is OK (INVALID_ARGUMENT: Unable to find
        platform type of platform ...)` in `platform_types_utils.cc:42`.

    -   `Check failed: chip_config is OK (NOT_FOUND:
        ..._chip_configs_megacore.binarypb does not exist.; Failed to obtain
        chip config "megacore" ...)`.

2.  **`PlaceSlice() failed: workers are not connecting to the resource manager`:**
    Do **not** mistake this for TPU preemption. Verify whether worker pods are
    stuck `Pending` or blocked from reaching `pathways-rm` on port `29001` due
    to a `resource_manager_address` or `hostPort` conflict (or upgrade past the
    port-conflict fix).

3.  **Missing colocated sidecar with `--sidecar_name=external`:** If
    `pathways-worker` logs `127.0.0.1:50051 Connection refused`,
    `pathways-proxy` logs `Sidecar initialization failed`, and `jax-tpu` stalls
    at `Signaling to RM that the client needs live slices` before
    `IFRT proxy server was terminated`, remove the leftover
    `--sidecar_name=external` flag or deploy the sidecar container (also note
    sanitized images run `cloud_pathways_server_sanitized`).

4.  **`Backend 'proxy' is not in the list of known backends`:** Add
    `import pathwaysutils; pathwaysutils.initialize()` at the beginning of the
    Python program to register the `"proxy"` backend.

5.  **`JAX_BACKEND_TARGET` / DNS / firewall misconfiguration:** Verify the proxy
    service hostname or `kubectl port-forward` tunnel is active and
    `JAX_PLATFORMS=proxy` is set. If the JAX client runs outside GKE and hits
    firewall restrictions, colocate the JAX client container in the same GKE pod
    as `pathways-proxy`. In interactive mode with an internal load balancer,
    verify L4 ILB subsetting (`--enable-l4-ilb-subsetting`) and `timeoutSec`.

6.  **ALTS handshake failure on GKE Workload Identity pods or non-GCP clients
    (`Alts handshake failed` / `TSI_INTERNAL_ERROR`, `Status 11 from handshaker
    service: Input frame length is out of range`, or initial-connection
    `Socket closed`):** IFRT proxy uses ALTS by default, which requires direct
    access to the Compute Engine VM metadata server. On GKE node pools with
    Workload Identity (`GKE_METADATA`) enabled, pods running without
    `hostNetwork: true` reach the GKE metadata proxy instead of the VM metadata
    server; external non-GCP clients lack the ALTS handshaker entirely.
    Remediate by: (a) running the client on Google Cloud (e.g., colocated in the
    same GKE pod as `pathways-proxy`) or setting `hostNetwork: true` (with
    `dnsPolicy: ClusterFirstWithHostNet`) on the GKE pod spec—noting as a
    security trade-off that `hostNetwork: true` bypasses Workload Identity pod
    isolation (exposing the node's GCE VM metadata server and node IAM
    credentials to all containers in the pod) and can trigger host-port
    collisions (such as Prometheus port `9090`, see [[ifrt-proxy-terminated]]),
    so enable it only on trusted workload pods; or (b) setting
    `IFRT_PROXY_USE_INSECURE_GRPC_CREDENTIALS="true"` on **both** the JAX client
    and `pathways-proxy` container—use only on a trusted network, as this
    disables gRPC encryption and authentication altogether. Note: an
    initial-connection `Socket closed` before any step runs indicates an
    ALTS/startup issue, whereas a mid-run `Socket closed` after steps have
    started is a downstream symptom of a worker or RM crash
    ([[ifrt-proxy-terminated]]).

7.  **Single-client session conflict (`CANCELLED`):** Pathways supports only one
    active interactive client per cluster at a time. Disconnect any other open
    notebook/script, or recreate the Pathways cluster if a previous client
    disconnected uncleanly.

8.  **Protocol or Mosaic version mismatch (`INVALID_ARGUMENT` /
    `Failed to deserialize the Mosaic module: INTERNAL: Unsupported version`):**
    Compare the client's `jax`, `jaxlib`, and `pathwaysutils` versions
    (`pip show jax jaxlib pathwaysutils`) with the `pathways-proxy` and
    `pathways-worker` container image tags (`jax-0.x.y`) and the `Build label`
    logged at startup, and align both sides to the matching release.

## Routing

-   [[pathways-cluster-readiness-checks]]
-   [[pathways-cluster-readiness]]

## Connections

-   **Workflows**:
    -   [[pathways-cluster-readiness]]
    -   [[pathways-debugging-playbook]]
-   **Actions**:
    -   [[check-proxy-readiness]]
    -   [[check-rm-readiness]]
-   **Playbooks**:
    -   [[general-ml-debugging]]
    -   [[pallas-mosaic-kernel-debugging]]
    -   [[pathways-debugging-principles]]
-   **Symptoms**:
    -   [[ifrt-proxy-terminated]]
-   **Concepts**:
    -   [[pathways]]
    -   [[pathways-cluster-readiness-checks]]
-   **Tools**:
    -   [[debug-workload-script]]

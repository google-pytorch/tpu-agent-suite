---
title: IFRT Proxy Terminated
description: IFRT proxy server socket closure (GrpcClientSession writes no longer allowed) downstream of a worker/RM crash, or proxy-to-worker transfer stalls (Still waiting to acquire semaphore, Recv completion error, GOAWAY).
type: symptom
internal_only: false
tags: [tpu, pathways, training, inference, timeout]
created: 2026-06-11
updated: 2026-11-11
---


## Symptom signature

```text
IFRT proxy server was terminated: UNAVAILABLE: Socket closed
```

Or on the JAX client during array execution/deletion:

```text
Internal error from proxy server during Array::IsDeleted(): UNAVAILABLE: Connection to IFRT proxy server was terminated: FAILED_PRECONDITION: GrpcClientSession: writes no longer allowed.
```

Or during a proxy-to-worker host-to-device transfer stall (often during
checkpoint restore or large H2D transfers), where `pathways-proxy` repeats:

```text
Still waiting to acquire semaphore for destination ... to send Chunk
```

while `pathways-worker` logs `Recv completion error` and the gRPC transport
later fails with `GOAWAY` (`ping_timeout` or `settings_timeout`).

## Triage and Resolution

1.  **Check `pathways-proxy` Startup Crash First (Prometheus Port `9090`
    Collision / Sidecar Init Failure):** Do **not** assume
    `IFRT proxy server was terminated` always means a worker or RM hang. Check
    `pathways-proxy` logs (`--action=proxy`) directly:

    -   **Prometheus `hostNetwork` port collision:** If `pathways-proxy` crashes
        immediately on startup with `Unhandled exception: @
        CivetServer::CivetServer() @ prometheus::Exposer::Exposer() @
        PrometheusExporter::PeriodicallyExportMetrics()`, both `pathways-rm` and
        `pathways-proxy` shared `hostNetwork: true` and collided on Prometheus
        port `9090` (`EADDRINUSE`). Configure distinct Prometheus ports (e.g.,
        RM `9091`, proxy `9090`) or upgrade to Pathways images with dynamic port
        range `9090-9099`.
    -   **Missing colocated sidecar:** If `pathways-proxy` logs
        `Sidecar initialization failed` while `pathways-worker` hits
        `127.0.0.1:50051 Connection refused` and `jax-tpu` stalls at
        `Signaling to RM that the client needs live slices`, a leftover
        `--sidecar_name=external` flag was passed without deploying the sidecar
        container. Remove `--sidecar_name=external` or deploy the sidecar.

2.  **Downstream `Socket closed` /
    `GrpcClientSession: writes no longer allowed`:** The proxy dies or closes
    its gRPC session because a Pathways worker (`pathways-worker`) or the
    Resource Manager (`pathways-rm`) container crashed, OOMed, or was preempted.
    Skip proxy logs and read `pathways-worker` (starting with leader index 0,
    `--action=workers` in [[debug-workload-script]]) and `pathways-rm`
    (`--action=pathways-rm`) logs for the earliest crash or Error Aggregator
    summary.

3.  **Proxy-to-Worker Transfer Stall (`Still waiting to acquire semaphore` +
    `Recv completion error` + `GOAWAY`):** This indicates host-to-device
    transfers from `pathways-proxy` to `pathways-worker` stalled—a Pathways
    runtime issue, **not** an [[orbax]], Cloud Storage, or user-code bug:

    -   **Check for Image Regression:** Compare the `pathways-proxy` and
        `pathways-worker` image tags and startup `Build label`s against the last
        passing run of the workload; roll back to the last-good image if they
        differ.
    -   **Workaround (`CloudPathwaysArrayHandler`):** Avoid routing checkpoint
        bytes through `pathways-proxy` by calling `pathwaysutils.initialize()`
        **before** creating the Orbax `CheckpointManager` (with
        `ENABLE_PATHWAYS_PERSISTENCE=1`), so restores use
        `CloudPathwaysArrayHandler` and workers read Cloud Storage directly
        ([[orbax]]).

4.  **Check K8s Events & Host OOMs:** Inspect pod events (`--action=pod-events`)
    and node kernel OOM logs (`--action=node-ooms` /
    [[query-node-health-events]]) for eviction, node shutdown
    ([[false-preemption-sigterm]]), or host/HBM OOM (`RESOURCE_EXHAUSTED` /
    [[tpu-coordinator-oom]] / [[pathways-worker-host-oom]]).

5.  **Interactive Mode ILB Timeout:** If running in interactive mode over an
    Internal Load Balancer (ILB), verify the backend service `timeoutSec` was
    not exceeded during an idle period.

## Connections

-   **Workflows**:
    -   [[pathways-debugging-playbook]]
-   **Actions**:
    -   [[query-node-health-events]]
    -   [[query-workload-logs]]
-   **Playbooks**:
    -   [[pathways-debugging-principles]]
-   **Symptoms**:
    -   [[data-loss-pipe-closed]]
    -   [[false-preemption-sigterm]]
    -   [[tpu-coordinator-oom]]
-   **Concepts**:
    -   [[pathways]]
    -   [[pathways-fault-tolerance]]
-   **Tools**:
    -   [[debug-workload-script]]
    -   [[orbax]]

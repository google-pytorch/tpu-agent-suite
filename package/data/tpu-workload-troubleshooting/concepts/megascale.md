---
title: Megascale
description: "MegaScale (MXLA) DCN collective communication library and runtime for multi-slice Cloud TPU training, including gRPC transport and pre-mapped DMA buffer allocation."
type: concept
internal_only: false
tags: [tpu, training, mxla, networking, collective_communication]
created: 2026-06-08
updated: 2026-11-03
---


# Megascale

## Overview

Megascale (MXLA) is the Data Center Network (DCN) collective communication
library and runtime for multi-slice [[cloud-tpu]] training. A stalled collective
is reported as a [[megascale-hang]], while transport or host buffer bottlenecks
manifest as [[slow-step-time]]. Because Megascale sits between the XLA compiler,
host networking stack, and TPU hardware, collective anomalies can originate from
customer software, compiler configurations, host DMA buffer exhaustion, or
underlying hardware/network links.

## Architecture & Design

-   **Zero-Copy Pre-Mapped DMA Buffer Pool
    (`--megascale_grpc_premap_memory_bytes`)**: To achieve zero-copy DCN
    transfers between host NICs and TPU HBM, the Megascale runtime pre-allocates
    and registers a contiguous host DMA memory region during process startup.

-   **`BlockAllocator` Slab Segregation (`ToAllocationSize`)**: The gRPC
    transport manages this pre-mapped pool using a non-growable `BlockAllocator`
    that rounds requests `<= 1 KiB` to `1024` bytes, `<= 1 MiB` up to the next
    power of 2, and `> 1 MiB` up to the nearest **`1 MiB` boundary** (`2 MiB`,
    `3 MiB`, ..., `14 MiB`). Freed slabs are placed into strictly segregated
    per-size-class freelists (`Free ::`) without cross-bucket slab splitting or
    coalescing (pending replacement by `VoidAllocator` in `libtpu`).

## Operational Impact & Debugging Significance

-   **Freelist Isolation & `MapDmaBuffer` Fallback**: During [[orbax]]
    checkpoint restore broadcasts, large transfers (`7 MiB`, `14 MiB`) carve
    linear pre-mapped memory into large slab buckets that sit idle in `Free ::`
    after restore completes. If steady-state collective slab buckets (such as
    `2097152` / `2 MiB` for `1.5 MiB` tensors) are held in `Outstanding ::` on
    Worker 0-0 and linear space reaches `Free: 0`, Worker 0-0 logs throttled
    (every 300s) `Allocator failed to allocate: <N> bytes Allocator Stats.
    Total: <bytes> Free: 0 Peak: 0` errors and spills every step into dynamic
    `MapDmaBuffer` host page pinning—causing 3.5x–6x [[slow-step-time]] across
    the cluster even when ~90% of the pool sits unused in larger freelists.

-   **Premapped Buffer Sizing Rule of Thumb**: Configure
    `--megascale_grpc_premap_memory_bytes` (along with
    `TPU_PREMAPPED_BUFFER_SIZE` and
    `TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES`) to exceed
    `per-host checkpoint size + gradient size`, or **`2x` the per-host
    checkpoint size** as a safe default (e.g., `128 GiB` / `137438953472` bytes
    for a `~38 GiB` per-host checkpoint). Follow
    [[megascale-performance-tuning]] for XProf and log triage.

## Connections

-   **Workflows**:
    -   [[debugging-megascale-hangs]]
-   **Actions**:
    -   [[query-workload-logs]]
-   **Playbooks**:
    -   [[megascale-performance-tuning]]
    -   [[megascale-hang-triage]]
-   **Symptoms**:
    -   [[megascale-hang]]
    -   [[slow-step-time]]
-   **Entities**:
    -   [[cloud-tpu]]
    -   [[libtpu]]
-   **Tools**:
    -   [[xprof]]
    -   [[orbax]]

---
title: XProf (XLA Profiler)
description: Accelerator profiling and visualization suite for XLA, JAX, and PyTorch, featuring Trace Viewer and Memory Viewer for TPU and GPU execution.
type: tool
internal_only: false
tags: [tpu, gpu, observability, training]
created: 2026-09-28
updated: 2026-10-22
---


# XProf (XLA Profiler)

## Overview

**XProf** (XLA Profiler) is the core diagnostic and performance profiling suite
for accelerator workloads (TPUs and GPUs) running JAX, PyTorch/XLA, and
TensorFlow. It allows developers and operators to visualize execution timelines,
inspect hardware utilization, profile memory buffer lifespans, and isolate
performance bottlenecks across distributed clusters.

XProf provides two primary diagnostic tools for ML workload triage:

1.  **Trace Viewer**: Displays synchronized timelines of host threads, runtime
    operations, DMA transfers, and device core execution.

2.  **Memory Viewer**: Visualizes High Bandwidth Memory (HBM) utilization at
    peak allocation points, breaking down buffers by inputs, outputs, and
    temporaries.

## Usage & Commands

### 1. Capturing a Profile

In JAX workloads, capture traces programmatically using the `jax.profiler.trace`
context manager or decorator:

```python
import jax

# Exception-safe profiling context manager (can also be used as @jax.profiler.trace("/tmp/xprof"))
with jax.profiler.trace("/tmp/xprof"):
  step_result = train_step(state, batch)
```

> [!TIP] Always prefer `jax.profiler.trace` over `start_trace`/`stop_trace`
> because the context manager guarantees profile finalization and flush even if
> the enclosed code encounters an exception or OOM error.

### 2. Launching the XProf Server

Install the standalone Python package and start the visualization dashboard:

```bash
pip install xprof
xprof --logdir=/tmp/xprof/ --port=6006
```

Open a browser and navigate to `http://localhost:6006` (or set up port
forwarding if working in remote cloud environments).

## Troubleshooting Scenarios

### 1. Steady-State MapDMA Buffer Shortage Analysis

In large-scale Megascale workloads experiencing unexplained step-time
degradation:

-   Open **Trace Viewer** in XProf.
-   Search for the worker timeline or search specifically for the string
    `MapDmaBuffer`.
-   Verify whether `MapDmaBuffer` calls occur during steady-state execution
    steps. If present, the premapped host buffer pool is undersized.
-   Inspect the Megascale "Communication Transport" slices for fallback memory
    copies.
-   Refer to [[megascale-performance-tuning]] for remediation steps.

### 2. Accelerator HBM Out Of Memory (OOM) Triage

When an application fails with `RESOURCE_EXHAUSTED` (Error Code `E1000`):

-   Open **Memory Viewer** in XProf (via the *Tools* dropdown) and select
    **HBM** under *Memory Types* (selected by default).
-   Focus on the **HLO Ops at Peak Memory Allocation** section, which displays
    three buffer charts at the peak memory usage point:
    -   **Program Inputs and Outputs**: Training batches, optimizer states, etc.
    -   **TensorCore Temporaries**: Dynamic memory required for intermediate
        TensorCore calculations (activations, gradients, fusion scratch spaces).
    -   **SparseCore Temporaries**: Dynamic memory required for intermediate
        SparseCore embedding tables and shuffles.
-   Hover over the buffer charts to bring up the buffer details card showing the
    HLO Op's size, shape, data type (`float32` vs `bfloat16`), allocation type,
    and dimension padding overhead (such as non-multiple-of-128 minor dimensions
    like `(129, 1024)` padded to `(256, 1024)`).
-   Refer to [[hbm-oom-triage]] for mitigation strategies including
    micro-batching, buffer donation (`donate_argnums`), sharding, and
    rematerialization (`jax.checkpoint`).

## Connections

-   **Workflows**:
    -   [[hbm-oom-triage]]
    -   [[libtpu-timing-outlier-analysis]]
    -   [[general-ml-debugging]]
-   **Actions**:
    -   [[analyze-hbm-oom]]
    -   [[analyze-libtpu-timing]]
    -   [[inspect-hlo-dumps]]
    -   [[query-workload-logs]]
-   **Playbooks**:
    -   [[megascale-performance-tuning]]
    -   [[hbm-oom-triage]]
    -   [[multi-chip-hang-investigation]]
-   **Symptoms**:
    -   [[slow-step-time]]
    -   [[hbm-oom]]
-   **Concepts**:
    -   [[megascale]]
-   **Entities**:

    -   [[cloud-tpu]]
    -   [[tensorcore]]
    -   [[sparsecore]]
    -   [[jax]]
    -   [[xla]]

    -   [[cloud-logging]]

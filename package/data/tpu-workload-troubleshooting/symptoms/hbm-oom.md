---
title: HBM Out Of Memory (HBM OOM / Error Code E1000)
description: Accelerator High Bandwidth Memory (HBM) capacity exhaustion during XLA compilation or runtime execution on TPUs, emitting RESOURCE_EXHAUSTED errors.
type: symptom
internal_only: false
tags: [tpu, pathways, out_of_memory, training, inference]
created: 2026-09-28
updated: 2026-11-11
---


# HBM Out Of Memory (HBM OOM / Error Code E1000)

## Overview

High Bandwidth Memory (HBM) Out Of Memory occurs when the aggregate memory
required for accelerator execution exceeds the physical HBM capacity of the TPU
device (e.g., 16 GiB on TPU v4/v5e, 32 GiB on TPU v6e, 96 GiB on TPU v5p, or 192
GiB on TPU7x).

XLA checks that the aggregate size of all necessary static allocations fits in
the device's fixed HBM across six categories:

-   **Program inputs and outputs**: Training batches, model weights, and
    optimizer states.
-   **TPU temporaries**: Dynamic memory required for intermediate calculations
    (e.g., activations, gradients, and fusion scratch buffers).
-   **Compiled binary**: Machine code for both TensorCore (TC) and SparseCore
    (SC).
-   **System overhead**: Reserved space for the XLA Runtime (e.g., infeed
    buffers on older TPU generations).
-   **Constants**: Constant values embedded in the HLO IR allocated on HBM.
-   **Compiler internals**: Program-level and per-HLO allocations (e.g., routing
    info for nodes in the mesh).

HBM exhaustion can occur either **statically at compile time** (Error code
`E1000`, `Category: Compile Time: HBM OOM`) when XLA verifies that allocations
exceed device capacity, or **dynamically at runtime** during buffer allocation.

## Log Signatures

### 1. Runtime HBM Allocation Failure

Emitted by the XLA runtime when attempting to allocate a device buffer that
exceeds remaining HBM:

```
XlaRuntimeError: RESOURCE_EXHAUSTED: Allocation (size=107374182400) would exceed memory (size=17179869184) :: #allocation7 [shape = 'u8[327680,327680]{1,0:T(8,128)(4,1)}', space=hbm, size = 0xffffffffffffffff, tag = 'output of xor_convert_fusion@{}'] :: <no-hlo-instruction>
```

On Pathways MaxText RL / vLLM decode workloads, runtime HBM exhaustion can also
surface as:

```text
RESOURCE_EXHAUSTED: Execute event error: E0100: RuntimeBufferAllocationFailure
```

*(for example requesting 704M with only 110M free), where the HBM budget is
exhausted by `hbm_utilization_vllm` KV cache reservation combined with low
`ici_tensor_parallelism` and `RoutedMoE` router-replay intermediates. Mitigate
with `ici_tensor_parallelism=4` and `hbm_utilization_vllm=0.75`
(`MaxText PR 5202`). Also note that if `k8s_container` logs have passed their
30-day retention, reconstruct workload history from 400-day
`cloudaudit.googleapis.com/activity` logs.)*

*(On a Gpu machine, the corresponding error appears as: `XlaRuntimeError:
RESOURCE_EXHAUSTED: Out of memory while trying to allocate 214748364800
bytes.`)*

### 2. Compile-Time HBM OOM with Component Breakdown (TC vs SC)

Emitted when the compiler detects that the combined TensorCore and SparseCore
static requirements exceed total HBM:

```
RESOURCE_EXHAUSTED: TPU TensorCore Hbm usage: 34.82G, SparseCore Hbm usage 174.10G, exceeding available bytes: 95.74G
```

### 3. Compile-Time HBM OOM (Permanent Compiler Error)

Emitted when aggregate allocations exceed device capacity during the
scheduling/allocation pass:

```
RESOURCE_EXHAUSTED: XLA:TPU compile permanent error. Ran out of memory in memory space hbm. Used 49.34G of 32.00G hbm. Exceeded hbm capacity by 17.34G.
```

## Verification Steps & Distinctions

### 1. Confirm the Memory Space

Examine the error traceback in worker application logs:

-   Look for `space=hbm` or `memory space hbm`.
-   If the error contains `space=hbm` or mentions `TensorCore Hbm usage` /
    `SparseCore Hbm usage`, the issue is definitively accelerator HBM
    exhaustion.

### 2. Distinguish from Host RAM Coordinator OOM

It is critical to distinguish HBM OOM from TPU Coordinator Host RAM OOM
([[tpu-coordinator-oom]]):

| Dimension | HBM OOM (`symptoms/hbm-oom.md`) | TPU Coordinator OOM (`symptoms/tpu-coordinator-oom.md`) |
| :---------- | :--------------------------- | :------------------------------------- |
| **Physical Memory** | Accelerator Device HBM (16 GiB – 192 GiB per TPU chip) | Host VM System RAM (typically 128 GiB – 512+ GiB per host) |
| **Crash Mechanism** | Handled exception: `jax.errors.XlaRuntimeError` or XLA compilation failure (`E1000`) | Unhandled kernel kill: Linux OOM killer / Kubelet eviction |
| **Exit Code** | Process exits with standard failure code (typically `Exit Code 1`) | Process terminated abruptly with `Exit Code 137` (`SIGKILL` / `OOMKilled`) |
| **Log Signature** | `RESOURCE_EXHAUSTED: Allocation ... space=hbm` or `Ran out of memory in memory space hbm` | `Container killed by OOM`, `Killed process ... (python3)` |
| **Root Cause** | Tensor shapes, batch size, activation memory, missing sharding, remat settings | Host memory leak (e.g. `--megascale_grpc_enable_xor_tracer`), data loaders, CPU queue buildup |

### 3. Profile Peak Memory with XProf

To identify which operations and tensors are consuming HBM:

-   Trace the application with the exception-safe context manager
    `jax.profiler.trace("/tmp/xprof")`.
-   Open **Memory Viewer** in [[xprof]]:
    `xprof --logdir=/tmp/xprof/ --port=6006` and select **HBM** under *Memory
    Types*.
-   Inspect the **HLO Ops at Peak Memory Allocation** buffer charts (*Program
    Inputs and Outputs* and *TensorCore and SparseCore Temporaries*) to identify
    whether the peak is driven by parameters, un-sharded tensors, padding waste,
    or intermediate temporaries.

## Playbooks & Root Causes

Follow the step-by-step triage workflow in [[hbm-oom-triage]]. Root causes
generally fall into three categories:

1.  **Scenario 1 — TensorCore vs SparseCore Imbalance**: Embedding tables
    consume excessive HBM stack or heap on SparseCore. Mitigated via
    `--xla_sc_num_serialized_tables_to_optimize_hbm`, reduced
    `maximum_parallel_iterations`, 32B (8-float) embedding table alignment, and
    mod-sharding embedding tables across chips.
2.  **Scenario 2 — Unexpectedly Large Allocations (`> 50%` of HBM limit)**:
    Almost always a configuration error rather than a hardware capacity issue.
    Check the XLA label of large allocations for JAX source hints, remove
    leftover `jax.debug.print()` calls (which force full tensor materialization
    in HBM for CPU transfer and break fusion), and fix mesh shapes or missing
    sharding annotations that cause XLA to default to full tensor replication on
    a single chip.
3.  **Scenario 3 — Aggregate Allocations Exceeded**: Model parameters and
    activation footprints exceed physical capacity. Mitigated via micro-batching
    (reducing activation memory from $M$ to $M/n$), buffer donation
    (`donate_argnums`), gradient checkpointing (`jax.checkpoint` / `jax.remat`),
    mixed precision (`bfloat16`), dimension alignment to multiples of 128
    (minor-most) and 8 (second-minor), and `XLA::Rematerialization` / memory
    compiler flags (`--xla_tpu_max_hbm_size_mib`,
    `--xla_tpu_rematerialization_algo=PEAK_PRIORITY`,
    `--xla_tpu_rematerialization_max_block_size_limit=32`,
    `--xla_tpu_rematerialization_block_effort_factor=10.0`,
    `--xla_tpu_pre_fusion_remat=true`, and
    `--xla_tpu_impure_enable_packed_bf16_types_to_s32=false`).

## Connections

-   **Workflows**:
    -   [[hbm-oom-triage]]
    -   [[general-ml-debugging]]
-   **Actions**:
    -   [[analyze-hbm-oom]]
    -   [[query-workload-logs]]
    -   [[inspect-hlo-dumps]]
-   **Playbooks**:
    -   [[hbm-oom-triage]]
    -   [[tpu-sdk-debugging-overview]]
    -   [[layered-debugging-framework]]
-   **Symptoms**:
    -   [[tpu-coordinator-oom]]
    -   [[slow-step-time]]
-   **Concepts**:
    -   [[ecc-errors]]
-   **Entities**:

    -   [[cloud-tpu]]
    -   [[tensorcore]]
    -   [[sparsecore]]
    -   [[jax]]
    -   [[xla]]

    -   [[xprof]]

    -   [[cloud-logging]]

---
title: HBM Out Of Memory (HBM OOM) Triage Playbook
description: Playbook for investigating and resolving TPU High Bandwidth Memory (HBM) exhaustion using XProf Memory Viewer, buffer analysis, and optimization scenarios.
type: playbook
internal_only: false
tags: [tpu, out_of_memory, training]
created: 2026-09-28
updated: 2026-10-22
---


# HBM Out Of Memory (HBM OOM) Triage Playbook

## Overview

High Bandwidth Memory (HBM) Out Of Memory (OOM) errors occur when a workload
requires more accelerator device memory than physically available on the TPU
chip (ranging from 16 GiB on TPU v4/v5e to 32 GiB on TPU v6e, 96 GiB on TPU v5p,
and 192 GiB on TPU7x).

XLA performs compile-time checks to verify that the aggregate size of all static
allocations fits within the device's fixed HBM capacity across six categories:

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
    information for nodes in the mesh).

When an HBM OOM occurs, XLA emits `RESOURCE_EXHAUSTED` with error code `E1000`
(Compile Time HBM OOM) or runtime allocation errors. This playbook provides a
systematic methodology using **XProf's Memory Viewer** to visualize memory
allocations, identify peak usage contributors, and apply targeted mitigations.

### Capturing an XProf Profile

To generate an XProf profile for an OOMing JAX program, wrap the compiled
function in `jax.profiler.trace` (prefer `jax.profiler.trace` over
`jax.profiler.start_trace`/`jax.profiler.stop_trace` because the context manager
handles profiling in an exception-safe manner even when an OOM occurs):

```python
import jax
from jax import random
import jax.numpy as jnp


@jax.profiler.trace("/tmp/xprof")
@jax.jit
def oom():
  a = random.normal(random.PRNGKey(1), (327680, 327680), dtype=jnp.bfloat16)
  return a @ a


if __name__ == "__main__":
  oom()
```

Start the XProf server locally:

```bash
pip install xprof
xprof --logdir=/tmp/xprof/ --port=6006
```

Open `http://localhost:6006`, select **Memory Viewer** from the *Tools*
dropdown, and select **HBM** in the *Memory Types* dropdown (selected by
default).

## Diagnostic Steps

### 1. Classify the Failure from Logs

Inspect the error logs to categorize the HBM OOM into one of three triage
scenarios:

-   **Scenario 1: Explicit TC vs SC breakdown**: The log reports `TPU TensorCore
    Hbm usage: X, SparseCore Hbm usage Y, exceeding available bytes: Z`. The
    combined static TensorCore (TC) + SparseCore (SC) usage exceeds the HBM
    limit.
-   **Scenario 2: Single unexpectedly large allocation**: The log reports
    `Ran out of memory in memory space hbm` and lists one or more allocations
    individually consuming $>50\%$ of the physical HBM limit.
-   **Scenario 3: Aggregate allocations exceeded**: The log reports
    `Ran out of memory in memory space hbm` and no single allocation is
    unexpectedly large. The program runs out of capacity due to the aggregate
    sum of normal buffers.

--------------------------------------------------------------------------------

### 2. Analyze Peak Memory Allocation in XProf

In the XProf Memory Viewer, navigate to the **HLO Ops at Peak Memory
Allocation** section, which displays three buffer charts at the peak memory
usage point:

1.  **Program Inputs and Outputs**: Training batches, model weights, optimizer
    states, etc.
2.  **TensorCore Temporaries**: Dynamic memory required for intermediate
    calculations on TensorCores (activations, gradients, fusion scratch spaces).
3.  **SparseCore Temporaries**: Dynamic memory required for SparseCore embedding
    buffers and table shuffles.

Hover over the buffer charts to inspect the buffer details card:

-   **Size, Shape, and Data Type**: Check whether large tensors are allocated in
    32-bit floats (`float32`) rather than `bfloat16`.
-   **Allocation Type**: Identifies whether the buffer is an input, temporary,
    or output, and whether temporary buffers have high or long-lasting
    lifetimes.
-   **Padding Information**: Identifies memory wasted due to TPU dimension
    alignment.

--------------------------------------------------------------------------------

### 3. Scenario-Specific Diagnosis

#### Scenario 1. Balance TensorCore and SparseCore Usage

If the error explicitly breaks down usage (`TC Hbm usage: X, SC Hbm usage Y`),
compare the two values to identify the bottleneck:

-   **High SparseCore Usage**:
    -   *Optimize HBM stack usage*: HBM stack memory consumption scales with
        `feature_width`, `max_unique_nz_per_row`, and `logical_replica_count`.
        Tune `--xla_sc_num_serialized_tables_to_optimize_hbm` to serialize the
        processing of embedding tables at the cost of reduced parallelism.
    -   *Check padding overhead*: SparseCore aligns embedding tables to 32B (8
        floats). Tables with small feature widths (< 8 floats) incur significant
        padding overhead, wasting HBM.
    -   *Reduce heap usage*: High values for `maximum_parallel_iterations`
        increase the amount of input data prefetched into the HBM heap. Lowering
        this value frees significant memory.
    -   *Verify sharding*: Ensure embedding tables are properly mod-sharded
        across all chips (see
        [OpenXLA SparseCore documentation](https://openxla.org/xla/sparsecore)).
-   **High TensorCore Usage**:
    -   Proceed to Scenario 2 and Scenario 3.
-   **Balanced**:
    -   If neither is individually excessive but the sum exceeds chip capacity,
        lower usage across both components using recommendations from all three
        scenarios.

#### Scenario 2. Out of Memory Due to Unexpectedly Large Allocations

If `Ran out of memory in memory space HBM` is accompanied by one or more
allocations exceeding $50\%$ of the HBM limit, it is almost never a hardware
capacity issue—it is typically a configuration error. Check the **XLA label**
(if present) on the large allocations for hints on their JAX source code:

-   **Remove Debugging Artifacts**: Using `jax.debug.print()` in large-scale
    runs forces the compiler to materialize the full tensor in HBM to transfer
    it to the CPU, breaking fusion and spiking peak memory usage. Remove any
    leftover `jax.debug.print()` calls.
-   **Fix Inefficient Mesh Shapes or Sharding**: Incorrect mesh shapes or
    missing sharding annotations cause the compiler to default to
    **replication**, forcing XLA to fit huge global tensors onto a single chip.
    Check the shapes of large allocations and verify sharding is specified and
    propagated by XLA.

#### Scenario 3. Out of Memory Due to Aggregate Allocations

When no single allocation is anomalously large, visualize the memory profile in
XProf Memory Viewer to identify top peak contributors, then apply the
optimization steps below.

## Mitigations & Resolutions

### 1. Adjust Configuration (Scenario 3.A)

-   **Reduce Batch Size**: Memory for intermediate activations and gradients is
    directly proportional to batch size. Reducing batch size lowers peak memory
    but alters training dynamics and usually requires retuning learning rate,
    momentum, or optimizer hyperparameters.
-   **Micro-Batching (Safe Alternative)**: If reducing global batch size or
    increasing chip count is not viable, split each batch of size $M$ into $n$
    micro-batches, run the forward and backward pass for each micro-batch, and
    accumulate gradients before updating weights. This reduces activation memory
    to $M/n$. *Trade-offs*: Increases step time due to multiple forward/backward
    passes; large differences between model and micro-batch sizes can affect
    convergence.
-   **Donate Input Buffers (`donate_argnums`)**: When an input buffer is no
    longer needed after a computation and matches the shape and element type of
    an output, pass `donate_argnums` to `jax.jit` to reuse the input buffer in
    place. If applied incorrectly, JAX raises a clear error rather than
    corrupting data.
-   **Enable Mixed Precision (`bfloat16`)**: Use `bfloat16` or quantization
    (`int8`, etc.) for the largest tensors if model architecture and numerical
    quality requirements allow.

### 2. Optimize Architecture and Sharding (Scenario 3.B)

-   **Use Newer TPU Generations**: Switch to newer TPU generations with higher
    HBM per chip if available.
-   **Run on a Larger Chip Topology**: Shard model weights across more chips
    when the model topology exceeds current chip capacity.
-   **Implement Advanced Sharding Techniques**: Explore multi-dimensional data,
    tensor, or pipeline parallelism, and specify sharding hints
    (`jax.lax.with_sharding_constraint`) for intermediate values and outputs.
    Note that splitting tensors across chips increases network communication
    overhead.
-   **Use JAX Host Offloading**: Offload large activations or optimizer states
    to host CPU DRAM (`activation offloading` / `optimizer state offloading`).
    *Caution*: CPU RAM is typically only ~3x TPU HBM, and moving large tensors
    between TPU HBM and CPU RAM across PCIe can severely degrade step time.

### 3. Check Tensor Padding and Alignment (Scenario 3.C)

To achieve peak matrix unit performance on TPUs, XLA pads tensor
dimensions—typically to multiples of **128** for the minor-most dimension and
**8** for the second-minor dimension. This padding affects both input arrays and
intermediate HLO temporaries:

-   **Audit Shapes of Large Buffers**: Hover over buffers in the XProf Memory
    Viewer to inspect the buffer details card and padding percentage.
    -   *Example*: A shape of `(129, 1024)` is padded to `(256, 1024)`,
        resulting in nearly 50% memory waste.
    -   *Correction*: A shape of `(128, 1024)` requires no padding and incurs 0%
        memory waste.
-   **Align Dimensions**: Ensure large tensor dimensions (batch size, embedding
    dimension, hidden size) are multiples of 128, keeping in mind that changing
    model dimensions alters model behavior and dataset compatibility.

### 4. Tune Key Memory and Rematerialization XLA Flags (Scenarios 3.D & 3.E)

If the model is close to fitting in memory:

-   **Manual Checkpointing (`jax.checkpoint` / `jax.remat`)**: Decorate model
    layers with `jax.checkpoint` under `jax.grad` to control which intermediates
    are saved on the forward pass versus recomputed on the backward pass,
    trading compute FLOPs for HBM.
-   **XLA Rematerialization & Memory Flags**: As a last resort, tune
    [OpenXLA key memory flags](https://openxla.org/xla/flags_guidance#memory_flags)
    or force the `XLA::Rematerialization` pass to prioritize memory savings via
    `XLA_FLAGS`:

| Flag | Description | Impact / Trade-Off |
| :------------------------------------------------------- | :---------- | :-------- |
| `--xla_tpu_impure_enable_packed_bf16_types_to_s32=false` | Disables packing two `bf16` values into an `s32` register, which can otherwise increase peak live buffer sizes. | Saves ~1 GB of HBM on a 70B LLM at a ~1–2% step time cost. |
| `--xla_tpu_max_hbm_size_mib=<mib>` | Manually sets the limit on HBM size used by the `XLA::Rematerialization` pass. | Forces the compiler to work harder to fit the program into a limit smaller than actual physical HBM. |
| `--xla_tpu_rematerialization_algo=PEAK_PRIORITY` | Focuses rematerialization efforts at points of peak memory usage. | More efficient for aggressive memory reduction than the default algorithm. |
| `--xla_tpu_rematerialization_max_block_size_limit=32` | Controls the maximum number of instructions in a block that can be rematerialized at once. | Allows greater memory savings at the cost of **significantly increased compile time**. |
| `--xla_tpu_rematerialization_block_effort_factor=10.0` | Defines the amount of effort (compile time) spent searching for blocks to rematerialize. | Higher values perform a more exhaustive search for memory savings at the cost of **increased compile times**. |
| `--xla_tpu_pre_fusion_remat=true` | Enables an additional Rematerialization pass *before* the fusion pass. | Finds additional memory savings, but increases compile times and may **potentially impact numerical stability**. |

--------------------------------------------------------------------------------

### Summary of Interventions

| Intervention | Safe to Do? (Program Behavior) | Potential Gains | Telltale Signs in XProf / Logs |
| :------------------- | :------------------ | :---------- | :------------------------- |
| **Using advanced sharding techniques** | **Yes.** Preserves numerical correctness, though splitting tensors across chips adds network communication overhead. | **Massive gains** (up to 256x reduction) | Unexpectedly large individual allocations in Memory Viewer (e.g., a single tensor replicated across all TPUs that is 256x larger than others); active arrays showing as un-sharded in TensorBoard hooks. |
| **Reducing batch size** | **No.** Alters training dynamics and usually requires retuning the learning rate (**Micro-batching** is a safe alternative that reduces memory to $M/n$ without changing behavior). | **Massive gains** (can save a factor of thousands) | "Temporaries" failing to allocate during gradient calculations; seeing `"JVP"` in the operation name and many batch-size-shaped tensors in the memory profile. |
| **Enabling mixed precision (`bfloat16`)** | **Risky.** Alters numerical precision, which can change experiment results or cause convergence failure. | **Moderate gains** (~2x reduction, halving memory usage) | Memory Viewer confirms that the largest tensors are currently utilizing 32-bit floats (`float32`). |
| **Manual checkpointing (`jax.checkpoint`)** | **Yes.** Does not alter behavior; trades computation time (FLOPs) to save memory by recomputing tensors instead of storing them. | **Large gains** (e.g., only half of activations need to exist in memory at the same time) | Multiple tensors of the exact same size filling up memory during a backward pass, often accompanied by `"JVP"` in the operation name. |
| **Donating input buffers (`donate_argnums`)** | **Yes.** Maintains experiment integrity; if applied incorrectly, it throws a clear error message rather than corrupting data. | **Marginal gains** (~1% memory savings) | No specific telltale sign, but considered a "free win" always worth trying. |
| **Changing model dimensions** | **No.** Directly alters model behavior; modifying input/output dimensions can break dataset compatibility. | **Variable gains** depending on hidden dimension or layer reductions | XProf Memory Viewer shows large memory wasted on "padding" because array dimensions are not powers of two or multiples of 128 (e.g., dimension `2050` instead of `2048`, or `(129, 1024)` padded to `(256, 1024)`). |
| **Host offloading (CPU)** | **Yes (numerically)**, **No (performance)**. Mathematically safe, but a performance "foot gun" that can cause severe speed bottlenecks from CPU–TPU transfers. | **Marginal gains** (host CPU has only ~3x the memory of the TPU) | Last resort for massive optimizer states or memory-heavy data preparation/pre-processing steps. |

## Connections

-   **Workflows**:
    -   [[hbm-oom-triage]]
    -   [[general-ml-debugging]]
-   **Actions**:
    -   [[analyze-hbm-oom]]
    -   [[query-workload-logs]]
    -   [[inspect-hlo-dumps]]
-   **Playbooks**:
    -   [[tpu-sdk-debugging-overview]]
    -   [[layered-debugging-framework]]
    -   [[general-ml-debugging]]
-   **Symptoms**:
    -   [[hbm-oom]]
    -   [[tpu-coordinator-oom]]
    -   [[slow-step-time]]
-   **Concepts**:
    -   [[ecc-errors]]
    -   [[known-issues]]
-   **Entities**:

    -   [[cloud-tpu]]
    -   [[tensorcore]]
    -   [[sparsecore]]
    -   [[jax]]
    -   [[xla]]

    -   [[xprof]]

    -   [[cloud-logging]]

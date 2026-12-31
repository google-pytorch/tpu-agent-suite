---
title: "Pallas TPU API Reference"
type: concept
tags: [tpu-kernel-development, pallas, tpu, api-reference]
created: 2026-07-16
updated: 2026-11-18
sources: 0
human_reviewed: false
---

# Pallas TPU API Reference

This document provides a comprehensive reference of the Pallas API specifically
for TPU. It is intended for use by Gemini agents and developers writing custom
high-performance kernels for Google TPUs.

## Core Pallas APIs (`jax.experimental.pallas`)

The following APIs are the foundational building blocks of the Pallas
programming model.

### Kernel Invocation

-   **`pallas_call`**
    -   **Signature:** `pallas_call(kernel, out_shape, *, grid_spec=None,
        grid=(), in_specs=no_block_spec, out_specs=no_block_spec,
        scratch_shapes=(), input_output_aliases={}, debug=False,
        interpret=False, name=None, compiler_params=None, cost_estimate=None,
        metadata=None)` (JAX 0.12.0.1)
    -   **Description:** Invokes a Pallas kernel on some inputs. Returns a
        function that can be called on array arguments.
    -   **Key Arguments:**
        -   `kernel`: The kernel function, receiving a Ref for each input and
            output.
        -   `out_shape`: A PyTree of `jax.ShapeDtypeStruct` describing the shape
            and dtypes of outputs.
        -   `grid`: The iteration space as a tuple of integers.
        -   `in_specs`, `out_specs`: PyTrees of `BlockSpec` with structure
            matching inputs/outputs.
        -   `scratch_shapes`: PyTree of backend-specific temporary objects
            (e.g., semaphores).
        -   `compiler_params`: Optional backend-specific dataclass (e.g.,
            `pltpu.CompilerParams`).
        -   `interpret`: If True, runs the kernel on CPU (useful for debugging).
-   **`kernel(body, out_type, *, mesh, scratch_types=(), compiler_params=None,
    ...)`**: Runs `body` once per core of `mesh`, for multi-core TPU kernels.
    It replaces **`core_map(mesh, *, compiler_params=None, ...)`**, a
    decorator taking the mesh, which JAX 0.12 deprecates in favour of
    `pl.kernel`.

### Tiling and Memory Mapping

-   **`BlockSpec`**
    -   **Signature:** `BlockSpec(block_shape=None, index_map=None,
        pipeline_mode=None, *, memory_space=None)`
    -   **Description:** Specifies how an array should be sliced for each
        invocation of a kernel.
    -   **Arguments:**
        -   `block_shape`: Sequence of `int | None` or `BlockDim` types (e.g.
            `pl.Element`, `pl.Squeezed`, `pl.Blocked`, `pl.BoundedSlice`).
            Specifies the size of the block dimension. `None` is a squeezed
            dimension.
        -   `index_map`: A function mapping grid indices to block offsets. Must
            return a tuple of the same length as `block_shape`.
        -   `memory_space`: Where the block should reside (e.g., `pltpu.VMEM`
            for TPU SRAM).
        -   `pipeline_mode`: E.g., `pl.Buffered(2)` for double-buffering
            configurations (`buffer_count` is required).
-   **`GridSpec`**
    -   **Signature:** `GridSpec(grid=(), in_specs=no_block_spec,
        out_specs=no_block_spec, scratch_shapes=())`
    -   **Description:** Encodes the grid parameters for `pallas_call` natively
        into one object.
-   **`Slice(start, size, stride=1)`**: Represents a memory slice.
-   **`ds(start, size)`**: Shorthand for creating a `Slice` (Dynamic Slice).

### Grid Intrinsics

-   **`program_id(axis)`**: Returns the current grid index along the specified
    axis.
-   **`num_programs(axis)`**: Returns the total size of the grid along the
    specified axis.

### Memory Operations

-   **`ref[...]`** / **`ref[idx] = val`**: Read and write a VMEM or SMEM
    `Ref`. For a masked read or write on TPU use `pltpu.load(ref, *,
    mask=None)` and `pltpu.store(ref, val, *, mask=None)` (see below).
-   **`ANY`**: A generic memory space, usually representing HBM.
-   `load`/`store` with `idx`, `other`, `cache_modifier` and
    `eviction_policy`, the `atomic_*` operations, `max_contiguous` and `dot`
    are the Triton (GPU) API: they live in `jax.experimental.pallas.triton`,
    not in `jax.experimental.pallas` or `pltpu`, and do not apply to TPU
    kernels.

### Math and Logic

-   **Matrix multiplication**: there is no `pl.dot`. Use `jnp.dot` /
    `jax.lax.dot_general` with `preferred_element_type=jnp.float32` (int32 for
    int8 operands); Mosaic lowers it to `tpu.matmul` on the Matrix Unit (MXU).
-   **`broadcast_to(x, shape)`**: Broadcasts a value to a given shape.
-   **`cdiv(a, b)`**: Ceiling division.
-   **`multiple_of(x, n)`**: A compiler hint asserting that `x % n == 0`.
-   **`next_power_of_2(n)`**: Computes the next power of two.
-   **`pltpu.reciprocal(x, *, approx=False, full_range=True)`**: Computes the
    reciprocal. Reaching it as `pl.reciprocal` is deprecated in JAX 0.12.

### Scoping and State

-   **`run_scoped(f, *args, **kwargs)`**: Creates a new scope for memory
    allocations (using `Ref`).
-   **`run_state(f)`**: Turns a function on `Ref`s into a function on values
    (returns a callable `T -> T`).

### Control Flow

-   **`loop(lower, upper, *, init_carry=None, step=1, unroll=None)`**: A
    decorator for a loop over `[lower, upper)`.
-   **`when(condition)`**: A decorator for conditional execution.

### Debugging

-   **`debug_print(fmt, *args)`**: Prints values during kernel execution (use
    with caution).
-   **`debug_check(condition, msg)`**: Asserts a condition during execution.

--------------------------------------------------------------------------------

## TPU-Specific APIs (`jax.experimental.pallas.tpu`)

Imported as: `from jax.experimental.pallas import tpu as pltpu`

### Memory Spaces

-   **`pltpu.VMEM`**: Vector Memory (SRAM). The primary on-chip storage for
    array data.
-   **`pltpu.SMEM`**: Scalar Memory (SRAM). For scalar values and control logic.
-   **`pltpu.CMEM`**: Common Memory. Used for shared constants or low-latency
    common storage. JAX's `tpu_info.py` gives it a capacity only on TPU v4 and
    v4i; it is 0 on v5e, v5p, v6e and TPU7x.
-   **`pltpu.HBM`**: High-Bandwidth Memory (DRAM). Off-chip storage.
-   **`pltpu.SEMAPHORE`**: Dedicated memory space for synchronization
    primitives.

### DMA and Data Movement

-   **`pltpu.async_copy(src_ref, dst_ref)`**: Initiates an asynchronous DMA
    transfer between memory spaces (e.g., HBM to VMEM).
-   **`pltpu.sync_copy(src_ref, dst_ref)`**: Performs a synchronous DMA
    transfer.
-   **`pltpu.make_async_copy(src_ref, dst_ref, sem)`**: Issues a DMA copying
    from `src_ref` to `dst_ref`.
-   **`pltpu.make_async_remote_copy(src_ref, dst_ref, send_sem, recv_sem,
    device_id, device_id_type=None)`**: Creates a description of a remote copy
    operation (RDMA) to `device_id`. Both semaphores should be waited on using
    the descriptor on both source and target devices (`wait_send()`,
    `wait_recv()`). JAX 0.12 deprecates `pl.DeviceIdType` and the
    `device_id_type=` parameter.

### Synchronization

-   **`pl.semaphore_signal(sem_or_view, inc=1, *, device_id=None,
    core_index=None)`**: Increments a semaphore, on another device if
    `device_id` is given.
-   **`pl.semaphore_wait(sem_or_view, value=1, *, decrement=True)`**: Blocks
    until the semaphore reaches `value`, then decrements it by that amount.
-   **`pl.semaphore_read(sem_or_view)`**: Returns the current value of a
    semaphore.
-   The three semaphore operations live in `pl`, not `pltpu`.
-   **`pltpu.core_barrier(sem, *, core_axis_name)`**: A barrier across the
    cores along `core_axis_name`.
-   **`pltpu.get_barrier_semaphore()`**: Retrieves a specialized semaphore for
    inter-core synchronization.
-   **`pltpu.dma_semaphore()`**: A specialized semaphore for DMA operations.

### TPU Intrinsics

-   **`pltpu.bitcast(x, dtype)`**: Reinterprets the bits of a value as a
    different data type.
-   **`pltpu.roll(x, shift, axis)`**: Performs a roll operation on an array.
-   **`pl.delay(nanos)`**: Inserts a delay of `nanos` nanoseconds (useful for
    fine-grained timing). It is in `pl`, not `pltpu`, and takes nanoseconds,
    not cycles. There is no `pltpu.repeat`; use `jnp.repeat` /
    `jnp.broadcast_to`.
-   **`pltpu.sample_block(...)`**: Used for block-sparse or sampled memory
    access.

### Pipelining

-   **`pltpu.emit_pipeline`**
    -   **Signature:** `emit_pipeline(body, *, grid, in_specs=(),
        out_specs=(), tiling=None, core_axis=None, core_axis_name=None,
        dimension_semantics=None, trace_scopes=True, no_pipelining=False,
        output_wait_read_only=False)` (JAX 0.12.0.1)
    -   **Description:** Creates a function to emit a manual pallas pipeline.
        Has the same semantics as `pallas_call` but is meant to be called inside
        `pallas_call` for nesting grids. Useful for separating windowing
        strategies for communication and computation.
    -   **Arguments:**
        -   `core_axis`: optional int, indicates whether to partition the grid
            along the core axis.
-   **`pltpu.BufferedRef`**: A helper class to automate VMEM double buffering in
    pallas pipelines. Manages `window_ref`, the slot indices
    `copy_in_slot`, `wait_in_slot`, `copy_out_slot` and `wait_out_slot`,
    `sem_recvs`, and `sem_sends`.
-   **`pltpu.PrefetchScalarGridSpec(num_scalar_prefetch, grid=(),
    in_specs=no_block_spec, out_specs=no_block_spec, scratch_shapes=())`**:
    Optimization for prefetching scalar values into SMEM.
-   **`pl.Buffered(buffer_count, use_lookahead=False)`**: Used in `BlockSpec`
    to enable automatic multi-buffering and prefetching.

### Random Number Generation

-   **`pltpu.prng_seed(seed)`**: Initializes the TPU-native PRNG state.
-   **`pltpu.prng_random_bits(shape)`**: Generates random bits (int32) using
    the TPU hardware generator. It takes no dtype.

### Compiler Configuration

-   **`pltpu.CompilerParams`**
    -   **Signature:** `CompilerParams(dimension_semantics=None,
        allow_input_fusion=None, vmem_limit_bytes=None, collective_id=None,
        has_side_effects=False, flags=None, internal_scratch_in_bytes=None,
        serialization_format=1, disable_bounds_checks=False,
        disable_semaphore_checks=False, skip_device_barrier=False,
        allow_collective_id_without_custom_barrier=False,
        shape_invariant_numerics=True, use_tc_tiling_on_sc=None,
        needs_layout_passes=True, fuse_transposed_lhs_in_matmul=False,
        opt_level=None)` (JAX 0.12.0.1; there is no `kernel_type`)
    -   **Description:** Mosaic TPU compiler parameters.
    -   **Key Attributes:**
        -   `dimension_semantics`: A list of dimension semantics for each grid
            dimension of the kernel: "parallel" (`pltpu.PARALLEL`),
            "arbitrary" (`pltpu.ARBITRARY`), "core_parallel" or
            "subcore_parallel". Other strings, such as "loop" or "sequential",
            fail to parse.
        -   `vmem_limit_bytes`: Overrides the default VMEM limit for a kernel
            (use with `--xla_tpu_scoped_vmem_limit_kib`).
        -   `collective_id`: Indicates which barrier semaphore to use for the
            kernel.
-   **`pltpu.PARALLEL`**: Semantic hint that a grid dimension can execute in any
    order.
-   **`pltpu.ARBITRARY`**: Semantic hint for grid dimensions that must execute
    sequentially.

--------------------------------------------------------------------------------

## Common TPU Patterns

### Manual Pipelining with Semaphores

```python
# Allocate the semaphore as scratch in pallas_call
# scratch_shapes=[pltpu.SemaphoreType.DMA]

def kernel(x_ref, y_ref, sem):
    copy = pltpu.make_async_copy(x_ref, y_ref, sem)
    copy.start()

    # Do work while copying
    ...

    copy.wait()  # y_ref is written. wait_read() (x_ref's read only) waits on
                 # the source semaphore: make_async_copy(..., src_sem=...)
```

`wait_send()` / `wait_recv()` belong to a remote copy
(`pltpu.make_async_remote_copy`, two semaphores); on a local copy
`wait_send()` raises `RuntimeError`.

### Megacore Parallelism

```python
# Parallelize across both TensorCores on a TPU v4/v5p chip
compiler_params = pltpu.CompilerParams(
    dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL)
)
pl.pallas_call(..., compiler_params=compiler_params)
```

### Semaphore Types

-   **`pltpu.SemaphoreType.DMA`**: Optimized for DMA tracking.
-   **`pltpu.SemaphoreType.REGULAR`**: General purpose synchronization.

--------------------------------------------------------------------------------

## Implementation Constraints on TPU

-   **SRAM Limits**: VMEM/SMEM are limited: VMEM is 16 MiB per TensorCore on v4, 128 MiB on
    v5e/v6e and 64 MiB on v5p/TPU7x (JAX's chip table), and a kernel's usable
    scoped limit is lower. Large
    kernels must tile aggressively.
-   **Alignment**: Tile the last two dimensions in multiples of (8, 128)
    elements: 128 lanes in the minor dimension (512 bytes of float32, 256 of
    bfloat16) and 8 sublanes in the second-minor one. A block shape whose last
    two dimensions are neither divisible by (8, 128) nor equal to the array's
    fails to lower.
-   **Data Types**: `bfloat16` is the native high-performance type. `float32` is
    supported but often slower and uses twice the VMEM.
-   **Grid Order**: The default grid execution order is usually lexicographical,
    but this can be influenced by pipelining.

--------------------------------------------------------------------------------

## Agent Best Practices & TPU Mental Model

When writing Pallas kernels, keep the following foundational concepts in mind to
ensure performance and correctness:

### 1. The TPU Execution Model

-   **Grid vs. Core:** A single `pallas_call` executes over a multi-dimensional
    grid of blocks. *Do not confuse the grid with physical TPU cores.* JAX
    handles mapping the grid iterations to the available hardware (often
    sequentially within a single core, unless `core_axis` or `core_map` is
    used).
-   **Static Sizing:** All shapes and slice sizes inside a Pallas kernel *must*
    be statically known at compile time. You cannot use dynamic tensor values to
    determine the size of a block or loop iteration. (Use `pl.BoundedSlice` or
    `pl.ds` carefully if dynamic boundaries are strictly necessary).

### 2. Memory Hierarchy Management

-   **HBM is Slow, SRAM is Fast:** The primary goal of a Pallas kernel is to
    move data from HBM (DRAM) to VMEM (Vector SRAM), do as much math as
    possible, and move it back.
-   **Dereferencing `Ref`s:** You cannot read a `Ref` that points to HBM
    (`pl.ANY` / `pltpu.HBM`): `x_ref[...]` on it fails with "Loads are only
    allowed on VMEM and SMEM references". Copy it into VMEM first, with a
    `BlockSpec` or `pltpu.sync_copy` / `pltpu.make_async_copy`, then read the
    VMEM ref: `x = x_vmem[...]`, perform math: `y = x + 1`, and store it back:
    `y_ref[...] = y`.
-   **Double Buffering:** Pipelined `BlockSpec` inputs and outputs are
    double-buffered by default. A top-level `pallas_call` on TPU accepts only
    `pl.Buffered(1)` or `pl.Buffered(2)` (anything else raises "Only single (1)
    and double (2) buffering are supported"); deeper `pl.Buffered(n)` works
    inside `pltpu.emit_pipeline`. Two
    slots in VMEM let the TPU load the next block while computing the current
    one, and each costs a block's worth of VMEM.

### 3. TPU Hardware Units

-   **VPU (Vector Processing Unit):** Handles element-wise operations and
    standard math on arrays (using VMEM).
-   **MXU (Matrix Multiply Unit):** A highly specialized, massive systolic
    array. Reach it with `jnp.dot` / `jax.lax.dot_general` (there is no
    `pl.dot`). If you write manual nested
    loops to multiply matrices element-by-element, it will run on the VPU and be
    incredibly slow.
-   **Scu (Scalar Unit):** Handles loop counters, control flow, and scalar math.
    Lives in SMEM.

### 4. Debugging and Development

-   **Start with `interpret=True`:** Always test logic on the CPU first. It runs
    the kernel as a standard JAX scan loop, allowing you to use
    `jax.debug.print` natively and catch index-out-of-bounds errors easily.
-   **`debug_print` Caveats:** On actual TPU hardware, `debug_print` output is
    often buffered, delayed, or out of order due to massive parallelism. Use it
    sparingly.
-   **Avoid Complex Control Flow:** TPUs are SIMD (Single Instruction, Multiple
    Data) machines. Divergent control flow (`if/else` inside loops where
    conditions depend on vector data) will cause severe performance degradation
    (branch masking). Prefer `pl.when` or mathematical masking (`x * mask`).

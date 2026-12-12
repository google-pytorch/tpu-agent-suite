---
torch_tpu_version: 0.3.0
updated: 2026-12-11
---

# **XLA Compiler Flags Playbook: Lowering, Fusion & Production Tuning**

Understanding the compilation and lowering pipeline in `torch_tpu` allows engineers to inspect compiler optimizations, diagnose graph breaks, and understand how high-level PyTorch tensor operations are translated into TPU vector machine instructions. This guide outlines the execution pipeline from Python code down to hardware execution, followed by the runtime compiler flag architecture.

---

## 1. The TorchTPU Compilation & Lowering Pipeline
When you invoke `torch.compile(model, backend="tpu")`, the code passes through five distinct compilation layers:

### Stage 1: TorchDynamo (Graph Capture & Guarding)
TorchDynamo intercepts Python bytecode execution using PEP 523 hooks. It inspects Python frames, verifies tensor shape and dtype guards, and extracts computational subgraphs while leaving non-tensor Python control flow outside the graph boundary.

### Stage 2: AOTAutograd (Joint Graph Decomposition)
For training workloads, AOTAutograd captures the joint forward and backward computation graphs. It decomposes complex PyTorch operations into core ATen operators (`torch.ops.aten`), making data dependencies explicit for compiler scheduling.

### Stage 3: StableHLO Lowering
The ATen operators are converted into **StableHLO**—a backward-compatible, portable intermediate representation based on MLIR. StableHLO standardizes tensor layouts, broadcasting semantics, and custom calls.

### Stage 4: OpenXLA Compiler Optimizations
The OpenXLA compiler performs the heavy mathematical and physical optimizations:
- **Loop Fusion:** Collapsing adjacent pointwise and reduction kernels into single memory-resident loops.
- **Buffer Assignment:** Allocating tensors in on-chip Vector Memory (VMEM) or High Bandwidth Memory (HBM) and reusing memory addresses to minimize peak footprint.
- **Systolic Tiling:** Aligning matrix dimensions to the physical 256×256 MXU array structure.

### Stage 5: Low-Level Optimizer (LLO) Code Generation
LLO generates hardware binary code for the TPU cores, scheduling VPU vector load/store instructions, MXU systolic pipeline cycles, and asynchronous DMA transfers.

---

## 2. Runtime Flag Architecture & Propagation
The OpenXLA compiler and `libtpu` runtime behavior are controlled through environment variables configured prior to process startup:

- `XLA_FLAGS`: only flags registered by open-source XLA (`DebugOptions`, in `debug_options_flags.cc`), such as `xla_dump_to`, `xla_dump_hlo_as_text`, `xla_allow_excess_precision` and the `xla_tpu_detect_nan`/`xla_tpu_detect_inf` traps. torch_tpu parses it into `xla::DebugOptions`.[^xla-debug-flags]
- `LIBTPU_INIT_ARGS`: flags parsed by `libtpu` itself, including its TPU compiler flags: most `xla_tpu_*` flags,[^tt-env-table] and also unprefixed ones that open-source XLA does not register, such as `xla_enable_async_all_gather`, which MaxText sets there.[^maxtext-v5p]

The rule is registration, not prefix: a flag goes in `XLA_FLAGS` only if open-source XLA registers it. `xla_tpu_detect_nan` is registered despite its `xla_tpu_` prefix, and `xla_enable_async_all_gather` is not, despite having none.

torch_tpu locks its environment variables when the backend initializes, usually during `import torch` (the backend autoloads) or the first `torch.device("tpu")`, so set both before `import torch`.[^tt-env-lock]

```bash
# Example environment configuration for TorchTPU
export LIBTPU_INIT_ARGS="--xla_tpu_enable_async_collective_fusion=true --xla_tpu_enable_async_collective_fusion_fuse_all_reduce=true"
export XLA_FLAGS="--xla_dump_to=/tmp/xla_dumps"
```

---

## 3. Flag Injection Channels: `LIBTPU_INIT_ARGS` vs. `XLA_FLAGS`

A frequent source of misconfiguration is passing compiler flags into runtime environment variables or vice versa. The OpenXLA stack divides configuration into two separate communication channels:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ PyTorch TorchTPU Process                                                               │
├──────────────────────────────────────────┬─────────────────────────────────────────────┤
│ 1. libtpu flags                          │ 2. Open-source XLA flags                    │
│    (Passed via LIBTPU_INIT_ARGS)         │    (Passed via XLA_FLAGS)                   │
├──────────────────────────────────────────┼─────────────────────────────────────────────┤
│ • Not registered by open-source XLA      │ • Only flags registered in                  │
│   (most xla_tpu_*, plus unprefixed flags │   debug_options_flags.cc, whatever          │
│   such as xla_enable_async_all_gather)   │   their prefix:                             │
│ • Collective fusion and scheduling       │ • HLO dump flags (xla_dump_*)               │
│ • Runtime / megascale settings           │ • xla_allow_excess_precision                │
│ • Largely unpublished; no public list    │ • xla_tpu_detect_nan, xla_tpu_detect_inf    │
└──────────────────────────────────────────┴─────────────────────────────────────────────┘
```

<aside class="caution">
<b>Unknown flags abort the process.</b> <code>XLA_FLAGS</code> accepts only flags that open-source XLA registers; anything else, including most <code>xla_tpu_*</code> flags, stops the process with <code>parse_flags_from_env.cc:234] Unknown flags in XLA_FLAGS</code> (observed with libtpu 0.0.46: every <code>torchrun</code> worker died). Put <code>xla_tpu_*</code> flags in <code>LIBTPU_INIT_ARGS</code>, as JAX, torch_tpu, vllm-torchtpu and tpu-inference do. libtpu parses that as its own flags, and a flag it does not register can also fail to parse. The reverse also fails: a generic flag such as <code>--xla_dump_to</code> in <code>LIBTPU_INIT_ARGS</code> stops with <code>Unknown command line flag 'xla_dump_to'</code>.[^tt-which-var] Test any new flag with a single process before a multi-rank launch, and confirm it took effect: an HLO dump writes a <code>*.flagfile</code> listing the active flags, and the HLO or an XProf trace should show the change the flag is meant to make.
</aside>

---

## 4. Production Flags Catalog

libtpu's flag list is not published, so each flag below says where it comes from. None of the throughput effects here were measured for this page; confirm the effect on your workload.

### A. Asynchronous Collective Communication & Fusion (Multi-Host)
*   **`--xla_tpu_enable_async_collective_fusion=true`** (in `LIBTPU_INIT_ARGS`), together with **`--xla_tpu_enable_async_collective_fusion_fuse_all_reduce=true`** or **`…_fuse_all_gather=true`**: runs all-reduces / all-gathers asynchronously so they overlap with compute. OpenXLA's flag guidance documents them as sets for v5e: the all-gather set has a third flag, `xla_enable_async_all_gather=kAuto`, and the listed defaults are `true` for the base flag, `true` for `…_fuse_all_gather`, `kAuto` for `xla_enable_async_all_gather` and `false` for `…_fuse_all_reduce`, so on v5e only `…_fuse_all_reduce=true` changes anything.[^xla-flags-guidance] `xla_enable_async_all_gather` has no `xla_tpu_` prefix, but open-source XLA does not register it either, so it does not go in `XLA_FLAGS`.[^xla-debug-flags] OpenXLA's flag guidance does not publish defaults for other generations. MaxText recipes set them in `LIBTPU_INIT_ARGS`.[^maxtext-v5p]
*   **On torch_tpu, these flags overlap only collectives that share a compiled program with compute.** By default torch_tpu compiles each collective as its own "skinny" StableHLO module, which keeps it from overlapping with compute. Fusing them needs `@torch.tpu.distributed.spmd_safe` on a function that runs identically on every rank, or the opt-in compilation handshake (`TORCH_TPU_SPMD_HANDSHAKE_STAGE`).[^tt-skinny] The handshake covers only global-group collectives and rejects subgroup communication, so collectives on a sub-mesh (e.g. the `dp` or `tp` dimension of a 2D mesh) need `spmd_safe`.[^tt-handshake-global]
*   **`--xla_enable_all_reduce_combiner`**: not registered by open-source XLA (`debug_options_flags.cc` at 5715a22f), and no public source defines it, so `XLA_FLAGS` rejects it. Do not use it.[^xla-no-combiner]

### B. Compilation Cache Storage Tiers (High-Speed Restart)
*   **`TORCH_TPU_TIER2_COMPILATION_CACHE="tpu_tier2_cache"`**: a directory **name**, not a path. torch_tpu places the host-local cache at `/dev/shm/torch_tpu_cache/<name>` (shared memory), so worker processes on one host share compiled executables; `"disabled"` turns it off.[^tt-tier-cache]
*   **`TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="/mnt/disks/tpu_cache"`**: a full path (local, a shared filesystem, or a bucket URI) for the persistent cache shared across hosts and runs, so a restart reuses executables instead of recompiling.[^tt-tier-cache]

### C. Hardware Diagnostic Traps (Debugging Only)
*   **`--xla_tpu_detect_nan=true --xla_tpu_detect_inf=true`** (in `XLA_FLAGS`; unlike other `xla_tpu_*` flags, these two are registered by open-source XLA): raise an error during execution on TPU when a NaN or Inf value is detected.[^xla-debug-flags] No public source shows whether `LIBTPU_INIT_ARGS` also accepts them.
*   **Unverified on torch_tpu:** nobody has confirmed for this page that the traps fire when set through torch_tpu's `XLA_FLAGS` (for example, `x / 0` under the flag). Check that with a single process before relying on them.

---

## 5. Inspecting Lowered HLO Graphs
To verify how the compiler transforms your model and to check for fused operations:

```python
import os

# Set XLA_FLAGS before importing torch: torch_tpu reads it once, when the backend initializes
dump_dir = "/tmp/hlo_dumps"
os.makedirs(dump_dir, exist_ok=True)
os.environ["XLA_FLAGS"] = f"--xla_dump_to={dump_dir} --xla_dump_hlo_as_text"

import torch
try:
  import torch_tpu
except ImportError:
  pass

device = (
    torch.accelerator.current_accelerator()
    if torch.accelerator.is_available()
    else torch.device("cpu")
)

class SimpleModel(torch.nn.Module):
  def __init__(self):
    super().__init__()
    self.fc1 = torch.nn.Linear(1024, 4096)
    self.fc2 = torch.nn.Linear(4096, 1024)

  def forward(self, x):
    return self.fc2(torch.nn.functional.silu(self.fc1(x)))

model = SimpleModel().to(device)
compiled_model = (
    torch.compile(model, backend="tpu", dynamic=False)
    if device.type == "tpu"
    else model
)

x = torch.randn(256, 1024, device=device)
out = compiled_model(x)

if hasattr(torch, "accelerator") and torch.accelerator.is_available():
  torch.accelerator.synchronize()

assert torch.isfinite(out).all(), "Compiled output must be finite"
print("HLO graphs written to /tmp/hlo_dumps")
```

This follows torch_tpu's own dump example.[^tt-hlo-dump] Inspect the generated `.txt` files in `/tmp/hlo_dumps` to view:
- **`%fusion` clusters:** Verifying that linear layers, biases, and activations fused into single kernels.
- **Buffer allocation:** Inspecting whether intermediate tensors reside in VMEM or HBM.

---

## Next Steps
- Read **How TorchTPU works** (`index.py get torch-tpu-compilation-cache`) for how ATen ops are captured, lowered to StableHLO and compiled through PjRT, and how compiled executables are cached.
- See the **Cloud TPU performance guide** (`index.py get tpu-performance-guide`) for general TPU tuning.
- Learn how to capture execution traces in the **Performance Profiling Guide** (`index.py get torch-tpu-perf-profiling`).

---

## Sources

Read at pinned commits; none of these were re-run on a TPU for this page.

[^tt-env-table]: google-pytorch/torch_tpu@3c409572 `docs/api_reference.md:308,344` (`LIBTPU_INIT_ARGS` carries `--xla_tpu_*`; `XLA_FLAGS` rejects them).
[^tt-env-lock]: google-pytorch/torch_tpu@3c409572 `docs/api_reference.md:288-291`.
[^tt-which-var]: google-pytorch/torch_tpu@3c409572 `docs/api_reference.md:430-454` ("Which variable for which flag").
[^xla-flags-guidance]: openxla/xla@5715a22f `docs/flags_guidance.md:19-25` (columns: Default Values, Suggested Values).
[^maxtext-v5p]: AI-Hypercomputer/maxtext@2b8a7701 `src/maxtext/configs/tpu/v5p/64b.sh:42`.
[^tt-skinny]: google-pytorch/torch_tpu@3c409572 `docs/distributed_support.md:70-124`.
[^tt-handshake-global]: google-pytorch/torch_tpu@3c409572 `docs/distributed_support.md:128-132`; `src/torch_tpu/_internal/distributed/handshake.py:1202-1203`.
[^tt-tier-cache]: google-pytorch/torch_tpu@3c409572 `docs/api_reference.md:342-343,456-490`; `csrc/common/tier2_compilation_cache.cc:50-101`.
[^xla-debug-flags]: openxla/xla@5715a22f `xla/debug_options_flags.cc:2110-2119` (`xla_tpu_detect_nan`, `xla_tpu_detect_inf`); `:1914,1930,2085` (`xla_dump_to`, `xla_dump_hlo_as_text`, `xla_allow_excess_precision`). `xla_enable_async_all_gather` is not registered there (only `xla_gpu_enable_async_all_gather` appears, as a reserved name in `xla/xla.proto`).
[^xla-no-combiner]: openxla/xla@5715a22f: no `xla_enable_all_reduce_combiner` in `xla/debug_options_flags.cc` or `xla/xla.proto`; a GitHub code search (2026-12-11) found no other public source that defines it.
[^tt-hlo-dump]: google-pytorch/torch_tpu@3c409572 `docs/api_reference.md:404-428`.

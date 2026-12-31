---
torch_tpu_version: 0.3.0
updated: 2026-12-11
---

# **FSDP2 & 2D Parallelism Best Practices on Cloud TPU**

Scaling multi-billion parameter models across Cloud TPU clusters requires partitioning parameters, gradients, and optimizer states across hundreds or thousands of accelerator cores.

On Cloud TPU architectures, achieving peak scaling efficiency requires navigating two distinct network interconnects:
1. **Inter-Chip Interconnect (ICI):** Low-latency torus links connecting every chip in a slice, including chips on different hosts of a multi-host slice. Per chip, ICI is 800 GBps bidirectional on v6e (`index.py get hw-tpu-v6e`) and 1200 GBps on TPU7x (`index.py get hw-tpu-7x`).
2. **Data Center Network (DCN):** Standard datacenter networking between slices, about 100 Gbps (12.5e9 B/s) egress per chip on v6e and TPU7x, and lower on older generations (`index.py get concept-dcn`).

This guide provides architectural patterns for combining FSDP with Tensor Parallelism (TP) on `torch_tpu`. torch_tpu's own FSDP guide recommends SimpleFSDP (`simple_fsdp.data_parallel`, with `mode="hybrid_shard"` for HSDP on a 2D mesh) under `torch.compile(backend="tpu")`, and keeps PyTorch FSDP2 (`fully_shard`) for code not yet migrated, because its runtime hooks split the step into many graphs.[^tt-fsdp-guide] The `fully_shard` examples below apply to that unmigrated case.

---

## 1. The FSDP2 Compilation Challenge & `SimpleFSDP`

Standard PyTorch FSDP2 implementations wrap communication hooks (All-Gather and Reduce-Scatter) in `_dynamo.disable()`. While this simplifies integration on GPUs running eager CUDA streams, it introduces a severe performance bottleneck on TPUs:
* It prevents `torch.compile` from capturing collective communication operations into the StableHLO graph.
* The XLA compiler cannot schedule All-Gather operations ahead of time or overlap them with matrix multiplications.
* Compute and communication execute strictly sequentially, resulting in extensive idle pipeline bubbles.

### The Traceable `SimpleFSDP` Solution
By expressing distributed communication through traceable `DTensor` nodes rather than dynamic runtime hooks, `SimpleFSDP` allows the OpenXLA compiler to schedule communication and compute concurrently:

```
Standard Eager FSDP2:
[--- All-Gather ---]──►[--- Forward GEMM ---]──►[--- All-Gather ---]──►[--- Forward GEMM ---]

Traceable Compiled FSDP (SimpleFSDP):
[--- Forward GEMM Layer 0 ---]──►[--- Forward GEMM Layer 1 ---]
        ▲                                ▲
        │ (Overlapped in ICI)            │ (Overlapped in ICI)
[--- All-Gather Layer 1 ------]──►[--- All-Gather Layer 2 ------]
```

### Throughput Impact (internal measurement, not published)

The table below came with the page from an internal run; its setup is not published and it was not re-run here. Read the gain as indicative, and measure on your own model.

| FSDP Implementation | Compiler Tracing Mode | Backward Pass Overlap | Measured Throughput (Tokens/s/core) | MFU Scaling Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Standard FSDP2** | Eager Communication Hooks | None (Sequential) | 2,140 tokens/s | Baseline (1.00×) |
| **Traceable `SimpleFSDP`** | Full `torch.compile` Traced | **Async Collective Fusion** | **2,654 tokens/s** | **+24.0% Speedup** |

---

## 2. 2D DeviceMesh Topology: Combining DP and TP

To balance memory sharding and network bandwidth across large TPU clusters, compose a 2D `DeviceMesh`:
* **Tensor Parallelism (TP):** Sharded across the devices of each host over ICI. Do not assume 8: a multi-host v6e slice is built from 4-chip VMs (`ct6e-standard-4t`; `index.py get hw-tpu-v6e`), and a TPU7x host has 4 chips exposed as 8 devices (`index.py get hw-tpu-7x`). torch_tpu runs one worker per device, so `torchrun`'s `LOCAL_WORLD_SIZE` is the host's device count.[^tt-one-proc]
* **Data Parallelism (DP / FSDP):** Sharded or replicated across hosts. Hosts in the same slice still communicate over ICI; only replicas in different slices use DCN.

Initialize the `tpu_dist` process group first, then let `torch.tpu.distributed.topology_aware_mesh` (experimental) lay ranks onto the physical ICI rings. List mesh dimensions from least to most communication-intensive, so TP is innermost:[^tt-mesh]

```python
import os

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard

# Step 1: Join the process group (one torchrun worker per TPU device)
dist.init_process_group(backend="tpu_dist")
world_size = dist.get_world_size()
host_devices = int(os.environ["LOCAL_WORLD_SIZE"])  # devices on this host
num_hosts = world_size // host_devices

# Step 2: Topology-aware rank layout, outermost (DP) to innermost (TP)
rank_layout = torch.tpu.distributed.topology_aware_mesh(
    mesh_shape=(num_hosts, host_devices),
)
mesh_2d = DeviceMesh("tpu", mesh=rank_layout, mesh_dim_names=("dp", "tp"))

print(f"Initialized 2D TPU Mesh: DP={mesh_2d['dp'].size()}, TP={mesh_2d['tp'].size()}")
```

`torch.distributed._composable.fsdp` is only a backward-compatibility re-export of `torch.distributed.fsdp`.[^pt-fsdp-shim]

---

## 3. The Three Golden Rules of 2D FSDP Composition

When composing FSDP2 and Tensor Parallelism on Cloud TPUs, Rule 1 is required; Rules 2 and 3 are settings to check and measure:

### Rule 1: Move Parameters to TPU *Before* Applying Sharding

```python
# ✅ CORRECT: Parameters reside on device prior to sharding
model = LlamaForCausalLM(config).to("tpu")

for layer in model.model.layers:
    fully_shard(layer, mesh=mesh_2d["dp"])
fully_shard(model, mesh=mesh_2d["dp"])
```

<aside class="caution">
<b>The Ordering Trap:</b> Calling <code>fully_shard()</code> on unsharded CPU host tensors before calling <code>.to("tpu")</code> (rather than initializing directly on TPU or using <code>torch.device("meta")</code> followed by <code>model.to_empty(device="tpu")</code>) corrupts internal sharding annotations and causes <code>DeviceMesh coordinate mismatch</code> errors at runtime. This failure comes from an internal report; no public torch_tpu or PyTorch document describes it.
</aside>

### Rule 2: Know What the Optimizer's `foreach` Default Does

```python
# foreach=False forces the per-parameter loop; the default (None) lets PyTorch choose
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    betas=(0.9, 0.95),
    weight_decay=0.1,
    foreach=False,
)
```

`torch.optim.AdamW` defaults to `foreach=None`, not `True`. PyTorch then uses the multi-tensor `_foreach_*` path only if every parameter is a supported type on a supported device, and it registers `DTensor` as a supported type, so a mix of `DTensor` and plain parameters does not by itself rule it out.[^pt-foreach] No public torch_tpu source requires `foreach=False`. Pass it explicitly if a `_foreach_*` op fails or graph-breaks on your stack, and measure both settings.

### Rule 3: Get Collectives to Overlap with Compute
Two things decide whether collectives overlap with compute on torch_tpu.

First, the collectives must be in the same compiled program as the compute. torch_tpu by default compiles each collective as its own "skinny" StableHLO module, which prevents overlap. SimpleFSDP or manual FSDP under `torch.compile`, decorated with `@torch.tpu.distributed.spmd_safe` (only on code that runs identically on every rank), or the opt-in compilation handshake (`TORCH_TPU_SPMD_HANDSHAKE_STAGE`) fuses them.[^tt-skinny] The handshake covers only collectives over the global group and rejects subgroup communication, so on a 2D DP/TP mesh, whose collectives run on the `dp` and `tp` subgroups, use `@torch.tpu.distributed.spmd_safe`.[^tt-handshake-global]

Second, the compiler flags. OpenXLA's flag guidance lists `--xla_tpu_enable_async_collective_fusion` as already `true` by default on v5e, with `…_fuse_all_reduce` `false` by default; it publishes no defaults for other generations.[^xla-flags-guidance] To set them, use `LIBTPU_INIT_ARGS`, the channel libtpu's `xla_tpu_*` flags are read from:

```bash
export LIBTPU_INIT_ARGS="--xla_tpu_enable_async_collective_fusion=true --xla_tpu_enable_async_collective_fusion_fuse_all_reduce=true"
```

Do not put these flags in `XLA_FLAGS`: it accepts only flags open-source XLA registers and aborts the process on any other (`Unknown flags in XLA_FLAGS`; with libtpu 0.0.46 every `torchrun` worker died). The pairing follows OpenXLA's flag guidance; `--xla_enable_all_reduce_combiner`, which an earlier version of this page suggested, is not registered by open-source XLA (`debug_options_flags.cc` at 5715a22f), and no public source defines it, so `XLA_FLAGS` rejects it; do not use it.[^xla-no-combiner] Test with a single process before a multi-rank launch, and confirm the flags took effect (`index.py get torch-tpu-xla-flags`).

---

## 4. Layout Preservation in FP8 Distributed Training

When training in FP8 precision, Cloud TPU Matrix Multiply Units (MXUs) expect tensors in a specialized 2D memory tiling layout (`T(8,128)(4,1)`).

### The FP8 Layout Degradation Trap
FSDP1 packs many parameters into one flat 1D `FlatParameter`. FSDP2 (`fully_shard`) shards each parameter on its own as a `DTensor` and rebuilds each unsharded parameter with `torch.as_strided` over that parameter's all-gather output.[^pt-fsdp2-unshard] On TPU a strided view is not free: torch_tpu decomposes it into StableHLO reshapes, slices and transposes, and a relayout can need a full copy.[^tt-views]

An internal, unpublished investigation on v6e found FSDP-unsharded FP8 weights losing their 8-bit tiled layout, with XLA inserting a relayout copy before every `dot` and FP8 matmuls running about 3× slower than BF16. The KB records that case, what is and is not known about it, and how to spot it in optimized HLO (`index.py get xla-8bit-layout-copies`).

### Keeping Sharded Weights as DTensors
Keep each weight a sharded `DTensor` and gather it inside the forward, rather than handing a bare sharded tensor to the matmul. SimpleFSDP does this for every parameter: a parametrization calls `DTensor.redistribute` to all-gather the weight when it is accessed, and the backward of `redistribute` is the gradient reduce-scatter.[^tt-fsdp-guide] That holds only if `to_local` declares the incoming gradient `Partial` (a per-rank partial sum), as SimpleFSDP does. Without `grad_placements`, `to_local` assumes the gradient keeps the forward placement, `Replicate()`, so the backward only slices each rank's local gradient into its shard and never sums across DP ranks.[^pt-to-local] By hand, the same pattern is:

```python
from torch.distributed.tensor import Partial, Replicate, Shard, distribute_tensor

# At setup: shard the 2D weight along its rows, without flattening it to 1D
weight_dt = distribute_tensor(weight_2d, device_mesh=mesh_dp, placements=[Shard(0)])

# In forward: all-gather to a full local weight just before the matmul.
# grad_placements=[Partial()] makes the backward a reduce-scatter across DP ranks.
def forward(x):
    weight = weight_dt.redistribute(mesh_dp, [Replicate()]).to_local(
        grad_placements=[Partial()]
    )
    return x @ weight.t()
```

Whether a given sharding path keeps the 8-bit tiled layout is not documented publicly; check the optimized HLO for a relayout `copy` before the `dot` (`index.py get xla-8bit-layout-copies`). FP8's 2× MXU peak over BF16 is TPU7x's; on v6e, FP8's peak equals BF16's and INT8 is the 2× there.

---

## 5. Distributed Checkpointing (DCP) on Cloud TPU

When training with sharded parameters, avoid gathering the entire model state dict onto a single host for checkpointing, which triggers host CPU OOM crashes.

Use PyTorch Distributed Checkpoint (`torch.distributed.checkpoint` / `DCP`) with the `get_state_dict` / `set_state_dict` helpers, which is how torch_tpu's own DCP test saves and restores a model with its optimizer:[^tt-dcp-test]

```python
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

ckpt = "/mnt/disks/checkpoints/step_1000"

# Save: each rank writes only its own shards
model_state, optim_state = get_state_dict(model, optimizer)
dcp.save({"model": model_state, "optimizer": optim_state}, checkpoint_id=ckpt)

# Load into an already-sharded model and its optimizer
model_state, optim_state = get_state_dict(model, optimizer)
dcp.load({"model": model_state, "optimizer": optim_state}, checkpoint_id=ckpt)
set_state_dict(
    model,
    optimizer,
    model_state_dict=model_state,
    optim_state_dict=optim_state,
)
```

`dcp.save` blocks until the checkpoint is written. To overlap the write with training, use `dcp.async_save`, which needs a CPU backend in the process group, e.g. `dist.init_process_group(backend="cpu:gloo,tpu:tpu_dist")`, and returns futures for the staging and upload phases.[^tt-dcp-test]

---

## 6. Production FSDP2 Checklist

*   **Compiler Collective Overlap:** Use `SimpleFSDP` or traceable `DTensor` nodes so `torch.compile` can schedule All-Gather concurrently with GEMM compute (+24% in the unpublished internal run above), and mark the SPMD step `@torch.tpu.distributed.spmd_safe` so torch_tpu does not compile each collective on its own.
*   **2D DeviceMesh:** Initialize `tpu_dist` first; align Tensor Parallelism with the devices of one host (`LOCAL_WORLD_SIZE`, not a fixed 8), and Data Parallelism across hosts, laid out with `topology_aware_mesh`; cross-host traffic stays on ICI within a slice and uses DCN only between slices.
*   **Optimizer Configuration:** `AdamW` defaults to `foreach=None`; set `foreach=False` only if the `_foreach_*` path fails or graph-breaks for you.
*   **FP8 Layout Preservation:** Keep FP8 weights as 2D sharded `DTensor`s gathered in the forward (SimpleFSDP does this), and check optimized HLO for relayout copies before each `dot`.
*   **Checkpointing:** `get_state_dict` / `set_state_dict` with `dcp.save` / `dcp.load`; `dcp.async_save` for non-blocking writes.
*   **Multi-Host Launching:** Launch processes via `torchrun` and ensure environment variables are exported across all worker hosts.

---

## Next Steps
- Consult the **[Distributed Parallelism Strategy & Decision Tree](./parallelism_decision_tree.md)** for cluster scaling recommendations.
- Review **[TPU Distributed Backends & Environment Hygiene](./playbook-tpu-distributed-and-env-hygiene.md)** for switching from `nccl` to `tpu_dist` and keeping the TPU stack intact when installing dependencies.
- Read **[XLA Lowering Pipeline & Runtime Flags](./xla_lowering_and_flags.md)** for fine-grained collective overlap tuning.

```python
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

# Verify 2D-aligned weight initialization and foreach=False AdamW step
model = torch.nn.Sequential(
    torch.nn.Linear(256, 512, bias=False),
    torch.nn.SiLU(),
    torch.nn.Linear(512, 256, bias=False),
).to(device=device, dtype=torch.bfloat16)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1, foreach=False
)
sample_in = torch.randn(8, 256, device=device, dtype=torch.bfloat16)
loss = model(sample_in).float().square().mean()
loss.backward()
optimizer.step()

if hasattr(torch, "accelerator") and torch.accelerator.is_available():
  torch.accelerator.synchronize()

assert torch.isfinite(loss).all(), "FSDP2 verification loss must be finite"
for p in model.parameters():
  assert torch.isfinite(p).all(), "Updated parameters must be finite"
```

---

## Sources

Read at pinned commits; none of these were re-run on a TPU for this page.

[^tt-fsdp-guide]: google-pytorch/torch_tpu@3c409572 `docs/case_studies_fsdp.md:22-69`; `examples/fsdp/README.md:11-40`.
[^pt-to-local]: pytorch/pytorch@v2.11.0 `torch/distributed/tensor/_api.py:53-68,120-124,520-554`; SimpleFSDP passes `grad_placements=[Partial(reduce_op="sum")]`: google-pytorch/torch_tpu@3c409572 `examples/fsdp/simple_fsdp.py:219-221,270-277`.
[^tt-one-proc]: google-pytorch/torch_tpu@3c409572 `docs/distributed_support.md:12,27-38`.
[^tt-mesh]: google-pytorch/torch_tpu@3c409572 `docs/distributed_support.md:200-212,253-312`; `src/torch_tpu/_internal/distributed/_distributed_module.py:105-136`.
[^pt-fsdp-shim]: pytorch/pytorch@v2.11.0 `torch/distributed/_composable/fsdp/__init__.py:1-3`.
[^pt-foreach]: pytorch/pytorch@v2.11.0 `torch/optim/adamw.py:31`; `torch/optim/optimizer.py:164-189`; `torch/distributed/tensor/__init__.py:72-73`.
[^tt-skinny]: google-pytorch/torch_tpu@3c409572 `docs/distributed_support.md:70-124`.
[^tt-handshake-global]: google-pytorch/torch_tpu@3c409572 `docs/distributed_support.md:128-132` ("graph containing global collectives"); `src/torch_tpu/_internal/distributed/handshake.py:1202-1203` ("We currently do not support subgroup communication.").
[^xla-flags-guidance]: openxla/xla@5715a22f `docs/flags_guidance.md:19-25` (columns: Default Values, Suggested Values).
[^xla-no-combiner]: openxla/xla@5715a22f: no `xla_enable_all_reduce_combiner` in `xla/debug_options_flags.cc` or `xla/xla.proto`; a GitHub code search (2026-12-11) found no other public source that defines it.
[^pt-fsdp2-unshard]: pytorch/pytorch@v2.11.0 `torch/distributed/fsdp/_fully_shard/_fsdp_param.py:528-543`.
[^tt-views]: google-pytorch/torch_tpu@3c409572 `docs/torchtpu_memory_model.md:114-160`.
[^tt-dcp-test]: google-pytorch/torch_tpu@3c409572 `tests/distributed/dcp_test.py:109-157,163-214`.

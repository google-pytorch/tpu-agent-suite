---
torch_tpu_version: 0.3.0
updated: 2026-12-11
---

# **Distributed Parallelism Decision Tree: DDP vs FSDP2 vs Megatron-TP**

Scaling deep learning models across multiple TPU chips requires aligning your sharding strategy with the physical hardware topology of Google Cloud TPUs. This guide presents a quantitative decision tree for selecting between Data Distributed Parallel (DDP), Fully Sharded Data Parallel (FSDP2), Tensor Parallelism (TP), and Expert Parallelism (EP).

---

## The Decision in Brief
1. **Architecture:** MoE expert layers use Expert Parallelism, not FSDP (Step 1).
2. **Scale:** one host or several, and how many devices a host has (Step 2).
3. **Workload:** training on one host (Scenario A), inference on one host (Scenario B), or training across hosts (Step 3).

---

## Step 1: Check Architecture (MoE vs. Dense)
Before selecting a data-sharding configuration, verify whether your model contains Sparse Mixture-of-Experts (MoE) layers (such as Mixtral or DBRX).

<aside class="caution">
<b>The MoE FSDP Collapse:</b> Never apply FSDP to MoE routing layers; shard them with Tensor or Expert Parallelism instead (see below).
</aside>

### Why FSDP Collapses on MoE
FSDP shards parameter matrices across ranks and issues all-gather operations before each forward/backward computation. In an MoE layer:
1. Tokens are dynamically routed to a sparse subset of experts via a router gate.
2. If expert weights are sharded via FSDP, every rank must all-gather **all** expert parameters across the cluster, even if local tokens only activate a tiny fraction of them.
3. This creates catastrophic network serialization and destroys the sparsity benefit of MoE architectures.

### The Proven MoE Strategy
- **Dense Layers (Self-Attention & Embeddings):** Use FSDP2 or Tensor Parallelism (TP).
- **Sparse Expert Layers:** Use **Expert Parallelism (EP)** where each TPU rank holds full, unsharded expert weights, and tokens are routed across ranks via 1D Ring All-to-All communication over the high-speed Inter-Chip Interconnect (ICI).

---

## Step 2: Single-Host vs. Multi-Host Clusters
TPU hardware topologies consist of two distinct network tiers, on hosts of varying size:
- **Inter-Chip Interconnect (ICI):** Low-latency 2D/3D torus links connecting every chip in a slice, including chips on different hosts of a multi-host slice. Per chip, ICI is 800 GBps bidirectional on v6e (`index.py get hw-tpu-v6e`) and 1200 GBps on TPU7x (`index.py get hw-tpu-7x`).
- **Data Center Network (DCN):** Standard datacenter Ethernet, about 100 Gbps (12.5e9 B/s) egress per chip on v6e and TPU7x, and lower on older generations, used only between slices (`index.py get concept-dcn`).
- **Chips per host:** it depends on the machine type, so do not assume 8:
  - v5e and v6e: 1, 4 or 8 chips; 8-chip hosts are single-host only, and multi-host slices are built from 4-chip hosts (`index.py get hw-tpu-v5e`, `index.py get hw-tpu-v6e`);
  - v5p: 4 chips (`index.py get hw-tpu-v5p`);
  - TPU7x: 4 chips, exposed as 8 devices (`index.py get hw-tpu-7x`).

  The host's **device count** is `chips_per_host × devices_per_chip`; read it from `compute inspect --json` on the target. On a single host, `details.job_devices` is that product. On a multi-host slice or Job (`details.job_hosts` is present), `job_chips` and `job_devices` count every host of the Job, and on `gke_job` the top-level `chips` counts the whole node pool, so use `details.chips_per_host × details.devices_per_chip` instead. A TPU7x chip is two devices; a v5e, v5p or v6e chip is one.

### Scenario A: Training, Model Fits in Single-Host Memory
If your model and optimizer state fit within the combined HBM of a single host (the host's device count × HBM per device; e.g. 256 GiB on a v6e host with 8 chips, or 768 GiB on a TPU7x host, which is 4 chips × 192 GiB exposed as 8 devices):
- **Model Fits on 1 Device:** Use standard PyTorch **DDP**. DDP only communicates gradients during the backward pass via asynchronous all-reduce, achieving near 100% compute scaling.
- **Model Exceeds 1 Device:** Use **Tensor Parallelism (TP)** across the host's devices (the host's device count above). Because TP requires all-reduce on every attention head and MLP layer, it must run exclusively over the ultra-fast ICI mesh.

### Scenario B: Inference on a Single Host
The rules above are for training. For inference (serving or offline generation):

- **Choosing TP and DP for vLLM:** follow `index.py get vllm-tp-dp-plan`. It takes the **largest** TP that the heads, the installed torch_tpu's device layouts and vLLM allow and that fits the weights, and adds replicas (`--data-parallel-size`) only when those rule out a TP spanning every device (or, for long-prompt throughput traffic, by halving TP once). On vLLM-TorchTPU some TP/DP/EP/PP layouts fail to start (for example, 1-device engines on tpu7x, so do not default to TP 1 because the model fits on one device); check `index.py get vllm-torchtpu-mesh-constraints` before choosing a layout.
- **Model exceeds 1 device, single host:** use **TP** (vLLM `--tensor-parallel-size`), at most the host's device count and sized by `vllm-tp-dp-plan` as above. Do not use FSDP or FSDP2.
- **Why not FSDP:** FSDP keeps weights sharded and all-gathers each layer's full weights before every forward. In decoding, every generated token is a forward, so every decode step re-gathers all of the weights. Nothing amortizes it: there is no backward pass or optimizer step, and at batch 1 each step does very little compute.
- **Why TP:** each device keeps its weight shard resident, and a step communicates only activations.
- **Throughput vs latency:** replicas do not speed up a single request, but once the weights fit, a smaller TP with more replicas can serve more aggregate tokens per second; `vllm-tp-dp-plan` records the smaller fitting TP as the alternative to measure.

---

## Step 3: Multi-Host FSDP Strategy (`HYBRID_SHARD` vs. `FULL_SHARD`)
When training across multiple hosts (e.g., 16, 64, or 256 TPU chips):

<aside class="important">
<b>The Multi-Host FSDP Hybrid Rule:</b> in the table below, <code>HYBRID_SHARD</code> kept <b>2.4×</b> the scaling efficiency of <code>FULL_SHARD</code> at 32 devices (92.4% vs 38.2%) and <b>4.5×</b> at 256 devices (88.1% vs 19.4%). The table came with the page; its source run is not published and it was not re-run.
</aside>

### Multi-Host Scaling Comparison (internal measurement, not published)

The source labelled the columns 1, 4 and 32 hosts of 8 cores each. That assumes 8 devices per host, which holds on a TPU7x host but not on a multi-host v5e or v6e slice (4-chip hosts), so the columns are labelled here by device count.

| Sharding Strategy | 8 Devices | 32 Devices | 256 Devices | Multi-Host Bottleneck |
| :--- | :--- | :--- | :--- | :--- |
| **`FULL_SHARD`** | 100% (Baseline) | 38.2% Scaling Efficiency | 19.4% Scaling Efficiency | Parameter all-gathers span every host |
| **`HYBRID_SHARD`** | 100% (Baseline) | **92.4% Scaling Efficiency** | **88.1% Scaling Efficiency** | None (all-gathers stay within each shard group) |

The hosts of one slice are linked by ICI, so a single-slice job never touches DCN, however many hosts it has; DCN carries traffic only between slices. Sharding over every host still makes each all-gather larger and longer, which `HYBRID_SHARD` avoids. torch_tpu's FSDP guide says the same: use hybrid sharding when fully sharding over the whole slice does not scale, and across slices, almost always replicate over DCN and shard within each slice.[^tt-fsdp-hsdp]

### How `HYBRID_SHARD` Works Under the Hood
1. **Sharding within a group:** Parameters, gradients, and optimizer states are fully sharded across the devices of a shard group, typically one host (`chips_per_host × devices_per_chip`: 4 on a multi-host v5e or v6e slice, whose hosts have 4 chips, or 8 on TPU7x, 4 chips × 2 devices). All-gather operations stay on that group's ICI links.
2. **Replication across groups:** Each group is an independent replica, and only gradients are reduced across groups. Within one slice that reduction still runs over ICI; only replicas in different slices reduce over the much slower DCN.
3. **Size the shard group to memory:** a group must hold the whole model and optimizer state between its devices. If one host's HBM cannot, make the group span several hosts of the slice; that traffic is still ICI.

### Code Example: Configuring `HYBRID_SHARD` with `torch_tpu`

torch_tpu recommends SimpleFSDP over PyTorch FSDP2 (`fully_shard`): FSDP2's runtime hooks split the step into many graphs even when compiled, while SimpleFSDP's collectives are part of the traced graph. SimpleFSDP is not an installed module; copy `examples/fsdp/simple_fsdp.py` from torch_tpu.[^tt-fsdp-guide]

```python
import os

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

import simple_fsdp  # torch_tpu's examples/fsdp/simple_fsdp.py, copied next to this script

dist.init_process_group(backend="tpu_dist")
world_size = dist.get_world_size()

# Shard group = one host's devices (chips_per_host x devices_per_chip); torchrun runs one worker per device.
# Make it a multiple of hosts if one host's HBM cannot hold the model and optimizer state.
shard_size = int(os.environ["LOCAL_WORLD_SIZE"])

# Mesh dims run from least to most communication-intensive: (replicate, shard)
# topology_aware_mesh is marked @experimental in torch_tpu ("subject to change").
rank_layout = torch.tpu.distributed.topology_aware_mesh(
    mesh_shape=(world_size // shard_size, shard_size),
)
mesh_2d = DeviceMesh("tpu", mesh=rank_layout, mesh_dim_names=("replicate", "shard"))

model = simple_fsdp.data_parallel(
    model,
    device_mesh=mesh_2d,
    mode="hybrid_shard",  # Replicate() on dim 0, Shard() on dim 1
    mp_policy=simple_fsdp.MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
    ),
)
compiled_model = torch.compile(model, backend="tpu")
# SimpleFSDP sums gradients across ranks: scale the loss by 1 / world_size before backward.
```

---

## Step 4: Layout Preservation in FP8 & 2D Mesh Rules

When scaling modern LLMs with FSDP2 and Tensor Parallelism across TPU clusters, keep in mind three critical hardware and compiler laws:

### 1. The FP8 Layout Degradation Trap
8-bit arrays on TPU can sit in more than one tiled layout, and XLA converts between them with a physical copy.

<aside class="warning">
<b>The FSDP FP8 Degradation Trap:</b> an internal, unpublished investigation on v6e found FSDP-unsharded FP8 weights losing their 8-bit tiled layout, with a relayout <code>copy_fusion</code> before every matrix multiplication and FP8 running <b>about 3× slower than BF16</b>. FSDP2 rebuilds each unsharded parameter with <code>torch.as_strided</code> over its all-gather output.[^pt-fsdp2-unshard] What is known about the case, and how to spot the copy in optimized HLO: <code>index.py get xla-8bit-layout-copies</code>.
</aside>

**Production Solution:** keep each weight a 2D sharded **DTensor** (`torch.distributed.tensor`) and gather it inside the forward, as SimpleFSDP does through `DTensor.redistribute`,[^tt-fsdp-guide] then confirm in the optimized HLO that no relayout copy precedes the `dot`. Even with the layout kept, FP8's 2× MXU peak over BF16 is TPU7x's: on v6e, FP8's peak equals BF16's, and INT8 is the 2× mode (`index.py get hw-tpu-v6e`, `index.py get hw-tpu-7x`).

### 2. The 2D Mesh Device Placement Law
When composing FSDP and Tensor Parallelism on a 2D DeviceMesh:
* **Rule:** Parameters must reside on the TPU device (`.to("tpu")`, or initialized on `torch.device("meta")` followed by `model.to_empty(device="tpu")`) rather than sharding unsharded CPU host tensors before `.to("tpu")`.
* **Failure Mode:** Attempting to shard unsharded CPU host tensors before transferring to TPU causes `DeviceMesh` coordinate mismatch errors and corrupts sharding specifications. This failure comes from an internal report; no public torch_tpu or PyTorch document describes it.

### 3. The Optimizer Foreach Default
When combining compiled FSDP2 with distributed optimizers:
* **Default:** `torch.optim.AdamW` defaults to `foreach=None`, not `True`. PyTorch then takes the multi-tensor `_foreach_*` path only if every parameter is a supported type on a supported device, and `DTensor` is registered as supported.[^pt-foreach] On TPU it does by default: torch_tpu renames the PrivateUse1 backend to `tpu`,[^tt-rename] and PyTorch counts the PrivateUse1 backend's name among the foreach-capable devices,[^pt-foreach-devices] so AdamW with Tensor or DTensor parameters on `tpu` takes the `_foreach_*` path.
* **Fallback:** no public torch_tpu source requires `foreach=False`. Set it if a `_foreach_*` op fails or graph-breaks on your stack, and measure both:
  ```python
  optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False)
  ```

---

## Next Steps
- Review **[Hardware Alignment & The VMEM Hierarchy](./hardware_alignment_and_vmem.md)** to learn how the 256×256 MXU shapes tensor dimensions.
- Learn about **[High-Throughput MoE Serving & Decode Bottlenecks](./moe_serving_and_decode.md)** for production inference deployment.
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

def select_parallelism_strategy(is_moe: bool, num_hosts: int, fits_single_chip: bool) -> str:
  if is_moe:
    return "EP_ICI + FSDP2_DENSE"
  if num_hosts == 1:
    return "DDP" if fits_single_chip else "TP_ICI"
  return "FSDP2_HYBRID_SHARD"

selected_strategy = select_parallelism_strategy(is_moe=False, num_hosts=4, fits_single_chip=False)
assert selected_strategy == "FSDP2_HYBRID_SHARD"

block = torch.nn.Linear(256, 256, bias=False).to(device=device, dtype=torch.bfloat16)
opt = torch.optim.AdamW(block.parameters(), lr=1e-4, foreach=False)
x_in = torch.randn(8, 256, device=device, dtype=torch.bfloat16)
step_loss = block(x_in).float().square().mean()
step_loss.backward()
opt.step()

if hasattr(torch, "accelerator") and torch.accelerator.is_available():
  torch.accelerator.synchronize()

assert torch.isfinite(step_loss).all(), "Step loss must be finite"
assert torch.isfinite(block.weight).all(), "Updated weights must be finite"
```

---

## Sources

Read at pinned commits; none of these were re-run on a TPU for this page.

[^tt-fsdp-hsdp]: google-pytorch/torch_tpu@3c409572 `docs/case_studies_fsdp.md:119-124`.
[^tt-fsdp-guide]: google-pytorch/torch_tpu@3c409572 `docs/case_studies_fsdp.md:35-69`; `examples/fsdp/README.md:11-40,84-90`; `examples/fsdp/simple_fsdp.py:300-327`.
[^pt-fsdp2-unshard]: pytorch/pytorch@v2.11.0 `torch/distributed/fsdp/_fully_shard/_fsdp_param.py:528-543`.
[^pt-foreach]: pytorch/pytorch@v2.11.0 `torch/optim/adamw.py:31`; `torch/optim/optimizer.py:164-189`; `torch/distributed/tensor/__init__.py:72-73`.
[^tt-rename]: google-pytorch/torch_tpu@3c409572 `src/torch_tpu/_loader.py:253` (`torch.utils.rename_privateuse1_backend(device)`).
[^pt-foreach-devices]: pytorch/pytorch@v2.11.0 `torch/utils/_foreach_utils.py:8-10` (`_get_foreach_kernels_supported_devices` returns `torch._C._get_privateuse1_backend_name()` with cuda, xpu and mtia).

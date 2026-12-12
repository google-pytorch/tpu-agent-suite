---
title: "Tensor parallelism in code on torch_tpu"
type: concept
tags: [parallelism, framework, onboarding]
created: 2026-12-11
updated: 2026-12-11
sources: 3
human_reviewed: false
aliases: ["TP in code on torch_tpu", "torchrun tensor parallel on TPU", "Hugging Face tp_plan on TPU"]
---

How to write tensor parallelism (TP) in code on torch_tpu: each `torchrun` worker owns one
TPU device, a DTensor `parallelize_module` example, and the Hugging Face `tp_plan` traps of
transformers before v5.21. For when TP pays off and how wide it can go, see the concept page
(`index.py get concept-tensor-parallelism`).

## Applies when

- A `torchrun` job fails in `set_device`: "Cannot set TPU device to index k, current process
  is bound to device index 0", or "device index k is out of bounds of the number of
  addressable devices 1".
- A Hugging Face model loaded with `tp_plan` or `DistributedConfig(tp_size=...)` fails with
  "aten.linear.default got mixed torch.Tensor and DTensor".
- You are writing TP with DTensor (`init_device_mesh`, `parallelize_module`) on torch_tpu.

## One device per worker

Each `torchrun` worker owns exactly one TPU device, and sees it as device index 0. On v5e,
v5p and v6e a device is a chip; a TPU7x chip is two devices (`index.py get hw-tpu-7x`), so a
4-chip TPU7x host runs 8 workers. The following is read from torch_tpu at `25fa664d` (main,
2026-12-11), not run.

- torch_tpu sets the worker's visible device from `LOCAL_RANK`
  ([`environment.cc`](https://github.com/google-pytorch/torch_tpu/blob/25fa664d8a05bbe374f8048784fef9dd1e403600/csrc/common/environment.cc#L253-L259),
  [called with `LOCAL_RANK`](https://github.com/google-pytorch/torch_tpu/blob/25fa664d8a05bbe374f8048784fef9dd1e403600/csrc/common/environment.cc#L299)),
  and the `tpu_dist` process group requires exactly one addressable device per process
  ([`process_group_tpu.cc`](https://github.com/google-pytorch/torch_tpu/blob/25fa664d8a05bbe374f8048784fef9dd1e403600/csrc/distributed/process_group_tpu.cc#L2243-L2246)).
- So `torch.tpu.set_device(k)` raises for any `k ≠ 0`: "Cannot set TPU device to index k,
  current process is bound to device index 0"
  ([`_device_module.py`](https://github.com/google-pytorch/torch_tpu/blob/25fa664d8a05bbe374f8048784fef9dd1e403600/src/torch_tpu/_internal/device/_device_module.py#L540-L545)).
  `torch.accelerator.set_device_index(k)` raises too, with "device index k is out of bounds
  of the number of addressable devices 1"
  ([`tpu_hooks.cc`](https://github.com/google-pytorch/torch_tpu/blob/25fa664d8a05bbe374f8048784fef9dd1e403600/csrc/eager/tpu_hooks.cc#L111-L118)).
  Before the PJRT client is up it only warns ("PJRT client not available, using TPU device
  index k unchecked") and accepts the index
  ([`tpu_hooks.cc`](https://github.com/google-pytorch/torch_tpu/blob/25fa664d8a05bbe374f8048784fef9dd1e403600/csrc/eager/tpu_hooks.cc#L97-L109)).
- PyTorch's `init_device_mesh` calls `set_device(LOCAL_RANK)` only while the TPU runtime is
  not started yet
  ([`device_mesh.py`, v2.11.0](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/distributed/device_mesh.py#L449-L458)).
  `init_process_group(backend="tpu_dist")` starts it, so call that first.

## Plain PyTorch (DTensor)

The pattern torch_tpu's own example uses
([`dtp_worker.py`](https://github.com/google-pytorch/torch_tpu/blob/25fa664d8a05bbe374f8048784fef9dd1e403600/examples/tensor_parallel/dtensor_wrapped/dtp_worker.py#L56-L92)),
except that the example moves the model to `"tpu"` before `init_device_mesh`. Here the mesh
comes first and relies on `init_process_group(backend="tpu_dist")` alone having started the
runtime: the `tpu_dist` process group opens the PJRT client in its constructor
([`process_group_tpu.cc`](https://github.com/google-pytorch/torch_tpu/blob/25fa664d8a05bbe374f8048784fef9dd1e403600/csrc/distributed/process_group_tpu.cc#L2221-L2238)),
so `init_device_mesh` skips `set_device(LOCAL_RANK)`. This order is read from source, not
run.

```python
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

dist.init_process_group(backend="tpu_dist")  # first: starts the TPU runtime
mesh = init_device_mesh("tpu", (dist.get_world_size(),))
model = MyModel().to("tpu")
model = parallelize_module(model, mesh, {
    "mlp.up_proj": ColwiseParallel(),    # weight Shard(0): output features split
    "mlp.down_proj": RowwiseParallel(),  # weight Shard(1): input features split, output all-reduced
})
```

Launch one worker per device on the host, `torchrun --nproc_per_node=<chips × devices_per_chip>`
(torch_tpu's distributed guide, `index.py get torch-tpu-dist-training-101`, exports the
launch variables with `python3 -m torch.tpu.distributed` first).

## Hugging Face `tp_plan` and `set_device` (transformers before v5.20)

Upgrade transformers if you can: v5.20.0 fixes the `set_device` trap and v5.21 the known plan
bugs. The rest of this section is for older versions, read from transformers v5.17.0, not
run.

transformers' TP setup calls `torch.tpu.set_device(LOCAL_RANK)` and
`torch.tpu.current_device()` before building the mesh, on every rank
([`distributed/utils.py`, v5.17.0](https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/distributed/utils.py#L156-L166)),
so every rank but 0 raises. With torch ≥ 2.11 both are also internal torch_tpu APIs, and
calling them from outside torch raises unless `TORCH_TPU_ALLOW_LEGACY_DEVICE_APIS=1`
([`_device_module.py`](https://github.com/google-pytorch/torch_tpu/blob/25fa664d8a05bbe374f8048784fef9dd1e403600/src/torch_tpu/_internal/device/_device_module.py#L44-L51)).
v5.20.0 binds TPU ranks to index 0 instead
([5602e09ee0](https://github.com/huggingface/transformers/commit/5602e09ee03d1be78dbff52bc9715e9863c44bd1), #49543).
On older versions, patch before `from_pretrained`.
`DistributedConfig(tp_size=N)` with `N > 1` is enough to load with the model's own plan:
it sets `tp_plan="auto"` when no plan is given
([`distributed/mixin.py`, v5.17.0](https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/distributed/mixin.py#L166-L168)).

```python
import torch
import torch.distributed as dist
from transformers import AutoModelForImageTextToText, DistributedConfig

dist.init_process_group(backend="tpu_dist")  # before transformers sets up distributed

# Each worker owns one device at index 0: make transformers' set_device(LOCAL_RANK) a no-op.
torch.tpu.set_device = lambda device: None
torch.tpu.current_device = torch.accelerator.current_device_index

# (Before v5.21, apply any model-specific plan patches here.)

model = AutoModelForImageTextToText.from_pretrained(
    checkpoint,
    distributed_config=DistributedConfig(tp_size=dist.get_world_size()),
    dtype=torch.bfloat16,
)
```

<!-- kb-scope kind=model_card model_family=gemma model_version=4 -->

### Gemma4 `tp_plan` traps (transformers before v5.21)

Gemma4's plan in v5.17.0 has two bugs, each failing with "aten.linear.default got mixed
torch.Tensor and DTensor". transformers v5.21 and later fix both.

- **`lm_head` with tied embeddings (fixed in v5.20.0).** With `tie_word_embeddings`
  (Gemma4's default), the config shards `embed_tokens` rowwise
  ([`configuration_utils.py`](https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/configuration_utils.py#L353-L357)),
  but `Gemma4ForConditionalGeneration` has no `lm_head` plan: it defines no `_tp_plan`, so
  it inherits the empty default, and only `Gemma4ForCausalLM` sets one
  ([`modeling_gemma4.py`](https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/models/gemma4/modeling_gemma4.py#L2495-L2498),
  [`Gemma4ForCausalLM`](https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/models/gemma4/modeling_gemma4.py#L1792-L1794)).
  The tied `lm_head` gets the sharded weight with no TP hook
  ([e0eb2810](https://github.com/huggingface/transformers/commit/e0eb2810ac1b2caf6d082f247d8d37162ecf67a0)).
- **Vision projections (fixed in v5.21).** The vision plan targets `…q_proj`, but that
  module is a `Gemma4ClippableLinear` wrapper and the weight is in `…q_proj.linear`
  ([`modeling_gemma4.py`](https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/models/gemma4/modeling_gemma4.py#L168-L193)),
  so the weight is never sharded
  ([718d12a9](https://github.com/huggingface/transformers/commit/718d12a9012a100c86afa105145b723200d3fffc)).

Both plans are class attributes (`Gemma4VisionConfig.base_model_tp_plan`,
[`configuration_gemma4.py`](https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/models/gemma4/configuration_gemma4.py#L258-L268)),
copied onto the model when `from_pretrained` builds it
([`distributed/mixin.py`](https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/distributed/mixin.py#L62-L80)),
so overriding them on the classes before `from_pretrained` takes effect:

```python
from transformers.models.gemma4 import configuration_gemma4 as c4, modeling_gemma4 as m4

# Give the tied lm_head the plan Gemma4ForCausalLM uses, and point the vision plan at .linear.
m4.Gemma4ForConditionalGeneration._tp_plan = {"lm_head": "colwise_gather_output"}
c4.Gemma4VisionConfig.base_model_tp_plan = {
    (k + ".linear" if k.endswith("_proj") else k): v
    for k, v in c4.Gemma4VisionConfig.base_model_tp_plan.items()
}
```

- Don't set `tie_word_embeddings=False` instead: the checkpoint has no separate `lm_head`
  weight, so it would be randomly initialized.
- `colwise_gather_output` needs the vocabulary size to divide by the TP size.
- These patches come from reading the code at the commits above; they were not run.

<!-- /kb-scope -->

## See also

- Tensor parallelism: limits, FSDP + TP, inference (`index.py get concept-tensor-parallelism`)
- `nccl` to `tpu_dist`, and keeping uv from replacing the torch_tpu runtime
  (`index.py get playbook-tpu-distributed-and-env-hygiene`)
- torch_tpu distributed support (`index.py get torch-tpu-dist-training-101`)

## Sources

- torch_tpu at 25fa664d (main, 2026-12-11): device binding, `set_device`, the DTensor example:
  - https://github.com/google-pytorch/torch_tpu/blob/25fa664d8a05bbe374f8048784fef9dd1e403600/csrc/common/environment.cc
  - https://github.com/google-pytorch/torch_tpu/blob/25fa664d8a05bbe374f8048784fef9dd1e403600/csrc/distributed/process_group_tpu.cc
  - https://github.com/google-pytorch/torch_tpu/blob/25fa664d8a05bbe374f8048784fef9dd1e403600/src/torch_tpu/_internal/device/_device_module.py
  - https://github.com/google-pytorch/torch_tpu/blob/25fa664d8a05bbe374f8048784fef9dd1e403600/csrc/eager/tpu_hooks.cc
  - https://github.com/google-pytorch/torch_tpu/blob/25fa664d8a05bbe374f8048784fef9dd1e403600/examples/tensor_parallel/dtensor_wrapped/dtp_worker.py
- PyTorch v2.11.0, `init_device_mesh`:
  - https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/distributed/device_mesh.py
- transformers v5.17.0 (TP setup) and the `set_device` fix in 5602e09ee0:
  - https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/distributed/utils.py
  - https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/distributed/mixin.py
  - https://github.com/huggingface/transformers/commit/5602e09ee03d1be78dbff52bc9715e9863c44bd1

<!-- kb-scope kind=model_card model_family=gemma model_version=4 -->

- transformers v5.17.0 Gemma4 plans and their fixes in e0eb2810 and 718d12a9:
  - https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/models/gemma4/modeling_gemma4.py
  - https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/models/gemma4/configuration_gemma4.py
  - https://github.com/huggingface/transformers/commit/e0eb2810ac1b2caf6d082f247d8d37162ecf67a0
  - https://github.com/huggingface/transformers/commit/718d12a9012a100c86afa105145b723200d3fffc

<!-- /kb-scope -->

- Knowledge-base pages this one cites: `index.py get concept-tensor-parallelism`,
  `index.py get hw-tpu-7x`, `index.py get torch-tpu-dist-training-101`,
  `index.py get playbook-tpu-distributed-and-env-hygiene`

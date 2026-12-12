---
title: "Tensor parallelism (Megatron / model parallelism)"
type: concept
tags: [parallelism, performance, interconnect]
created: 2026-09-04
updated: 2026-12-11
sources: 8
human_reviewed: false
aliases: ["TP", "Megatron sharding", "model parallelism", "1D model parallelism", "sequence parallelism"]
---

Tensor parallelism shards the feed-forward dimension of the weights and the model
dimension of the activations: `In[B, D_Y] · W_in[D, F_Y] · W_out[F_Y, D] → Out[B, D_Y]`.
It moves activations instead of weights — an AllGather of `In` before the first matmul and
a ReduceScatter of `Out` after the second, both on the critical path — and so unlocks a
smaller compute-bound batch than FSDP (`index.py get concept-fsdp`), at the price of a hard limit on how many
ways you can shard (scaling-book, Part 5 (`index.py get scaling-book-training`)).

## Training cost model

Forward pass per layer: `T_math = 4·B·D·F / (Y·C)`, `T_comms = 4·B·D / W_ici`, so
compute-bound when

`Y < M_Y · F / α`, with `α = C / W_ici`

<!-- kb-scope kind=arch_spec model_family=gemma model_version=1 -->

— independent of batch size (scaling-book, Part 5 (`index.py get scaling-book-training`)).
Precision moves it only when it changes the comms time and the matmul time by different
factors. int8 weights and activations halve the bytes moved and, on v5e and v6e (2× int8
over bf16), the matmul time too, so the limit stays put (`index.py get hw-tpu-v5e`,
`index.py get hw-tpu-v6e`). Without a matching MXU speedup, 8-bit activations halve only
the comms: v4 has no int8 speedup (`index.py get hw-tpu-v4`), v6e runs FP8 at its bf16
rate, and TPU7x's 2× type is FP8, with no int8 matmul listed (`index.py get hw-tpu-7x`).
Weight-only quantization (e.g. W8A16) keeps bf16 activations and bf16 MXU math, so the
limit stays at its bf16 value (`index.py get concept-critical-batch-size`). On v5p
(`α = 2550`) that is 8–16 way
for most models: LLaMA-3 70B (`F ≈ 30k`) is fine 8-way and comms-bound 16-way; Gemma 7B
(`F ≈ 50k`) allows ~19-way (scaling-book, Part 5 (`index.py get scaling-book-training`)). The
per-generation `α` table on critical-batch-size (`index.py get concept-critical-batch-size`) shows the limit
is several times tighter on v6e and TPU7x. The chaining of the two matmuls is what makes
this cheap: gather once before `W_in`, reduce-scatter once after `W_out`, no AllReduce in
between (scaling-book, Part 5 (`index.py get scaling-book-training`)).

<!-- kb-scope-generic
— independent of batch size (scaling-book, Part 5 (`index.py get scaling-book-training`)).
Precision moves it only when it changes the comms time and the matmul time by different
factors. int8 weights and activations halve the bytes moved and, on v5e and v6e (2× int8
over bf16), the matmul time too, so the limit stays put (`index.py get hw-tpu-v5e`,
`index.py get hw-tpu-v6e`). Without a matching MXU speedup, 8-bit activations halve only
the comms: v4 has no int8 speedup (`index.py get hw-tpu-v4`), v6e runs FP8 at its bf16
rate, and TPU7x's 2× type is FP8, with no int8 matmul listed (`index.py get hw-tpu-7x`).
Weight-only quantization (e.g. W8A16) keeps bf16 activations and bf16 MXU math, so the
limit stays at its bf16 value (`index.py get concept-critical-batch-size`). On v5p
(`α = 2550`) that is 8–16 way
for most models: LLaMA-3 70B (`F ≈ 30k`) is fine 8-way and comms-bound 16-way; a model with
`F ≈ 50k` allows ~19-way (scaling-book, Part 5 (`index.py get scaling-book-training`)). The
per-generation `α` table on critical-batch-size (`index.py get concept-critical-batch-size`) shows the limit
is several times tighter on v6e and TPU7x. The chaining of the two matmuls is what makes
this cheap: gather once before `W_in`, reduce-scatter once after `W_out`, no AllReduce in
between (scaling-book, Part 5 (`index.py get scaling-book-training`)).
-->

<!-- /kb-scope -->

## Combining with FSDP

FSDP moves weights and TP moves activations, so each shrinks the other's transfer: TP's
`AllGather_Y([B_X, D_Y])` shrinks as `X` grows, FSDP's `AllGather_X([D_X, F_Y])` shrinks as
`Y` grows. With `N = X·Y` chips and `M_X`, `M_Y` axes, minimizing the larger of the two
comms gives

`X_opt = sqrt(B · M_X · N / (F · M_Y))`, and compute-bound when `B/N > α² / (M_X · M_Y · F)`

≈ 100 tokens/chip on v5p with `F = 32k` — about 8× lower than FSDP alone
(scaling-book, Part 5 (`index.py get scaling-book-training`)). Worked: LLaMA-3 70B, 4M batch, 8,960
v5p chips → `X_opt ≈ 1618` → 2048-way FSDP (1024 data × 2 sequence) + 4-way TP, just above
the 113-token floor (scaling-book, Part 6 (`index.py get scaling-book-applied-training`)).

## Sequence parallelism (section, not a page)

Sharding the sequence axis is data parallelism for the MLP ("tokens are tokens") and only
attention needs extra gathers, handled by ring attention; the book treats it as another DP
axis rather than a separate strategy (scaling-book, Part 5 (`index.py get scaling-book-training`)).
During prefill it is the second lever after TP once TP hits the ICI bound
(scaling-book, Part 7 (`index.py get scaling-book-inference`)).

## Inference: model parallelism for latency and fit, with different limits

- To cut one request's latency, or to fit a model larger than one device, generation needs
  model parallelism: FSDP moves weights over ICI (far slower than HBM), DP replicates
  without speeding any replica's weight loads, and a single token has no sequence to shard
  (scaling-book, Part 7 (`index.py get scaling-book-inference`)).
- For aggregate serving throughput, replicas are a real option once the weights fit: the
  book says you are "better off spinning up multiple copies of the model" than using DP
  inside one (scaling-book, Part 7 (`index.py get scaling-book-inference`)), and a vLLM
  replica is such a copy (`index.py get vllm-tp-dp-plan`). On a tpu7x 2x2x1 (8 devices),
  moving vLLM from TP 4 × DP 2 to TP 2 × DP 4, or from TP 8 × DP 1 to TP 4 × DP 2, raised
  peak output tokens/s by 13–43% across three models, while per-user speed at low
  concurrency fell (`index.py get vllm-sharding-heuristics`).
- **FLOPs-bound limit** as in training, `Y < M_Y·F/α` (~16 chips for LLaMA-3 70B with two
  axes on v5e) (scaling-book, Part 8 (`index.py get scaling-book-applied-inference`)).
- **Latency-bound limit**: when decode is HBM-bound, sharding further still helps latency
  until ICI time exceeds weight-load time, `Y > F / (B · β)` with `β = W_hbm / W_ici` (~8 on
  v5e/v6e) — e.g. `F = 16k, B = 32` allows 64-way with little throughput cost
  (scaling-book, Part 7 (`index.py get scaling-book-inference`)). On TPU7x `β` is several times
  larger, so this headroom shrinks (derived on critical-batch-size (`index.py get concept-critical-batch-size`)).
- Small activations make these collectives latency-bound (`Y > BD/45,000` in int8)
  (collective-costs (`index.py get concept-collective-costs`)).
- Attention: shard `W_Q`/`W_O` over heads Megatron-style; KV weights are small enough to
  replicate beyond `K`-way (scaling-book, Part 7 (`index.py get scaling-book-inference`)). Sharding
  the KV cache (`index.py get concept-kv-cache`) beyond the head count needs batch sharding plus two AllToAlls.
- **2D weight-stationary** (weights sharded on both `D` and `F`, activations on `D`; an
  AllGather over `YZ` then a ReduceScatter over `X`) beats 1D Megatron above
  `N > 32·(F/D)·(3/4)²` ≈ 72 chips for `F = 4D`, and its comms keep falling with `N`
  (scaling-book, Part 7 (`index.py get scaling-book-inference`)).

## What vLLM will start

vLLM checks a TP size against both head counts, at two points:

- **Attention heads** must be divisible by the TP size, or the engine refuses to
  start: "Total number of attention heads (N) must be divisible by tensor
  parallel size (T)" (`ModelConfig.verify_with_parallel_config`).
- **KV heads** must divide evenly one way or the other: the KV heads by the TP
  size when there are at least as many, or the TP size by the KV heads when
  there are fewer, in which case each KV head is replicated `tp / kv_heads`
  times. Otherwise building the attention layer fails an assertion
  (`QKVParallelLinear`, through `divide()`).

<!-- kb-scope kind=model_card model_family=qwen model_version=2 model_ids=moonshotai/Kimi-K3 engine=vllm-torchtpu -->

So 64 attention heads with 8 KV heads start at TP 8 or TP 16 (two workers to
each KV head); 48 attention heads with 8 KV heads pass the first check at TP 12
and then fail the second; 40 attention heads fail at TP 16 before anything is
built. Which of the sizes that start is fast is the limits above, not this
rule. From vLLM a810316c08:
[`verify_with_parallel_config`](https://github.com/vllm-project/vllm/blob/a810316c0894b8a43e53458ae5b14c9ad0b18b5d/vllm/config/model.py#L1508-L1520),
run whenever `VllmConfig` builds an engine's configuration, and
[`QKVParallelLinear`](https://github.com/vllm-project/vllm/blob/a810316c0894b8a43e53458ae5b14c9ad0b18b5d/vllm/model_executor/layers/linear.py#L1051-L1058),
used by the attention layers of most models.

On TPU, vllm-torchtpu (at `348f3e75`) changes the head rule in a few places:

- **Qwen2 relaxes it.** When the attention heads do not divide by TP, but divide
  by the KV heads and TP divides by the KV heads, it zero-pads each KV group's
  query heads, so 28 attention heads with 4 KV heads start at TP 8. It does this
  only with decode context parallelism off (`decode_context_parallel_size == 1`)
  ([`gqa_head_padding.py`](https://github.com/vllm-project/vllm-torchtpu/blob/348f3e751a53701851b048beec0957313e6bb4ac/src/vllm_torchtpu/gqa_head_padding.py#L53-L121),
  registered for Qwen2 in
  [`models/vllm/__init__.py`](https://github.com/vllm-project/vllm-torchtpu/blob/348f3e751a53701851b048beec0957313e6bb4ac/src/vllm_torchtpu/models/vllm/__init__.py#L34-L43)).
- **`VLLM_XLA_USE_SPMD` tightens it.** The KV heads must divide by TP, with no
  replication; MLA models are exempt, since their single latent KV head is kept
  whole on every device
  ([`runner/kv_cache_manager.py`](https://github.com/vllm-project/vllm-torchtpu/blob/348f3e751a53701851b048beec0957313e6bb4ac/src/vllm_torchtpu/runner/kv_cache_manager.py#L1300-L1307),
  [and](https://github.com/vllm-project/vllm-torchtpu/blob/348f3e751a53701851b048beec0957313e6bb4ac/src/vllm_torchtpu/runner/kv_cache_manager.py#L1936-L1970)).
- **Kimi-K3 tightens it.** The attention heads must divide by TP
  ([`models/vllm/kimi_k3/attention.py`](https://github.com/vllm-project/vllm-torchtpu/blob/348f3e751a53701851b048beec0957313e6bb4ac/src/vllm_torchtpu/models/vllm/kimi_k3/attention.py#L225-L227)).

<!-- kb-scope-generic
So 64 attention heads with 8 KV heads start at TP 8 or TP 16 (two workers to
each KV head); 48 attention heads with 8 KV heads pass the first check at TP 12
and then fail the second; 40 attention heads fail at TP 16 before anything is
built. Which of the sizes that start is fast is the limits above, not this
rule. From vLLM a810316c08:
[`verify_with_parallel_config`](https://github.com/vllm-project/vllm/blob/a810316c0894b8a43e53458ae5b14c9ad0b18b5d/vllm/config/model.py#L1508-L1520),
run whenever `VllmConfig` builds an engine's configuration, and
[`QKVParallelLinear`](https://github.com/vllm-project/vllm/blob/a810316c0894b8a43e53458ae5b14c9ad0b18b5d/vllm/model_executor/layers/linear.py#L1051-L1058),
used by the attention layers of most models.

On TPU, vllm-torchtpu (at `348f3e75`) changes the head rule in a few places:

- **Some architectures relax it.** When the attention heads do not divide by TP, but divide
  by the KV heads and TP divides by the KV heads, it zero-pads each KV group's
  query heads, so 28 attention heads with 4 KV heads start at TP 8. It does this
  only with decode context parallelism off (`decode_context_parallel_size == 1`)
  ([`gqa_head_padding.py`](https://github.com/vllm-project/vllm-torchtpu/blob/348f3e751a53701851b048beec0957313e6bb4ac/src/vllm_torchtpu/gqa_head_padding.py#L53-L121),
  registered per architecture in
  [`models/vllm/__init__.py`](https://github.com/vllm-project/vllm-torchtpu/blob/348f3e751a53701851b048beec0957313e6bb4ac/src/vllm_torchtpu/models/vllm/__init__.py#L34-L43)).
- **`VLLM_XLA_USE_SPMD` tightens it.** The KV heads must divide by TP, with no
  replication; MLA models are exempt, since their single latent KV head is kept
  whole on every device
  ([`runner/kv_cache_manager.py`](https://github.com/vllm-project/vllm-torchtpu/blob/348f3e751a53701851b048beec0957313e6bb4ac/src/vllm_torchtpu/runner/kv_cache_manager.py#L1300-L1307),
  [and](https://github.com/vllm-project/vllm-torchtpu/blob/348f3e751a53701851b048beec0957313e6bb4ac/src/vllm_torchtpu/runner/kv_cache_manager.py#L1936-L1970)).
- **One model tightens it.** Its attention layer requires the attention heads
  to divide by TP.
-->

<!-- /kb-scope -->

Head counts are not the only limit on TP. On TPU, some sizes fail for every
model: torch_tpu has no one-device layout on tpu7x, so TP 1 fails there with
`No TPU topology found for count: 1` (its v7 topology table starts at 2 devices,
[`tpu_hardware.cc`](https://github.com/google-pytorch/torch_tpu/blob/3c4095722d0690c097a208dc921cae9b6a1edcaf/csrc/common/tpu_hardware.cc#L438-L448));
TP above 1 cannot be combined with pipeline parallelism; and hybrid Gated
DeltaNet models limit TP through the kernel's block size. See
`index.py get vllm-torchtpu-mesh-constraints` for each rule and its source.

## TP in code on torch_tpu

Writing TP on torch_tpu (one `torchrun` worker per device, a DTensor `parallelize_module`
example, and the Hugging Face `tp_plan` and `set_device` traps of transformers before v5.21)
has its own page: `index.py get torch-tpu-tp-in-code`.

## Pitfalls

- TP collectives sit on the critical path; XLA overlaps them imperfectly, and the book
  reports a latency hit on sharded matmuls above BS≈32 in generation
  (scaling-book, Part 7 (`index.py get scaling-book-inference`)). Collective matmul (`index.py get concept-collective-matmul`)
  is the fix when it matters.
- On GPUs TP is confined to one NVLink node (~8-way, `Y < F/2475`)
  (scaling-book, Part 12 (`index.py get scaling-book-gpus`)); TPU pods lift that limit to the ICI
  bound above.

## See also

- Parallelism strategies (`index.py get concept-parallelism-strategies`) (hub), FSDP (`index.py get concept-fsdp`),
  Collective costs (`index.py get concept-collective-costs`), Prefill vs decode (`index.py get concept-prefill-vs-decode`)

## Sources

- How To Scale Your Model, Part 5: Training Parallelism (scaling-book) (`index.py get scaling-book-training`)
- How To Scale Your Model, Part 6: Training LLaMA 3 on TPUs (scaling-book) (`index.py get scaling-book-applied-training`)
- How To Scale Your Model, Part 7: Inference (scaling-book) (`index.py get scaling-book-inference`)
- How To Scale Your Model, Part 8: Serving LLaMA 3 on TPUs (scaling-book) (`index.py get scaling-book-applied-inference`)
- How To Scale Your Model, Part 12: How to Think About GPUs (scaling-book) (`index.py get scaling-book-gpus`)
- vLLM at a810316c08, the head-divisibility checks:
  - https://github.com/vllm-project/vllm/blob/a810316c0894b8a43e53458ae5b14c9ad0b18b5d/vllm/config/model.py
- vllm-torchtpu at 348f3e75, the TPU head rules:
  - https://github.com/vllm-project/vllm-torchtpu/blob/348f3e751a53701851b048beec0957313e6bb4ac/src/vllm_torchtpu/gqa_head_padding.py
- torch_tpu at 3c409572 (tpu7x layouts):
  - https://github.com/google-pytorch/torch_tpu/blob/3c4095722d0690c097a208dc921cae9b6a1edcaf/csrc/common/tpu_hardware.cc
- Knowledge-base pages this one cites: `index.py get hw-tpu-v4`, `index.py get hw-tpu-v5e`,
  `index.py get hw-tpu-v6e`, `index.py get hw-tpu-7x`, `index.py get vllm-sharding-heuristics`,
  `index.py get vllm-tp-dp-plan`, `index.py get vllm-torchtpu-mesh-constraints`,
  `index.py get torch-tpu-tp-in-code`

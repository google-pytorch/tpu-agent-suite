<!--
Copyright 2026 Google LLC

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
---
entry: serving-trace-attribution
keyword: serving-trace-attribution
url: not applicable -- see Sources
authority: first-party-verified
retrieved: 2026-10-16
source_updated: 2026-10-16
generator: authored
---

# Reading a vLLM serving trace on TPU: which layout a collective comes from

How to attribute the collectives and memory in an XProf trace of a vLLM
server on TPU to its layout (TP, DP, EP), before changing the layout.

## Applies when

- A serving profile shows a large share of all-reduce, all-gather or
  reduce-scatter, and the question is whether a different TP / DP / EP
  would help.
- A long time to first token needs explaining.
- KV-cache capacity per replica is in question.

## Collectives

- **All-reduce in an inference trace is tensor parallelism.** One per layer
  after the attention output projection and one after the MLP down
  projection, whenever TP > 1, however the KV heads are split. There is no
  backward pass, so no gradient all-reduce.

<!-- kb-scope kind=measured_result model_ids=google/gemma-4-31B-it tpu_gen=tpu7x engine=vllm-torchtpu -->

- **A collective-bound prefill favors fewer TP ranks.** When collectives take
  a large share of the prefill step (25% or more; 43% on Gemma-4-31B at
  TP 4 at 8k/1k with 128 users), halving TP shortens the all-reduce group
  and doubles the replicas that prefill in parallel. Decode reads every
  weight each step, so fewer TP ranks make each decode step slower: the
  change wins only at prefill-heavy points. See `index.py get
  vllm-tp-dp-plan` for the measured table.

<!-- kb-scope-generic
- **A collective-bound prefill favors fewer TP ranks.** When collectives take
  a large share of the prefill step (25% or more), halving TP shortens the
  all-reduce group and doubles the replicas that prefill in parallel. Decode
  reads every weight each step, so fewer TP ranks make each decode step
  slower: the change wins only at prefill-heavy points. See `index.py get
  vllm-tp-dp-plan` for the measured table.
-->

<!-- /kb-scope -->

- **MoE dispatch and combine show as all-gather / reduce-scatter pairs**, not
  all-to-all, and are the expert-parallel collective, not FSDP. The experts
  per device are in the grouped-matmul kernel name (`gmm_v2-g_<E>`). Adding
  TP does not shrink these.

## Long time to first token

Before blaming collectives, count the prefill steps a request waits for:
each replica works through its share of the queue in chunks of
`--max-num-batched-tokens`, so a request can wait about
(concurrency / DP) x input length / max-num-batched-tokens prefill steps. A
TTFT many times the prefill step time with a modest collective share is
queueing, not communication.

## KV cache

- Each vLLM engine logs `TPU KV cache size: N tokens` once at startup (older
  vLLM builds print `GPU` there whatever the device); with
  DP every rank logs its own (prefixed `EngineCore_DP<k>`), so multiply by
  the replicas for the deployment's total.
- GQA: TP shards KV heads only down to one per device; past that they are
  replicated, so KV heads per device = max(1, KV heads / TP).
- The RPA KV cache interleaves K and V: each KV head takes two rows on a
  device (one at head_dim 64, where K and V share a row), padded up to the KV
  dtype's packing (2 for bf16, 4 for fp8). One bf16 head per device (two
  rows) fills the packing; padding appears only when the rows fall short, or
  when TP exceeds the KV heads and heads are replicated.
- MLA keeps one latent per token on every TP rank, so TP does not divide the
  KV cache; only DP (and context parallelism) multiplies capacity.

<!-- kb-scope kind=arch_spec model_ids=google/gemma-4-31B-it -->

- Sliding-window layers keep only their window per sequence under vLLM's
  hybrid KV-cache manager; Gemma-4-31B keeps 1024 tokens in 50 of 60 layers.

<!-- kb-scope-generic
- Sliding-window layers keep only their window per sequence under vLLM's
  hybrid KV-cache manager.
-->

<!-- /kb-scope -->

## Decode attention

- `--attention-backend CUSTOM`, which onboarding passes by default, runs the
  plugin's batched RPA kernel (trace names `RPAd-snh-...`); no knob sets its
  decode blocks.

<!-- kb-scope kind=measured_result model_ids=google/gemma-3-27b-it tpu_gen=tpu7x engine=vllm-torchtpu -->

- `FLASH_ATTN` runs the RPA v3 kernel (`RPAd-...-bkv_<block>_<chunk>`), whose
  stock decode branch sets block = chunk = min(a VMEM-sized cap,
  max_model_len). The cap is 16 MiB worth of KV rows for the device's KV
  heads (32768 tokens for one bf16 KV head at head_dim 128), so at the
  usual context lengths block = chunk = max_model_len: every decode step
  computes over max_model_len slots, and sliding-window layers cannot skip
  blocks outside their window. `TPU_RPA_DECODE_BLOCK_SIZES` (with a plugin
  patch) sets per-layer blocks; on Gemma-3-27B it cut the decode step from
  21.9 to 11.9 ms.

<!-- kb-scope-generic
- `FLASH_ATTN` runs the RPA v3 kernel (`RPAd-...-bkv_<block>_<chunk>`), whose
  stock decode branch sets block = chunk = min(a VMEM-sized cap,
  max_model_len). The cap is 16 MiB worth of KV rows for the device's KV
  heads (32768 tokens for one bf16 KV head at head_dim 128), so at the
  usual context lengths block = chunk = max_model_len: every decode step
  computes over max_model_len slots, and sliding-window layers cannot skip
  blocks outside their window. `TPU_RPA_DECODE_BLOCK_SIZES` (with a plugin
  patch) sets per-layer blocks.
-->

<!-- /kb-scope -->

<!-- kb-scope kind=measured_result model_ids=google/gemma-4-31B-it tpu_gen=tpu7x engine=vllm-torchtpu -->

- So when batched decode attention dominates a CUSTOM server's decode step,
  RPA v3 with sized decode blocks is the alternative to measure; models
  whose RPA v3 kernels fail to compile (Gemma-4-31B, VMEM) stay on CUSTOM.

<!-- kb-scope-generic
- So when batched decode attention dominates a CUSTOM server's decode step,
  RPA v3 with sized decode blocks is the alternative to measure; models
  whose RPA v3 kernels fail to compile (VMEM) stay on CUSTOM.
-->

<!-- /kb-scope -->

## Related

- How onboarding plans TP and DP, and TP versus replicas measured:
  `index.py get vllm-tp-dp-plan`.
- Layouts that fail to start: `index.py get vllm-torchtpu-mesh-constraints`.
- Serving knobs measured on vLLM-TorchTPU:
  `index.py get vllm-torchtpu-measured-serving-knobs`.
- The rules that turn a trace into layout and knob changes:
  `index.py get vllm-sharding-heuristics` and
  `index.py get vllm-serving-heuristics`.

## Sources

- tpu-sharding's detector rules (`package/references/tpu-sharding/detectors.md`,
  `package/scripts/tpu-sharding/serving_analysis/`).

<!-- kb-scope kind=measured_result model_ids=Qwen/Qwen3.8-27B,google/gemma-4-31B-it,google/gemma-3-27b-it tpu_gen=tpu7x engine=vllm-torchtpu -->

- Profiles of Gemma-3-27B, Gemma-4-31B and Qwen3.8-27B on tpu7x 2x2x1,
  2026-10-14 and 2026-10-15.

<!-- kb-scope-generic
- Serving profiles on tpu7x, 2026-10-14 and 2026-10-15.
-->

<!-- /kb-scope -->

- RPA v3 default block sizes: `get_default_block_sizes` in
  [vllm-torchtpu `kernels/ragged_paged_attention/v3/kernel.py`](https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py),
  read 2026-11-18 at a609a33.
- The KV cache size log line: `update_kv_cache_capacity` in
  [vLLM `v1/core/kv_cache_utils.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_utils.py),
  read 2026-11-18.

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
entry: golden-config-gemma-4-26b-a4b
keyword: golden-config-gemma-4-26b-a4b
url: "not applicable -- see Sources"
authority: first-party-verified
retrieved: 2026-12-04
source_updated: 2026-12-04
generator: authored
model:
  hf_id: google/gemma-4-26B-A4B-it
  hf_revision: 4d7ae4984b7db7de8f8457170b3f1a419ee76d52
  family: gemma
  license: apache-2.0
  gated: false
  aliases:
  - google/gemma-4-26B-A4B
  - gemma-4-26B-A4B-it
  - Gemma-4-26B-A4B
  - Gemma-4-26B
  - gemma4-26b
  version: '4'
  size: 26B-A4B
architecture:
  kind: moe
  layers: 30
  hidden: 2816
  attention: {type: gqa, q_heads: 16, kv_heads: 8, head_dim: 256, sliding_window: 1024}
  layer_mix: {sliding_attention: 25, full_attention: 5}   # every 6th layer is full attention
  global_attention: {kv_heads: 2, head_dim: 512, k_eq_v: true}
  moe: {experts: 128, per_token: 8, shared_expert: true, expert_ffn: 704}
  special: [vision_tower, sliding_window, global_attention_shared_kv, final_logit_softcapping]
  params: {total: 25.2B, active: 3.8B}
  context: 262144
---

# Golden configs: Gemma-4-26B-A4B-it

<!-- kb-scope kind=measured_result model_ids=google/gemma-4-26B-A4B-it tpu_gen=tpu7x engine=vllm-torchtpu knowledge_date=2026-12-04 -->

Serving config for Gemma-4-26B-A4B-it (MoE, 128 experts top-8 plus a shared
expert, sliding-window plus global attention, vision tower) on one TPU7x
2x2x1 host with vllm-torchtpu, measured for this page on a public nightly.

<!-- kb-scope-generic
Serving configs for this model (MoE, 128 experts top-8 plus a shared expert,
sliding-window plus global attention, vision tower). This page may hold only
some of its configs, or none.
-->

<!-- /kb-scope -->

## Model

| Property | Value |
| :--- | :--- |
| Kind | MoE decoder with vision encoder, `Gemma4ForConditionalGeneration` |
| Layers | 30: 25 sliding-window, 5 full (global) attention, every 6th layer global |
| Hidden size | 2816; dense FFN 2112 (`intermediate_size`) beside the MoE block |
| Sliding layers | 16 query heads, 8 KV heads, head dim 256, window 1024 |
| Global layers | 16 query heads, 2 KV heads, head dim 512, `attention_k_eq_v: true` |
| MoE | 128 experts, 8 routed per token + 1 shared, expert FFN 704 |
| Context | 262,144 (`max_position_embeddings`) |
| Vocabulary | 262,144 |
| Vision tower | 27 layers, hidden 1152 (`vision_config`); ~550M parameters (model card) |
| Parameters | 25.2B total, 3.8B active (model card) |
| Weights | bfloat16 (`dtype`) |

- Card: [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/README.md).
- Config at the pinned revision: [config.json@4d7ae49](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/config.json).
- Technical report: [arXiv 2607.02770](https://arxiv.org/abs/2607.02770).
- The dense sibling with configs: `index.py get golden-config-gemma-4-31b`. Why the few global KV heads limit TP: `index.py get gemma-4-serving`.

## Prerequisites

<!-- kb-scope kind=recipe model_ids=google/gemma-4-26B-A4B-it tpu_gen=tpu7x engine=vllm-torchtpu -->

- A TPU7x 2x2x1 slice (4 chips, 8 devices, 1 host). Chip: `index.py get hw-tpu-7x`.
  GKE: `index.py get tpus-in-gke`. TPU VM: `index.py get tpu-vm-guide`.

<!-- kb-scope-generic
- A TPU slice that fits the config you run. GKE: `index.py get tpus-in-gke`.
  TPU VM: `index.py get tpu-vm-guide`.
-->

<!-- /kb-scope -->

- Docker on the TPU host. vllm-torchtpu images: `index.py get vllm-torchtpu-docker`.
- No HF token: the model is not gated (`gated: false` on the HF API).

## Configs

### TPU7x 2x2x1 (4 chips, 8 devices, 1 host): vllm-torchtpu, TP2 x DP4, BF16 weights, FP8 KV cache

```yaml
id: g4-26b-a4b-tpu7x4-vtt-tp2dp4-kvfp8
slice: {chip_gen: tpu7x, topology: 2x2x1, chips: 4, devices: 8, hosts: 1}
backend: vllm-torchtpu
completeness: full
image: vllm/vllm-torchtpu:nightly-20261204-08cbd64-v0.34.0
image_digest: sha256:6d7318d7957dbf6ce8bdb63545531f67e928fb207d952df2466472fea40d114d
required:
  env:
    TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS: 'false'
tunable:
  tp: 2
  dp: 4
  kv_cache_dtype: fp8
  attention_backend: CUSTOM
  max_model_len: 10240
  max_num_seqs: 128
  prefix_caching: false
runnable_as_written: 'yes'
verification_state: reproduced
recommended_for:
- default
basis: only-option
basis_detail: The only config for this model on TPU7x 2x2x1 with vllm-torchtpu.
source:
  kind: suite-measurement
  repo: vllm-project/vllm-torchtpu
  sha: 08cbd64
  measured_on: public image above, GKE, tpu7x 2x2x1
  measured_date: 2026-12-04
  config_from: the agent suite's serving hill-climb on this model and slice (FP8 KV arm), re-run unchanged on the public image
measurement_caveats:
- One run per concurrency point, both on the same server. The hill-climb measured 3,051.7 output tok/s
  per chip at concurrency 256 (mean of 2 runs) on an earlier image; this run is 1.2% below.
- At concurrency 1024, 1 of 4096 requests failed (client ServerDisconnectedError), in the hill-climb
  too. The numbers count the 4095 that completed.
- No accuracy check ran with the FP8 KV cache. The hill-climb's only quality check was a greedy coherence
  test (5 of 5 known answers) on the same layout with a BF16 KV cache.
- Weights were served from a copy of the checkpoint at the revision above, under the HF id as the served
  model name. The config leaves out --revision so a deployment can serve a local snapshot of that revision;
  to pull from Hugging Face instead, add --revision=4d7ae4984b7db7de8f8457170b3f1a419ee76d52.
- Settings not listed are vLLM's defaults on this image; nothing else was passed.
- TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false is already the image's default (vllm-torchtpu
  src/sitecustomize.py at 08cbd64); it is kept because the run passed it.
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false \
  vllm/vllm-torchtpu:nightly-20261204-08cbd64-v0.34.0 \
  vllm serve google/gemma-4-26B-A4B-it \
    --tensor-parallel-size=2 \
    --data-parallel-size=4 \
    --kv-cache-dtype=fp8 \
    --attention-backend=CUSTOM \
    --max-model-len=10240 \
    --max-num-seqs=128 \
    --no-enable-prefix-caching \
    --port 8000
```

```yaml
workload: {tool: vllm bench serve, dataset: random, isl: 8192, osl: 1024, range_ratio: 0.0,
           num_prompts: 4x concurrency, num_warmups: 1x concurrency, concurrency: [256, 1024],
           request_rate: inf, ignore_eos: true, temperature: 0.0, seed: 42, endpoint: /v1/completions}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | TTFT p50 | TPOT p50 | Failed requests |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8k/1k | 256 | 12,066.38 | 3,016.6 | 791.65 ms | 18.99 ms | 0 / 1024 |
| 8k/1k | 1024 | 15,476.38 | 3,869.1 | 33,621.14 ms | 32.21 ms | 1 / 4096 |

Measured for this page on the public nightly above, 2026-12-04; one run per point, concurrency 256 then
1024 on one server. At 1024 the server is saturated: TTFT is mostly queueing.

## Metrics

- Output tok/s: generated tokens per second for the whole slice. Per chip: slice total / chips.
- TTFT p50: time to first token, median over the run's requests. At concurrency 1024 the server
  is saturated and TTFT is mostly queueing.
- TPOT p50: time per output token after the first, median.
- Failed requests: requests that did not complete, out of the run's prompts (4x concurrency).
- ISL/OSL: random-dataset input/output lengths (8k = 8192, 1k = 1024); range_ratio 0.0 means
  fixed lengths.

## Sources

<!-- kb-scope kind=measured_result model_ids=google/gemma-4-26B-A4B-it tpu_gen=tpu7x engine=vllm-torchtpu knowledge_date=2026-12-04 -->

- Measurements made for this page on `vllm/vllm-torchtpu:nightly-20261204-08cbd64-v0.34.0`
  (digest `sha256:6d7318d7957dbf6ce8bdb63545531f67e928fb207d952df2466472fea40d114d`), 2026-12-04,
  tpu7x 2x2x1 on GKE; one run per concurrency point.

<!-- /kb-scope -->

- vllm-project/vllm-torchtpu@08cbd64, retrieved 2026-12-04:
  [`src/sitecustomize.py`](https://github.com/vllm-project/vllm-torchtpu/blob/08cbd646b22ea40c82ddf32ca08482cb6c878224/src/sitecustomize.py)
  (default of `TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS`).
- Hugging Face `google/gemma-4-26B-A4B-it` at 4d7ae4984b7db7de8f8457170b3f1a419ee76d52, retrieved 2026-12-04:
  [config.json](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/config.json),
  [README.md](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/README.md)
  (parameters, context, vision encoder); HF API `gated: false`, license apache-2.0.
- Gemma 4 technical report: [arXiv 2607.02770](https://arxiv.org/abs/2607.02770).

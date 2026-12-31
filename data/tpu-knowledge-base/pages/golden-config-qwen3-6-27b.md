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
entry: golden-config-qwen3-6-27b
keyword: golden-config-qwen3-6-27b
url: "not applicable -- see Sources"
authority: first-party-verified
retrieved: 2026-12-04
source_updated: 2026-12-04
generator: authored
model:
  hf_id: Qwen/Qwen3.6-27B
  hf_revision: 1cda14dd71a3f47115850eb790f416f165da1cb5
  family: qwen
  license: apache-2.0
  gated: false
  aliases:
  - Qwen3.6-27B
  version: '3.6'
  size: 27B
architecture:
  kind: dense
  layers: 64
  hidden: 5120
  attention: {type: gqa, q_heads: 24, kv_heads: 4, head_dim: 256}
  layer_mix: {linear_attention: 48, full_attention: 16}   # every 4th layer is full attention
  linear_attention: {type: gated_deltanet, qk_heads: 16, v_heads: 48, head_dim: 128, conv_kernel: 4}
  special: [linear_attention, attn_output_gate, vision_tower, mtp_1_layer]
  params: {total: 27B}
  context: 262144
---

# Golden configs: Qwen3.6-27B

Serving config for Qwen3.6-27B (dense, Gated DeltaNet linear attention plus
gated full attention, vision tower, MTP layer) on one TPU7x 2x2x1 host with
vllm-torchtpu, FP8 weights quantized on load and MTP speculative decoding,
measured for this page on a public nightly.

## Model

| Property | Value |
| :--- | :--- |
| Kind | Dense decoder with vision encoder, `Qwen3_5ForConditionalGeneration` |
| Layers | 64: 48 Gated DeltaNet (linear attention), 16 gated full attention; every 4th layer is full attention (`full_attention_interval: 4`) |
| Hidden size / FFN | 5120 / 17408 |
| Full attention | 24 query heads, 4 KV heads, head dim 256, output gate (`attn_output_gate: true`), partial rotary 0.25 |
| Linear attention | 16 QK heads, 48 V heads, head dim 128, conv kernel 4 |
| MTP | 1 layer (`mtp_num_hidden_layers: 1`) |
| Context | 262,144 (`max_position_embeddings`); the card says extensible to 1,010,000 with YaRN |
| Vocabulary | 248,320 |
| Vision tower | 27 layers, hidden 1152 (`vision_config`) |
| Parameters | 27B (model card) |
| Weights | bfloat16 (`dtype`) |

- Card: [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1cda14dd71a3f47115850eb790f416f165da1cb5/README.md).
- Config at the pinned revision: [config.json@1cda14d](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1cda14dd71a3f47115850eb790f416f165da1cb5/config.json).
- No paper; the card points to the [Qwen3.6-27B blog post](https://qwen.ai/blog?id=qwen3.6-27b).
- A larger model with the same attention design: `index.py get golden-config-qwen3-5-397b-a17b`.

## Prerequisites

- A TPU7x 2x2x1 slice (4 chips, 8 devices, 1 host). Chip: `index.py get hw-tpu-7x`.
  GKE: `index.py get tpus-in-gke`. TPU VM: `index.py get tpu-vm-guide`.
- Docker on the TPU host. vllm-torchtpu images: `index.py get vllm-torchtpu-docker`.
- No HF token: the model is not gated (`gated: false` on the HF API).
- Allow about 40 minutes for the first start: the server compiles for most of it.

## Configs

### TPU7x 2x2x1 (4 chips, 8 devices, 1 host): vllm-torchtpu, TP2 x DP4, FP8 weights on load, FP8 KV cache, MTP 2

```yaml
id: q36-27b-tpu7x4-vtt-tp2dp4-fp8-mtp2
slice: {chip_gen: tpu7x, topology: 2x2x1, chips: 4, devices: 8, hosts: 1}
backend: vllm-torchtpu
completeness: full
image: vllm/vllm-torchtpu:nightly-20261204-08cbd64-v0.34.0
image_digest: sha256:6d7318d7957dbf6ce8bdb63545531f67e928fb207d952df2466472fea40d114d
required:
  env:
    VLLM_ENGINE_READY_TIMEOUT_S: '3600'
    TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS: 'false'
    VLLM_KV_CACHE_LAYOUT: HND
    TPU_ROPE_CACHE_ROW_MAJOR: '1'
    TPU_TOKEN_BUCKET_LINEAR: '1'
    TPU_GDN_QKVZ_KERNEL_LAYOUT: '1'
    QUANTIZE_ON_LOAD_PREFIXES: mlp,self_attn,linear_attn
  args:
  - --language-model-only
  - --dtype=bfloat16
  - --block-size=128
  - '--speculative-config={"method": "mtp", "num_speculative_tokens": 2}'
tunable:
  tp: 2
  dp: 4
  kv_cache_dtype: fp8_e4m3
  attention_backend: CUSTOM
  max_model_len: 9472
  max_num_batched_tokens: 8192
  max_num_seqs: 384
  gpu_memory_utilization: 0.85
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
  config_from: the agent suite's serving hill-climb on this model and slice, re-run on the public image with
    gpu-memory-utilization lowered from 0.90 to 0.85
measurement_caveats:
- VLLM_ENGINE_READY_TIMEOUT_S=3600 is needed. The server took about 39 minutes to come up, most of it
  compiling; with vLLM's 600 s default the engine times out before it is ready.
- 'gpu-memory-utilization 0.85, not the hill-climb''s 0.90: at 0.90 this image runs out of HBM during
  warmup (RuntimeBufferAllocationFailure). The smaller KV cache costs throughput: against the hill-climb''s
  numbers on an earlier image (2,374.8 and 2,474.5 output tok/s per chip), this run is 10.3% lower at
  concurrency 256 and 3.8% lower at 1024. That earlier image ran 0.90 at 2,397.6 and 2,474.7 when re-run
  on 2026-12-04.'
- One run per concurrency point, both on the same server. At concurrency 1024, 1 of 4096 requests failed
  (client ServerDisconnectedError); the numbers count the 4095 that completed.
- FP8 weights come from QUANTIZE_ON_LOAD_PREFIXES (per-channel float8_e4m3fn for the mlp, self_attn and
  linear_attn layers of the BF16 checkpoint); no --quantization flag. The hill-climb measured MMLU-Pro
  (1,400 questions) at 0.7943 against 0.7907 for BF16, at 0.90 on the earlier image; no accuracy check
  ran for this page.
- The speculative-config method is "mtp", as run; the model card's vLLM example uses "qwen3_next_mtp".
  The server resolved it to the Qwen3_5MTP draft with 2 speculative tokens (engine log), so MTP was on.
- The run passed --revision=1cda14dd71a3f47115850eb790f416f165da1cb5 (the revision in the frontmatter).
  The config leaves it out so a deployment can serve a local snapshot of that revision.
- Settings not listed are vLLM's defaults on this image; nothing else was passed. Checked against
  vllm-torchtpu at 08cbd64, the TPU_* and QUANTIZE_ON_LOAD_PREFIXES variables are in src/vllm_torchtpu/envs.py;
  VLLM_KV_CACHE_LAYOUT is vLLM's own variable, which vllm-torchtpu's compiler reads
  (src/vllm_torchtpu/compilation/tpu_compiler.py); TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false
  is already the image's default (src/sitecustomize.py).
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false \
  -e VLLM_KV_CACHE_LAYOUT=HND \
  -e TPU_ROPE_CACHE_ROW_MAJOR=1 \
  -e TPU_TOKEN_BUCKET_LINEAR=1 \
  -e TPU_GDN_QKVZ_KERNEL_LAYOUT=1 \
  -e QUANTIZE_ON_LOAD_PREFIXES=mlp,self_attn,linear_attn \
  vllm/vllm-torchtpu:nightly-20261204-08cbd64-v0.34.0 \
  vllm serve Qwen/Qwen3.6-27B \
    --tensor-parallel-size=2 \
    --data-parallel-size=4 \
    --kv-cache-dtype=fp8_e4m3 \
    --attention-backend=CUSTOM \
    --max-model-len=9472 \
    --max-num-batched-tokens=8192 \
    --max-num-seqs=384 \
    --gpu-memory-utilization=0.85 \
    --no-enable-prefix-caching \
    --language-model-only \
    --dtype=bfloat16 \
    --block-size=128 \
    '--speculative-config={"method": "mtp", "num_speculative_tokens": 2}' \
    --port 8000
```

```yaml
workload: {tool: vllm bench serve, dataset: random, isl: 8192, osl: 1024, range_ratio: 0.0,
           num_prompts: 4x concurrency, num_warmups: 1x concurrency, concurrency: [256, 1024],
           request_rate: inf, ignore_eos: true, temperature: 0.0, seed: 42, endpoint: /v1/completions}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | TTFT p50 | TPOT p50 | Failed requests |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8k/1k | 256 | 8,516.64 | 2,129.2 | 1,182.72 ms | 26.06 ms | 0 / 1024 |
| 8k/1k | 1024 | 9,518.79 | 2,379.7 | 52,555.28 ms | 52.54 ms | 1 / 4096 |

Measured for this page on the public nightly above, 2026-12-04; one run per point, concurrency 256 then
1024 on one server. TPOT counts MTP: each step can emit up to 3 tokens. At 1024 the server is saturated:
TTFT is mostly queueing.

## Metrics

- Output tok/s: generated tokens per second for the whole slice. Per chip: slice total / chips.
- TTFT p50: time to first token, median over the run's requests. At concurrency 1024 the server
  is saturated and TTFT is mostly queueing.
- TPOT p50: time per output token after the first, median. With MTP, each step can emit up to 3 tokens,
  so TPOT is per emitted token, not per step.
- Failed requests: requests that did not complete, out of the run's prompts (4x concurrency).
- ISL/OSL: random-dataset input/output lengths (8k = 8192, 1k = 1024); range_ratio 0.0 means
  fixed lengths.

## Sources

- Measurements made for this page on `vllm/vllm-torchtpu:nightly-20261204-08cbd64-v0.34.0`
  (digest `sha256:6d7318d7957dbf6ce8bdb63545531f67e928fb207d952df2466472fea40d114d`), 2026-12-04,
  tpu7x 2x2x1 on GKE; one run per concurrency point. The engine log shows the resolved MTP draft.
- vllm-project/vllm-torchtpu@08cbd64, retrieved 2026-12-04:
  - [`src/vllm_torchtpu/envs.py`](https://github.com/vllm-project/vllm-torchtpu/blob/08cbd646b22ea40c82ddf32ca08482cb6c878224/src/vllm_torchtpu/envs.py)
    and [`docs/reference/env_vars.md`](https://github.com/vllm-project/vllm-torchtpu/blob/08cbd646b22ea40c82ddf32ca08482cb6c878224/docs/reference/env_vars.md)
    (the TPU_* and QUANTIZE_ON_LOAD_PREFIXES variables).
  - [`docs/user_guide/quantization.md`](https://github.com/vllm-project/vllm-torchtpu/blob/08cbd646b22ea40c82ddf32ca08482cb6c878224/docs/user_guide/quantization.md)
    (load-time FP8 via QUANTIZE_ON_LOAD_PREFIXES).
  - [`src/vllm_torchtpu/compilation/tpu_compiler.py`](https://github.com/vllm-project/vllm-torchtpu/blob/08cbd646b22ea40c82ddf32ca08482cb6c878224/src/vllm_torchtpu/compilation/tpu_compiler.py)
    (reads VLLM_KV_CACHE_LAYOUT) and [`src/sitecustomize.py`](https://github.com/vllm-project/vllm-torchtpu/blob/08cbd646b22ea40c82ddf32ca08482cb6c878224/src/sitecustomize.py).
  - [`src/vllm_torchtpu/kernels/gdn/v3/config.py`](https://github.com/vllm-project/vllm-torchtpu/blob/08cbd646b22ea40c82ddf32ca08482cb6c878224/src/vllm_torchtpu/kernels/gdn/v3/config.py):
    the Gated DeltaNet block size that allows TP 2 of 48 value heads since 47f0d014a (2026-11-17);
    `index.py get vllm-torchtpu-mesh-constraints`.
- Hugging Face `Qwen/Qwen3.6-27B` at 1cda14dd71a3f47115850eb790f416f165da1cb5, retrieved 2026-12-04:
  [config.json](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1cda14dd71a3f47115850eb790f416f165da1cb5/config.json),
  [README.md](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1cda14dd71a3f47115850eb790f416f165da1cb5/README.md)
  (parameters, context, MTP); HF API `gated: false`, license apache-2.0.

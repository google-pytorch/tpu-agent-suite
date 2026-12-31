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
entry: golden-config-qwen3-5-27b
keyword: golden-config-qwen3-5-27b
url: "not applicable -- see Sources"
authority: first-party-verified
retrieved: 2026-12-07
source_updated: 2026-12-07
generator: authored
model:
  hf_id: Qwen/Qwen3.5-27B
  hf_revision: 81a287ca484a5e71148f5beb7f367bb5286d70f9
  family: qwen
  license: apache-2.0
  gated: false
  aliases:
  - Qwen3.5-27B
  version: '3.5'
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

# Golden configs: Qwen3.5-27B

Serving configs for Qwen3.5-27B (dense, Gated DeltaNet linear attention plus
gated full attention, vision tower, MTP layer) with vllm-torchtpu, both
measured for this page on the same public nightly:

- One TPU7x 2x2x1 host (4 chips): TP2 x DP4, FP8 weights quantized on load,
  BF16 linear-attention state and MTP speculative decoding.
- One TPU7x chip (2 devices): TP2, FP8 weights from `--quantization fp8`, FP8
  KV cache, BF16 linear-attention state, no MTP; operating point concurrency
  256. Measured on one chip of a 2x2x1 host, not on a dedicated 1x1x1 slice.

## Model

| Property | Value |
| :--- | :--- |
| Kind | Dense decoder with vision encoder, `Qwen3_5ForConditionalGeneration` |
| Layers | 64: 48 Gated DeltaNet (linear attention), 16 gated full attention; every 4th layer is full attention (`full_attention_interval: 4`) |
| Hidden size / FFN | 5120 / 17408 |
| Full attention | 24 query heads, 4 KV heads, head dim 256, output gate (`attn_output_gate: true`), partial rotary 0.25 |
| Linear attention | 16 QK heads, 48 V heads, head dim 128, conv kernel 4; recurrent state float32 in the config (`mamba_ssm_dtype`) |
| MTP | 1 layer (`mtp_num_hidden_layers: 1`) |
| Context | 262,144 (`max_position_embeddings`); the card says extensible to 1,010,000 |
| Vocabulary | 248,320 |
| Vision tower | 27 layers, hidden 1152 (`vision_config`) |
| Parameters | 27B (model card) |
| Weights | bfloat16 (`dtype`) |

- Card: [Qwen/Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/blob/81a287ca484a5e71148f5beb7f367bb5286d70f9/README.md).
- Config at the pinned revision: [config.json@81a287c](https://huggingface.co/Qwen/Qwen3.5-27B/blob/81a287ca484a5e71148f5beb7f367bb5286d70f9/config.json).
- No paper; the card points to the [Qwen3.5 blog post](https://qwen.ai/blog?id=qwen3.5).
- A larger model with the same attention design: `index.py get golden-config-qwen3-5-397b-a17b`.

## Prerequisites

- A TPU7x 2x2x1 slice (4 chips, 8 devices, 1 host) for the 4-chip config, or one
  TPU7x chip (2 devices) for the 1-chip config; the 1-chip config was measured
  with TP2 on one chip of a 2x2x1 host. Chip: `index.py get hw-tpu-7x`.
  GKE: `index.py get tpus-in-gke`. TPU VM: `index.py get tpu-vm-guide`.
- Docker on the TPU host. vllm-torchtpu images: `index.py get vllm-torchtpu-docker`.
- No HF token: the model is not gated (`gated: false` on the HF API).
- Allow about 40 minutes for the first start: the measured 4-chip server took 2,220 s to
  come up. Both configs set VLLM_ENGINE_READY_TIMEOUT_S=3600 for this.

## Configs

### TPU7x 2x2x1 (4 chips, 8 devices, 1 host): vllm-torchtpu, TP2 x DP4, FP8 weights on load, FP8 KV cache, BF16 linear-attention state, MTP 3

```yaml
id: q35-27b-tpu7x4-vtt-tp2dp4-fp8-mtp3
slice: {chip_gen: tpu7x, topology: 2x2x1, chips: 4, devices: 8, hosts: 1}
backend: vllm-torchtpu
completeness: full
image: vllm/vllm-torchtpu:nightly-20261204-08cbd64-v0.34.0
image_digest: sha256:6d7318d7957dbf6ce8bdb63545531f67e928fb207d952df2466472fea40d114d
required:
  env:
    VLLM_ENGINE_READY_TIMEOUT_S: '3600'
    VLLM_HTTP_TIMEOUT_KEEP_ALIVE: '120'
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
  - --mamba-ssm-cache-dtype=bfloat16
  - '--speculative-config={"method": "mtp", "num_speculative_tokens": 3}'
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
  measured_date: 2026-12-07
  config_from: the agent suite's serving hill-climb on this model and slice, re-run on the public image with
    gpu-memory-utilization lowered from 0.90 to 0.85 and VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120 added
measurement_caveats:
- 'gpu-memory-utilization 0.85, not the hill-climb''s 0.90: at 0.90 this image runs out of HBM during
  warmup (RuntimeBufferAllocationFailure). At 0.85 the KV cache holds 1,549,289 tokens.'
- VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120 is needed. vLLM's default keeps idle HTTP connections for 5 s. A run
  of this config without it on 2026-12-04 lost 6 of 4096 requests at concurrency 1024 (client
  ServerDisconnectedError, no server-side error); with it, 0 of 4096 failed. Output throughput matched
  that run within 0.5% at both concurrencies.
- 'Throughput against the hill-climb''s numbers on an earlier image (2,522.4 and 2,753.9 output tok/s
  per chip): this run is 9.86% lower at concurrency 256, just inside a 10% tolerance, and 7.57% lower at
  1024. The smaller KV cache at 0.85 may explain it; this run does not show that.'
- One run per concurrency point, both on the same server; 0 failed requests at either point.
- At concurrency 1024 the server is saturated. TTFT p50 is 35,598.44 ms, mostly queueing; the
  hill-climb measured 15,534.3 ms at 1024 on its image.
- VLLM_ENGINE_READY_TIMEOUT_S=3600 is needed. The server took 2,220 s to come up; with vLLM's 600 s
  default the engine times out before it is ready.
- FP8 weights come from QUANTIZE_ON_LOAD_PREFIXES (per-channel float8_e4m3fn for the mlp, self_attn and
  linear_attn layers of the BF16 checkpoint); no --quantization flag. --mamba-ssm-cache-dtype=bfloat16
  overrides the config's float32 linear-attention state. MMLU-Pro (1,400 questions, thinking off) on this
  image with this config, without VLLM_HTTP_TIMEOUT_KEEP_ALIVE, on 2026-12-04, scored 0.7864 +/- 0.0107
  against 0.7957 +/- 0.0106 for BF16 (-0.93 pp). The BF16 baseline is the hill-climb's run (TP4 x DP2,
  earlier image), not a fresh run on this image. The hill-climb's own FP8 run scored 0.7821 (-1.36 pp).
- 'The speculative-config method is "mtp", as run; the model card''s vLLM example uses "qwen3_next_mtp".
  The benchmark client reported a mean acceptance length of 3.66 at concurrency 256 and 3.65 at 1024
  (acceptance rate 88.75% and 88.49%), so MTP was on.'
- The run passed --revision=81a287ca484a5e71148f5beb7f367bb5286d70f9 (the revision in the frontmatter).
  The config leaves it out so a deployment can serve a local snapshot of that revision. The run also
  passed --served-model-name Qwen/Qwen3.5-27B (the model id) and --host 0.0.0.0; the config leaves
  them out.
- Settings not listed are vLLM's defaults on this image; nothing else was passed. Checked against
  vllm-torchtpu at 08cbd64, the TPU_* and QUANTIZE_ON_LOAD_PREFIXES variables are in src/vllm_torchtpu/envs.py;
  VLLM_KV_CACHE_LAYOUT is vLLM's own variable, which vllm-torchtpu's compiler reads
  (src/vllm_torchtpu/compilation/tpu_compiler.py); TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false
  is already the image's default (src/sitecustomize.py). VLLM_HTTP_TIMEOUT_KEEP_ALIVE and
  VLLM_ENGINE_READY_TIMEOUT_S are vLLM's own (vllm/envs.py at v0.34.0, the vLLM vllm-torchtpu 08cbd64 pins).
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120 \
  -e TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false \
  -e VLLM_KV_CACHE_LAYOUT=HND \
  -e TPU_ROPE_CACHE_ROW_MAJOR=1 \
  -e TPU_TOKEN_BUCKET_LINEAR=1 \
  -e TPU_GDN_QKVZ_KERNEL_LAYOUT=1 \
  -e QUANTIZE_ON_LOAD_PREFIXES=mlp,self_attn,linear_attn \
  vllm/vllm-torchtpu:nightly-20261204-08cbd64-v0.34.0 \
  vllm serve Qwen/Qwen3.5-27B \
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
    --mamba-ssm-cache-dtype=bfloat16 \
    '--speculative-config={"method": "mtp", "num_speculative_tokens": 3}' \
    --port 8000
```

```yaml
workload: {tool: vllm bench serve, dataset: random, isl: 8192, osl: 1024, range_ratio: 0.0,
           num_prompts: 4x concurrency, num_warmups: 1x concurrency, concurrency: [256, 1024],
           request_rate: inf, ignore_eos: true, temperature: 0.0, seed: 42, endpoint: /v1/completions}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | TTFT p50 | TPOT p50 | ITL p50 | Failed requests |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8k/1k | 256 | 9,094.21 | 2,273.6 | 1,174.97 ms | 23.68 ms | 35.26 ms | 0 / 1024 |
| 8k/1k | 1024 | 10,181.46 | 2,545.4 | 35,598.44 ms | 58.93 ms | 306.08 ms | 0 / 4096 |

Measured for this page on the public nightly above, 2026-12-07; one run per point, concurrency 256 then
1024 on one server. TPOT counts MTP: each step can emit up to 4 tokens. At 1024 the server is saturated:
TTFT is mostly queueing.

### TPU7x 1 chip (2 devices, 1 host): vllm-torchtpu, TP2, FP8 weights, FP8 KV cache, BF16 linear-attention state, no MTP

```yaml
id: q35-27b-tpu7x1-vtt-tp2-fp8
slice: {chip_gen: tpu7x, topology: 1x1x1, chips: 1, devices: 2, hosts: 1}
backend: vllm-torchtpu
completeness: full
image: vllm/vllm-torchtpu:nightly-20261204-08cbd64-v0.34.0
image_digest: sha256:6d7318d7957dbf6ce8bdb63545531f67e928fb207d952df2466472fea40d114d
required:
  quantization: fp8
  env:
    VLLM_ENGINE_READY_TIMEOUT_S: '3600'
    VLLM_HTTP_TIMEOUT_KEEP_ALIVE: '120'
    TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS: 'false'
  args:
  - --language-model-only
  - --mamba-ssm-cache-dtype=bfloat16
tunable:
  tp: 2
  dp: 1
  kv_cache_dtype: fp8
  attention_backend: CUSTOM
  max_model_len: 10240
  max_num_batched_tokens: 8192
  max_num_seqs: 256
  gpu_memory_utilization: 0.85
  prefix_caching: false
runnable_as_written: 'yes'
verification_state: reproduced
recommended_for:
- default
basis: only-option
basis_detail: The only config for this model on one TPU7x chip with vllm-torchtpu.
source:
  kind: suite-measurement
  repo: vllm-project/vllm-torchtpu
  sha: 08cbd64
  measured_on: public image above, GKE, TP2 on one chip of a tpu7x 2x2x1 host
  measured_date: 2026-12-07
  config_from: the agent suite's serving hill-climb on this model (its 1-chip arm, on an earlier image),
    re-run on the public image with gpu-memory-utilization set to 0.85 and VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120
    added
measurement_caveats:
- 'Measured with TP2 on one chip of a tpu7x 2x2x1 host, as the hill-climb ran it, not on a dedicated
  1x1x1 slice: the server''s pod held the host''s 4 chips and used 2 of its 8 devices. The slice above
  is the footprint the config uses; a 1x1x1 slice was not measured.'
- 'gpu-memory-utilization 0.85, not the default (0.92 on this image: an HBM cap of 87.16 of 94.74 GiB):
  at the default this image runs out of HBM during warmup (RuntimeBufferAllocationFailure), after allocating a KV cache of
  3,084,970 tokens. At 0.85 the KV cache holds 2,753,877 tokens (268.93 requests of 10,240 tokens).'
- 'Operating point: concurrency 256, the max-num-seqs. Concurrency 512 adds 0.6% output throughput:
  requests above 256 wait in the queue, and TTFT p50 rises to 109,449.46 ms.'
- 'Throughput against the hill-climb''s numbers on an earlier image (2,479 and 2,626 output tok/s at
  concurrency 128 and 256): this run is 14.4% lower at 128 and 9.0% lower at 256. The KV cache is also
  smaller (2,753,877 tokens against 3,653,632); whether the gap comes from the image or the KV cache is
  not established.'
- One run per concurrency point, all on one server; 0 failed requests at every point.
- 'FP8 weights come from --quantization fp8, quantized online from the BF16 checkpoint; no
  QUANTIZE_ON_LOAD_PREFIXES. --kv-cache-dtype fp8 is as run. --mamba-ssm-cache-dtype=bfloat16
  overrides the config''s float32 linear-attention state. MMLU-Pro (100 questions per subject, 1,400 in
  all, thinking off) on this image with this config scored 0.7907 +/- 0.0106 against 0.7957 +/- 0.0106
  for BF16 (-0.50 pp). The BF16 baseline is the one the 4-chip config uses (the hill-climb''s TP4 x
  DP2 run on an earlier image), not a fresh run on this image.'
- 'Online FP8 weight quantization failed a quality probe in another hill-climb trial with a different
  config; this config''s MMLU-Pro run above passes.'
- No MTP and no --speculative-config.
- VLLM_ENGINE_READY_TIMEOUT_S=3600 and VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120 as for the 4-chip config;
  TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false is already the image's default
  (src/sitecustomize.py). The run passed --data-parallel-size 1, vLLM's default.
- The run passed --revision=81a287ca484a5e71148f5beb7f367bb5286d70f9 (the revision in the frontmatter).
  The config leaves it out so a deployment can serve a local snapshot of that revision. The run also
  passed --served-model-name Qwen/Qwen3.5-27B (the model id) and --host 0.0.0.0; the config leaves
  them out.
- Settings not listed are vLLM's defaults on this image; nothing else was passed.
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120 \
  -e TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false \
  vllm/vllm-torchtpu:nightly-20261204-08cbd64-v0.34.0 \
  vllm serve Qwen/Qwen3.5-27B \
    --quantization=fp8 \
    --tensor-parallel-size=2 \
    --data-parallel-size=1 \
    --kv-cache-dtype=fp8 \
    --attention-backend=CUSTOM \
    --max-model-len=10240 \
    --max-num-batched-tokens=8192 \
    --max-num-seqs=256 \
    --gpu-memory-utilization=0.85 \
    --no-enable-prefix-caching \
    --language-model-only \
    --mamba-ssm-cache-dtype=bfloat16 \
    --port 8000
```

```yaml
workload: {tool: vllm bench serve, dataset: random, isl: 8192, osl: 1024, range_ratio: 0.0,
           num_prompts: 4x concurrency (16 at concurrency 1), num_warmups: 1x concurrency,
           concurrency: [1, 8, 32, 64, 128, 256, 512], request_rate: inf, ignore_eos: true,
           temperature: 0.0, seed: 42, endpoint: /v1/completions}
```

| ISL/OSL | Concurrency | Output tok/s (1 chip) | Per chip | TTFT p50 | TPOT p50 | ITL p50 | Failed requests |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8k/1k | 1 | 63.07 | 63.1 | 316.53 ms | 15.56 ms | 15.60 ms | 0 / 16 |
| 8k/1k | 8 | 437.03 | 437.0 | 1,375.04 ms | 17.05 ms | 16.10 ms | 0 / 32 |
| 8k/1k | 32 | 1,198.87 | 1,198.9 | 1,390.04 ms | 25.27 ms | 18.22 ms | 0 / 128 |
| 8k/1k | 64 | 1,641.72 | 1,641.7 | 1,402.82 ms | 37.56 ms | 21.61 ms | 0 / 256 |
| 8k/1k | 128 | 2,121.30 | 2,121.3 | 1,423.56 ms | 58.43 ms | 27.19 ms | 0 / 512 |
| 8k/1k | 256 | 2,390.26 | 2,390.3 | 1,541.65 ms | 104.43 ms | 40.32 ms | 0 / 1024 |
| 8k/1k | 512 | 2,403.79 | 2,403.8 | 109,449.46 ms | 105.09 ms | 40.47 ms | 0 / 2048 |

Measured for this page on the public nightly above, 2026-12-07, with TP2 on one chip of a 2x2x1 host;
one run per point, concurrency 1 to 512 in order on one server. Concurrency 256 is the operating point:
at 512 requests queue behind max-num-seqs 256, so TTFT is mostly queueing.

## Metrics

- Output tok/s: generated tokens per second for the whole slice (for the 1-chip config, the one
  chip). Per chip: slice total / chips.
- TTFT p50: time to first token, median over the run's requests. At concurrency 1024 on 4 chips and
  512 on 1 chip the server is saturated and TTFT is mostly queueing.
- TPOT p50: time per output token after the first, median over requests. With MTP (4-chip config),
  each step can emit up to 4 tokens (3 speculative plus 1), so TPOT is per emitted token, not per step.
- ITL p50: inter-token latency, the median gap between streamed chunks, as `vllm bench serve` reports
  it. With MTP a chunk can hold several tokens.
- Failed requests: requests that did not complete, out of the run's prompts (4x concurrency; 16 at
  concurrency 1).
- ISL/OSL: random-dataset input/output lengths (8k = 8192, 1k = 1024); range_ratio 0.0 means
  fixed lengths.

## Sources

- Measurements made for this page on `vllm/vllm-torchtpu:nightly-20261204-08cbd64-v0.34.0`
  (digest `sha256:6d7318d7957dbf6ce8bdb63545531f67e928fb207d952df2466472fea40d114d`), 2026-12-07,
  on GKE; one run per concurrency point:
  - 4-chip config: tpu7x 2x2x1. The 0.90 out-of-HBM start, the run without
    VLLM_HTTP_TIMEOUT_KEEP_ALIVE and the MMLU-Pro run are from 2026-12-04 on the same image.
  - 1-chip config: TP2 on one chip of a tpu7x 2x2x1 host, with its MMLU-Pro run (100 questions per
    subject) on the same server settings; the out-of-HBM start at the default
    gpu-memory-utilization is from the same day and image. The hill-climb figures it is compared with
    (2,479 and 2,626 output tok/s at concurrency 128 and 256, KV cache 3,653,632 tokens) are from the
    agent suite's hill-climb on an earlier image.
- vllm-project/vllm-torchtpu@08cbd64, retrieved 2026-12-07:
  - [`src/vllm_torchtpu/envs.py`](https://github.com/vllm-project/vllm-torchtpu/blob/08cbd646b22ea40c82ddf32ca08482cb6c878224/src/vllm_torchtpu/envs.py)
    and [`docs/reference/env_vars.md`](https://github.com/vllm-project/vllm-torchtpu/blob/08cbd646b22ea40c82ddf32ca08482cb6c878224/docs/reference/env_vars.md)
    (the TPU_* and QUANTIZE_ON_LOAD_PREFIXES variables).
  - [`docs/user_guide/quantization.md`](https://github.com/vllm-project/vllm-torchtpu/blob/08cbd646b22ea40c82ddf32ca08482cb6c878224/docs/user_guide/quantization.md)
    (load-time FP8 via QUANTIZE_ON_LOAD_PREFIXES).
  - [`src/vllm_torchtpu/compilation/tpu_compiler.py`](https://github.com/vllm-project/vllm-torchtpu/blob/08cbd646b22ea40c82ddf32ca08482cb6c878224/src/vllm_torchtpu/compilation/tpu_compiler.py)
    (reads VLLM_KV_CACHE_LAYOUT) and [`src/sitecustomize.py`](https://github.com/vllm-project/vllm-torchtpu/blob/08cbd646b22ea40c82ddf32ca08482cb6c878224/src/sitecustomize.py).
  - [`pyproject.toml`](https://github.com/vllm-project/vllm-torchtpu/blob/08cbd646b22ea40c82ddf32ca08482cb6c878224/pyproject.toml):
    builds on vLLM v0.34.0.
  - [`src/vllm_torchtpu/kernels/gdn/v3/config.py`](https://github.com/vllm-project/vllm-torchtpu/blob/08cbd646b22ea40c82ddf32ca08482cb6c878224/src/vllm_torchtpu/kernels/gdn/v3/config.py):
    the Gated DeltaNet block size that allows TP 2 of 48 value heads since 47f0d014a (2026-11-17);
    `index.py get vllm-torchtpu-mesh-constraints`.
- vllm-project/vllm@v0.34.0, retrieved 2026-12-07:
  [`vllm/envs.py`](https://github.com/vllm-project/vllm/blob/0c57b4195da4a6b69a7725908e428053e51e51b8/vllm/envs.py)
  (VLLM_HTTP_TIMEOUT_KEEP_ALIVE, default 5; VLLM_ENGINE_READY_TIMEOUT_S, default 600) and
  [`vllm/engine/arg_utils.py`](https://github.com/vllm-project/vllm/blob/0c57b4195da4a6b69a7725908e428053e51e51b8/vllm/engine/arg_utils.py)
  (`--mamba-ssm-cache-dtype`).
- Hugging Face `Qwen/Qwen3.5-27B` at 81a287ca484a5e71148f5beb7f367bb5286d70f9, retrieved 2026-12-07:
  [config.json](https://huggingface.co/Qwen/Qwen3.5-27B/blob/81a287ca484a5e71148f5beb7f367bb5286d70f9/config.json),
  [README.md](https://huggingface.co/Qwen/Qwen3.5-27B/blob/81a287ca484a5e71148f5beb7f367bb5286d70f9/README.md)
  (parameters, context, MTP); HF API `gated: false`, license apache-2.0.

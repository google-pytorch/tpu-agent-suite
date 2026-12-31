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
entry: golden-config-qwen3-32b
keyword: golden-config-qwen3-32b
url: "not applicable -- see Sources"
authority: first-party-verified
retrieved: 2026-11-24
source_updated: 2026-10-20
generator: authored
model:
  hf_id: Qwen/Qwen3-32B
  hf_revision: 9216db5781bf21249d130ec9da846c4624c16137
  family: qwen
  license: apache-2.0
  gated: false
  aliases:
  - Qwen3-32B
  version: '3'
  size: 32B
architecture:
  kind: dense
  layers: 64
  hidden: 5120
  attention: {type: gqa, q_heads: 64, kv_heads: 8, head_dim: 128}
  special: []
  params: {total: 32.8B}
  context: 40960
---

# Golden configs: Qwen3-32B

Published serving configs for `Qwen/Qwen3-32B` (BF16 checkpoint) on TPU:
tpu-inference on v7x (1 chip) and v6e (4 chips) from tpu-recipes, and
sglang-jax on v6e (4 chips) from the sglang-jax cookbook.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `Qwen3ForCausalLM`, dense |
| Layers / hidden / FFN | 64 / 5120 / 25600 |
| Attention | GQA, 64 query heads, 8 KV heads, head_dim 128 (no sliding window) |
| Parameters | 32.8B total, 31.2B non-embedding (model card) |
| Context | `max_position_embeddings` 40960; the card says 32,768 native, 131,072 with YaRN |
| dtype | bfloat16, untied embeddings, vocab 151936 |

- Card: https://huggingface.co/Qwen/Qwen3-32B (`index.py get qwen3-32b`).
- Config at revision: https://huggingface.co/Qwen/Qwen3-32B/raw/9216db5781bf21249d130ec9da846c4624c16137/config.json (`index.py get qwen3-32b-config`).
- Paper: Qwen3 Technical Report, https://arxiv.org/abs/2505.09388.

## Prerequisites

- v7x configs: one TPU7x chip, topology 1x1x1. The recipe uses a GKE node pool of
  machine type `tpu7x-standard-1t` (`index.py get tpus-in-gke`). The recipe itself:
  `index.py get tpu-recipes-ironwood-qwen3-32b`.
- v6e configs: a v6e-4 TPU VM, topology 2x2 (`index.py get tpu-vm-guide`,
  `index.py get hw-tpu-v6e`).
- Docker on the host. Backends: `index.py get tpu-inference`, `index.py get sglang-tpu`.
- No HF token needed: the model is not gated.

## Configs

### v7x 1x1x1 (1 chip, 2 devices, 1 host): tpu-inference, TP2, FP8 (qwix), 1k/8k and 8k/1k

```yaml
id: q3-32b-tpu7x1-tpuinf-tp2-fp8-len9216
slice: {chip_gen: tpu7x, topology: 1x1x1, chips: 1, devices: 2, hosts: 1}
backend: tpu-inference
scope: {kind: golden_config, model_family: qwen, model_ids: [Qwen/Qwen3-32B], tpu_gen: [tpu7x], engine: [tpu-inference]}
completeness: full
image: vllm/vllm-tpu:nightly-20260914-2ea06d0-51da0ca
required:
  env:
    LAYOUT_Q_PROJ_AS_NDH: '1'
    USE_BATCHED_RPA_KERNEL: '1'
    HF_HOME: /data
  args:
  - --block-size=256
  - '--additional-config={"quantization": {"qwix": {"rules": [{"module_path": ".*", "weight_qtype": "float8_e4m3fn",
    "act_qtype": "float8_e4m3fn"}]}}, "compilation_sizes": [96, 160, 192, 224, 288, 320]}'
tunable:
  tp: 2
  dp: 1
  kv_cache_dtype: fp8
  max_model_len: 9216
  max_num_batched_tokens: 4096
  max_num_seqs: 320
  gpu_memory_utilization: 0.98
  async_scheduling: true
  prefix_caching: false
  args:
  - --host=0.0.0.0
  - --seed=42
  - --download-dir=/data
runnable_as_written: 'yes'
verification_state: source-checked
recommended_for:
- default
basis: source-designated
basis_detail: 'tpu-recipes README: the manifest ''is for 1k/8k and 8k/1k workloads''.'
source:
  kind: published-recipe
  repo: AI-Hypercomputer/tpu-recipes
  sha: 09a37a1
  config: inference/ironwood/vLLM/Qwen3-32B/qwen3_32b-server.yaml
  results: inference/ironwood/vLLM/Qwen3-32B/README.md
  measured_at_commit: not stated; numbers and image published in 16c37d7
  measured_date: not stated; published 2026-09-29
measurement_caveats:
- Throughput is published per chip only; no TTFT or TPOT values.
- Measured through the Kubernetes Service (`--host=vllm-service`), not the Inference Gateway.
- Single run or replicates is not stated.
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e LAYOUT_Q_PROJ_AS_NDH=1 \
  -e USE_BATCHED_RPA_KERNEL=1 \
  -e HF_HOME=/data \
  vllm/vllm-tpu:nightly-20260914-2ea06d0-51da0ca \
  vllm serve Qwen/Qwen3-32B \
    --tensor-parallel-size=2 \
    --data-parallel-size=1 \
    --kv-cache-dtype=fp8 \
    --max-model-len=9216 \
    --max-num-batched-tokens=4096 \
    --max-num-seqs=320 \
    --gpu-memory-utilization=0.98 \
    --async-scheduling \
    --no-enable-prefix-caching \
    --block-size=256 \
    '--additional-config={"quantization": {"qwix": {"rules": [{"module_path": ".*", "weight_qtype": "float8_e4m3fn", "act_qtype": "float8_e4m3fn"}]}}, "compilation_sizes": [96, 160, 192, 224, 288, 320]}' \
    --host=0.0.0.0 \
    --seed=42 \
    --download-dir=/data \
    --port 8000
```

- The source is a GKE Deployment (`google.com/tpu: '1'`, node selector `tpu7x` / `1x1x1`) that runs
  `python3 -m vllm.entrypoints.openai.api_server --model=Qwen/Qwen3-32B ...`; Run-it is the same
  flags as a `docker run ... vllm serve` on a single-chip TPU7x host.
- `/data` is a 100Gi PersistentVolumeClaim in the source; in Run-it it is a path inside the container.
- The checkpoint is BF16; FP8 weights and activations come from qwix at load time (`--additional-config`).
- `HUGGING_FACE_HUB_TOKEN` (from a Kubernetes secret) is left out: the model is not gated.
- The README says this manifest is for the 1k/8k and 8k/1k workloads; 1k/1k uses the next config.

```yaml
workload: {tool: "InferenceX utils/bench_serving/benchmark_serving.py @89ce6098", backend: vllm, dataset: random, isl: 1024, osl: 8192, range_ratio: 0.8, num_prompts: 320, concurrency: [320], request_rate: inf, ignore_eos: true}
```

| ISL/OSL | Concurrency | Output tok/s (1 chip) | Per chip |
| :--- | ---: | ---: | ---: |
| 1k/8k | 320 | 4,929.07 | 4,929.07 |

Published recipe, tpu-recipes@09a37a1 (numbers from 16c37d7, 2026-09-29); measured date and run count not stated.

```yaml
workload: {tool: "InferenceX utils/bench_serving/benchmark_serving.py @89ce6098", backend: vllm, dataset: random, isl: 8192, osl: 1024, range_ratio: 0.8, num_prompts: 320, concurrency: [320], request_rate: inf, ignore_eos: true}
```

| ISL/OSL | Concurrency | Output tok/s (1 chip) | Per chip |
| :--- | ---: | ---: | ---: |
| 8k/1k | 320 | 1,509.15 | 1,509.15 |

Published recipe, tpu-recipes@09a37a1 (numbers from 16c37d7, 2026-09-29); measured date and run count not stated.

### v7x 1x1x1 (1 chip, 2 devices, 1 host): tpu-inference, TP2, FP8 (qwix), 1k/1k variant

```yaml
id: q3-32b-tpu7x1-tpuinf-tp2-fp8-len2048
slice: {chip_gen: tpu7x, topology: 1x1x1, chips: 1, devices: 2, hosts: 1}
backend: tpu-inference
scope: {kind: golden_config, model_family: qwen, model_ids: [Qwen/Qwen3-32B], tpu_gen: [tpu7x], engine: [tpu-inference]}
completeness: full
image: vllm/vllm-tpu:nightly-20260914-2ea06d0-51da0ca
required:
  env:
    USE_BATCHED_RPA_KERNEL: '1'
    HF_HOME: /data
  args:
  - --block-size=256
  - '--additional-config={"quantization": {"qwix": {"rules": [{"module_path": ".*", "weight_qtype": "float8_e4m3fn",
    "act_qtype": "float8_e4m3fn"}]}}, "compilation_sizes": [320]}'
tunable:
  tp: 2
  dp: 1
  kv_cache_dtype: fp8
  max_model_len: 2048
  max_num_batched_tokens: 4096
  max_num_seqs: 320
  gpu_memory_utilization: 0.98
  async_scheduling: true
  prefix_caching: false
  args:
  - --host=0.0.0.0
  - --seed=42
  - --download-dir=/data
runnable_as_written: 'yes'
verification_state: source-checked
recommended_for: []
source:
  kind: published-recipe
  repo: AI-Hypercomputer/tpu-recipes
  sha: 09a37a1
  config: inference/ironwood/vLLM/Qwen3-32B/qwen3_32b-server.yaml, with the edits in README.md:173-177
  results: inference/ironwood/vLLM/Qwen3-32B/README.md
  measured_at_commit: not stated; numbers and image published in 16c37d7
  measured_date: not stated; published 2026-09-29
measurement_caveats:
- Throughput is published per chip only; no TTFT or TPOT values.
- Measured through the Kubernetes Service (`--host=vllm-service`), not the Inference Gateway.
- Single run or replicates is not stated.
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e USE_BATCHED_RPA_KERNEL=1 \
  -e HF_HOME=/data \
  vllm/vllm-tpu:nightly-20260914-2ea06d0-51da0ca \
  vllm serve Qwen/Qwen3-32B \
    --tensor-parallel-size=2 \
    --data-parallel-size=1 \
    --kv-cache-dtype=fp8 \
    --max-model-len=2048 \
    --max-num-batched-tokens=4096 \
    --max-num-seqs=320 \
    --gpu-memory-utilization=0.98 \
    --async-scheduling \
    --no-enable-prefix-caching \
    --block-size=256 \
    '--additional-config={"quantization": {"qwix": {"rules": [{"module_path": ".*", "weight_qtype": "float8_e4m3fn", "act_qtype": "float8_e4m3fn"}]}}, "compilation_sizes": [320]}' \
    --host=0.0.0.0 \
    --seed=42 \
    --download-dir=/data \
    --port 8000
```

- The source gives this variant as edits to the manifest, not as its own file (README.md:173-177):
  `--max-model-len` 2048, `compilation_sizes` `[320]`, and no `LAYOUT_Q_PROJ_AS_NDH`. All other
  settings are the manifest's.
- Same deployment notes as the config above (GKE Deployment, `/data` PVC, token left out).

```yaml
workload: {tool: "InferenceX utils/bench_serving/benchmark_serving.py @89ce6098", backend: vllm, dataset: random, isl: 1024, osl: 1024, range_ratio: 0.8, num_prompts: 320, concurrency: [320], request_rate: inf, ignore_eos: true}
```

| ISL/OSL | Concurrency | Output tok/s (1 chip) | Per chip |
| :--- | ---: | ---: | ---: |
| 1k/1k | 320 | 7,709.61 | 7,709.61 |

Published recipe, tpu-recipes@09a37a1 (numbers from 16c37d7, 2026-09-29); measured date and run count not stated.

### v6e 2x2 (4 chips, 4 devices, 1 host): tpu-inference, TP4, BF16

```yaml
id: q3-32b-v6e4-tpuinf-tp4-bf16
slice: {chip_gen: v6e, topology: 2x2, chips: 4, devices: 4, hosts: 1}
backend: tpu-inference
scope: {kind: golden_config, model_family: qwen, model_ids: [Qwen/Qwen3-32B], tpu_gen: [v6e], engine: [tpu-inference]}
completeness: partial
image: vllm/vllm-tpu:latest
missing:
- pinned_image
- results
required:
  env:
    HF_HOME: /dev/shm
tunable:
  tp: 4
  max_model_len: 4096
  max_num_batched_tokens: 2048
  max_num_seqs: 256
  gpu_memory_utilization: 0.98
  args:
  - --seed=42
  - --disable-log-requests
runnable_as_written: partial
reason: The image is the floating `latest` tag, so the build is not pinned. The same repo removed `--disable-log-requests`
  from its Ironwood Qwen3-32B recipe as a deprecated vLLM option (fdfcb7b, 2026-03-31), so a current `latest`
  image may reject it.
verification_state: source-checked
source:
  kind: published-recipe
  repo: AI-Hypercomputer/tpu-recipes
  sha: 09a37a1
  config: inference/trillium/vLLM/Qwen3/README.md
  measured_at_commit: none; the README shows only xxxxxxx placeholders
  measured_date: none
measurement_caveats:
- No numbers. The README's benchmark output is all placeholders, so there is no performance table.
```

- The README also sets `HF_TOKEN`; the model is not gated, so it is left out.
- The README's own benchmark is `vllm bench serve`, random dataset, ISL 1800, OSL 128, 1000
  prompts, `--seed 100`, no concurrency cap. It publishes no results, so no workload block is given.
- The README covers Qwen3-4B on 1 chip too; this config is the 32B one ("at least 4 chips").

### v6e 2x2 (4 chips, 4 devices, 1 host): sglang-jax, TP4, BF16

```yaml
id: q3-32b-v6e4-sgljax-tp4-bf16
slice: {chip_gen: v6e, topology: 2x2, chips: 4, devices: 4, hosts: 1}
backend: sglang-jax
scope: {kind: golden_config, model_family: qwen, model_ids: [Qwen/Qwen3-32B], tpu_gen: [v6e], engine: [sglang-jax]}
completeness: partial
missing:
- image
- run_it_renderer
required:
  env:
    JAX_COMPILATION_CACHE_DIR: /tmp/jit_cache
tunable:
  tp: 4
  args:
  - --model-path=Qwen/Qwen3-32B
  - --trust-remote-code
  - --tp-size=4
  - --device=tpu
  - --dtype=bfloat16
  - --mem-fraction-static=0.8
  - --chunked-prefill-size=2048
  - --page-size=128
  - --max-running-requests=256
  - --download-dir=/tmp
  - --skip-server-warmup
  - --host=0.0.0.0
  - --port=30000
runnable_as_written: partial
reason: 'No image tag: the cookbook names the build "sglang-jax 0.1.0" and its Docker page uses `lmsysorg/sglang-jax:<TAG>`
  without a tag. There is no Run-it renderer for sglang-jax.'
verification_state: source-checked
source:
  kind: published-recipe
  repo: sgl-project/sglang-jax
  sha: b3e3e16
  config: docs/cookbook/autoregressive/Qwen/Qwen3.md (section 2.3)
  results: docs/cookbook/autoregressive/Qwen/Qwen3.md (section 4.2)
  measured_at_commit: sglang-jax 0.1.0 (no commit given)
  measured_date: sweep "Sept-2025"; build-verification cell not dated
measurement_caveats:
- The sweep table is "selected representative cells" of a larger matrix that is not in the repo.
- The methodology says TTFT is measured at output_len=1 and ITL and throughput at output_len=1024, but
  the table lists all three under ISL/OSL x/1024.
- num_prompts is 3 x concurrency, so each cell is a short run (192 prompts at c64).
- The c16 cell is a separate build-verification run (100 prompts) on the same 0.1.0 build.
```

- The launch command is shared with Qwen3-8B; only `MODEL_NAME` changes (Qwen3.md:50-53).
- The cookbook calls `JAX_COMPILATION_CACHE_DIR` mandatory: without it the first request blocks
  about 4 minutes while kernels compile (Qwen3.md:83).
- For reasoning output, the cookbook adds `--reasoning-parser qwen3`; for tool calls,
  `--tool-call-parser qwen25`. Neither is in the measured launch command.
- sglang-jax "v6e-4" = 4 chips. There is no Qwen3-32B v7x row in the cookbook at b3e3e16; its
  v7x-4 row is Qwen3-8B only.

```yaml
workload: {tool: sgl_jax.bench_serving, backend: sgl-jax, dataset: random, isl: [1024, 4096, 8192], osl: 1024, range_ratio: 1, num_prompts: "3 x concurrency", concurrency: [64, 256], warmup_requests: 0}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | TTFT (ms) | ITL (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1k/1k | 64 | 1,977.45 | 494.36 | 2,864.06 | 29.48 |
| 1k/1k | 256 | 2,122.98 | 530.75 | 11,500.61 | 34.27 |
| 4k/1k | 64 | 785.30 | 196.33 | 12,329.34 | 35.32 |
| 8k/1k | 64 | 435.25 | 108.81 | 28,849.51 | 33.43 |

Published recipe, sglang-jax@b3e3e16; measured on sglang-jax 0.1.0, Sept 2025; run count per cell not stated.

```yaml
workload: {tool: sgl_jax.bench_serving, dataset: random, isl: 1024, osl: 1024, num_prompts: 100, concurrency: [16]}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | Mean TTFT (ms) | Mean TPOT (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1k/1k | 16 | 833.80 | 208.45 | 104.53 | 16.89 |

Published recipe, sglang-jax@b3e3e16; build verification on sglang-jax 0.1.0, date not stated; single cell, one run.

## Which config for which use case

<!-- kb-scope kind=measured_result model_family=qwen model_ids=Qwen/Qwen3-32B tpu_gen=tpu7x -->

No ranking is allowed: the two v7x configs share no workload cell, and the other configs differ
in source, backend or slice.

<!-- kb-scope-generic
No ranking is allowed: the configs differ in source, backend or slice.
-->

<!-- /kb-scope -->

## Metrics

- Output tok/s: output token throughput for the whole slice, as printed by the benchmark client
  ("Output token throughput (tok/s)"). tpu-recipes publishes it per chip; with 1 chip the slice
  total is the same number.
- Per chip: slice total / chips.
- TTFT (ms), ITL (ms) (sglang-jax sweep): the cookbook's columns, not stated as mean or median.
- Mean TTFT (ms), Mean TPOT (ms) (sglang-jax build verification): `sgl_jax.bench_serving` output.
- ISL/OSL: random-dataset input/output lengths; 1k = 1024, 4k = 4096, 8k = 8192. With
  range_ratio 0.8, lengths are drawn from 80-100% of the nominal value; 1 means fixed length.

## Sources

- AI-Hypercomputer/tpu-recipes@09a37a1 (2026-11-23), retrieved 2026-11-24:
  - `inference/ironwood/vLLM/Qwen3-32B/qwen3_32b-server.yaml` (node selector :38-40, image :43, args :45-61, env :62-73, TPU limit :76-80).
  - `inference/ironwood/vLLM/Qwen3-32B/README.md` (node pool :129-142, 1k/1k edits :173-177, benchmark pods :367-497, results :531-535).
  - Commit 16c37d7 (2026-09-29): current image, `max-num-seqs` 320, `compilation_sizes` and numbers. Commit fdfcb7b (2026-03-31): removed `--disable-log-requests`.
  - `inference/trillium/vLLM/Qwen3/README.md` (slice :15-33, image :72, env :91-92, serve :100-111, benchmark :171-212).
- sgl-project/sglang-jax@b3e3e16 (2026-10-20; shallow clone, file history not available), retrieved 2026-11-24:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.md` (hardware :32-36, launch :52-68, tips :73-84, sweep :406-478, build verification :480-490).
  - `docs/cookbook/autoregressive/index.md:71` (coverage: v6e-4; 8B only on v7x-4).
  - `docs/deployment/single-host-docker.md` (image `lmsysorg/sglang-jax:<TAG>`, no tag).
- Hugging Face `Qwen/Qwen3-32B` at 9216db5781bf21249d130ec9da846c4624c16137 (`config.json`, `README.md`), retrieved 2026-11-24 via https://huggingface.co/api/models/Qwen/Qwen3-32B.

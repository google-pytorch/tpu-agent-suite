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
entry: golden-config-llama-3-3-70b
keyword: golden-config-llama-3-3-70b
url: "not applicable -- see Sources"
authority: first-party-verified
retrieved: 2026-11-24
source_updated: 2026-10-20
generator: authored
model:
  hf_id: meta-llama/Llama-3.3-70B-Instruct
  hf_revision: 6f6073b423013f6a7d4d9f39144961bfbfbc386b
  family: llama
  license: llama3.3
  gated: true
  aliases:
  - Llama-3.3-70B-Instruct
  - llama-3.3-70b
  - llama3.3-70b
  version: '3.3'
  size: 70B
architecture:
  kind: dense
  layers: 80
  hidden: 8192
  attention: {type: gqa, q_heads: 64, kv_heads: 8, head_dim: 128}
  special: []
  params: {total: 70B}
  context: 131072
---

# Golden configs: Llama-3.3-70B-Instruct

<!-- kb-scope kind=recipe model_ids=meta-llama/Llama-3.3-70B-Instruct tpu_gen=tpu7x engine=sglang-jax -->

Published serving configs for `meta-llama/Llama-3.3-70B-Instruct` (BF16) on TPU:
tpu-inference on v6e (8 chips) from tpu-recipes, and sglang-jax on v6e (16 chips, 4 hosts)
and v7x (4 chips) from the sglang-jax cookbook.

<!-- kb-scope-generic
Published serving configs for `meta-llama/Llama-3.3-70B-Instruct` (BF16) on TPU:
tpu-inference on v6e (8 chips) from tpu-recipes, and sglang-jax on v6e (16 chips, 4 hosts)
from the sglang-jax cookbook.
-->

<!-- /kb-scope -->

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `LlamaForCausalLM`, dense |
| Layers / hidden / FFN | 80 / 8192 / 28672 |
| Attention | GQA, 64 query heads, 8 KV heads, head_dim 128 (no sliding window) |
| Parameters | 70B (model card); 70,553,706,496 BF16 parameters in the safetensors (HF API) |
| Context | `max_position_embeddings` 131072, RoPE `llama3` scaling (factor 8, original 8192); the card says 128k |
| dtype | bfloat16, untied embeddings, vocab 128256 |

- Card: https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct (gated: accept the Llama 3.3
  Community License first).
- Config at revision: https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct/blob/6f6073b423013f6a7d4d9f39144961bfbfbc386b/config.json
  (needs an accepted license). The same file, git blob `adf1f490f126443b5f6297e7182d8aa7b2975858`,
  is public at https://huggingface.co/huihui-ai/Llama-3.3-70B-Instruct-abliterated/blob/fa13334669544bab573e0e5313cad629a9c02e2c/config.json;
  the architecture above was read from that copy after checking the blob hash.
- No paper for Llama 3.3 is linked from the card.

## Prerequisites

- tpu-recipes config: a v6e-8 TPU VM, topology 2x4, runtime `v2-alpha-tpuv6e`
  (`index.py get tpu-vm-guide`, `index.py get hw-tpu-v6e`,
  `index.py get cloud-tpu-queued-resources`). The recipe itself: `index.py get tpu-recipes-trillium-llama3`.
- sglang-jax v6e config: a v6e-16 slice, topology 4x4, 4 hosts, run as a GKE Indexed Job
  (`index.py get tpus-in-gke`, `index.py get gke-tpu-concepts`).
- sglang-jax v7x config: one TPU7x host, topology 2x2x1 (`index.py get hw-tpu-7x`). <!-- kb-scope kind=recipe model_ids=meta-llama/Llama-3.3-70B-Instruct tpu_gen=tpu7x engine=sglang-jax -->
- Docker on the host. Backends: `index.py get tpu-inference`, `index.py get sglang-tpu`.
- An HF token whose account has accepted the Llama 3.3 license (the model is gated). Export it on the host (`export HF_TOKEN=...`); the Run-it command passes it into the container with `-e HF_TOKEN`.

## Configs

### v6e 2x4 (8 chips, 8 devices, 1 host): tpu-inference, TP8, BF16, decode-heavy / balanced

```yaml
id: l33-70b-v6e8-tpuinf-tp8-bf16-mbt512
slice: {chip_gen: v6e, topology: 2x4, chips: 8, devices: 8, hosts: 1}
backend: tpu-inference
scope: {kind: golden_config, model_family: llama, model_ids: [meta-llama/Llama-3.3-70B-Instruct], tpu_gen: [v6e], engine: [tpu-inference]}
completeness: full
image: vllm/vllm-tpu:nightly-20251129-28607fc-39e63de
required:
  env:
    HF_HOME: /dev/shm
tunable:
  tp: 8
  max_model_len: 2048
  max_num_batched_tokens: 512
  max_num_seqs: 256
  gpu_memory_utilization: 0.98
  async_scheduling: true
  prefix_caching: false
  args:
  - --seed=42
  - --disable-log-requests
runnable_as_written: 'yes'
verification_state: source-checked
recommended_for:
- default
basis: source-designated
basis_detail: 'tpu-recipes README: the serve command''s settings, labelled ''Decode Heavy/ Balanced''
  (1000/1000); ''Prefill Heavy'' (1800/128) uses max-num-batched-tokens 2048, the next config.'
source:
  kind: published-recipe
  repo: AI-Hypercomputer/tpu-recipes
  sha: 09a37a1
  config: inference/trillium/vLLM/Llama3.x/README.md; image and --disable-log-requests as measured in
    b005d564 (inference/trillium/vLLM/Llama3.3/README.md)
  results: inference/trillium/vLLM/Llama3.x/README.md
  measured_at_commit: not stated; numbers published in b005d564 with image vllm/vllm-tpu:nightly-20251129-28607fc-39e63de
  measured_date: not stated; published 2025-12-03
measurement_caveats:
- The README now says v0.12.0 (f2ae25f, 2025-12-10) and dropped --disable-log-requests as deprecated (b709d73);
  neither change was re-measured.
- Measured date and single run or replicates are not stated.
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e HF_TOKEN \
  -e HF_HOME=/dev/shm \
  vllm/vllm-tpu:nightly-20251129-28607fc-39e63de \
  vllm serve meta-llama/Llama-3.3-70B-Instruct \
    --tensor-parallel-size=8 \
    --max-model-len=2048 \
    --max-num-batched-tokens=512 \
    --max-num-seqs=256 \
    --gpu-memory-utilization=0.98 \
    --async-scheduling \
    --no-enable-prefix-caching \
    --seed=42 \
    --disable-log-requests \
    --port 8000
```

- The image and args are the ones the numbers were measured with (b005d564). Image check, Docker Hub,
  2026-11-24: `nightly-20251129-28607fc-39e63de` is public (pushed 2025-11-29); so is the README's
  current `v0.12.0` (pushed 2025-12-06). A current vLLM may reject `--disable-log-requests`.
- The README runs the container with `--entrypoint /bin/bash` and starts `vllm serve` inside it;
  Run-it is the same flags in one command.
- The README's table maps this setting (`--max-num-batched-tokens 512`, `--max-num-seqs 256`, TP 8)
  to "Decode Heavy/ Balanced", ISL/OSL 1000/1000.

```yaml
workload: {tool: vllm bench serve, backend: vllm, dataset: random, isl: 1000, osl: 1000, num_prompts: 3000, concurrency: [64, 128], ignore_eos: true, seed: 100}
```

| ISL/OSL | Concurrency | Output tok/s (8 chips) | Per chip | Median TTFT (ms) | P99 TTFT (ms) | Median TPOT (ms) | P99 TPOT (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000/1000 | 64 | 2,494.80 | 311.85 | 198.81 | 2,501.65 | 25.40 | 25.43 |
| 1000/1000 | 128 | 3,544.46 | 443.06 | 229.09 | 8,250.26 | 35.43 | 35.49 |

Published recipe, tpu-recipes@09a37a1 (numbers from b005d564, 2025-12-03, image nightly-20251129-28607fc-39e63de); 3000 of 3000 requests succeeded in both cells; run count not stated.

### v6e 2x4 (8 chips, 8 devices, 1 host): tpu-inference, TP8, BF16, prefill-heavy variant

```yaml
id: l33-70b-v6e8-tpuinf-tp8-bf16-mbt2048
slice: {chip_gen: v6e, topology: 2x4, chips: 8, devices: 8, hosts: 1}
backend: tpu-inference
scope: {kind: golden_config, model_family: llama, model_ids: [meta-llama/Llama-3.3-70B-Instruct], tpu_gen: [v6e], engine: [tpu-inference]}
completeness: full
image: vllm/vllm-tpu:v0.12.0
required:
  env:
    HF_HOME: /dev/shm
tunable:
  tp: 8
  max_model_len: 2048
  max_num_batched_tokens: 2048
  max_num_seqs: 256
  gpu_memory_utilization: 0.98
  async_scheduling: true
  prefix_caching: false
  args:
  - --seed=42
runnable_as_written: 'yes'
verification_state: source-checked
recommended_for: []
source:
  kind: published-recipe
  repo: AI-Hypercomputer/tpu-recipes
  sha: 09a37a1
  config: inference/trillium/vLLM/Llama3.x/README.md (serve command, with the "Prefill Heavy" table row)
  measured_at_commit: none; no numbers published for this setting
  measured_date: none
measurement_caveats:
- No numbers. The source states only ISL/OSL 1800/128 for this setting, so there is no workload block
  or performance table.
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e HF_TOKEN \
  -e HF_HOME=/dev/shm \
  vllm/vllm-tpu:v0.12.0 \
  vllm serve meta-llama/Llama-3.3-70B-Instruct \
    --tensor-parallel-size=8 \
    --max-model-len=2048 \
    --max-num-batched-tokens=2048 \
    --max-num-seqs=256 \
    --gpu-memory-utilization=0.98 \
    --async-scheduling \
    --no-enable-prefix-caching \
    --seed=42 \
    --port 8000
```

- The source gives this setting as a table row ("Prefill Heavy": `max-num-batched-tokens` 2048,
  `max-num-seqs` 256, TP 8) next to the serve command; all other flags are the command's.
- 1800 + 128 tokens fit `--max-model-len 2048`.

### v6e 4x4 (16 chips, 16 devices, 4 hosts): sglang-jax, TP16, BF16

```yaml
id: l33-70b-v6e16-sgljax-tp16-bf16
slice: {chip_gen: v6e, topology: 4x4, chips: 16, devices: 16, hosts: 4}
backend: sglang-jax
scope: {kind: golden_config, model_family: llama, model_ids: [meta-llama/Llama-3.3-70B-Instruct], tpu_gen: [v6e], engine: [sglang-jax]}
completeness: partial
missing:
- image
- workload_tool_and_dataset
- run_it_renderer
required:
  env:
    JAX_COMPILATION_CACHE_DIR: /tmp/jit_cache
tunable:
  tp: 16
  args:
  - --model-path=meta-llama/Llama-3.3-70B-Instruct
  - --trust-remote-code
  - --tp-size=16
  - --device=tpu
  - --dtype=bfloat16
  - --mem-fraction-static=0.85
  - --chunked-prefill-size=2048
  - --page-size=128
  - --max-running-requests=256
  - --skip-server-warmup
runnable_as_written: partial
reason: 'No image: the measured build is "sglang-jax 0.1.0", but the GKE Indexed Job launcher the recipe
  points to uses a base JAX image (`us-docker.pkg.dev/cloud-tpu-images/jax-ai-image/tpu:jax0.8.1-rev1`)
  and pip-installs sglang-jax from git HEAD. There is no Run-it renderer for sglang-jax.'
verification_state: source-checked
source:
  kind: published-recipe
  repo: sgl-project/sglang-jax
  sha: b3e3e16
  config: docs/cookbook/autoregressive/Llama/Llama3.3-70B.md (section 2.3)
  results: docs/cookbook/autoregressive/Llama/Llama3.3-70B.md (section 4.2, historical v6e-16 baseline)
  measured_at_commit: sglang-jax 0.1.0 (no commit given)
  measured_date: not stated
measurement_caveats:
- The cookbook calls this a "historical" baseline; it gives one cell, 100 prompts, and no benchmark tool,
  dataset, range ratio or latency numbers.
- The cookbook's coverage table (docs/cookbook/index.md:61) lists this recipe under v6e-32 (4x8, 8 nodes);
  the recipe page says v6e-16 (4x4, 4 nodes) is the measured slice. This config follows the recipe page.
```

- The args are the recipe's `<LAUNCH_FLAGS>`. The launcher template adds `--model-path`,
  `--trust-remote-code`, `--host 0.0.0.0 --port <HTTP_PORT>`, `--nnodes 4`, `--node-rank`,
  `--dist-init-addr`, and the `TPU_PROCESS_ADDRESSES`, `TPU_WORKER_HOSTNAMES`,
  `TPU_PROCESS_PORT=8471` and `TPU_WORKER_ID` env vars per pod.
- The recipe sets `parallelism: 4`, `completions: 4`, accelerator `tpu-v6e-slice`, topology 4x4.
- `JAX_COMPILATION_CACHE_DIR` is called mandatory: without it the first request blocks about
  4 minutes per node.
- If a multi-host launch failed, run `rm -f /tmp/libtpu_lockfile` on every rank before relaunching.
- The same build scored GSM8K 0.950 (200 samples); accuracy is out of scope for this page.

```yaml
workload: {tool: not stated, dataset: not stated, isl: 1024, osl: 1024, num_prompts: 100, concurrency: [16]}
```

| ISL/OSL | Concurrency | Output tok/s (16 chips) | Per chip |
| :--- | ---: | ---: | ---: |
| 1k/1k | 16 | 882.17 | 55.14 |

Published recipe, sglang-jax@b3e3e16; sglang-jax 0.1.0, date not stated; one cell (peak output 1,040.00 tok/s), run count not stated.

### v7x 2x2x1 (4 chips, 8 devices, 1 host): sglang-jax, TP8, BF16

```yaml
id: l33-70b-tpu7x4-sgljax-tp8-bf16
slice: {chip_gen: tpu7x, topology: 2x2x1, chips: 4, devices: 8, hosts: 1}
backend: sglang-jax
scope: {kind: golden_config, model_family: llama, model_ids: [meta-llama/Llama-3.3-70B-Instruct], tpu_gen: [tpu7x], engine: [sglang-jax]}
completeness: partial
missing:
- image
- run_it_renderer
required:
  env:
    JAX_COMPILATION_CACHE_DIR: /tmp/jit_cache
tunable:
  tp: 8
  max_model_len: 32768
  args:
  - --model-path=/models/Llama-3.3-70B-Instruct
  - --trust-remote-code
  - --tp-size=8
  - --dtype=bfloat16
  - --context-length=32768
  - --chunked-prefill-size=2048
  - --page-size=128
  - --max-running-requests=256
  - --dp-schedule-policy=round_robin
  - --skip-server-warmup
  - --host=0.0.0.0
  - --port=30000
runnable_as_written: partial
reason: 'No image: the measured build is a source checkout of origin/main at 2d97c787f712f715784216f7c414a4f477ea8218,
  and the cookbook pins no `lmsysorg/sglang-jax` tag. `--model-path` is a local directory, so the weights
  must be downloaded there first. There is no Run-it renderer for sglang-jax.'
verification_state: source-checked
source:
  kind: published-recipe
  repo: sgl-project/sglang-jax
  sha: b3e3e16
  config: docs/cookbook/autoregressive/Llama/Llama3.3-70B.md (section 4.2, serving flags)
  results: docs/cookbook/autoregressive/Llama/Llama3.3-70B.md (section 4.2, test results)
  measured_at_commit: 2d97c787f712f715784216f7c414a4f477ea8218
  measured_date: not stated
measurement_caveats:
- One row, 384 prompts at c128, no warmup requests; run count not stated.
- The cookbook says "DP scheduling uses round_robin", but the command sets no `--dp-size`, so the data-parallel
  size is not stated.
```

- `max_model_len` here is sglang-jax's `--context-length`; it is also listed in `args` as the source writes it.
- Unlike the v6e command, this one has no `--device tpu` and no `--mem-fraction-static`.
- sglang-jax "v7x-4" = 4 chips, 8 JAX devices, so TP 8 spans one host.

```yaml
workload: {tool: sgl_jax.bench_serving, backend: sgl-jax, dataset: random, isl: 1024, osl: 1024, range_ratio: 1, num_prompts: 384, concurrency: [128], warmup_requests: 0, seed: 42}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | Mean TTFT (ms) | Mean TPOT (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1k/1k | 128 | 3,609.65 | 902.41 | 4,796.46 | 30.78 |

Published recipe, sglang-jax@b3e3e16; measured at 2d97c787, date not stated; 384 of 384 requests OK, 108.93 s, peak output 4,992.00 tok/s; one row.

## Which config for which use case

No ranking is allowed: the configs with numbers differ in source, backend or slice, and no two
share a source, commit and slice.

## Metrics

- Output tok/s: output token throughput for the whole slice, as printed by the benchmark client
  ("Output token throughput (tok/s)" from `vllm bench serve`; "Output tok/s" in the sglang-jax
  cookbook table from `sgl_jax.bench_serving`).
- Per chip: slice total / chips.
- Median / P99 TTFT and TPOT (ms) (tpu-recipes): `vllm bench serve` output; TPOT excludes the first token.
- Mean TTFT and Mean TPOT (ms) (sglang-jax v7x): the cookbook's columns from `sgl_jax.bench_serving`. <!-- kb-scope kind=recipe model_ids=meta-llama/Llama-3.3-70B-Instruct tpu_gen=tpu7x engine=sglang-jax -->
- ISL/OSL: random-dataset input/output lengths; 1k = 1024. range_ratio 1 means fixed length;
  tpu-recipes does not set a range ratio.

## Sources

- AI-Hypercomputer/tpu-recipes@09a37a1 (2026-11-23), retrieved 2026-11-24:
  - `inference/trillium/vLLM/Llama3.x/README.md` (slice :41-45 and :58-63, image :83, docker run :95-98,
    env :111-112, serve :123-134, settings table :137-145, benchmark :209-225, c64 results :230-257,
    c128 results :260-287).
  - Commit b005d564 (2025-12-03): first recipe with these numbers, image `nightly-20251129-28607fc-39e63de`.
    Commit f2ae25f (2025-12-10): image changed to `v0.12.0`. Commit b709d73 (2026-04-08): removed
    `--disable-log-requests`.
- Docker Hub tag API, retrieved 2026-11-24: `https://hub.docker.com/v2/repositories/vllm/vllm-tpu/tags/v0.12.0`
  and `.../tags/nightly-20251129-28607fc-39e63de` (both `tag_status: active`).

<!-- kb-scope kind=recipe model_ids=meta-llama/Llama-3.3-70B-Instruct tpu_gen=tpu7x engine=sglang-jax -->

- sgl-project/sglang-jax@b3e3e16 (2026-10-20; shallow clone, file history not available), retrieved 2026-11-24:
  - `docs/cookbook/autoregressive/Llama/Llama3.3-70B.md` (status :7, hardware :31-34, v6e launch :48-61,
    tips :67-82, v7x environment :155-160, v7x flags :164-177, benchmark :181-192, results :196-198,
    v6e baseline :200).
  - `docs/cookbook/index.md:61` (lists the recipe under v6e-32); `docs/cookbook/autoregressive/index.md:58`
    (v6e-16 / v7x-4).
  - `docs/deployment/gke-indexed-job.md` (launcher image, added flags and env, :66-104).
  - `docs/get_started/install.md:40-45` (image `lmsysorg/sglang-jax:<TAG>`, no tag).

<!-- kb-scope-generic
- sgl-project/sglang-jax@b3e3e16 (2026-10-20; shallow clone, file history not available), retrieved 2026-11-24:
  - `docs/cookbook/autoregressive/Llama/Llama3.3-70B.md` (status :7, hardware :31-34, v6e launch :48-61,
    tips :67-82, v6e baseline :200).
  - `docs/cookbook/index.md:61` (lists the recipe under v6e-32); `docs/cookbook/autoregressive/index.md:58`.
  - `docs/deployment/gke-indexed-job.md` (launcher image, added flags and env, :66-104).
  - `docs/get_started/install.md:40-45` (image `lmsysorg/sglang-jax:<TAG>`, no tag).
-->

<!-- /kb-scope -->

<!-- kb-scope kind=recipe model_ids=meta-llama/Llama-3.3-70B-Instruct tpu_gen=tpu7x engine=vllm-torchtpu -->

- vllm-project/vllm-torchtpu@ec99d51 (2026-11-24), retrieved 2026-11-24, not used as configs here:
  - `scripts/vllm/benchmarking/configs/llama-3.3-70b-eagle3.sh`: an EAGLE3 speculative-decoding
    `spec_bench` config on v7x-8 (4 chips), TP 8, draft `nvidia/Llama-3.3-70B-Instruct-Eagle3`,
    K 0-4, batch size 1. There is no baseline for it under `baselines/perf/`, so it has no numbers.
  - `docs/deployment/v6e_recipes.md:63-74`: a doc-only v6e-8 TP 8 command with no numbers.

<!-- kb-scope-generic
- vllm-project/vllm-torchtpu@ec99d51 (2026-11-24), retrieved 2026-11-24, not used as configs here:
  - `docs/deployment/v6e_recipes.md:63-74`: a doc-only v6e-8 TP 8 command with no numbers.
-->

<!-- /kb-scope -->

- Hugging Face `meta-llama/Llama-3.3-70B-Instruct` at 6f6073b423013f6a7d4d9f39144961bfbfbc386b
  (`README.md`; `config.json` via the byte-identical public copy above), retrieved 2026-11-24 via
  https://huggingface.co/api/models/meta-llama/Llama-3.3-70B-Instruct and `.../tree/<revision>`.

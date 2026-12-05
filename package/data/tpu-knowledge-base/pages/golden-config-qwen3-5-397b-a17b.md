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
entry: golden-config-qwen3-5-397b-a17b
keyword: golden-config-qwen3-5-397b-a17b
url: "not applicable -- see Sources"
authority: first-party-verified
retrieved: 2026-11-24
source_updated: 2026-11-24
generator: authored
model:
  hf_id: Qwen/Qwen3.5-397B-A17B-FP8
  hf_revision: ea5b4f81096f3901c91dea97f81324302495781d
  family: qwen
  license: apache-2.0
  gated: false
  aliases:
  - Qwen/Qwen3.5-397B-A17B
  - Qwen3.5-397B-A17B-FP8
  - Qwen3.5-397B-A17B
  - qwen3.5-397b
  - qwen3.5-397b-fp8
  - qwen3-5-397b
  version: '3.5'
  size: 397B-A17B
architecture:
  kind: moe
  layers: 60
  hidden: 4096
  attention: {type: gqa, q_heads: 32, kv_heads: 2, head_dim: 256}
  layer_mix: {linear_attention: 45, full_attention: 15}   # every 4th layer is full attention
  linear_attention: {type: gated_deltanet, qk_heads: 16, v_heads: 64, head_dim: 128, conv_kernel: 4}
  moe: {experts: 512, per_token: 10, shared_expert: true, expert_ffn: 1024}
  special: [linear_attention, attn_output_gate, vision_tower, mtp_1_layer]
  params: {total: 397B, active: 17B}
  context: 262144
  quant: {method: fp8, block: [128, 128], activation: dynamic}
---

# Golden configs: Qwen3.5-397B-A17B-FP8

<!-- kb-scope kind=measured_result model_ids=Qwen/Qwen3.5-397B-A17B-FP8 tpu_gen=tpu7x engine=vllm-torchtpu,tpu-inference knowledge_date=2026-10-12 -->

Serving configs for Qwen3.5-397B-A17B-FP8 (MoE, Gated DeltaNet linear
attention plus gated full attention, vision tower, MTP layer) on one TPU7x
2x2x1 host, from the vllm-torchtpu CI and tpu-recipes, plus InferenceX results as a third-party
reference.

<!-- kb-scope-generic
Serving configs for this model (MoE, Gated DeltaNet linear attention plus
gated full attention, vision tower, MTP layer). This page may hold only some
of its configs, or none.
-->

<!-- /kb-scope -->

## Model

| Property | Value |
| :--- | :--- |
| Kind | MoE decoder with vision encoder, `Qwen3_5MoeForConditionalGeneration` |
| Layers | 60: 45 Gated DeltaNet (linear attention), 15 gated full attention; every 4th layer is full attention (`full_attention_interval: 4`) |
| Hidden size | 4096 |
| Full attention | 32 query heads, 2 KV heads, head dim 256, output gate (`attn_output_gate: true`), partial rotary 0.25 |
| Linear attention | 16 QK heads, 64 V heads, head dim 128, conv kernel 4 |
| MoE | 512 experts, 10 routed per token + 1 shared, expert FFN 1024, shared-expert FFN 1024 |
| MTP | 1 layer (`mtp_num_hidden_layers: 1`) |
| Context | 262,144 (`max_position_embeddings`); the card says extensible to 1,010,000 with YaRN |
| Vocabulary | 248,320 |
| Vision tower | 27 layers, hidden 1152 (`vision_config`) |
| Parameters | 397B total, 17B activated (model card) |
| Weights | FP8, block 128x128, dynamic activation scales; `lm_head`, embeddings, router gates and some linear-attention projections stay unquantized (`modules_to_not_convert`) |

- Card: [Qwen/Qwen3.5-397B-A17B-FP8](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8/blob/ea5b4f81096f3901c91dea97f81324302495781d/README.md).
- Config at the pinned revision: [config.json@ea5b4f8](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8/blob/ea5b4f81096f3901c91dea97f81324302495781d/config.json).
- No paper; the card points to the [Qwen3.5 blog post](https://qwen.ai/blog?id=qwen3.5).
- The tpu-recipes README gives the FP8 weights as ~400 GB.

## Prerequisites

- A TPU7x 2x2x1 slice (4 chips, 8 devices, 1 host). Chip: `index.py get hw-tpu-7x`.
  GKE: `index.py get tpus-in-gke`. TPU VM: `index.py get tpu-vm-guide`.
- Docker on the TPU host. vllm-torchtpu images: `index.py get vllm-torchtpu-docker`. tpu-inference: `index.py get tpu-inference`.
- No HF token: the model is not gated (`gated: false` on the HF API). The tpu-recipes manifests still pass one.
- Disk for ~400 GB of weights. The Run-it blocks mount no storage; mount a host disk for the Hugging Face cache (and at `/data` for the tpu-recipes configs).
- Values with spaces or JSON are shell-quoted in the YAML blocks, so the Run-it blocks paste as-is.
- CI harness and layout limits: `index.py get vllm-torchtpu-benchmarking`, `index.py get vllm-torchtpu-v7x-recipes`, `index.py get vllm-torchtpu-mesh-constraints`. The tpu-recipes Ironwood recipe: `index.py get tpu-recipes-ironwood-qwen3-5`.

## Configs

### TPU7x 2x2x1 (4 chips, 8 devices, 1 host): vllm-torchtpu, TP1 x DP8 + EP (CI baseline)

```yaml
id: q35-397b-tpu7x4-vtt-tp1dp8ep-ci
slice: {chip_gen: tpu7x, topology: 2x2x1, chips: 4, devices: 8, hosts: 1}
backend: vllm-torchtpu
scope: {kind: golden_config, model_family: qwen, model_ids: [Qwen/Qwen3.5-397B-A17B-FP8], tpu_gen: [tpu7x], engine: [vllm-torchtpu], knowledge_date: '2026-08-02'}
completeness: full
image: vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0
required:
  quantization: fp8
  env:
    USE_MOE_SPARSE_CORE: '1'
    ONEHOT_MOE_PERMUTE_THRESHOLD: '32768'
    TPU_ACCELERATOR_TYPE: tpu7x
    VLLM_ENGINE_READY_TIMEOUT_S: '7200'
    PYTHONUNBUFFERED: '1'
  args:
  - --block-size=256
  - --language-model-only
  - --limit-mm-per-prompt={"image":0,"video":0}
tunable:
  tp: 1
  dp: 8
  ep: true
  api_server_count: 1
  kv_cache_dtype: fp8
  attention_backend: CUSTOM
  max_model_len: 10240
  max_num_batched_tokens: 1024
  max_num_seqs: 64
  gpu_memory_utilization: 0.92
  async_scheduling: true
  prefix_caching: false
  args:
  - --default-chat-template-kwargs={"enable_thinking":false}
runnable_as_written: 'yes'
verification_state: source-checked
recommended_for:
- default
- throughput
basis: source-designated
basis_detail: 'vllm-torchtpu docs/deployment/v7x_recipes.md: ''Golden throughput recipe on a single TPU
  v7x host''; the config file: ''golden parallelism''.'
source:
  kind: ci-baseline
  repo: vllm-project/vllm-torchtpu
  sha: ec99d51
  config: scripts/vllm/benchmarking/configs/qwen3.5-397b-fp8-tp1-dp8-ep.sh
  settings_read_at: 5e9c3edd0 (config, run_benchmarks.sh, pipeline_perf.yml, run_in_docker.sh)
  harness: scripts/vllm/benchmarking/run_benchmarks.sh
  pipeline: .buildkite/pipeline_perf.yml
  results: scripts/vllm/benchmarking/baselines/perf/qwen3.5-397b-fp8-tp1-dp8-ep.baseline.json
  measured_at_commit: 5e9c3edd0
  measured_date: 2026-08-02
measurement_caveats:
- CI regression baseline, not a curated result. measured_at_commit is the commit that checked the baseline
  in (#120); the build it measured is not recorded. No public image exists for it. The image above is
  the public nightly of ec99d51, the commit the config is read at.
- ? Settings are as of the measured commit 5e9c3edd0 (config, run_benchmarks.sh, pipeline step env). The
    config file is unchanged at ec99d51 apart from its license header (83702a3). One harness change since
    then alters the server command - 4a0bf21 (2026-09-23) makes run_benchmarks.sh add --api-server-count=1
    when DP > 1, so a run at ec99d51 has one more flag than the measured run. The commit's reason
  : with one frontend per DP rank, the frontends can race loading the model and one dies without binding.
- At 5e9c3edd0 the CI ran the image with run_in_docker.sh, which mounts a host model cache at /local_hf_cache
  and sets HF_HOME to it; that is storage, not a serving setting, and is left out.
- The CI calls this layout "golden parallelism" (config comment).
- The pipeline also forwards CI plumbing variables (FORCE_COLOR, TQDM_MININTERVAL, UV_NO_CACHE, CI_RUNNER
  and others in .buildkite/kubernetes/common.sh); they do not change serving and are left out.
- '--api-server-count=1 is added for the HEAD image: it was not in the measured command. From 4a0bf21
  (2026-09-23) the harness adds it for every DP>1 config, so that the per-rank API frontends don''t race
  at startup.'
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e USE_MOE_SPARSE_CORE=1 \
  -e ONEHOT_MOE_PERMUTE_THRESHOLD=32768 \
  -e TPU_ACCELERATOR_TYPE=tpu7x \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e PYTHONUNBUFFERED=1 \
  vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0 \
  vllm serve Qwen/Qwen3.5-397B-A17B-FP8 \
    --quantization=fp8 \
    --tensor-parallel-size=1 \
    --data-parallel-size=8 \
    --enable-expert-parallel \
    --api-server-count=1 \
    --kv-cache-dtype=fp8 \
    --attention-backend=CUSTOM \
    --max-model-len=10240 \
    --max-num-batched-tokens=1024 \
    --max-num-seqs=64 \
    --gpu-memory-utilization=0.92 \
    --async-scheduling \
    --no-enable-prefix-caching \
    --block-size=256 \
    --language-model-only \
    '--limit-mm-per-prompt={"image":0,"video":0}' \
    '--default-chat-template-kwargs={"enable_thinking":false}' \
    --port 8000
```

- `--max-num-seqs` is per DP rank: 8 ranks x 64 = 512 sequences, the same total as the other two CI layouts (config comment).
- The JSON arguments are single-quoted here for a shell. The CI harness passes them unquoted through word splitting, which yields the same strings.

```yaml
workload: {tool: vllm bench serve, dataset: random, isl: 1024, osl: 8192, range_ratio: 0.8, range_ratio_style: min,
           num_prompts: 640, concurrency: [64, 256, 512], request_rate: inf, ignore_eos: true, temperature: 0, seed: 42}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | Total tok/s (4 chips) | Total per chip | Median TPOT (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k/8k | 64 | 2,418 | 605 | 2,719 | 680 | 25.3 |
| 1k/8k | 256 | 5,465 | 1,366 | 6,146 | 1,536 | 42.1 |
| 1k/8k | 512 | 8,112 | 2,028 | 9,123 | 2,281 | 47.1 |

CI baseline, checked in at 5e9c3edd0 (2026-08-02), single run; 640 of 640 requests completed in every cell.

```yaml
workload: {tool: vllm bench serve, dataset: random, isl: 8192, osl: 1024, range_ratio: 0.8, range_ratio_style: min,
           num_prompts: 640, concurrency: [64, 256, 512], request_rate: inf, ignore_eos: true, temperature: 0, seed: 42}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | Total tok/s (4 chips) | Total per chip | Median TPOT (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8k/1k | 64 | 828 | 207 | 7,428 | 1,857 | 78.8 |
| 8k/1k | 256 | 2,492 | 623 | 22,356 | 5,589 | 92.4 |
| 8k/1k | 512 | 3,272 | 818 | 29,351 | 7,338 | 111.2 |

CI baseline, checked in at 5e9c3edd0 (2026-08-02), single run; 640 of 640 requests completed in every cell.

### TPU7x 2x2x1 (4 chips, 8 devices, 1 host): vllm-torchtpu, TP2 x DP4 + EP (CI baseline)

```yaml
id: q35-397b-tpu7x4-vtt-tp2dp4ep-ci
slice: {chip_gen: tpu7x, topology: 2x2x1, chips: 4, devices: 8, hosts: 1}
backend: vllm-torchtpu
scope: {kind: golden_config, model_family: qwen, model_ids: [Qwen/Qwen3.5-397B-A17B-FP8], tpu_gen: [tpu7x], engine: [vllm-torchtpu], knowledge_date: '2026-08-02'}
completeness: full
image: vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0
required:
  quantization: fp8
  env:
    USE_MOE_SPARSE_CORE: '1'
    ONEHOT_MOE_PERMUTE_THRESHOLD: '32768'
    TPU_ACCELERATOR_TYPE: tpu7x
    VLLM_ENGINE_READY_TIMEOUT_S: '7200'
    PYTHONUNBUFFERED: '1'
  args:
  - --block-size=256
  - --language-model-only
  - --limit-mm-per-prompt={"image":0,"video":0}
tunable:
  tp: 2
  dp: 4
  ep: true
  api_server_count: 1
  kv_cache_dtype: fp8
  attention_backend: CUSTOM
  max_model_len: 10240
  max_num_batched_tokens: 2048
  max_num_seqs: 128
  gpu_memory_utilization: 0.92
  async_scheduling: true
  prefix_caching: false
  args:
  - --default-chat-template-kwargs={"enable_thinking":false}
runnable_as_written: 'yes'
verification_state: source-checked
recommended_for:
- latency
recommended_workloads:
- {isl: 8192, osl: 1024, concurrency: [32, 64, 128, 256]}
basis: source-designated
basis_detail: 'v7x_recipes.md: TP2 x DP4 or TP8 ''for lower per-request latency at smaller concurrencies''.
  vllm-torchtpu''s InferenceX sweep (scripts/vllm/benchmark/inferencex/qwen3.5/sweep.sh) uses TP2 x DP4
  at 8k/1k concurrency 32-256.'
source:
  kind: ci-baseline
  repo: vllm-project/vllm-torchtpu
  sha: ec99d51
  config: scripts/vllm/benchmarking/configs/qwen3.5-397b-fp8-tp2-dp4-ep.sh
  settings_read_at: 5e9c3edd0 (config, run_benchmarks.sh, pipeline_perf.yml, run_in_docker.sh)
  harness: scripts/vllm/benchmarking/run_benchmarks.sh
  pipeline: .buildkite/pipeline_perf.yml
  results: scripts/vllm/benchmarking/baselines/perf/qwen3.5-397b-fp8-tp2-dp4-ep.baseline.json
  measured_at_commit: 5e9c3edd0
  measured_date: 2026-08-02
measurement_caveats:
- CI regression baseline, not a curated result. measured_at_commit is the commit that checked the baseline
  in (#120); the build it measured is not recorded. No public image exists for it. The image above is
  the public nightly of ec99d51, the commit the config is read at.
- The config states this layout is bimodal run to run (~40.6 vs ~45 ms TPOT at 1k/8k c256; c512 throughput
  swings ~6%), and its perf gate is widened to 8% (PERF_TOLERANCE 0.08). One run cannot show which mode
  the baseline caught.
- ? Settings are as of the measured commit 5e9c3edd0 (config, run_benchmarks.sh, pipeline step env). The
    config file is unchanged at ec99d51 apart from its license header (83702a3). One harness change since
    then alters the server command - 4a0bf21 (2026-09-23) makes run_benchmarks.sh add --api-server-count=1
    when DP > 1, so a run at ec99d51 has one more flag than the measured run. The commit's reason
  : with one frontend per DP rank, the frontends can race loading the model and one dies without binding.
- At 5e9c3edd0 the CI ran the image with run_in_docker.sh, which mounts a host model cache at /local_hf_cache
  and sets HF_HOME to it; that is storage, not a serving setting, and is left out.
- The pipeline also forwards CI plumbing variables (FORCE_COLOR, TQDM_MININTERVAL, UV_NO_CACHE, CI_RUNNER
  and others in .buildkite/kubernetes/common.sh); they do not change serving and are left out.
- '--api-server-count=1 is added for the HEAD image: it was not in the measured command. From 4a0bf21
  (2026-09-23) the harness adds it for every DP>1 config, so that the per-rank API frontends don''t race
  at startup.'
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e USE_MOE_SPARSE_CORE=1 \
  -e ONEHOT_MOE_PERMUTE_THRESHOLD=32768 \
  -e TPU_ACCELERATOR_TYPE=tpu7x \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e PYTHONUNBUFFERED=1 \
  vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0 \
  vllm serve Qwen/Qwen3.5-397B-A17B-FP8 \
    --quantization=fp8 \
    --tensor-parallel-size=2 \
    --data-parallel-size=4 \
    --enable-expert-parallel \
    --api-server-count=1 \
    --kv-cache-dtype=fp8 \
    --attention-backend=CUSTOM \
    --max-model-len=10240 \
    --max-num-batched-tokens=2048 \
    --max-num-seqs=128 \
    --gpu-memory-utilization=0.92 \
    --async-scheduling \
    --no-enable-prefix-caching \
    --block-size=256 \
    --language-model-only \
    '--limit-mm-per-prompt={"image":0,"video":0}' \
    '--default-chat-template-kwargs={"enable_thinking":false}' \
    --port 8000
```

- 4 DP ranks x 128 = 512 sequences.

```yaml
workload: {tool: vllm bench serve, dataset: random, isl: 1024, osl: 8192, range_ratio: 0.8, range_ratio_style: min,
           num_prompts: 640, concurrency: [64, 256, 512], request_rate: inf, ignore_eos: true, temperature: 0, seed: 42}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | Total tok/s (4 chips) | Total per chip | Median TPOT (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k/8k | 64 | 2,643 | 661 | 2,972 | 743 | 23.3 |
| 1k/8k | 256 | 5,610 | 1,402 | 6,309 | 1,577 | 41.5 |
| 1k/8k | 512 | 8,147 | 2,037 | 9,162 | 2,291 | 48.0 |

CI baseline, checked in at 5e9c3edd0 (2026-08-02), single run; 640 of 640 requests completed in every cell.

```yaml
workload: {tool: vllm bench serve, dataset: random, isl: 8192, osl: 1024, range_ratio: 0.8, range_ratio_style: min,
           num_prompts: 640, concurrency: [64, 256, 512], request_rate: inf, ignore_eos: true, temperature: 0, seed: 42}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | Total tok/s (4 chips) | Total per chip | Median TPOT (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8k/1k | 64 | 1,042 | 261 | 9,349 | 2,337 | 61.8 |
| 8k/1k | 256 | 2,403 | 601 | 21,551 | 5,388 | 96.7 |
| 8k/1k | 512 | 3,063 | 766 | 27,476 | 6,869 | 118.1 |

CI baseline, checked in at 5e9c3edd0 (2026-08-02), single run; 640 of 640 requests completed in every cell.

### TPU7x 2x2x1 (4 chips, 8 devices, 1 host): vllm-torchtpu, TP8 + EP (CI baseline)

```yaml
id: q35-397b-tpu7x4-vtt-tp8ep-ci
slice: {chip_gen: tpu7x, topology: 2x2x1, chips: 4, devices: 8, hosts: 1}
backend: vllm-torchtpu
scope: {kind: golden_config, model_family: qwen, model_ids: [Qwen/Qwen3.5-397B-A17B-FP8], tpu_gen: [tpu7x], engine: [vllm-torchtpu], knowledge_date: '2026-10-22'}
completeness: full
image: vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0
required:
  quantization: fp8
  env:
    USE_MOE_SPARSE_CORE: '1'
    ONEHOT_MOE_PERMUTE_THRESHOLD: '32768'
    TPU_ACCELERATOR_TYPE: tpu7x
    VLLM_ENGINE_READY_TIMEOUT_S: '7200'
    PYTHONUNBUFFERED: '1'
  args:
  - --block-size=256
  - --language-model-only
  - --limit-mm-per-prompt={"image":0,"video":0}
tunable:
  tp: 8
  dp: 1
  ep: true
  kv_cache_dtype: fp8
  attention_backend: CUSTOM
  max_model_len: 10240
  max_num_batched_tokens: 8192
  max_num_seqs: 512
  gpu_memory_utilization: 0.92
  async_scheduling: true
  prefix_caching: false
  args:
  - --default-chat-template-kwargs={"enable_thinking":false}
runnable_as_written: 'yes'
verification_state: source-checked
recommended_for:
- latency
recommended_workloads:
- {isl: 8192, osl: 1024, concurrency: [4, 8, 16]}
basis: source-designated
basis_detail: 'v7x_recipes.md: TP2 x DP4 or TP8 ''for lower per-request latency at smaller concurrencies''.
  vllm-torchtpu''s InferenceX sweep uses TP8 at 8k/1k concurrency 4-16 (''Low concurrency runs TP8_EP'').'
source:
  kind: ci-baseline
  repo: vllm-project/vllm-torchtpu
  sha: ec99d51
  config: scripts/vllm/benchmarking/configs/qwen3.5-397b-fp8-tp8-dp1-ep.sh
  settings_read_at: 0821ce32a (config, run_benchmarks.sh, pipeline_perf.yml); 5e9c3edd0 for the older
    TPOT cells
  harness: scripts/vllm/benchmarking/run_benchmarks.sh
  pipeline: .buildkite/pipeline_perf.yml
  results: scripts/vllm/benchmarking/baselines/perf/qwen3.5-397b-fp8-tp8-dp1-ep.baseline.json
  measured_at_commit: 0821ce32a
  measured_date: 2026-10-22
measurement_caveats:
- CI regression baseline, not a curated result. measured_at_commit is the commit that last updated the
  baseline (#2309); the build it measured is not recorded. No public image exists for it. The image above
  is the public nightly of ec99d51, the commit the config is read at.
- The row mixes commits. 0821ce32a updated every output and total throughput and the 1k/8k c512 TPOT;
  the c64 and c256 TPOTs are still the values checked in at 5e9c3edd0 (2026-08-02).
- Both c512 TPOT entries (61.8 ms at 1k/8k, 111.1 ms at 8k/1k) are round values set by hand as regression
  thresholds (#2309,
- Settings are as of the measured commit 0821ce32a. The config file, the server command run_benchmarks.sh
  builds for DP=1, and the step env are the same at 5e9c3edd0, 0821ce32a and ec99d51 (the config differs
  only by its license header, 83702a3).
- The pipeline also forwards CI plumbing variables (FORCE_COLOR, TQDM_MININTERVAL, UV_NO_CACHE, CI_RUNNER
  and others in .buildkite/kubernetes/common.sh); they do not change serving and are left out.
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e USE_MOE_SPARSE_CORE=1 \
  -e ONEHOT_MOE_PERMUTE_THRESHOLD=32768 \
  -e TPU_ACCELERATOR_TYPE=tpu7x \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e PYTHONUNBUFFERED=1 \
  vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0 \
  vllm serve Qwen/Qwen3.5-397B-A17B-FP8 \
    --quantization=fp8 \
    --tensor-parallel-size=8 \
    --data-parallel-size=1 \
    --enable-expert-parallel \
    --kv-cache-dtype=fp8 \
    --attention-backend=CUSTOM \
    --max-model-len=10240 \
    --max-num-batched-tokens=8192 \
    --max-num-seqs=512 \
    --gpu-memory-utilization=0.92 \
    --async-scheduling \
    --no-enable-prefix-caching \
    --block-size=256 \
    --language-model-only \
    '--limit-mm-per-prompt={"image":0,"video":0}' \
    '--default-chat-template-kwargs={"enable_thinking":false}' \
    --port 8000
```

- DP is 1, so the harness adds no `--api-server-count`.

```yaml
workload: {tool: vllm bench serve, dataset: random, isl: 1024, osl: 8192, range_ratio: 0.8, range_ratio_style: min,
           num_prompts: 640, concurrency: [64, 256, 512], request_rate: inf, ignore_eos: true, temperature: 0, seed: 42}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | Total tok/s (4 chips) | Total per chip | Median TPOT (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k/8k | 64 | 3,039 | 760 | 3,417 | 854 | 22.1 (5e9c3edd0) |
| 1k/8k | 256 | 5,776 | 1,444 | 6,495 | 1,624 | 40.6 (5e9c3edd0) |
| 1k/8k | 512 | 5,998 | 1,500 | 6,746 | 1,686 | -- (threshold) |

CI baseline, throughput checked in at 0821ce32a (2026-10-22), single run; 640 of 640 requests completed in every cell.

```yaml
workload: {tool: vllm bench serve, dataset: random, isl: 8192, osl: 1024, range_ratio: 0.8, range_ratio_style: min,
           num_prompts: 640, concurrency: [64, 256, 512], request_rate: inf, ignore_eos: true, temperature: 0, seed: 42}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | Total tok/s (4 chips) | Total per chip | Median TPOT (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8k/1k | 64 | 1,724 | 431 | 15,461 | 3,865 | 39.0 (5e9c3edd0) |
| 8k/1k | 256 | 2,431 | 608 | 21,806 | 5,451 | 96.2 (5e9c3edd0) |
| 8k/1k | 512 | 2,238 | 560 | 20,076 | 5,019 | -- (threshold) |

CI baseline, throughput checked in at 0821ce32a (2026-10-22), single run; 640 of 640 requests completed in every cell.

### TPU7x 2x2x1 (4 chips, 8 devices, 1 host): tpu-inference, TP8 + EP + DP attention (published recipe)

```yaml
id: q35-397b-tpu7x4-tpuinf-tp8ep-dpattn
slice: {chip_gen: tpu7x, topology: 2x2x1, chips: 4, devices: 8, hosts: 1}
backend: tpu-inference
scope: {kind: golden_config, model_family: qwen, model_ids: [Qwen/Qwen3.5-397B-A17B-FP8], tpu_gen: [tpu7x], engine: [tpu-inference]}
completeness: full
image: vllm/vllm-tpu:nightly-20260626-c539adc-cc79815
required:
  env:
    USE_MOE_EP_KERNEL: '0'
    MODEL_IMPL_TYPE: vllm
    ATTN_BUCKETIZED_NUM_REQS: 'true'
    ATTN_CUSTOM_NUM_REQS_BUCKETS: 8,16,32,64
    RAGGED_GATED_DELTA_RULE_IMPL: chunked_kernel_p_recurrent_kernel_d
    ONEHOT_MOE_PERMUTE_THRESHOLD: '32768'
    NEW_MODEL_DESIGN: '1'
    VLLM_MOE_CHUNK_SIZE: '256'
    LIBTPU_INIT_ARGS: --xla_tpu_use_minor_sharding_for_major_trivial_input=true --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false
      --xla_tpu_ars_combiner_threshold_in_bytes=0 --xla_tpu_enable_async_collective_merger=false
    VLLM_TORCH_COMPILE_CACHE_DIR: /data/torch_compile_cache
    XLA_CACHE_DIR: /data/xla_cache
    HF_HOME: /data
  args:
  - --language-model-only
  - '--limit-mm-per-prompt={"image": 0, "video": 0}'
  - --block-size=256
  - '--additional-config={"sharding": {"sharding_strategy": {"enable_dp_attention": true}}}'
tunable:
  tp: 8
  ep: true
  kv_cache_dtype: fp8
  max_model_len: 9216
  max_num_batched_tokens: 1024
  max_num_seqs: 64
  gpu_memory_utilization: 0.9
  prefix_caching: false
  args:
  - --host=0.0.0.0
  - --tokenizer=Qwen/Qwen3.5-397B-A17B-FP8
  - --download-dir=/data
  - --enable-auto-tool-choice
  - --tool-call-parser=qwen3_coder
  - --reasoning-parser=qwen3
runnable_as_written: 'yes'
verification_state: source-checked
recommended_for:
- default
basis: only-option
basis_detail: The only tpu-inference config for this model on TPU7x 2x2x1; the recipe states no other
  purpose.
source:
  kind: published-recipe
  repo: AI-Hypercomputer/tpu-recipes
  sha: 09a37a1
  path: inference/ironwood/vLLM/Qwen3.5-397B/qwen3_5-server.yaml
  readme: inference/ironwood/vLLM/Qwen3.5-397B/README.md
  last_changed: 7536aed (2026-07-01) for the manifest; 4a26f96 (2026-07-20) for the README numbers
  measured_at_commit: not stated
  measured_date: not stated (numbers published 2026-07-20)
measurement_caveats:
- Single run per workload as far as the README shows; it does not say when or on which build beyond the
  image tag. The README says the results are subject to change.
- The README at the pin publishes output tok/s only. An earlier commit (976253b) printed the full client
  output including TTFT and TPOT; 4a26f96 removed it, so no latency is shown here.
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e USE_MOE_EP_KERNEL=0 \
  -e MODEL_IMPL_TYPE=vllm \
  -e ATTN_BUCKETIZED_NUM_REQS=true \
  -e ATTN_CUSTOM_NUM_REQS_BUCKETS=8,16,32,64 \
  -e RAGGED_GATED_DELTA_RULE_IMPL=chunked_kernel_p_recurrent_kernel_d \
  -e ONEHOT_MOE_PERMUTE_THRESHOLD=32768 \
  -e NEW_MODEL_DESIGN=1 \
  -e VLLM_MOE_CHUNK_SIZE=256 \
  -e LIBTPU_INIT_ARGS='--xla_tpu_use_minor_sharding_for_major_trivial_input=true --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false --xla_tpu_ars_combiner_threshold_in_bytes=0 --xla_tpu_enable_async_collective_merger=false' \
  -e VLLM_TORCH_COMPILE_CACHE_DIR=/data/torch_compile_cache \
  -e XLA_CACHE_DIR=/data/xla_cache \
  -e HF_HOME=/data \
  vllm/vllm-tpu:nightly-20260626-c539adc-cc79815 \
  vllm serve Qwen/Qwen3.5-397B-A17B-FP8 \
    --tensor-parallel-size=8 \
    --enable-expert-parallel \
    --kv-cache-dtype=fp8 \
    --max-model-len=9216 \
    --max-num-batched-tokens=1024 \
    --max-num-seqs=64 \
    --gpu-memory-utilization=0.9 \
    --no-enable-prefix-caching \
    --language-model-only \
    '--limit-mm-per-prompt={"image": 0, "video": 0}' \
    --block-size=256 \
    '--additional-config={"sharding": {"sharding_strategy": {"enable_dp_attention": true}}}' \
    --host=0.0.0.0 \
    --tokenizer=Qwen/Qwen3.5-397B-A17B-FP8 \
    --download-dir=/data \
    --enable-auto-tool-choice \
    --tool-call-parser=qwen3_coder \
    --reasoning-parser=qwen3 \
    --port 8000
```

- The manifest passes `--model=Qwen/Qwen3.5-397B-A17B-FP8` and `--port=8000`; the Run-it gives the model positionally and the same port.
- No `--quantization` flag: FP8 comes from the checkpoint. The manifest sets no `--async-scheduling` flag either.
- `/data` is the manifest's 1500Gi PersistentVolumeClaim mount (weights, compile and XLA caches). Mount a host disk there, or everything lands in the container.
- The manifest reads `HF_TOKEN` from a Secret; the model is not gated, so it is left out.
- The benchmark client runs from the server's image, which is a deployment choice, not a serve setting.

```yaml
workload: {tool: InferenceX utils/bench_serving/benchmark_serving.py @89ce6098, dataset: random, isl: 1024, osl: 8192,
           range_ratio: 0.8, num_prompts: 640, concurrency: [128], request_rate: inf, ignore_eos: true}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip |
| :--- | ---: | ---: | ---: |
| 1k/8k | 128 | 5,172 | 1,293 |

Published recipe (tpu-recipes@09a37a1, README numbers added 2026-07-20), single run; the README gives 5171.98 tok/s and 1293.00 per chip.

```yaml
workload: {tool: InferenceX utils/bench_serving/benchmark_serving.py @89ce6098, dataset: random, isl: 8192, osl: 1024,
           range_ratio: 0.8, num_prompts: 320, concurrency: [128], request_rate: inf, ignore_eos: true}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip |
| :--- | ---: | ---: | ---: |
| 8k/1k | 128 | 2,281 | 570 |

Published recipe (tpu-recipes@09a37a1, README numbers added 2026-07-20), single run; the README gives 2280.85 tok/s and 570.21 per chip.

### TPU7x 2x2x1 (4 chips, 8 devices, 1 host): vllm-torchtpu, TP8 + EP, single host (published recipe, config only)

```yaml
id: q35-397b-tpu7x4-vtt-tp8ep-recipe
slice: {chip_gen: tpu7x, topology: 2x2x1, chips: 4, devices: 8, hosts: 1}
backend: vllm-torchtpu
scope: {kind: golden_config, model_family: qwen, model_ids: [Qwen/Qwen3.5-397B-A17B-FP8], tpu_gen: [tpu7x], engine: [vllm-torchtpu]}
completeness: full
image: vllm/vllm-torchtpu:v0.29.0
required:
  quantization: fp8
  env:
    TPU_PROCESS_ADDRESSES: ''
    VLLM_ENGINE_READY_TIMEOUT_S: '7200'
    TPU_ACCELERATOR_TYPE: tpu7x
    USE_MOE_SPARSE_CORE: '1'
    ONEHOT_MOE_PERMUTE_THRESHOLD: '2048'
    TPU_TOKEN_BUCKET_EXTRA: 4,8,48,3072
    TPU_ROPE_CACHE_TRUNCATE: '1'
    TPU_MOE_SKIP_PADDED_TOKENS: '1'
    MOE_LOCAL_EXPERT_AFFINITY_EPSILON: '0.01'
    VLLM_XLA_CHECK_RECOMPILATION: '0'
    TF_CPP_MIN_LOG_LEVEL: '3'
    ATTN_BUCKETIZED_NUM_REQS: 'true'
    ATTN_CUSTOM_NUM_REQS_BUCKETS: 8,16,32,64
    VLLM_MOE_CHUNK_SIZE: '256'
    DP_SCHED_BATCH_PREFILL: '1'
    NEW_MODEL_DESIGN: '0'
    USE_MOE_FUSED_EP_KERNEL: '0'
    TPU_MOE_FUSED_EP_STEP_MIN_TOKENS: '33'
    TPU_MOE_FUSED_EP_ASYNC_ROW_GATHER: '1'
    TPU_MOE_GATHER_THEN_ROUTE_MAX_TOKENS: '0'
    MOE_FUSED_EP_KERNEL_MIN_TOKENS: '1024'
    TPU_TP_HIERARCHICAL_ALL_REDUCE_MIN_TOKENS: '1024'
    TPU_ENABLE_GDN_DYNAMIC_TILING: '0'
    TPU_MOE_ROUTER_TOPK: rowmax
    RAGGED_GATED_DELTA_RULE_IMPL: chunked_kernel_v3_pd
    RAGGED_GATHER_REDUCE_VERSION: v3
    USE_FUSED_MOE_GMM: '1'
    USE_BATCHED_RPA_LONGCTX: '1'
    TPU_RPA_FOLD_KV_HEAD_DIM: '1'
    USE_MOE_COUNTING_SORT: '1'
    MODEL_IMPL_TYPE: vllm
    TPU_PARALLEL_PRECOMPILE: '1'
    TPU_PREMAPPED_BUFFER_SIZE: '17179869184'
    TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES: '17179869184'
    TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL: '0'
    HF_HOME: /data/huggingface_cache
    TMPDIR: /data/tmp
    LIBTPU_INIT_ARGS: --xla_tpu_use_minor_sharding_for_major_trivial_input=true --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false
      --xla_tpu_ars_combiner_threshold_in_bytes=0 --xla_tpu_enable_async_collective_merger=false --xla_tpu_enable_sparse_core_hierarchical_all_reduce=true
      --xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=8388608 --xla_enable_async_all_gather=true
      --xla_tpu_enable_sparse_core_collective_offload_all_gather=true --xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=262144
    VLLM_TORCH_COMPILE_CACHE_DIR: /data/torch_compile_cache
    VLLM_XLA_CACHE_PATH: /data/xla_cache
  args:
  - --block-size=256
  - --language-model-only
  - '--limit-mm-per-prompt={"image": 0, "video": 0}'
tunable:
  tp: 8
  dp: 1
  ep: true
  kv_cache_dtype: fp8
  attention_backend: CUSTOM
  max_model_len: 10240
  max_num_batched_tokens: 16384
  max_num_seqs: 64
  gpu_memory_utilization: 0.92
  async_scheduling: true
  prefix_caching: false
  args:
  - --host=0.0.0.0
  - --download-dir=/data
  - --prefill-schedule-interval=1
  - '--default-chat-template-kwargs={"enable_thinking": false}'
  - --tokenizer=Qwen/Qwen3.5-397B-A17B-FP8
runnable_as_written: partial
reason: The chart's container runs `mkdir -p /data/tmp` before `vllm serve` and mounts a 600Gi disk at
  /data; TMPDIR, HF_HOME, --download-dir and the compile caches all point there. Mount a host disk at
  /data and create /data/tmp first. The settings were copied from the InferenceX submission, which ran
  a private build; the source does not show that v0.29.0 reads every one of these env vars or accepts
  --prefill-schedule-interval.
verification_state: source-checked
recommended_for: []
source:
  kind: published-recipe
  repo: AI-Hypercomputer/tpu-recipes
  sha: 09a37a1
  path: inference/ironwood/vLLM/vLLM-TorchTPU/Qwen3.5-397B/single-host/values.yaml
  templates: inference/ironwood/vLLM/vLLM-TorchTPU/Qwen3.5-397B/single-host/templates/{server,client}.yaml
  readme: inference/ironwood/vLLM/vLLM-TorchTPU/Qwen3.5-397B/single-host/README.md
  last_changed: 0a6a140 (2026-10-28)
measurement_caveats:
- No numbers. The README's example output is xx placeholders, and it points to the InferenceX dashboard
  instead.
- The README says the settings follow the InferenceX Qwen3.5-397B TorchTPU single-host submission of 2026-08-26
  (8k/1k, c64). That submission's numbers are not on this page; the InferenceX reference results below are a
  later run (2026-10-12) with different settings.
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e TPU_PROCESS_ADDRESSES='' \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e TPU_ACCELERATOR_TYPE=tpu7x \
  -e USE_MOE_SPARSE_CORE=1 \
  -e ONEHOT_MOE_PERMUTE_THRESHOLD=2048 \
  -e TPU_TOKEN_BUCKET_EXTRA=4,8,48,3072 \
  -e TPU_ROPE_CACHE_TRUNCATE=1 \
  -e TPU_MOE_SKIP_PADDED_TOKENS=1 \
  -e MOE_LOCAL_EXPERT_AFFINITY_EPSILON=0.01 \
  -e VLLM_XLA_CHECK_RECOMPILATION=0 \
  -e TF_CPP_MIN_LOG_LEVEL=3 \
  -e ATTN_BUCKETIZED_NUM_REQS=true \
  -e ATTN_CUSTOM_NUM_REQS_BUCKETS=8,16,32,64 \
  -e VLLM_MOE_CHUNK_SIZE=256 \
  -e DP_SCHED_BATCH_PREFILL=1 \
  -e NEW_MODEL_DESIGN=0 \
  -e USE_MOE_FUSED_EP_KERNEL=0 \
  -e TPU_MOE_FUSED_EP_STEP_MIN_TOKENS=33 \
  -e TPU_MOE_FUSED_EP_ASYNC_ROW_GATHER=1 \
  -e TPU_MOE_GATHER_THEN_ROUTE_MAX_TOKENS=0 \
  -e MOE_FUSED_EP_KERNEL_MIN_TOKENS=1024 \
  -e TPU_TP_HIERARCHICAL_ALL_REDUCE_MIN_TOKENS=1024 \
  -e TPU_ENABLE_GDN_DYNAMIC_TILING=0 \
  -e TPU_MOE_ROUTER_TOPK=rowmax \
  -e RAGGED_GATED_DELTA_RULE_IMPL=chunked_kernel_v3_pd \
  -e RAGGED_GATHER_REDUCE_VERSION=v3 \
  -e USE_FUSED_MOE_GMM=1 \
  -e USE_BATCHED_RPA_LONGCTX=1 \
  -e TPU_RPA_FOLD_KV_HEAD_DIM=1 \
  -e USE_MOE_COUNTING_SORT=1 \
  -e MODEL_IMPL_TYPE=vllm \
  -e TPU_PARALLEL_PRECOMPILE=1 \
  -e TPU_PREMAPPED_BUFFER_SIZE=17179869184 \
  -e TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES=17179869184 \
  -e TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0 \
  -e HF_HOME=/data/huggingface_cache \
  -e TMPDIR=/data/tmp \
  -e LIBTPU_INIT_ARGS='--xla_tpu_use_minor_sharding_for_major_trivial_input=true --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false --xla_tpu_ars_combiner_threshold_in_bytes=0 --xla_tpu_enable_async_collective_merger=false --xla_tpu_enable_sparse_core_hierarchical_all_reduce=true --xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=8388608 --xla_enable_async_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_all_gather=true --xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=262144' \
  -e VLLM_TORCH_COMPILE_CACHE_DIR=/data/torch_compile_cache \
  -e VLLM_XLA_CACHE_PATH=/data/xla_cache \
  vllm/vllm-torchtpu:v0.29.0 \
  vllm serve Qwen/Qwen3.5-397B-A17B-FP8 \
    --quantization=fp8 \
    --tensor-parallel-size=8 \
    --data-parallel-size=1 \
    --enable-expert-parallel \
    --kv-cache-dtype=fp8 \
    --attention-backend=CUSTOM \
    --max-model-len=10240 \
    --max-num-batched-tokens=16384 \
    --max-num-seqs=64 \
    --gpu-memory-utilization=0.92 \
    --async-scheduling \
    --no-enable-prefix-caching \
    --block-size=256 \
    --language-model-only \
    '--limit-mm-per-prompt={"image": 0, "video": 0}' \
    --host=0.0.0.0 \
    --download-dir=/data \
    --prefill-schedule-interval=1 \
    '--default-chat-template-kwargs={"enable_thinking": false}' \
    --tokenizer=Qwen/Qwen3.5-397B-A17B-FP8 \
    --port 8000
```

- `values.yaml` passes `--model=Qwen/Qwen3.5-397B-A17B-FP8` and `--port=8000`; the Run-it gives the model positionally and the same port.
- The chart passes `HUGGING_FACE_HUB_TOKEN` from a Secret; the model is not gated, so it is left out.
- The chart's client (not measured here) runs InferenceX `utils/bench_serving/benchmark_serving.py` at f6c1f5b: random 8192/1024, range ratio 0.8, 640 prompts, concurrency 64, 128 warmups, `--use-chat-template`, `--ignore-eos`.

<!-- kb-scope kind=measured_result model_family=qwen model_ids=Qwen/Qwen3.5-397B-A17B-FP8 tpu_gen=tpu7x engine=vllm-torchtpu,tpu-inference -->

## Which config for which use case

- **What the source designates** (`recommended_for`): TP1 x DP8 is vllm-torchtpu's "golden
throughput" layout and the default; TP2 x DP4 and TP8 are its alternatives "for lower per-request
latency at smaller concurrencies". Its InferenceX sweep script uses TP8 at concurrency 4-16 and
TP2 x DP4 at 32-256 (8k/1k). The tpu-inference recipe is the only config for that backend.

**Measured comparison.** Only the two CI configs checked in at the same commit (5e9c3edd0) on the same slice can be ranked: TP1 x DP8 against TP2 x DP4.

- 1k/8k: TP2 x DP4 is faster at c64 (+9.3%) and c256 (+2.7%); c512 is a tie (0.4%, within 2%).
- 8k/1k: TP2 x DP4 is faster at c64 (+25.9%); TP1 x DP8 is faster at c256 (+3.7%) and c512 (+6.8%).
- The source says TP2 x DP4 is bimodal run to run (c512 throughput swings ~6%). The 2.7% and 3.7% margins are inside that swing and 6.8% is just outside it, so only the c64 results are clear.
- Not ranked: the CI TP8 config (baseline from another commit), the tpu-recipes configs (another source and backend), and the InferenceX reference results (another source; its DP8 and TP8 runs share no concurrency point).

<!-- /kb-scope -->

<!-- kb-scope kind=measured_result model_family=qwen model_ids=Qwen/Qwen3.5-397B-A17B-FP8 tpu_gen=tpu7x engine=vllm-torchtpu knowledge_date=2026-10-12 -->

## Third-party reference: InferenceX (not reproducible on a public image)

InferenceX published Qwen3.5-397B-A17B-FP8 results on TPU7x 2x2x1 (4 chips, 8 devices, 1 host)
with vllm-torchtpu on 2026-10-12: 8k/1k, TP8 + EP at concurrency 4-32 and DP8 + EP at 64-1024,
each point its own server launch. They are the best published 8k/1k numbers for this model (e.g.
1,690 output tok/s per chip at concurrency 512, against 818 for the CI TP1 x DP8 config above), but
they are a reference, not a config to deploy:

- The image is private. Its server loads expert-placement files and runs a DP placement router
  (`DP_PLACEMENT=release`); public vllm-torchtpu@ec99d51 has neither the placement files nor a
  `dp_placement` module.
- The env is not published, and settings left at the private build's defaults (e.g.
  `gpu_memory_utilization`) are not in the logs.

**Settings in the server logs.** Both layouts: FP8, KV fp8, `--block-size 256`,
`--language-model-only`, attention backend CUSTOM, async scheduling on, prefix caching off, and
expert parallelism on (the API's topology field says EP 1; every log says
`enable_expert_parallel: true`).
- **DP8 + EP:** `max-model-len` 10240, `--mamba-ssm-cache-dtype bfloat16`, `max-num-seqs` and
  `max-num-batched-tokens` per point (table), `TpuDpScheduler` (`DP_SCHED_ENABLED=1`).
- **TP8 + EP:** `max-model-len` 9236 (8192 + 1024 + 20, as in vllm-torchtpu's public InferenceX
  harness, `scripts/vllm/benchmark/inferencex/qwen3.5/server.sh`), `max-num-batched-tokens` 16384,
  `max-num-seqs` equal to the concurrency.
- Every log warns that `VLLM_MOE_CHUNK_SIZE` is an unknown vLLM env var.

**TP8 + EP, concurrency 4-32:**

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | Median TPOT (ms) | Median TTFT (ms) | Run id |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8k/1k | 4 | 789 | 197 | 4.7 | 167 | 444963 |
| 8k/1k | 8 | 1,168 | 292 | 6.4 | 170 | 444964 |
| 8k/1k | 16 | 1,615 | 404 | 9.3 | 176 | 444961 |
| 8k/1k | 32 | 2,154 | 539 | 14.3 | 186 | 444962 |

**DP8 + EP, concurrency 64-1024:**

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | Median TPOT (ms) | Median TTFT (ms) | max_num_seqs (per rank) | max_num_batched_tokens | Run id |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8k/1k | 64 | 2,928 | 732 | 19.7 | 1,299 | 16 | 1024 | 444960 |
| 8k/1k | 128 | 4,055 | 1,014 | 28.4 | 2,027 | 20 | 1024 | 444957 |
| 8k/1k | 256 | 5,095 | 1,274 | 46.4 | 2,163 | 40 | 384 | 444958 |
| 8k/1k | 512 | 6,760 | 1,690 | 70.6 | 2,806 | 80 | 768 | 444959 |
| 8k/1k | 1024 | 7,427 | 1,857 | 132.2 | 3,191 | 144 | 2048 | 444956 |

InferenceX Data API (`benchmarks?model=Qwen-3.5-397B-A17B`; `reproduce?id=` and `server-log?id=`
for each run id), retrieved 2026-11-24; measured 2026-10-12, one run per point. The API stores
per-chip values; slice totals are per chip x 4. The benchmark command (number of prompts, range
ratio) is not published.

<!-- /kb-scope -->

## Metrics

- **Output tok/s (4 chips):** output tokens per second for the whole slice.
  - CI: `output_token_throughput` in the baseline JSON, written by `vllm bench serve --save-result`.
  - tpu-recipes: "Output token throughput (tok/s)" from InferenceX `benchmark_serving.py`, as printed in the README. <!-- kb-scope kind=measured_result model_ids=Qwen/Qwen3.5-397B-A17B-FP8 tpu_gen=tpu7x knowledge_date=2026-10-22 -->
  - InferenceX: `output_tput_per_gpu` (per physical chip) from the Data API, x 4. <!-- kb-scope kind=measured_result model_ids=Qwen/Qwen3.5-397B-A17B-FP8 tpu_gen=tpu7x knowledge_date=2026-10-12 -->
- **Per chip:** output tok/s for the slice / 4 chips.

<!-- kb-scope kind=measured_result model_ids=Qwen/Qwen3.5-397B-A17B-FP8 tpu_gen=tpu7x knowledge_date=2026-10-12 -->

- **Median TPOT (ms):** median time per output token after the first: `median_tpot_ms` in the CI JSON; `median_tpot` (seconds) x 1000 from the InferenceX API.
- **Median TTFT (ms):** `median_ttft` (seconds) x 1000 from the InferenceX API.
- **Range ratio 0.8, min style:** input and output lengths are sampled in [0.8 x len, len]. The CI harness translates this for `vllm bench serve` (midpoint 0.9 x len, symmetric ratio 0.111111); InferenceX's `benchmark_serving.py` samples that range natively.

<!-- kb-scope-generic
- **Median TPOT (ms):** median time per output token after the first: `median_tpot_ms` in the CI JSON.
- **Range ratio 0.8, min style:** input and output lengths are sampled in [0.8 x len, len]. The CI harness translates this for `vllm bench serve` (midpoint 0.9 x len, symmetric ratio 0.111111).
-->

<!-- /kb-scope -->

## Sources

Retrieved 2026-11-24.

- vllm-torchtpu @ ec99d51 (2026-11-24):
  - [`scripts/vllm/benchmarking/configs/qwen3.5-397b-fp8-tp1-dp8-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmarking/configs/qwen3.5-397b-fp8-tp1-dp8-ep.sh), [`qwen3.5-397b-fp8-tp2-dp4-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmarking/configs/qwen3.5-397b-fp8-tp2-dp4-ep.sh), [`qwen3.5-397b-fp8-tp8-dp1-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmarking/configs/qwen3.5-397b-fp8-tp8-dp1-ep.sh) (added 5e9c3edd0, header-only change 83702a3).
  - [`scripts/vllm/benchmarking/baselines/perf/qwen3.5-397b-fp8-tp1-dp8-ep.baseline.json`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmarking/baselines/perf/qwen3.5-397b-fp8-tp1-dp8-ep.baseline.json) and [`qwen3.5-397b-fp8-tp2-dp4-ep.baseline.json`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmarking/baselines/perf/qwen3.5-397b-fp8-tp2-dp4-ep.baseline.json) (added 5e9c3edd0, 2026-08-02; unchanged since); [`qwen3.5-397b-fp8-tp8-dp1-ep.baseline.json`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmarking/baselines/perf/qwen3.5-397b-fp8-tp8-dp1-ep.baseline.json) (added 5e9c3edd0; edited 3fdd305, 2026-08-11, and 0821ce32a, 2026-10-22).
  - [`scripts/vllm/benchmarking/run_benchmarks.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmarking/run_benchmarks.sh) (`start_vllm_server`, server defaults, `vllm bench serve` arguments, range-ratio translation); read at the measured commits 5e9c3edd0 and 0821ce32a and compared with ec99d51; 4a0bf21 (2026-09-23) added `--api-server-count=1` for DP > 1.
  - [`.buildkite/pipeline_perf.yml`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/.buildkite/pipeline_perf.yml) (shape `tpu7x-standard-4t/2x2x1`, step env, one warmup run) and [`.buildkite/kubernetes/common.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/.buildkite/kubernetes/common.sh) (forwarded env, ec99d51); [`.buildkite/scripts/run_in_docker.sh` @ 5e9c3edd0](https://github.com/vllm-project/vllm-torchtpu/blob/5e9c3edd01d78740579d547018fe2e4f45b0b177/.buildkite/scripts/run_in_docker.sh) (container env at the measured commit). Step env read at 5e9c3edd0, 0821ce32a and ec99d51.
  - [`scripts/vllm/benchmark/inferencex/qwen3.5/server.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmark/inferencex/qwen3.5/server.sh) (max-model-len buffer); `src/vllm_torchtpu/core/` (no `dp_placement` module) and the repo tree (no `expert_placement_*.json`).
  - Not listed: `configs/qwen3.5-397b-fp8-mtp.sh` (spec-decoding sweep, no checked-in perf baseline).
- tpu-recipes @ 09a37a1 (2026-11-23):
  - [`inference/ironwood/vLLM/Qwen3.5-397B/qwen3_5-server.yaml`](https://github.com/AI-Hypercomputer/tpu-recipes/blob/09a37a1d71102be1978f57a24ecd8ebe5a5aa272/inference/ironwood/vLLM/Qwen3.5-397B/qwen3_5-server.yaml) and [`README.md`](https://github.com/AI-Hypercomputer/tpu-recipes/blob/09a37a1d71102be1978f57a24ecd8ebe5a5aa272/inference/ironwood/vLLM/Qwen3.5-397B/README.md) (numbers at lines 304-307).
  - [`inference/ironwood/vLLM/vLLM-TorchTPU/Qwen3.5-397B/single-host/values.yaml`](https://github.com/AI-Hypercomputer/tpu-recipes/blob/09a37a1d71102be1978f57a24ecd8ebe5a5aa272/inference/ironwood/vLLM/vLLM-TorchTPU/Qwen3.5-397B/single-host/values.yaml), [`templates/server.yaml`](https://github.com/AI-Hypercomputer/tpu-recipes/blob/09a37a1d71102be1978f57a24ecd8ebe5a5aa272/inference/ironwood/vLLM/vLLM-TorchTPU/Qwen3.5-397B/single-host/templates/server.yaml) and [`README.md`](https://github.com/AI-Hypercomputer/tpu-recipes/blob/09a37a1d71102be1978f57a24ecd8ebe5a5aa272/inference/ironwood/vLLM/vLLM-TorchTPU/Qwen3.5-397B/single-host/README.md).
  - Not covered yet: `vLLM-TorchTPU/Qwen3.5-397B/multi-host` (2x2x2, TP16, AgentX trace, "functional, not performance-optimized") and `vLLM-TorchTPU/Qwen3.5-397B/llm-d-pd-1p1d` (prefill/decode on two 2x2x1 slices). Neither publishes numbers.

<!-- kb-scope kind=measured_result model_family=qwen model_ids=Qwen/Qwen3.5-397B-A17B-FP8 tpu_gen=tpu7x engine=vllm-torchtpu knowledge_date=2026-10-12 -->

- InferenceX Data API (third-party benchmark), retrieved 2026-11-24:
  - `https://inferencex.semianalysis.com/api/v1/benchmarks?model=Qwen-3.5-397B-A17B` (metrics), `reproduce?id=N` (engine args, image, run) and `server-log?id=N` (placement files, env warnings) for ids 444956-444964.
  - Not covered yet: the AgentX (agentic trace) rows, ids 444945-444955 (vLLM aggregated, MTP, 2026-10-13) and 447345-447349 (llm-d prefill/decode, 2026-10-28).

<!-- /kb-scope -->

- Hugging Face: `Qwen/Qwen3.5-397B-A17B-FP8` @ ea5b4f8 (config.json, README.md); API `gated: false`, last modified 2026-04-24.
- Hugging Face: `Qwen/Qwen3.5-397B-A17B` @ 8472618112abcbd45acbcdc58436aff4233c23f7 (`config.json`: `Qwen3_5MoeForConditionalGeneration`, `text_config.dtype` bfloat16, no `quantization_config`; Apache-2.0, API `gated: false`), retrieved 2026-12-03; the unquantized checkpoint, listed as an alias only.
- Docker Hub tags (checked 2026-11-24): `vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0`, `vllm/vllm-torchtpu:v0.29.0`, `vllm/vllm-tpu:nightly-20260626-c539adc-cc79815`.

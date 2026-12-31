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
entry: golden-config-deepseek-v4-flash
keyword: golden-config-deepseek-v4-flash
url: "not applicable -- see Sources"
authority: first-party-verified
retrieved: 2026-11-24
source_updated: 2026-11-04
generator: authored
model:
  hf_id: deepseek-ai/DeepSeek-V4-Flash
  hf_revision: 60d8d70770c6776ff598c94bb586a859a38244f1
  family: deepseek
  license: mit
  gated: false
  aliases:
  - deepseek-ai/DeepSeek-V4-Flash-0731
  - DeepSeek-V4-Flash
  - deepseek-v4-flash-0731
  - dsv4-flash
  version: '4'
  size: 284B-A13B
architecture:
  kind: moe
  layers: 43
  hidden: 4096
  attention: {type: csa_hca, q_heads: 64, kv_heads: 1, head_dim: 512, sliding_window: 128}
  # Counts over config.json `compress_ratios`, which has 44 entries for 43
  # layers; config.json does not label the extra entry.
  layer_mix: {compress_ratio_4: 21, compress_ratio_128: 20, compress_ratio_0: 3}
  moe: {experts: 256, per_token: 6, shared_expert: true, expert_ffn: 2048}
  special: [hybrid_compressed_attention, sparse_attention_indexer, sliding_window, mhc_hyper_connections, hash_layers, mtp_1_layer, low_rank_q_and_o, yarn_rope]
  params: {total: 284B, active: 13B}
  context: 1048576
  quant: {method: fp8, fmt: e4m3, block: [128, 128], activation: dynamic, scale_fmt: ue8m0, expert_dtype: fp4}
---

# Golden configs: DeepSeek-V4-Flash

<!-- kb-scope kind=measured_result model_ids=deepseek-ai/DeepSeek-V4-Flash,deepseek-ai/DeepSeek-V4-Flash-0731 tpu_gen=tpu7x engine=vllm-torchtpu -->

Published serving configs for DeepSeek-V4-Flash on TPU v7x (one host, 4
chips) with the vLLM-TorchTPU backend: one vllm-torchtpu CI baseline and one
tpu-recipes recipe. Both measure one 8k/1k throughput burst.

<!-- kb-scope-generic
Serving configs for this model (MoE, hybrid compressed sparse attention, FP8
weights with FP4 experts). This page may hold only some of its configs, or none.
-->

<!-- /kb-scope -->

## Model

| Field | Value |
| :--- | :--- |
| HF id (page) | `deepseek-ai/DeepSeek-V4-Flash` @ `60d8d70` (preview release, not gated, MIT) |
| HF id (official release) | `deepseek-ai/DeepSeek-V4-Flash-0731` @ `7872f01` (not gated, MIT) |
| Kind | MoE, 256 routed experts, top-6, 1 shared expert, expert FFN 2048 |
| Layers / hidden | 43 / 4096 |
| Attention | Hybrid CSA + HCA (card); 64 query heads, 1 KV head, head dim 512, sliding window 128, q/o LoRA rank 1024 |
| Layer mix | `compress_ratios`: 21 x 4, 20 x 128, 3 x 0 (44 entries) |
| Other blocks | sparse-attention indexer (64 heads, top-512), mHC (`hc_mult` 4), 3 hash layers, 1 MTP layer, YaRN RoPE (factor 16) |
| Params | 284B total, 13B active (card) |
| Context | 1,048,576 (`max_position_embeddings`) |
| Weights | FP8 e4m3, 128x128 blocks, dynamic activations, ue8m0 scales; MoE experts FP4 (card: "FP4 + FP8 Mixed") |

- The official release `DeepSeek-V4-Flash-0731` "supersed[es] the preview
  version" and "comes with a speculative decoding module attached" (its card).
  Its config.json adds `dspark_*` keys and two more `compress_ratios` entries
  (46).

<!-- kb-scope kind=measured_result model_ids=deepseek-ai/DeepSeek-V4-Flash,deepseek-ai/DeepSeek-V4-Flash-0731 tpu_gen=tpu7x engine=vllm-torchtpu -->

- Neither CI nor tpu-recipes enables speculative decoding.

<!-- kb-scope-generic
- Whether a config enables speculative decoding is in its engine args.
-->

<!-- /kb-scope -->

- Links:
  [card @60d8d70](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/README.md),
  [config.json @60d8d70](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json),
  [0731 card @7872f01](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/7872f01b1d1fe23eabc4c98b48bffcef5a386062/README.md),
  [0731 config.json @7872f01](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/7872f01b1d1fe23eabc4c98b48bffcef5a386062/config.json),
  [technical report](https://arxiv.org/abs/2606.19348).
- KB page on the architecture (torchtitan, GPU-only there):
  `index.py get kb-torchtitan-doc-concepts-deepseek-v4-model`.

## Prerequisites

<!-- kb-scope kind=recipe model_ids=deepseek-ai/DeepSeek-V4-Flash,deepseek-ai/DeepSeek-V4-Flash-0731 tpu_gen=tpu7x engine=vllm-torchtpu -->

- One TPU v7x host, topology 2x2x1 (4 chips, 8 devices; `tpu7x-standard-4t`).
  See `index.py get hw-tpu-7x`, `index.py get vllm-torchtpu-tpu-setup` (TPU
  VM) or `index.py get tpus-in-gke` (GKE).

<!-- kb-scope-generic
- A TPU slice sized for the config you run (each config block states its slice).
  See `index.py get hw-tpu-7x`, `index.py get vllm-torchtpu-tpu-setup` (TPU
  VM) or `index.py get tpus-in-gke` (GKE).
-->

<!-- /kb-scope -->

- Docker and the `vllm/vllm-torchtpu` image: `index.py get vllm-torchtpu-docker`.
- No HF token: both checkpoints are not gated (HF API, 2026-11-24).
- Disk for the checkpoint and caches: tpu-recipes requests a 500Gi volume. <!-- kb-scope kind=measured_result model_ids=deepseek-ai/DeepSeek-V4-Flash,deepseek-ai/DeepSeek-V4-Flash-0731 tpu_gen=tpu7x engine=vllm-torchtpu knowledge_date=2026-11-04 -->
- Background: `index.py get vllm-torchtpu-quantization` (`deepseek_v4_fp8`,
  `MOE_REQUANTIZE_*`), `index.py get vllm-torchtpu-benchmarking`
  (`run_benchmarks.sh`), `index.py get vllm-torchtpu-v7x-recipes`.

## Configs

### v7x 2x2x1 (4 chips, 8 devices, 1 host): vllm-torchtpu, TP1 DP8 EP (CI baseline)

```yaml
id: dsv4-flash-tpu7x4-vtt-tp1dp8ep-ci
slice: {chip_gen: tpu7x, topology: 2x2x1, chips: 4, devices: 8, hosts: 1}
backend: vllm-torchtpu
scope: {kind: golden_config, model_family: deepseek, model_ids: [deepseek-ai/DeepSeek-V4-Flash-0731], tpu_gen: [tpu7x], engine: [vllm-torchtpu], knowledge_date: '2026-09-13'}
completeness: full
image: vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0
hf_id: deepseek-ai/DeepSeek-V4-Flash-0731
required:
  quantization: deepseek_v4_fp8
  env:
    NEW_MODEL_DESIGN: '1'
    MODEL_IMPL_TYPE: vllm
    MOE_REQUANTIZE_WEIGHT_DTYPE: fp4
    MOE_REQUANTIZE_BLOCK_SIZE: '512'
    TPU_ROPE_CACHE_ROW_MAJOR: '1'
    TPU_MOE_HASH_TABLE_ROW_MAJOR: '1'
    VLLM_USE_BREAKABLE_CUDAGRAPH: '0'
    VLLM_USE_AOT_COMPILE: '0'
    VLLM_NO_USAGE_STATS: '1'
    VLLM_ENGINE_READY_TIMEOUT_S: '7200'
    TPU_DSV4_HONOR_CONTINUE_FINAL_MESSAGE: '1'
    PYTHONUNBUFFERED: '1'
  args:
  - --trust-remote-code
tunable:
  tp: 1
  dp: 8
  ep: true
  api_server_count: 1
  kv_cache_dtype: fp8_e4m3
  attention_backend: CUSTOM
  max_model_len: 9216
  max_num_batched_tokens: 1024
  max_num_seqs: 256
  gpu_memory_utilization: 0.9
  async_scheduling: true
  prefix_caching: false
  args:
  - --generation-config=vllm
  - --override-generation-config={"do_sample":false,"temperature":0.0,"model":"deepseek-ai/DeepSeek-V4-Flash-0731"}
runnable_as_written: 'yes'
verification_state: source-checked
recommended_for:
- default
basis: only-option
basis_detail: The only config for the -0731 checkpoint (the official release) on TPU7x 2x2x1.
source:
  kind: ci-baseline
  repo: vllm-project/vllm-torchtpu
  sha: ec99d51
  config: scripts/vllm/benchmarking/configs/deepseek-v4-flash-dp8-ep.sh
  results: scripts/vllm/benchmarking/baselines/perf/deepseek-v4-flash-dp8-ep.baseline.json
  launcher: scripts/vllm/benchmarking/run_benchmarks.sh (start_vllm_server, run_benchmark_once)
  settings_read_at: 7de7a3f5e (config, run_benchmarks.sh and .buildkite/pipeline_perf.yml at the measured
    commit)
  measured_at_commit: 7de7a3f5e
  measured_date: 2026-09-13
measurement_caveats:
- 'No effective concurrency cap: --max-concurrency 2048 equals --num-prompts 2048, so all prompts arrive
  at once against --max-num-seqs 256. Output tok/s is saturated throughput; TPOT is measured on a saturated
  server; TTFT is not recorded in the baseline.'
- 'CI baseline: a regression threshold from an image CI built from the repo, not a curated result. One
  measured run, no warmup run (BENCHMARK_WARMUP_RUNS is not set for this pipeline step).'
- measured_at_commit is the commit that last wrote the baseline JSON (7de7a3f5e, 2026-09-13, which also
  moved the model to the -0731 checkpoint); the repo does not record the build commit of the run itself.
- 'Image: no public image exists for 7de7a3f5e (public vllm/vllm-torchtpu tags start 2026-10-14). The
  Run-it uses the nightly built from ec99d51, the commit of the config file; the numbers came from a CI
  build of the measured commit. To match, build an image from 7de7a3f5e.'
- 'Settings are those at the measured commit 7de7a3f5e. Changes up to ec99d51, none of which changes the
  effective serve command: (1) --api-server-count=1 moved from the config''s EXTRA_SERVE_ARGS into run_benchmarks.sh,
  added there for every DP>1 config, in 4a0bf211c9 (2026-09-23); (2) CAPTURE_PROFILE=1 (default), USE_PHASED_PROFILER
  and PROFILE_GCS_BASE added to the config in 23701f8e07 (2026-09-22); at ec99d51 these make run_benchmarks.sh
  add --profiler-config.profiler torch, --profiler-config.torch_profiler_dir <results>/profile and --profiler-config.ignore_frontend
  true, and run_benchmark_once profiles in an extra run after the measured one; the nightly enables it
  Mon/Wed/Fri only; (3) the license header was added in 83702a31ad (2026-10-19).'
- At 7de7a3f5e the config set no CAPTURE_PROFILE and the nightly step (.buildkite/pipeline_perf.yml) set
  only TPU_ACCELERATOR_TYPE and VLLM_ENGINE_READY_TIMEOUT_S=7200, so the measured run had no profiler
  and no warmup run. The step at ec99d51 moved to a kube pod and adds TMPDIR=/dev/shm and RAY_TMPDIR=/tmp
  (CI storage settings, not in the Run-it).
- 'docs/deployment/v7x_recipes.md (DeepSeek-V4-Flash section) disagrees with this config, which wins:
  it serves deepseek-ai/DeepSeek-V4-Flash (preview) instead of -0731; omits NEW_MODEL_DESIGN, MODEL_IMPL_TYPE,
  VLLM_USE_BREAKABLE_CUDAGRAPH, VLLM_USE_AOT_COMPILE, VLLM_NO_USAGE_STATS, VLLM_ENGINE_READY_TIMEOUT_S
  and TPU_DSV4_HONOR_CONTINUE_FINAL_MESSAGE; omits --attention-backend CUSTOM and --api-server-count=1;
  its client has no --max-concurrency, --temperature, --seed or --random-range-ratio and adds --skip-chat-template.
  The doc has no numbers.'
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e NEW_MODEL_DESIGN=1 \
  -e MODEL_IMPL_TYPE=vllm \
  -e MOE_REQUANTIZE_WEIGHT_DTYPE=fp4 \
  -e MOE_REQUANTIZE_BLOCK_SIZE=512 \
  -e TPU_ROPE_CACHE_ROW_MAJOR=1 \
  -e TPU_MOE_HASH_TABLE_ROW_MAJOR=1 \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
  -e VLLM_USE_AOT_COMPILE=0 \
  -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e TPU_DSV4_HONOR_CONTINUE_FINAL_MESSAGE=1 \
  -e PYTHONUNBUFFERED=1 \
  vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0 \
  vllm serve deepseek-ai/DeepSeek-V4-Flash-0731 \
    --quantization=deepseek_v4_fp8 \
    --tensor-parallel-size=1 \
    --data-parallel-size=8 \
    --enable-expert-parallel \
    --api-server-count=1 \
    --kv-cache-dtype=fp8_e4m3 \
    --attention-backend=CUSTOM \
    --max-model-len=9216 \
    --max-num-batched-tokens=1024 \
    --max-num-seqs=256 \
    --gpu-memory-utilization=0.9 \
    --async-scheduling \
    --no-enable-prefix-caching \
    --trust-remote-code \
    --generation-config=vllm \
    '--override-generation-config={"do_sample":false,"temperature":0.0,"model":"deepseek-ai/DeepSeek-V4-Flash-0731"}' \
    --port 8000
```

- The CI first-start window is long: the config waits up to 120 min for
  `/health` (`SERVER_READY_WAIT_MIN=120`).

```yaml
workload: {tool: vllm bench serve, dataset: random, isl: 8192, osl: 1024, range_ratio: 0.0,
           num_prompts: 2048, concurrency: [2048], request_rate: inf, ignore_eos: true,
           temperature: 0, seed: 42, warmup_runs: 0}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | Total tok/s (4 chips) | Total per chip | Median TPOT (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8k/1k | 2048 (= all 2048 prompts) | 5,709 | 1,427 | 51,378 | 12,844 | 147.88 |

CI baseline, vllm-project/vllm-torchtpu@ec99d51; baseline written at
7de7a3f5e (2026-09-13); single run; 2048 of 2048 requests completed; total
tok/s 51,378.

### v7x 2x2x1 (4 chips, 8 devices, 1 host): vllm-torchtpu, TP1 DP8 EP (tpu-recipes)

```yaml
id: dsv4-flash-tpu7x4-vtt-tp1dp8ep-recipe
slice: {chip_gen: tpu7x, topology: 2x2x1, chips: 4, devices: 8, hosts: 1}
backend: vllm-torchtpu
scope: {kind: golden_config, model_family: deepseek, model_ids: [deepseek-ai/DeepSeek-V4-Flash], tpu_gen: [tpu7x], engine: [vllm-torchtpu], knowledge_date: '2026-11-04'}
completeness: full
image: vllm/vllm-torchtpu:v0.29.0
required:
  quantization: deepseek_v4_fp8
  env:
    MOE_REQUANTIZE_WEIGHT_DTYPE: fp4
    MOE_REQUANTIZE_BLOCK_SIZE: '512'
    TPU_ROPE_CACHE_ROW_MAJOR: '1'
    TPU_MOE_HASH_TABLE_ROW_MAJOR: '1'
    TORCH_DIST_TIMEOUT: '1200'
    VLLM_RPC_TIMEOUT: '1200000'
    VLLM_SHM_BROADCAST_TIMEOUT_S: '1200'
    VLLM_ENGINE_ITERATION_TIMEOUT_S: '1200'
    VLLM_ENGINE_READY_TIMEOUT_S: '3600'
  args:
  - --trust-remote-code
tunable:
  tp: 1
  dp: 8
  ep: true
  kv_cache_dtype: fp8_e4m3
  max_model_len: 9216
  max_num_batched_tokens: 1024
  max_num_seqs: 256
  gpu_memory_utilization: 0.9
  async_scheduling: true
  prefix_caching: false
  args:
  - --served-model-name=deepseek-ai/DeepSeek-V4-Flash
  - --host=0.0.0.0
  - --generation-config=vllm
  - '--override-generation-config={"do_sample": false, "temperature": 0.0, "model": "deepseek-ai/DeepSeek-V4-Flash"}'
runnable_as_written: 'yes'
verification_state: source-checked
recommended_for:
- default
basis: only-option
basis_detail: The only config for the preview checkpoint on TPU7x 2x2x1.
source:
  kind: published-recipe
  repo: AI-Hypercomputer/tpu-recipes
  sha: 09a37a1
  path: inference/ironwood/vLLM/vLLM-TorchTPU/DeepSeek-V4-Flash
  config: inference/ironwood/vLLM/vLLM-TorchTPU/DeepSeek-V4-Flash/deepseek_v4_flash-server.yaml
  results: inference/ironwood/vLLM/vLLM-TorchTPU/DeepSeek-V4-Flash/README.md (Example Benchmark Output)
  measured_at_commit: not stated (recipe added in 2f5c3b1)
  measured_date: not stated (recipe committed 2026-11-04)
measurement_caveats:
- 'No concurrency cap: the client sets no --max-concurrency, so all 2048 prompts are sent at once (the
  output reports peak concurrent requests 2048) against --max-num-seqs 256. Output tok/s is saturated
  throughput. Mean TTFT 173,418 ms (P99 341,179 ms) is waiting time, so latency is not shown.'
- The README presents the numbers as output the client 'will print a table resembling'; it gives no measured
  date, commit or run count. Treated as one run.
- 'Not in the Run-it: the GKE manifest''s /data volume settings (--download-dir=/data, HF_HOME, TMPDIR,
  VLLM_CACHE_ROOT, TORCHINDUCTOR_CACHE_DIR under /data, a 500Gi PVC) and the HF token secret. With docker,
  mount a large disk and set these yourself.'
- The recipe does not set --attention-backend, --api-server-count or the CI env vars NEW_MODEL_DESIGN,
  MODEL_IMPL_TYPE, VLLM_USE_BREAKABLE_CUDAGRAPH, VLLM_USE_AOT_COMPILE; it runs the preview checkpoint
  on image v0.29.0. Its settings and numbers are its own, not the CI config's.
- The README's prerequisites ask for an HF token with access to the model; the HF API reports the model
  as not gated (2026-11-24).
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e MOE_REQUANTIZE_WEIGHT_DTYPE=fp4 \
  -e MOE_REQUANTIZE_BLOCK_SIZE=512 \
  -e TPU_ROPE_CACHE_ROW_MAJOR=1 \
  -e TPU_MOE_HASH_TABLE_ROW_MAJOR=1 \
  -e TORCH_DIST_TIMEOUT=1200 \
  -e VLLM_RPC_TIMEOUT=1200000 \
  -e VLLM_SHM_BROADCAST_TIMEOUT_S=1200 \
  -e VLLM_ENGINE_ITERATION_TIMEOUT_S=1200 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  vllm/vllm-torchtpu:v0.29.0 \
  vllm serve deepseek-ai/DeepSeek-V4-Flash \
    --quantization=deepseek_v4_fp8 \
    --tensor-parallel-size=1 \
    --data-parallel-size=8 \
    --enable-expert-parallel \
    --kv-cache-dtype=fp8_e4m3 \
    --max-model-len=9216 \
    --max-num-batched-tokens=1024 \
    --max-num-seqs=256 \
    --gpu-memory-utilization=0.9 \
    --async-scheduling \
    --no-enable-prefix-caching \
    --trust-remote-code \
    --served-model-name=deepseek-ai/DeepSeek-V4-Flash \
    --host=0.0.0.0 \
    --generation-config=vllm \
    '--override-generation-config={"do_sample": false, "temperature": 0.0, "model": "deepseek-ai/DeepSeek-V4-Flash"}' \
    --port 8000
```

```yaml
workload: {tool: vllm bench serve, dataset: random, isl: 8192, osl: 1024, range_ratio: not set (client default),
           num_prompts: 2048, concurrency: unbounded, ignore_eos: true, skip_chat_template: true}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | Total tok/s (4 chips) | Total per chip |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 8k/1k | unbounded (2048 prompts) | 5,381 | 1,345 | 48,429 | 12,107 |

Published recipe, AI-Hypercomputer/tpu-recipes@09a37a1 (recipe added
2f5c3b1, 2026-11-04); image `v0.29.0`; one run as printed; 2048 of 2048
requests completed; 16,777,216 input tokens (= 2048 x 8192, so prompt lengths
were fixed); total tok/s 48,429.

## Which config for which use case

<!-- kb-scope kind=measured_result model_ids=deepseek-ai/DeepSeek-V4-Flash,deepseek-ai/DeepSeek-V4-Flash-0731 tpu_gen=tpu7x engine=vllm-torchtpu -->

No ranking: the two configs come from different sources, run different
checkpoints (`-0731` vs the preview) and images, so the ranking rules allow no
comparison.

<!-- kb-scope-generic
No ranking is possible from the configs on this page.
-->

<!-- /kb-scope -->

## Metrics

- Output tok/s: `output_token_throughput` from `vllm bench serve` (CI: the
  baseline JSON; tpu-recipes: "Output token throughput (tok/s)" in the
  printed result). Whole slice.

<!-- kb-scope kind=recipe model_ids=deepseek-ai/DeepSeek-V4-Flash,deepseek-ai/DeepSeek-V4-Flash-0731 tpu_gen=tpu7x engine=vllm-torchtpu -->

- Per chip: output tok/s / 4 chips.

<!-- kb-scope-generic
- Per chip: output tok/s / the slice's chips.
-->

<!-- /kb-scope -->

- Median TPOT (ms): `median_tpot_ms` in the CI baseline JSON (time per output
  token, excluding the first).
- Total tok/s (notes only): `total_token_throughput`, input plus output tokens
  per second.

## Sources

Retrieved 2026-11-24.

<!-- kb-scope kind=measured_result model_ids=deepseek-ai/DeepSeek-V4-Flash,deepseek-ai/DeepSeek-V4-Flash-0731 tpu_gen=tpu7x engine=vllm-torchtpu knowledge_date=2026-09-13 -->

- vllm-torchtpu CI (CI baseline), `vllm-project/vllm-torchtpu@ec99d51`:
  - [`scripts/vllm/benchmarking/configs/deepseek-v4-flash-dp8-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmarking/configs/deepseek-v4-flash-dp8-ep.sh)
  - [`scripts/vllm/benchmarking/baselines/perf/deepseek-v4-flash-dp8-ep.baseline.json`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmarking/baselines/perf/deepseek-v4-flash-dp8-ep.baseline.json)
    (last changed in [7de7a3f5e](https://github.com/vllm-project/vllm-torchtpu/commit/7de7a3f5e1), 2026-09-13)
  - [`scripts/vllm/benchmarking/run_benchmarks.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmarking/run_benchmarks.sh)
    (`start_vllm_server`, `run_benchmark_once`)
  - [`.buildkite/pipeline_perf.yml`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/.buildkite/pipeline_perf.yml)
    (nightly step on `tpu7x-standard-4t/2x2x1`) and
    [`.buildkite/kubernetes/benchmark_with_profile.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/.buildkite/kubernetes/benchmark_with_profile.sh)
- The CI config's settings, read at the measured commit
  `vllm-project/vllm-torchtpu@7de7a3f5e1`:
  [`configs/deepseek-v4-flash-dp8-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/7de7a3f5e1/scripts/vllm/benchmarking/configs/deepseek-v4-flash-dp8-ep.sh),
  [`run_benchmarks.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/7de7a3f5e1/scripts/vllm/benchmarking/run_benchmarks.sh),
  [`.buildkite/pipeline_perf.yml`](https://github.com/vllm-project/vllm-torchtpu/blob/7de7a3f5e1/.buildkite/pipeline_perf.yml).
- Docker Hub: `vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0` exists (2026-11-24).

<!-- kb-scope-generic
- vllm-torchtpu CI harness, `vllm-project/vllm-torchtpu@ec99d51`:
  - [`scripts/vllm/benchmarking/run_benchmarks.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmarking/run_benchmarks.sh)
    (`start_vllm_server`, `run_benchmark_once`)
-->

<!-- /kb-scope -->

<!-- kb-scope kind=measured_result model_ids=deepseek-ai/DeepSeek-V4-Flash,deepseek-ai/DeepSeek-V4-Flash-0731 tpu_gen=tpu7x engine=vllm-torchtpu knowledge_date=2026-11-04 -->

- vllm-torchtpu doc (published recipe, doc; no numbers):
  [`docs/deployment/v7x_recipes.md`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/docs/deployment/v7x_recipes.md),
  DeepSeek-V4-Flash section (added in b185118d8d, 2026-11-03).
- tpu-recipes (published recipe), `AI-Hypercomputer/tpu-recipes@09a37a1`:
  [`inference/ironwood/vLLM/vLLM-TorchTPU/DeepSeek-V4-Flash/`](https://github.com/AI-Hypercomputer/tpu-recipes/tree/09a37a1d71102be1978f57a24ecd8ebe5a5aa272/inference/ironwood/vLLM/vLLM-TorchTPU/DeepSeek-V4-Flash)
  (`README.md`, `deepseek_v4_flash-server.yaml`).

<!-- /kb-scope -->

- Hugging Face API (`https://huggingface.co/api/models/<id>`):
  `deepseek-ai/DeepSeek-V4-Flash` sha `60d8d70770c6776ff598c94bb586a859a38244f1`,
  `deepseek-ai/DeepSeek-V4-Flash-0731` sha `7872f01b1d1fe23eabc4c98b48bffcef5a386062`;
  both `gated: false`, license MIT.
<!-- kb-scope kind=measured_result model_ids=deepseek-ai/DeepSeek-V4-Flash,deepseek-ai/DeepSeek-V4-Flash-0731 tpu_gen=tpu7x engine=vllm-torchtpu knowledge_date=2026-11-04 -->

- Docker Hub: `vllm/vllm-torchtpu:v0.29.0` exists (2026-11-24).

<!-- /kb-scope -->

<!-- kb-scope kind=recipe model_ids=deepseek-ai/DeepSeek-V4-Pro tpu_gen=tpu7x engine=vllm-torchtpu -->

- Related model, not covered on this page: DeepSeek-V4-Pro
  (`deepseek-ai/DeepSeek-V4-Pro-0813`) has a multi-host CI baseline on v7x
  2x2x2 (8 chips, 2 hosts), TP1 DP16 EP, in the same repo:
  `scripts/vllm/benchmarking/configs/deepseek-v4-pro-dp16-ep.sh` and
  `baselines/perf/deepseek-v4-pro-dp16-ep.baseline.json`.

<!-- /kb-scope -->

- Release date: neither card states one (`deepseek-ai/DeepSeek-V4-Flash` @ 60d8d70, `-0731` @ 7872f01, checked 2026-12-08), so `release_date` is left out.

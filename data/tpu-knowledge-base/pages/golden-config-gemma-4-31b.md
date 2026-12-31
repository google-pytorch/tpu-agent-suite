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
entry: golden-config-gemma-4-31b
keyword: golden-config-gemma-4-31b
url: "not applicable -- see Sources"
authority: first-party-verified
retrieved: 2026-11-24
source_updated: 2026-11-24
generator: authored
model:
  hf_id: google/gemma-4-31B-it
  hf_revision: 842da3794eaa0b77d5f08bae87a17459d91ff475
  family: gemma
  license: apache-2.0
  gated: false
  aliases:
  - RedHatAI/gemma-4-31B-it-FP8-Dynamic
  - gemma-4-31B-it
  - gemma-4-31b
  - gemma4-31b
  - gemma-4-31b-fp8
  version: '4'
  size: 31B
architecture:
  kind: dense
  layers: 60
  hidden: 5376
  attention: {type: gqa, q_heads: 32, kv_heads: 16, head_dim: 256, sliding_window: 1024}
  layer_mix: {sliding_attention: 50, full_attention: 10}   # every 6th layer is full attention
  global_attention: {kv_heads: 4, head_dim: 512, k_eq_v: true}
  special: [vision_tower, sliding_window, global_attention_shared_kv, final_logit_softcapping]
  params: {total: 30.7B}
  context: 262144
---

# Golden configs: Gemma-4-31B-it

<!-- kb-scope kind=measured_result model_ids=google/gemma-4-31B-it tpu_gen=tpu7x,v6e engine=vllm-torchtpu,tpu-inference knowledge_date=2026-08-14 -->

Serving configs for Gemma-4-31B-it (dense, sliding-window plus global
attention, vision tower) on TPU7x and v6e, from the vllm-torchtpu CI and
tpu-recipes. Only the CI config has measured numbers.

<!-- kb-scope-generic
Serving configs for this model (dense, sliding-window plus global attention,
vision tower). This page may hold only some of its configs, or none.
-->

<!-- /kb-scope -->

## Model

| Property | Value |
| :--- | :--- |
| Kind | Dense decoder, `Gemma4ForConditionalGeneration` (text + vision) |
| Layers | 60: 50 sliding-window, 10 full (global) attention, every 6th layer global |
| Hidden size / FFN | 5376 / 21504 |
| Sliding layers | 32 query heads, 16 KV heads, head dim 256, window 1024 |
| Global layers | 32 query heads, 4 KV heads, head dim 512, `attention_k_eq_v: true` |
| Context | 262,144 (`max_position_embeddings`) |
| Vocabulary | 262,144 |
| Vision tower | 27 layers, hidden 1152 (`vision_config`) |
| Parameters | 30.7B total; vision encoder ~550M (model card) |
| Weights | bfloat16 (`dtype`) |

- Card: [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/README.md).
- Config at the pinned revision: [config.json@842da37](https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/config.json).
- Technical report: [arXiv 2607.02770](https://arxiv.org/abs/2607.02770).
- FP8 checkpoint used by the CI config: [RedHatAI/gemma-4-31B-it-FP8-dynamic@d4ab4f5](https://huggingface.co/RedHatAI/gemma-4-31B-it-FP8-dynamic/blob/d4ab4f579dd3516f97d8a6a4c98d0653480bad15/config.json).
  It is `compressed-tensors`, FP8 weights (per channel, static) and FP8 activations (per token, dynamic) on `Linear` layers; the vision tower, `lm_head` and embeddings stay unquantized.
- Why the 4 global KV heads limit TP: `index.py get gemma-4-serving`. The config itself: `index.py get gemma-4-31b-it-config`.

## Prerequisites

<!-- kb-scope kind=recipe model_ids=google/gemma-4-31B-it tpu_gen=tpu7x,v6e -->

- A TPU7x 2x2x1 slice (4 chips, 8 devices, 1 host), or a v6e 2x4 slice (8 chips, 1 host).
  Chips: `index.py get hw-tpu-7x`, `index.py get hw-tpu-v6e`.
  GKE: `index.py get tpus-in-gke`. TPU VM: `index.py get tpu-vm-guide`.

<!-- kb-scope-generic
- A TPU slice sized for the config you run (each config block states its slice).
  Chips: `index.py get hw-tpu-7x`, `index.py get hw-tpu-v6e`.
  GKE: `index.py get tpus-in-gke`. TPU VM: `index.py get tpu-vm-guide`.
-->

<!-- /kb-scope -->

- Docker on the TPU host. vllm-torchtpu images: `index.py get vllm-torchtpu-docker`. tpu-inference: `index.py get tpu-inference`.
- No HF token: the model is not gated (`gated: false` on the HF API). Both tpu-recipes still pass one.

## Configs

### TPU7x 2x2x1 (4 chips, 8 devices, 1 host): vllm-torchtpu, TP2 x DP4, FP8 checkpoint

```yaml
id: g4-31b-tpu7x4-vtt-fp8-tp2dp4-mm
slice: {chip_gen: tpu7x, topology: 2x2x1, chips: 4, devices: 8, hosts: 1}
backend: vllm-torchtpu
scope: {kind: golden_config, model_family: gemma, model_ids: [google/gemma-4-31B-it, RedHatAI/gemma-4-31B-it-FP8-Dynamic], tpu_gen: [tpu7x], engine: [vllm-torchtpu], knowledge_date: '2026-08-14'}
completeness: full
image: vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0
hf_id: RedHatAI/gemma-4-31B-it-FP8-Dynamic
required:
  env:
    VLLM_ENGINE_READY_TIMEOUT_S: '1800'
    PYTHONUNBUFFERED: '1'
  args:
  - --block-size=256
  - --max-num-seqs=512
  - --mm-processor-kwargs={"size":{"longest_edge":262144,"shortest_edge":3136}}
  - --disable-chunked-mm-input
  - --additional_config={"mm-encoder-tp-mode":"data"}
  - --compilation-config={"cudagraph_mm_encoder":true}
tunable:
  tp: 2
  dp: 4
  api_server_count: 1
  kv_cache_dtype: fp8
  attention_backend: CUSTOM
  max_model_len: 16384
  max_num_batched_tokens: 8192
  max_num_seqs: 512
  gpu_memory_utilization: 0.9
  async_scheduling: true
  prefix_caching: false
runnable_as_written: 'yes'
verification_state: source-checked
recommended_for:
- default
basis: only-option
basis_detail: The only vllm-torchtpu config for the FP8 checkpoint on TPU7x 2x2x1.
source:
  kind: ci-baseline
  repo: vllm-project/vllm-torchtpu
  sha: ec99d51
  settings_read_at: ef505510c (config, run_benchmarks.sh and .buildkite/pipeline_perf.yml at the measured
    commit)
  config: scripts/vllm/benchmarking/configs/gemma-4-31b-fp8-dp4-tp2-multimodal.sh
  harness: scripts/vllm/benchmarking/run_benchmarks.sh
  results: scripts/vllm/benchmarking/baselines/perf/gemma-4-31b-fp8-dp4-tp2-multimodal.baseline.json
  measured_at_commit: ef505510c
  measured_date: 2026-08-14
measurement_caveats:
- Settings are the config and run_benchmarks.sh at the measured commit ef505510c. The baseline JSON is
  unchanged since then.
- CI regression baseline, built by CI from the measured commit; no public image exists for ef505510c.
  The image above is the public nightly of ec99d51 (HEAD), a later build than the one measured.
- 'HEAD (ec99d51) differs: max-num-seqs 512->128 (3b91430, 2026-10-23); encoder_cudagraph_max_* added
  (186da87, 2026-08-19). HEAD''s harness also adds --api-server-count=1 for DP>1. bd01782 (2026-08-18)
  changed only EVAL_TOLERANCE (accuracy gate, 0.02->0.03), no serve or client setting.'
- The ef505510c server command passes --max-num-seqs=512 twice (harness default, then EXTRA_SERVE_ARGS);
  the Run-it keeps both.
- The server has the vision tower on; the benchmark sends text only (random dataset).
- The CI does not pin a checkpoint revision. d4ab4f5 is the revision at retrieval (last modified 2026-08-13,
  before the measurement). HF now redirects the CI's id to RedHatAI/gemma-4-31B-it-FP8-dynamic.
- '--api-server-count=1 is added for the HEAD image: it was not in the measured command. From 4a0bf21
  (2026-09-23) the harness adds it for every DP>1 config, so that the per-rank API frontends don''t race
  at startup.'
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  -e PYTHONUNBUFFERED=1 \
  vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0 \
  vllm serve RedHatAI/gemma-4-31B-it-FP8-Dynamic \
    --tensor-parallel-size=2 \
    --data-parallel-size=4 \
    --api-server-count=1 \
    --kv-cache-dtype=fp8 \
    --attention-backend=CUSTOM \
    --max-model-len=16384 \
    --max-num-batched-tokens=8192 \
    --max-num-seqs=512 \
    --gpu-memory-utilization=0.9 \
    --async-scheduling \
    --no-enable-prefix-caching \
    --block-size=256 \
    --max-num-seqs=512 \
    '--mm-processor-kwargs={"size":{"longest_edge":262144,"shortest_edge":3136}}' \
    --disable-chunked-mm-input \
    '--additional_config={"mm-encoder-tp-mode":"data"}' \
    '--compilation-config={"cudagraph_mm_encoder":true}' \
    --port 8000
```

- No `--quantization` flag: FP8 comes from the checkpoint's `compressed-tensors` config (`QUANTIZATION=""` in the CI config).
- The JSON arguments are single-quoted here for a shell. The CI harness passes them unquoted through word splitting, which yields the same strings.
- A spec-decoding config for the BF16 model also exists at the same pin: `scripts/vllm/benchmarking/configs/gemma-4-31b-it-mtp.sh` (TP8, MTP draft `google/gemma-4-31B-it-assistant`, `BENCHMARK_MODE="spec_bench"`). It has no checked-in perf baseline, so it is not listed as a config here.

```yaml
workload: {tool: vllm bench serve, dataset: random, isl: 1024, osl: 1024, range_ratio: 0.8, range_ratio_style: symmetric,
           num_prompts: 320, concurrency: [128], request_rate: inf, ignore_eos: true, seed: 42}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip | Total tok/s (4 chips) | Total per chip | Median TPOT (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k/1k | 128 | 6,477 | 1,619 | 12,930 | 3,232 | 15.0 |

CI baseline, measured at ef505510c (2026-08-14), single run; 320 of 320 requests completed. With the symmetric range ratio 0.8, input and output lengths are sampled in [205, 1843] tokens. The pipeline at ef505510c (queue `tpu_v7x_8_queue`) runs one warmup pass before the measured run.

### TPU7x 2x2x1 (4 chips, 8 devices, 1 host): tpu-inference, TP2 x DP4, qwix FP8

```yaml
id: g4-31b-tpu7x4-tpuinf-tp2dp4-qwixfp8
slice: {chip_gen: tpu7x, topology: 2x2x1, chips: 4, devices: 8, hosts: 1}
backend: tpu-inference
scope: {kind: golden_config, model_family: gemma, model_ids: [google/gemma-4-31B-it], tpu_gen: [tpu7x], engine: [tpu-inference]}
completeness: full
image: vllm/vllm-tpu:nightly-20260604-2aaa59e-4f423bd
required:
  env:
    VLLM_ENGINE_READY_TIMEOUT_S: '1800'
    TPU_MULTIPROCESS_DP: '1'
    USE_BATCHED_RPA_KERNEL: '1'
    MODEL_IMPL_TYPE: flax_nnx
    HF_HOME: /data
  args:
  - '--additional-config={"quantization": { "qwix": { "rules": [{ "module_path": ".*", "weight_qtype":
    "float8_e4m3fn", "act_qtype": "float8_e4m3fn"}]}}}'
  - '--limit-mm-per-prompt={"image": 0, "video": 0, "audio": 0}'
  - --block-size=256
tunable:
  tp: 2
  dp: 4
  kv_cache_dtype: fp8
  max_model_len: 1524
  max_num_batched_tokens: 16384
  max_num_seqs: 256
  gpu_memory_utilization: 0.9
  async_scheduling: true
  prefix_caching: false
  args:
  - --host=0.0.0.0
  - --seed=42
runnable_as_written: partial
reason: gemma4-server.yaml:61 sets --max-model-len=1524 (= 1024 + 500), so only the README's 1k/500 workload
  fits. Its 1k/8k and 8k/1k workloads need up to 9216 tokens per request and must be re-tested with a
  larger limit. The manifest also defines no Service, while the README benchmarks against host vllm-service.
verification_state: source-checked
recommended_for: []
source:
  kind: published-recipe
  repo: AI-Hypercomputer/tpu-recipes
  sha: 09a37a1
  path: inference/ironwood/vLLM/Gemma4/gemma4-server.yaml
  readme: inference/ironwood/vLLM/Gemma4/README.md
  last_changed: b3e77ac (2026-06-10)
measurement_caveats:
- No numbers. The README's example output is all xx placeholders.
needs_validation:
- 1k/500 (num_prompts 1280, range ratio 1.0, no concurrency cap) has no published numbers.
- 1k/8k and 8k/1k (num_prompts 320, range ratio 0.8, no concurrency cap) need --max-model-len of at least
  9216, then a run.
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  -e TPU_MULTIPROCESS_DP=1 \
  -e USE_BATCHED_RPA_KERNEL=1 \
  -e MODEL_IMPL_TYPE=flax_nnx \
  -e HF_HOME=/data \
  vllm/vllm-tpu:nightly-20260604-2aaa59e-4f423bd \
  vllm serve google/gemma-4-31B-it \
    --tensor-parallel-size=2 \
    --data-parallel-size=4 \
    --kv-cache-dtype=fp8 \
    --max-model-len=1524 \
    --max-num-batched-tokens=16384 \
    --max-num-seqs=256 \
    --gpu-memory-utilization=0.9 \
    --async-scheduling \
    --no-enable-prefix-caching \
    '--additional-config={"quantization": { "qwix": { "rules": [{ "module_path": ".*", "weight_qtype": "float8_e4m3fn", "act_qtype": "float8_e4m3fn"}]}}}' \
    '--limit-mm-per-prompt={"image": 0, "video": 0, "audio": 0}' \
    --block-size=256 \
    --host=0.0.0.0 \
    --seed=42 \
    --port 8000
```

- The manifest starts `python3 -m vllm.entrypoints.openai.api_server --model=google/gemma-4-31B-it`; the Run-it uses the equivalent `vllm serve`.
- `HF_HOME=/data` is the manifest's PersistentVolumeClaim mount. Mount a host directory there, or the weights download into the container.
- The manifest reads `HF_TOKEN` from a Secret `hf-secret`. The README creates that Secret without `-n gemma4-test`, but the Deployment runs in namespace `gemma4-test`. The model is not gated, so the token can be dropped.
- The README applies `vllm-tpu.yaml`, but the file in the directory is `gemma4-server.yaml`.
- The README's "Min TPUs 1x" row does not match the manifest's TP2 x DP4 on 4 chips.
- The README says standard images need vision-stability env vars (`VLLM_WORKER_MULTIPROC_METHOD=fork`, "etc.") that the `gemma4` image sets. The manifest uses a nightly image and sets none; image inputs are disabled by `--limit-mm-per-prompt`.
- Benchmark client: InferenceX `utils/bench_serving/benchmark_serving.py` at 89ce6098, run from image `vllm/vllm-tpu:gemma4` (not the server's image). It samples lengths in [ratio x len, len]; its default ratio is 1.0. No `--max-concurrency` is passed, so all prompts are sent at once.
- The model id in the README targets the 31B; the README lists Gemma-4-26B-A4B as a variant of the same manifest. That variant is a separate model and is not on this page. <!-- kb-scope kind=recipe model_ids=google/gemma-4-26B-A4B-it -->

### v6e 2x4 (8 chips, 8 devices, 1 host): tpu-inference, TP8, BF16

```yaml
id: g4-31b-v6e8-tpuinf-tp8
slice: {chip_gen: v6e, topology: 2x4, chips: 8, devices: 8, hosts: 1}
backend: tpu-inference
scope: {kind: golden_config, model_family: gemma, model_ids: [google/gemma-4-31B-it], tpu_gen: [v6e], engine: [tpu-inference]}
completeness: full
image: vllm/vllm-tpu:gemma4
required:
  env:
    HF_HOME: /dev/shm
  args:
  - --disable_chunked_mm_input
tunable:
  tp: 8
  max_model_len: 16384
  args:
  - --enable-auto-tool-choice
  - --tool-call-parser=gemma4
runnable_as_written: partial
reason: The image tag `gemma4` is not pinned to a build (last pushed 2026-04-02, digest sha256:f4b0b00bb8cab913050fadc36f85c0e090cb4dacc5f66e1122d1fba7bf28c199
  on 2026-11-24). The README's Docker Compose path passes its args in a VLLM_ARGS env var and sets no
  command, and the source does not show that the image reads VLLM_ARGS.
verification_state: source-checked
recommended_for:
- default
basis: only-option
basis_detail: The only config for this model on v6e.
source:
  kind: published-recipe
  repo: AI-Hypercomputer/tpu-recipes
  sha: 09a37a1
  path: inference/trillium/vLLM/Gemma4/README.md
  compose: inference/trillium/vLLM/Gemma4/docker-compose-gemma4-31B.yml
  last_changed: 1efc3b5 (2026-10-06)
measurement_caveats:
- No numbers. The README gives a smoke benchmark only (vllm bench serve, random 1024/128, 100 prompts,
  no concurrency cap) and no results.
```

```bash
sudo docker run --rm --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
  -e HF_HOME=/dev/shm \
  vllm/vllm-tpu:gemma4 \
  vllm serve google/gemma-4-31B-it \
    --tensor-parallel-size=8 \
    --max-model-len=16384 \
    --disable_chunked_mm_input \
    --enable-auto-tool-choice \
    --tool-call-parser=gemma4 \
    --port 8000
```

- Args are README step 6. The Compose file has the same args minus `--enable-auto-tool-choice --tool-call-parser gemma4`.
- The README's own `docker run` uses `--shm-size 10gb` and the Compose file `shm_size: 16g`; the Run-it uses the generic flags.
- The README exports `HF_TOKEN`; the model is not gated, so it is left out.
- The README says the recipe does not support structured outputs, the reasoning parser or audio input.

## Which config for which use case

<!-- kb-scope kind=measured_result model_ids=google/gemma-4-31B-it tpu_gen=tpu7x,v6e engine=vllm-torchtpu,tpu-inference knowledge_date=2026-08-14 -->

No ranking is possible: only one config has numbers.

<!-- kb-scope-generic
No ranking is possible from the configs on this page.
-->

<!-- /kb-scope -->

## Metrics

- **Output tok/s:** `output_token_throughput` in the CI baseline JSON, written by `vllm bench serve --save-result`, for the whole slice.

<!-- kb-scope kind=recipe model_ids=google/gemma-4-31B-it tpu_gen=tpu7x engine=vllm-torchtpu -->

- **Per chip:** output tok/s for the slice / chips (4).

<!-- kb-scope-generic
- **Per chip:** output tok/s for the slice / chips.
-->

<!-- /kb-scope -->

- **Total tok/s:** `total_token_throughput` (input + output tokens) for the slice.
- **Median TPOT (ms):** `median_tpot_ms`, time per output token after the first.

## Sources

Retrieved 2026-11-24.

<!-- kb-scope kind=recipe model_ids=google/gemma-4-31B-it tpu_gen=tpu7x engine=vllm-torchtpu -->

- vllm-torchtpu @ ec99d51 (2026-11-24):
  - [`scripts/vllm/benchmarking/configs/gemma-4-31b-fp8-dp4-tp2-multimodal.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmarking/configs/gemma-4-31b-fp8-dp4-tp2-multimodal.sh) (last changed 3b91430, 2026-10-23).
  - [`scripts/vllm/benchmarking/baselines/perf/gemma-4-31b-fp8-dp4-tp2-multimodal.baseline.json`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmarking/baselines/perf/gemma-4-31b-fp8-dp4-tp2-multimodal.baseline.json) (added in ef505510c, 2026-08-14; unchanged since).
  - [`scripts/vllm/benchmarking/run_benchmarks.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmarking/run_benchmarks.sh) (server defaults, `start_vllm_server`, `vllm bench serve` arguments).
  - [`.buildkite/pipeline_perf.yml`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/.buildkite/pipeline_perf.yml) (shape `tpu7x-standard-4t/2x2x1`, one warmup run).
  - [`scripts/vllm/benchmarking/configs/gemma-4-31b-it-mtp.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmarking/configs/gemma-4-31b-it-mtp.sh) (spec-decoding config, no perf baseline).
  - Config history: commits ef505510c, 186da87, bd01782, 3b91430 (GitHub commits API).
- vllm-torchtpu @ ef505510c (2026-08-14), the measured commit and the source of the CI config's settings: [`configs/gemma-4-31b-fp8-dp4-tp2-multimodal.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/ef505510c8b2af2fe5ecf359a66b073eda73288e/scripts/vllm/benchmarking/configs/gemma-4-31b-fp8-dp4-tp2-multimodal.sh), [`run_benchmarks.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/ef505510c8b2af2fe5ecf359a66b073eda73288e/scripts/vllm/benchmarking/run_benchmarks.sh), [`.buildkite/pipeline_perf.yml`](https://github.com/vllm-project/vllm-torchtpu/blob/ef505510c8b2af2fe5ecf359a66b073eda73288e/.buildkite/pipeline_perf.yml).

<!-- kb-scope-generic
- vllm-torchtpu @ ec99d51 (2026-11-24):
  - [`scripts/vllm/benchmarking/run_benchmarks.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/scripts/vllm/benchmarking/run_benchmarks.sh) (server defaults, `start_vllm_server`, `vllm bench serve` arguments).
  - [`.buildkite/pipeline_perf.yml`](https://github.com/vllm-project/vllm-torchtpu/blob/ec99d51ad9275b1e26f3a21ca52be083c5ac7987/.buildkite/pipeline_perf.yml) (one warmup run).
-->

<!-- /kb-scope -->

- tpu-recipes @ 09a37a1 (2026-11-23):
  - [`inference/ironwood/vLLM/Gemma4/gemma4-server.yaml`](https://github.com/AI-Hypercomputer/tpu-recipes/blob/09a37a1d71102be1978f57a24ecd8ebe5a5aa272/inference/ironwood/vLLM/Gemma4/gemma4-server.yaml) and [`README.md`](https://github.com/AI-Hypercomputer/tpu-recipes/blob/09a37a1d71102be1978f57a24ecd8ebe5a5aa272/inference/ironwood/vLLM/Gemma4/README.md). <!-- kb-scope kind=recipe model_ids=google/gemma-4-31B-it tpu_gen=tpu7x engine=tpu-inference -->
  - [`inference/trillium/vLLM/Gemma4/README.md`](https://github.com/AI-Hypercomputer/tpu-recipes/blob/09a37a1d71102be1978f57a24ecd8ebe5a5aa272/inference/trillium/vLLM/Gemma4/README.md) and [`docker-compose-gemma4-31B.yml`](https://github.com/AI-Hypercomputer/tpu-recipes/blob/09a37a1d71102be1978f57a24ecd8ebe5a5aa272/inference/trillium/vLLM/Gemma4/docker-compose-gemma4-31B.yml). <!-- kb-scope kind=recipe model_ids=google/gemma-4-31B-it tpu_gen=v6e engine=tpu-inference -->
- InferenceX @ 89ce6098: [`utils/bench_serving/benchmark_serving.py`](https://github.com/SemiAnalysisAI/InferenceX/blob/89ce6098ef2bc4576a735c43f39c7d972b091cfc/utils/bench_serving/benchmark_serving.py) (length sampling, default range ratio), the client the Ironwood recipe runs. <!-- kb-scope kind=recipe model_ids=google/gemma-4-31B-it tpu_gen=tpu7x -->
- Hugging Face: `google/gemma-4-31B-it` @ 842da37 (config.json, README.md); `RedHatAI/gemma-4-31B-it-FP8-dynamic` @ d4ab4f5 (config.json). <!-- kb-scope kind=recipe model_ids=google/gemma-4-31B-it tpu_gen=tpu7x,v6e -->
- Docker Hub tags (2026-11-24): `vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0` (pushed 2026-11-24), `vllm/vllm-tpu:nightly-20260604-2aaa59e-4f423bd` (pushed 2026-06-04), `vllm/vllm-tpu:gemma4` (pushed 2026-04-02). <!-- kb-scope kind=recipe model_ids=google/gemma-4-31B-it tpu_gen=tpu7x,v6e engine=vllm-torchtpu,tpu-inference -->
- Not on this page: Gemma-4-26B-A4B is a separate model with its own recipes and CI configs: tpu-recipes `inference/{ironwood,trillium}/vLLM/vLLM-TorchTPU/Gemma4-26B`, the 26B compose file in `trillium/vLLM/Gemma4`, and vllm-torchtpu `configs/gemma-4-26b-fp8-dp4-tp2-{ep-text,multimodal}.sh`. <!-- kb-scope kind=recipe model_ids=google/gemma-4-26B-A4B-it -->

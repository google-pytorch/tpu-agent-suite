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
entry: golden-config-glm-5-2
keyword: golden-config-glm-5-2
url: "not applicable -- see Sources"
authority: first-party-verified
retrieved: 2026-11-25
source_updated: 2026-11-25
generator: authored
model:
  hf_id: zai-org/GLM-5.2-FP8
  hf_revision: f33c6dc501ee5a2c7e35155653b1b1abbc320951
  family: glm
  license: mit
  gated: false
  aliases:
  - zai-org/GLM-5.2
  - GLM-5.2-FP8
  - GLM-5.2
  - glm5.2
  version: '5.2'
architecture:
  kind: moe
  layers: 78
  hidden: 6144
  attention: {type: mla, q_heads: 64, kv_heads: 64, head_dim: 192, kv_lora_rank: 512, q_lora_rank: 2048}
  moe: {experts: 256, per_token: 8, shared_expert: true, expert_ffn: 2048}
  special: [dsa_sparse_attention_indexer, indexshare, mtp_1_layer]
  params: {total: not stated on the card}
  context: 1048576
  quant: {method: fp8, fmt: e4m3, block: [128, 128], activation: dynamic}
---

# Golden configs: GLM-5.2-FP8

Serving configs for `zai-org/GLM-5.2-FP8` on TPU7x 2x2x2 (8 chips, 16 devices, 2 hosts) with vllm-torchtpu: a
configuration measured on the public image for agentic (multi-turn, long-context) traffic, the
vllm-torchtpu CI layout for single-turn 8k/1k throughput, and the tpu-recipes deployment.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `GlmMoeDsaForCausalLM` (`glm_moe_dsa`), MoE |
| Layers / hidden | 78 / 6144 |
| Attention | MLA: 64 heads, `kv_lora_rank` 512, `q_lora_rank` 2048, `qk_nope_head_dim` 192 + `qk_rope_head_dim` 64, `v_head_dim` 256; DSA sparse attention with an indexer (`index_topk` 2048, 32 indexer heads), shared across every four layers (IndexShare) |
| MoE | 256 routed experts, 8 per token, 1 shared expert, expert FFN 2048 |
| MTP | 1 next-token prediction layer (`num_nextn_predict_layers`) |
| Context | 1,048,576 (`max_position_embeddings`; the card says a solid 1M-token context) |
| Weights | FP8 e4m3, 128x128 blocks, dynamic activations |
| Parameters | not stated on the model card |

- Card: https://huggingface.co/zai-org/GLM-5.2-FP8
- Config at revision: https://huggingface.co/zai-org/GLM-5.2-FP8/raw/f33c6dc501ee5a2c7e35155653b1b1abbc320951/config.json
- IndexShare paper: https://arxiv.org/abs/2603.12201

## Prerequisites

- A TPU7x 2x2x2 slice: 8 chips, 2 hosts (`index.py get hw-tpu-7x`, `index.py get tpus-in-gke`).
- Every config here is multi-host: form a Ray cluster across the two hosts, each running the same
  image, then start the server on the head host. The tpu-recipes config below does this with a
  LeaderWorkerSet (`index.py get tpu-recipes-inference`).
- No HF token needed: the model is not gated.

## Configs

### TPU7x 2x2x2 (8 chips, 16 devices, 2 hosts): vllm-torchtpu, TP16 x DCP8 + MTP3 (agentic, measured on the public image)

```yaml
id: glm52-fp8-tpu7x8-vtt-tp16dcp8-mtp3-agentx
slice: {chip_gen: tpu7x, topology: 2x2x2, chips: 8, devices: 16, hosts: 2}
backend: vllm-torchtpu
scope: {kind: golden_config, model_family: glm, model_ids: [zai-org/GLM-5.2-FP8], tpu_gen: [tpu7x], engine: [vllm-torchtpu], knowledge_date: '2026-11-24'}
completeness: full
image: vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0
image_digest: sha256:77a50a5283f91497c60f80ab1319b68d63e046afd216ea5c02bc0f523f382047
required:
  env:
    VLLM_ALLOW_LONG_MAX_MODEL_LEN: '1'
    VLLM_DCP_Q_REPLICATE: '1'
    USE_MOE_SPARSE_CORE: '1'
    ONEHOT_MOE_PERMUTE_THRESHOLD: '2048'
    FUSED_MOE_DECODE_KERNEL: '1'
    USE_MOE_FUSED_EP_KERNEL: '0'
    TPU_MOE_SKIP_PADDED_TOKENS: '1'
    TPU_DCP_LSE_MERGE_A2A: '1'
    TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS: '64'
    TPU_DCP_INDEXER_A2A_MERGE: '0'
    TPU_DCP_MLA_TOPK_CAP: '512'
    TPU_DCP_MLA_TOPK_CAP_CHUNK: '256'
    TPU_SPARSE_MLA_CHUNK_TOKENS: '256'
    TPU_STREAMIDX_CHUNK_TOKENS: '1024'
    TPU_ROPE_CACHE_TRUNCATE: '1'
    VLLM_TPU_FUSED_DRAFT_LOOP: '1'
    VLLM_TPU_FAST_TOKEN_SUBSTITUTION: '1'
    VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP: '1'
    TPU_PREMAPPED_BUFFER_SIZE: '4294967296'
    TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES: '4294967296'
    TPU_MULTIHOST_BACKEND: ray
  args:
  - --decode-context-parallel-size=8
  - --cp-kv-cache-interleave-size=4
  - --block-size=256
  - --kv-cache-memory-bytes=30000000000
  - --speculative-config={"method":"mtp","num_speculative_tokens":3}
  - --tool-call-parser=glm47
  - --enable-auto-tool-choice
  - --reasoning-parser=glm45
  - --safetensors-load-strategy=prefetch
  - --prefix-match-unit=256
  - --max-logprobs=0
  - --scheduler-cls=vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler
tunable:
  tp: 16
  dp: 1
  ep: false
  kv_cache_dtype: fp8
  max_model_len: 1048576
  max_num_batched_tokens: 4096
  max_num_seqs: 8
  gpu_memory_utilization: 0.9
  async_scheduling: true
  prefix_caching: true
runnable_as_written: partial
reason: 'Two hosts: the server runs across both hosts of the slice in a Ray cluster, not as one docker
  run. The engine args and env are complete.'
verification_state: reproduced
recommended_for:
- default
- latency
recommended_workloads:
- {dataset: semianalysis_cc_traces_weka_062126, concurrency: [1, 4, 8]}
basis: same-commit-ranking
basis_detail: 'Measured for this page on the same image, slice and AgentX workload as the CI layout: 5-14x
  its p90 interactivity and 2.6-4.7 s p90 TTFT against 37-62 s. The margin combines the layout and MTP
  (the CI layout has no MTP).'
source:
  kind: suite-measurement
  repo: vllm-project/vllm-torchtpu
  sha: ec99d51
  measured_on: public image above, GKE, tpu7x 2x2x2
  measured_date: 2026-11-24/25
  workload_from: InferenceX AgentX (SemiAnalysisAI/agentx-harness)
measurement_caveats:
- Benchmarked with synthetic MTP acceptance (rejection_sample_method synthetic, synthetic_acceptance_length
  2.99), the InferenceX AgentX convention. Real acceptance depends on traffic; the config above uses real
  rejection sampling.
- max-num-seqs was 8 at concurrency 1-8, as set here, and 16 at concurrency 16, so recommended_workloads
  lists concurrency 1-8 only; serve concurrency 16 with max-num-seqs 16.
- The env is what the benchmark harness exported; nothing beyond it was tuned. Startup-only precompile
  flags are left out.
- KV cache fixed at 30 GB (--kv-cache-memory-bytes), the harness default with MTP.
- One run per concurrency point; run-to-run variation on this workload is about 2-5%.
- 'Checked against the image''s source at ec99d51: the TP x DCP8 interleave-4 path for GLM-5.2, the prefix-aware
  scheduler and --prefix-match-unit are on public main; VLLM_DCP_Q_REPLICATE=1 matches the GLM-5.2 model
  config default.'
```

```bash
# 2 hosts: start a Ray cluster across the slice's hosts, all running vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0; then on the head host:
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_DCP_Q_REPLICATE=1
export USE_MOE_SPARSE_CORE=1
export ONEHOT_MOE_PERMUTE_THRESHOLD=2048
export FUSED_MOE_DECODE_KERNEL=1
export USE_MOE_FUSED_EP_KERNEL=0
export TPU_MOE_SKIP_PADDED_TOKENS=1
export TPU_DCP_LSE_MERGE_A2A=1
export TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS=64
export TPU_DCP_INDEXER_A2A_MERGE=0
export TPU_DCP_MLA_TOPK_CAP=512
export TPU_DCP_MLA_TOPK_CAP_CHUNK=256
export TPU_SPARSE_MLA_CHUNK_TOKENS=256
export TPU_STREAMIDX_CHUNK_TOKENS=1024
export TPU_ROPE_CACHE_TRUNCATE=1
export VLLM_TPU_FUSED_DRAFT_LOOP=1
export VLLM_TPU_FAST_TOKEN_SUBSTITUTION=1
export VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP=1
export TPU_PREMAPPED_BUFFER_SIZE=4294967296
export TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES=4294967296
export TPU_MULTIHOST_BACKEND=ray
vllm serve zai-org/GLM-5.2-FP8 \
  --tensor-parallel-size=16 \
  --data-parallel-size=1 \
  --kv-cache-dtype=fp8 \
  --max-model-len=1048576 \
  --max-num-batched-tokens=4096 \
  --max-num-seqs=8 \
  --gpu-memory-utilization=0.9 \
  --async-scheduling \
  --enable-prefix-caching \
  --decode-context-parallel-size=8 \
  --cp-kv-cache-interleave-size=4 \
  --block-size=256 \
  --kv-cache-memory-bytes=30000000000 \
  '--speculative-config={"method":"mtp","num_speculative_tokens":3}' \
  --tool-call-parser=glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser=glm45 \
  --safetensors-load-strategy=prefetch \
  --prefix-match-unit=256 \
  --max-logprobs=0 \
  --scheduler-cls=vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler \
  --port 8000
```

```yaml
workload: {tool: InferenceX AgentX trace replay (aiperf), dataset: semianalysis_cc_traces_weka_062126, isl: trace, osl: trace,
  concurrency: [1, 4, 8, 16], duration_s: 3600, warmup: 10 requests per lane, spec_decode: synthetic acceptance
    2.99}
```

| Concurrency | p90 interactivity (tok/s/user) | p90 E2E (s) | p90 TTFT (s) | Output tok/s (8 chips) | Per chip | Total tok/s per chip | Prefix-cache hit |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 142.6 | 29.3 | 3.23 | 106 | 13.2 | 1,627 | 0.97 |
| 4 | 109.3 | 26.9 | 2.58 | 169 | 21.1 | 2,875 | 0.97 |
| 8 | 59.2 | 27.6 | 3.59 | 301 | 37.7 | 4,650 | 0.96 |
| 16 | 26.5 | 52.8 | 4.69 | 420 | 52.5 | 6,576 | 0.94 |

Measured for this page on the public nightly, 2026-11-24/25; one run per point. Total tok/s is mostly
prefix-cached input, which is typical of AgentX; output tok/s is the generation rate.

### TPU7x 2x2x2 (8 chips, 16 devices, 2 hosts): vllm-torchtpu, TP1 x DP16 + EP, CI layout on the agentic workload

```yaml
id: glm52-fp8-tpu7x8-vtt-tp1dp16ep-agentx
slice: {chip_gen: tpu7x, topology: 2x2x2, chips: 8, devices: 16, hosts: 2}
backend: vllm-torchtpu
scope: {kind: golden_config, model_family: glm, model_ids: [zai-org/GLM-5.2-FP8], tpu_gen: [tpu7x], engine: [vllm-torchtpu], knowledge_date: '2026-11-24'}
completeness: full
image: vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0
image_digest: sha256:77a50a5283f91497c60f80ab1319b68d63e046afd216ea5c02bc0f523f382047
required:
  env:
    VLLM_ALLOW_LONG_MAX_MODEL_LEN: '1'
    VLLM_DCP_Q_REPLICATE: '0'
    USE_MOE_SPARSE_CORE: '1'
    ONEHOT_MOE_PERMUTE_THRESHOLD: '2048'
    FUSED_MOE_DECODE_KERNEL: '1'
    USE_MOE_FUSED_EP_KERNEL: '0'
    TPU_MOE_SKIP_PADDED_TOKENS: '1'
    TPU_DCP_LSE_MERGE_A2A: '1'
    TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS: '64'
    TPU_DCP_INDEXER_A2A_MERGE: '0'
    TPU_DCP_MLA_TOPK_CAP: '512'
    TPU_DCP_MLA_TOPK_CAP_CHUNK: '256'
    TPU_SPARSE_MLA_CHUNK_TOKENS: '256'
    TPU_STREAMIDX_CHUNK_TOKENS: '1024'
    TPU_ROPE_CACHE_TRUNCATE: '1'
    VLLM_TPU_FUSED_DRAFT_LOOP: '1'
    VLLM_TPU_FAST_TOKEN_SUBSTITUTION: '1'
    VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP: '1'
    TPU_PREMAPPED_BUFFER_SIZE: '4294967296'
    TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES: '4294967296'
    TPU_TOKEN_BUCKET_EXTRA: 4,8
    TPU_MULTIHOST_BACKEND: ray
  args:
  - --block-size=256
  - --tool-call-parser=glm47
  - --enable-auto-tool-choice
  - --reasoning-parser=glm45
  - --safetensors-load-strategy=prefetch
  - --enable-ep-weight-filter
tunable:
  tp: 1
  dp: 16
  ep: true
  kv_cache_dtype: fp8
  max_model_len: 202752
  max_num_batched_tokens: 1024
  max_num_seqs: 64
  gpu_memory_utilization: 0.9
  async_scheduling: true
  prefix_caching: true
runnable_as_written: partial
reason: 'Two hosts: the server runs across both hosts of the slice in a Ray cluster, not as one docker
  run. The engine args and env are complete.'
verification_state: reproduced
recommended_for: []
source:
  kind: suite-measurement
  repo: vllm-project/vllm-torchtpu
  sha: ec99d51
  config: scripts/vllm/benchmarking/configs/glm-5.2-fp8-dp16-ep.sh
  measured_on: public image above, GKE, tpu7x 2x2x2
  measured_date: 2026-11-24/25
measurement_caveats:
- No MTP. Same image, slice and workload as the TP16 x DCP8 config above, and the same harness env
  except VLLM_DCP_Q_REPLICATE 0 (no DCP here) and TPU_TOKEN_BUCKET_EXTRA 4,8 (the harness's default for
  a TP below 16).
- 'Differs from the CI config below in more than max-model-len (raised to 202752 so AgentX contexts fit):
  prefix caching on (CI: off), no --attention-backend CUSTOM (CI sets it; its harness notes about 12%
  without it on single-turn traffic) and no --api-server-count=1.'
- DP16 spreads a conversation's turns across 16 separate prefix caches (prefix-cache hit 0.33-0.48 vs
  0.94-0.97 above).
```

```bash
# 2 hosts: start a Ray cluster across the slice's hosts, all running vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0; then on the head host:
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_DCP_Q_REPLICATE=0
export USE_MOE_SPARSE_CORE=1
export ONEHOT_MOE_PERMUTE_THRESHOLD=2048
export FUSED_MOE_DECODE_KERNEL=1
export USE_MOE_FUSED_EP_KERNEL=0
export TPU_MOE_SKIP_PADDED_TOKENS=1
export TPU_DCP_LSE_MERGE_A2A=1
export TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS=64
export TPU_DCP_INDEXER_A2A_MERGE=0
export TPU_DCP_MLA_TOPK_CAP=512
export TPU_DCP_MLA_TOPK_CAP_CHUNK=256
export TPU_SPARSE_MLA_CHUNK_TOKENS=256
export TPU_STREAMIDX_CHUNK_TOKENS=1024
export TPU_ROPE_CACHE_TRUNCATE=1
export VLLM_TPU_FUSED_DRAFT_LOOP=1
export VLLM_TPU_FAST_TOKEN_SUBSTITUTION=1
export VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP=1
export TPU_PREMAPPED_BUFFER_SIZE=4294967296
export TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES=4294967296
export TPU_TOKEN_BUCKET_EXTRA=4,8
export TPU_MULTIHOST_BACKEND=ray
vllm serve zai-org/GLM-5.2-FP8 \
  --tensor-parallel-size=1 \
  --data-parallel-size=16 \
  --enable-expert-parallel \
  --kv-cache-dtype=fp8 \
  --max-model-len=202752 \
  --max-num-batched-tokens=1024 \
  --max-num-seqs=64 \
  --gpu-memory-utilization=0.9 \
  --async-scheduling \
  --enable-prefix-caching \
  --block-size=256 \
  --tool-call-parser=glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser=glm45 \
  --safetensors-load-strategy=prefetch \
  --enable-ep-weight-filter \
  --port 8000
```

```yaml
workload: {tool: InferenceX AgentX trace replay (aiperf), dataset: semianalysis_cc_traces_weka_062126, isl: trace, osl: trace,
  concurrency: [1, 4, 8, 16], duration_s: 3600}
```

| Concurrency | p90 interactivity (tok/s/user) | p90 E2E (s) | p90 TTFT (s) | Output tok/s (8 chips) | Per chip | Total tok/s per chip | Prefix-cache hit |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 27.7 | 108.8 | 61.7 | 24.7 | 3.09 | 225 | 0.33 |
| 4 | 5.8 | 139.8 | 37.4 | 31.3 | 3.91 | 417 | 0.40 |
| 8 | 3.0 | 301.7 | 53.6 | 37.0 | 4.62 | 598 | 0.42 |
| 16 | 1.9 | 333.4 | 54.7 | 48.2 | 6.02 | 941 | 0.48 |

Measured for this page on the public nightly, 2026-11-24/25; one run per point.

### TPU7x 2x2x2 (8 chips, 16 devices, 2 hosts): vllm-torchtpu, TP1 x DP16 + EP (CI baseline, single-turn 8k/1k)

```yaml
id: glm52-fp8-tpu7x8-vtt-tp1dp16ep-ci
slice: {chip_gen: tpu7x, topology: 2x2x2, chips: 8, devices: 16, hosts: 2}
backend: vllm-torchtpu
scope: {kind: golden_config, model_family: glm, model_ids: [zai-org/GLM-5.2-FP8], tpu_gen: [tpu7x], engine: [vllm-torchtpu], knowledge_date: '2026-09-01'}
completeness: full
image: vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0
required:
  env:
    TPU_ACCELERATOR_TYPE: tpu7x
    VLLM_ENGINE_READY_TIMEOUT_S: '7200'
    VLLM_DISABLE_COMPILE_CACHE: '1'
    TPU_MULTIHOST_BACKEND: ray
    TPU_SKIP_MDS_QUERY: '1'
    PYTHONUNBUFFERED: '1'
  args:
  - --enable-ep-weight-filter
  - --safetensors-load-strategy=prefetch
  - --tool-call-parser=glm47
  - --enable-auto-tool-choice
  - --reasoning-parser=glm45
tunable:
  tp: 1
  dp: 16
  ep: true
  api_server_count: 1
  kv_cache_dtype: fp8
  attention_backend: CUSTOM
  max_model_len: 9216
  max_num_batched_tokens: 1024
  max_num_seqs: 64
  gpu_memory_utilization: 0.9
  async_scheduling: true
  prefix_caching: false
runnable_as_written: partial
reason: 'Two hosts: CI runs it through .buildkite/scripts/run_multihost.sh (Ray head and worker containers).
  CI also streams the weights from its own object storage (--load-format runai_streamer); the config uses
  the Hugging Face id instead.'
verification_state: source-checked
recommended_for: []
source:
  kind: ci-baseline
  repo: vllm-project/vllm-torchtpu
  sha: ec99d51
  config: scripts/vllm/benchmarking/configs/glm-5.2-fp8-dp16-ep.sh
  settings_read_at: 6142d5e7ff (config, run_benchmarks.sh, .buildkite/pipeline_perf.yml, .buildkite/scripts/run_multihost.sh)
  results: scripts/vllm/benchmarking/baselines/perf/glm-5.2-fp8-dp16-ep.baseline.json
  measured_at_commit: 6142d5e7ff
  measured_date: '2026-09-01'
measurement_caveats:
- 'Stale: no CI pipeline references this config at ec99d51 (HEAD), though v7x_recipes.md calls it validated
  nightly.'
- CI regression baseline built from the measured commit; no public image exists for 6142d5e7ff. The image
  above is the public nightly of ec99d51, a later build.
- 'Concurrency 1024 with 2048 prompts keeps the server near saturation: read it as throughput.'
- 'HEAD (ec99d51) differs only in plumbing: --api-server-count=1 moved from the config into the harness
  (4a0bf21, 2026-09-23); MMLU-Pro eval settings were added (2db3a0f, 2026-09-08).'
- The pipeline step runs one warmup pass (BENCHMARK_WARMUP_RUNS=1) before the measured run.
- vllm-torchtpu docs/deployment/v7x_recipes.md shows this config without --attention-backend CUSTOM, --async-scheduling,
  --no-enable-prefix-caching and --api-server-count=1, and without the multi-host setup.
```

```bash
# 2 hosts: start a Ray cluster across the slice's hosts, all running vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0; then on the head host:
export TPU_ACCELERATOR_TYPE=tpu7x
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export VLLM_DISABLE_COMPILE_CACHE=1
export TPU_MULTIHOST_BACKEND=ray
export TPU_SKIP_MDS_QUERY=1
export PYTHONUNBUFFERED=1
vllm serve zai-org/GLM-5.2-FP8 \
  --tensor-parallel-size=1 \
  --data-parallel-size=16 \
  --enable-expert-parallel \
  --api-server-count=1 \
  --kv-cache-dtype=fp8 \
  --attention-backend=CUSTOM \
  --max-model-len=9216 \
  --max-num-batched-tokens=1024 \
  --max-num-seqs=64 \
  --gpu-memory-utilization=0.9 \
  --async-scheduling \
  --no-enable-prefix-caching \
  --enable-ep-weight-filter \
  --safetensors-load-strategy=prefetch \
  --tool-call-parser=glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser=glm45 \
  --port 8000
```

```yaml
workload: {tool: vllm-torchtpu scripts/vllm/benchmarking/benchmark_serving.py, dataset: random, isl: 8192,
  osl: 1024, range_ratio: 0.0, num_prompts: 2048, concurrency: [1024], request_rate: inf, temperature: 0,
  ignore_eos: true}
```

| ISL/OSL | Concurrency | Output tok/s (8 chips) | Per chip | Total tok/s (8 chips) | Total per chip | Median TPOT (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8k/1k | 1024 | 2,537 | 317 | 22,837 | 2,855 | 277.0 |

CI baseline, checked in at 6142d5e7ff (2026-09-01), single run after one warmup pass; 2048 of 2048
requests completed.

### TPU7x 2x2x2 (8 chips, 16 devices, 2 hosts): vllm-torchtpu, TP1 x DP16 + EP (tpu-recipes)

```yaml
id: glm52-fp8-tpu7x8-vtt-tp1dp16ep-recipe
slice: {chip_gen: tpu7x, topology: 2x2x2, chips: 8, devices: 16, hosts: 2}
backend: vllm-torchtpu
scope: {kind: golden_config, model_family: glm, model_ids: [zai-org/GLM-5.2-FP8], tpu_gen: [tpu7x], engine: [vllm-torchtpu], knowledge_date: '2026-10-22'}
completeness: full
image: vllm/vllm-torchtpu:v0.29.0
required:
  env:
    HF_HOME: /data/huggingface_cache
    TMPDIR: /data/tmp
    TPU_MULTIHOST_BACKEND: ray
    TPU_PROCESS_ADDRESSES: ''
    VLLM_DISABLE_COMPILE_CACHE: '1'
    VLLM_WORKER_MULTIPROC_METHOD: spawn
    TORCHINDUCTOR_AUTOGRAD_CACHE: '0'
    VLLM_ENGINE_READY_TIMEOUT_S: '3600'
    VLLM_TARGET_DEVICE: tpu
    PJRT_DEVICE: TPU
  args:
  - --tokenizer=zai-org/GLM-5.2-FP8
  - --host=0.0.0.0
  - --download-dir=/data
  - --enable-ep-weight-filter
  - --safetensors-load-strategy=prefetch
  - --tool-call-parser=glm47
  - --reasoning-parser=glm45
  - --enable-auto-tool-choice
tunable:
  tp: 1
  dp: 16
  ep: true
  kv_cache_dtype: fp8
  max_model_len: 9216
  max_num_batched_tokens: 1024
  max_num_seqs: 64
  gpu_memory_utilization: 0.9
  async_scheduling: true
  prefix_caching: false
runnable_as_written: 'yes'
verification_state: source-checked
recommended_for: []
source:
  kind: published-recipe
  repo: AI-Hypercomputer/tpu-recipes
  sha: 09a37a1
  config: inference/ironwood/vLLM/vLLM-TorchTPU/GLM-5.2/glm52-server.yaml
  readme: inference/ironwood/vLLM/vLLM-TorchTPU/GLM-5.2/README.md
  last_changed: c12caa2 (2026-10-22)
measurement_caveats:
- No numbers published.
- Sets no --attention-backend. The vllm-torchtpu CI harness sets CUSTOM by default because without it
  vLLM falls back to FLASH_ATTN with block_size 16 and benchmarks regress about 12% (run_benchmarks.sh
  comment).
- A LeaderWorkerSet of 2 pods (one per host) with a Ray head and worker; /data is a mounted volume.
- The README's 128k/1k workload needs max-model-len 132096 and max-num-seqs 16 (README edits).
```

```bash
# 2 hosts: start a Ray cluster across the slice's hosts, all running vllm/vllm-torchtpu:v0.29.0; then on the head host:
export HF_HOME=/data/huggingface_cache
export TMPDIR=/data/tmp
export TPU_MULTIHOST_BACKEND=ray
export TPU_PROCESS_ADDRESSES=''
export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TORCHINDUCTOR_AUTOGRAD_CACHE=0
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_TARGET_DEVICE=tpu
export PJRT_DEVICE=TPU
vllm serve zai-org/GLM-5.2-FP8 \
  --tensor-parallel-size=1 \
  --data-parallel-size=16 \
  --enable-expert-parallel \
  --kv-cache-dtype=fp8 \
  --max-model-len=9216 \
  --max-num-batched-tokens=1024 \
  --max-num-seqs=64 \
  --gpu-memory-utilization=0.9 \
  --async-scheduling \
  --no-enable-prefix-caching \
  --tokenizer=zai-org/GLM-5.2-FP8 \
  --host=0.0.0.0 \
  --download-dir=/data \
  --enable-ep-weight-filter \
  --safetensors-load-strategy=prefetch \
  --tool-call-parser=glm47 \
  --reasoning-parser=glm45 \
  --enable-auto-tool-choice \
  --port 8000
```

## Which config for which use case

- **Agentic, multi-turn traffic:** the TP16 x DCP8 + MTP3 config. On the same image, slice and
  workload (one measurement made for this page), it gives 5-14x the p90 interactivity of the TP1 x DP16 CI
  layout (142.6 vs 27.7 tok/s/user at concurrency 1; 26.5 vs 1.9 at 16) and p90 TTFT of 2.6-4.7 s
  against 37-62 s. Caveat: it also adds MTP, with synthetic acceptance.
- **Single-turn 8k/1k throughput:** only the CI baseline is measured; nothing to rank it against.

## Third-party reference: InferenceX (not reproducible on a public image)

InferenceX published GLM-5.2 FP8 on TPU7x with vLLM on 2026-11-02 (AgentX, API ids
447311-447317) using the same TP16 x DCP8 layout at concurrency 1-16, with MTP. Its image is not
recorded, and it was measured on an unpublished build: on the public nightly the same layout
reaches about half its p90 interactivity. These numbers are a reference, not a config to deploy.

| Concurrency | InferenceX p90 interactivity (tok/s/user) | Public nightly (above) | Gap |
| ---: | ---: | ---: | ---: |
| 1 | 308.6 | 142.6 | -54% |
| 4 | 213.7 | 109.3 | -49% |
| 8 | 125.9 | 59.2 | -53% |
| 16 | 60.4 | 26.5 | -56% |

## Metrics

- p90 interactivity: per-request output tokens per second after the first token, 90th
  percentile (AgentX; higher is better).
- p90 E2E, p90 TTFT: request latency and time to first token, 90th percentile, seconds.
- Output tok/s: generated tokens per second for the whole slice. Per chip: slice total / chips.
- Total tok/s: input plus output tokens per second (for AgentX, mostly prefix-cached input).
  Total per chip: slice total / chips.
- Median TPOT (ms): time per output token after the first, median (`median_tpot_ms`).
- ISL/OSL: random-dataset input/output lengths (8k = 8192, 1k = 1024); range_ratio 0.0 means
  fixed lengths. `trace` means lengths come from the AgentX traces.

## Sources

- Measurements made for this page on `vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0` (2026-11-24/25), InferenceX AgentX workload; settings checked
  against vllm-project/vllm-torchtpu@ec99d51.
- vllm-project/vllm-torchtpu@ec99d51, retrieved 2026-11-25:
  - `scripts/vllm/benchmarking/configs/glm-5.2-fp8-dp16-ep.sh`, `baselines/perf/glm-5.2-fp8-dp16-ep.baseline.json`.
  - At 6142d5e7ff (the measured commit): the config, `run_benchmarks.sh` (serve command, `--attention-backend CUSTOM` default and its comment, `--ignore-eos`), `.buildkite/pipeline_perf.yml` (GLM-5.2 step, `BENCHMARK_WARMUP_RUNS=1`), `.buildkite/scripts/run_multihost.sh` (container env).
  - Config history: 8889c91 (2026-08-13), 2db3a0f (2026-09-08), 4a0bf21 (2026-09-23), 83702a3 (2026-10-19); baseline history: e4092fa (2026-08-31), 6142d5e7ff (2026-09-01).
  - `docs/deployment/v7x_recipes.md` (GLM-5.2 on v7x-16).
- AI-Hypercomputer/tpu-recipes@09a37a1: `inference/ironwood/vLLM/vLLM-TorchTPU/GLM-5.2/glm52-server.yaml`, `README.md` (last changed c12caa2, 2026-10-22).
- InferenceX Data API, `benchmarks?model=GLM-5.2` (ids 447311-447317, `p90_intvty`), retrieved 2026-11-24.
- Hugging Face `zai-org/GLM-5.2-FP8` at f33c6dc501ee5a2c7e35155653b1b1abbc320951 (`config.json`, `README.md`), retrieved 2026-11-25.
- Hugging Face `zai-org/GLM-5.2` at cf457fa734ab149ffef225f80893eb38c6ff5cdc (`config.json`: `GlmMoeDsaForCausalLM`, `torch_dtype` bfloat16, no `quantization_config`; MIT, not gated), retrieved 2026-12-02; the unquantized checkpoint, listed as an alias only.
- Not covered yet: llm-d `guides/models/glm-5-2` (tpu7x 2x2x2 DP16), sglang-torchtpu (GLM-5.2 listed as experimental, no recipe).

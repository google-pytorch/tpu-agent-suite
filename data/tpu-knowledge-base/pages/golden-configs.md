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
entry: golden-configs
keyword: golden-configs
url: not applicable -- generated from the golden-config-* pages
authority: first-party-verified
generator: package/scripts/tpu-knowledge-base/golden_configs.py render-index
---

# Golden Configs: model index

Published serving configs for models on TPU, one page per model. This table
is generated from those pages; edit the model pages, not this one.

Use it to find a model's page, or similar models when yours has none. Which
traits matter depends on the problem: head counts for TP layouts, MoE and
expert counts for EP, weight size for how many chips, special blocks
(linear attention, sliding window, vision, MTP) for kernel and backend
support. A config is a starting point, not a guarantee: check its source,
image and caveats on the model page, and measure on your own deployment.

| Model | Kind | Attention | Special blocks | Size | Configs on | Page |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `deepseek-ai/DeepSeek-R1` | MoE, 256 experts, top-8, shared expert | MLA 128/128, head 192 | first 3 layers dense, mtp 1 layer, yarn rope, reasoning | 671B total / 37B active; fp8 |  | `index.py get golden-config-deepseek-r1` |
| `deepseek-ai/DeepSeek-V2-Lite` | MoE, 64 experts, top-6, shared expert | MLA 16/16, head 192 | first layer dense, yarn rope | 16B total / 2.4B active |  | `index.py get golden-config-deepseek-v2-lite` |
| `deepseek-ai/DeepSeek-V3` | MoE, 256 experts, top-8, shared expert | MLA 128/128, head 192 | first 3 layers dense, mtp 1 layer, yarn rope | 671B total / 37B active; fp8 |  | `index.py get golden-config-deepseek-v3` |
| `deepseek-ai/DeepSeek-V4.1-Flash` | MoE, 384 experts, top-6, shared expert | CSA2 64/1, head 512, sliding window 128 | causal encoder decoder, csa2 sparse attention, hierarchical sparse indexer, sliding window, fp4 kv cache, mhc hyper connections, engram memory, dspark speculative decoding, vision tower, yarn rope | 552B backbone total / 8B prefill / 16B decode active; fp8 |  | `index.py get golden-config-deepseek-v4-1-flash` |
| `deepseek-ai/DeepSeek-V4-Flash` | MoE, 256 experts, top-6, shared expert | CSA_HCA 64/1, head 512, sliding window 128; 21 compress ratio 4, 20 compress ratio 128, 3 compress ratio 0 | hybrid compressed attention, sparse attention indexer, sliding window, mhc hyper connections, hash layers, mtp 1 layer, low rank q and o, yarn rope | 284B total / 13B active; fp8 | tpu7x 2x2x1 (4 chips): vllm-torchtpu | `index.py get golden-config-deepseek-v4-flash` |
| `deepseek-ai/DeepSeek-V4-Pro` | MoE, 384 experts, top-6, shared expert | CSA_HCA 128/1, head 512, sliding window 128; 31 compress ratio 128, 30 compress ratio 4, 1 compress ratio 0 | hybrid compressed attention, sparse attention indexer, sliding window, mhc hyper connections, hash layers, mtp 1 layer, low rank q and o, yarn rope | 1.6T total / 49B active; fp8 |  | `index.py get golden-config-deepseek-v4-pro` |
| `google/gemma-4-26B-A4B-it` | MoE, 128 experts, top-8, shared expert | GQA 16/8, head 256, sliding window 1024; global KV 2, head 512; 25 sliding attention, 5 full attention | vision tower, sliding window, global attention shared kv, final logit softcapping | 25.2B total / 3.8B active | tpu7x 2x2x1 (4 chips): vllm-torchtpu | `index.py get golden-config-gemma-4-26b-a4b` |
| `google/gemma-4-31B-it` | dense | GQA 32/16, head 256, sliding window 1024; global KV 4, head 512; 50 sliding attention, 10 full attention | vision tower, sliding window, global attention shared kv, final logit softcapping | 30.7B | tpu7x 2x2x1 (4 chips): tpu-inference, vllm-torchtpu; v6e 2x4 (8 chips): tpu-inference | `index.py get golden-config-gemma-4-31b` |
| `zai-org/GLM-5.2-FP8` | MoE, 256 experts, top-8, shared expert | MLA 64/64, head 192 | dsa sparse attention indexer, indexshare, mtp 1 layer | not stated on the card; fp8 | tpu7x 2x2x2 (8 chips, 2 hosts): vllm-torchtpu | `index.py get golden-config-glm-5-2` |
| `moonshotai/Kimi-K2.5` | MoE, 384 experts, top-8, shared expert | MLA 64/64, head 192 | first layer dense, vision tower, yarn rope | 1T total / 32B active; int4 |  | `index.py get golden-config-kimi-k2-5` |
| `moonshotai/Kimi-K2.6` | MoE, 384 experts, top-8, shared expert | MLA 64/64, head 192 | first layer dense, vision tower, yarn rope | 1T total / 32B active; int4 |  | `index.py get golden-config-kimi-k2-6` |
| `moonshotai/Kimi-K2.7-Code` | MoE, 384 experts, top-8, shared expert | MLA 64/64, head 192 | first layer dense, vision tower, yarn rope | 1T total / 32B active; int4 |  | `index.py get golden-config-kimi-k2-7` |
| `moonshotai/Kimi-K2-Instruct` | MoE, 384 experts, top-8, shared expert | MLA 64/64, head 192 | first layer dense, yarn rope | 1T total / 32B active; fp8 |  | `index.py get golden-config-kimi-k2` |
| `moonshotai/Kimi-K3` | MoE, 896 experts, top-16, shared expert | MLA 96/96, head 192; 69 kda linear attention, 24 gated mla | kimi delta attention, attn output gate, attention residuals, latent moe, vision tower | 2.8T total / 104B active; mxfp4 |  | `index.py get golden-config-kimi-k3` |
| `moonshotai/Kimi-Linear-48B-A3B-Instruct` | MoE, 256 experts, top-8, shared expert | MLA 32/32, head 192; 20 kda linear attention, 7 mla | kimi delta attention | 48B total / 3B active |  | `index.py get golden-config-kimi-linear-48b-a3b` |
| `moonshotai/Kimi-VL-A3B-Instruct` | MoE, 64 experts, top-6, shared expert | MLA 16/16, head 192 | first layer dense, vision tower | 16B total / 3B active |  | `index.py get golden-config-kimi-vl-a3b` |
| `meta-llama/Llama-3.3-70B-Instruct` | dense | GQA 64/8, head 128 | none | 70B | tpu7x 2x2x1 (4 chips): sglang-jax; v6e 2x4 (8 chips): tpu-inference; v6e 4x4 (16 chips, 4 hosts): sglang-jax | `index.py get golden-config-llama-3-3-70b` |
| `Qwen/Qwen3-235B-A22B` | MoE, 128 experts, top-8 | GQA 64/4, head 128 | none | 235B total / 22B active |  | `index.py get golden-config-qwen3-235b-a22b` |
| `Qwen/Qwen3-30B-A3B` | MoE, 128 experts, top-8 | GQA 32/4, head 128 | none | 30.5B total / 3.3B active |  | `index.py get golden-config-qwen3-30b-a3b` |
| `Qwen/Qwen3-32B` | dense | GQA 64/8, head 128 | none | 32.8B | tpu7x 1x1x1 (1 chip): tpu-inference; v6e 2x2 (4 chips): sglang-jax, tpu-inference | `index.py get golden-config-qwen3-32b` |
| `Qwen/Qwen3.5-27B` | dense | GQA 24/4, head 256; 48 linear attention, 16 full attention | linear attention, attn output gate, vision tower, mtp 1 layer | 27B | tpu7x 1x1x1 (1 chip): vllm-torchtpu; tpu7x 2x2x1 (4 chips): vllm-torchtpu | `index.py get golden-config-qwen3-5-27b` |
| `Qwen/Qwen3.5-35B-A3B-FP8` | MoE, 256 experts, top-8, shared expert | GQA 16/2, head 256; 30 linear attention, 10 full attention | linear attention, attn output gate, vision tower, mtp 1 layer | 35B total / 3B active; fp8 |  | `index.py get golden-config-qwen3-5-35b-a3b` |
| `Qwen/Qwen3.5-397B-A17B-FP8` | MoE, 512 experts, top-10, shared expert | GQA 32/2, head 256; 45 linear attention, 15 full attention | linear attention, attn output gate, vision tower, mtp 1 layer | 397B total / 17B active; fp8 | tpu7x 2x2x1 (4 chips): tpu-inference, vllm-torchtpu | `index.py get golden-config-qwen3-5-397b-a17b` |
| `Qwen/Qwen3.6-27B` | dense | GQA 24/4, head 256; 48 linear attention, 16 full attention | linear attention, attn output gate, vision tower, mtp 1 layer | 27B | tpu7x 2x2x1 (4 chips): vllm-torchtpu | `index.py get golden-config-qwen3-6-27b` |
| `Qwen/Qwen3.8-27B` | dense | GQA 24/4, head 256; 48 linear attention, 16 full attention | linear attention, attn output gate, vision tower, mtp 1 layer | 27B |  | `index.py get golden-config-qwen3-8-27b` |
| `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8` | MoE, 128 experts, top-8 | GQA 32/4, head 128 | none | 30.5B total / 3.3B active; fp8 |  | `index.py get golden-config-qwen3-coder-30b-a3b` |
| `Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8` | MoE, 160 experts, top-8 | GQA 96/8, head 128 | none | 480B total / 35B active; fp8 |  | `index.py get golden-config-qwen3-coder-480b-a35b` |
| `Qwen/Qwen3-Next-80B-A3B-Instruct` | MoE, 512 experts, top-10, shared expert | GQA 16/2, head 256 | linear attention, attn output gate | 80B total / 3B active |  | `index.py get golden-config-qwen3-next-80b-a3b` |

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
entry: golden-config-qwen3-5-35b-a3b
keyword: golden-config-qwen3-5-35b-a3b
url: https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8
authority: first-party-verified
retrieved: 2026-12-03
source_updated: 2026-04-24
generator: authored
model:
  hf_id: Qwen/Qwen3.5-35B-A3B-FP8
  hf_revision: 9d1823d2dee688a6b25e77009dc727688c44936e
  family: qwen
  license: apache-2.0
  gated: false
  aliases:
  - Qwen/Qwen3.5-35B-A3B
  - Qwen3.5-35B-A3B-FP8
  - Qwen3.5-35B-A3B
  - Qwen3.5-35B
  - qwen35-35b-a3b
  version: '3.5'
  size: 35B-A3B
architecture:
  kind: moe
  layers: 40
  hidden: 2048
  attention: {type: gqa, q_heads: 16, kv_heads: 2, head_dim: 256}
  moe: {experts: 256, per_token: 8, shared_expert: true, expert_ffn: 512}
  layer_mix: {linear_attention: 30, full_attention: 10}
  special: [linear_attention, attn_output_gate, vision_tower, mtp_1_layer]
  params: {total: 35B, active: 3B}
  context: 262144
  quant: {method: fp8, block: [128, 128], activation: dynamic}
---

# Model registry: Qwen3.5-35B-A3B-FP8

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `Qwen3_5MoeForConditionalGeneration` (`qwen3_5_moe`), MoE with vision encoder |
| Layers / hidden | 40 / 2048; every 4th layer is full attention (`full_attention_interval: 4`): 30 Gated DeltaNet, 10 gated full attention |
| Full attention | 16 query heads, 2 KV heads, head dim 256, output gate |
| Linear attention | 16 QK heads, 32 V heads |
| MoE | 256 experts, 8 routed + 1 shared per token, expert FFN 512 |
| MTP | 1 layer (`mtp_num_hidden_layers`) |
| Parameters | 35B total, 3B activated (model card) |
| Context | 262,144 (`max_position_embeddings`); the card says extensible to 1,010,000 |
| Weights | FP8, 128x128 blocks, dynamic activations (`Qwen/Qwen3.5-35B-A3B` is the BF16 checkpoint) |

## Sources

- Hugging Face `Qwen/Qwen3.5-35B-A3B-FP8` at 9d1823d2dee688a6b25e77009dc727688c44936e (`config.json`, `README.md`), retrieved 2026-12-03 via https://huggingface.co/api/models/Qwen/Qwen3.5-35B-A3B-FP8 (license `apache-2.0`, `gated: false`, last modified 2026-04-24).
  - Card: https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8/blob/9d1823d2dee688a6b25e77009dc727688c44936e/README.md
  - Config: https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8/raw/9d1823d2dee688a6b25e77009dc727688c44936e/config.json
- Hugging Face `Qwen/Qwen3.5-35B-A3B` at 2508b2437e382c605eb0fc52b83f5545960f6b4a (`config.json`), retrieved 2026-12-03: the same architecture without the FP8 quantization.

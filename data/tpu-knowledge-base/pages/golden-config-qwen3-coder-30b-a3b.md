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
entry: golden-config-qwen3-coder-30b-a3b
keyword: golden-config-qwen3-coder-30b-a3b
url: https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8
authority: first-party-verified
retrieved: 2026-12-03
source_updated: 2025-12-03
generator: authored
model:
  hf_id: Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8
  hf_revision: dcaee4d4dfc5ee71ad501f01f530e5652438fde0
  family: qwen
  license: apache-2.0
  gated: false
  aliases:
  - Qwen/Qwen3-Coder-30B-A3B-Instruct
  - Qwen3-Coder-30B-A3B-Instruct-FP8
  - Qwen3-Coder-30B-A3B-Instruct
  - Qwen3-Coder-30B-A3B
  - Qwen3-Coder-30B
  version: '3'
  size: 30B-A3B
architecture:
  kind: moe
  layers: 48
  hidden: 2048
  attention: {type: gqa, q_heads: 32, kv_heads: 4, head_dim: 128}
  moe: {experts: 128, per_token: 8, shared_expert: false, expert_ffn: 768}
  special: []
  params: {total: 30.5B, active: 3.3B}
  context: 262144
  quant: {method: fp8, block: [128, 128], activation: dynamic}
---

# Model registry: Qwen3-Coder-30B-A3B-Instruct-FP8

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `Qwen3MoeForCausalLM` (`qwen3_moe`), MoE |
| Layers / hidden | 48 / 2048 |
| Attention | GQA, 32 query heads, 4 KV heads, head dim 128 |
| MoE | 128 experts, 8 per token, no shared expert, expert FFN 768 |
| Parameters | 30.5B total, 3.3B activated (model card) |
| Context | 262,144 (`max_position_embeddings`, native per the card) |
| Weights | FP8 e4m3, 128x128 blocks, dynamic activations (`Qwen/Qwen3-Coder-30B-A3B-Instruct` is the BF16 checkpoint) |

## Sources

- Hugging Face `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8` at dcaee4d4dfc5ee71ad501f01f530e5652438fde0 (`config.json`, `README.md`), retrieved 2026-12-03 via https://huggingface.co/api/models/Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 (license `apache-2.0`, `gated: false`, last modified 2025-12-03).
  - Card: https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8/blob/dcaee4d4dfc5ee71ad501f01f530e5652438fde0/README.md
  - Config: https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8/raw/dcaee4d4dfc5ee71ad501f01f530e5652438fde0/config.json
- Hugging Face `Qwen/Qwen3-Coder-30B-A3B-Instruct` at b2cff646eb4bb1d68355c01b18ae02e7cf42d120 (`config.json`), retrieved 2026-12-03: the same architecture without the FP8 quantization.

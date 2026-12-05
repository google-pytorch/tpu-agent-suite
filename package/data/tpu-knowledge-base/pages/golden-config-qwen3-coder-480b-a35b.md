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
entry: golden-config-qwen3-coder-480b-a35b
keyword: golden-config-qwen3-coder-480b-a35b
url: https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8
authority: first-party-verified
retrieved: 2026-12-03
source_updated: 2025-08-21
generator: authored
model:
  hf_id: Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8
  hf_revision: 003f183a92fbe5b9a8325aaa8b2ae797c91dd90f
  family: qwen
  license: apache-2.0
  gated: false
  aliases:
  - Qwen/Qwen3-Coder-480B-A35B-Instruct
  - Qwen3-Coder-480B-A35B-Instruct-FP8
  - Qwen3-Coder-480B-A35B-Instruct
  - Qwen3-Coder-480B-A35B
  - Qwen3-Coder-480B
  version: '3'
  size: 480B-A35B
architecture:
  kind: moe
  layers: 62
  hidden: 6144
  attention: {type: gqa, q_heads: 96, kv_heads: 8, head_dim: 128}
  moe: {experts: 160, per_token: 8, shared_expert: false, expert_ffn: 2560}
  special: []
  params: {total: 480B, active: 35B}
  context: 262144
  quant: {method: fp8, block: [128, 128], activation: dynamic}
---

# Model registry: Qwen3-Coder-480B-A35B-Instruct-FP8

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `Qwen3MoeForCausalLM` (`qwen3_moe`), MoE |
| Layers / hidden | 62 / 6144 |
| Attention | GQA, 96 query heads, 8 KV heads, head dim 128 |
| MoE | 160 experts, 8 per token, no shared expert, expert FFN 2560 |
| Parameters | 480B total, 35B activated (model card) |
| Context | 262,144 (`max_position_embeddings`, native per the card) |
| Weights | FP8, 128x128 blocks, dynamic activations (`Qwen/Qwen3-Coder-480B-A35B-Instruct` is the BF16 checkpoint) |

## Sources

- Hugging Face `Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8` at 003f183a92fbe5b9a8325aaa8b2ae797c91dd90f (`config.json`, `README.md`), retrieved 2026-12-03 via https://huggingface.co/api/models/Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8 (license `apache-2.0`, `gated: false`, last modified 2025-08-21).
  - Card: https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8/blob/003f183a92fbe5b9a8325aaa8b2ae797c91dd90f/README.md
  - Config: https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8/raw/003f183a92fbe5b9a8325aaa8b2ae797c91dd90f/config.json
- Hugging Face `Qwen/Qwen3-Coder-480B-A35B-Instruct` at 9d90cf8fca1bf7b7acca42d3fc9ae694a2194069 (`config.json`), retrieved 2026-12-03: the same architecture without the FP8 quantization.

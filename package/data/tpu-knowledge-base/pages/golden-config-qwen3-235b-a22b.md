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
entry: golden-config-qwen3-235b-a22b
keyword: golden-config-qwen3-235b-a22b
url: https://huggingface.co/Qwen/Qwen3-235B-A22B
authority: first-party-verified
retrieved: 2026-12-03
source_updated: 2025-07-26
generator: authored
model:
  hf_id: Qwen/Qwen3-235B-A22B
  hf_revision: 8efa61729e24bd65b1d152b5ab5409052aa80e65
  family: qwen
  license: apache-2.0
  gated: false
  aliases:
  - Qwen3-235B-A22B
  - Qwen3-235B
  version: '3'
  size: 235B-A22B
architecture:
  kind: moe
  layers: 94
  hidden: 4096
  attention: {type: gqa, q_heads: 64, kv_heads: 4, head_dim: 128}
  moe: {experts: 128, per_token: 8, shared_expert: false, expert_ffn: 1536}
  special: []
  params: {total: 235B, active: 22B}
  context: 40960
---

# Model registry: Qwen3-235B-A22B

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `Qwen3MoeForCausalLM` (`qwen3_moe`), MoE |
| Layers / hidden | 94 / 4096 |
| Attention | GQA, 64 query heads, 4 KV heads, head dim 128 |
| MoE | 128 experts, 8 per token, no shared expert, expert FFN 1536 |
| Parameters | 235B total, 22B activated (model card) |
| Context | `max_position_embeddings` 40960; the card says 32,768 native, 131,072 with YaRN |

## Sources

- Hugging Face `Qwen/Qwen3-235B-A22B` at 8efa61729e24bd65b1d152b5ab5409052aa80e65 (`config.json`, `README.md`), retrieved 2026-12-03 via https://huggingface.co/api/models/Qwen/Qwen3-235B-A22B (license `apache-2.0`, `gated: false`, last modified 2025-07-26).
  - Card: https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/8efa61729e24bd65b1d152b5ab5409052aa80e65/README.md
  - Config: https://huggingface.co/Qwen/Qwen3-235B-A22B/raw/8efa61729e24bd65b1d152b5ab5409052aa80e65/config.json

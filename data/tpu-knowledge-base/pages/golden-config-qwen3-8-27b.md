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
entry: golden-config-qwen3-8-27b
keyword: golden-config-qwen3-8-27b
url: https://huggingface.co/Qwen/Qwen3.8-27B
authority: first-party-verified
retrieved: 2026-12-03
source_updated: 2026-11-07
generator: authored
model:
  hf_id: Qwen/Qwen3.8-27B
  hf_revision: 37561816e66b5b9153b1b64c10968c18c1e6f4a0
  family: qwen
  license: apache-2.0
  gated: false
  aliases:
  - Qwen3.8-27B
  version: '3.8'
  size: 27B
architecture:
  kind: dense
  layers: 64
  hidden: 5120
  attention: {type: gqa, q_heads: 24, kv_heads: 4, head_dim: 256}
  layer_mix: {linear_attention: 48, full_attention: 16}
  special: [linear_attention, attn_output_gate, vision_tower, mtp_1_layer]
  params: {total: 27B}
  context: 262144
---

# Model registry: Qwen3.8-27B

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `Qwen3_5ForConditionalGeneration` (`qwen3_5`), dense with vision encoder |
| Layers / hidden / FFN | 64 / 5120 / 17408; every 4th layer is full attention: 48 Gated DeltaNet, 16 gated full attention |
| Full attention | 24 query heads, 4 KV heads, head dim 256, output gate |
| Linear attention | 16 QK heads, 48 V heads |
| MTP | 1 layer (`mtp_num_hidden_layers`) |
| Parameters | 27B (model card) |
| Context | 262,144 (`max_position_embeddings`); the card says extensible to 1,000,000 |

## Sources

- Hugging Face `Qwen/Qwen3.8-27B` at 37561816e66b5b9153b1b64c10968c18c1e6f4a0 (`config.json`, `README.md`), retrieved 2026-12-03 via https://huggingface.co/api/models/Qwen/Qwen3.8-27B (license `apache-2.0`, `gated: false`, last modified 2026-11-07).
  - Card: https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/README.md
  - Config: https://huggingface.co/Qwen/Qwen3.8-27B/raw/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json

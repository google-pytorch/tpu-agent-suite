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
entry: golden-config-deepseek-r1
keyword: golden-config-deepseek-r1
url: https://huggingface.co/deepseek-ai/DeepSeek-R1
authority: first-party-verified
retrieved: 2026-12-08
source_updated: 2025-03-27
generator: authored
model:
  hf_id: deepseek-ai/DeepSeek-R1
  hf_revision: 56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad
  family: deepseek
  license: mit
  gated: false
  aliases:
  - DeepSeek-R1
  version: '3'
  size: 671B-A37B
architecture:
  kind: moe
  layers: 61
  hidden: 7168
  attention: {type: mla, q_heads: 128, kv_heads: 128, head_dim: 192, kv_lora_rank: 512, q_lora_rank: 1536}
  moe: {experts: 256, per_token: 8, shared_expert: true, expert_ffn: 2048}
  special: [first_3_layers_dense, mtp_1_layer, yarn_rope, reasoning]
  params: {total: 671B, active: 37B}
  context: 163840
  quant: {method: fp8, fmt: e4m3, block: [128, 128], activation: dynamic}
---

# Model registry: DeepSeek-R1

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `DeepseekV3ForCausalLM` (`deepseek_v3`), MoE; the same `config.json` shapes as DeepSeek-V3 |
| Layers / hidden | 61 / 7168; the first 3 layers dense |
| Attention | MLA, 128 heads, KV LoRA rank 512, Q LoRA rank 1536, QK head dim 128 + 64 RoPE, V head dim 128 |
| MoE | 256 routed experts, 8 per token, 1 shared expert, expert FFN 2048 |
| MTP | 1 layer (`num_nextn_predict_layers`) |
| Parameters | 671B total, 37B activated (model card) |
| Context | 163,840 (`max_position_embeddings`); the card says 128K |
| Weights | FP8 e4m3, 128x128 blocks, dynamic activations |

- `version: '3'`, not the 1 in its name: the card says DeepSeek-R1 is "trained based on DeepSeek-V3-Base" and its `config.json` is DeepSeek-V3's architecture, so a blackout treats it as a version-3 sibling of DeepSeek-V3.

## Sources

- Hugging Face `deepseek-ai/DeepSeek-R1` at 56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad (`config.json`, `README.md`), retrieved 2026-12-08 via https://huggingface.co/api/models/deepseek-ai/DeepSeek-R1 (license `mit`, `gated: false`, last modified 2025-03-27).
  - Card: https://huggingface.co/deepseek-ai/DeepSeek-R1/blob/56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad/README.md
  - Config: https://huggingface.co/deepseek-ai/DeepSeek-R1/raw/56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad/config.json
- Release date: The card states no release date, so `release_date` is left out (the repository's creation date on the HF API is not a release date).

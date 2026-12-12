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
entry: golden-config-deepseek-v3
keyword: golden-config-deepseek-v3
url: https://huggingface.co/deepseek-ai/DeepSeek-V3
authority: first-party-verified
retrieved: 2026-12-08
source_updated: 2025-03-27
generator: authored
model:
  hf_id: deepseek-ai/DeepSeek-V3
  hf_revision: e815299b0bcbac849fa540c768ef21845365c9eb
  family: deepseek
  license: deepseek
  gated: false
  aliases:
  - DeepSeek-V3
  version: '3'
  size: 671B-A37B
architecture:
  kind: moe
  layers: 61
  hidden: 7168
  attention: {type: mla, q_heads: 128, kv_heads: 128, head_dim: 192, kv_lora_rank: 512, q_lora_rank: 1536}
  moe: {experts: 256, per_token: 8, shared_expert: true, expert_ffn: 2048}
  special: [first_3_layers_dense, mtp_1_layer, yarn_rope]
  params: {total: 671B, active: 37B}
  context: 163840
  quant: {method: fp8, fmt: e4m3, block: [128, 128], activation: dynamic}
---

# Model registry: DeepSeek-V3

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `DeepseekV3ForCausalLM` (`deepseek_v3`), MoE |
| Layers / hidden | 61 / 7168; the first 3 layers dense (`first_k_dense_replace: 3`) |
| Attention | MLA, 128 heads, KV LoRA rank 512, Q LoRA rank 1536, QK head dim 128 + 64 RoPE, V head dim 128 |
| MoE | 256 routed experts, 8 per token, 1 shared expert, expert FFN 2048; sigmoid scoring, `noaux_tc` top-k |
| MTP | 1 layer (`num_nextn_predict_layers`) |
| Parameters | 671B total, 37B activated; 685B on Hugging Face including the 14B MTP module (model card) |
| Context | 163,840 (`max_position_embeddings`, YaRN factor 40); the card says 128K |
| Weights | FP8 e4m3, 128x128 blocks, dynamic activations |

## Sources

- Hugging Face `deepseek-ai/DeepSeek-V3` at e815299b0bcbac849fa540c768ef21845365c9eb (`config.json`, `README.md`), retrieved 2026-12-08 via https://huggingface.co/api/models/deepseek-ai/DeepSeek-V3 (no license in the HF metadata; the card puts the code under MIT (`LICENSE-CODE`) and the models under the DeepSeek Model License (`LICENSE-MODEL`, badge "Model Agreement"), so `license` above names that model license, `deepseek`, as on the DeepSeek-V2-Lite page; `gated: false`, last modified 2025-03-27).
  - Card: https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/README.md
  - Config: https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/e815299b0bcbac849fa540c768ef21845365c9eb/config.json
- Release date: The card states no release date, so `release_date` is left out (the repository's creation date on the HF API is not a release date).

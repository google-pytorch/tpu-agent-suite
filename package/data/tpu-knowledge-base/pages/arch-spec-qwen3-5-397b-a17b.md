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
entry: arch-spec-qwen3-5-397b-a17b
keyword: qwen3.5-397b-a17b-architecture
url: "not applicable -- authored, see the page"
authority: first-party-verified
retrieved: 2026-10-19
source_updated: not applicable
generator: authored
scope:
  kind: arch_spec
  model_family: qwen
  model_ids:
  - Qwen/Qwen3.5-397B-A17B-FP8
  - Qwen/Qwen3.5-397B-A17B
---
# Qwen3.5-397B-A17B Model Architecture Specification

> Model shapes for roofline analysis, read by the `tpu-roofline` agent and
> the `roofline-analysis` skill. A path named "in the roofline references" is
> relative to their method docs (`references/tpu-roofline/` or
> `references/roofline-analysis/`); an op doc is the `.md` file in the
> directory named.

This document details the architectural parameters, dimension shapes, and operation-level
specifications for **`Qwen/Qwen3.5-397B-A17B-FP8`** — this repo's flagship benchmark model. All
symbols follow `NOTATION.md` in the roofline references for use in roofline performance estimation.

**Sources.** Every hyperparameter below is read from the checkpoint's own `config.json`, fetched
from `https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8/raw/main/config.json`. The copy of the
checkpoint the benchmark recipes serve has a byte-identical `config.json`.
Layer structure and fusion layout are read from the vLLM implementation:

*   `vllm/model_executor/models/qwen3_5.py` — `Qwen3_5DecoderLayer`, `Qwen3_5Model`

<!-- kb-scope kind=arch_spec model_ids=Qwen/Qwen3-Next-80B-A3B-Instruct -->

*   `vllm/model_executor/models/qwen3_next.py` — `Qwen3NextAttention`, `Qwen3NextSparseMoeBlock`

<!-- /kb-scope -->

*   `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` — `QwenGatedDeltaNetAttention`

> [!IMPORTANT]
> **Scope: the text decoder.** The checkpoint is multimodal and also ships a Multi-Token Prediction
> head; neither is on the path the benchmarks measure. See [§6](#6-out-of-scope-modules-vision-tower--mtp-head).

--------------------------------------------------------------------------------

## 1. Global Model Parameters

| Parameter | Symbol | Value | Description |
| :--- | :--- | :--- | :--- |
| **Total Parameters** | — | $396.8\text{B}$ | Text decoder $396.35\text{B}$ + vision tower $0.45\text{B}$. Derived, see [§5](#5-parameter-count-derivation). |
| **Active Parameters** | — | $17.35\text{B}$ | Per token, counting both embedding matrices ($16.33\text{B}$ excluding `embed_tokens`). Derived, see [§5](#5-parameter-count-derivation). |
| **Total Layers** | $L$ | 60 | Decoder layers, indexed 0–59 (`num_hidden_layers`). |
| **GDN Layers** | $L_{\text{gdn}}$ | 45 | Gated Delta Network linear-attention layers (`layer_types == "linear_attention"`). |
| **GQA Layers** | $L_{\text{gqa}}$ | 15 | Gated full (softmax) attention layers (`layer_types == "full_attention"`). |
| **Hidden Dimension** | $D$ | 4,096 | `hidden_size`. |
| **Vocabulary Size** | $V$ | 248,320 | `vocab_size`. `tie_word_embeddings = false` → `embed_tokens` and `lm_head` are separate matrices. |
| **Max Context Length** | $S_{\text{max}}$ | 262,144 | `max_position_embeddings` (256K). |
| **RMSNorm epsilon** | — | $1 \times 10^{-6}$ | `rms_norm_eps`. |
| *— Full (GQA) attention —* | | | |
| **Query Heads** | $H_q$ | 32 | `num_attention_heads`. |
| **KV Heads** | $H_{kv}$ | 2 | `num_key_value_heads`. Group size $G = H_q / H_{kv} = 16$. |
| **Head Dimension** | $D_h$ | 256 | `head_dim`. Note $H_q \cdot D_h = 8{,}192 = 2D$ — the head space is **twice** the model dimension. |
| **Output-Gate Multiplier** | $A_{\text{gate}}$ | 2 | `attn_output_gate = true` → the fused QKV projection also emits a gate of width $H_q D_h$. |
| **Partial RoPE Dimension** | $D_{\text{rope}}$ | 64 | `partial_rotary_factor = 0.25` $\times\ D_h = 256$. The other 192 channels per head are NoPE. |
| **RoPE base** | $\theta$ | $10^7$ | `rope_theta`. `mrope_interleaved`, sections `[11, 11, 10]` (text-only serving degenerates to 1D RoPE). |
| *— GDN linear attention —* | | | |
| **Q/K Heads** | $H_{qk}$ | 16 | `linear_num_key_heads`. |
| **V Heads** | $H_v$ | 64 | `linear_num_value_heads`. GQA ratio $H_v / H_{qk} = 4$. |
| **Q/K Head Dimension** | $D_k$ | 128 | `linear_key_head_dim`. |
| **V Head Dimension** | $D_v$ | 128 | `linear_value_head_dim`. |
| **Key Space Width** | $\text{key\_dim}$ | 2,048 | $H_{qk} D_k$. |
| **Value Space Width** | $\text{value\_dim}$ | 8,192 | $H_v D_v$. |
| **Conv Channel Dimension** | $D_{\text{conv}}$ | 12,288 | $2 \cdot \text{key\_dim} + \text{value\_dim} = 2 H_{qk} D_k + H_v D_v$. |
| **Conv Kernel Size** | $K_{\text{conv}}$ | 4 | `linear_conv_kernel_dim`. |
| **Chunk Size** | $C$ | kernel-dependent | Chunk width for the chunk-wise prefill scan. See the note in [§3.1.4](#4-gated-delta-rule-kernel). |
| *— MoE (every layer) —* | | | |
| **Routed Experts** | $E_{\text{routed}}$ / $E$ | 512 | `num_experts`. |
| **Active Experts** | $K$ | 10 | `num_experts_per_tok`. |
| **Expert Intermediate** | $F_{\text{expert}}$ | 1,024 | `moe_intermediate_size`. |
| **Shared Experts** | $E_{\text{shared}}$ | 1 | One shared expert per layer, always active. |
| **Shared Intermediate** | $F_{\text{shared}}$ | 1,024 | `shared_expert_intermediate_size`. |
| **Dense FFN layers** | — | none | `mlp_only_layers = []` → **all 60 layers are MoE**. There is no dense-FFN layer 0. |

**Workload symbols** used in every formula below, per `NOTATION.md` in the roofline references:
$B$ (global batch), $B_{\text{local}} = B / \text{DP}$ (per device), $S$ (sequence length;
$S = 1$ in decode), $S_{\text{kv}}$ (past KV cache length), and the parallelism degrees
$\text{TP}, \text{DP}, \text{EP}, \text{PP}, \text{CP}, \text{SP}$.

--------------------------------------------------------------------------------

## 2. Layer Structure & Tensor Flow

Qwen3.5-397B is a **hybrid linear/softmax attention** model in which *every* layer is MoE.

*   **Attention sub-layers (3:1 interleaving, `full_attention_interval = 4`):**
    *   3 GDN linear-attention layers followed by 1 gated GQA layer, repeated 15 times.
    *   **GQA layers (0-indexed, 15 total):** $\{3, 7, 11, \ldots, 59\}$, i.e. every layer with
        $\ell \bmod 4 = 3$.
    *   **GDN layers (0-indexed, 45 total):** all remaining layers.
    *   *This is read directly from the explicit 60-entry `layer_types` list, not inferred from the
        interval.* The list ends on a `full_attention` layer (59).
*   **FFN sub-layers:** all 60 layers are `Qwen3NextSparseMoeBlock` — Top-10 of 512 routed experts
    ($F_{\text{expert}} = 1{,}024$) **plus** 1 always-on shared expert
    ($F_{\text{shared}} = 1{,}024$) gated by a scalar sigmoid.
*   **Residual/norm:** standard pre-norm. `input_layernorm` (RMSNorm) before attention,
    `post_attention_layernorm` (RMSNorm) before the MoE block, plain additive residuals.
    `layer_scale` is not set in this checkpoint.

```text
[Input: B x S x D = B x S x 4096]
       |
       +---> RMSNorm (input_layernorm)
       |
       +---> Attention Sub-Layer:
       |     ├── If GDN layer (45):  in_proj_qkv + in_proj_z + in_proj_b + in_proj_a
       |     |                       -> Conv1D(K=4, SiLU) -> L2Norm(q,k)
       |     |                       -> Gated Delta Rule kernel -> Gated RMSNorm(z)
       |     |                       -> out_proj [RowParallel -> TP All-Reduce]
       |     └── If GQA layer (15):  qkv_proj (Q | gate | K | V, fused)
       |                             -> QK-RMSNorm -> partial RoPE (64 of 256)
       |                             -> Causal FlashAttention (paged KV, fp8 cache)
       |                             -> sigmoid(gate) * attn_out
       |                             -> o_proj [RowParallel -> TP All-Reduce]
       |
       +---> Add attention residual
       |
       +---> RMSNorm (post_attention_layernorm)
       |
       +---> MoE Sub-Layer (all 60 layers):
       |     ├── Router: [4096, 512] -> Top-10, renormalized
       |     ├── Routed experts: 512 x SwiGLU(4096 -> 1024 -> 4096), fp8 block-quantized
       |     └── Shared expert: 1 x SwiGLU(4096 -> 1024 -> 4096), scalar sigmoid gate
       |         (parallel branch on the same input; summed with the routed output)
       |
       +---> Add MoE residual
       |
[Output: B x S x D]
```

--------------------------------------------------------------------------------

## 3. Sub-Component Operations & Tensor Shapes

### 3.1. Gated Delta Network (GDN) Sub-Layer — 45 Layers

Refer to the GDN Roofline Skill (`model/common/attention/gdn/` in the roofline references) for the full operational
formulas; that skill's worked example *is* this model. Note that here
$D_k = D_v = 128$, so the skill's `H_v * D_h_qk` and $H_v D_v$ coincide numerically.

#### 1. QKV Projection (`in_proj_qkv`)

*   Weight: $[D,\ 2 H_{qk} D_k + H_v D_v] = [4096,\ 12288]$. Column-parallel.
*   Splits as `q` (2,048) | `k` (2,048) | `v` (8,192) — exactly $D_{\text{conv}}$, since all three
    go through the convolution.
*   **FLOPs:** $2 B_{\text{local}} S \cdot D \cdot (2 H_{qk} D_k + H_v D_v)$.

#### 2. Z / B / A Gate Projections (`in_proj_z`, `in_proj_b`, `in_proj_a`)

Qwen3.5 ships these as **three separate checkpoint tensors** (other checkpoints pre-fuse them into
`in_proj_qkvz` / `in_proj_ba`; `Qwen3_5Model.hf_to_vllm_mapper` fuses them at load time). For
roofline purposes they are one column-parallel GEMM of combined width
$H_v D_v + 2 H_v = 8{,}192 + 128 = 8{,}320$, matching the GDN skill's ZBA projection.

*   **`in_proj_z`** (RMSNorm gate): $[D,\ H_v D_v] = [4096,\ 8192]$.
*   **`in_proj_b`** (write rate $\beta$): $[D,\ H_v] = [4096,\ 64]$.
*   **`in_proj_a`** (decay $\alpha$): $[D,\ H_v] = [4096,\ 64]$.
*   **FLOPs:** $2 B_{\text{local}} S \cdot D \cdot (H_v D_v + 2 H_v)$.
*   Combined with `A_log` $[H_v]$ and `dt_bias` $[H_v]$, the decay is
    $g = -\exp(\texttt{A\_log}) \cdot \operatorname{softplus}(a + \texttt{dt\_bias})$ — negligible FLOPs.

#### 3. Causal Depthwise 1D Convolution + SiLU

Refer to the Conv1D Roofline Skill (`model/common/conv1d/` in the roofline references).

*   $D_{\text{conv}} = 12{,}288$, $K_{\text{conv}} = 4$, SiLU activation, depthwise
    (`groups = D_conv`). Weight $[D_{\text{conv}}, 1, K_{\text{conv}}]$ plus a bias
    $[D_{\text{conv}}]$.
*   **Prefill FLOPs:** $2 B_{\text{local}} S \cdot D_{\text{conv}} \cdot K_{\text{conv}}$.
*   **Decode conv state:** $[B_{\text{local}},\ K_{\text{conv}} - 1,\ D_{\text{conv}}]$
    $= [B_{\text{local}}, 3, 12288]$.

#### 4. Gated Delta Rule Kernel

Applied after **L2 normalization of $q$ and $k$** (`l2norm_fwd`, `use_qk_l2norm_in_kernel=True`).
See the GDN skill §4 (`model/common/attention/gdn/` in the roofline references) for prefill (chunk-wise) and decode
(recurrent) formulas.

*   **Recurrent state:** $[B_{\text{local}},\ H_v,\ D_k,\ D_v] = [B_{\text{local}}, 64, 128, 128]$,
    held in **`float32`** (`mamba_ssm_dtype: "float32"`) — $4.0\text{ MiB}$ per sequence per layer.
*   **Decode FLOPs:** $7 B_{\text{local}} H_v D_k D_v \approx 7.34\ B_{\text{local}}\text{ MFLOPs}$
    per layer per step.

> [!NOTE]
> **On the chunk size $C$.** The GDN component skill takes $C = 64$ as typical. The `vllm-torchtpu`
> v3 GDN kernel does **not** hardcode it: `kernels/gdn/v3/config.py` derives `chunk_size` from
> `tile_size` in `PER_SEQ` mode and from `window_size` otherwise, and falls back to a token-recurrent
> scan when `chunk_size == 1`. Read the value being used rather than assuming 64, and state which
> you used.

#### 5. Gated RMSNorm

*   `RMSNormGated(head_v_dim=128)` with **SiLU** activation (`output_gate_type` defaults to `silu`).
    $o = \operatorname{SiLU}(z) \odot \operatorname{RMSNorm}(u)$, applied per V head.
*   Shapes: `core_attn_out` and $z$ both $[B_{\text{local}}, S, H_v D_v]$.

#### 6. Output Projection (`out_proj`)

Refer to the Output Projection Skill (`model/common/attention/out_proj/` in the roofline references).

*   Weight: $[H_v D_v,\ D] = [8192,\ 4096]$. Row-parallel → **TP All-Reduce** of payload
    $B_{\text{local}} S D \times \text{bytes}$.
*   **FLOPs:** $2 B_{\text{local}} S \cdot H_v D_v \cdot D$.

> [!NOTE]
> When `use_sequence_parallel_moe` is on and PP = 1, `reduce_results` is disabled on `out_proj` and
> the collective becomes a **Reduce-Scatter** into the sequence-parallel MoE block instead of an
> All-Reduce (`Qwen3_5DecoderLayer.use_attn_reduce_scatter_for_moe`). Confirm which is active before
> costing the collective.

### 3.2. Gated Full Attention (GQA) Sub-Layer — 15 Layers

Refer to the QKV Projection (`model/common/attention/qkv_proj/` in the roofline references),
Global Attention (`model/common/attention/global_attention/` in the roofline references) and
Output Projection (`model/common/attention/out_proj/` in the roofline references) skills.

> [!WARNING]
> **This layer deviates from the plain GQA the `qkv_proj` skill models.** Two differences change the
> arithmetic and must not be dropped:
>
> 1.  **Output gate fused into QKV.** `Qwen3NextAttention` builds `QKVParallelLinear` with
>     `total_num_heads * (1 + attn_output_gate)` query heads. The fused width is therefore
>     $(A_{\text{gate}} H_q + 2 H_{kv}) D_h = (2 \cdot 32 + 2 \cdot 2) \cdot 256 = 17{,}408$,
>     **not** the skill's $(H_q + 2H_{kv})D_h = 9{,}216$. The QKV projection costs $1.89\times$ the
>     un-gated version.
> 2.  **Partial RoPE.** Only $D_{\text{rope}} = 64$ of each head's $D_h = 256$ channels are rotated.
>     This does not change the QK/AV FLOPs, but it does change the RoPE op's own cost.

#### 1. Fused QKV + Gate Projection (`qkv_proj`)

*   Weight: $[D,\ (A_{\text{gate}} H_q + 2 H_{kv}) D_h] = [4096,\ 17408]$. Column-parallel.
*   Splits as `q` (8,192) | `gate` (8,192) | `k` (512) | `v` (512).
*   **FLOPs:** $2 B_{\text{local}} S \cdot D \cdot (A_{\text{gate}} H_q + 2 H_{kv}) D_h$.
*   Of which the gate ($W_{\text{gate}}$, per `NOTATION.md` in the roofline references) accounts for
    $2 B_{\text{local}} S \cdot D \cdot H_q D_h$ — $8{,}192$ of the $17{,}408$ output columns,
    i.e. **47.1%** of this GEMM.

#### 2. Q/K Normalization and Partial RoPE

*   `q_norm`, `k_norm`: per-head `RMSNorm(D_h = 256)`, applied before RoPE.
*   RoPE rotates the first $D_{\text{rope}} = 64$ channels of each head only.
    FLOPs $\approx 3 B_{\text{local}} S (H_q + H_{kv}) D_{\text{rope}}$ — negligible, but the
    activation traffic is over the full $D_h$.

#### 3. Causal Attention (paged / FlashAttention)

*   Q: $[B_{\text{local}}, S, H_q, D_h]$; K/V cache: $[B_{\text{local}}, S_{\text{kv}}, H_{kv}, D_h]$.
*   **Prefill (causal) FLOPs:** QK phase $B_{\text{local}} S^2 H_q D_h$; AV phase
    $B_{\text{local}} S^2 H_q D_h$.
*   **Decode FLOPs ($S = 1$):** QK $2 B_{\text{local}} S_{\text{kv}} H_q D_h$; AV
    $2 B_{\text{local}} S_{\text{kv}} H_q D_h$.
*   **KV cache footprint:** $2 \cdot H_{kv} \cdot D_h = 1{,}024$ elements per token per GQA layer.
    See [§4.3](#43-kv-cache-and-recurrent-state-footprint).

#### 4. Output Gating

*   $\text{attn\_out} \leftarrow \sigma(\text{gate}) \odot \text{attn\_out}$, elementwise over
    $[B_{\text{local}}, S, H_q D_h]$. FLOPs $O(B_{\text{local}} S H_q D_h)$; fusible.

#### 5. Output Projection (`o_proj`)

*   Weight: $[H_q D_h,\ D] = [8192,\ 4096]$. Row-parallel → **TP All-Reduce** (same
    Reduce-Scatter caveat as [§3.1.6](#6-output-projection-out_proj)).
*   **FLOPs:** $2 B_{\text{local}} S \cdot H_q D_h \cdot D$.

### 3.3. Sparse MoE Sub-Layer — All 60 Layers

Refer to the MoE Roofline Skill (`model/common/moe/` in the roofline references). Both branches consume the same
`post_attention_layernorm` output; their outputs are summed.

#### 1. Router (`mlp.gate`)

*   Weight: $[D,\ E] = [4096,\ 512]$, **`bf16`** (excluded from fp8; `ReplicatedLinear` with
    `quant_config=None`). Replicated across devices — no collective.
*   Top-$K$ = 10, routing weights renormalized. (`norm_topk_prob` is **absent** from this
    `config.json`; vLLM reads it as `getattr(config, "norm_topk_prob", True)`, so renormalization
    is the code default rather than a checkpoint setting. Either way it is negligible FLOPs.)
*   **FLOPs:** $2 B_{\text{local}} S \cdot D \cdot E$.

#### 2. Routed Experts (512 experts, Top-10, SwiGLU)

*   **W1 gate/up (fused):** per expert $[D,\ 2 F_{\text{expert}}] = [4096,\ 2048]$.
    **FLOPs:** $4 B_{\text{local}} S K \cdot D \cdot F_{\text{expert}}$.
*   **Activation:** SiLU-GLU (`hidden_act: "silu"`).
*   **W2 down:** per expert $[F_{\text{expert}},\ D] = [1024,\ 4096]$.
    **FLOPs:** $2 B_{\text{local}} S K \cdot F_{\text{expert}} \cdot D$.
*   **Total routed FLOPs:** $6 B_{\text{local}} S K \cdot D \cdot F_{\text{expert}}$.
*   **Weight bytes per layer:** $E \cdot 3 \cdot D \cdot F_{\text{expert}} = 6.44\text{ G}$
    parameters at **1 byte** (fp8) $= 6.44\text{ GB}$, divided by EP. This is the dominant HBM
    term at low batch — see [§4.2](#42-arithmetic-intensity-of-the-routed-expert-gemms).
*   **Note the aspect ratio.** $F_{\text{expert}} = 1{,}024$ against $D = 4{,}096$ makes each
    expert GEMM narrow; combined with 512 experts this is a many-small-GEMM (grouped/ragged)
    problem, not one large one. The benchmark configs set `USE_MOE_SPARSE_CORE=1` and
    `ONEHOT_MOE_PERMUTE_THRESHOLD=32768`, both of which target the routing/permute path; the
    connection to this shape is inferred from the flag names, not from a documented rationale.

#### 3. Shared Expert (1, always active)

*   `shared_expert_gate`: $[D, 1]$, **`bf16`**, scalar sigmoid applied to the shared branch output.
*   **W1 gate/up:** $[D,\ 2 F_{\text{shared}}] = [4096,\ 2048]$;
    **W2 down:** $[F_{\text{shared}},\ D] = [1024,\ 4096]$.
*   **FLOPs:** $6 B_{\text{local}} S \cdot D \cdot F_{\text{shared}}$ (no $K$ factor).
*   Per the MoE skill, the shared expert uses **TP even when the routed experts use EP**. vLLM may
    additionally fuse it into the `FusedMoE` op (`maybe_fuse_shared_experts`, `n_shared_experts=1`),
    which removes a separate GEMM launch but not its FLOPs.

--------------------------------------------------------------------------------

## 4. Precision, Quantization & Memory Footprint

### 4.1. Data Types

`quantization_config`: `quant_method: "fp8"`, **block-wise `[128, 128]`**,
`activation_scheme: "dynamic"`, `weight_per_tensor: false`, `act_per_tensor: false`.

The `modules_to_not_convert` list is perfectly regular across all 60 layers — verified by
classifying all 60 entries, which collapse to exactly two sets:

| Scope | Modules kept in `bf16` |
| :--- | :--- |
| All 45 GDN layers | `linear_attn.conv1d`, `linear_attn.in_proj_a`, `linear_attn.in_proj_b`, `mlp.gate`, `mlp.shared_expert_gate` |
| All 15 GQA layers | `mlp.gate`, `mlp.shared_expert_gate` |
| Global | `lm_head`, `embed_tokens`, the entire vision tower, `mtp.fc`, `mtp.layers.0.mlp.{gate,shared_expert_gate}` |

Everything else — **including `in_proj_qkv`, `in_proj_z`, `out_proj`, `qkv_proj`, `o_proj`, all
routed-expert and shared-expert weights** — is fp8 at 1 byte per parameter.

*   **Weights (fp8 path):** `float8` (1 B/param) + a `float32` scale per $128 \times 128$ block
    (an $\approx 0.024\%$ byte overhead; usually ignorable, but state it if you include it).
*   **Weights (bf16 path):** 2 B/param, per the table above.
*   **Activations:** `bfloat16` (`dtype: "bfloat16"`), dynamically cast to fp8 at each quantized
    GEMM. MXU accumulation is `float32` — see `TYPE_PROMOTION.md` in the roofline references.
*   **GDN recurrent state:** **`float32`** (`mamba_ssm_dtype: "float32"`), 4 B/element.
*   **GDN conv state:** `bfloat16`, 2 B/element.
*   **GQA KV cache:** `KV_CACHE_DTYPE="fp8"` in every `qwen3.5-397b-*` benchmark config → **1
    B/element**. This is a *serving flag, not a checkpoint property* — confirm it from the
    `VLLM_SERVER_CMD` for the job you are modelling rather than assuming it.

### 4.2. Arithmetic intensity of the routed-expert GEMMs

> [!NOTE]
> Everything in this subsection is **modelled**, not measured. It is an analytic bound on where the
> memory/compute crossover sits, useful for ranking candidates; it is not a benchmark result and
> must never be quoted as one.

The routed experts dominate both the parameter count and the HBM traffic, and their arithmetic
intensity is set entirely by the *number* of local tokens — not by how those tokens split between
batch and sequence, and not by $D$ or $F_{\text{expert}}$, which cancel. Using the
MoE skill (`model/common/moe/` in the roofline references)'s EP formulas with
$N_{\text{local}} = B_{\text{local}} S$ local tokens:

$$\text{AI} \;=\; \frac{6 N_{\text{local}} K D F_{\text{expert}}}{(E/\text{EP}) \cdot 3 D F_{\text{expert}} \cdot 1\text{ B}} \;=\; \frac{2 N_{\text{local}} K \cdot \text{EP}}{E}$$

At $K = 10$, $E = 512$, $\text{EP} = 8$ this is $0.3125$ FLOP/byte per local token. The
crossover depends on which v7x figures you price against, and the two roofline methods use
different ones, so both are given. Use the table of the method you are following, and say which
in the result.

**Vendor peak** (the `tpu-roofline` agent, which fills its hardware block from
`index.py get hw-tpu-7x`; per-chip figures / 2 per chiplet):

| Peak used | FLOPS | Balance point | Crossover $N_{\text{local}}$ |
| :--- | ---: | ---: | ---: |
| FP8 | $2{,}307\text{ TFLOPS}$ | $625.2$ FLOP/B | $\approx 2{,}001$ tokens |
| BF16 | $1{,}153.5\text{ TFLOPS}$ | $312.6$ FLOP/B | $\approx 1{,}000$ tokens |

(HBM $= 3{,}690\text{ GB/s}$ per chiplet; fixed HBM floor $0.218\text{ ms}$ per layer.)

**P3-derated** (the `roofline-analysis` skill and its model configs, which price
against the derated per-chiplet figures of `tpu/V7X.md` §2 in the roofline-analysis references,
the baseline its simulator and validation benchmarks use):

| Peak used | FLOPS | Balance point | Crossover $N_{\text{local}}$ |
| :--- | ---: | ---: | ---: |
| FP8 | $1{,}785.6\text{ TFLOPS}$ | $530.7$ FLOP/B | $\approx 1{,}698$ tokens |
| BF16 | $892.8\text{ TFLOPS}$ | $265.3$ FLOP/B | $\approx 849$ tokens |

(HBM $= 3{,}364.9\text{ GB/s}$ per chiplet; fixed HBM floor $0.239\text{ ms}$ per layer.)

In both, the weight bytes per device per layer are
$(E/\text{EP}) \cdot 3 D F_{\text{expert}} = 805\text{ MB}$, which gives the fixed HBM floor per
layer regardless of token count; activation traffic is excluded, so these crossovers are an
*upper* bound on AI and therefore a *lower* bound on the crossover.

So a decode step at $S = 1$ needs $B_{\text{local}}$ in the **thousands** — not the hundreds —
before the routed MoE stops being memory bound. Below that the GEMMs read the entire local expert
bank to do almost no arithmetic. Model the decode MoE as **memory bound** unless the local token
count says otherwise, and recompute the intensity for the actual $K$, $E$ and EP of the job rather
than reusing the table above.

> [!NOTE]
> **MXU contracting-dimension padding.** `model/common/REQUIREMENTs.md` in the roofline references requires
> ceil-padding any contracting dimension below the v7x minimum of **256**. Across the whole text
> decoder the only dimensions that fall below it are the GDN kernel's $D_k = D_v = 128$
> ([§3.1.4](#4-gated-delta-rule-kernel)); every other contraction is $\ge 256$ ($D = 4{,}096$ for
> the projections and the router, $F_{\text{expert}} = F_{\text{shared}} = 1{,}024$ for the down
> projections, $D_h = 256$ exactly for the GQA QK phase). Apply the padding rule to the delta-rule
> matmul terms and say whether you did.

### 4.3. KV Cache and Recurrent State Footprint

For one sequence at context length $S$:

1.  **GQA KV cache (15 layers):**
    $$L_{\text{gqa}} \cdot S \cdot 2 H_{kv} D_h \cdot b_{\text{kv}} = 15 \cdot S \cdot 1024 \cdot b_{\text{kv}}$$
    At $b_{\text{kv}} = 1$ B (fp8): $15{,}360\text{ B} = \mathbf{15.0\text{ KiB per token}}$ — e.g.
    $\approx 2.01\text{ GB}$ at $S = 131{,}072$. At `bf16` it doubles.
2.  **GDN recurrent state (45 layers), $O(1)$ in $S$:**
    $$L_{\text{gdn}} \cdot H_v D_k D_v \cdot 4\text{ B} = 45 \cdot 64 \cdot 128 \cdot 128 \cdot 4 = \mathbf{188.7\text{ MB per sequence}}$$
3.  **GDN conv state (45 layers), $O(1)$ in $S$:**
    $$L_{\text{gdn}} \cdot (K_{\text{conv}} - 1) \cdot D_{\text{conv}} \cdot 2\text{ B} = 45 \cdot 3 \cdot 12288 \cdot 2 = \mathbf{3.32\text{ MB per sequence}}$$

> [!IMPORTANT]
> The $192\text{ MB}$ of $S$-independent GDN state per sequence is a **fixed per-slot cost**: it is
> paid in full whether the sequence is 100 tokens or 100K. Below roughly $S \approx 12.5\text{K}$
> it exceeds the fp8 KV cache. This is what bounds concurrency at short context, and it is the
> opposite of the usual "KV cache dominates" intuition — do not carry that intuition into a
> `max_num_seqs` estimate for this model. See the
> Memory Usage Skill (`memory_usage/` in the roofline references).

--------------------------------------------------------------------------------

## 5. Parameter Count Derivation

Computed from the parameterization above; reproduce rather than trusting the model name.

| Component | Count |
| :--- | ---: |
| Per GDN layer (incl. both RMSNorms) | $118.03\text{ M}$ |
| Per GQA layer (incl. both RMSNorms) | $104.87\text{ M}$ |
| Per MoE block — routed | $6.442\text{ B}$ |
| Per MoE block — shared + router + gate | $14.68\text{ M}$ |
| `embed_tokens` + `lm_head` | $2.034\text{ B}$ |
| **Text decoder total** | $\mathbf{396.35\text{ B}}$ |
| Vision tower (approx., 27 blocks) | $0.45\text{ B}$ |
| **Total** | $\mathbf{396.80\text{ B}}$ |

$396.8\text{B} \approx 397\text{B}$ — the derivation reproduces the name, which is the check that
the parameterization above is right.

**Active parameters per token:** all 60 attention sub-layers ($6.88\text{ B}$) + 60 MoE blocks at
Top-10 ($8.43\text{ B}$) + `lm_head` ($1.017\text{ B}$) $= \mathbf{16.33\text{ B}}$. Adding
`embed_tokens` gives $17.35\text{ B}$, which is the figure the **A17B** in the model name
corresponds to. Use $16.33\text{ B}$ for FLOP estimates — the embedding lookup is a gather, not a
GEMM.

--------------------------------------------------------------------------------

## 6. Out-of-Scope Modules: Vision Tower & MTP Head

Recorded so that a reader knows they exist, not modelled here.

*   **Vision tower** (`vision_config`): 27 blocks, $d = 1{,}152$, intermediate $4{,}304$, 16 heads,
    patch 16, temporal patch 2, spatial merge 2, projecting to `out_hidden_size = 4096`.
    $\approx 0.45\text{ B}$ parameters, entirely `bf16` (all `model.visual.*` are in
    `modules_to_not_convert`). **Every `qwen3.5-397b-*` benchmark config serves with
    `--language-model-only` and `--limit-mm-per-prompt {"image":0,"video":0}`**, so the tower is
    not instantiated on the measured path. Ignore it unless you are explicitly modelling
    multimodal prefill.
*   **MTP head** (`mtp_num_hidden_layers: 1`, `mtp_use_dedicated_embeddings: false`): one extra
    decoder layer plus an `mtp.fc`, for speculative decoding. Present in the checkpoint; **not
    enabled** by the benchmark configs (no speculative-decoding arguments), so it contributes no
    FLOPs and no HBM traffic on the measured path. If a job does enable it, it adds roughly one
    more MoE decoder layer's cost per verified token.

--------------------------------------------------------------------------------

## 7. Parallelism Strategies

The three nightly layouts in `vllm-torchtpu/scripts/vllm/benchmarking/configs/` all run
$\text{TP} \times \text{DP} = 8$ with `ENABLE_EP=true`, `QUANTIZATION="fp8"` and
`KV_CACHE_DTYPE="fp8"`: `qwen3.5-397b-fp8-tp1-dp8-ep.sh` (**the golden layout**),
`-tp2-dp4-ep.sh`, `-tp8-dp1-ep.sh`. A world size of 8 fits the single-node `tpu7x` 2x2x1 recipe
(4 chips / 8 chiplets), but the config files set only TP and DP — the topology comes from the
compute target the job runs on, not from them. Check the slice with `compute inspect`.

> [!IMPORTANT]
> Read TP/DP/EP back from the recipe of the job you are modelling
> (`--tensor-parallel-size`, `--data-parallel-size`, `--enable-expert-parallel`), and the
> topology from `compute inspect`. A typo'd recipe key falls back to the recipe default silently.

### 7.1. Tensor Parallelism (TP)

*   **GDN:** $H_{qk,\text{local}} = H_{qk}/\text{TP}$, $H_{v,\text{local}} = H_v/\text{TP}$;
    $D_{\text{conv},\text{local}} = D_{\text{conv}}/\text{TP}$. The conv is depthwise and the delta
    kernel is per-head, so **no collective occurs inside the GDN kernel**. `in_proj_*` are
    column-parallel; `out_proj` is row-parallel with the All-Reduce.
*   **GQA:** $H_{q,\text{local}} = 32/\text{TP}$. **$H_{kv} = 2$, so at $\text{TP} > 2$ the KV heads
    are replicated, not sharded**: `num_kv_heads = max(1, 2 // TP) = 1` for $\text{TP} \in
    \{4, 8\}$, with each unique head held by $\text{TP}/2$ ranks. The KV cache does **not** shrink
    past $\text{TP} = 2$ — a `tp8-dp1` layout stores 4× the aggregate KV bytes that head-count
    scaling would suggest. The gate shards with Q.
*   **MoE:** router replicated; shared expert sharded on $F_{\text{shared}}$; the attention
    All-Reduce and the MoE All-Reduce are separate collectives unless fused.

### 7.2. Expert Parallelism (EP)

*   512 routed experts partitioned evenly: $E_{\text{local}} = 512 / \text{EP}$ (64 per device at
    $\text{EP} = 8$), i.e. $805\text{ MB}$ of fp8 expert weights per device per layer.
*   **Default collective strategy is Option B (Replicated-Input EP)** per the
    MoE skill (`model/common/moe/` in the roofline references): All-Gather of $B S D \times \text{bytes}$ before the
    experts, Reduce-Scatter (or All-Reduce) after. Dispatch-based All-to-All is for training or on
    explicit instruction only.

--------------------------------------------------------------------------------

## References

*   Tensor Dimension Notation (`NOTATION.md` in the roofline references)
*   Common Requirements (`model/common/REQUIREMENTs.md` in the roofline references)
*   Type Promotion Rules (`TYPE_PROMOTION.md` in the roofline references)
*   GDN Roofline Skill (`model/common/attention/gdn/` in the roofline references)
*   Conv1D Roofline Skill (`model/common/conv1d/` in the roofline references)
*   QKV Projection Skill (`model/common/attention/qkv_proj/` in the roofline references)
*   Global Attention Skill (`model/common/attention/global_attention/` in the roofline references)
*   Output Projection Skill (`model/common/attention/out_proj/` in the roofline references)
*   MoE Roofline Skill (`model/common/moe/` in the roofline references)
*   FFN Roofline Skill (`model/common/ffn/` in the roofline references)
*   Memory Usage Skill (`memory_usage/` in the roofline references)
*   Collective Cost Model (`COLLECTIVE.md` in the roofline references)
*   TPU v7x Specification: `index.py get hw-tpu-7x`

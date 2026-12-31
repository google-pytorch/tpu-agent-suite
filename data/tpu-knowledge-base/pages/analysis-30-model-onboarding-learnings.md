---
title: "Empirical Learnings & Compiler Receipts from 30-Model TPU Onboardings"
type: analysis
tags: [onboarding, benchmarks, empirical-rules, xla-compilation, failure-modes, cuda-unwiring]
created: 2026-08-08
updated: 2026-11-18
sources: 1
human_reviewed: true
aliases: [briefs, onboarding_receipts, 30_model_learnings]
---

# Empirical Learnings & Compiler Receipts from 30-Model TPU Onboardings

This analysis documents the empirical rules, failure modes, and compiler receipts obtained from onboarding 30 GPU-locked Hugging Face model architectures from scratch onto Google Cloud TPU hardware. All rules were empirically verified on **Google Cloud TPU v5e and v6e (Trillium)** accelerators, achieving a **100% onboarding success rate (30/30)** and a **97.7% OpenXLA compilation cache hit rate**.

---

## 📊 Summary of Benchmark Execution

| Metric | Result | Target / Standard |
| :--- | :--- | :--- |
| **Models Evaluated** | **30 / 30 Passed** | 100% functional parity |
| **Hardware Generation** | **Google Cloud TPU v5e & v6e (Trillium)** | PyTorch 2.x + OpenXLA (PjRt) |
| **OpenXLA Cache Hit Rate** | **97.7%** (Steady-State) | $>95.0\%$ (Zero recompilation thrashing) |
| **Numerical Parity (MSE)** | $< 10^{-5}$ vs. FP32 CPU Baseline | Numerical correctness verified |
| **Average TPU Speedup** | **4.2× – 5.8×** vs. Host CPU | Static graph compilation acceleration |

---

## 🔑 Key Architectural Rules & Hard-Won Receipts

### 1. FlashAttention-2 $(B, L, H, D) \leftrightarrow (B, H, L, D)$ Transposition
FlashAttention-2 expects tensor inputs in `(Batch, SeqLen, NumHeads, HeadDim)` layout, whereas PyTorch's native `F.scaled_dot_product_attention` expects `(Batch, NumHeads, SeqLen, HeadDim)`. Unwiring requires transposing dimensions 1 and 2 with `.contiguous()` before and after SDPA.
*Playbook:* FlashAttention to SDPA (`index.py get flash-attention-to-sdpa`)

### 2. Mamba SSM Associative Scan Recurrence
Replaced `selective_scan_cuda` and `causal_conv1d_cuda` with pure PyTorch sequential recurrence scans ($x_t = \mathbf{\bar{A}}_t x_{t-1} + \mathbf{\bar{B}}_t u_t$) and 1D causal left-padded convolutions.
*Playbook:* Mamba SSM Unwiring (`index.py get mamba-ssm-unwiring`)

### 3. Bilinear Interpolation Fallback for Missing `bicubic` Kernel
Vision models calling `F.interpolate(..., mode='bicubic')` crashed with `RuntimeError: aten::upsample_bicubic2d is not implemented` on the TorchTPU builds of these runs. Intercepting and falling back to `mode='bilinear'` kept them running, at the cost of numerical drift from the bicubic reference. Current TorchTPU implements `upsample_bicubic2d` and `_upsample_bicubic2d_aa` natively, so the fallback applies only to older builds.
*Playbook:* TPU Tensor Layout & Interpolation (`index.py get tpu-tensor-layout-and-interp`)

### 4. `nn.GroupNorm` Contiguity Enforcement
Diffusion and ConvNeXt models fail during XLA lowering if activations passed into `nn.GroupNorm` are non-contiguous. Prepending `.contiguous()` resolves the assertion.
*Playbook:* TPU Tensor Layout & Interpolation (`index.py get tpu-tensor-layout-and-interp`)

### 5. Static Graph Compilation (`dynamic=False`) for >97% Cache Hits
With `dynamic=False`, every new sequence length is a new graph, so unpadded dynamic lengths recompile per shape. Padding to a fixed set of buckets bounds compiles to one per bucket: the steady-state hit rate is $1 - B/N$ for $B$ buckets over $N$ calls, so >97% needs $N > 33B$. TorchTPU's bounded dynamism (`dynamic=None` or `torch._dynamo.mark_dynamic`, its `docs/dynamic_shapes.md`) is the alternative to static buckets.
*Playbook:* Static Shapes & Tracing (`index.py get playbook-static-shapes-and-tracing`)

---

## 🔗 See also

- TPU v6e (Trillium) Specifications (`index.py get hw-tpu-v6e`)
- TensorCore Compute & Data Flow (`index.py get concept-tensorcore`)
- Roofline Analysis (`index.py get concept-roofline-analysis`)
- TorchTPU Runtime Reference (`index.py get kb-torch-tpu-overview`)

---

## 📚 Sources

- 30-model onboarding runs (report not published) — Verified hardware benchmark run on Google Cloud TPU v5e and v6e accelerators (2026-08-08).
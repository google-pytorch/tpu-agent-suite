---
title: "Vector Processing Unit (VPU)"
type: concept
tags: [hardware, performance]
created: 2026-08-22
updated: 2026-09-04
sources: 2
human_reviewed: true
---

The VPU is the TensorCore (`index.py get concept-tensorcore`)'s vector arithmetic core: a 2D SIMD machine
handling everything the MXU (`index.py get concept-mxu`) isn't built for — elementwise ops (ReLU, add,
multiply) and reductions. VPU arithmetic runs in fp32 even when matmuls run in lower
precision (source (`index.py get scaling-book-tpus`)).

## Architecture (v5p numbers)

- Shape (8, 128): 128 **lanes** × 8 **sublanes**, 4 independent fp32 ALUs per
  (lane, sublane); most instructions execute in 1 cycle with 2-cycle latency
  (source (`index.py get scaling-book-tpus`)).
- Peak ≈ 8·128·4·1.75 GHz ≈ 7e12 FLOPs/s per core — **~30× below the MXU**, so any op
  forced through the VPU is expensive relative to matmul
  (source (`index.py get scaling-book-tpus`)). The gap widens with the 256×256 MXU: the book's
  current TPU7x numbers are ~9e12 fp32 (1.8e13 packed bf16) vector FLOPs/s against ~1.2e15
  MXU FLOPs/s per core, roughly 64× for bf16 (v6e and TPU7x also run packed bf16 on the VPU)
  (source (`index.py get scaling-book-tpus`)).
- **VREGs**: 64 32-bit vector registers per core (~256 kB; 32 on v4); 3 loads + 1 store to
  VMEM (`index.py get concept-vmem`) per cycle (source (`index.py get scaling-book-tpus`)).

## Sublane vs lane: reduction asymmetry

Intra-lane (sublane-axis, size 8) shuffles take ~1 cycle, so sublane reductions are
cheap (shuffle 4/2/1 + 3 adds). **Cross-lane reductions need the XLU ("cross lane
unit"), which is slow and expensive** — a layout consideration when placing the
reduction axis (source (`index.py get scaling-book-tpus`)). The cost shows inside
compute loops on VMEM-resident data; a standalone reduction streaming from HBM is
memory-bound, and on v6e lane and row reductions ran within 4% of each other
(`index.py get v6e-measured-vpu-memory-limits`).

## Scalar core

A single-threaded control unit fetches/dispatches all instructions and initiates
HBM→VMEM transfers — **one DMA request per cycle per core**, controlling ~4096 VPU ALUs,
the MXUs (2 on TPU7x, 4 on v5p), the XLUs (2 on TPU7x), and the DMA engines. Efficient, but rules out interesting
data-dependent vectorization (source (`index.py get scaling-book-tpus`)).

GPU analogy: a VPU ALU ≈ a CUDA core; a VPU lane ≈ a warp scheduler
(source (`index.py get scaling-book-tpus`)).

## Versus CUDA cores

A v5p has `2 × 4 × 8 × 128 = 8,192` vector ALUs; an H100 has `132 × 4 × 32 = 16,896` CUDA
cores at similar clocks. CUDA cores are SIMT — each thread has its own instruction
pointer, and divergent warps execute both paths with masking — while the VPU is strict
SIMD over contiguous blocks; GPU SMs also switch among up to 64 resident warps to hide
loads where the TPU is single-threaded (scaling-book, Part 12 (`index.py get scaling-book-gpus`)).

## See also

- MXU (`index.py get concept-mxu`), VMEM (`index.py get concept-vmem`)

## Sources

- How to Think About TPUs (scaling-book) (`index.py get scaling-book-tpus`)
- How To Scale Your Model, Part 12: How to Think About GPUs (scaling-book) (`index.py get scaling-book-gpus`)

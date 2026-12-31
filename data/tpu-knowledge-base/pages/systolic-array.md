---
title: "Systolic array"
type: concept
tags: [hardware, performance]
created: 2026-08-22
updated: 2026-08-22
sources: 1
human_reviewed: true
---

A systolic array is a 2D grid of multiply-add ALUs through which operands flow
rhythmically — the compute primitive inside every TPU MXU (`index.py get concept-mxu`).
It exploits matmul's O(n³) compute on O(n²) bytes, which is why it stays compute-bound
where ordinary ALUs starve on bandwidth
(source (`index.py get scaling-book-tpus`)).

## Mechanism

- 128×128 grid (16,384 ALUs; 256×256 on TPU v6e+). Weights (RHS, 128×128) load
  diagonally from above; activations (LHS, 8×128) stream in from the left; partial
  sums flow downward, each cell multiplying and accumulating
  (source (`index.py get scaling-book-tpus`)).
- Fully saturated: one `bf16[8,128] @ bf16[128,128] -> f32[8,128]` per 8 cycles on the
  128×128 arrays before v6e, and one `bf16[8,256] @ bf16[256,256] -> f32[8,256]` per 4 cycles
  on the 256×256 arrays of v6e and later (source (`index.py get scaling-book-tpus`)).
- An initial pipeline bubble while the first weights/activations load; after that,
  new operands stream in bubble-free — large matmuls pipeline efficiently
  (source (`index.py get scaling-book-tpus`)).

## Optimization implications

- Weight dimensions must reach the array size (128, or 256 on v6e and later) or the
  remainder is padded (`index.py get padding`) — and with multiple MXUs per core (2 on v3, v6e
  and TPU7x, 4 on v4/v5), tiling dimensions should exceed array size × #MXUs
  (source (`index.py get scaling-book-tpus`)). The LHS rows stream in 8 at a time, so the
  token or batch axis is not padded to the array size.
- Small matmuls pay the pipeline bubble disproportionately; batch or fuse them.

## See also

- MXU (`index.py get concept-mxu`) — the hardware block wrapping this
- Roofline analysis (`index.py get concept-roofline-analysis`)

## Sources

- How to Think About TPUs (scaling-book) (`index.py get scaling-book-tpus`)

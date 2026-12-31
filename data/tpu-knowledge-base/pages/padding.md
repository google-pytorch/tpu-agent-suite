---
title: "Padding (MXU tiling requirement)"
type: concept
tags: [performance, compiler]
created: 2026-08-22
updated: 2026-09-04
sources: 1
human_reviewed: false
---

TPU matmul operands must fill the MXU (`index.py get concept-mxu`)'s systolic array: weight matrices
are padded to at least 128 per dimension — **256 on TPU v6e**
(source (`index.py get scaling-book-tpus`)) **and later generations**
*(human-reviewed assertion 2026-08-24)* — and smaller axes are padded up in hardware,
spending FLOPs on zeros.

## Optimization implications

- Choose model dimensions (and shard sizes after partitioning!) that are multiples of
  128 (256 on v6e+); a sharded axis that drops below the tile size wastes proportional
  compute. This is about the weight (contracting and output) dimensions; the rows streamed
  through the array (tokens, batch) go in multiples of 8 sublanes, and on v6e small expert
  bins padded to 128 rows ran 1.32× faster than padded to 256
  (`index.py get v6e-measured-moe-kernels`).
- With multiple MXUs per core (2 on v3, v6e and TPU7x, 4 on v4/v5), effective tiling wants
  dimensions above array size × #MXUs — 128 × 4 on v4/v5, 256 × 2 on v6e and TPU7x
  (source (`index.py get scaling-book-tpus`)).
- On v6e the doubled array means shapes that saturated older chips may only 25%-fill
  the MXU (source (`index.py get scaling-book-tpus`)).

## See also

- HLO (`index.py get concept-hlo`) — where a tensor's tiling and padding are visible (`T(8,128)`)

- Systolic array (not indexed), MXU (`index.py get concept-mxu`)

## Sources

- How to Think About TPUs (scaling-book) (`index.py get scaling-book-tpus`)

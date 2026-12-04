---
title: "Kernel class: cross-chip / collective (ring attention, in-kernel collectives)"
type: concept
tags: [tpu-kernel-development, kernel-class, collective, ici, rdma, pallas, briefs-tier]
created: 2026-07-22
updated: 2026-07-22
sources: 0
human_reviewed: false
---

**Route here when** the op spans chips: ring attention, in-kernel all-gather/reduce-scatter, sharded contractions. (No local benchmark op-points yet — this page is a stub carrying the transferable strategy; extend when the first family lands.)

- **Strategy**: chunk the contraction/sequence axis and overlap — compute chunk i while chunk i−1's collective is in flight over ICI (the collective-matmul pattern); implement with the RDMA/semaphore primitives (Pallas distributed kernels (`index.py get pallas-distributed`); the API is in [pallas-tpu-reference](pallas-tpu-reference.md) (`index.py get pallas-tpu-reference`)).
- **Plan against the topology, not the marketing number**: ICI is nearest-neighbor (distant chips hop), wraparound exists only on axes that are a multiple of a full 4×4×4 cube on 3D-torus generations, or of size 16 on v5e/v6e, stated bandwidth is bidirectional — a one-direction pattern gets half (ici-roofline (`index.py get concept-ici`)).
- Overlap wins only when collective latency fits inside the adjacent compute window — verify with the profile, don't assume.

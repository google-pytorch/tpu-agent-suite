---
title: TPU v7x (Ironwood) Hardware Overview
type: hardware
tags:
- hardware
created: '2026-10-03'
human_reviewed: false
source_ids:
- cloud-tpu-7x
- xla-scoped-vmem
- openxla-tiled-layout
- openxla-sparsecore
- tpu-info-chips
- ironwood-performance
- tpu-system-architecture
- jax-tpu-info
- scaling-book-tpus
generation_recipe: overview.recipe.json
pinned: true
critical_fields: [peak_bf16, peak_fp8, hbm_capacity, hbm_bw, ici_bw_per_chip, ici_bw_per_link, ici_links, ici_topology, pod, d2d, tensorcores_per_chip, mxu_min_dim, vmem_per_core, sparsecores_per_chip]
---

# TPU v7x (Ironwood) Hardware Overview

## Chip Compute and Architecture

TPU7x (code-named Ironwood) is Google Cloud's seventh-generation TPU, targeted at large-scale artificial intelligence training and inference [^cloud-tpu-7x]. The physical package employs a dual-chiplet architecture rather than a single monolithic core, housing two distinct chiplets interconnected by a high-speed die-to-die (D2D) interface [^cloud-tpu-7x]. Vendor documentation states this D2D link delivers six times the bandwidth of a one-dimensional inter-chip interconnect (ICI) link [^cloud-tpu-7x].

Each individual chiplet constitutes a self-contained execution unit containing one TensorCore, two SparseCores, and its own dedicated memory space [^cloud-tpu-7x]. Across the full physical chip, compute resources total two TensorCores and four SparseCores [^cloud-tpu-7x]. TensorCores execute dense linear algebra via Matrix Multiply Units (MXUs), while SparseCores provide specialized tiled execution for memory-bound, irregular data access patterns, such as embedding lookups in large embedding models [^cloud-tpu-7x] [^openxla-sparsecore].

Under vendor-claimed peak ratings, a single TPU7x chip provides 2307 TFLOPs of BF16 compute and 4614 TFLOPs of FP8 compute [^cloud-tpu-7x]. The generic OpenXLA layout reference describes vector processing aligned with 32-bit vector registers structured around `8x128` tiles, applying packed sub-byte or multi-level tiling layouts for smaller datatypes such as BF16 `(8,128)(2,1)` and 8-bit `(8,128)(4,1)` [^openxla-tiled-layout].

| Attribute | Per Chiplet | Per Full Chip |
| :--- | :--- | :--- |
| TensorCores | 1 [^cloud-tpu-7x] | 2 [^cloud-tpu-7x] |
| SparseCores | 2 [^cloud-tpu-7x] | 4 [^cloud-tpu-7x] |
| Peak BF16 Compute (Vendor Claim) | Unspecified | 2307 TFLOPs [^cloud-tpu-7x] |
| Peak FP8 Compute (Vendor Claim) | Unspecified | 4614 TFLOPs [^cloud-tpu-7x] |
| Inter-Chiplet D2D Bandwidth | 6× 1D ICI link speed [^cloud-tpu-7x] | Not applicable |

## Memory Hierarchy and Buffer Limits

The TPU7x memory architecture is organized into three principal layers:

- **High-Bandwidth Memory (HBM):** Total on-package HBM capacity is 192 GiB per chip, 96 GiB per chiplet [^cloud-tpu-7x] [^tpu-info-chips]. *(knowledge base note: the tpu_info chip table also gives 192 GiB per chip, which the runtime exposes as two devices of 96 GiB.)* Total aggregate HBM bandwidth is rated at 7380 GBps per chip (described alternatively as approximately 7.37 TB/s) [^cloud-tpu-7x]. HBM holds primary model parameters, optimizer states, heap objects, and SparseCore embedding tables [^cloud-tpu-7x] [^openxla-sparsecore].
- **Vector Memory (VMEM) vs. Physical SRAM:** Each TensorCore couples to high-bandwidth on-chip static random-access memory (SRAM) operating as Vector Memory (VMEM), providing scratchpad staging directly for the MXU [^cloud-tpu-7x] [^xla-scoped-vmem]. Each TensorCore has 64 MiB of VMEM [^ironwood-performance]; the usable software allocation limit for instruction-scoped VMEM managed by the XLA compiler is strictly bounded to 65,472 KiB or 67,043,328 bytes (63.9375 MiB, derived; the source labels this approximately 63.9 MB) [^xla-scoped-vmem]. Exceeding this usable ceiling during custom kernel compilation triggers an `E1001: Scoped Vmem OOM` error [^xla-scoped-vmem].
- **Host Memory:** Four TPU chips interface to host CPU memory via PCIe, providing a path to offload activations and optimizer states under heavy memory pressure, though at lower transfer speeds than HBM [^cloud-tpu-7x].

| Memory Tier | Allocation / Capacity | Bandwidth / Scope |
| :--- | :--- | :--- |
| HBM (Chip Total) | 192 GiB [^cloud-tpu-7x] [^tpu-info-chips] | 7380 GBps (~7.37 TB/s) [^cloud-tpu-7x] |
| HBM (Per Chiplet) | 96 GiB [^cloud-tpu-7x] [^tpu-info-chips] | Dedicated local address space [^cloud-tpu-7x] |
| Usable Scoped VMEM Limit | 65,472 KiB / 67,043,328 bytes (63.9375 MiB, derived) [^xla-scoped-vmem] | Compiler-managed per-instruction limit [^xla-scoped-vmem] |
| Physical On-Chip VMEM SRAM | 64 MiB per TensorCore [^ironwood-performance] | Higher bandwidth than HBM to MXU [^cloud-tpu-7x] |

## Interconnect and Pod Scale

TPU7x chips form a 3D mesh and 3D torus network topology utilizing direct optical or electrical Inter-Chip Interconnect (ICI) channels [^cloud-tpu-7x].

- **ICI Bandwidth:** Each chip delivers 1200 GBps of bidirectional ICI bandwidth, over six ICI links of 200 GBps bidirectional each, 400 GBps per axis [^cloud-tpu-7x].
- **Pod Scale:** A full TPU7x Pod encompasses 9,216 chips [^cloud-tpu-7x].
- **Datacenter Network (DCN):** Each chip features an independent DCN network bandwidth of 100 Gbps for external communication across hosts and clusters [^cloud-tpu-7x].

## Slice and Host Configurations

All TPU7x deployments operate using full-host, 4-chip virtual machine nodes running the `tpu7x-standard-4t` machine type [^cloud-tpu-7x]. Topologies larger than 64 chips are built from modular 4x4x4 "cubes" containing 64 chips each [^cloud-tpu-7x].

### Host Machine Specifications
- **Machine Type:** `tpu7x-standard-4t` [^cloud-tpu-7x]
- **Chips per VM / Host:** 4 chips [^cloud-tpu-7x]
- **Host vCPUs:** 224 vCPUs [^cloud-tpu-7x]
- **Host RAM:** 960 GB [^cloud-tpu-7x]
- **NUMA Nodes:** 2 NUMA nodes per VM [^cloud-tpu-7x]
- **Attached Storage:** Hyperdisk Balanced (default VM boot disk) and Hyperdisk ML [^cloud-tpu-7x]

### Supported 3D Topology Slices

| Topology (Xx Yx Z) | TPU Chips | Hosts | VMs | Cubes | Deployment Scope |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2x2x1 | 4 | 1 | 1 | 1/16 [derived] | Single-host [^cloud-tpu-7x] |
| 2x2x2 | 8 | 2 | 2 | 1/8 [derived] | Multi-host [^cloud-tpu-7x] |
| 2x2x4 | 16 | 4 | 4 | 1/4 [derived] | Multi-host [^cloud-tpu-7x] |
| 2x4x4 | 32 | 8 | 8 | 1/2 [derived] | Multi-host [^cloud-tpu-7x] |
| 4x4x4 | 64 | 16 | 16 | 1 | Multi-host [^cloud-tpu-7x] |
| 4x4x8 | 128 | 32 | 32 | 2 | Multi-host [^cloud-tpu-7x] |
| 4x8x8 | 256 | 64 | 64 | 4 | Multi-host [^cloud-tpu-7x] |
| 8x8x8 | 512 | 128 | 128 | 8 | Multi-host [^cloud-tpu-7x] |
| 8x8x16 | 1024 | 256 | 256 | 16 | Multi-host [^cloud-tpu-7x] |
| 8x16x16 | 2048 | 512 | 512 | 32 | Multi-host [^cloud-tpu-7x] |

*(Note: Cube counts for topologies below 64 chips represent fractional cube multiples [derived]).*

## Software and Operational Constraints

- **Framework Compatibility:** Workloads must use JAX or PyTorch. TensorFlow is explicitly unsupported on TPU7x [^cloud-tpu-7x].
- **Device Exposure:** Software frameworks treat the dual-chiplet package as two distinct devices per physical chip [^cloud-tpu-7x]. In JAX, an extra fourth dimension is added to the topology matrix to differentiate between chiplets, requiring collective communication routines over the internal D2D link to bridge chiplet memory spaces [^cloud-tpu-7x].
- **Infrastructure Environments:** TPU7x is accessible through Google Kubernetes Engine (GKE) and Compute Engine [^cloud-tpu-7x]. It supports GKE "All Capacity mode" reservations, granting access to all reserved capacity without hold-backs, alongside visibility into physical topology, utilization, and health metrics [^cloud-tpu-7x].
- **Custom Kernel Tuning:** Pallas kernels running on TensorCores must fit instruction-scoped allocations within the 63.9MB VMEM limit; block and tile dimensions must be tailored accordingly using compiler flags (`--xla_tpu_scoped_vmem_limit_kib`) or kernel parameters (`vmem_limit_bytes`) [^cloud-tpu-7x] [^xla-scoped-vmem].

## Roofline inputs

Every field roofline.py's `Hardware` and cost_estimator's `_TpuGenInfo` read,
and every precision a source states. Values are per chip unless the unit
says otherwise; frameworks expose each chiplet as a device, so a roofline
works per TensorCore. The fields in `critical_fields` must stay stated: a
regeneration of this page that leaves one `not stated` is refused.

| Field | Roofline name | Value | Unit | Source |
| :--- | :--- | :--- | :--- | :--- |
| peak_bf16 | peak_bf16 | 2307 | TFLOPs bf16 per chip; 1153.5 per TensorCore (derived) | vendor [^cloud-tpu-7x] |
| peak_fp8 | peak_fp8 | 4614 | TFLOPs FP8 per chip; 2307 per TensorCore (derived) | vendor [^cloud-tpu-7x] [^ironwood-performance] |
| peak_int8 | none | not stated | | JAX records it as "Not Available" [^jax-tpu-info] |
| peak_int4 | none | not stated | | JAX records it as "Not Available" [^jax-tpu-info] |
| peak_fp4 | none | not stated | | |
| peak_vpu_bf16 | peak_vpu_bf16 | 1.8e13 | bf16 FLOPs/s per TensorCore (estimate at about 2.2 GHz) | scaling book [^scaling-book-tpus] |
| peak_vpu_fp32 | peak_vpu_fp32 | 9e12 | fp32 FLOPs/s per TensorCore (estimate at about 2.2 GHz) | scaling book [^scaling-book-tpus] |
| hbm_capacity | hbm_capacity | 192 | GiB per chip; 96 per chiplet | vendor [^cloud-tpu-7x] [^tpu-info-chips] |
| hbm_bw | hbm_bw | 7380 | GBps per chip; 3690 per chiplet (derived, assumes an even split) | vendor [^cloud-tpu-7x] |
| ici_bw_per_chip | none | 1200 | GBps bidirectional per chip; 400 per axis | vendor [^cloud-tpu-7x] |
| ici_links | none | 6 | ICI links per chip | vendor [^cloud-tpu-7x] |
| ici_bw_per_link | none | 200 | GBps bidirectional per link | vendor [^cloud-tpu-7x] |
| ici_bw | ici_bw, link_bw_oneway | 1.0e11 | bytes/s one-way per link, half the 200 GBps bidirectional per link stated in the row above | vendor [^cloud-tpu-7x] |
| ici_topology | ndim | 3D torus | 3D mesh; slices of 64 or more chips are 4x4x4 cubes in a 3D torus; ndim 3 | vendor [^cloud-tpu-7x] |
| pod | slice_dims | 9216 | chips per Pod (144 cubes); slices AxBxC with A, B, C multiples of 4 | vendor [^cloud-tpu-7x] |
| full_axis | full_axis | none | wraparound only on whole 4x4x4 cubes, through the optical switches | scaling book [^scaling-book-tpus] |
| hop_latency | hop_latency | not stated | | |
| d2d | d2d | 2 | chiplets per chip, joined by a die-to-die (D2D) interface | vendor [^cloud-tpu-7x] |
| d2d_bw | d2d_bw | 6.0e11 | bytes/s one-way (derived: the vendor's six times a 1D ICI link, x the 1.0e11 `ici_bw` row) | vendor [^cloud-tpu-7x] |
| tensorcores_per_chip | none | 2 | TensorCores per chip, 1 per chiplet | vendor [^cloud-tpu-7x] |
| mxus_per_core | none | 2 | MXUs per TensorCore | JAX [^jax-tpu-info], scaling book [^scaling-book-tpus] |
| mxu_min_dim | mxu_min_dim | 256 | 256 x 256 multiply-accumulators per MXU | vendor [^tpu-system-architecture] |
| vmem_per_core | none | 64 | MiB VMEM per TensorCore | vendor [^ironwood-performance]; JAX agrees [^jax-tpu-info] |
| sparsecore_vmem | sparsecore_vmem_bytes | 8 | MiB per SparseCore (derived: 16 subcores x 512 KiB); not the TensorCore's VMEM, which is the row above | JAX [^jax-tpu-info] |
| sparsecores_per_chip | none | 4 | SparseCores per chip, 2 per chiplet | vendor [^cloud-tpu-7x] |
| dcn | none | 100 | Gbps per chip | vendor [^cloud-tpu-7x] |

JAX lists no native int8 or int4 matmul for TPU7x [^jax-tpu-info]; that is
not a vendor statement, so those rows stay `not stated`.

## Gaps and Unspecified Specifications

Certain technical specifications for TPU7x are not detailed in the supplied evidence:

- **SPMEM Size:** The vendor page and the OpenXLA SparseCore reference do not give the SparseCore scratchpad (SPMEM) capacity [^cloud-tpu-7x] [^openxla-sparsecore]; JAX's chip table gives 512 KiB per vector subcore, 8 MiB per SparseCore (the `sparsecore_vmem` row above) [^jax-tpu-info]. VMEM is 64 MiB per TensorCore [^ironwood-performance].
- **Clock Frequencies and Core Microarchitecture:** Operating clock frequencies, SparseCore tile counts, and SIMD widths for TPU7x remain unspecified on the vendor page [^cloud-tpu-7x] [^openxla-sparsecore]. MXU dimensions and count are in the roofline table above.
- **Thermal and Power Envelopes:** Thermal Design Power (TDP), electrical requirements, and physical server chassis form factors are undocumented [^cloud-tpu-7x].
- **Availability Timeline:** General availability dates, regional cloud availability, and pricing tiers are omitted [^cloud-tpu-7x].

## Detailed memory and profiling

See [the generation-specific memory and buffer reference](memory-buffers.md) for tile sizing, padding and XProf inspection.

<!-- sources:generated:start -->

## References

[^cloud-tpu-7x]: [Google Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x). specification. Generation specifications, topology and host configurations. Includes cross-generation comparison figures. URL checked 2026-10-03.

[^xla-scoped-vmem]: [OpenXLA E1001: scoped VMEM OOM](https://github.com/openxla/xla/blob/main/docs/errors/error_1001.md). compiler-reference. Typical usable scoped allocation limits, not physical SRAM totals. URL checked 2026-10-03.

[^openxla-tiled-layout]: [OpenXLA tiled layout](https://github.com/openxla/xla/blob/main/docs/tiled_layout.md). compiler-reference. Tiling and padding; not generation-specific physical capacities. URL checked 2026-10-03.

[^openxla-sparsecore]: [OpenXLA SparseCore](https://github.com/openxla/xla/blob/main/docs/sparsecore.md). architecture-reference. SparseCore organization, scratch sizing and embedding stack estimates. URL checked 2026-10-03.

[^ironwood-performance]: [TPU7x (Ironwood) performance optimizations](https://docs.cloud.google.com/tpu/docs/ironwood-performance). specification. FP8 peak and VMEM per TensorCore. URL checked 2026-10-25.

[^tpu-system-architecture]: [Cloud TPU system architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm). specification. MXU dimensions per generation. URL checked 2026-10-25.

[^jax-tpu-info]: [JAX tpu_info.py](https://github.com/jax-ml/jax/blob/ab54161869a7b637c128f8ebb3ca5114755ca140/jax/_src/tpu_info.py). compiler-reference. Per-TensorCore VMEM, MXU count and dtype support, from JAX's own table; not a vendor spec. URL checked 2026-10-25.

[^scaling-book-tpus]: [How to Think About TPUs](https://jax-ml.github.io/scaling-book/tpus/). secondary-source. One-way ICI per link and VPU throughput estimates. URL checked 2026-10-25.

<!-- sources:generated:end -->

[^tpu-info-chips]: [tpu_info chip table](https://github.com/AI-Hypercomputer/cloud-accelerator-diagnostics/blob/main/tpu_info/tpu_info/device.py). code-reference. `TpuChip`: HBM per chip in GiB (`hbm_gib`) and devices per chip, the table `compute inspect` sizes from; checked at commit 35b5377566aa. URL checked 2026-10-27.

# Analytic Roofline Sources, Citation Tags, and Unit Conventions

Every numeric parameter in `hardware/*.json` has an entry in that file's
`sources` map. Code constants that are not definitional carry an inline comment
that either cites a public source or is explicitly labeled `ASSUMPTION:` /
`A (assumption):`.

## Citation prefixes

* **C:** the value is stated directly in the cited public source.
* **D:** the value is derived from the cited public source; the formula is
  written out (for example `7380 GB/s/chip ÷ 2 TensorCores/chip`).
* **A (assumption):** a modeling assumption or illustrative value that is not
  published in a primary source. Tags inside an assumption point at
  supporting context, not at a source that states the number.

## Citation tags

Tag           | Public source
------------- | ------------------------------------------------------------
`[CT-7x]`     | Google Cloud TPU documentation, *TPU7x (Ironwood)*: https://cloud.google.com/tpu/docs/tpu7x (includes the v5p / v6e / TPU7x comparison table)
`[CT-v6e]`    | Google Cloud TPU documentation, *TPU v6e (Trillium)*: https://cloud.google.com/tpu/docs/v6e
`[CT-v5p]`    | Google Cloud TPU documentation, *TPU v5p*: https://cloud.google.com/tpu/docs/v5p
`[CT-v5e]`    | Google Cloud TPU documentation, *TPU v5e*: https://cloud.google.com/tpu/docs/v5e
`[CT-arch]`   | Google Cloud TPU documentation, *System architecture*: https://cloud.google.com/tpu/docs/system-architecture-tpu-vm
`[JAX-TI]`    | JAX open-source repository (`jax-v0.12.0`), `jax/_src/tpu_info.py`: https://github.com/jax-ml/jax/blob/jax-v0.12.0/jax/_src/tpu_info.py
`[SB]`        | *How to Scale Your Model*, TPU chapter: https://jax-ml.github.io/scaling-book/tpus/ (other chapters are cited by full URL)
`[FA2]`       | Dao, *FlashAttention-2* (2023): https://arxiv.org/abs/2307.08691

## Hardware parameter semantics and units

All rates are per preset device (per TensorCore for TPU7x in `tpu_v7x.json`,
per Megacore chip for TPU v5p in `tpu_v5p.json`, per chip for TPU v6e in
`tpu_v6e.json` and TPU v5e in `tpu_v5e.json`), unless noted otherwise.

Parameter                 | Unit     | Meaning
------------------------- | -------- | ---------------------------------------
`Peak_MXU_BF16`           | TFLOP/s  | Dense BF16 matrix-unit peak.
`Peak_MXU_FP8`            | TFLOP/s  | Dense FP8 matrix-unit peak.
`Peak_VPU`                | TFLOP/s  | Default vector/elementwise throughput (packed BF16 rate on TPU v6e/TPU7x [SB]; FP32 rate on TPU v5p/v5e).
`Peak_VPU_BF16`           | TFLOP/s  | BF16 vector/elementwise VPU throughput (18.0 TFLOP/s per TensorCore on TPU7x [SB]; heuristic assumption on v6e/v5p/v5e).
`Peak_VPU_FP32`           | TFLOP/s  | FP32 vector/elementwise VPU throughput (9.0 TFLOP/s per TensorCore on TPU7x [SB]; heuristic assumption on v6e/v5p/v5e).
`BW_HBM`                  | GB/s     | HBM bandwidth (decimal: 1 GB/s = 1e9 B/s).
`BW_ICI`                  | GB/s     | One-way bandwidth of one physical ICI link.
`ICI_LINK_SHARING`        | -        | Number of preset devices that share one chip's ICI links (2 on TPU7x: two TensorCores per chip). The per-link collective estimator divides the per-device ICI egress by this factor in flat collectives, `AllToAll`, and default `"ici_first"` hierarchical EP; `fsdp_core_to_core_phase` and opt-in `"d2d_first"` EP use unshared chip ICI bandwidth (see ASSUMPTION note below). Optional; treated as 1 when absent.
`BW_D2D`                  | GB/s     | One-way die-to-die (TensorCore-to-TensorCore) bandwidth inside a multi-die package.
`BW_DCN`                  | GB/s     | Data-center-network egress bandwidth per preset device.
`HBM_CAPACITY_GB`         | **GiB**  | HBM capacity (1 GiB = 2^30 B). The name is historical; TPU sources publish GiB.
`VMEM_CAPACITY_MB`        | **MiB**  | On-chip VMEM/SRAM capacity (1 MiB = 2^20 B).
`ICI_AXES`                | -        | Number of torus axes.
`ICI_DIRECTIONS_PER_AXIS` | -        | Directions per axis (2 for a bidirectional ring).
`ICI_TORUS_MIN_AXIS`      | chips    | Minimum physical axis length required for wraparound torus links (axes shorter than this or length <= 2 default to open-mesh links). Optional.
`ICI_SLICE_CHIPS`         | chips    | Physical chip count in one ICI-connected slice/pod. Cross-pod collectives beyond this count decompose across DCN and intra-pod ICI. Optional.
`ICI_LATENCY_US`          | µs       | Per-hop ICI/D2D link latency (assumption; used only by `roofline_with_link_latency`).
`DCN_LATENCY_US`          | µs       | Per-hop DCN link latency (optional assumption; used only by `roofline_with_link_latency`, defaulting to `ICI_LATENCY_US` when omitted).
`MXU_DIM`                 | elements | Systolic-array side length used for padding and low-contraction derating.

ASSUMPTION: Hierarchical EP scheduling (`ep_hierarchical_order`) on multi-core
packages (`ICI_LINK_SHARING > 1`, e.g., dual-core TPU7x with separate per-core
HBM stacks):
- `"ici_first"` (default): Models separate per-core HBM stacks by moving
  `(n_chips - 1) / EP` per core over shared per-core ICI (equivalently one
  consolidated chip-copy `(n_chips - 1) / n_chips` over unshared `chip_ici_bw`),
  plus `(c_share - 1) / c_share` D2D fan-out between the cores on a chip —
  consistent with `fsdp_core_to_core_phase` and matching benchmarks that state
  an ICI-then-D2D schedule.
- `"d2d_first"` (opt-in): Idealized model where intra-chip D2D gathers `1 / EP`
  shards (`(c_share - 1) / EP` volume) and inter-chip ICI delivers
  `(n_chips - 1) / n_chips` over unshared `chip_ici_bw` assuming zero post-ICI
  D2D broadcast (requires hardware/ICI multicast into both HBM stacks).

The analytic_roofline HBM and VMEM budget checks convert required bytes into GiB (2^30)
and MiB (2^20) before comparing them against `HBM_CAPACITY_GB` and
`VMEM_CAPACITY_MB`.

## Multi-pod AllToAll assumptions (`core/collective.py`)

* **ICI bypass for cross-pod tokens (`pod_vol_scale = 1 / n_pods`):** When an
  AllToAll spans multiple pods (`n_pods = n_chips / ICI_SLICE_CHIPS > 1`),
  cross-pod tokens (`(n_pods - 1) / n_pods` of raw volume) are assumed to
  traverse direct switched host-to-host DCN bypassing intra-pod ICI; intra-pod
  ICI carries only the local `1 / n_pods` fraction (`pod_vol_scale = 1 / n_pods`).
* **DCN hop latency separation (`roofline_with_link_latency`):** Multi-pod
  AllToAll prices `max(n_pods - 1, 1)` DCN hops at `DCN_LATENCY_US` separately
  from intra-pod ICI chip hops (`chip_hops`) and intra-chip D2D hops
  (`d2d_hops`) priced at `ICI_LATENCY_US`; generic and AllToAll `BW_DCN`
  collectives (such as multi-slice DP gradient `AllReduce`) also price hops at
  `DCN_LATENCY_US`. Because the TPU hardware JSON presets do not specify a
  published DCN latency, `DCN_LATENCY_US` falls back to `ICI_LATENCY_US` when
  omitted unless overridden by a preset or caller.

## Gated DeltaNet (GDN) Modeling Conventions & Assumptions

* `gdn_non_chunked_prefill` (default `false`): By default, `attention/gdn`
  `compute_prefill` models the chunked parallel scan (`4x` MXU FLOPs per
  state element, matching `gdn.md` and `compute_training`). Setting
  `gdn_non_chunked_prefill: true` opts into an explicit `ASSUMPTION:` that
  serving prefill executes the non-chunked per-token decode recurrence (`6x` MXU
  + per-token VPU state decay, add, delta, beta scaling/gate, and Q/K L2 norm).
* `attention/gdn` decode (and opt-in non-chunked prefill) MM2 batching
  (`ASSUMPTION:`): The fused core recurrent kernel batches MM1 (`k @ S`), MM2
  (`k @ delta^T`, a rank-1 outer product update), and MM3 (`q @ S`) together as
  `n_mat=3` with `contraction_dim="D_k_lin"` on the state-dtype MXU pipe rather
  than pricing MM2 as an isolated `k=1` GEMM under MXU contraction padding or
  low-contraction half-rate rules.

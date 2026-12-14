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
`ICI_LINK_SHARING`        | -        | Number of preset devices that share one chip's ICI links (2 on TPU7x: two TensorCores per chip). The per-link collective estimator divides the per-device ICI egress by this factor. Optional; treated as 1 when absent.
`BW_D2D`                  | GB/s     | One-way die-to-die (TensorCore-to-TensorCore) bandwidth inside a multi-die package.
`BW_DCN`                  | GB/s     | Data-center-network egress bandwidth per preset device.
`HBM_CAPACITY_GB`         | **GiB**  | HBM capacity (1 GiB = 2^30 B). The name is historical; TPU sources publish GiB.
`VMEM_CAPACITY_MB`        | **MiB**  | On-chip VMEM/SRAM capacity (1 MiB = 2^20 B).
`ICI_AXES`                | -        | Number of torus axes.
`ICI_DIRECTIONS_PER_AXIS` | -        | Directions per axis (2 for a bidirectional ring).
`ICI_LATENCY_US`          | µs       | Per-hop link latency (assumption; used only by `roofline_with_link_latency`).
`MXU_DIM`                 | elements | Systolic-array side length used for padding and low-contraction derating.

The analytic_roofline HBM and VMEM budget checks convert required bytes into GiB (2^30)
and MiB (2^20) before comparing them against `HBM_CAPACITY_GB` and
`VMEM_CAPACITY_MB`.

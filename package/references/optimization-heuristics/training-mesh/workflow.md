---
scripts:
- scripts/optimization-heuristics/training_mesh/cli.py
- scripts/optimization-heuristics/training_mesh/oss_sharding_rules.py
- scripts/optimization-heuristics/training_mesh/sharding_adapter.py
references:
- references/optimization-heuristics/training-mesh/analyzer.md
- references/optimization-heuristics/training-mesh/proposal.md
---
# Training mode — trainer mesh attribution, topology fit, portfolio, compile verification

Training mode answers "how should this **training** job's mesh change" from its
measured profile: which mesh axes its collectives run on, whether a mesh fits
the physical torus, a ranked portfolio of mesh moves, and whether a compiled
change actually landed. It proposes only; every number is a model or a parse,
never a measurement. It works on SPMD trainer axes (`data`, `fsdp`, `tensor`,
`sequence`/`context`, `expert`, `replica`), never on a vLLM serving layout,
which is plan / propose mode's.

Inputs come from the request's `training` object. Return `invalid_input` with `missing`
naming any missing one, never a guessed value: exported XProf JSON (`op_profile.json`,
optionally `memory_profile.json`, `memory_viewer.json`, `megascale_stats.json`,
`overview_page.json`), the current mesh, the slice topology and platform, and
batch size, sequence length and head counts for portfolio legality. When only a
raw capture exists, ask {{agent:tpu-diagnostics}} to export the JSON tables;
never parse `.xplane.pb` yourself.

Read {{reference:optimization-heuristics/training-mesh/analyzer.md}} before
interpreting collective attribution, and
{{reference:optimization-heuristics/training-mesh/proposal.md}} before
customizing portfolio slots, split-axis overrides or compile verdicts.

## Workflow Overview

```
Phase 1: Profile & Architecture Attribution  ──►  cli.py breakdown
Phase 2: Topology Fit & 7-Slot Portfolio     ──►  cli.py check-topology / plan-topology / rank-portfolio
Phase 3: Trainer Mesh & HBM Gate              ──►  cli.py validate-model
Phase 4: AOT HLO Compile Verification        ──►  cli.py verify-compile
```

Read {{reference:optimization-heuristics/training-mesh/analyzer.md}} before interpreting collective attribution or serving HBM headroom, and read {{reference:optimization-heuristics/training-mesh/proposal.md}} before customizing portfolio slots, split-axis overrides, or AOT compile verdicts.

---

## Phase 1 — Profile & Architecture Attribution

1. **Obtain exported profile JSONs**:
   - If the workspace or `{{runs}}/<run_id>/artifacts/` already contains exported XProf JSON files (`<work_dir>/op_profile.json`, optional `<work_dir>/memory_profile.json`, `<work_dir>/memory_viewer.json`, `<work_dir>/megascale_stats.json`, `<work_dir>/overview_page.json`), pass them directly to {{script:optimization-heuristics/training_mesh/cli.py}}.
   - Otherwise, delegate to {{agent:tpu-diagnostics}} to export the HLO op profile and memory breakdown JSON artifacts from the target capture.
2. **Attribute collective time to mesh axes and semantic roles**:

   ```bash
   python3 {{script:optimization-heuristics/training_mesh/cli.py}} breakdown \
     --ops-json <work_dir>/op_profile.json \
     --mesh '{"fsdp":8,"tensor":4,"expert":2}' \
     --output-format json
   ```

   Inspect (keys of the JSON output):
   - `collective_pct`: collective and async-wait time as % of profiled op time; `groups`: each collective group with its `kind`, `role`, `axes` label and `pct`. An `axes` label of `ambiguous: <a> or <b>` means two axis subsets have the same size and nothing in the HLO tells them apart.
   - `roles`: % per role, using the strings `MoE routing`, `KV gather (sequence)`, `ring / permute`, `tensor: collective matmul`, `activations / other`, `weights: FSDP gather / gradient`, `global (all devices)` and `host offload` (suffixed ` (by shape)` when inferred from shapes).
   - `per_axis` and `largest_reducible`: the time a move between mesh axes can shrink, per axis and for the largest (role, axes) group. They leave out `weights: FSDP gather / gradient`, `global (all devices)` and `host offload`, and any group labeled `all axes (global)`.

---

## Phase 2 — Topology Alignment & Ranked 7-Slot Portfolio

1. **Verify physical 2D/3D torus mapping and slice sizing**:

   ```bash
   python3 {{script:optimization-heuristics/training_mesh/cli.py}} check-topology \
     --mesh '{"fsdp":8,"tensor":4,"expert":2}' \
     --topology 4x4x4 \
     --platform v5p \
     --output-format json
   ```

   `buildable: true` with `fits_without_split: false` means the mesh needs `allow_split_physical_axes=True`; here `fsdp=8` cannot own whole 4-chip dimensions.

   When onboarding a workload onto a new TPU generation (`v4`, `v5e`, `v5p`, `v6e`, `tpu7x`), generate a hardware-aware slice and torus onboarding plan:

   ```bash
   python3 {{script:optimization-heuristics/training_mesh/cli.py}} plan-topology \
     --source-chips 64 \
     --source-platform v5p \
     --target-platform tpu7x \
     --memory-per-chip-gib 70.0 \
     --output-format json
   ```

2. **Enumerate legal factor moves or generate the ranked 7-proposal portfolio**:

   - To inspect every legal single-step pairwise power-of-two factor move (`donor ÷ k`, `receiver × k`):

     ```bash
     python3 {{script:optimization-heuristics/training_mesh/cli.py}} enumerate \
       --mesh '{"data":1,"fsdp":8,"tensor":4,"sequence":1,"expert":2}' \
       --topology 4x4x4 \
       --batch-size 128 \
       --sequence-length 8192 \
       --num-heads 64 \
       --num-kv-heads 8 \
       --output-format table
     ```

   - To combine XProf op-profile attribution, dynamic HBM headroom, DCN stall metrics, physical torus alignment, and architecture divisibility into a diverse 7-slot portfolio (`--num-proposals`, default `DEFAULT_NUM_PROPOSALS = 7`):

     ```bash
     python3 {{script:optimization-heuristics/training_mesh/cli.py}} rank-portfolio \
       --ops-json <work_dir>/op_profile.json \
       --mesh '{"data":1,"fsdp":8,"tensor":4,"sequence":1,"expert":2}' \
       --topology 4x4x4 \
       --batch-size 128 \
       --sequence-length 8192 \
       --num-heads 64 \
       --num-kv-heads 8 \
       --arch-json <work_dir>/arch.json \
       --memory-profile <work_dir>/memory_profile.json \
       --memory-viewer <work_dir>/memory_viewer.json \
       --megascale-stats <work_dir>/megascale_stats.json \
       --overview-page <work_dir>/overview_page.json \
       --output-format json
     ```

   > [!NOTE]
   > **Serving mesh guard.** `rank-portfolio` optimizes SPMD trainer collective axes (`data`, `fsdp`, `tensor`, `sequence`, `expert`, `replica`). If every axis of `--mesh` is a serving axis (`tp`, `dp`, `ep`, `sp`, `pcp`, `dcp`, `pp`), it stops with an error that points to plan / propose mode, which own serving layouts.

---

## Phase 3 — Trainer / OSS Training Mesh & HBM Validation

Before launching an OSS training mesh candidate (`MaxText`, `TorchTitan`, JAX trainers), validate axis divisibility, MLA non-TP-sharded KV behaviour and the 85% HBM ceiling (`HBM_UTILIZATION_SAFETY_FACTOR = 0.85`, against one device's HBM: a tpu7x chip is two devices of 96 GiB):

```bash
python3 {{script:optimization-heuristics/training_mesh/cli.py}} validate-model \
  --proposal '{"fsdp":8,"tensor":4,"expert":2}' \
  --model-config <work_dir>/model_config.json \
  --total-tpu-chips 32 \
  --tpu-type v5p \
  --output-format json
```

Key checks enforced by {{script:optimization-heuristics/training_mesh/sharding_adapter.py}} and {{script:optimization-heuristics/training_mesh/oss_sharding_rules.py}}:
- Power-of-two checks on every axis.
- Attention query-head and KV-head divisibility by the tensor axis, read from the top level or a nested `text_config`.
- Expert divisibility; MLA detection (`kv_lora_rank > 0`, among others): the compressed KV latent state is **not** divided by the tensor axis.

**Serving layouts are not judged here.** A vLLM or SGLang layout (TP/DP/EP/PCP/DCP/PP, a config naming the engine or carrying `max_model_len`) makes `validate-model` exit 2: serving legality is plan / propose mode's (`oss_meshes.py`, with its recorded failures).

---

## Phase 4 — AOT HLO Compile Landing Verification

After editing a workload's mesh configuration and running an AOT compile (with `--xla_dump_to=<candidate_dump_dir>`), verify that the sharding change actually reached XLA and did not silently no-op or trigger an OOM/partitioner fallback:

```bash
python3 {{script:optimization-heuristics/training_mesh/cli.py}} verify-compile \
  --candidate-dir <work_dir>/candidate_hlo_dump \
  --baseline-dir <work_dir>/baseline_hlo_dump \
  --compile-log <work_dir>/candidate_compile.log \
  --exit-code 0 \
  --output-format json
```

- **`LANDED`**: Hand the candidate back to your caller for a hardware run; you never benchmark.
- **`NO_OP`**: Stop before spending TPU slice time — inspect the launcher / config parser wiring, because the candidate compiled to the baseline's program (byte-identical optimized HLO, or the same sharding, mesh devices, op counts and peak HBM).
- **`DROPPED`**: Inspect `error_class` and consult the knowledge base (through your caller) (for example `xla-error-e1001` or `openxla-flags-guidance`) before picking the next portfolio candidate.

---


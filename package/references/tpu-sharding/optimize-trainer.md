---
scripts:
- scripts/tpu-sharding/analyze.py
- scripts/tpu-sharding/propose.py
- scripts/tpu-sharding/detector_registry.py
- scripts/tpu-sharding/training_mesh/trainer_detectors.py
- scripts/tpu-sharding/training_mesh/trainer_optimize.py
- scripts/tpu-sharding/training_mesh/cli.py
references:
- references/tpu-sharding/training-mesh/analyzer.md
- references/tpu-sharding/training-mesh/proposal.md
- references/tpu-sharding/training-mesh/tools.md
---
# Optimize mode for a trainer — detect, then compose mesh moves

For `workload: trainer`, optimize mode reads one SPMD training job's exported profile and
returns the mesh moves its evidence argues for. It is the same pipeline as a vLLM request's,
with the registry's trainer rules in place of the serving ones: detectors over the profile,
then candidates through the trainer gates, ranked inside `max_candidates`. It works on SPMD
trainer axes (`data`, `fsdp`, `tensor`, `sequence`/`context`, `expert`, `replica`), never on a
vLLM serving layout. It proposes only; every number is a model or a parse, never a measurement.

## Inputs

The request's `trainer` object. Return `invalid_input` with `missing` naming any missing one, never a guessed
value: the current `mesh`, exported XProf JSON (`ops_json` is `op_profile.json`; optionally
`memory_profile`, `memory_viewer`, `megascale_stats`, `overview_page`), the slice `topology`
and `platform`, and batch size, sequence length and head counts for move legality. When only a
raw capture exists (`raw_capture`), ask {{agent:tpu-diagnostics}} to export the JSON tables;
never parse `.xplane.pb` yourself. After a move was AOT-compiled, `candidate_dump_dir` (with
`baseline_dump_dir`, `compile_log`, `compile_exit_code`) lets T7 say whether it landed.

Read {{reference:tpu-sharding/training-mesh/analyzer.md}} before interpreting
collective attribution, and {{reference:tpu-sharding/training-mesh/proposal.md}}
before describing a portfolio move, its torus mapping or a compile verdict.

## 1. Detect

Write the request's `trainer` object verbatim to `<work>/trainer.json`, then:

```bash
python3 {{script:tpu-sharding/analyze.py}} --workload trainer \
    --trainer <work>/trainer.json --out-dir <work>
```

It runs every detector {{script:tpu-sharding/detector_registry.py}} lists for the
`trainer` workload ({{script:tpu-sharding/training_mesh/trainer_detectors.py}}, plus
any a build adds) and writes `findings.json` and `report.md`:

| detector | fires when | argues for |
| --- | --- | --- |
| `T1_axis_collective_bound` | a collective group a mesh move can shrink is ≥ 5% of profiled op time (`largest_reducible`) | moves that take factors off its axes |
| `T2_torus_misfit` | the mesh does not own whole torus dimensions, or cannot be laid out | moves whose mesh fits without split axes |
| `T3_global_collective` | all-device collectives ≥ 5% (weight gathers, gradient reductions) | nothing a mesh move fixes: a logical-sharding question |
| `T4_dcn_exposed` | multi-slice, exposed DCN time ≥ 5% of the step | keeping gathers inside a slice |
| `T5_hbm_pressure` | peak HBM ≥ 90% of the device | gates out moves the portfolio marks as OOM risks |
| `T6_mesh_mismatch` | the HLO replica groups do not factor into the given mesh | nothing: check the mesh first; attribution is unreliable |
| `T7_compile_not_landed` | a compiled move came back `NO_OP` or `DROPPED` | nothing: fix the wiring or take the next move |

## 2. Candidates

```bash
python3 {{script:tpu-sharding/propose.py}} --workload trainer \
    --findings <work>/findings.json --max <max_candidates, default 3> \
    [--hypotheses <work>/hypotheses.json] --out <work>/candidates.json
```

{{script:tpu-sharding/training_mesh/trainer_optimize.py}} prices every legal mesh move
with the portfolio (communication-volume model, HBM, torus mapping, batch / head divisibility),
then:

- a move is **argued for** when a finding names the axis it takes factors off (or the axis its
  portfolio hypothesis targets), or T2 fired and the move fits without split axes;
- every move goes through the trainer gates: T5's OOM gate, and any a build adds to the
  registry; a refused move goes to `rejected_meshes` with the gate that refused it;
- argued-for moves rank by the portfolio's modelled gain, inside `--max`; the rest are
  `reported_only` (past `--max`) or `not_argued_for`.

Each candidate has `trainer_change` (the new `mesh`, its `moves`, whether it needs
`allow_split_physical_axes`), the modelled `estimated_gain_pct`, its torus mapping and legality,
and the findings that argued for it in `provenance`. Request `hypotheses` are serving changes;
for a trainer they come back `out_of_scope`.

## Lower-level tools

{{script:tpu-sharding/training_mesh/cli.py}} keeps the individual steps for a caller
that asks for one: `breakdown`, `check-topology`, `plan-topology` (a slice shape on a new TPU
generation), `enumerate`, `rank-portfolio`, `validate-model` and `verify-compile`, walked through
with their output keys in {{reference:tpu-sharding/training-mesh/tools.md}}. Their
outputs are the same numbers the detectors and the composer read; never mix them into a
candidate list by hand.

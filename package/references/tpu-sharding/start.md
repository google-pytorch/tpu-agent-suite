---
scripts:
- scripts/common/oss_meshes.py
- scripts/tpu-sharding/plan_meshes.py
- scripts/tpu-sharding/start.py
- scripts/tpu-sharding/training_mesh/mesh_search.py
- scripts/tpu-sharding/training_mesh/mesh_topology.py
- scripts/tpu-sharding/training_mesh/oss_sharding_rules.py
- scripts/tpu-sharding/sharding_plan/GLM-5.2-FP8-2x2x2-8k1k.json
- scripts/tpu-sharding/sharding_plan/report.py
- scripts/tpu-sharding/sharding_plan/selftest.py
- scripts/tpu-sharding/sharding_plan/space.py
- scripts/roofline-analysis/derivation.py
- scripts/roofline-analysis/roofline.py
- scripts/roofline-analysis/serving.py
references:
- references/tpu-sharding/sharding-plan-constraints.md
- references/roofline-analysis/parallelism
---
# Start mode — what to start from, before anything is profiled

Start mode answers "how should this be sharded on this slice" **before anything is profiled**:
for onboarding, and for a user asking which layout to start from. It proposes; it measures
nothing, and its output is a prediction, never a result. The request's `workload` decides the
rules: a vLLM engine's layouts (below, then **Trainer meshes**). It absorbs the former
`sharding-strategy` skill and the no-profile part of `ici-mesh-sharding`.

For vLLM, legality has one authority, {{script:common/oss_meshes.py}} (the same rules optimize
mode applies); the priced search's own rules in
{{script:tpu-sharding/sharding_plan/space.py}} follow it, cited in
{{reference:tpu-sharding/sharding-plan-constraints.md}}.

## The vLLM cell comes from the request

A **cell** is the deployment question: model, slice, workload, one operating point, role. Build it
from the request's `start` object (its serving cell) and nothing else; never fill an input from a
model name, a preset or a default. Return `invalid_input` with `missing` naming every missing input:

| input | request field | why it is not guessable |
| --- | --- | --- |
| model config | `hf_config` | the legal set is a function of the architecture |
| devices, HBM per device, TPU type | `devices`, `hbm_gib_per_device`, `accelerator` | different legal sets per chip and slice |
| slice | `start.topology` (`2x2x1`, `2x2x2`, …) | multi-host changes what is refused |
| ISL / OSL | `start.isl`, `start.osl` | the ranking moves with the ratio |
| concurrency (fleet-wide) | `start.concurrency` | every mesh is priced at this one load; a multiple of the largest DP |
| `max-num-batched-tokens`, `max-num-seqs` | `start.max_num_batched_tokens`, `start.max_num_seqs` | per DP engine, as vLLM takes them |
| role | `start.role` | only `unified` is in scope |
| roofline config | `start.roofline_config` | prices the meshes; without it the plan is unpriced |

## Two depths

1. **Unpriced (always):** every mesh, legal or refused with its rule, and HBM fit:

   ```bash
   python3 {{script:tpu-sharding/start.py}} --workload vllm --hf-config <hf_config> \
       --devices <n> --hbm-gib-per-device <hbm> [--accelerator <tpu type>] [--image <digest>] \
       [--input-len <isl> --output-len <osl> --concurrency <c>] \
       --out <work>/start/layouts.json
   ```

   It does not rank: nothing was measured. Report the legal meshes in its order (fewest
   never-served axes first) and the refused ones with their reasons.

2. **Priced (only with `start.roofline_config`):** write the cell to
   `<work>/start/cell.json` from the request, in the format of the example cells
   {{script:tpu-sharding/sharding_plan/GLM-5.2-FP8-2x2x2-8k1k.json}} (a test
   fixture, not a choice to offer), with `roofline_config` as an absolute path and
   `dispatch_bound.enabled` false unless the request enables it. Then run all four checks and the
   report, every time:

   ```bash
   python3 {{script:roofline-analysis/roofline.py}}   --selftest
   python3 {{script:roofline-analysis/serving.py}}    --selftest
   python3 {{script:roofline-analysis/derivation.py}} --selftest
   python3 {{script:tpu-sharding/sharding_plan/selftest.py}}
   python3 {{script:tpu-sharding/sharding_plan/report.py}} <work>/start/cell.json \
       --out <work>/start/report
   ```

   Never truncate the sweep: every coherent mesh is priced, blocked ones included. A model with
   no roofline config stays unpriced; say so, and do not build one here.

## The classes — every sharding is attributed to exactly one

A row is attributed to the **hardest** rule that fired, never the first in source order. Use this
vocabulary; do not invent adjacent words like "unsupported".

| class | means | in the report |
| --- | --- | --- |
| `arithmetic` | the partition does not exist | §2.1, **rejected** — never a config |
| `memory` | exists, does not fit (weights, or KV pool < 1 request) | §2.1, **rejected** — with its numbers |
| `infra` | vLLM / vllm-torchtpu refuses it today | its combination's section, marked **projection**; §2.2 gives the rule |
| `hardware` | measured broken on this silicon (currently no members) | as `infra` |
| `dispatch` | over the MoE dispatch cap at this `mnbt` | as `infra`, marked `‡cap` |
| `shippable` | runs today and fits | its combination's section |

**Projections are first-class.** They are priced by the same model at the same operating point, so
the report is forward-looking: it says what lifting each rule would buy. They are never a benchmark
candidate until the rule is lifted, and the report never lets one be read as shippable.

## The priced report

`report.py` writes `<out>/REPORT.md`, `points.csv`, `space.csv`, `funnel.csv`, `columns.md` and
`png/`. **Everything numeric is rendered; you write only the `[annotate]` blocks.**

| § | what | why it is there |
| --- | --- | --- |
| 0 | cell, operating point, pins, the reproduce command | the question, before any answer |
| 1 | funnel, then one index row per **combination** | "did you consider X" is answerable first |
| 2 | **rejections and blocks** — §2.1 arithmetic and memory with reasons; §2.2 each blocking rule, how many rows it blocks, which combinations | the reasons live in one table, not scattered |
| 3… | **one section per combination** with an operating point — shippable first, then projections | the explanation next to the numbers |
| n | **combined view** — TTFT × throughput, TTFT × TPOT, and every point ranked | the comparison across combinations |
| n+1 | what the model gets wrong; the self-check line; artifacts | how far to trust it |

A **combination** is the set of rank-consuming axes above 1 — `TP`, `DP`, `TP×DP`, `PP`,
`TP×PCP`, … EP and DCP consume no ranks, so they are **variants inside** each section.

Each combination section is the same five parts:

1. **How it works** — one line per axis present, plus EP and DCP, each citing
   `<axis>/SKILL.md` under {{reference:roofline-analysis/parallelism}}.
2. **Every member** — not a top-N: stack verdict, fits, weights, KV pool and cap, running and gate,
   T_prefill, TPOT, TTFT, tok/s, bound. Members that do not fit stay, with the reason.
3. **What EP and DCP change** — each variant against the sibling differing in that knob only,
   both operands printed.
4. **Worked example** on the best member (best shippable; best projection when none is):
   - how the weights divide — `weight_terms`, tensor by tensor: whole model, divisor as axes,
     per core, and why that divisor;
   - how the KV cache divides — `kv_terms`, the same way;
   - what it communicates — every op with ICI time, decode and prefill;
   - where the time goes — blocks, layer kinds, largest ops; each sums to the phase total;
   - **the derivation** — ranks → weights → KV pool → KV cap → running → T_decode → T_prefill →
     QPS → tok/s → queue → TTFT, each step with formula, inputs, value, and what
     `serving.operating_point` returned. A ✗ is a finding: report it, do not smooth it over.
5. `[annotate]` — why this combination lands where it does in the combined view.

## Filling the `[annotate]` blocks

- **Quote only numbers the report already prints**, and name the table they came from. A new
  number in prose is a derivation, which is what start mode exists not to do.
- Say **which step** a claim rests on — e.g. "wins on admission (step 7: 16 running against
  6.2), not on step time (step 8 is 4% slower)". A step win survives a change of load; an
  admission win is a claim about this ISL+OSL.
- For a projection, say what rule blocks it and what lifting it would buy against the best
  shippable row, and nothing about whether it will be lifted.
- A margin under 5% is two candidates, not a ranking.
- Do not add a recommendation, TL;DR or shortlist above §1.

Then read `REPORT.md` top to bottom once as a reviewer: every ✓ present, the self-check line
clean, every figure's legend legible.

## What the priced model gets wrong — read before quoting

`report.py` prints the rows that bear on a one-point comparison; this is the full list.

| defect | effect | what to do |
| --- | --- | --- |
| **Collectives fully exposed** — a profile puts real exposure at 21.9% of decode, 37.8% of prefill | every ICI-bound row is pessimistic | treat a comm-bound ordering as the weakest part of the ranking |
| **Collective fixed cost ~2.6× underpriced** (13.5 µs measured vs 5.2 µs modelled, `j-484cd4c0`) | lands on small decode collectives, so on TPOT | `collective.py`'s `launch_overhead` exists for it and defaults to 0 |
| **DCP's balanced ownership is assumed** | the sparse core's `K_idx / DCP` may be optimistic | read a DCP row's margin over its `dcp=1` sibling as unmeasured |
| **PCP folds into TP** for weights | a PCP projection is optimistic | a ceiling on what fixing multihost PCP would buy |
| **The indexer's layer positions are guessed** (count pinned, spread evenly) | small error in PP stage balance | `layer_costs`' docstring |
| **`kernel_efficiency = 1.0`**, peak FLOPs and bandwidth, no host path | every absolute number is a ceiling | quote ratios |
| **No layout or copy term** — 7.2% of prefill, 4.6% of decode measured | moves levels more than order | state it |

---


## Trainer meshes

For `workload: trainer`, the cell is the request's `start` trainer cell: the current or intended
SPMD mesh (`data`, `fsdp`, `tensor`, `sequence`, `expert`, `replica` axes), the slice topology
and platform, and when known the batch size, sequence length, head counts, and a model config
with the chip count. Return `invalid_input` with `missing` without `mesh` and `topology`.

```bash
python3 {{script:tpu-sharding/start.py}} --workload trainer \
    --mesh '{"fsdp":8,"tensor":4,"expert":2}' --topology 4x4x2 [--platform v5p] \
    [--batch-size <b> --sequence-length <s> --num-heads <h> --num-kv-heads <kv>] \
    [--model-config <config.json> --total-tpu-chips <n>] \
    --out <work>/start/layouts.json
```

It lists the baseline and every legal one-step factor move
({{script:tpu-sharding/training_mesh/mesh_search.py}}), each with its torus fit
({{script:tpu-sharding/training_mesh/mesh_topology.py}}: whether it owns whole
torus dimensions or needs `allow_split_physical_axes`) and, with a model config, the trainer
divisibility and 85% HBM checks
({{script:tpu-sharding/training_mesh/oss_sharding_rules.py}}). A mesh that cannot be
laid out on the torus, or fails those checks, is refused with the rule. Order: the baseline,
then whole-dimension meshes, then fewest moves; nothing is ranked by evidence. A mesh made only
of serving axes (`tp`, `dp`, `ep`, …) is a vLLM layout: use `workload: vllm`.

## Where this sits in the loop

Sharding is chosen **once, before** hill-climbing: re-opening it mid-flight throws away every
comparison made under the old shape. The one backedge: an exposed collective with no compute left
to hide behind (D7 / D32 for vLLM, T1 for a trainer, in optimize mode) is evidence the
partitioning is wrong, and optimize mode then argues for a mesh change from the measured profile.

**Never record a start answer as an experiment result.** It is a prediction; the caller serves
and measures.

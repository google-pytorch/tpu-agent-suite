# Reconcile the reference

The kernel-worker reads this in Phase 0.7, the linchpin of the advisory spine. It
answers one question:

> **Does the CUDA reference actually compute what the primary computes?**

Everything the planner is later allowed to borrow depends on the answer.

In this phase you write **no code of any kind** — not JAX, not Pallas, not a
port, not a snippet. You write two documents.

--------------------------------------------------------------------------------

## Why this phase exists

A reference kernel plucked from another project routinely differs from the
problem at hand in ways that quietly invalidate everything borrowed from it:

*   a fused bias or activation epilogue the primary does as a separate op;
*   a causal mask where the primary is bidirectional (or the reverse);
*   fp16 accumulation where the primary accumulates in fp32;
*   a transposed or packed layout;
*   a power-of-two-only fast path;
*   a different head dimension, group size, or block structure;
*   a fixed sequence length where the primary is ragged.

If the planner borrows a tiling strategy whose justification is a fused
epilogue *this* problem does not have, the result is a slower kernel and no
way to explain why. This phase exists to find those differences before anyone builds
on the reference, and to attach each one to the ideas that depend on it.

--------------------------------------------------------------------------------

## Inputs and outputs

`<work>` is the kernel-worker's own, `~/.tpu-agent-suite/runs/<run_id>/artifacts/tpu-kernel-development/<slot>`, the `work_dir` its request
carried.

Inputs:
*   `<work>/state.json`
*   `<work>/torch_context.md` — **Sections 2, 3
    and 5 only.** The specification, the module contract, and the numerics. You
    do not need the primary's optimization opportunities and must not mix them
    into the ledger.
*   `<work>/torch_golden.json` — measured shapes and dtypes, when the primary
    is PyTorch and the capture was not degraded
*   `<work>/ref/ref_cuda_context.md` — every section
*   `<work>/ref/cuda_facts.json` — the parsed numbers

Reference material for the class decisions — read before re-triaging:
*   `~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/references/tpu-kernel-development/cuda-portability.md` — what transfers, what
    does not, and why
*   `~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/references/tpu-kernel-development/cuda-to-pallas.md` — the construct lookup table
    (**Keep** → `ALGORITHMIC`, **Adapt** → `STRUCTURAL`, **Drop** →
    `NON_PORTABLE`), with §7 giving the family-level statement of what a GEMM,
    a FlashAttention, a paged attention or a quantized GEMM design usually keeps

Outputs:
*   `<work>/reference_alignment.md`
*   `<work>/ideas_ledger.json`

While following this reference, do NOT read or write `<work>/base.py`, and do
not write anything under `<work>/ref/`. Never write into the installed package tree (`~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0`),
which is read-only shipped content.

--------------------------------------------------------------------------------

## Step 1: Build the difference list

Compare the primary's specification against the reference's description along
every axis below. For each, record: same / different / cannot tell, with the
evidence from both sides.

| Axis | What to compare |
| --- | --- |
| Operation identity | Is it the same mathematical function at all? |
| Input/output arity and shapes | From `torch_golden.json` (or the primary's §3 contract) vs. the CUDA signature |
| Dtypes, in and out | Storage precision on both sides |
| Accumulator precision | The reduction dtype, per reduction |
| Epilogue | Bias, activation, scaling, residual — fused on one side only? |
| Masking | Causal, padding, windowed, none |
| Normalization | Which axis, what epsilon placement, mean vs. RMS |
| Layout assumptions | Contiguity, packing, transposition |
| Special-case paths | Divisibility, power-of-two, minimum sizes |
| Boundary handling | Ragged tails, partial tiles |

Number each real difference `D1`, `D2`, … Each gets a one-line statement of
what it is and which side has it.

**"Cannot tell" is a legitimate and important answer.** Record it as such
rather than assuming agreement. An idea that depends on something you could not
verify is more dangerous than one that depends on a difference you named.

## Step 2: Choose the trust verdict

Exactly one of:

| Verdict | When |
| --- | --- |
| `aligned` | Same operation, same numerics contract, compatible shapes. No difference materially changes what a fast implementation should do. |
| `partial` | Same core computation, with an enumerated difference list. Most ideas still transfer; some depend on a difference. |
| `divergent` | Same *family* — both attention, both GEMM — but a materially different problem. Ideas are inspiration, not evidence. |
| `rejected` | A different operation entirely, or the reference could not be parsed well enough to compare. |

Be honest and be conservative. `partial` with a clear difference list is far
more useful than an optimistic `aligned`, because every idea then carries its
dependency and the planner can reason about it. Claiming `aligned` when an
epilogue differs is how a reference does damage.

The verdict is written **once** and is never revised mid-run.

## Step 3: Write `<work>/reference_alignment.md`

```markdown
# Reference Alignment: <reference name> vs <primary name>

## Verdict
**<aligned | partial | divergent | rejected>**

One paragraph: what both sides compute, and the single most important reason
for this verdict.

## Comparison Table
| Axis | Primary | Reference | Same? |
| --- | --- | --- | --- |
...one row per axis from Step 1...

## Differences
### D1 — <short name>
- What: ...
- Primary: ... (context brief §2, line refs)
- Reference: ... (ref_cuda_context.md §N, source line refs)
- Consequence: which kinds of optimization this invalidates or enables.

### D2 — ...

## Could Not Determine
Anything you could not verify, and what it would take to settle it.

## Effect on the Ledger
State plainly what the verdict means for adoption:
- aligned  → ideas usable as primary hypotheses
- partial  → ideas tagged with `depends_on_difference` are demoted
- divergent→ every idea needs an independent ROOFLINE justification
- rejected → the ledger is empty and the run proceeds as a plain primary → Pallas conversion
```

## Step 4: Write `<work>/ideas_ledger.json`

Take the candidate ideas from `ref_cuda_context.md` §9, re-triage them
yourself — the reference analyzer proposed a class, you decide it — and write:

```json
{
  "reference_trust": "partial",
  "alignment_path": "<abs>/reference_alignment.md",
  "ideas": [
    {
      "id": "LEDGER-001",
      "claim": "Keeps the softmax accumulator unnormalized across the K-loop and rescales once at the end, avoiding a second pass over S.",
      "evidence": "ref/flash.cu:112-148, running m_i/l_i registers, BLOCK_N=64",
      "class": "ALGORITHMIC",
      "depends_on_difference": null,
      "tpu_translation": "Carry (m, l, acc) in VMEM scratch across the Pallas grid's kv axis; rescale in the pl.when(last) epilogue.",
      "mechanism": "Removes one full read of the S matrix from HBM: 2*B*H*Sq*Sk*2 bytes per call.",
      "falsifiable_as": "XProf HBM bytes/call drop >= 40% vs iter N-1 with no change in FLOPs.",
      "status": "proposed"
    }
  ]
}
```

Every field is required. Three of them decide whether the entry is worth
anything:

*   **`class`** — the portability triage, and the intellectual core of this
    whole phase:
    *   `ALGORITHMIC` — survives the hardware change. This is why anyone reads
        a CUDA kernel.
    *   `STRUCTURAL` — a real decision whose value is hardware-specific. Record
        the ratio and the reason. **Never** record a tile constant as a value
        to use; the planner re-derives tiles from the VMEM budget and the
        128×128 MXU of the chip this run targets.
    *   `NON_PORTABLE` — no TPU counterpart. Record it anyway. `ledger.py`
        refuses to adopt these, and their presence is what lets a plan show the
        mechanism was considered and discarded.
*   **`depends_on_difference`** — `null`, or the `D<n>` this idea relies on. An
    idea justified by a fused epilogue the primary does not have must say so;
    that tag is what stops the planner adopting it.
*   **`falsifiable_as`** — a concrete, checkable prediction about the XProf
    trace or a measured latency. Not "should be faster". The profile analyst's
    report is adjudicated against this exact claim, and an unfalsifiable entry
    can never be confirmed or refuted, so it can never teach the loop anything.

If the verdict is `rejected`, write `"ideas": []` and stop. Do not smuggle
ideas through from a reference that computes something else.

## Step 5: Validate the ledger mechanically

`ledger.py` is pure Python with no accelerator dependency, so run it directly:

```bash
python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/tpu-kernel-development/ledger.py init <work>/ideas_ledger.json
```

Run against an existing file, this validates the schema and normalizes the
bookkeeping fields. It **will** reject: a missing required field, a bad class,
a duplicate id, or a NON_PORTABLE idea in an adopted state. Fix whatever it
reports and re-run until it passes. Then:

```bash
python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/tpu-kernel-development/ledger.py list <work>/ideas_ledger.json
```

and confirm the listing matches what you intended.

**Never hand-edit `status`, `adopted_in` or `verdict_evidence`.** Those are a
state machine owned by `ledger.py`. Ideas are written here in `proposed`; the
planner adopts through the tool; Phase 0.11 adjudicates through the tool after
the profile report comes back.

## Before you return to Phase 0.7

Both documents must exist and `ledger.py` must have validated the ledger
clean. A `rejected` verdict reached on good evidence is a finished
reconciliation, not a failure.

Append to `<work>/tpu_kernel_debug_history.md`, in 3–4 sentences: the trust
verdict and its one-line reason, the number of differences you found, the
ledger's class breakdown, and that `ledger.py` validated it clean. Then go
back to Phase 0.7 step 3.

A missing brief on either side means an earlier phase failed; record that
rather than reconciling against a guess.

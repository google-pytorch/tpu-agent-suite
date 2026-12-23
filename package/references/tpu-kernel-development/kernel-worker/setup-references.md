---
delegates:
- analyze-cuda-reference
scripts:
- scripts/tpu-kernel-development/cuda_static_facts.py
- scripts/tpu-kernel-development/ledger.py
references:
- references/tpu-kernel-development/kernel-worker/reconcile-reference.md
---

# Setup: brief and reconcile the references (Phases 0.6 and 0.7)

The kernel-worker reads this when `state.references` is non-empty and Phase
0.6 or 0.7 has not finished. It runs in the worker's context: `<work>`,
`state` and the `{placeholders}` are the ones the kernel-worker defines.

## Phase 0.6: Understand Each Reference (ONCE per reference — idempotent)

**Skip this entire phase when `state.references` is empty.**

A reference is a second implementation of roughly the same computation,
supplied so the planner can mine it for design ideas. It is never executed,
never measured, and never compared against.

For each entry in `state.references`:

1.  **Check if already done**: if that entry's `context_path` exists and is
    non-empty, skip it.
2.  **Extract the facts deterministically, first.** The parser is pure Python,
    so run it directly:
    ```bash
    python3 {{script:tpu-kernel-development/cuda_static_facts.py}} \
      <reference source_path> --json <work>/ref/cuda_facts.json
    ```
    Exit 3 means no CUDA kernel was found in that file — drop the reference
    from `state.references`, note it in `<work>/tpu_kernel_debug_history.md`,
    and continue. A reference that cannot be parsed is not a run-stopping
    problem; it just means there is nothing to borrow.
3.  **Invoke** {{agent:analyze-cuda-reference}} subagent. It runs in a fresh
    context of its own, so its brief is written without the primary in view,
    and the raw CUDA source never enters the context that later writes and
    repairs `base.py` (Phases 0.5 and 0.9). Record `base.py`'s hash first.
    -   Prompt: "Analyze the reference kernel at `<source_path>` for `<work>`
        (state file: `<work>/state.json`)."
4.  **Verify on disk — and verify the prohibition held.**
    `<work>/ref/ref_cuda_context.md` must exist and be non-empty, AND the agent
    must not have written outside `ref/`. Confirm that `<work>/base.py` is
    unchanged (compare its hash against the one you recorded). If the
    reference analyzer wrote `base.py`, that is a serious failure: delete what
    it wrote, restore the Phase 0.5 `base.py`, log it, and re-dispatch. The
    reference must never become the measured baseline.
5.  **Record it in state**: set that reference entry's `facts_path` and
    `context_path` to fully resolved paths.

## Phase 0.7: Reconcile the Reference Against the Primary (ONCE — idempotent)

**Skip when `state.references` is empty, or when Phase 0.6 produced no usable
brief.**

1.  **Check if already done**: if `<work>/ideas_ledger.json` exists and
    `python3 {{script:tpu-kernel-development/ledger.py}} validate <work>/ideas_ledger.json`
    exits 0, skip the rest of this phase.
2.  **Read and follow**
    {{reference:tpu-kernel-development/kernel-worker/reconcile-reference.md}}.
3.  **Verify on disk**: `<work>/reference_alignment.md` and
    `<work>/ideas_ledger.json` must both exist and be non-empty, and the ledger
    must validate:
    ```bash
    python3 {{script:tpu-kernel-development/ledger.py}} validate <work>/ideas_ledger.json
    ```
    A non-zero exit prints exactly which field is wrong. Follow the reference
    again (up to 3 attempts).
4.  **Record it in state**: set `reference_trust` (read it from the ledger's
    `reference_trust` field — do not re-derive it), `reference_alignment_path`
    and `ideas_ledger_path`.
5.  **If `reference_trust == "rejected"`**, the reference implements a
    different operation. The ledger will be empty and the planner will not read
    it; the run continues as a plain primary → Pallas conversion. This is a
    normal outcome, not a failure.
6.  **`ref/` is closed from here on.** Reconciliation is the last phase that
    has any business reading raw reference source. From here on, the
    reference reaches the loop only through `ideas_ledger.json`, where each
    idea carries a portability class, a TPU translation and a trust level.

    This holds even when the verdict is `rejected` — especially then. A
    reference that computes something else is the one most likely to mislead
    an agent that opens it.

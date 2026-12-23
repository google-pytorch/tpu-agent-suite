---
scripts:
- scripts/tpu-kernel-development/classify_inputs.py
references:
- references/tpu-kernel-development/kernel-worker/synthesize-baseline.md
---

# Setup: settle the inputs (Phases 0.1 and 0.2)

The kernel-worker reads this when Phase 0.1 or 0.2 has to run. It runs in the
worker's context: `<work>`, `state` and the `{placeholders}` are the ones the
kernel-worker defines.

## Phase 0.1: Settle What the Inputs Are (ONCE — idempotent)

**Skip when `state.primary.language` is already set to something other than
`null`.** The loop orchestrator sets it from the request whenever the request
said enough; this phase exists for the case where it did not.

You hold `shell`; the orchestrator does not. So the step that reads files off
disk to decide what the run *is* lives here rather than there.

1.  **Classify what the caller handed you.** tpu-kernel-development accepts two
    *kinds* of input and they carry different authority:

    -   the **primary** — the thing being converted. It defines the semantics,
        the baseline `base.py`, and therefore every number the run reports.
    -   zero or more **references** — independent implementations of roughly
        the same computation, supplied so the planner can mine them for design
        ideas. A reference is never executed, never measured, and never
        compared against.

    **`state.base_kernel_path` already settles the primary slot.** The request
    contract requires it, so there is never a question of *which* file is being
    converted — only of what language it is in, and of which of the
    `state.references` entries the advisory spine should carry. Classification
    never overrides it.

    ```bash
    python3 {{script:tpu-kernel-development/classify_inputs.py}} \
      <state.base_kernel_path> [<each reference path>] --json <work>/inputs.json
    ```

    The tool is deterministic marker matching, not a judgement call. It reports
    each file's language, whether it exposes an entry point, and which slot it
    is a candidate for.

    **Exit 0** — take the language it reports for `base_kernel_path`.

    **Exit 3 — AMBIGUOUS.** Two cases, and the tool's `ambiguity` string says
    which:

    -   Several files could each be the entry point — reached when the caller
        pointed `base_kernel_path` at a *directory*. **Return `invalid_input`
        and let the user decide**; put the candidate list in `error_message`.
        A wrong guess silently benchmarks the wrong computation for five
        iterations and every number the run produces is meaningless.
    -   **Everything supplied is CUDA.** CUDA is a reference, never a primary.
        **Return `invalid_input`** and pass the tool's message through: the
        user needs to name the JAX or PyTorch module being converted and move
        the `.cu` files to `reference_paths`. Do not port the CUDA yourself
        and do not synthesize a baseline from it — both reintroduce the route
        this refusal exists to close.

    **If the request stated `input_language` explicitly**, believe it over the
    tool, and note any disagreement in `<work>/tpu_kernel_debug_history.md` —
    except for `cuda`, which the request schema does not allow and which you
    refuse exactly as above no matter who asserted it.

    Then move the files into their slots: copy the primary to
    `<work>/source.<ext>` and each reference to `<work>/ref/<name>`, leaving the
    caller's originals untouched.

2.  **What each primary language means for the run:**

    -   **`jax`** — already a JAX/Pallas module. Copy `<work>/source.py` to
        `<work>/base.py`. This is the path the loop has always taken.
    -   **`pytorch`** — a `torch` module. Phase 0.3 runs it to capture golden
        values, Phase 0.5 writes `<work>/torch_context.md` and ports it to
        `<work>/base.py`, and Phase 0.9 verifies that port against the golden
        values.
    -   **`specification`** — the file is prose describing the computation
        rather than code. Phase 0.2 synthesizes `<work>/source.py` from it and
        stops for the user to approve that. The description is still a file the
        caller named, which is what keeps this mode under the same rule as the
        other two.
    -   **`cuda`** — **refused**, as in step 1: a CUDA port measured worse than
        planning with the CUDA as a reference. Return `invalid_input` and say
        which file to name as the primary instead.

    A `pytorch_with_inline_cuda` file — the KernelBench layout, a torch module
    plus a `cuda_sources` string — fills **both** slots: it is the primary, and
    the CUDA embedded in it is a reference. The classifier reports this, and it
    is unaffected by the refusal above, because the primary there is the torch
    module.

3.  **Write what you settled into `<work>/state.json`** — `primary`,
    `references`, `seed` — using fully resolved paths, then continue. These are
    written once and never revised mid-run; every downstream phase branches on
    them.

## Phase 0.2: Synthesize a Baseline From a Specification (ONCE — GATED)

**Run only when `state.primary.language == "specification"`.** Every other
input type arrives as the caller's own code and skips this entirely.

The caller named a file describing the computation rather than implementing it.
An agent writes the baseline — which means an agent writes the file this run
will be **scored against**, and there is no user *code* anywhere to check it
against. A wrong baseline optimizes the wrong computation and every gate
downstream still passes; a slow baseline inflates every speedup by exactly the
margin of the mistake.

Neither is detectable from inside the loop. So this phase ends by stopping and
asking the user.

1.  **Check if already done**: if `<work>/source.py` exists AND
    `state.primary.baseline_approved` is `true`, skip to Phase 0.3. If
    `source.py` exists but approval is not recorded, go to step 4 — do not
    re-synthesize.
2.  **Read and follow**
    {{reference:tpu-kernel-development/kernel-worker/synthesize-baseline.md}}.
    It writes `<work>/source.py` and `<work>/baseline_rationale.md`.
3.  **Verify on disk**: `<work>/source.py` and `<work>/baseline_rationale.md`
    must both exist and be non-empty, and `source.py` must parse and expose the
    contract for its kind:
    ```bash
    python3 -c "
    import ast; s=open('<work>/source.py').read(); ast.parse(s)
    assert ('class Model' in s and 'def get_inputs' in s) or 'def computation' in s
    print('baseline contract OK')"
    ```
    Follow the reference again (up to 3 attempts) if either check fails.
4.  **STOP AND ASK THE USER. This gate is not skippable.**

    Return to the loop orchestrator **without advancing the iteration**, with a
    `kernel-worker-result` of `status: "invalid_input"` whose `error_message`
    carries:
    -   the full text of `<work>/baseline_rationale.md`;
    -   the path to `<work>/source.py`, so the user can read the code;
    -   the **assumptions** section called out separately — those are the
        places the specification was ambiguous and an agent chose;
    -   a plain statement that this baseline is the denominator of every number
        the run will report, and that the agent wrote it.

    `invalid_input` is the honest status here: the request cannot proceed
    without something the caller has not yet supplied, and it is the one
    outcome the orchestrator is told not to retry. Do not proceed on silence,
    on anything in the request, or on your own judgement that the baseline
    looks right. There is no field a caller can set to pre-approve this. The
    approval is the user, this run, this baseline.

5.  **On approval** (you are re-dispatched with it): re-read
    `<work>/state.json`, set `primary.baseline_approved` to `true`,
    `primary.source_path` to the absolute path of `<work>/source.py`, and
    `primary.language` to `"pytorch"` — the synthesized baseline is always a
    `torch.nn.Module`, so that every gate a supplied PyTorch input gets applies
    to it too.

    **From this point the run is indistinguishable from one the user started
    with that file.** Phase 0.3 onwards reads `primary.language` and behaves
    exactly as it would for a supplied source.

6.  **On rejection or a correction request**: record what the user said in
    `<work>/tpu_kernel_debug_history.md`, follow
    {{reference:tpu-kernel-development/kernel-worker/synthesize-baseline.md}}
    again with their feedback in hand, and come back to step 4. There is no
    attempt limit here — this is a conversation with the user, not a repair
    loop.


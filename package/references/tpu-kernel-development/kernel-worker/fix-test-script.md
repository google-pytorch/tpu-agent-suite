---
scripts:
- scripts/tpu-kernel-development/assemble_test_harness.py
- scripts/tpu-kernel-development/test_harness_template.py
- scripts/tpu-kernel-development/kernel_exec_common.py
references:
- references/tpu-kernel-development/kernel-worker/generate-test-file.md
---

# Fix the test script

The kernel-worker reads this in Phase 0.10 step 5 when harness validation
failed and retries remain, and in step 5b when the base kernel's device time
in the harness is far from production's. You check the validation results and fix errors in
`{get_inputs_path}` yourself, in this context. It is the only code you can
touch. The one other file you write is `<work>/input_provenance.md`, and
only to record a value's source or a deliberate departure when a fix below
says to. The rest of the shared harness at `{test_file_path}` is assembled deterministically by
`{{script:tpu-kernel-development/assemble_test_harness.py}}` from `{get_inputs_path}` plus
`{base_kernel_path}` plus the fixed `{{script:tpu-kernel-development/test_harness_template.py}}`, so it
cannot itself contain a bug that a fix here would address -- if validation
keeps failing after `{get_inputs_path}` looks correct, the problem is likely a
mismatch between what `get_inputs()` returns and what `{base_kernel_path}`'s
`computation` actually expects.

**TPU VM Execution Requirement**: Mock validation runs the *assembled*
harness (produced fresh each retry by `assemble_test_harness.py` from your
latest `{get_inputs_path}`) on the TPU VM -- not CPU. Neither `base.py` nor
the fixed harness template ever set `interpret=True` on any `pl.pallas_call`,
so running the assembled harness on a CPU-only backend fails outright with
`Only interpret mode is supported on CPU backend`, regardless of whether
`get_inputs()` and the base kernel are otherwise correct. Don't burn a retry
"fixing" `{get_inputs_path}` in response to that error -- it means the
harness was run on the wrong backend, not that your file is wrong.

-   Mock validation is an interactive test loop that needs stdout, stderr and the exit code back immediately, so run the assembled harness synchronously:
    `{{runtime}} compute run --code {test_file_path}`
    Pass `--interpreter` (or ensure `python_interpreter` is configured in the compute profile in `environment.json`) pointing to the Python environment where `jax[tpu]` and Pallas are installed (e.g. `~/tpu-kernel-development_venv/bin/python`).

## Context

`get_inputs()` file: `{get_inputs_path}`
Assembled harness (read-only, do not edit): `{test_file_path}`

**Validation Results** (from Phase 0.10 step 5):

-   Current validation error: `{validation_error}` -- which check failed
    (syntax, import, or mock execution) and its output
-   Earlier errors and fixes: `{validation_history}`

## First: Check if the File Exists

**If `{get_inputs_path}` does not exist:**

-   There is nothing to fix: Phase 0.10 step 3 did not produce it. Go back to
    step 3 and generate it first.
-   **STOP HERE**

## Second: Check for System/Connection Errors

**If the validation error contains the string `FATAL_CONNECTION_ERROR`:**

-   This is an unsolvable infrastructure error (e.g., SSH tunnel down, TPU
    unresponsive).
-   **DO NOT** attempt to write any code fixes.
-   **Immediately halt**: record `ESCALATE_SYSTEM_ERROR: <details of the
    error>` and follow step 3 of the kernel-worker's Strict Debuggability
    protocol, which stops the workflow.
-   **STOP HERE**.

## Third: Check if Fixes are Needed

1.  If there is no current validation error -- syntax, import and mock
    execution all passed. A step 5b repair is not this case: it arrives with
    all three passing, and its `DETAIL` lines (or `SHAPES: differ`) are the
    current validation error.

    -   **All validations passed! No fixes needed.**
    -   Go back to Phase 0.10 step 5, which breaks the loop.
    -   **STOP HERE - do not modify the file**

2.  If any check failed → proceed to "Your Task" below.

## Tool Usage

1.  `read`: To read `{get_inputs_path}`, `{base_kernel_path}`, and
    `{test_file_path}` (for context on the error only -- never write to the
    latter).
2.  `write`: To overwrite `{get_inputs_path}` with the corrected
    version, and to update `<work>/input_provenance.md` where a fix below
    says to record a source or a departure.

## Your Task (Only if Fixes are Needed)

### Step 1: Read the Current File and the Error Context

Use `read` on `{get_inputs_path}`. If the error trace references the
assembled harness (`{test_file_path}`), read it too, but only to understand
*where* `get_inputs()`'s output diverges from what `base_computation` expects
-- not to edit it.

### Step 2: Identify and Fix the Error

-   **Syntax Errors**: fix Python syntax in `get_inputs()`.
-   **Import Errors**: fix/add imports `get_inputs()` needs.
-   **Mock Execution Errors**: usually a shape/arity mismatch between what
    `get_inputs()` returns and what `base_kernel_path`'s `computation`
    expects — e.g. wrong number of `dynamic_args`/`static_args`, or a
    `(dynamic_args, static_args)` tuple malformed (must be exactly 2
    elements).
-   **`DEGENERATE_INPUT` / `DEGENERATE_OUTPUT`**: config 0 handed the kernel
    constant or NaN data, or the base kernel returned constant or NaN outputs
    for it -- almost always zero lengths, zero tensors, every sequence on one
    page, or a page table pointing at pages nothing wrote.
    Rebuild the values as
    {{reference:tpu-kernel-development/kernel-worker/generate-test-file.md}}
    step 2b says: random tensor data, and lengths, offsets and page tables
    for the live sequences. Never make the check pass by perturbing a single
    element or adding noise to a constant: the data has to describe a real
    call. If the base kernel's output is constant for *every* valid input,
    no correctness comparison on it can tell kernels apart: say so in
    `{validation_history}` and stop rather than retry.
-   **`DEGENERATE_CASE_<i>` on a config after 0** is allowed only when
    `<work>/input_provenance.md` labels config `<i>` as an edge case. If it
    does not, the config was meant to be real: fix it as above. A served-call
    config is always real.
-   **Harness device time away from production's** (Phase 0.10 step 5b,
    `VERDICT: too_fast` or `too_slow`): the inputs may give the kernel a
    different amount of work than the served call. The check only reports,
    so this repair is optional: make it only for a cited departure. Diagnose; do not tune.
    Find the specific value that departs from a source you can cite --
    `runtime_values`, `served_calls`, the serving configuration, the caller's
    wrapper -- and correct that value, writing the source and the departure
    into `input_provenance.md`. Changing lengths or occupancy only to move
    the ratio into the band is forbidden: it makes the check pass by
    construction and measures nothing. If you cannot name such a departure,
    change nothing and say so.
-   **`SHAPES: differ`** (Phase 0.10 step 5b): the config checked for a
    served case does not have its shapes. Either the wrong config was
    built for the case -- rebuild it from the case's `call_shapes` -- or a
    dimension was changed on purpose, such as a cache shrunk to fit device
    memory: then record that in `input_provenance.md` with the reason, and
    change nothing else.

### Step 3: Write the Fixed File

Use `write` to overwrite `{get_inputs_path}` with the corrected
version.

**CRITICAL RULES:**

1.  **Only ever write to `{get_inputs_path}`** -- and to
    `<work>/input_provenance.md` where a fix above says to record a value's
    source or a deliberate departure, so the record matches the inputs.
    Never write to `{test_file_path}` — Phase 0.10 step 4 regenerates it
    deterministically from `{get_inputs_path}` after you're done.
2.  **DO NOT invent a new optimized kernel or `opt_computation` stub.**
3.  Keep the required return shape: a list of `(dynamic_args, static_args)`
    tuples.

**After writing:**

-   Append what you fixed to `{validation_history}`
-   Go back to Phase 0.10 step 4 to re-assemble the harness and validate
    again

## Important Notes

-   We are NOT fixing kernel bugs — only `get_inputs()`.
-   After your fix, Phase 0.10 re-runs `assemble_test_harness.py` and
    validation runs again.
-   Unlike per-iteration kernel work, exhausting retries here is a
    **run-blocking failure**: nothing downstream (planning, implementation,
    testing, profiling) can proceed without a valid harness. Say so plainly
    if you reach max retries.

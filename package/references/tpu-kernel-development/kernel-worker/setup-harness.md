---
scripts:
- scripts/tpu-kernel-development/assemble_test_harness.py
- scripts/tpu-kernel-development/assemble_test_run.py
- scripts/tpu-kernel-development/test_harness_template.py
references:
- references/tpu-kernel-development/kernel-worker/fix-test-script.md
- references/tpu-kernel-development/kernel-worker/generate-test-file.md
- references/tpu-kernel-development/kernel-worker/harness-device-check.md
- references/tpu-kernel-development/kernel-worker/test-script-validation-summary.md
---

# Setup: the shared base kernel and test harness (Phase 0.10, steps 2-7)

The kernel-worker reads this when Phase 0.10 step 1 sends it here. It runs in
the worker's context: `<work>`, `state`, `atol`/`rtol` and the
`{placeholders}` are the ones the kernel-worker defines, and the step numbers
continue from Phase 0.10 step 1 there.

## Phase 0.10: Prepare Shared Base Kernel & Test Harness (Execute ONCE — idempotent)

This phase produces the three shared artifacts (`{base_kernel_path}`,
`{get_inputs_path}`, `{test_file_path}`) that every iteration reuses unchanged.
Because each iteration is a fresh, memory-less kernel-worker invocation, "once"
is enforced by checking whether these files already exist on disk, not by
remembering that you already did this.

Only ONE piece of this phase is LLM-authored (`get_inputs()`). The harness file
is assembled by `{{script:tpu-kernel-development/assemble_test_harness.py}}`,
never copied or renamed by hand: both kernels define a `kernel` helper, and
hand-merging them risks drift and a silent name collision.

2.  **Ensure the base kernel exists** at `<work>/base.py`. Which phase produced
    it depends on how this run is configured:
    -   a `jax` primary — copy the caller's own source there unchanged, as the
        loop has always done. When it is a file copied from a server's image
        (under `artifacts/tpu-diagnostics/served_kernel/`), its imports from
        its own package load the image's installed modules on the target, not
        the copied neighbours: only `base.py`'s own edits take effect, so never
        plan a change to a neighbouring file;
    -   a `pytorch` primary — hand-written in Phase 0.5 and gated in
        Phase 0.9.

    In the second case, if `base.py` is missing, STOP and report that; do
    not write a baseline yourself. Every route above produces one, so a missing
    `base.py` means the phase that owed it failed silently — a bug to report,
    not a state to work around.
3.  **Generate `get_inputs()`** (the only LLM-authored part):
    -   Read and follow
        {{reference:tpu-kernel-development/kernel-worker/generate-test-file.md}}
        to write `get_inputs()` for base kernel `{base_kernel_path}` and save it
        to `{get_inputs_path}`.
    -   When `state.served_calls` or `state.serving_config` is set, that
        reference builds the first configs from them -- the calls the served
        workload makes, under the configuration the server runs -- and records
        where every input value came from in `<work>/input_provenance.md`.
        Follow it as written: do not substitute shapes of your own, and do not
        pass it shapes in prose (a harness dictated from a prose summary once
        timed calls twice the served size). Edge cases go after the
        served-call configs, never in place of them.
4.  **Assemble the harness deterministically**:
    -   Run:
        ```bash
        python3 {{script:tpu-kernel-development/assemble_test_harness.py}} \
          {base_kernel_path} {get_inputs_path} {test_file_path} \
          --atol <atol> --rtol <rtol>
        ```
        (Replace `<atol>` and `<rtol>` with the `atol` and `rtol` values
        determined from `state.json` or user input.)
    -   If this script exits non-zero (e.g. `get_inputs_path` has no
        `get_inputs()`, or `base_kernel_path` has no `computation`), treat the
        stderr message as the current validation error and go to step 5's fix
        branch directly — do not regenerate `get_inputs()` blindly,
        since the script already tells you exactly what's structurally wrong.
5.  **Iterative Validation Loop (up to 5 attempts)**:
    -   Validate `{test_file_path}` for syntax and imports (this validates the
        *assembled* file, which reflects both `assemble_test_harness.py`'s
        correctness and `get_inputs_path`'s content). An import of `base.py`'s
        own package that only the target's image installs is not checked
        here: the mock execution on the target decides it.
    -   **If validation passed**:
        -   Run a **mock execution**: invoke
            `{{script:tpu-kernel-development/assemble_test_run.py}} {test_file_path} {base_kernel_path} <tmp_path>`
            — i.e. bind the base kernel itself in as `opt_computation` too,
            since no optimized kernel exists yet — then execute `<tmp_path>` via
            `{{runtime}} compute run`:
            `{{runtime}} compute run --code <tmp_path> --timeout 300`. Neither
            `base.py` nor
            `{{script:tpu-kernel-development/test_harness_template.py}}` ever
            sets `interpret=True` on any `pl.pallas_call`, so a CPU-only backend
            fails outright. Discard `<tmp_path>` afterward; it is never
            `{test_file_path}`.
        -   **If the mock run printed `DEGENERATE_INPUT` or
            `DEGENERATE_OUTPUT`** (it exits 1 before timing anything): config
            0 gives the kernel constant or NaN data, or the base kernel
            returned constant or NaN outputs for it. That is a validation
            error like any other: record those lines as the current
            validation error and take the fix branch below. Never pass it as
            a warning -- a harness on constant data accepts every kernel,
            correct or not, and NaN matches no kernel at all.
        -   **If it printed `DEGENERATE_CASE_<i>` for a later config** and
            exited 0: read `<work>/input_provenance.md`. Unless config `<i>`
            is labelled there as an edge case, record the line as the current
            validation error and take the fix branch. A config built for a
            served-call case is never an edge case, so the line is always a
            validation error for one: step 5b times it against production.
        -   **If mock execution succeeded**: harness is valid. Break the loop
            and go to step 5b.
        -   **If mock execution failed because an import of `base.py`'s own
            package did not resolve** (an `ImportError` or
            `ModuleNotFoundError` naming that package): this is not a harness
            error, and no retry can fix it. Stop before Phase 1 and return
            `invalid_input` with an `error_message` naming the import and the
            target it failed on. Never edit `base.py`'s imports, and never
            add files, `__init__.py` files or symlinks to make it resolve.
        -   **If mock execution failed**: record the mock run's error stack
            trace as the current validation error.
    -   **If syntax/import validation failed**: record that error output.
    -   **If validation failed and max retries reached**:
        -   Read and follow
            {{reference:tpu-kernel-development/kernel-worker/test-script-validation-summary.md}}
            with `validation_loop_status: {all_checks_passed: False}` and the
            error and fix history `{validation_history}`: summarize what was
            tried and why it could not be made to run.
        -   **This is a run-blocking failure.** Do not proceed to Phase 1 or
            any later phase. Report the failure to the user and stop.
    -   **If retries remaining**:
        -   Read and follow
            {{reference:tpu-kernel-development/kernel-worker/fix-test-script.md}}
            with the current validation error `{validation_error}` and the
            history of fixes `{validation_history}`. It edits
            `{get_inputs_path}`, and `<work>/input_provenance.md` only to record
            a value's source or a deliberate departure; never
            `{test_file_path}`.
        -   Re-run step 4 (re-assemble deterministically from the fixed
            `{get_inputs_path}`), append the error and fix details to
            validation history, and repeat from step 5.
5b. **Check the harness against production, on the device clock**: read and
    follow
    {{reference:tpu-kernel-development/kernel-worker/harness-device-check.md}}.
6.  On success, read and follow
    {{reference:tpu-kernel-development/kernel-worker/test-script-validation-summary.md}}
    with `validation_loop_status: {all_checks_passed: True}` and
    `state.harness_device_check` to summarize what was validated, then proceed
    to Phase 1.
7.  This validation binds `base.py` as both sides of its own comparison, so it
    can never detect a mistranslated port. When a `pytorch` primary's golden
    capture was degraded (`state.primary.port_verified` is `null`), the port
    rests on Section 8 of the context brief: if that section flagged a porting
    risk, append it to `<work>/tpu_kernel_debug_history.md` now.

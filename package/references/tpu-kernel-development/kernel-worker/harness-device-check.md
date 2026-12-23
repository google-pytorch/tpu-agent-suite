---
scripts:
- scripts/tpu-kernel-development/assemble_profile_run.py
- scripts/tpu-kernel-development/check_device_time.py
references:
- references/tpu-kernel-development/kernel-worker/fix-test-script.md
---

# Harness device check (Phase 0.10, step 5b)

The kernel-worker reads this at Phase 0.10 step 5b, or when step 1 sends it
back here to **Compare**. Step numbers (4, 5, 6) refer to
the setup-harness reference that sent you here; `<work>`, `state` and the
`{placeholders}` are the ones the kernel-worker defines.

5b. **Check the harness against production, on the device clock.** Each
    served call's `per_call_us` is its device time in production: the
    kernel's own time on the chip, read by tpu-diagnostics from a profile of
    the server. The mock run's `BASE_TIME_CASE_<i>` is host wall-clock time
    around the whole step, so the two are never compared. This step has the
    base kernel's device time in the harness read the same way, and compares
    that.

    **Applies when** `state.served_calls` has a case with a numeric
    `per_call_us` that you built a config for. Otherwise set
    `state.harness_device_check` to `{"status": "not_applicable", "repaired":
    false, "cases": [], "result_path": null, "detail": "<why>"}` and go to
    step 6.

    It spans one return to the loop. You capture the traces, but you never
    read one, and you cannot invoke tpu-diagnostics: the loop has them read,
    saves the result, and dispatches you again, and step 1 brings you back
    here to compare. Phase 1 does not start until the comparison is done, so
    no iteration is ever timed on a harness that has not been checked.

    **Capture.** For each such case `<i>` (its index in
    `state.served_calls.cases`), `<j>` is the first config built for it --
    the one at its typical reading. The served-call configs come first, so
    for case 0 that is config 0: the config the harness's guard fails on and
    the call being optimized. Confirm in `input_provenance.md` that config
    `<j>` is labelled with case `<i>`'s label, and never pick an edge case or
    a full-occupancy config in its place. The comparison then checks it too:
    a config without the served call's shapes is reported (`SHAPES: differ`).

    **Capture once per config, not once per case.** One capture records
    every kernel the config launches, and several cases can share a config:
    a ragged attention wrapper launches a decode, a prefill and a mixed
    kernel in one call, so its three served cases are all checked on the
    same config. A run that captured each case separately profiled one
    config three times. For each distinct `<j>` among the cases:

    1.  Assemble a profile run of `base.py` on that config alone, with 20
        captured calls:
        ```bash
        mkdir -p <work>/harness_check/config<j>
        python3 {{script:tpu-kernel-development/assemble_profile_run.py}} \
          {base_kernel_path} {get_inputs_path} \
          <work>/harness_check/profile_base_config<j>.py --configs <j> --runs 20
        ```
    2.  Capture it as Phase 4 captures an iteration's trace. Unpack it into
        an emptied directory -- after a repair, the new capture must not sit
        beside the old one's session -- and remove the archive, as Phase 4
        does: a trace can be 1 GB or more on the container's limited disk.
        ```bash
        {{runtime}} compute run \
          --code <work>/harness_check/profile_base_config<j>.py --timeout 900 \
          --output trace.tar.gz:<work>/harness_check/config<j>/trace.tar.gz
        rm -rf <work>/harness_check/config<j>/tensorboard \
          && mkdir -p <work>/harness_check/config<j>/tensorboard \
          && tar -xzf <work>/harness_check/config<j>/trace.tar.gz \
               -C <work>/harness_check/config<j>/tensorboard \
          && rm -f <work>/harness_check/config<j>/trace.tar.gz
        ```
        A capture that printed `PROFILE_OK: False`, returned no archive, or
        left no `.xplane.pb` under `tensorboard/` is `unmeasured`, and so is
        every case checked on that config: record why per the Strict
        Debuggability protocol and leave those cases out of the hand-off. Do
        not retry it, and never fall back to comparing `BASE_TIME_CASE_<i>`
        with `per_call_us`.

    Then re-read `<work>/state.json` and set `harness_device_check`, keeping
    `repaired` from the value it replaces: `false` the first time, and
    `true` after the repair below, which writes it to disk before it
    captures again:
    ```json
    "harness_device_check": {"status": "pending", "repaired": <bool>, "cases": [{"case": <i>, "label": "<served case label>", "config": <j>, "trace_label": "config<j>", "trace_dir": "<work>/harness_check/config<j>/tensorboard"}], "result_path": null, "detail": "<each unmeasured case and why>"}
    ```
    with one entry per case that has a trace; cases checked on the same
    config carry the same `trace_label` and `trace_dir`. If no case has one,
    set `status` to `"unchecked"` instead and go to step 6. Otherwise **stop
    here and return `awaiting_device_check`**, with the iteration not
    started.

    **Compare** (deterministic -- no LLM). The loop saved tpu-diagnostics'
    result at `state.harness_device_check.result_path`. For each entry of
    `cases`:
    ```bash
    python3 {{script:tpu-kernel-development/check_device_time.py}} \
      <result_path> --state <work>/state.json --case <i> --config <j> \
      --trace-label config<j> --out <work>/harness_check/device_check_case<i>.json
    ```
    It finds the served call's kernel among that trace's custom calls by
    its operand and output shapes, or failing that by name, and compares the
    row's `per_call_us` with production's. When several custom calls have
    the served call's shapes -- the three kernels of one ragged attention
    call do -- it takes the one with the served kernel's name, or failing
    that its family (the name before its first `-`, which survives a change
    of block sizes); it never averages different kernels. Exit code 2 is a
    tool failure: log it per the Strict Debuggability protocol and treat the
    case as `unmeasured`. Otherwise read its `VERDICT` and `SHAPES` lines.
    Run it for every case before you repair anything.

    **The check only reports. No verdict stops the run.** The 1.5x band is
    tentative -- a guess, not a tolerance -- and has not been calibrated on a
    TPU yet. One fixed batch against production's average over changing
    batches can honestly differ, and the band may change once more runs
    record real ratios. `check_device_time.py` takes it as `--band`; use the
    default, the run does not tune it. A gap is flagged, with its ratio, in
    Finish, the planner's input and the validation summary.
    -   `match` -- within 1.5x either way: the harness does about as much
        work as the served call.
    -   `too_fast` or `too_slow` -- outside 1.5x: the inputs may give the
        kernel a different amount of work than production. The ratio says how
        far: an empty call, or every slot full where production ran a few, is
        off several-fold. If `repaired` is `false` and the diagnosis names a
        departure from a cited source, make the run's one repair:
        1.  Write `"repaired": true` into `harness_device_check` in
            `<work>/state.json` first. **Capture** keeps `repaired` from the
            file, so a repair that is not on disk is forgotten on the next
            dispatch and could repeat without end.
        2.  Take the `DETAIL` of every case outside the band, and of every
            case with `SHAPES: differ`, together to
            {{reference:tpu-kernel-development/kernel-worker/fix-test-script.md}}
            as one validation error.
        3.  Re-assemble (step 4), repeat the mock run (step 5), and
            **Capture** again for every config.

        **One such repair for the whole run**, shared with `SHAPES: differ`.
        If `repaired` is already `true`, or there is no cited departure to
        correct, record the case's `DETAIL` and continue.
    -   `not_comparable` -- the base kernel compiles to no custom call (it is
        plain jax, a different implementation from the served kernel, so its
        time says nothing about the inputs; `HARNESS_TOTAL_US` is for reading
        only); or no custom call has the served call's shapes or name; or
        custom calls of several kernels have its shapes and none carries its
        name, so the served one cannot be picked out (`OP` lists them). Do
        not repair inputs for it: record its `DETAIL`, which lists the ops
        that did run, and continue.
    -   `unmeasured` -- tpu-diagnostics gave no device time for the case.
        Record why and continue.
    -   `no_reference` -- skip the case.

    `SHAPES: differ` means the profiled config is not the served call. When
    `input_provenance.md` records that departure for config `<j>` with its
    reason -- a cache shrunk to fit device memory -- read the verdict as
    usual. Otherwise the wrong config was built or picked: use the repair
    above on it if it is unused, and if the shapes still differ, record the
    case as `not_comparable` whatever its verdict. `SHAPES: unknown` is not
    a difference: one side recorded no shapes (XProf printed no instruction
    text for the op), so the kernel was matched by name alone. Read the
    verdict as usual, note in `detail` that the config's shapes were not
    checked, and never spend the repair on it.

    Then re-read `<work>/state.json` and set `harness_device_check`:
    ```json
    "harness_device_check": {"status": "match" | "mismatch" | "unchecked", "repaired": <bool>, "cases": [<each device_check_case<i>.json record>], "result_path": "<result_path>", "detail": "<both numbers and the diagnosis, or why a case was not checked>"}
    ```
    `mismatch` when any case ended `too_fast` or `too_slow`; otherwise
    `unchecked` when any case ended `not_comparable` or `unmeasured`, or a
    capture was `unmeasured`; otherwise `match`. Whatever the status, go on
    to step 6 and Phase 1: a `mismatch` is reported, never a reason to
    return `failed`. It warns that timings on this harness may measure a
    different call from the served one, and Finish and the planner say so.

---
scripts:
- scripts/tpu-kernel-development/capture_torch_golden.py
- scripts/tpu-kernel-development/verify_port.py
references:
- references/tpu-kernel-development/kernel-worker/analyze-torch-source.md
- references/tpu-kernel-development/kernel-worker/fix-port.md
---

# Setup: port a PyTorch primary (Phases 0.3, 0.5 and 0.9)

The kernel-worker reads this when `state.primary.language == "pytorch"` and
Phase 0.3, 0.5 or 0.9 has not finished. It runs in the worker's context:
`<work>`, `state`, `atol`/`rtol` and the `{placeholders}` are the ones the
kernel-worker defines.

## Phase 0.3: Capture Golden Values From a PyTorch Primary (ONCE — idempotent)

**Run this only when `state.primary.language == "pytorch"`.** Skip for `jax`:
`base.py` is the caller's own file, so there is nothing to check it against.

This is the phase that closes the hole Phase 0.10 cannot. Harness validation
binds `base.py` as both sides of its own comparison, so it can never detect a
mistranslated port. PyTorch, unlike CUDA, **runs on a CPU** — so run the user's
actual module and keep the answers.

`{{script:tpu-kernel-development/capture_torch_golden.py}}` produces the oracle:
eager PyTorch on CPU. The JAX reference is hand-written later, in Phase 0.5,
and checked against it in Phase 0.9.

1.  **Check if already done**: if `<work>/torch_golden.npz` and
    `<work>/torch_golden.json` already exist, skip to Phase 0.5.

2.  **Run the capture.** It needs torch, so it runs on the compute target like
    every other execution in this package; it pins the CPU device itself, so
    it never touches a chip.

    ```bash
    {{runtime}} compute run --code {{script:tpu-kernel-development/capture_torch_golden.py}} --timeout 900 \
      --input <state.primary.source_path>:source.py \
      --output torch_golden.npz:<work>/torch_golden.npz \
      --output torch_golden.json:<work>/torch_golden.json \
      -- source.py --out torch_golden.npz --meta torch_golden.json \
         --device cpu --dtype-policy preserve --seed <state.seed or 1024>
    ```

3.  **Branch on the exit code. Each one means something different:**

    | exit | meaning | what you do |
    | --- | --- | --- |
    | 0 | golden captured | set `state.primary.golden_path` and `golden_meta_path`; continue |
    | 2 | torch missing, or the module will not run on CPU | **DEGRADE, do not abort.** Record `"golden_degraded": "<stderr reason>"` in state, leave the golden paths `null`, and continue. The run proceeds with harness self-comparison alone and the final report must say the port was never verified. |
    | 3 | no discoverable entry point | STOP. Return `invalid_input` saying the user must identify the entry point. Do not guess. |
    | 4 | `forward()` is non-deterministic | **DEGRADE**, exactly as for exit 2, recording the non-determinism as the reason. There is no golden value to capture; dropout or live RNG means no single correct answer exists. |
    | 5 | capture exceeds `--max-bytes` | retry once with `--num-configs 1`; if it still exceeds, DEGRADE as for exit 2. |

    A degraded capture is a real loss of assurance, not a formality. Append the
    reason to `<work>/tpu_kernel_debug_history.md` so a later correctness
    failure can be read against it.

4.  **Record it in state**: re-read `<work>/state.json`, set
    `primary.golden_path` and `primary.golden_meta_path` to the fully resolved
    paths of the oracle you produced (or leave them `null` on a degrade),
    and write the file back. Downstream phases read those two keys.

    ⚠️ **Read the argument order; never assume it.** `torch_golden.json`
    records forward inputs first, then parameters, and states each argument's
    position under its `argnum`.

## Phase 0.5: Understand the Primary Source (ONCE — idempotent)

**Skip this entire phase when `state.primary.language == "jax"`.** A JAX input
already has its `<work>/base.py`, copied from the caller's file, and there is
nothing to port or explain.

Otherwise the caller handed the loop PyTorch as the *primary*. It cannot be
bound as `base_computation` — the harness `jax.jit`s it — so before anything
can be measured, the source has to be understood and ported. (`cuda` never
reaches this phase: Phase 0.1 refuses it.)

1.  **Check if already done**: if `<work>/base.py` and
    `<work>/torch_context.md` both exist, skip to Phase 0.6.
2.  **Read and follow**
    {{reference:tpu-kernel-development/kernel-worker/analyze-torch-source.md}}.
    It writes `<work>/torch_context.md` and `<work>/base.py`.
3.  **Verify on disk**: both `<work>/base.py` and the brief must exist and be
    non-empty. Also check `base.py` binds correctly, since every later phase
    depends on it:
    ```bash
    python3 -c "import ast; s=open('<work>/base.py').read(); ast.parse(s); assert 'def computation' in s"
    ```
    If any check fails, follow the reference again (up to 3 attempts).
4.  **Record it in state**: re-read `<work>/state.json`, set
    `primary.context_path` to the fully resolved path of the brief you just
    verified, and write the file back. Change nothing else.

This phase produces understanding, not optimization. It writes no Pallas and
does not touch the plan; the brief it leaves behind is read by
Phase 1's planning step every iteration.

## Phase 0.9: Verify the Port Against Golden — THE GATE (ONCE)

**Skip when `state.primary.golden_path` is `null`** (a `jax` primary or a
degraded Phase 0.3). Record `"port_verified": null` with the reason and
continue.

Otherwise this is a hard gate. A run whose baseline is wrong should not spend
five iterations optimizing against it — that is worse than no run, because it
ends in a confident, wrong speedup.

1.  **Run the check**:
    ```bash
    {{runtime}} compute run --code {{script:tpu-kernel-development/verify_port.py}} --timeout 600 \
      --input <work>/base.py:base.py \
      --input <work>/torch_golden.npz:torch_golden.npz \
      --input <work>/torch_golden.json:torch_golden.json \
      --output port_verification.json:<work>/port_verification.json \
      -- base.py torch_golden.npz torch_golden.json \
         --atol <atol> --rtol <rtol> --out port_verification.json
    ```
    `verify_port.py` pins `JAX_PLATFORMS=cpu`, so this runs `base.py` on the
    target's **CPU** backend and never occupies a chip. That is deliberate:
    `base.py` is contractually pure JAX so CPU execution is valid, and keeping
    the check off the accelerator means a failure means the port is wrong
    rather than that the hardware rounds differently.

    Pass `--device tpu` when you want the stronger claim — that the port is
    right on the hardware the run actually measures on. The tool then only
    *renders* a self-contained script with the golden arrays base64-inlined
    (exit 4, path on stdout as `TPU_SCRIPT:`); you run that script through
    `compute run` yourself, capture its stdout, and re-invoke with
    `--device tpu --tpu-stdout <captured>` to record the verdict. The tool
    owns no transport, which is why it is two steps.
2.  **Branch on the exit code:**
    -   **0** → set `"port_verified": true` in state and proceed to Phase 0.10.
        The run's denominator is now evidence-backed rather than assumed.
    -   **1 (MISMATCH)** or **2 (PORT_UNRUNNABLE)** → read and follow
        {{reference:tpu-kernel-development/kernel-worker/fix-port.md}}, then
        re-run the check. Up to **3 attempts total**.
    -   **3 (MALFORMED)** → the golden file or `base.py` is missing its entry
        point. Fix the upstream phase; do not start a port repair.
    -   **5 (TOO_LARGE_TO_EMBED)** → only from an explicit `--device tpu`.
        Re-run with `--device cpu`; the check is just as valid there.
3.  **After 3 failed attempts, STOP THE RUN.** Append the final
    `port_verification.json` diagnosis to
    `<work>/tpu_kernel_debug_history.md`, set `"port_verified": false` in
    state, and return a `kernel-worker-result` of `status: "failed"` with
    `failure_reason: "test_failure"` saying the baseline could not be verified.
    Do NOT continue to Phase 0.10. Do NOT loosen the tolerances to make it pass.
4.  **Record it in state**: `"port_verified": true | false`, plus
    `"port_verification_path"`.

5.  `port_verified: true` means *"agrees with the source within the run's
    tolerance"*, not *"is the same computation"*: a difference smaller than
    `atol` (a dropped epsilon shifts the result by 7.8e-05) passes. Read a
    later kernel that matches `base.py` but not the user's module against
    this.

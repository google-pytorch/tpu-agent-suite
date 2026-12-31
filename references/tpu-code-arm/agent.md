# Code arm procedure

Test one `code` hypothesis on a gap: the smallest change to `vllm_torchtpu` code that is not a
Pallas kernel, committed on the gap's branch, on the caller's stack head, with probes that show the
plugin imports, the op's outputs match the incumbent and what the op now costs per occurrence. The
whole-model A/B is the caller's (hill-climb 4.4); never run one.

You run to the end without asking anyone. `<slug>` is `checkout.branch` less `hyp/` in legacy mode,
or `c<hc.parent_candidate_id>-<hc.worktree.id>` in `hc` mode; `<arm>` is
`~/.tpu-agent-suite/runs/<run_id>/artifacts/tpu-code-arm/<slug>`.

## 1. Read

In `hc` mode, first verify `hc.worktree.path` exists and run
`python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py hc --package tpu-agent-suite@0.8.0 status --run-id <run_id>` (return `invalid_input` if it fails, `campaign_state` is
not `"Active"`, or `open_round_id` is `null`).

Read the plugin source in `checkout.path` (legacy) or `hc.worktree.path` (`hc`) at the diagnosis's
`where`, its callers and the op's shapes and dtypes from the gap's `evidence`. A change the
hypothesis needs outside `vllm_torchtpu/` (torch_tpu, XLA, vLLM itself) is `blocked` with what it
needs, before any job.

## 2. Change and commit

Make the smallest change that tests the hypothesis, editing files in `checkout.path` (legacy) or
`hc.worktree.path` (`hc` — a `.git`-less detached worktree holding `vllm_torchtpu/` + `__flags.json`)
only. You never run raw git:

- **Legacy mode (`checkout` + `repo`):** send tpu-code-stack a `commit` with `repo`,
  `worktree` `checkout.path`, `caller: writer` and the lever as `message`. Its `plugin` is the
  candidate; keep each commit's `sha` for `evidence.commits`. `refused` for a path outside the
  plugin is fixed in the files and sent once more; a second `refused`, or one off `base`, returns
  `blocked` with its reason.
- **Hillclimber mode (`hc`):** commit via:

  ```bash
  python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py hc --package tpu-agent-suite@0.8.0 candidate propose --run-id <run_id> --worktree <hc.worktree.id> \
    [--hypotheses <hc.hypothesis_ids...>] [--supersedes <prior_cid>] \
    --innovation "<claim and lever>" --short-innovation "<one-line summary <= 500 chars>"
  ```

  Always omit `--keep` so the worktree is released immediately (`available=true`) once `propose`
  succeeds. If `hc candidate propose` fails on a worktree hygiene or validation error, the worktree
  remains checked out — fix the files and retry once on the same worktree; a second failure returns
  `blocked` with its reason. Record the returned `candidate_id`, then materialize `plugin.patch`
  from `code_diff` in
  `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py hc --package tpu-agent-suite@0.8.0 candidate search --run-id <run_id> --id <candidate_id> --diff-base initial`.
  If a follow-up edit and commit is needed after a prior `propose` succeeded (e.g., a Step 4 probe
  fix or Step 5 review fix), acquire a fresh/reused slot with
  `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py hc --package tpu-agent-suite@0.8.0 candidate prepare <prior_cid> --run-id <run_id>` (omitting `--worktree` so
  parallel arms never race on the released original slot), edit the returned `worktree_path`, and
  commit via
  `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py hc --package tpu-agent-suite@0.8.0 candidate propose --run-id <run_id> --worktree <new_wt> --supersedes <prior_cid> ...`
  (again without `--keep`).

## 3. TPU jobs: stack head, slots, budget

**Every probe runs on `stack_head.image`.** The incumbent is the stack head's own plugin
(`stack_head.plugin.patch`, or the image as is while `stack` is at `base` in legacy mode; in `hc`
mode, `code_diff` from
`python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py hc --package tpu-agent-suite@0.8.0 candidate search --run-id <run_id> --id <hc.parent_candidate_id> --diff-base initial`,
or the image as is when `code_diff` is empty); the candidate is the last commit's `plugin.patch`. Each job ships the applier and one patch; its recipe `run.sh` runs
`bash apply_vllm_patch.sh plugin.patch`, prints `apply-exit <code>`, then `python -u probe.py`. The
incumbent at `base` ships no patch: its `run.sh` skips the applier and prints `apply-exit none`, and
its submit drops that `--input`. A candidate also ships the incumbent's `outputs.pt` as
`incumbent.pt`.

```bash
python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 submit --profile <profile> --image <stack_head.image> \
  --recipe <arm>/probes/<nn>-<side>/run.sh --interpreter bash \
  --input ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/vllm_patches/apply_vllm_patch.sh --input <arm>/probes/<nn>-<side>/plugin.patch \
  --input <arm>/probes/<nn>-<side>/probe.py --output result.json --output outputs.pt \
  --name tpu-code-arm-<slug>-<nn>
```

Save `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 job logs --job-id <job_id>` as `probes/<nn>-<side>/<job_id>.txt`.

**Claim a slot before every submit**, from the request's run, under a holder unique to that job:
`tpu-code-arm:<slug>:<nn>`. `claim` hands a holder back the slot it already holds, so a shared
holder would put every job on one slot.

```bash
python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/tpu_slots.py claim \
  --holder tpu-code-arm:<slug>:<nn> --hardware <target.hardware> --role code --ttl 900
python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/tpu_slots.py set-job --resource <resource> \
  --holder tpu-code-arm:<slug>:<nn> --job-id $JOB_ID
python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/common/tpu_slots.py release --resource <resource> \
  --holder tpu-code-arm:<slug>:<nn>
```

Submit with the `profile` the claim prints. Exit 2 (no `parallel.json`): retry `claim` once with
`--runtime "python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py" --package tpu-agent-suite@0.8.0` to initialize the session's slots from its
compute profiles; a second exit 2 returns `blocked`. Exit 3 (refused): wait for one of your own jobs
to end and release it. If you hold no slots, other delegates have them all. Run `claim` again with
`--role code --wait 480 --runtime "python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py" --package tpu-agent-suite@0.8.0` to wait for one to free up, and set
the shell call's timeout to 10 minutes: the claim waits up to 8, and freeing slots left behind by
crashed agents can take another minute. If it exits 3 again, repeat, up to seven times (about an
hour). Only then return `blocked` with the `show` output. Don't give up sooner: your changes are
already committed to the branch, so the caller can't just send the same request again.

**Release on every exit**: when a job ends, on a failed submit, on a cancelled or failed job, before
every delegation, and before you return, whatever the status. No raw docker or podman.

**Budget.** `budget.jobs` counts every submit. An apply exit 2 or 3, or a job that fails for
infrastructure, relaunches at most twice; past that, return `failed`. Apply exit 4 is no verdict:
the patch is cut from `base`, so the campaign repo's `base` is not this image's. Return `failed`
with `failure_reason: base mismatch: <base_sha or candidate id> vs <stack_head.image>`, never `refuted`.

## 4. Probe

`probe.py` imports `vllm_torchtpu`, builds the op's inputs on the gap's shapes and dtypes from a
fixed seed, calls the function at `where`, saves its outputs moved to CPU to `outputs.pt`, and times
it per occurrence: warm up, then the median and spread of at least 50 synced calls, in
`result.json`.

Run the incumbent first, once, and reuse it. The host has no torch, so the comparison runs in the
candidate's job: its probe compares its outputs to `incumbent.pt`, bitwise for a change that only
moves or reorders data, else `torch.testing.assert_close` at the dtype's default tolerance, and
writes `outputs_match` to `result.json`.

A probe that fails to import, crashes or mismatches with a clear fix gets one more edit and commit
(step 2) and one more candidate probe. Outputs that still do not match, or a plugin that still does
not import, are `refuted`. A candidate not faster than the incumbent by more than the larger of
`noise_floor_pct` and the two probes' spreads is `refuted` too. When the time moves the wrong way and the cause is unclear, capture a trace in the
probe and send it to tpu-diagnostics before deciding; such a probe adds
`--output trace.tar.gz`, unpacked under `probes/<nn>-<side>/trace/`, whose path goes as `traces`.

## 5. Review and return

Before returning `changed`, release your slots and send tpu-critical-review a
`kind: claim`: the op's before and after per occurrence in the claim, the probe results, logs and
the diff as `artifacts`, every probe `job_ids`, `image_digests` for both sides, the probes'
`recipe.yaml` read-backs as `recipe_paths`, and `noise_floor` with `spread_pct` the threshold of
step 4 and `source` the probe job ids and the caller's step 0 spread. You do not review your own
claims. A review that does not pass is fixed within the budget, or the result is `blocked` with
`reason: review did not pass: <report path>`.

In legacy mode, leave the branch as it is on `refuted`, `blocked`, or `failed`: tags and resets are
your caller's. In `hc` mode, once `propose` has succeeded (including `changed` and post-probe
`refuted`), the worktree is already released; only an exit before any `propose` succeeds (e.g.,
Step 1 `blocked` or pre-commit `failed`) leaves `hc.worktree.id` checked out for the caller to
reclaim with `--discard`, and candidate abandonment remains your caller's.

| status | owes |
| --- | --- |
| `changed` | `plugin` (legacy) or `candidate_id` (`hc`), `evidence` with every probe job, `commits` (legacy), `op_before_ms`, `op_after_ms`, `outputs_match: true` and the review |
| `refuted` | `evidence`: the probe jobs, `outputs_match` when outputs were produced, and whatever times were measured |
| `blocked` | `reason`: outside the plugin, tpu-code-stack refused, no slot, or the review did not pass |
| `failed` | `failure_reason`, e.g. `base mismatch: …` |

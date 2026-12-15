# Cloud TPU Workload Diagnostic Protocol

This protocol defines the deterministic triage sequence for ML training and
inference failures on Cloud TPU clusters (Pathways, MaxText, JAX, Megascale,
GKE, Kueue, JobSet).

## 1. Environment & Pre-flight Resolution

1.  Resolve cluster and project defaults before querying telemetry:
    -   Use values passed in the request (`project_id`, `cluster_name`,
        `location`, `namespace`, `workload_id`, `lookback_hours`, `start_time`,
        `end_time`).
    -   When `project_id`, `cluster_name`, or `location` are omitted, check
        the active saved profile locally via
        `{{runtime}} config --package {{package_tag}} show --json` and read
        `profiles[active_profile].params`.
    -   Run the adapter pre-flight check to confirm `gcloud` authentication and
        `kubectl` reachability.
2.  Never run interactive login commands or prompt the user directly from a
    subagent. If required identifiers or valid credentials are missing, return
    `status: "needs_input"` with exact, actionable `questions`.

## 2. Read-Only Corpus & Per-Run Artifact Boundary

-   Treat the shipped knowledge corpus under
    `{{data:tpu-workload-troubleshooting}}` as **strictly read-only**. Never
    create, edit, or delete files inside it.
-   Write and reuse all downloaded logs, extracted timelines, intermediate
    JSON files, raw `.raw.json` companion logs, and the final failure table
    under `{{runs}}/<run_id>/troubleshoot/`.
-   Always pass `--run-dir {{runs}}/<run_id>/troubleshoot` to the runner adapter
    so every upstream script writes strictly to the per-run scratch directory
    (which `WIKI_SCRATCH_DIR` binds to `scratch/` paths). Once saved in
    `{{runs}}/<run_id>/troubleshoot/`, reuse those cached `.json` and
    `.raw.json` files instead of re-querying.

## 3. Deterministic Triage Sequence

1.  **Catalog Lookup**:
    -   Read `{{data:tpu-workload-troubleshooting/INDEX.md}}` to match the
        reported failure mode against known symptoms, playbooks, and workflows.
    -   Inspect available actions (`--list-actions`) and workflows
        (`--list-workflows`) rather than guessing action names.
2.  **Telemetry Collection**:
    -   Execute read-only wiki actions (`execution_mode: "command"`,
        `requires_approval: false`) strictly via the runner adapter to gather
        workload timestamps, Cloud Logging entries, GKE/JobSet/Kueue object
        state, and disruption windows. Never run `gcloud logging read`,
        `gcloud`, or `kubectl` directly as a shell workaround.
    -   Preserve and reuse raw outputs (including `<output_stem>.raw.json`
        companion files written by `pull_and_format_logs`) unmodified in
        `{{runs}}/<run_id>/troubleshoot/` so the reviewer agent can
        independently verify every UTC timestamp and verbatim quote.
3.  **Symptom Matching & Root-Cause Narrowing**:
    -   Read matching symptom and playbook pages under
        `{{data:tpu-workload-troubleshooting}}`.
    -   When an action returns `status: "ai_action_required"`, execute the
        analysis inline using the returned prompt and evidence files (never
        spawn nested CLI subprocesses).
    -   Distinguish **culprit hosts** (earliest fault, hardware error, ICI link
        flap, preemption, or OOM) from **victim hosts** (downstream collective
        timeouts or watchdog aborts).
4.  **Specialist Boundaries**:
    -   If the failure involves an XProf trace, `.xplane.pb` file, or
        step-time/HBM-profile inspection, delegate to {{agent:tpu-diagnostics}}.
        Do not parse XProf traces directly.
    -   If static TPU hardware, runtime, or API documentation is needed,
        delegate to {{agent:tpu-knowledge-base}}.

## 4. Safety & Approval Guardrail

-   Any action declaring `requires_approval: true` is blocked by the runner
    adapter (exit code 4, `status: "approval_required"`) unless `--approved` is
    explicitly supplied.
-   Only pass `--approved` when the exact `action_id` is listed in the request's
    `approved_actions` array.
-   Otherwise, include the exact command, reason, and `requires_approval: true`
    in `proposed_mitigations`, add a clear confirmation question to `questions`,
    and return `status: "needs_input"`.

## 5. Mandatory Adversarial Review

Before returning `status: "completed"`:

1.  Write the Level A and Level B failure table to
    `{{runs}}/<run_id>/troubleshoot/failure_table.md`.
2.  Delegate to {{agent:tpu-troubleshoot-reviewer}} with `evidence_dir`,
    `candidate_report_path`, `claimed_culprit_hosts`, and
    `claimed_root_cause_category`.
3.  If the reviewer returns `verdict: "fail"`, resolve every item in
    `unsupported_claims` and `missing_checks` against raw evidence and re-verify
    before completing. If evidence genuinely cannot substantiate a unique
    culprit, return `status: "inconclusive"` rather than guessing.

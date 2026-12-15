# Failure Table & Evidence Grounding Specification

Every completed troubleshooting run must write a structured failure table to
`{{runs}}/<run_id>/troubleshoot/failure_table.md` before requesting adversarial
review.

## 1. Evidence Grounding Rules

-   **Verbatim quotes only**: Every entry in `evidence_quotes` and every log
    line in the failure table must be an exact substring from a saved raw
    artifact in `{{runs}}/<run_id>/troubleshoot/`. Never paraphrase or
    reconstruct timestamps.
-   **Earliest-fault ordering**: Sort disruption events chronologically (UTC). A
    worker that logs a collective timeout seconds after another host logs an
    ICI, hardware, or preemption fault is a **victim**, not a **culprit**.
-   **Per-attempt grouping**: Include one row per restart attempt or
    interruption (e.g., `Attempt 0` for initial/absorbed, `Attempt 1`, ...; or
    `Run` in per-run forensics mode). Cluster same-host peer reports by
    incident rather than adding a row per log line, and begin each attempt at
    its earliest primary failure (distinguishing downstream cascades/victims).
-   **Explicit uncertainty**: Separate `observed` facts (direct log or event
    lines) from `inferred` links. If no raw artifact establishes a unique
    culprit host, leave `culprit_hosts` empty and report
    `status: "inconclusive"`.

## 2. Level A: Workload & Incident Summary Table

Include one summary table covering the overall failure window:

| Field                            | Value                                    |
| :------------------------------- | :--------------------------------------- |
| **Workload ID**                  | `<jobset or workload name>`              |
| **Cluster / Project / Location** | `<cluster> / <project> / <location>`     |
| **Machine Type / Infra Spec**    | `<accelerator / topology / machine>`     |
| **Time Window (UTC)**            | `<start_time> .. <end_time>`             |
| **Primary Root-Cause Category**  | One of: `hardware_tpu`,                  |
:                                  : `network_ici_dcn`, `software_framework`, :
:                                  : `oom_hbm_host`, `scheduling_preemption`, :
:                                  : `infra_maintenance`, `configuration`,    :
:                                  : `unknown`                                :
| **Culprit Host(s)**              | `<comma-separated hostnames or "none     |
:                                  : established">`                           :
| **Matched Symptoms**             | `<symptom page IDs from corpus>`         |
| **Reviewer Verdict**             | `<pass / fail / skipped>`                |

## 3. Level B: Per-Attempt Failure Table

Follow the Debug Wiki per-attempt schema (`concepts/failure-tables.md` and
`actions/ai-generate-failure-table.json`): include **one row per restart
attempt or disruption** sorted chronologically (UTC), citing the earliest
primary failure for that attempt.

| Restart Attempt | Timestamp (UTC) | Culprit Pod & Host | Root Signature / Mechanism | Downstream Impact & Failure Mode | Case | Recovery Outcome | Source Artifact & Logs Link |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Attempt 0` | `2026-11-18T14:12:03.112Z` | `<pod> (<node>)` | `<exact verbatim log or event substring>` | `<exit code, cascade/victim summary, or inter-attempt delta>` | `<1 of 7 enum>` | `<RestartJobSet, BackoffLimit, Recovered, ...>` | `<relative path in troubleshoot/>` + `[Logs]` deep link |

-   **Culprit for global errors**: For software, configuration, or quota errors
    not tied to a faulty machine, name the pod and host where the error was
    first detected (rather than `N/A`), while keeping `culprit_hosts` empty in
    Level A when no faulty hardware host is implicated.
-   **`Case` enum (strict)**: Use one of the 7 values from
    `concepts/failure-tables.md`: `Monitor for Potential HW Issue`,
    `Recommend Node Replacement`, `Expected HW Interruption - No Action`,
    `Expected HW Interruption - Detected repeated bad machine`,
    `Elastic Upshard`, `Manual Intervention`, or `Unknown Case` (with the
    uncertainty explained).
-   **Logs deep link**: Include
    `[Logs](https://console.cloud.google.com/logs/query;query=resource.labels.pod_name:%22{workload_prefix}-%22;project={project_id})`
    per attempt row (using the active workload prefix and project ID).
-   **Cascade / victim detail**: Summarize downstream peer-loss or `SIGTERM`
    cascades inside **Downstream Impact & Failure Mode** (or a brief note below
    the table) rather than adding separate rows per log line.

## 4. Required Sections in `failure_table.md`

1.  **Level A Summary Table** (above)
2.  **Level B Per-Attempt Failure Table** (above)
3.  **Root-Cause Narrative**: Concise causal chain linking the earliest primary
    fault in each attempt (and inter-attempt time deltas) to the workload
    failure.
4.  **Proposed Mitigations**: Read-only recommendations and any approval-gated
    cluster actions (with exact command, blast radius, and rollback note).
5.  **Gaps & Unchecked Signals**: Telemetry streams that were unavailable,
    empty, or access-denied during the run.

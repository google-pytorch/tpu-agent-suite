---
title: Data Loss Pipe Closed
description: DATA_LOSS pipe closed or XlaRuntimeError DEADLINE_EXCEEDED lost connection to peer when a TPU worker host dies, OOMs, or is killed by a signal.
type: symptom
internal_only: false
tags: [tpu, pathways, training, triage]
created: 2026-05-13
updated: 2026-11-11
---


## Symptom signature

```text
DATA_LOSS: Pipe from scheduler to aggregator <jobset-name>-worker-0-0.:29001 closed unexpectedly
```

Or on the JAX client / Pathways runtime when a worker exits:

```text
XlaRuntimeError: DEADLINE_EXCEEDED: lost connection to peer
```

And on surviving peer `pathways-worker` pods when another worker in the slice is
killed (for example by an external `SIGILL` on `worker-job0-*-0`):

```text
Server pipe /worker_to_worker id=7647480592439503971: Break idle pipe DEADLINE_EXCEEDED: lost connection to peer at http://machine/<culprit_node>/events ... (Quick-restart requested but unsupported in Cloud/OSS.) Binary exited with code: 1
```

A shard of a JAX array or a worker-to-worker RPC pipe became unavailable because
a peer host died, OOMed, or exited. `<jobset-name>-worker-0-0` is the GKE pod
name; JAX process 0 may be a different worker ([[debugging-gotchas]]).

## Verification

-   **Extract the Primary Culprit Node (`<culprit_node>`):** The GKE node /
    instance name (`gke-tpu-...`) is embedded directly in
    `lost connection to peer at http://machine/<culprit_node>/events` or
    `<culprit_node> exiting`. Never infer the culprit host from
    `DATA_LOSS: Device device(N,...,slice=K) is unplaced` coordinates, which
    only show where the client first noticed the missing shard.
-   **Distinguish primary culprit from cascade victim:** When a worker logs
    `Server pipe /worker_to_worker ... lost connection to peer at
    http://machine/<culprit_node>/events ... (Quick-restart requested but
    unsupported in Cloud/OSS.) Binary exited with code: 1`, the pod that exited
    with code 1 (e.g., `worker-job0-1-193-fxkvb` on `gke-tpu-node-xxxx` in
    `example-elastic-4x1k` Attempt 4) is a **cascade victim** of
    `<culprit_node>` (e.g., `gke-tpu-node-xxxx`, where `worker-job0-1-0-zf9cx`
    was killed by `SIGILL` 22 seconds earlier). Never attribute the root cause
    to the cascade victim.
-   Use [[extract-culprit-hosts]](`min_reporting_pods >= 3`) to separate broadly
    reported primary node deaths from narrow 1–2 pod teardown cascades.
-   **Distinguish Elastic Config / Mesh Bugs (`DATA_LOSS` without hardware
    death):**

    -   *Omitted `--elastic-slices` / `--virtual_slices`:* If an elastic run
        loops on `0/1 slices available. Wanting at least 1/1` and
        `DATA_LOSS: Device ... is unplaced`, verify the launcher passed
        `--elastic-slices` and
        `--custom-pathways-proxy-server-args='--virtual_slices=...'`.

    -   *AXLearn elastic fork mesh override:* If scale-down logs
        `[ELASTIC] Executing zero-RAM scale-up via pure JAX shard rebinding`
        followed by `DATA_LOSS: Full data loss while cloning`
        (`PlacementDataLoss`), a fork mesh override (e.g. `pipeline=2, data=1`
        instead of `pipeline=1, data=2`) caused shard rebinding to destroy
        replicated state (fixed in `CIeNET-International/axlearn@1ad47f4f` /
        `@77017cbf`).

    -   *Non-elastic `DATA_LOSS` swallowed as `EXIT_CODE=0`:* In older MaxText
        `train.py`, `DATA_LOSS: Detected dead by scheduler` was caught
        (`Training stopped: next(self.data_iterator) failed`) and exited
        `EXIT_CODE=0`, marking the JobSet `Completed` instead of restarting
        (fixed in MaxText `7dccd435` / `195fb73c`).

-   Inspect the primary culprit node's container logs (`--action=errors` /
    `--action=workers` in [[debug-workload-script]] or
    [[query-crash-signatures]]), pod events (`--action=pod-events`: `Evicted`,
    `OOMKilling`), host OOM logs (`--action=node-ooms` /
    [[query-node-health-events]]), and GCE VM interruptions
    (`--action=interruptions` / [[query-vm-termination-events]]).

## Routing

-   Worker logs & readiness: [[pathways-cluster-readiness]],
    [[pathways-debugging-principles]].
-   Culprit node extraction: [[extract-culprit-hosts]].

## Connections

-   **Workflows**:
    -   [[pathways-cluster-readiness]]
-   **Actions**:
    -   [[extract-culprit-hosts]]
    -   [[query-crash-signatures]]
    -   [[query-node-health-events]]
    -   [[query-vm-termination-events]]
-   **Playbooks**:
    -   [[pathways-debugging-principles]]
-   **Concepts**:
    -   [[pathways]]
-   **Symptoms**:
    -   [[elastic-reshard-pytree-mismatch]]
    -   [[sigill-worker-kill]]
    -   [[tpu-coordinator-oom]]
-   **Tools**:
    -   [[debug-workload-script]]

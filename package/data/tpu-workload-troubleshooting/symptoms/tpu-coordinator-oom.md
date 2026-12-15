---
title: TPU Coordinator OOM
description: Host (CPU) RAM OOM kills (exit 137 without OOMKilled pod event, Memory cgroup out of memory, oom-kill, OOMKilling, or GCE serial_port_1_output) on the Pathways head pod, McJax coordinator, or TPU worker/sidecar hosts.
type: symptom
internal_only: false
tags:
- tpu
- pathways
- training
- out_of_memory
created: 2026-06-13
updated: 2026-11-11
---


# TPU Coordinator OOM

## Symptom signature

> [!NOTE] Container names such as `user-workload` / `main` / `jax-tpu` and
> `colocated-python-sidecar` are used as placeholders for those container roles
> throughout this document. Because users can customize main or sidecar
> container names in their pod or JobSet YAML, run `neighbors`
> ([[debug-workload-script]]) to discover the actual container names and pass
> `--sidecar_container=<name>` when customized.

-   **Pathways workloads:** The CPU head pod (`<workload>-pathways-head-0-0-*`
    running on a CPU node pool) or a TPU host container (`pathways-worker` or
    the colocated Python sidecar container) restarts or exits with status `137`
    (often **without** an `OOMKilled` reason in container logs or pod events).
    Pathways workloads have a CPU head node running `user-workload`,
    `pathways-rm`, and `ifrt-proxy`. The agent MUST NOT execute McJAX-specific
    steps, headless worker 0 coordinator assumptions, or McJAX playbooks on
    Pathways workloads. Query node OOMs via [[query-node-health-events]] or the
    **Pathways-only** `--action=node-ooms` mode in [[debug-workload-script]].

-   **McJAX workloads:** The coordinator pod (`pod-0-0` / worker 0 running
    directly on TPU nodes without a separate CPU head pod) restarts or exits
    with status `137`. McJAX workloads run headless JAX across TPU worker nodes
    with NO Resource Manager (`pathways-rm`), NO IFRT proxy (`pathways-proxy`),
    and NO CPU head pod. The agent MUST NOT execute Pathways-specific scripts
    (e.g., `debug_workload.py` or queries filtering for `pathways-head`,
    `pathways-proxy`, `pathways-rm`) on McJAX workloads. Follow
    [[query-node-health-events]] and [[mcjax-debugging-playbook]].

-   Before the crash: MFU drops to 0-15% and host RAM grows steadily across
    steps or across repeated elastic slice replacements / checkpoint restores.

-   In `k8s_node` (`containerd` / kernel `Event` / `node-problem-detector`
    `OOMKilling` or `SystemOOM`) or GCE serial-console logs
    (`serialconsole.googleapis.com/serial_port_1_output`) on the coordinator or
    TPU worker nodes (via [[query-node-health-events]], or `--action=node-ooms`
    in [[debug-workload-script]] for Pathways workloads) — note that
    `(train.py)` in `Killed process 1501424 (train.py)` below is an illustrative
    example process name that will match whatever entrypoint script or binary
    the user's workload launches:

```text
level=info msg="TaskOOM event container_id:\"0ecb63dcfe4e26d625b63ada75e8b356a57b97d5f5824879eb74e07cbb906cba\""
Memory cgroup out of memory: Killed process 1501424 (train.py) total-vm:287966520kB, anon-rss:96321092kB, file-rss:522008kB, shmem-rss:0kB, UID:0 pgtables:237676kB oom_score_adj:-997
```

## Triage

-   **Distinguish Host (CPU) RAM OOM from TPU HBM OOM and Worker Host OOM:**
    When `Memory cgroup out of memory: Killed process`, `oom-kill`,
    `oom_reaper`, or `OOMKilling` appears on `pathways-head` (or McJAX worker
    0), explicitly report that it is **host (CPU) RAM**, not TPU HBM. If
    `OOMKilled` / `cloud_pathways_` cgroup kills occur on the **TPU worker
    hosts** (e.g., during Orbax `/tmp/sidecar` save double-copy or TFDS +
    colocated Python), see [[pathways-worker-host-oom]]. A TPU HBM OOM logs
    `RESOURCE_EXHAUSTED` in worker or user-workload logs ([[hbm-oom]]) and
    requires sharding/batch-size changes rather than increasing container memory
    limits.
-   **Strict Path Separation for Pathways vs. McJAX OOM Triage:** The agent must
    first verify the workload architecture and strictly follow the matching path
    without cross-executing:

    -   **Pathways (`--action=node-ooms` / [[query-node-health-events]]):** In
        Pathways runs, the user's main Python entrypoint script (inside the
        `user-workload` / `jax-tpu` container), `pathways-proxy`, and
        `pathways-rm` run on `pathways-head-0-0` (on a CPU node pool such as
        `cpu-np`), while `pathways-worker` and the colocated Python sidecar
        container run on TPU nodes. Always include both the CPU head node and
        TPU worker nodes when running [[query-node-health-events]] or
        `--action=node-ooms`. Do NOT execute McJAX-specific actions or assume a
        headless TPU worker 0 coordinator.

    -   **McJAX ([[query-node-health-events]] / [[mcjax-debugging-playbook]]):**
        In McJAX runs, all containers run directly on TPU nodes without a
        `pathways-head` pod, without `pathways-rm`, and without
        `pathways-proxy`. The agent MUST NOT execute `debug_workload.py` or
        inspect Pathways proxy/RM containers on McJAX workloads. Query the TPU
        node's `k8s_node` events via [[query-node-health-events]] or GCE serial
        console directly:

    ```text
    resource.type="gce_instance"
    labels."compute.googleapis.com/resource_name"="<Pathways head or TPU node>"
    log_id("serialconsole.googleapis.com/serial_port_1_output")
    SEARCH("oom-kill")
    ```

-   Plot host RAM over the job's life. Resets and stays flat after each
    restart = configuration/over-allocation; grows across steps or elastic
    transitions until crash = leak or uncollected host-side resharding/Orbax
    buffers.

-   Check whether `--megascale_grpc_enable_xor_tracer=true` is set.

## Root Cause and Mitigation

-   **Recommended Baseline Pathways Head Container Allocations:** Insufficient
    CPU or memory on `pathways-head` containers is a leading cause of silent
    crashes or `SIGTERM received by PID 1` restarts. Ensure at least:

    | Container                       | Recommended Memory | Recommended CPU |
    | :------------------------------ | :----------------- | :-------------- |
| **JAX Client (`user-workload` / `jax-tpu`)** | `100 GiB` | `16` |
| **Pathways Proxy (`pathways-proxy`)** | `100 GiB` | `16` |
| **Resource Manager (`pathways-rm`)** | `32 GiB` | `16` |

-   **Pathways CPU head (`pathways-head-0-0`) cgroup memory exhaustion after
    repeated elastic transitions (e.g., `example-elastic-4x1k` Attempt 5):**
    When an attempt undergoes multiple back-to-back slice losses and
    replacements, host-side Python/Orbax checkpoint and mesh-resharding buffers
    accumulate in `train.py` (`96.3 GB` `anon-rss`), breaching the `100Gi`
    `jax-tpu` container memory limit. Increase the Kubernetes memory
    request/limit on `pathways-head` (`jax-tpu`) above `100Gi` and release
    host-side checkpoint/resharding buffers across elastic recoveries.

-   Known leak (one historical example, not the general rule):
    `--megascale_grpc_enable_xor_tracer=true` leaked host RAM on the coordinator
    at 32k chips through a metrics-recording bug. Set
    `--megascale_grpc_enable_xor_tracer=false`.

-   Otherwise: excessive logging, large model-state aggregation, or data
    pipelines on the coordinator (use [[pathways-sidecar]] / Colocated Python
    and `ENABLE_PATHWAYS_PERSISTENCE=1` in [[orbax]]). Check [[known-issues]]
    for known leaks.

## Connections

-   **Workflows**:
    -   [[hbm-oom-triage]]
-   **Actions**:
    -   [[analyze-hbm-oom]]
    -   [[query-node-health-events]]
-   **Playbooks**:
    -   [[elastic-vs-permanent-failure]]
    -   [[hbm-oom-triage]]
    -   [[mcjax-debugging-playbook]]
    -   [[pathways-debugging-principles]]
-   **Symptoms**:
    -   [[false-preemption-sigterm]]
    -   [[hbm-oom]]
    -   [[pathways-worker-host-oom]]
-   **Concepts**:
    -   [[known-issues]]
    -   [[pathways-sidecar]]
-   **Tools**:
    -   [[debug-workload-script]]
    -   [[orbax]]

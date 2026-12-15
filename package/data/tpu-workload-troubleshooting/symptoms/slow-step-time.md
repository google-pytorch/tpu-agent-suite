---
title: Slow Step Time (Performance Degradation)
description: "Workload executes training steps at an abnormally slow pace without crashing, often caused by stragglers, data loader bottlenecks, MegaScale pre-mapped DMA buffer exhaustion, or degraded interconnect links."
type: symptom
internal_only: false
tags: [tpu, training, hangs, metrics, monitoring, gke, mxla]
created: 2026-06-13
updated: 2026-11-03
---


# Slow Step Time (Performance Degradation)

## Definition / Explanation

A **Slow Step Time** symptom occurs when the training workload continues to
progress and does not crash or hang, but the time required to complete each
training step (forward/backward pass) increases significantly compared to the
baseline. This results in reduced training efficiency and lower Model FLOPs
Utilization (MFU), increasing the cost and duration of the job.

On GKE clusters running version `1.36.0-gke.4447000` and later, **ML Diagnostics
Workload Monitoring** ([[workload-monitoring]]) automatically tracks aggregated
TPU duty cycle across the workload and triggers a **`PERFORMANCE_DEGRADATION`**
monitored event when it detects a **15% drop in aggregated TPU duty cycle**
(default threshold, evaluated after a **15-minute `maxLongDutyCycleDuration`
warmup gate** from the last notification time on each `RUNNING` transition,
comparing backward-looking `[t-5m, t]` vs. `[t-15m, t]` windows).

## How to Identify

1.  **ML Diagnostics `PERFORMANCE_DEGRADATION` Events & AutoCaptured XProf
    Sessions (GKE `>= 1.36.0-gke.4447000`)**: Run
    [[query-mldiagnostics-monitored-events]] via [[ml-diagnostics-cli]] to
    inspect automated `analyzerReports` across all 11 `PERFORMANCE_DEGRADATION`
    subsystems, negative hardware rule-out (`not_detected_analyzers`),
    pinpointed `affected_instances` / `affected_gce_instance_ids`, and
    AutoCaptured XProf `.xplane.pb` traces (`profiler_sessions`).

2.  **Step Time Deviation**: Check goodput/performance dashboards. An increase
    in step time deviation indicates a slowdown.

3.  **Metrics Nuance**: At massive scales, actual step times might be hidden
    from cloud-side telemetry due to privacy/data egress rules. In such cases,
    monitor the *relative step time deviation* rather than raw step times.

4.  **Step Count Graph**: Look at the step count graph over time. A flattening
    slope indicates a slowdown. Gaps in the graph indicate unsuccessful restart
    attempts.

5.  **Data Granularity Challenge**: Step times are often reported to dashboards
    in batches (e.g., every 'n' steps, taking 30-40 minutes). This can mask
    short-lived slowdowns. To calculate granular step times:

    -   Search worker logs for "step started" and "step finished" events.

    -   Calculate the precise timestamp difference between the "incued" and "run
        completion" timestamps.

    -   Specifically, trace the `Enqueueing program` log and match it to its
        corresponding `last_finished_run_id` completion log emitted by
        `real_program_continuator.cc`. The delta between `Enqueueing program`
        and `last_finished_run_id` can be compared across all the workers. In
        one example, you could see that on a unique worker, this delta is
        smaller compared to the rest of the workers, and that is because it is
        spending additional time before enqueuing the program to run unique
        work. For more details on this process, see
        [[trace-program-execution-times]], the
        [[libtpu-timing-outlier-analysis]] workflow, and
        [[analyze-libtpu-timing]].

6.  **XProf Trace `MapDmaBuffer` Registrations & Cloud Logging `BlockAllocator`
    Errors**: In XProf Trace Viewer, inspect the worker execution timeline
    during steady-state steps. Host memory registrations (`MapDmaBuffer` calls)
    are expected only once early during process startup; steady-state
    `MapDmaBuffer` calls or fallback host-to-host memory copies in Megascale
    "Communication Transport" slices confirm a pre-mapped DMA buffer shortage.
    In Cloud Logging (via [[query-workload-logs]]), check **Worker 0-0** for
    throttled (every 300s) `BlockAllocator` exhaustion errors:

    ```text
    ERROR Allocator failed to allocate: 1572864 bytes Allocator Stats. Total: 68719476736 Free: 0 Peak: 0
    Outstanding :: 2097152: 3505 16384: 614 262144: 354 524288: 472 131072: 564 1048576: 15 ...
    Free :: 14680064: 2669 7340032: 1890 3145728: 624 9437184: 210 5242880: 342 2097152: 0 1048576: 1003 ...
    ```

### System Metrics (1-Minute Cloud Monitoring & 10-Second SDK)

Monitor the following Cloud Monitoring metrics (collected every 1 minute by
default, or every 10 seconds when `log_system_metrics=true` is enabled in the
`google-cloud-mldiagnostics` SDK):

-   **TPU Device**: `node/accelerator/duty_cycle`,
    `node/accelerator/tensorcore_utilization`
-   **HBM**: `node/accelerator/memory_bandwidth_utilization`,
    `node/accelerator/memory_used`, `node/accelerator/memory_total`
-   **Host CPU & Memory**: `node/cpu/allocatable_utilization`,
    `node/memory/allocatable_utilization`
-   **MXLA Multi-Slice Latencies (`libtpu >= 0.40.0`)**:
    -   `container/multislice/network/dcn_transfer_latencies`
    -   `container/multislice/network/dcn_inbound_transfer_latencies`
    -   `container/multislice/accelerator/compute_latencies`
    -   `container/multislice/network/collective_end_to_end_latencies`
    -   `container/multislice/accelerator/device_to_host_transfer_latencies`
    -   `container/multislice/accelerator/host_to_device_transfer_latencies`

## Common Root Causes & ML Diagnostics `PERFORMANCE_DEGRADATION` Analyzers

1.  **Single Degraded Machine (Bad Actor)**: In synchronous distributed
    training, the entire cluster must wait at barrier synchronization points. If
    a single TPU machine is performing poorly (due to thermal throttling, PCIe
    bandwidth limitations, or memory degradation), it will drag down the speed
    of the entire workload.
2.  **ML Diagnostics `PERFORMANCE_DEGRADATION` Bottlenecks (11 Automated
    Analyzers)**: When `PERFORMANCE_DEGRADATION` triggers after the 15-minute
    warmup gate, ML Diagnostics evaluates 11 infrastructure and framework
    analyzers to isolate silent metric-only bottlenecks:

    -   **Thermal Analyzer**: Detects TPU nodes overheating in [[tensorcore]]s
        or HBM.
    -   **TPU Throttling Analyzer**: Detects TPU chip throttling due to power,
        thermal, or hardware constraints.
    -   **HBM Capacity Analyzer**: Detects HBM utilization approaching ~90%
        capacity or causing OOMs (recommends XProf traces or batch/model size
        reduction).
    -   **HBM Bandwidth Analyzer**: Detects throttled HBM read/write bandwidth
        due to high chip temperature or bandwidth limits.
    -   **Host Memory Utilization Analyzer**: Detects non-evictable host RAM
        approaching limits from data pipeline prefetching/buffering, checkpoint
        RAM spikes, or custom loader leaks.
    -   **CPU Utilization Analyzer**: Detects host CPU utilization approaching
        allocated pod limits (recommends Cloud Profiling or raising pod CPU
        limits).
    -   **ICI Link Analyzer**: Detects intra-slice Inter-Chip Interconnect
        ([[ici-errors]]) degradation between TPU processors.
    -   **ToR NIC Link Analyzer**: Detects link errors between the Top-of-Rack
        (ToR) switch and host NICs.
    -   **ToR Uplink Congestion**: Detects ToR switch uplink port high
        utilization and fabric congestion.
    -   **PyGrain Data Analyzer**: Detects port-`9431` Prometheus input pipeline
        stalls or PyGrain data loader bottlenecks.
    -   **Async Checkpointing Analyzer**: Detects port-`9431` Prometheus
        asynchronous checkpointing contention or stalls.

3.  **Host Skew (Expensive Evaluations & GCS `429` Dataloader Stalls)**: Running
    expensive evaluation, validation, or metric-logging steps synchronously
    within the main training loop (often on JAX Process 0 or a subset of
    workers) causes other workers to wait at the barrier, stalling overall
    progress. Similarly, when high-QPS dataset reads trigger
    [[gcs-429-503-data-loading]](`ReadObject: RESOURCE_EXHAUSTED` / HTTP 429 sunspot throttling),
    individual worker pods block in `next(train_iterator)` for 5–20s before
    enqueuing their next program, while on-chip TPU execution time remains
    normal.

4.  **Network Performance Issues**:

    -   **TCP Window Size**: At massive scales (e.g. 32k chips) over DCN,
        incorrect TCP configurations (like `tcp_rmem` window sizes) can limit
        bandwidth and slow down communication.

    -   **ICI / OCS Link Degradation**: Packet drops or retransmits on the
        optical switch (OCS) or copper links (see [[ici-straggler-triage]]).

5.  **Checkpointing Bottlenecks**: High GCS latency during checkpoint saves, or
    slow deletions of older checkpoint folders in GCS blocking the next step.

6.  **MapDMA Buffer Shortage & `BlockAllocator` Freelist Isolation**: In
    [[megascale]] workloads, host memory must be registered in the pre-mapped
    pool (`--megascale_grpc_premap_memory_bytes`) before DMA transfers. Because
    `BlockAllocator` rounds requests `<= 1 MiB` to the next power of 2 and
    `> 1 MiB` to the nearest `1 MiB` boundary with strictly segregated freelists
    and no slab splitting or coalescing, large [[orbax]] checkpoint restore
    broadcasts (`7 MiB`, `14 MiB`) strand the majority of linear space in large
    freelists (`Free :: 14680064`, `Free :: 7340032`). When permanently held
    `2 MiB` slabs (`Outstanding :: 2097152`) on Worker 0-0 exhaust the `2 MiB`
    freelist (`Free :: 2097152: 0`) and linear bump-pointer space (`Free: 0`),
    every steady-state `1.5 MiB` collective tensor spills into dynamic
    `MapDmaBuffer` page pinning—causing 3.5x–6x step-time slowdowns (where
    `tensorcore_utilization` drops sharply while `duty_cycle` stays at 99–100%)
    even when ~90% of the pool sits idle in larger freelists. Setting
    `--megascale_grpc_premap_memory_bytes` to
    `> checkpoint_size + gradient_size` or **`2x` the per-host checkpoint size**
    (e.g., `128 GiB` / `137438953472` bytes) resolves the shortage.

## Diagnosis Workflow

1.  **Check ML Diagnostics `MonitoredEvent` Reports & AutoCaptured XProf
    Sessions**: Run [[query-mldiagnostics-monitored-events]] via
    [[ml-diagnostics-cli]] to see if any of the 11 `PERFORMANCE_DEGRADATION`
    analyzers flagged specific nodes, inspect `not_detected_analyzers` to rule
    out healthy subsystems, and check `profiler_sessions` for AutoCaptured
    `.xplane.pb` XProf traces.

2.  **Locate the Window**: Determine when the slowdown started and whether it is
    associated with a specific restart attempt or checkpoint restore (e.g.,
    beginning immediately after restoring a checkpoint on restart).

3.  **Analyze Machine Delta**: Compare the list of active physical hostnames
    from a "good" run (fast step time) against the "bad" run (slow step time).
    The delta (machines present only in the bad run) contains the suspect
    degraded machine. Conversely, if an in-place pod restart on the exact same
    machines restores normal step time, rule out physical hardware faults and
    focus on runtime/allocator state.

4.  **Check for Host Skew**: Run [[libtpu-timing-outlier-analysis]] and
    [[analyze-libtpu-timing]] to inspect the distribution of step durations and
    host dispatch gaps across all workers.

5.  **Review Evaluations & Checkpoint Logs**: Verify if the slow steps correlate
    with checkpoint writes or evaluation intervals. Refer to
    [[gotchas-distributed-training]] for evaluation gotchas.

6.  **Check `BlockAllocator` Logs & Inspect XProf Traces**: Query Worker 0-0
    logs via [[query-workload-logs]] for `Allocator failed to allocate`
    (`Free: 0`, `Free :: 2097152: 0`) and capture an XProf trace using
    `jax.profiler.trace` to check for steady-state `MapDmaBuffer` calls and
    "Communication Transport" memory copies. Tune
    `--megascale_grpc_premap_memory_bytes` to
    `> checkpoint_size + gradient_size` (**`2x` checkpoint size** safe default,
    e.g. `128 GiB`) following [[megascale-performance-tuning]].

## Connections

-   **Workflows**:
    -   [[monitoring-progress]]
    -   [[libtpu-timing-outlier-analysis]]
-   **Actions**:
    -   [[query-mldiagnostics-monitored-events]]
    -   [[query-workload-logs]]
    -   [[analyze-libtpu-timing]]
-   **Playbooks**:
    -   [[trace-program-execution-times]]
    -   [[gotchas-distributed-training]]
    -   [[megascale-performance-tuning]]
-   **Symptoms**:
    -   [[gcs-429-503-data-loading]]
-   **Concepts**:
    -   [[workload-monitoring]]
    -   [[megascale]]
    -   [[goodput]]
    -   [[ici-errors]]
-   **Tools**:
    -   [[ml-diagnostics-cli]]
    -   [[orbax]]
    -   [[xprof]]
-   **Entities**:
    -   [[tensorcore]]

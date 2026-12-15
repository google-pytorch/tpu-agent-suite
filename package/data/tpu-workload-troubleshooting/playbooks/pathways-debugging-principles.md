---
title: Pathways Debugging Principles
description: Triage order, 5-container playbooks, multi-kind workload identification (JobSet, LeaderWorkerSet, Job, bare pods), preflight & crash sweeps, and 15 special failure scenarios for Pathways on Cloud GKE workloads.
type: playbook
internal_only: false
tags:
- tpu
- pathways
- training
- inference
- gke
- triage
created: 2026-06-11
updated: 2026-11-23
---


## Overview

Triage order, container playbooks, and failure scenarios for Pathways on GKE
(`JobSet`, `LeaderWorkerSet`, `PathwaysJob`, plain `Job`, `xpk`, and Cluster
Director) workloads. Always bound queries to
`[issue_time - 30m, issue_time + 30m]` (`--duration=1h`), report the **root
cause** (the component that logged the earliest stall or error) separately from
any **workaround** (config or flag changes that bypass the code path), and
record `Build label`s (logged by the Pathways server/`pathways-rm`,
`pathways-worker`, and `pathways-proxy` containers at startup) alongside client
`jax`, `jaxlib`, and `pathwaysutils` versions.

## Step 1: Multi-Kind Workload Identification & Quick Triage (`preflight` -> `errors`)

1.  **Identify Workload Kind & Owner Labels:** Pathways pods are scoped by the
    Kubernetes object that created them (note that Cloud Logging stores pod
    label keys with `.` replaced by `_`):

    -   **`JobSet`** (`--jobset_name=<name>` / `--workload=jobset:<name>`):
        `labels."k8s-pod/jobset_sigs_k8s_io/jobset-name"="<name>"` (controller
        logs in `jobset-system`).
    -   **`LeaderWorkerSet`** (`--lws_name=<name>` / `--workload=lws:<name>`,
        e.g., multihost inference):
        `labels."k8s-pod/leaderworkerset_sigs_k8s_io/name"="<name>"` (controller
        logs in `lws-system`; worker queries inspect all workers rather than
        filtering `job-completion-index="0"`).
    -   **Plain `Job`** (`--job_name=<name>` / `--workload=job:<name>`):
        `labels."k8s-pod/batch_kubernetes_io/job-name"="<name>"`.
    -   **Bare Pods / Custom Controllers** (`--pod_prefix=<prefix>` /
        `--workload=pod:<prefix>`): `resource.labels.pod_name:"<prefix>"`.
    -   **Split Deployments:** Repeat `--workload=<kind>:<name>` when the JAX
        client or proxy runs in a separate `Job` alongside a `JobSet` (e.g.,
        `--workload=jobset:<pw-jobset> --workload=job:<client-job>`).
    -   **Host-Sharing & Custom Sidecar Discovery (`neighbors`):** Run
        `neighbors` ([[debug-workload-script]]) to list every
        `namespace/pod/container` on the workload's nodes (`*` marks
        non-workload pods sharing the host/ports) and discover custom sidecar
        container names.

2.  **Preflight & Ascending Crash Sweep (`preflight` -> `errors`):**

    -   Run `preflight` ([[validate-workload]] / Manage Access Approval) first
        to verify `roles/logging.viewer` access, >30-day retention, and whether
        container logs or only pod events exist.
    -   Run an ascending (`--order=asc`) crash sweep (`--action=errors` /
        [[query-crash-signatures]]) across all workload containers for
        `SIGSEGV`, `SIGABRT`, `SIGBUS`, `SIGILL`, `SIGFPE`, `Check failed`,
        `RET_CHECK failure`, `Raising signal`, `Fatal Python error`,
        `Traceback (most recent call last)`, `terminate called`, `OOMKilled`,
        `Killed process`, `Memory cgroup out of memory`,
        `Check failure stack trace`, `Unknown command line flag`,
        `Address already in use`, `incarnation ID mismatch`, `PermissionDenied`,
        and `403 Forbidden`.
    -   When a cascade floods the logs, use `--first_per_pod=N` (keeping the
        first `N` matching entries plus the **last** matching entry per
        `pod_name/container_name`), but never conclude "no crash" from
        `--first_per_pod` alone.

## Step 2: 5-Container Causal Triage Playbook

> [!NOTE] Container names such as `colocated-python-sidecar` and `user-workload`
> / `main` / `jax-tpu` are used in this document as placeholders for those
> container roles. Users can customize the sidecar or main container names in
> their JobSet/pod YAML (use `neighbors` to discover custom container names and
> pass `--sidecar_container=<name>` when customized).

Read logs container by container in this order and chase the earliest error:

1.  **A. User Workload (`user-workload`, `main`, `jax-tpu` on
    `pathways-head`):** Find step progression and iteration heartbeats (e.g.,
    step numbers, iteration time, loss, goodput) by adapting to whatever logging
    pattern the customer framework uses (e.g., `"completed step"` or
    `"Final goodput"` in MaxText; custom framework step/loss strings passed via
    `--extra_terms`), rather than relying on an internal-only framework label.
    Then locate the first exception: `jax.errors.JaxRuntimeError` (`DATA_LOSS`),
    Orbax `Dict key mismatch` / `Error opening "zarr" driver`, Colocated Python
    `pathwaysutils.PyException` ([[pathways-sidecar]]), `step-timebomb` /
    `step-stack-status` watchdog timeouts (`Fatal Python error: Aborted` when
    4x1k `recover()` spends >900s in `jax.device_put` or
    `elastic.wait_for_slices`; see [[step-timebomb-watchdog]]), or post-recovery
    stalls after `elastic_utils.py:108] Checking latest checkpoint:`. If RM and
    workers look healthy, scan at `--min_severity=DEFAULT` (`INFO`). Note that
    `SLICE_FAILURE_CHIP_DRIVER_ERROR` is downstream, not a root cause.

2.  **B. IFRT Proxy Server (`pathways-proxy`):** Ready signature:
    `IFRT proxy server started with status OK`. If `pathways-proxy` repeats
    `Connection refused` to `:29001` or `not yet heard from ... :29001` while
    the JAX client stalls at `Sending InitRequest and waiting for response`,
    `pathways-rm` is down or crash-looping (check `pathways-rm` for repeated
    `Build label`s). Skip downstream
    `IFRT proxy server was terminated: UNAVAILABLE: Socket closed`
    ([[ifrt-proxy-terminated]]), but inspect `pathways-proxy` directly for XLA
    compile errors, protocol mismatches, `Still waiting to acquire semaphore` /
    `GOAWAY` transfer stalls, or post-recovery `UpdateAffectedComponent:
    jit_train_step.<id> load_slices: 1 reincarnate_slices: 2` /
    `Device set detected idle`. Because XLA compilation runs inside
    `pathways-proxy`, pass XLA compiler flags (`--xla_dump_to`) to
    `pathways-proxy` (`--pathways-proxy-args`), **not** `LIBTPU_INIT_ARGS` on
    the user container. For detailed IFRT RPC tracing, set
    `TF_CPP_VMODULE=grpc_host_buffer=3,rpc_helper=3,host_buffer=3,ifrt_backend=3,grpc_service_impl=3`
    on the JAX client and `--vmodule=...` on `proxy_server`. Note that compiler
    dump flags (`--xla_dump_to` via `--pathways-proxy-args`) and verbose IFRT
    RPC tracing flags (`TF_CPP_VMODULE=...` on the client and `--vmodule=...` on
    `proxy_server`) **cannot retroactively surface logs or dumps for an already
    completed or failed run; when the agent concludes that extra logs or XLA
    dumps are required to pinpoint the root cause, the agent should recommend
    that the customer re-run the workload with these debug flags set in the
    launch configuration**.

3.  **C. Resource Manager (`pathways-rm`):** Ready signatures:
    `Pathways Server serving on [::]:29001` and
    `*** <N>/<M> Pathways Slices Now Ready ***`. Check slice ready/unready
    transitions, `reason: "Job cancelled due to ..."`
    ([[job-cancelled-unknown]]), `expected topology` vs
    `Newly added slice topology` ([[pathways-expected-topology-mismatch]]), and
    whether `Build label` appears multiple times (indicating RM container
    restarts).

4.  **D. Pathways Workers (`pathways-worker`):** Ready signature:
    `Pathways Server serving on [::]:29001`. Filter to leader workers
    (`labels."k8s-pod/batch_kubernetes_io/job-completion-index"="0"` on
    `JobSet`/`Job`; all workers on `LeaderWorkerSet`) to isolate the *first*
    failing worker (`RESOURCE_EXHAUSTED` HBM OOM, `SIGILL (si_code=0)` in
    [[sigill-worker-kill]], `Megascale detects a hang` / `HANG_DETECTED` in
    [[megascale-hang]], `Recv completion error`, or replacement slice reload
    stalls
    `Component is not loaded yet; deferring unload until load completes`). Watch
    for **multiline proto log splitting** (continuation lines misclassified as
    `ERROR`) and note that sanitized images omit Python stack traces.

5.  **E. Colocated Python Sidecar (`colocated-python-sidecar` or
    `--sidecar_container`):** Runs in TPU worker pods alongside
    `pathways-worker` (typically an `initContainer` with `restartPolicy: Always`
    setting `GRPC_SERVER_ADDRESS` port `50051` and
    `CLOUD_PATHWAYS_SIDECAR_SHM_DIRECTORY`, logging
    `Registering remote Python CPU backend` or
    `Installed shared memory allocator for remote Python`). Check for quiet
    sidecar deaths or `RemoteIterator` / checkpointing stalls
    ([[pathways-sidecar]]). When `step-stack-status` blocks in
    `multihost_dataloading.py` (`_deserialize_specs` / `gcs_glob_pattern`) or
    `checkpointing.py` (`_result_fn`), cancelling in-flight CPU execution
    (`mega_scale_Lazy.cc: ... NOT_FOUND`) triggers the 3-minute
    `WatchDog Timebomb for MegaScale cancellation`, firing secondary `SIGABRT`
    (`si_code=-6`) on workers (software watchdog victims, **not** hardware
    faults; verify with [[query-vm-termination-events]] and
    [[query-node-health-events]]).

## Step 3: 15 Special Scenarios Decision Matrix & Mitigations

| \#    | Signature / Symptom   | Root Cause & Remediation                   |
| :---- | :-------------------- | :----------------------------------------- |
| **1** | `JaxRuntimeError` (`DATA_LOSS`) during scale transitions; recovery fails | Rebuild timeline (`--action=elastic`: `Slices Now Ready`, `placed -> unplaced`, `Unassigning`, `Elastic attempt`, `New slices found`, `in-memory snapshot`, `Falling back to persistent checkpoint`, `Restoring`, `Resuming`) and check the 6-point checklist in [[elastic-vs-permanent-failure]]. |
| **2** | Exit `137` or restart without `OOMKilled`; `Memory cgroup out of memory`, `oom-kill`, `OOMKilling` | **Host (CPU) RAM OOM** on head pod or TPU worker/sidecar (not TPU HBM `RESOURCE_EXHAUSTED`). Run `--action=node-ooms` / [[query-node-health-events]] and check GCE `serial_port_1_output` ([[tpu-coordinator-oom]]). |
| **3** | `Unable to initialize backend 'proxy': Backend 'proxy' is not in the list of known backends: ['cpu', 'tpu', 'cuda']` | Proxy backend not registered. Call `pathwaysutils.initialize()` at the start of the Python program ([[proxy-connection-failed]]). |
| **4** | `SIGTERM received by PID 1`; containers stop without clear error | GKE preemption/maintenance, controller exit triggering JobSet teardown, or head container OOM. Check `--action=interruptions`, `--action=pod-events`, and `--action=node-ooms`. Size head containers to at least: **JAX Client `100 GiB` / `16 CPU`**, **Pathways Proxy `100 GiB` / `16 CPU`**, **RM `32 GiB` / `16 CPU`** ([[false-preemption-sigterm]], [[tpu-coordinator-oom]]). |
| **5** | `FAILED_PRECONDITION: The newly added instance does not match with the expected instances` | Expected vs provisioned TPU slice topology mismatch. Compare `expected topology` vs `Newly added slice topology` protos in `pathways-rm` logs ([[pathways-expected-topology-mismatch]]). |
| **6** | `Connection to IFRT proxy server was terminated: FAILED_PRECONDITION: GrpcClientSession: writes no longer allowed` | First check `pathways-proxy` startup logs for Prometheus port `9090` `hostNetwork` collision (`CivetServer::CivetServer()`) or `--sidecar_name=external` missing sidecar (`Sidecar initialization failed`); otherwise trace earliest RM/worker crash ([[ifrt-proxy-terminated]]). |
| **7** | `XlaRuntimeError: ABORTED: Permanent error, with a last message "" of The metadata for object was edited during the operation. Please try again` | Concurrent GCS read/write race on persistent compilation cache objects. Mount the GCS cache bucket via **GCSFuse** as a local directory so GCS preconditions translate to atomic filesystem writes ([[pathways]]). |
| **8** | `XlaRuntimeError: DEADLINE_EXCEEDED: lost connection to peer` or `DATA_LOSS: Pipe from scheduler to aggregator` | Peer TPU worker exited (hardware fault or fatal OOM/signal). Extract the culprit GKE node via [[extract-culprit-hosts]] and inspect its logs ([[data-loss-pipe-closed]]). |
| **9** | `Status 11 from handshaker service: Input frame length is out of range` | ALTS auth mismatch when JAX client runs outside GCP VMs. Run client on GCP (e.g. same GKE pod as proxy) or set `IFRT_PROXY_USE_INSECURE_GRPC_CREDENTIALS="true"` on both JAX client and `pathways-proxy` on trusted networks ([[proxy-connection-failed]]). |
| **10** | `INVALID_ARGUMENT: ... Lifecycle matches_prefix cannot specify more than 50 prefixes per config` | `--gcs_scratch_location` bucket hit GCS's 50 lifecycle rule limit. Delete unused lifecycle rules and share a common scratch prefix across workloads ([[pathways]]). |
| **11** | `IFRT Proxy client and server failed to agree on the protocol version` or `ValueError: Failed to deserialize the Mosaic module: INTERNAL: Unsupported version: expected <= 7 but got 8` | Client `jax`/`jaxlib`/`pathwaysutils` version (`pip show jax jaxlib pathwaysutils`) mismatches Pathways server/proxy `jax-0.x.y` image tags and startup `Build label`s. Align versions ([[proxy-connection-failed]], [[pallas-mosaic-kernel-debugging]]). |
| **12** | Pods stuck in `ImagePullBackOff` or `ErrImagePull` (empty container logs) | Read pull error in `--action=pod-events`/`kubectl describe pod`; for `manifest unknown`/`not found`, list available tags via `gcloud artifacts docker tags list <repo>/<image>` and pick a tag matching the JAX version, or fix node SA IAM ([[pod-analyzer-playbook]]). |
| **13** | `Address already in use`, `Init:Error`, or `FailedScheduling ... didn't have free ports` | Port collision under `hostNetwork: true` (RM, proxy, worker, Megascale, or debug metrics exporter ports shared across the node). Run `--action=neighbors` to identify co-located pods sharing the node ([[debugging-submission-failures]]). |
| **14** | Silent hang: no error logged anywhere, but job stops progressing | Run `--order=desc --first_per_pod=1 --min_severity=DEFAULT` across all 5 containers (`user-workload`, `proxy`, `pathways-rm`, `workers`, `colocated-python-sidecar`) to find which component stopped first; then check `--action=pod-events` (Pending/restarted pods) and `--action=workers` (`Megascale hang detected`/`HANG_DETECTED`, which may fail to propagate to RM/head on affected images, [[megascale-hang]]). |
| **15** | Proxy logs `Still waiting to acquire semaphore for destination ... to send Chunk`, workers log `Recv completion error`, gRPC `GOAWAY` (`ping_timeout`/`settings_timeout`) | Host-to-device transfer stall from `pathways-proxy` to workers (Pathways runtime issue during checkpoint restore or large H2D transfer, not Orbax/GCS). Compare image tags / `Build label`s against last passing run for regressions; workaround by calling `pathwaysutils.initialize()` before creating Orbax `CheckpointManager` so `CloudPathwaysArrayHandler` reads GCS directly on workers ([[ifrt-proxy-terminated]], [[orbax]]). |

*Additional Configuration Signatures:*

*   **Benign Warning (`GetTopologyForDevices`)**: `UNIMPLEMENTED:
    GetTopologyForDevices is not supported for the IFRT proxy client` is a
    benign startup warning.
*   **Missing GCS Scratch Bucket or Bucket Permissions
    (`The specified bucket does not exist`)**: `INVALID_ARGUMENT: Permanent
    error, with a last message of The specified bucket does not exist.; Error
    while initializing persistent cache storage gcs` on `pathways-rm` or
    `pathways-worker` occurs when the bucket passed to `--gcs_scratch_location`
    / `--pathways_gcs_location` does not exist or the workload service account
    lacks the required persistent cache GCS permissions (`storage.buckets.get`
    and `storage.buckets.update` to check bucket existence and attach the cache
    TTL lifecycle policy, plus `storage.objects.list`, `storage.objects.create`,
    and `storage.objects.get`—note that `roles/storage.objectUser` alone does
    not grant `storage.buckets.get` or `storage.buckets.update`).
*   **Client `LocalProxy` `unbound_message` Import Error**: `TypeError:
    LocalProxy.__init__() got an unexpected keyword argument 'unbound_message'`
    after importing `pathwaysutils` is caused by an outdated `Flask` /
    `Werkzeug` pair in the client container
    (`pip install --upgrade "flask>=2.2,<4.0" "Werkzeug>=2.2,<4.0"`).
*   **JobSet Name Length Exceeds 22 Characters**: JobSet names >22 chars fail
    DNS label validation ([[forever-suspended-jobset]]).
*   **Missing Cloud Logging IAM Role**:
    `Permission 'logging.logEntries.create' denied` requires
    `roles/logging.logWriter` on the node service account.

## Multi-Slice Slowdowns: Megascale XLA (MXLA) Cloud Monitoring Metrics

When a multi-slice Pathways workload runs slower than expected without crashing,
query the Megascale XLA (MXLA) metrics in Cloud Monitoring (`k8s_container`) to
bisect DCN network congestion, straggling slices, and host input bottlenecks:

*   **`kubernetes.io/container/multislice/network/dcn_transfer_latencies`**:
    Measures DCN transfer latency across slices. A spike in the 95th+ percentile
    across slices indicates an inter-slice DCN network bottleneck rather than a
    TPU compute issue.
*   **`kubernetes.io/container/multislice/network/collective_end_to_end_latencies`**:
    Measures end-to-end MXLA collective operation latency across slices. If
    `collective_end_to_end_latencies` is elevated while `dcn_transfer_latencies`
    remains normal, a straggling host or stalled slice is delaying entry into
    the collective barrier (check leader workers `completion-index="0"` for
    `"The host that have no TPU program running:"`).
*   **`kubernetes.io/container/multislice/accelerator/host_to_device_transfer_latencies`
    &
    `kubernetes.io/container/multislice/accelerator/device_to_host_transfer_latencies`**:
    Elevated H2D latency points to host CPU or GCS input pipeline bottlenecks;
    elevated D2H latency points to host offloading or checkpointing stalls.

## Multihost Serving & Inference (`LeaderWorkerSet` + JetStream)

Pathways serving workloads deployed via `LeaderWorkerSet`
(`leaderworkerset.x-k8s.io/v1`) co-locate `pathways-proxy` (port `38681`),
`pathways-rm` (port `38677`), `jax-tpu` (`enable_single_controller=true`), and
`jetstream-http` (port `8000`) on the leader pod (`<lws-name>-0`), while worker
pods (`<lws-name>-0-<idx>`) run the `worker` container (port `38679`; see
[[pathways]]). Follow the same four-stage container triage order above
(`jax-tpu` / `jetstream-http` -> `pathways-rm` -> `worker` -> `pathways-proxy`)
and match runtime/infrastructure signatures against the shared symptom catalog
([[proxy-connection-failed]], [[ifrt-proxy-terminated]], [[hbm-oom]],
[[worker-hardware-fatal-error]], [[megascale-hang]],
[[kubedns-resolution-failure]]). Discovery actions
([[lookup-workload-timestamps]], [[locate-disruption-windows]],
[[job-disruption-timeline]], [[resolve-workload-nodes]],
[[query-workload-logs]]) natively support `LeaderWorkerSet` pod labels
(`k8s-pod/leaderworkerset_sigs_k8s_io/name`), `<lws-name>-0` leader pods, and
LWS/Pod recreation and backoff events.

## Connections

-   **Actions**:
    -   [[extract-culprit-hosts]]
    -   [[job-disruption-timeline]]
    -   [[locate-disruption-windows]]
    -   [[lookup-workload-timestamps]]
    -   [[query-crash-signatures]]
    -   [[query-node-health-events]]
    -   [[query-vm-termination-events]]
    -   [[query-workload-logs]]
    -   [[resolve-workload-nodes]]
    -   [[validate-workload]]
-   **Workflows**:
    -   [[pathways-cluster-readiness]]
    -   [[pathways-debugging-playbook]]
-   **Playbooks**:
    -   [[debugging-submission-failures]]
    -   [[elastic-vs-permanent-failure]]
    -   [[pallas-mosaic-kernel-debugging]]
    -   [[pod-analyzer-playbook]]
-   **Symptoms**:
    -   [[data-loss-pipe-closed]]
    -   [[false-preemption-sigterm]]
    -   [[forever-suspended-jobset]]
    -   [[hbm-oom]]
    -   [[ifrt-proxy-terminated]]
    -   [[jax-upgrade-import-error]]
    -   [[job-cancelled-unknown]]
    -   [[kubedns-resolution-failure]]
    -   [[megascale-hang]]
    -   [[pathways-expected-topology-mismatch]]
    -   [[pathways-worker-host-oom]]
    -   [[proxy-connection-failed]]
    -   [[sigill-worker-kill]]
    -   [[step-timebomb-watchdog]]
    -   [[tpu-coordinator-oom]]
    -   [[worker-hardware-fatal-error]]
-   **Concepts**:
    -   [[jobset-yaml-structure]]
    -   [[pathways]]
    -   [[pathways-cluster-readiness-checks]]
    -   [[pathways-fault-tolerance]]
    -   [[pathways-sidecar]]
    -   [[superslicing-subslicing]]
-   **Tools**:
    -   [[debug-workload-script]]
    -   [[orbax]]

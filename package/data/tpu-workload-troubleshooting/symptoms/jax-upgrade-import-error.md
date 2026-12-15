---
title: JAX / Flax / Pathwaysutils Version Mismatch ImportError or TypeError
description: Startup ImportError or TypeError from mismatched JAX, Flax NNX, or pathwaysutils versions (for example hijax missing from jax.experimental or unexpected profiler_options kwarg in start_trace_patch).
type: symptom
internal_only: false
tags:
- tpu
- pathways
- training
- triage
created: 2026-11-11
updated: 2026-11-11
---


# JAX / Flax / Pathwaysutils Version Mismatch ImportError or TypeError

## Symptom signature

The workload crashes immediately on `pathways-head` (`EXIT_CODE=1`) during
Python imports or profiler startup with an `ImportError` or `TypeError` caused
by skewed versions across `jax`, `flax`, `maxtext`, and `pathwaysutils` (not an
infra or hardware fault):

-   **Flax NNX vs older JAX (`< 0.8.1`)**:

    ```text
    File ".../flax/nnx/variablelib.py", line ...
    ImportError: cannot import name 'hijax' from 'jax.experimental'
    ```

-   **MaxText (PR #3224+) vs older `pathwaysutils` (`< 0.1.4`)**:

    ```text
    TypeError: monkey_patch_jax.<locals>.start_trace_patch() got an unexpected keyword argument 'profiler_options'
    ```

## Root Cause & Triage

1.  **Check Installed Package Versions vs Container Images:** Run
    `pip show jax jaxlib flax pathwaysutils` (or inspect container startup/build
    logs) on `pathways-head` and compare against the `pathways-proxy` /
    `pathways-worker` image tags.
2.  **`ImportError: cannot import name 'hijax' from 'jax.experimental'`:** Newer
    `flax.nnx` requires `jax >= 0.8.1`. Running a newer Flax/MaxText tree
    against an older JAX image fails at import time.

3.  **`TypeError: ... start_trace_patch() got an unexpected keyword argument
    'profiler_options'`:** MaxText (PR #3224+) passes `profiler_options` to
    `jax.profiler.start_trace`, which `pathwaysutils < 0.1.4` monkey-patches
    without accepting that keyword argument.

## Mitigation

-   **`hijax` `ImportError`:** Upgrade the client and server containers to
    `jax >= 0.8.1` (or pin `flax` to a compatible release).

-   **`profiler_options` `TypeError`:** Upgrade `pathwaysutils >= 0.1.4` in the
    workload image (or pin MaxText prior to PR #3224).

-   Do **not** isolate or replace hardware nodes for these `EXIT_CODE=1` Python
    package skew crashes.

## Connections

-   **Symptoms**:
    -   [[workload-startup-crash]]
    -   [[proxy-connection-failed]]
-   **Concepts**:
    -   [[exit-codes]]
    -   [[workload-startup-failures]]
-   **Entities**:
    -   [[jax]]
    -   [[maxtext]]

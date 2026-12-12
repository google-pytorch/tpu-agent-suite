---
title: TPU Distributed Backends & Environment Hygiene
type: playbook
tags:
- onboarding
- distributed
- nccl
- tpu-dist
- uv
- environment-hygiene
created: 2026-08-28
updated: 2026-12-11
sources: 2
human_reviewed: false
aliases:
- tpu_dist_onboarding
- uv_dependency_hygiene
target_imports:
- nccl_dist
---
# TPU Distributed Backends & Environment Hygiene

This playbook addresses two critical onboarding blockers: switching distributed communication backends from `nccl` to `tpu_dist`, and preventing destructive dependency clobbering when using `uv` on existing model repositories.

---

## Applies when

- Training/eval loops hardcode `dist.init_process_group(backend='nccl')`.
- A `torchrun` tensor-parallel job fails in `set_device` ("Cannot set TPU device to index k"), or a Hugging Face `tp_plan` fails with "mixed torch.Tensor and DTensor": see the TP-in-code page (`index.py get torch-tpu-tp-in-code`).
- Model repositories contain `pyproject.toml` or `requirements.txt` with explicit `pytorch-cu128` dependencies.

---

## Steps & Transformation Recipes

### 1. Switching Distributed Backend from `nccl` to `tpu_dist`
TPU accelerators communicate across 2D/3D torus topologies using the Google Inter-Chip Interconnect (ICI). Replace `nccl` with `tpu_dist`:

```python
import torch.distributed as dist

# Replace: dist.init_process_group(backend='nccl')
dist.init_process_group(backend='tpu_dist')
```

### 2. Dependency Clobbering Prevention (`uv sync` Hazard)
> [!CAUTION]
> **NEVER execute `uv sync` or `uv run` on a TPU VM when the project's `pyproject.toml` specifies CUDA wheels (`pytorch-cu128`, `flash-attn`).** Doing so will destructively overwrite the system `torch_tpu` runtime with standard x86 CUDA binaries.

**The Safe Recipe:**
1. Provision the environment using centralized requirements (`requirements-tpu.txt`).
2. Inject only downstream non-CUDA packages manually, pinned against the TPU stack that is already installed. A bare `uv pip install` may still resolve a different `torch` from PyPI (a newer release, or a CUDA build) and break `torch_tpu`; a constraints file (`-c`) forbids that:
   ```bash
   uv pip list --format=freeze \
     | grep -iE '^(torch|torch[-_]tpu|jax|jaxlib|libtpu)==' > /tmp/tpu-constraints.txt
   test -s /tmp/tpu-constraints.txt \
     && uv pip install -c /tmp/tpu-constraints.txt transformers jaxtyping beartype datasets pyarrow einops
   ```
   Run it with the target virtual environment activated. The list comes from `uv pip list`, so it
   reads the environment `uv pip install` writes to; `python3 -m pip` may be missing from a
   `uv venv` or belong to another interpreter. (Without a virtual environment, `uv pip list` may
   read a system Python that `uv pip install` refuses to touch:
   [`discovery.rs`](https://github.com/astral-sh/uv/blob/635500036e1705961315e86447f0fab0a8ddb309/crates/uv-python/src/discovery.rs#L2638-L2647).) `--format=freeze`
   prints every package as `name==version`
   ([uv@6355000 `list.rs`](https://github.com/astral-sh/uv/blob/635500036e1705961315e86447f0fab0a8ddb309/crates/uv/src/commands/pip/list.rs#L281-L291)),
   while `uv pip freeze` prints `name @ file://...` for a wheel installed from a file, which the
   `grep` would miss
   ([`freeze.rs`](https://github.com/astral-sh/uv/blob/635500036e1705961315e86447f0fab0a8ddb309/crates/uv/src/commands/pip/freeze.rs#L98-L102)).
   If `test -s` stops the install, the file is empty: uv is looking at an environment without the
   TPU stack, so activate the right one and rerun rather than installing unconstrained.
   If the install fails because a package needs a different `torch`, pick a version of that package that supports the installed one; do not drop the constraint.

---

## See also

- Tensor parallelism in code on torch_tpu: DTensor, Hugging Face `tp_plan` and the `set_device` trap (`index.py get torch-tpu-tp-in-code`)
- ICI Interconnect & Topology (`index.py get concept-ici`)

## Sources

- uv 0.12.17 (635500036e17), how `uv pip list` finds the environment and prints `--format=freeze`:
  - https://github.com/astral-sh/uv/blob/635500036e1705961315e86447f0fab0a8ddb309/crates/uv/src/commands/pip/list.rs
  - https://github.com/astral-sh/uv/blob/635500036e1705961315e86447f0fab0a8ddb309/crates/uv/src/commands/pip/freeze.rs
  - https://github.com/astral-sh/uv/blob/635500036e1705961315e86447f0fab0a8ddb309/crates/uv-python/src/discovery.rs

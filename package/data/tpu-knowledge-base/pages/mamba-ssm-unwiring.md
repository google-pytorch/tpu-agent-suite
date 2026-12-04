---
title: Mamba State-Space Model (SSM) Unwiring
type: playbook
tags:
- onboarding
- mamba
- ssm
- selective-scan
- causal-conv1d
- cuda-unwiring
created: 2026-08-08
updated: 2026-11-18
sources: 1
human_reviewed: true
aliases:
- mamba_unwiring
- selective_scan_unwiring
target_imports:
- mamba_ssm
- causal_conv1d
- selective_scan_cuda
---
# Mamba State-Space Model (SSM) Unwiring

This playbook details how to unwire Mamba and State-Space Model (SSM) architectures by replacing custom CUDA C++ kernels (`selective_scan_cuda` and `causal_conv1d_cuda`) with pure PyTorch equivalents: a sequential selective scan and a causal depthwise convolution, which compile on Google Cloud TPUs via OpenXLA.

---

## Applies when

- Preflight check flags `mamba_ssm`, `selective_scan_cuda`, or `causal_conv1d_cuda`.
- Model instantiation crashes with `ImportError: cannot import name 'selective_scan_cuda' from 'mamba_ssm'`.

---

## Steps & Transformation Recipes

### Step 1: Pure PyTorch Selective Scan Implementation
The continuous-time state space model parameters $(\mathbf{\Delta}, \mathbf{A}, \mathbf{B}, \mathbf{C})$ are discretized into discrete recurrence matrices:
$$\mathbf{\bar{A}}_t = \exp(\mathbf{\Delta}_t \mathbf{A}), \quad \mathbf{\bar{B}}_t = \mathbf{\Delta}_t \mathbf{B}_t$$
$$x_t = \mathbf{\bar{A}}_t x_{t-1} + \mathbf{\bar{B}}_t u_t, \quad y_t = \mathbf{C}_t x_t + \mathbf{D} u_t$$

Replace `selective_scan_fn` with the port below of `mamba_ssm`'s own pure-PyTorch reference, `selective_scan_ref` in `mamba_ssm/ops/selective_scan_interface.py`. It keeps `selective_scan_fn`'s signature, including `return_last_state` (callers that carry the SSM state into generation pass it), takes `B`/`C` in each layout the kernel accepts -- `(D, N)` time-invariant, `(B, N, L)`, or grouped `(B, G, N, L)` -- and, like the reference, discretizes and accumulates the state in fp32 before casting the output back to `u.dtype`. The loop over `l` is a sequential scan: `torch.compile` unrolls it, so graph size and compile time grow with sequence length. Use it for parity and short sequences; for long ones, see the chunked scan in State-Carry Scan Kernels (`index.py get kernel-state-carry-scan`).
```python
import torch
import torch.nn.functional as F


def selective_scan_pure_pytorch(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    delta_bias: torch.Tensor | None = None,
    delta_softplus: bool = False,
    return_last_state: bool = False,
):
    if A.is_complex():
        raise NotImplementedError("complex A: port the complex branch of selective_scan_ref")
    dtype_in = u.dtype
    u, delta, B, C = u.float(), delta.float(), B.float(), C.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    dim = A.shape[0]
    # Grouped B/C (B, G, N, L): repeat each group over its share of channels.
    if B.dim() == 4:
        B = B.repeat_interleave(dim // B.shape[1], dim=1)
    if C.dim() == 4:
        C = C.repeat_interleave(dim // C.shape[1], dim=1)

    # Discretization
    deltaA = torch.exp(torch.einsum("bdl,dn->bdln", delta, A.float()))
    deltaB_u = torch.einsum(
        {2: "bdl,dn,bdl->bdln", 3: "bdl,bnl,bdl->bdln", 4: "bdl,bdnl,bdl->bdln"}[B.dim()],
        delta, B, u)
    y_eq = {2: "bdn,dn->bd", 3: "bdn,bn->bd", 4: "bdn,bdn->bd"}[C.dim()]

    # Sequential scan over time
    x = u.new_zeros((u.shape[0], dim, A.shape[1]))
    ys = []
    for i in range(u.shape[2]):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        c_i = C if C.dim() == 2 else C[..., i]
        ys.append(torch.einsum(y_eq, x, c_i))

    y = torch.stack(ys, dim=2)
    if D is not None:
        y = y + u * D.float()[:, None]
    if z is not None:
        y = y * F.silu(z.float())
    y = y.to(dtype_in)
    return (y, x) if return_last_state else y
```

### Step 2: Causal 1D Convolution Replacement
Replace `causal_conv1d_fn` and `causal_conv1d_update` with ports of the package's references (`causal_conv1d_ref`, `causal_conv1d_update_ref` in `causal_conv1d/causal_conv1d_interface.py`). Two details the kernel's callers depend on: `weight` is 2D `(dim, width)` and becomes the depthwise `(dim, 1, width)` that `F.conv1d` wants, and `activation` defaults to `None` and accepts `"silu"` or `"swish"`. The decode-time `causal_conv1d_update` shifts the new tokens into `conv_state` in place, as the kernel does:
```python
def causal_conv1d_pure_pytorch(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
    final_states_out: torch.Tensor | None = None,
    activation: str | None = None,
):
    if activation not in (None, "silu", "swish"):
        raise NotImplementedError("activation must be None, silu, or swish")
    if seq_idx is not None:
        raise NotImplementedError("seq_idx: port the seq_idx branch of causal_conv1d_ref")
    dtype_in = x.dtype
    x = x.to(weight.dtype)
    seqlen = x.shape[-1]
    dim, width = weight.shape
    if initial_states is None:
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=width - 1, groups=dim)
    else:
        x = torch.cat([initial_states, x], dim=-1)
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=0, groups=dim)
    out = out[..., :seqlen]
    if return_final_states:
        final_states = F.pad(x, (width - 1 - x.shape[-1], 0)).to(dtype_in)
        if final_states_out is not None:
            final_states_out.copy_(final_states)
        else:
            final_states_out = final_states
    out = (out if activation is None else F.silu(out)).to(dtype_in)
    return (out, final_states_out) if return_final_states else out


def causal_conv1d_update_pure_pytorch(
    x, conv_state, weight, bias=None, activation=None, cache_seqlens=None,
    conv_state_indices=None,
):
    if activation not in (None, "silu", "swish"):
        raise NotImplementedError("activation must be None, silu, or swish")
    if cache_seqlens is not None or conv_state_indices is not None:
        raise NotImplementedError("circular-buffer / indexed conv_state")
    dtype_in = x.dtype
    unsqueeze = x.dim() == 2  # (batch, dim) -> (batch, dim, 1)
    if unsqueeze:
        x = x.unsqueeze(-1)
    seqlen = x.shape[-1]
    dim, width = weight.shape
    state_len = conv_state.shape[-1]
    x_new = torch.cat([conv_state, x], dim=-1).to(weight.dtype)
    conv_state.copy_(x_new[:, :, -state_len:])
    out = F.conv1d(x_new, weight.unsqueeze(1), bias, padding=0, groups=dim)[:, :, -seqlen:]
    if unsqueeze:
        out = out.squeeze(-1)
    return (out if activation is None else F.silu(out)).to(dtype_in)


def selective_state_update_pure_pytorch(
    state, x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False,
):
    """One decode step of the scan; updates `state` in place.
    Shapes follow mamba_ssm's selective_state_update_ref: state (batch, dim, dstate)
    or (batch, nheads, dim, dstate); B and C (batch, dstate) or (batch, ngroups, dstate)."""
    has_heads = state.dim() > 3
    st = state if has_heads else state.unsqueeze(1)
    x = x if x.dim() == 3 else x.unsqueeze(1)
    dt = dt if dt.dim() == 3 else dt.unsqueeze(1)
    A = A if A.dim() == 3 else A.unsqueeze(0)
    B = B if B.dim() == 3 else B.unsqueeze(1)
    C = C if C.dim() == 3 else C.unsqueeze(1)
    if D is not None and D.dim() == 1:
        D = D.unsqueeze(0)
    if z is not None and z.dim() == 2:
        z = z.unsqueeze(1)
    if dt_bias is not None:
        dt = dt + (dt_bias if dt_bias.dim() == 2 else dt_bias.unsqueeze(0))
    if dt_softplus:
        dt = F.softplus(dt)
    nheads = st.shape[1]
    B = B.repeat_interleave(nheads // B.shape[1], dim=1)  # (batch, nheads, dstate)
    C = C.repeat_interleave(nheads // C.shape[1], dim=1)
    dA = torch.exp(dt[..., None] * A)                      # (batch, nheads, dim, dstate)
    dB = dt[..., None] * B[:, :, None, :]
    st.copy_(st * dA + dB * x[..., None])
    out = torch.einsum("bhdn,bhn->bhd", st.to(C.dtype), C)
    if D is not None:
        out = out + (x * D).to(out.dtype)
    out = (out if z is None else out * F.silu(z)).to(x.dtype)
    return out if has_heads else out.squeeze(1)
```

### Step 3: Module Injection
Register mock `mamba_ssm` and `causal_conv1d` modules into `sys.modules`. Link each submodule as an attribute of its parent as well: `sys.modules` serves `from mamba_ssm.ops.selective_scan_interface import ...`, but `import mamba_ssm` followed by `mamba_ssm.ops...` reads attributes. `selective_state_update` (the decode step, from `mamba_ssm.ops.triton.selective_state_update`) is ported above from `mamba_ssm`'s `selective_state_update_ref`. Code that also imports `mamba_inner_fn` (the fused projection + conv + scan path) needs it ported too, from `mamba_ssm`'s pure-PyTorch `mamba_inner_ref`.
```python
import sys
import types

mamba_mod = types.ModuleType("mamba_ssm")
ops_mod = types.ModuleType("mamba_ssm.ops")
scan_mod = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
triton_mod = types.ModuleType("mamba_ssm.ops.triton")
ssu_mod = types.ModuleType("mamba_ssm.ops.triton.selective_state_update")
conv_mod = types.ModuleType("causal_conv1d")

scan_mod.selective_scan_fn = selective_scan_pure_pytorch
conv_mod.causal_conv1d_fn = causal_conv1d_pure_pytorch
conv_mod.causal_conv1d_update = causal_conv1d_update_pure_pytorch
mamba_mod.ops = ops_mod
ops_mod.selective_scan_interface = scan_mod
ssu_mod.selective_state_update = selective_state_update_pure_pytorch
ops_mod.triton = triton_mod
triton_mod.selective_state_update = ssu_mod

sys.modules["mamba_ssm"] = mamba_mod
sys.modules["mamba_ssm.ops"] = ops_mod
sys.modules["mamba_ssm.ops.selective_scan_interface"] = scan_mod
sys.modules["mamba_ssm.ops.triton"] = triton_mod
sys.modules["mamba_ssm.ops.triton.selective_state_update"] = ssu_mod
sys.modules["causal_conv1d"] = conv_mod
```

---

## Verification

- **Recurrence Validation:** Verify outputs against FP32 CPU reference implementation with $\text{MSE} < 10^{-5}$.
- **Compilation Bounds:** Wrap inference calls with `torch.compile(dynamic=False)`. Dynamo unrolls the scan's Python loop into one step per token, so expect compile time and graph size to grow with sequence length; keep sequence lengths fixed so the unrolled graph compiles once.

---

## See also

- Static Shapes & Tracing (`index.py get playbook-static-shapes-and-tracing`)
- Roofline Analysis (`index.py get concept-roofline-analysis`)
- HBM Memory Bandwidth (`index.py get concept-hbm`)

---

## Sources

- 30-model onboarding runs (report not published) — Verified on Mamba-130M, Mamba-370M, and Mamba-790M on TPU v5e / v6e.
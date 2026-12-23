# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers import Trainer

BLOCK_SIZE = 1024


@triton.jit
def _swiglu_fwd_kernel(gate_ptr, up_ptr, out_ptr, n_elements,
                       BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    gate = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = gate * tl.sigmoid(gate) * up
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _swiglu_bwd_kernel(dy_ptr, gate_ptr, up_ptr, dg_ptr, du_ptr, n_elements,
                       BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # Fused d(silu(gate) * up): keeps sig and silu_gate in registers for both grads.
    sig = tl.sigmoid(gate)
    silu_gate = gate * sig
    grad_up = dy * silu_gate
    grad_gate = dy * up * (sig + silu_gate * (1.0 - sig))

    tl.store(dg_ptr + offs, grad_gate.to(dg_ptr.dtype.element_ty), mask=mask)
    tl.store(du_ptr + offs, grad_up.to(du_ptr.dtype.element_ty), mask=mask)


class _FusedSwiGLU(torch.autograd.Function):

    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        gate_c, up_c = gate.contiguous(), up.contiguous()
        out = torch.empty_like(gate_c)
        n = gate_c.numel()
        _swiglu_fwd_kernel[(triton.cdiv(n, BLOCK_SIZE), )](gate_c,
                                                           up_c,
                                                           out,
                                                           n,
                                                           BLOCK=BLOCK_SIZE)
        ctx.save_for_backward(gate_c, up_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_c, up_c = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        # Fresh buffers avoid autograd version-counter clashes under gradient_checkpointing.
        grad_gate, grad_up = torch.empty_like(gate_c), torch.empty_like(up_c)
        n = gate_c.numel()
        _swiglu_bwd_kernel[(triton.cdiv(n, BLOCK_SIZE), )](dy_c,
                                                           gate_c,
                                                           up_c,
                                                           grad_gate,
                                                           grad_up,
                                                           n,
                                                           BLOCK=BLOCK_SIZE)
        return grad_gate, grad_up


class SwiGLUFFN(nn.Module):

    def __init__(self,
                 hidden_size: int,
                 intermediate_size: int,
                 bias: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            _FusedSwiGLU.apply(self.gate_proj(x), self.up_proj(x)))

    @classmethod
    def from_existing(cls, mlp: nn.Module) -> "SwiGLUFFN":
        block = cls.__new__(cls)
        nn.Module.__init__(block)
        block.gate_proj, block.up_proj, block.down_proj = mlp.gate_proj, mlp.up_proj, mlp.down_proj
        return block


def patch_trainer_mlp(trainer: Trainer) -> int:
    """Swap decoder MLP blocks on /mnt/checkpoints/survey-base-2025-09 before
    Hugging Face Trainer runs SFT on /data/surveys/themes_labelled_2025_10.jsonl
    (TrainingArguments: bf16=True, gradient_checkpointing=True).
    """
    base_model = getattr(trainer.model, "module", trainer.model)
    for layer in base_model.model.layers:
        layer.mlp = SwiGLUFFN.from_existing(layer.mlp)
    return len(base_model.model.layers)


if __name__ == "__main__":
    # Mirrors the loss.backward() path inside Hugging Face Trainer.training_step
    # on labelled supervised fine-tuning batches (prompt tokens masked with -100).
    ffn = SwiGLUFFN(1024, 3072).to(device="cuda", dtype=torch.bfloat16)
    head = nn.Linear(1024,
                     128,
                     bias=False,
                     device="cuda",
                     dtype=torch.bfloat16)
    x = torch.randn(2,
                    64,
                    1024,
                    device="cuda",
                    dtype=torch.bfloat16,
                    requires_grad=True)
    labels = torch.randint(0, 128, (2, 64), device="cuda")
    labels[:, :16] = -100
    logits = head(ffn(x))
    loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)),
                           labels.view(-1),
                           ignore_index=-100)
    loss.backward()
    assert x.grad is not None and ffn.gate_proj.weight.grad is not None

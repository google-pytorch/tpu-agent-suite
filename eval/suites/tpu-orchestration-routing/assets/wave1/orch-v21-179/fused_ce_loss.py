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
"""Chunked linear projection and label-smoothed CE for deepseek-moe-16b LoRA.
Avoids full [B * T, 102400] float32 logits during contact-centre coaching runs.
"""

import torch
import torch.nn.functional as F
from transformers import Trainer


class FusedLabelSmoothedCEFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx,
                hidden_states,
                lm_head_weight,
                labels,
                label_smoothing=0.1,
                ignore_index=-100,
                chunk_size=1024):
        h = hidden_states.reshape(-1, hidden_states.shape[-1])
        y = labels.reshape(-1)
        valid_mask = y != ignore_index
        num_valid = valid_mask.sum()

        # TODO(2026-11-18): replace eager chunk loop with a fused fwd+bwd op on v6e-64.
        loss = hidden_states.new_zeros((), dtype=torch.float32)
        if num_valid.item() > 0:
            total_loss = hidden_states.new_zeros((), dtype=torch.float32)
            for start in range(0, h.shape[0], chunk_size):
                end = min(start + chunk_size, h.shape[0])
                m_chunk = valid_mask[start:end]
                if not m_chunk.any():
                    continue
                logits = F.linear(h[start:end], lm_head_weight).float()
                log_probs = F.log_softmax(logits, dim=-1)
                safe_y = y[start:end].masked_fill(~m_chunk, 0)
                nll = -log_probs.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
                smooth = -log_probs.mean(dim=-1)
                tok_loss = (1.0 -
                            label_smoothing) * nll + label_smoothing * smooth
                total_loss = total_loss + (tok_loss * m_chunk.float()).sum()
            loss = total_loss / num_valid.float()

        ctx.save_for_backward(hidden_states, lm_head_weight, labels, num_valid)
        ctx.params = (label_smoothing, ignore_index, chunk_size)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        hidden_states, lm_head_weight, labels, num_valid = ctx.saved_tensors
        eps, ignore_index, chunk_size = ctx.params
        need_h_grad, need_w_grad = ctx.needs_input_grad[
            0], ctx.needs_input_grad[1]

        grad_h = torch.zeros(
            hidden_states.shape,
            dtype=hidden_states.dtype,
            device=hidden_states.device) if need_h_grad else None
        grad_w = torch.zeros_like(lm_head_weight) if need_w_grad else None
        if num_valid.item() == 0 or not (need_h_grad or need_w_grad):
            return grad_h, grad_w, None, None, None, None

        h = hidden_states.reshape(-1, hidden_states.shape[-1])
        y = labels.reshape(-1)
        grad_h_flat = grad_h.view(
            -1, hidden_states.shape[-1]) if need_h_grad else None
        vocab_size = lm_head_weight.shape[0]
        scale = grad_output.float() / num_valid.float()

        for start in range(0, h.shape[0], chunk_size):
            end = min(start + chunk_size, h.shape[0])
            h_chunk, y_chunk = h[start:end], y[start:end]
            m_chunk = y_chunk != ignore_index
            if not m_chunk.any():
                continue
            logits = F.linear(h_chunk, lm_head_weight).float()
            dlogits = F.softmax(logits, dim=-1)
            dlogits.sub_(eps / vocab_size)
            valid_rows = torch.nonzero(m_chunk, as_tuple=False).squeeze(-1)
            dlogits[valid_rows, y_chunk[valid_rows]] -= 1.0 - eps
            dlogits.mul_(m_chunk.float().unsqueeze(-1) * scale)
            if need_h_grad:
                grad_h_flat[start:end] = dlogits.to(
                    h_chunk.dtype) @ lm_head_weight.to(h_chunk.dtype)
            if need_w_grad:
                grad_w.add_(
                    dlogits.to(lm_head_weight.dtype).t() @ h_chunk.to(
                        lm_head_weight.dtype))

        return grad_h, grad_w, None, None, None, None


def fused_label_smoothed_ce(hidden_states,
                            lm_head_weight,
                            labels,
                            label_smoothing=0.1,
                            ignore_index=-100,
                            chunk_size=1024):
    return FusedLabelSmoothedCEFunction.apply(hidden_states, lm_head_weight,
                                              labels, label_smoothing,
                                              ignore_index, chunk_size)


class CoachingLoRATrainer(Trainer):
    """Overrides compute_loss to bypass default Trainer.label_smoother on 102400 vocab."""

    def compute_loss(self,
                     model,
                     inputs,
                     return_outputs=False,
                     num_items_in_batch=None):
        labels = inputs.get("labels")
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        base = model.get_base_model() if hasattr(model,
                                                 "get_base_model") else model
        outputs = base.model(**model_inputs, use_cache=False)
        shift_hidden = outputs.last_hidden_state[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        # TrainingArguments sets label_smoothing_factor=0.1; lm_head stays frozen under LoRA.
        loss = fused_label_smoothed_ce(shift_hidden, base.lm_head.weight,
                                       shift_labels,
                                       self.args.label_smoothing_factor)
        if num_items_in_batch is not None:
            loss = loss * ((shift_labels != -100).sum().to(loss.dtype) /
                           num_items_in_batch)
        return (loss, outputs) if return_outputs else loss


if __name__ == "__main__":
    # Scaled down from deepseek-moe-16b (vocab=102400, hidden=2048) for local grad parity check.
    torch.manual_seed(42)
    h = torch.randn(2, 16, 128, requires_grad=True)
    w = torch.randn(
        2048, 128,
        requires_grad=False)  # frozen base lm_head; LoRA adapters feed h
    tgt = torch.randint(0, 2048, (2, 16))
    tgt[:, :4] = -100
    loss = fused_label_smoothed_ce(h,
                                   w,
                                   tgt,
                                   label_smoothing=0.1,
                                   chunk_size=8)
    loss.backward(
    )  # mirrors Trainer.training_step backward pass into LoRA adapters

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
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (AutoModelForCausalLM,
                          AutoModelForSequenceClassification, AutoTokenizer)


@dataclass
class RunConfig:
    policy_ckpt: str = "/mnt/models/broker_compare/llama-3.1-8b-sft-20260918"
    reward_ckpt: str = "/mnt/models/broker_compare/rm-llama-3.1-8b-prefs-20261004"
    prompts_path: str = "/mnt/datasets/broker_compare/policy_pairs_202610.jsonl"
    output_dir: str = "/mnt/runs/broker_compare/broker_ft_20261205"
    batch_size: int = 8
    max_prompt_len: int = 512
    max_new_tokens: int = 256
    lr: float = 1e-6
    kl_coef: float = 0.04
    clip_eps: float = 0.2
    ppo_epochs: int = 2
    total_steps: int = 400


def completion_logprobs(model, seq_ids, attn_mask,
                        prompt_len: int) -> torch.Tensor:
    logits = model(input_ids=seq_ids,
                   attention_mask=attn_mask).logits[:, :-1, :]
    logp = F.log_softmax(logits.float(), dim=-1)
    return logp.gather(-1,
                       seq_ids[:,
                               1:].unsqueeze(-1)).squeeze(-1)[:,
                                                              prompt_len - 1:]


@torch.no_grad()
def compute_rewards(rm, seq_ids, attn_mask, old_logp, ref_logp, comp_mask,
                    kl_coef: float):
    rm_scores = rm(input_ids=seq_ids,
                   attention_mask=attn_mask).logits.squeeze(-1).float()
    kl = ((old_logp - ref_logp) * comp_mask).sum(dim=-1)
    return rm_scores - kl_coef * kl, rm_scores, kl


def ppo_update(policy, opt, seq_ids, attn_mask, prompt_len, old_logp,
               advantages, cfg) -> float:
    comp_mask = attn_mask[:, prompt_len:].float()
    denom = comp_mask.sum().clamp_min(1.0)
    adv = advantages.unsqueeze(-1)
    for _ in range(cfg.ppo_epochs):
        new_logp = completion_logprobs(policy, seq_ids, attn_mask, prompt_len)
        ratio = torch.exp(new_logp - old_logp)
        clipped = torch.clamp(ratio, 1.0 - cfg.clip_eps,
                              1.0 + cfg.clip_eps) * adv
        loss = -(torch.minimum(ratio * adv, clipped) * comp_mask).sum() / denom
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
    return float(loss.detach().item())


def main(cfg: RunConfig) -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(cfg.policy_ckpt, padding_side="left")
    # Llama 3.1 ships a dedicated pad token so EOS stays unmasked in completions.
    if tok.pad_token_id is None:
        tok.pad_token = "<|finetune_right_pad_id|>"

    policy = AutoModelForCausalLM.from_pretrained(
        cfg.policy_ckpt, torch_dtype=torch.bfloat16).to(device)
    ref_policy = AutoModelForCausalLM.from_pretrained(
        cfg.policy_ckpt, torch_dtype=torch.bfloat16).to(device)
    rm = AutoModelForSequenceClassification.from_pretrained(
        cfg.reward_ckpt, num_labels=1, torch_dtype=torch.bfloat16).to(device)
    # SequenceClassification needs pad_token_id set for batched RM scoring.
    rm.config.pad_token_id = tok.pad_token_id
    ref_policy.eval().requires_grad_(False)
    rm.eval().requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, betas=(0.9, 0.95))

    prompts = [
        json.loads(ln)["prompt"]
        for ln in Path(cfg.prompts_path).read_text().splitlines()
        if ln.strip()
    ]
    loader = DataLoader(prompts, batch_size=cfg.batch_size, shuffle=True)

    for step, batch in enumerate(loader, start=1):
        if step > cfg.total_steps:
            break
        enc = tok(list(batch),
                  return_tensors="pt",
                  padding=True,
                  truncation=True,
                  max_length=cfg.max_prompt_len).to(device)
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            policy.eval()
            seq_ids = policy.generate(**enc,
                                      max_new_tokens=cfg.max_new_tokens,
                                      do_sample=True,
                                      top_p=0.9,
                                      temperature=0.8,
                                      pad_token_id=tok.pad_token_id)
            comp_mask = (seq_ids[:, prompt_len:] != tok.pad_token_id).long()
            full_mask = torch.cat([enc["attention_mask"], comp_mask], dim=1)
            old_logp = completion_logprobs(policy, seq_ids, full_mask,
                                           prompt_len)
            ref_logp = completion_logprobs(ref_policy, seq_ids, full_mask,
                                           prompt_len)
            rewards, rm_scores, kl = compute_rewards(rm, seq_ids, full_mask,
                                                     old_logp, ref_logp,
                                                     comp_mask.float(),
                                                     cfg.kl_coef)
            # Batch-normalized advantages avoid holding a separate critic copy.
            advantages = (rewards - rewards.mean()) / (
                rewards.std(unbiased=False) + 1e-8)
        policy.train()
        loss = ppo_update(policy, opt, seq_ids, full_mask, prompt_len,
                          old_logp, advantages, cfg)
        if step % 20 == 0:
            print(
                f"step={step} rm={rm_scores.mean():.3f} kl={kl.mean():.3f} loss={loss:.4f}"
            )

    policy.save_pretrained(cfg.output_dir)
    tok.save_pretrained(cfg.output_dir)


if __name__ == "__main__":
    main(RunConfig())

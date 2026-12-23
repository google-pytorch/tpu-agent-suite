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
import os
import time

import torch
import torch_xla.core.xla_model as xm
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import (AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer,
                 create_reference_model)

# Launch: accelerate launch --config_file configs/xla_v7x_128.yaml ppo_briefing_loop.py
POLICY_CKPT = "/mnt/fs/checkpoints/sailcast-deepseek-moe-64b/policy-init-2026-10-14"
REWARD_CKPT = "/mnt/fs/checkpoints/sailcast-rm-14b/pref-model-2026-10-22"
PROMPTS_PATH = "/mnt/fs/datasets/regatta_weather_prompts_2026_11.jsonl"
OUT_DIR = "/mnt/fs/runs/sailcast-ppo-2026-11-28"
MAX_PROMPT_TOKENS, MAX_NEW_TOKENS, MAX_STEPS = 512, 512, 200


def build_prompt_dataset(path: str, tokenizer):
    ds = load_dataset("json", data_files=path, split="train")
    ds = ds.map(
        lambda r: {
            "query":
            r["prompt"],
            "input_ids":
            tokenizer.encode(
                r["prompt"], truncation=True, max_length=MAX_PROMPT_TOKENS)
        },
        remove_columns=ds.column_names,
    )
    ds.set_format(type="torch", columns=["input_ids"], output_all_columns=True)
    return ds


@torch.no_grad()
def score_briefings(reward_model, rm_tokenizer, queries, responses, eos_found,
                    device):
    texts = [f"{q}\n\n{r}" for q, r in zip(queries, responses)]
    encoded = rm_tokenizer(texts,
                           padding=True,
                           truncation=True,
                           max_length=MAX_PROMPT_TOKENS + MAX_NEW_TOKENS + 64,
                           return_tensors="pt").to(device)
    logits = reward_model(**encoded).logits.squeeze(-1).float()
    # Subtract 0.5 when a rollout hits MAX_NEW_TOKENS without emitting EOS.
    eos_mask = torch.tensor(eos_found, dtype=torch.bool, device=device)
    scores = torch.clamp(torch.where(eos_mask, logits, logits - 0.5),
                         min=-6.0,
                         max=6.0)
    xm.mark_step()
    return [s.detach() for s in scores]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(POLICY_CKPT,
                                              trust_remote_code=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "left"

    rm_tokenizer = AutoTokenizer.from_pretrained(REWARD_CKPT)
    rm_tokenizer.pad_token = rm_tokenizer.pad_token or rm_tokenizer.eos_token
    rm_tokenizer.padding_side = "right"

    # Per-chip batch_size=8 across v7x-128 gives 1024 rollouts per global iteration.
    ppo_cfg = PPOConfig(
        model_name=POLICY_CKPT,
        learning_rate=1.2e-6,
        batch_size=8,
        mini_batch_size=2,
        gradient_accumulation_steps=4,
        ppo_epochs=4,
        init_kl_coef=0.05,
        target_kl=0.1,
        adap_kl_ctrl=True,
        cliprange=0.2,
        cliprange_value=0.2,
        vf_coef=0.1,
        seed=42,
        remove_unused_columns=False,
    )
    policy = AutoModelForCausalLMWithValueHead.from_pretrained(
        POLICY_CKPT, torch_dtype=torch.bfloat16, trust_remote_code=True)
    ppo_trainer = PPOTrainer(
        config=ppo_cfg,
        model=policy,
        ref_model=create_reference_model(policy),
        tokenizer=tokenizer,
        dataset=build_prompt_dataset(PROMPTS_PATH, tokenizer),
        data_collator=lambda rows: {k: [r[k] for r in rows]
                                    for k in rows[0]},
    )
    device = ppo_trainer.accelerator.device
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        REWARD_CKPT, num_labels=1, torch_dtype=torch.bfloat16)
    reward_model.config.pad_token_id = rm_tokenizer.pad_token_id
    reward_model.to(device).eval()

    gen_kwargs = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "min_length": -1,
        "top_k": 0.0,
        "top_p": 0.95,
        "temperature": 0.8,
        "do_sample": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    for step, batch in enumerate(ppo_trainer.dataloader, start=1):
        t0 = time.perf_counter()
        query_tensors = [q.to(device) for q in batch["input_ids"]]
        response_tensors = ppo_trainer.generate(query_tensors,
                                                batch_size=4,
                                                return_prompt=False,
                                                **gen_kwargs)
        xm.mark_step()
        t_gen = time.perf_counter() - t0

        t1 = time.perf_counter()
        responses = tokenizer.batch_decode(response_tensors,
                                           skip_special_tokens=True)
        eos_found = [
            bool((r == tokenizer.eos_token_id).any().item())
            for r in response_tensors
        ]
        rewards = score_briefings(reward_model, rm_tokenizer, batch["query"],
                                  responses, eos_found, device)
        t_rm = time.perf_counter() - t1

        t2 = time.perf_counter()
        stats = ppo_trainer.step(query_tensors, response_tensors, rewards)
        xm.mark_step()
        t_upd = time.perf_counter() - t2

        batch["response"] = responses
        ppo_trainer.log_stats(stats, batch, rewards)
        if ppo_trainer.accelerator.is_main_process:
            mean_r = stats.get("ppo/mean_scores", 0.0)
            print(
                f"step={step:04d} gen={t_gen:.1f}s rm={t_rm:.1f}s upd={t_upd:.1f}s mean_r={mean_r:.3f}"
            )
            if step % 25 == 0:
                ppo_trainer.accelerator.unwrap_model(
                    ppo_trainer.model).save_pretrained(
                        os.path.join(OUT_DIR, f"step-{step:04d}"))
        if step >= MAX_STEPS:
            break


if __name__ == "__main__":
    main()

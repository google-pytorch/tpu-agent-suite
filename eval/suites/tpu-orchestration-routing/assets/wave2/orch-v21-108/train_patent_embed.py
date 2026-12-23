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
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import LlamaConfig, LlamaForCausalLM

# Nightly v7x-128 runs launch with --backend xla; deepspeed path kept for legacy clusters.
DS_CONFIG = {
    "train_batch_size": 512,
    "gradient_accumulation_steps": 2,
    "gradient_clipping": 1.0,
    "steps_per_print": 50,
    "bf16": {
        "enabled": True
    },
    "zero_optimization": {
        "stage": 2,
        "allgather_partitions": True,
        "allgather_bucket_size": 5e8,
        "overlap_comm": True,
        "reduce_scatter": True,
        "reduce_bucket_size": 5e8,
        "contiguous_gradients": True
    },
    "optimizer": {
        "type": "AdamW",
        "params": {
            "lr": 1.5e-4,
            "betas": [0.9, 0.95],
            "eps": 1e-8,
            "weight_decay": 0.1
        }
    },
    "scheduler": {
        "type": "WarmupDecayLR",
        "params": {
            "warmup_min_lr": 0.0,
            "warmup_max_lr": 1.5e-4,
            "warmup_num_steps": 400,
            "total_num_steps": 4000
        }
    },
}


class PatentCorpusDataset(Dataset):

    def __init__(self, shard_dir: str, seq_len: int = 4096):
        self.seq_len = seq_len
        self.shards = [
            np.memmap(p, dtype=np.uint32, mode="r")
            for p in sorted(Path(shard_dir).glob("shard_*.bin"))
        ]
        self.offsets = np.cumsum([0] + [(len(s) - 1) // seq_len
                                        for s in self.shards])

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def __getitem__(self, idx: int):
        sid = int(np.searchsorted(self.offsets, idx, side="right") - 1)
        pos = (idx - int(self.offsets[sid])) * self.seq_len
        chunk = np.asarray(self.shards[sid][pos:pos + self.seq_len + 1],
                           dtype=np.int64)
        return torch.from_numpy(chunk[:-1]), torch.from_numpy(chunk[1:])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=("xla", "deepspeed"), default="xla")
    p.add_argument("--data_dir",
                   default="/mnt/patent-corpus/prior_art_2026_11")
    p.add_argument("--ckpt_dir", default="/mnt/patent-ckpts/llama3_8b_nightly")
    p.add_argument("--save_every", type=int, default=500)
    args = p.parse_args()

    grad_accum = DS_CONFIG["gradient_accumulation_steps"]
    total_steps = DS_CONFIG["scheduler"]["params"]["total_num_steps"]
    # From-scratch Llama 3 8B init for patent prior-art search embeddings; SDPA dominates ~9.2s/step on v7x-128.
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=128256,
            hidden_size=4096,
            intermediate_size=14336,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            max_position_embeddings=8192,
            rms_norm_eps=1e-5,
            rope_theta=500000.0,
            tie_word_embeddings=False,
            attn_implementation="sdpa",
        ))
    if args.backend == "deepspeed":
        import deepspeed
        deepspeed.init_distributed()
        world_size, rank = torch.distributed.get_world_size(
        ), torch.distributed.get_rank()
        runner, _, _, _ = deepspeed.initialize(
            model=model, model_parameters=model.parameters(), config=DS_CONFIG)
        device = runner.device
    else:
        import torch_xla.core.xla_model as xm
        import torch_xla.runtime as xr
        from torch_xla.distributed.fsdp import \
            XlaFullyShardedDataParallel as FSDP
        device, world_size, rank = xm.xla_device(), xr.world_size(
        ), xr.global_ordinal()
        runner = FSDP(model,
                      compute_dtype=torch.bfloat16,
                      reshard_after_forward=True,
                      flatten_parameters=True)
        op, sp = DS_CONFIG["optimizer"]["params"], DS_CONFIG["scheduler"][
            "params"]
        optimizer = torch.optim.AdamW(runner.parameters(),
                                      lr=op["lr"],
                                      betas=tuple(op["betas"]),
                                      eps=op["eps"],
                                      weight_decay=op["weight_decay"])
        w = sp["warmup_num_steps"]
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: (s + 1) / w
            if s < w else max(0.0, (total_steps - s) / (total_steps - w)))

    runner.train()
    micro_bs = DS_CONFIG["train_batch_size"] // (grad_accum * world_size)
    ds = PatentCorpusDataset(args.data_dir, seq_len=4096)
    # drop_last keeps static tensor shapes across steps on TPU
    loader = DataLoader(ds,
                        batch_size=micro_bs,
                        sampler=DistributedSampler(ds,
                                                   world_size,
                                                   rank,
                                                   shuffle=True),
                        drop_last=True,
                        num_workers=4)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    opt_step, t0 = 0, time.perf_counter()
    for idx, (x, y) in enumerate(loader, start=1):
        x, y = x.to(device), y.to(device)
        logits = runner(input_ids=x).logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                               y.reshape(-1))
        if args.backend == "deepspeed":
            runner.backward(loss)
            runner.step()
        else:
            (loss / grad_accum).backward()
            if idx % grad_accum == 0:
                runner.clip_grad_norm_(DS_CONFIG["gradient_clipping"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            xm.mark_step()
        if idx % grad_accum != 0:
            continue
        opt_step += 1
        if rank == 0 and opt_step % DS_CONFIG["steps_per_print"] == 0:
            print(
                f"step={opt_step}/{total_steps} loss={loss.item():.4f} s/step={(time.perf_counter()-t0)/DS_CONFIG['steps_per_print']:.2f}",
                flush=True)
            t0 = time.perf_counter()
        if opt_step % args.save_every == 0:
            if args.backend == "deepspeed":
                runner.save_checkpoint(args.ckpt_dir,
                                       tag=f"step_{opt_step:05d}")
            else:
                xm.save(
                    {
                        "step": opt_step,
                        "model": runner.state_dict(),
                        "optimizer": optimizer.state_dict()
                    },
                    f"{args.ckpt_dir}/step_{opt_step:05d}_r{rank}.pt",
                    master_only=False)
        if opt_step >= total_steps:
            break


if __name__ == "__main__":
    main()

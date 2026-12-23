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
import functools
import sys
from typing import Any, Sequence

import jax
import numpy as np
from maxtext.configs import pyconfig
from maxtext.inference.maxengine import maxengine

PREFILL_BUCKETS = [128, 256, 512, 1024]
MAX_NEW_TOKENS = 256

# Target topology: v7x-8 (8 chips * 0.5 = 4 concurrent decode slots).
DEFAULT_ARGS = [
    "incident_decode.py",
    "src/maxtext/configs/base.yml",
    "model_name=gpt-oss-120b",
    "run_name=gpt_oss_120b_v7x_8_prompts",
    "base_output_directory=gs://aviation-reg-models/runs",
    "load_parameters_path=gs://aviation-reg-models/gpt-oss-120b/ckpt-2026-11-12/0/items",
    "tokenizer_type=huggingface",
    "tokenizer_path=openai/gpt-oss-120b",
    "per_device_batch_size=0.5",
    "max_prefill_predict_length=1024",
    "max_target_length=1536",
    "ici_fsdp_parallelism=1",
    "ici_tensor_parallelism=1",
    "ici_autoregressive_parallelism=8",
    "scan_layers=false",
    "enable_checkpointing=true",
    "async_checkpointing=false",
    "weight_dtype=bfloat16",
    "dtype=bfloat16",
    "attention=dot_product",
    "decode_sampling_strategy=greedy",
]

SAMPLE_PROMPTS = [
    "Summarize in three bullets: At 14:22 UTC a departing turboprop crossed RWY 27L hold-short bar from TWY B without clearance; inbound traffic executed a go-around.",
    "Summarize in three bullets: Climbing through FL190 in sector North-2, ARC412 had a TCAS RA climb against opposite traffic 900 ft below and returned to assigned level.",
    "Summarize in three bullets: After handover to approach at 08:11 UTC, N704KL had a 4-minute VHF voice gap from a mis-set standby frequency before reconnecting on guard.",
    "Summarize in three bullets: On final for RWY 09R at 400 ft AGL, crew reported a bird strike on the right intake; landing was normal with no airframe damage.",
]


def run_prompt_batch(config: Any, engine: maxengine.MaxEngine, params: Any,
                     prompts: Sequence[str], rng: jax.Array) -> list[str]:
    tokenizer = engine.build_tokenizer(engine.get_tokenizer())
    decode_state = engine.init_decode_state(rng)

    max_slots = int(config.per_device_batch_size * jax.device_count())
    if len(prompts) > max_slots:
        raise ValueError(
            f"Batch of {len(prompts)} exceeds {max_slots} decode slots.")

    generated: list[list[int]] = [[] for _ in prompts]
    finished = np.zeros(len(prompts), dtype=bool)

    for slot, prompt in enumerate(prompts):
        tokens, true_length = tokenizer.encode(prompt,
                                               is_bos=True,
                                               prefill_lengths=PREFILL_BUCKETS)
        prefill_result, first_token = engine.prefill(params=params,
                                                     padded_tokens=tokens,
                                                     true_length=true_length)
        decode_state = engine.insert(prefill_result, decode_state, slot=slot)
        tok_id = int(
            first_token.convert_to_numpy().get_result_at_slot(0).tokens[0, 0])
        finished[slot] = tok_id == tokenizer.eos_id
        if not finished[slot]:
            generated[slot].append(tok_id)

    # Donate decode_state so KV cache buffers update in place on HBM.
    @functools.partial(jax.jit, donate_argnums=(1, ))
    def decode_step(model_params, state):
        return engine.generate(model_params, state)

    for _ in range(MAX_NEW_TOKENS - 1):
        if bool(np.all(finished)):
            break
        decode_state, result_tokens = decode_step(params, decode_state)
        step_np = result_tokens.convert_to_numpy()
        for slot in range(len(prompts)):
            if finished[slot]:
                continue
            tok_id = int(step_np.get_result_at_slot(slot).tokens[0, 0])
            finished[slot] = tok_id == tokenizer.eos_id
            if not finished[slot]:
                generated[slot].append(tok_id)

    return [tokenizer.decode(ids) for ids in generated]


def main(argv: Sequence[str]) -> None:
    args = list(argv) if len(argv) > 1 else DEFAULT_ARGS
    config = pyconfig.initialize(args)
    engine = maxengine.MaxEngine(config)
    rng = jax.random.PRNGKey(2026)
    params = engine.load_params(rng)

    outputs = run_prompt_batch(config, engine, params, SAMPLE_PROMPTS, rng)
    for idx, text in enumerate(outputs, start=1):
        print(f"\n--- Sample {idx} ---\n{text}")


if __name__ == "__main__":
    main(sys.argv)

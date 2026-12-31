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
"""Plan mode without a roofline config: every vLLM mesh for a model on a slice.

Before anything is served there are no traces, so nothing argues for a change
and nothing is ranked. What can be said is which meshes the code and the
recorded failures allow, how each fits in HBM, and why the rest are refused.
Every input comes from the caller; nothing about a model or slice is built in.

    python3 plan_meshes.py --hf-config <config.json> --devices 8 \
        --hbm-gib-per-device 94.75 [--accelerator tpu7x] [--image <digest>] \
        [--input-len 8192 --output-len 1024 --concurrency 256] \
        --out <work>/sharding-plan/meshes.json

Exit codes: 0 written; 2 bad input.
"""

from __future__ import annotations
if __name__ == '__main__':
    import contextlib as _c, os as _o, pathlib as _p, sys as _s
    if _o.environ.get('TPU_AGENT_SUITE_VENV_ACTIVE') != '1' and _o.environ.get('TPU_AGENT_SUITE_SKIP_AUTO_VENV') != '1':
        with _c.suppress(OSError):
            for _d in _p.Path(__file__).resolve().parents:
                if (_d / 'tpu-agent-suite-build.json').is_file() and (_d / 'framework' / 'plugin_env.py').is_file():
                    _s.path[:0] = [] if str(_d) in _s.path else [str(_d)]
                    from framework import plugin_env as _p_env; _p_env.maybe_reexec_in_host_venv(__file__); break

import argparse
import json
import os
import sys
from typing import Any, Sequence

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "common"))

import oss_meshes  # noqa: E402


def plan(config: dict[str, Any],
         *,
         devices: int,
         hbm_gib: float,
         accelerator: str | None = None,
         image: str | None = None,
         input_len: int | None = None,
         output_len: int | None = None,
         concurrency: int | None = None,
         framework: str = "vllm_torchtpu") -> dict[str, Any]:
    """Legal meshes first (fewest unverified axes, then most KV room)."""
    r = oss_meshes.enumerate_oss_meshes(config,
                                        devices=devices,
                                        hbm_gib=hbm_gib,
                                        framework=framework,
                                        image=image,
                                        input_len=input_len,
                                        output_len=output_len,
                                        concurrency=concurrency,
                                        accelerator=accelerator)

    def row(m: dict[str, Any]) -> dict[str, Any]:
        mesh = oss_meshes.Mesh(**m["mesh"])
        return {
            "label": m["label"],
            "feasible": m["feasible"],
            "vllm_args": mesh.vllm_args(oss_meshes.Mesh(1, devices)),
            "unverified_on_torch_tpu": mesh.unverified_axes,
            "hbm": m.get("hbm"),
            "rejected_by": m.get("rejected_by", []),
            "warnings": m.get("warnings", []),
            "risks": m.get("risks", []),
        }

    rows = [row(m) for m in r["meshes"]]
    legal = [x for x in rows if x["feasible"]]
    legal.sort(key=lambda x: (len(x["unverified_on_torch_tpu"]), -float(
        (x["hbm"] or {}).get("kv_tokens_per_replica") or 0)))
    return {
        "mode":
        "plan",
        "priced":
        False,
        "model_type":
        r["model_type"],
        "devices":
        devices,
        "hbm_gib_per_device":
        hbm_gib,
        "accelerator":
        accelerator,
        "image":
        image,
        "legal":
        legal,
        "rejected": [x for x in rows if not x["feasible"]],
        "notes": [
            "Unranked: nothing was measured. Order is fewest unverified axes,"
            " then most KV-cache room per replica.",
            "Price these with a roofline config (sharding_plan/sweep.py),"
            " or serve the baseline, profile it and ask for candidates.",
        ] + r["notes"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hf-config", required=True)
    p.add_argument("--devices", type=int, required=True)
    p.add_argument("--hbm-gib-per-device", type=float, required=True)
    p.add_argument("--accelerator")
    p.add_argument("--image")
    p.add_argument("--input-len", type=int)
    p.add_argument("--output-len", type=int)
    p.add_argument("--concurrency", type=int)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    try:
        with open(a.hf_config, encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"plan_meshes: cannot read --hf-config: {e}", file=sys.stderr)
        return 2
    if a.devices < 1 or a.hbm_gib_per_device <= 0:
        print(
            "plan_meshes: --devices and --hbm-gib-per-device must be positive",
            file=sys.stderr)
        return 2
    out = plan(config,
               devices=a.devices,
               hbm_gib=a.hbm_gib_per_device,
               accelerator=a.accelerator,
               image=a.image,
               input_len=a.input_len,
               output_len=a.output_len,
               concurrency=a.concurrency)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=str)
    print(
        f"{len(out['legal'])} legal, {len(out['rejected'])} rejected -> {a.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

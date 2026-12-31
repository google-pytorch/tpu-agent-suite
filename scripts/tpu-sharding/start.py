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
"""Start mode: what to start from, before there is a profile.

No trace has been taken, so nothing argues for a change and nothing is
ranked by evidence. What can be said is which layouts the code and the
recorded failures allow, how each fits, and why the rest are refused. The
workload decides which rules apply:

    # vLLM: every legal TP / DP / EP / DCP / PCP / PP layout on the slice
    python3 start.py --workload vllm --hf-config <config.json> --devices 8 \\
        --hbm-gib-per-device 94.75 [--accelerator tpu7x] [--image <digest>] \\
        [--input-len 8192 --output-len 1024 --concurrency 256] \\
        --out <work>/start/layouts.json

    # Trainer: every legal one-step move of an SPMD mesh on its torus
    python3 start.py --workload trainer --mesh '{"fsdp":8,"tensor":4}' \\
        --topology 4x4x2 [--platform v5p] [--batch-size 128] \\
        [--sequence-length 8192] [--num-heads 64] [--num-kv-heads 8] \\
        [--model-config <config.json> --total-tpu-chips 32] \\
        --out <work>/start/layouts.json

Pricing a vLLM plan through the roofline is a second step
(`sharding_plan/sweep.py`, see the start reference). Every input
comes from the caller; nothing about a model or slice is built in.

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
import math
import os
import sys
from collections.abc import Sequence
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "training_mesh")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# pylint: disable=g-import-not-at-top,wrong-import-position
import mesh_search  # noqa: E402
import mesh_topology  # noqa: E402
import oss_sharding_rules  # noqa: E402
import plan_meshes  # noqa: E402
import rank_mesh_proposals  # noqa: E402


def start_vllm(config: dict[str, Any], **kw: Any) -> dict[str, Any]:
    out = plan_meshes.plan(config, **kw)
    out["mode"] = "start"
    out["workload"] = "vllm"
    return out


def start_trainer(mesh: dict[str, int],
                  *,
                  topology: str,
                  platform: str | None = None,
                  batch_size: int | None = None,
                  sequence_length: int | None = None,
                  num_heads: int | None = None,
                  num_kv_heads: int | None = None,
                  model_config: dict[str, Any] | None = None,
                  total_tpu_chips: int | None = None) -> dict[str, Any]:
    """Legal one-step mesh moves, each with its torus fit and trainer checks."""
    if mesh and set(mesh) <= rank_mesh_proposals.SERVING_AXES:
        raise ValueError("every axis is a serving axis: use --workload vllm")
    cores = (mesh_topology.get_devices_per_chip(platform)
             if platform else None) or 1
    # A trainer's checks, not vLLM's: an HF config names no engine, and the
    # validator would otherwise assume vLLM and one core per chip.
    cfg = None
    if model_config is not None:
        cfg = dict(model_config)
        cfg.setdefault("runtime_engine", "jax")
        cfg.setdefault("framework", "jax")
        cfg.setdefault("workload_type", "training")
        if platform:
            cfg.setdefault("accelerator_type", platform)
    chips = total_tpu_chips
    if not chips and topology:
        chips = math.prod(mesh_topology.parse_topology(topology))
    enum = mesh_search.enumerate_mesh_candidates(
        mesh,
        batch_size=batch_size,
        sequence_length=sequence_length,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        topology=topology)
    legal, rejected = [], []
    base = enum.get("baseline") or {}
    for c in [{
            "mesh": mesh,
            "moves": [],
            "kind": "baseline",
            "violations": list(base.get("violations") or []),
            "warnings": list(base.get("warnings") or []),
    }] + list(enum.get("candidates") or []):
        fit = mesh_topology.check_mesh_topology_fit(c["mesh"],
                                                    topology,
                                                    cores_per_chip=cores)
        errors: list[str] = list(c.get("violations") or [])
        warnings = list(c.get("warnings") or [])
        if not fit.get("buildable"):
            errors.append(f"torus: {fit.get('reason')}")
        if cfg is not None and chips:
            ok, errs, warns = oss_sharding_rules.validate_oss_model_sharding(
                c["mesh"], cfg, chips)
            if not ok:
                errors += list(errs)
            warnings += list(warns)
        row = {
            "label":
            "x".join(f"{k}{v}" for k, v in c["mesh"].items() if int(v) > 1)
            or "1",
            "mesh":
            c["mesh"],
            "moves":
            c.get("moves") or [],
            "kind":
            c.get("kind"),
            "fits_without_split":
            fit.get("fits_without_split"),
            "allow_split_physical_axes":
            fit.get("allow_split_physical_axes"),
            "warnings":
            warnings,
        }
        if errors:
            row["rejected_by"] = errors
            rejected.append(row)
        else:
            legal.append(row)
    # Whole-dimension layouts first: they run collectives on full rings.
    legal.sort(key=lambda r: (r["kind"] != "baseline", not r[
        "fits_without_split"], len(r["moves"])))
    return {
        "mode":
        "start",
        "workload":
        "trainer",
        "priced":
        False,
        "baseline":
        mesh,
        "topology":
        topology,
        "platform":
        platform,
        "legal":
        legal,
        "rejected":
        rejected,
        "notes": [
            "Unranked by evidence: nothing was measured. Order is the baseline,"
            " then meshes that own whole torus dimensions, then fewest moves.",
            "Profile the job and run optimize mode for moves the profile argues"
            " for.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--workload", choices=("vllm", "trainer"), required=True)
    p.add_argument("--out", required=True)
    # vllm
    p.add_argument("--hf-config")
    p.add_argument("--devices", type=int)
    p.add_argument("--hbm-gib-per-device", type=float)
    p.add_argument("--accelerator")
    p.add_argument("--image")
    p.add_argument("--input-len", type=int)
    p.add_argument("--output-len", type=int)
    p.add_argument("--concurrency", type=int)
    # trainer
    p.add_argument("--mesh")
    p.add_argument("--topology")
    p.add_argument("--platform")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--sequence-length", type=int)
    p.add_argument("--num-heads", type=int)
    p.add_argument("--num-kv-heads", type=int)
    p.add_argument("--model-config")
    p.add_argument("--total-tpu-chips", type=int)
    a = p.parse_args(argv)
    try:
        if a.workload == "vllm":
            missing = [
                n for n, v in (("--hf-config", a.hf_config), ("--devices",
                                                              a.devices),
                               ("--hbm-gib-per-device", a.hbm_gib_per_device))
                if not v
            ]
            if missing:
                raise ValueError(f"missing {', '.join(missing)}")
            with open(a.hf_config, encoding="utf-8") as f:
                config = json.load(f)
            out = start_vllm(config,
                             devices=a.devices,
                             hbm_gib=a.hbm_gib_per_device,
                             accelerator=a.accelerator,
                             image=a.image,
                             input_len=a.input_len,
                             output_len=a.output_len,
                             concurrency=a.concurrency)
        else:
            if not a.mesh or not a.topology:
                raise ValueError("missing --mesh or --topology")
            model_config = None
            if a.model_config:
                with open(a.model_config, encoding="utf-8") as f:
                    model_config = json.load(f)
            out = start_trainer(mesh_search.parse_mesh(a.mesh),
                                topology=a.topology,
                                platform=a.platform,
                                batch_size=a.batch_size,
                                sequence_length=a.sequence_length,
                                num_heads=a.num_heads,
                                num_kv_heads=a.num_kv_heads,
                                model_config=model_config,
                                total_tpu_chips=a.total_tpu_chips)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print(f"start: {e}", file=sys.stderr)
        return 2
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=str)
    print(
        f"{len(out['legal'])} legal, {len(out['rejected'])} rejected -> {a.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

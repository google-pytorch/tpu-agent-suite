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
"""Optimize mode for a trainer: detect, then compose mesh moves.

`analyze` runs the registry's `trainer` detectors over one training job's
exported profile and writes the same findings.json shape the serving path
writes (one profile entry). `propose` turns findings into candidates: the
portfolio prices every legal mesh move, the detectors decide which moves the
evidence argues for, the registry's `trainer` gates refuse what they must,
and the argued-for moves rank first, inside `--max`. `analyze.py` and
`propose.py` call these with `--workload trainer`.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping, Sequence
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# pylint: disable=g-import-not-at-top,wrong-import-position
import detector_registry  # noqa: E402
import rank_mesh_proposals  # noqa: E402
import trainer_detectors  # noqa: E402

# Request fields `rank_mesh_proposals` takes, by its keyword name.
_PORTFOLIO_ARGS = {
    "memory_profile": "memory_profile",
    "memory_viewer": "memory_viewer_module",
    "megascale_stats": "megascale_stats",
    "overview_page": "overview_page",
    "num_hosts": "num_hosts",
    "dcn_pct": "dcn_pct",
    "arch_json": "architecture",
    "topology": "topology",
    "num_slices": "num_slices",
    "batch_size": "batch_size",
    "sequence_length": "sequence_length",
    "num_heads": "num_heads",
    "num_kv_heads": "num_kv_heads",
    "fixed_axes": "fixed_axes",
    "allow_reshape": "allow_reshape",
}


def analyze(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """The findings.json payload for one trainer profile."""
    t = trainer_detectors.build_context(inputs)
    found, errors = trainer_detectors.run(
        t, detector_registry.detectors("trainer"))
    return {
        "workload":
        "trainer",
        "trainer":
        dict(inputs),
        "profiles": [{
            "label": "trainer",
            "role": "train_step",
            "result": {
                "findings": [f.to_dict() for f in found],
                "errors": errors,
                "notes": t.notes,
                "collective_pct": (t.breakdown or {}).get("collective_pct"),
                "per_axis": (t.breakdown or {}).get("per_axis"),
                "largest_reducible": (t.breakdown
                                      or {}).get("largest_reducible"),
            },
        }],
    }


def to_markdown(payload: Mapping[str, Any]) -> str:
    res = payload["profiles"][0]["result"]
    lines = ["# Trainer analysis", ""]
    if res.get("collective_pct") is not None:
        lines.append(
            f"Collectives: {res['collective_pct']:.1f}% of profiled op"
            " time.")
    if res.get("per_axis"):
        lines.append("Reducible per axis: " +
                     ", ".join(f"`{a}` {v:.1f}%"
                               for a, v in res["per_axis"].items()))
    lines += ["", "| Finding | Lever | Risk | Summary |", "|---|---|---|---|"]
    for f in res["findings"]:
        lines.append(f"| `{f['detector_id']}` | {f.get('lever') or ''} |"
                     f" {f['risk']} | {f['summary']} |")
    if not res["findings"]:
        lines.append("| none | | | |")
    for n in res.get("notes") or []:
        lines.append(f"\n- {n}")
    return "\n".join(lines) + "\n"


def _findings(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        f for p in payload.get("profiles") or []
        for f in (p.get("result") or {}).get("findings") or []
    ]


def _argued_axes(found: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Mesh axis -> ids of the findings whose evidence names it."""
    out: dict[str, list[str]] = {}
    for f in found:
        for e in f.get("evidence") or []:
            if e.get("metric") != "axes":
                continue
            for axis in str(e.get("value") or "").split(","):
                axis = axis.strip()
                if axis:
                    out.setdefault(axis, []).append(f["detector_id"])
    return out


def _fired(found: Sequence[Mapping[str, Any]], prefix: str) -> bool:
    return any(str(f.get("detector_id", "")).startswith(prefix) for f in found)


def _label(mesh: Mapping[str, int]) -> str:
    return "x".join(f"{k}{v}" for k, v in mesh.items() if int(v) > 1) or "1"


def _argued_by(prop: Mapping[str, Any], axes: Mapping[str, list[str]],
               found: Sequence[Mapping[str, Any]]) -> list[str]:
    # A finding argues for a move that takes factors off an axis it names
    # (a move reads "<donor>/<k> -> <receiver> x<k>"), or whose portfolio
    # hypothesis is that axis; growing the axis is not what it argues for.
    ids: list[str] = []
    hyp = str(prop.get("hypothesis") or "")
    donors = {
        str(m).split("/", 1)[0].strip()
        for m in prop.get("moves") or [] if "/" in str(m)
    }
    for axis, fids in axes.items():
        if axis == hyp or axis in donors:
            ids.extend(fids)
    if _fired(found, "T2_") and prop.get("allow_split_physical_axes") is False:
        ids.append("T2_torus_misfit")
    return sorted(set(ids))


def _public_gate(
        prop: Mapping[str, Any],
        found: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str]]:
    errors, notes = [], []
    if _fired(found, "T5_") and prop.get("oom_risk"):
        errors.append("T5_hbm_pressure: the move risks OOM at the measured"
                      " peak HBM")
    for w in prop.get("warnings") or []:
        notes.append(str(w))
    return errors, notes


def propose(
        payload: Mapping[str, Any],
        max_candidates: int = 3,
        hypotheses: Sequence[Mapping[str, Any]] | None = None
) -> dict[str, Any]:
    """Candidates (mesh moves) from a trainer findings payload."""
    inputs = dict(payload["trainer"])
    found = _findings(payload)
    kwargs = {
        kw: inputs[key]
        for key, kw in _PORTFOLIO_ARGS.items() if inputs.get(key) is not None
    }
    # Moves are priced from the op profile; with a mesh and no profile there
    # is nothing to price, so no move is proposed (start mode lists moves).
    portfolio = (rank_mesh_proposals.rank_mesh_proposals(
        inputs["ops_json"], inputs["mesh"], **kwargs)
                 if inputs.get("ops_json") else {
                     "proposals": []
                 })
    t = trainer_detectors.build_context(inputs)
    gates = detector_registry.candidate_gates("trainer")
    axes = _argued_axes(found)
    argued, rest, rejected = [], [], []
    for prop in portfolio.get("proposals") or []:
        mesh = {k: int(v) for k, v in (prop.get("mesh") or {}).items()}
        change = {
            "mesh": mesh,
            "moves": list(prop.get("moves") or []),
            "allow_split_physical_axes": prop.get("allow_split_physical_axes"),
        }
        # A re-shape (allow_reshape) runs the mesh on another slice shape:
        # the change carries the shape, and the id tells two shapes apart.
        topology = prop.get("topology")
        reshaped = bool(topology) and topology != inputs.get("topology")
        if reshaped:
            change.update({
                "topology": topology,
                "num_slices": prop.get("num_slices"),
                "batch_size": prop.get("batch_size"),
            })
        cand = {
            "cand_id":
            f"m-{_label(mesh)}" + (f"-on-{topology}" if reshaped else ""),
            "kind":
            "mesh",
            "workload":
            "trainer",
            "status":
            "unmeasured",
            "trainer_change":
            change,
            "estimated_gain_pct":
            prop.get("estimated_gain_pct"),
            "rationale":
            prop.get("role") or "",
            "torus_mapping":
            prop.get("torus_mapping"),
            "legality":
            prop.get("legality"),
            "provenance": {
                "tool": "trainer_optimize",
                "hypothesis": prop.get("hypothesis"),
                "findings": _argued_by(prop, axes, found),
            },
        }
        errors, notes = _public_gate(prop, found)
        for gate in gates:
            g_err, g_notes = gate(cand, t)
            name = getattr(gate, "__name__", "gate")
            errors += [f"{name}: {e}" for e in g_err]
            notes += list(g_notes)
        cand["warnings"] = notes
        if errors:
            rejected.append({
                "label": cand["cand_id"],
                "mesh": mesh,
                "rejected_by": errors
            })
        elif (cand["provenance"]["findings"]
              and (cand.get("estimated_gain_pct") or 0.0) > 0):
            argued.append(cand)
        else:
            # A modelled loss (or no gain) is not argued for, even when a
            # finding names its donor axis.
            rest.append(cand)
    gain = lambda c: -(c.get("estimated_gain_pct") or 0.0)  # noqa: E731
    argued.sort(key=gain)
    chosen = argued[:max(0, max_candidates)]
    for i, c in enumerate(chosen, 1):
        c["rank"] = i
    vetted = [{
        "hypothesis":
        str(h.get("id") or ""),
        "source":
        h.get("source"),
        "outcome":
        "out_of_scope",
        "reason":
        "hypotheses are serving changes; a trainer request takes"
        " none",
    } for h in hypotheses or []]
    return {
        "workload":
        "trainer",
        "candidates":
        chosen,
        "reported_only": [{
            "cand_id": c["cand_id"],
            "reason": "argued for, but past --max"
        } for c in argued[len(chosen):]],
        "not_argued_for": [{
            "label": c["cand_id"],
            "estimated_gain_pct": c.get("estimated_gain_pct")
        } for c in sorted(rest, key=gain)],
        "rejected_meshes":
        rejected,
        "vetted_hypotheses":
        vetted,
        "notes":
        list(portfolio.get("notes") or []),
        "findings": [f["detector_id"] for f in found],
    }


def write_analysis(inputs: Mapping[str, Any], out_dir: str) -> dict[str, Any]:
    payload = analyze(inputs)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "findings.json"), "w",
              encoding="utf-8") as f:
        json.dump(payload, f, indent=1, default=str)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(payload))
    return payload


__all__ = ["analyze", "propose", "to_markdown", "write_analysis"]

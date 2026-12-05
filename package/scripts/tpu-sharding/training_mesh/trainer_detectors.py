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
"""Trainer detectors: the ICI-mesh analysis as rules in the shared registry.

Each detector reads a `TrainerContext` (an SPMD training job's exported XProf
tables, its mesh and slice) and returns `findings.Finding`s, the same type
the serving detectors return, tagged for the `trainer` workload. A finding
names the mesh axes its evidence argues should shrink or move
(`Evidence(metric='axes')`); the trainer composer turns that into mesh moves
from the portfolio. No detector here ever names a vLLM flag.

    T1_axis_collective_bound   a collective group a mesh move can shrink
    T2_torus_misfit            the mesh does not own whole torus dimensions
    T3_global_collective       all-device collectives no mesh move reduces
    T4_dcn_exposed             cross-slice (DCN) time exposed in the step
    T5_hbm_pressure            peak HBM near the device's capacity
    T6_mesh_mismatch           the profile's replica groups disagree with
                               the given mesh (attribution unreliable)
    T7_compile_not_landed      an AOT-compiled change that did not land
"""

from __future__ import annotations

import dataclasses
import os
import sys
from collections.abc import Callable, Mapping
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# pylint: disable=g-import-not-at-top,wrong-import-position
import collective_breakdown  # noqa: E402
import compile_verdict  # noqa: E402
import mesh_search  # noqa: E402
import mesh_topology  # noqa: E402
import rank_mesh_proposals  # noqa: E402
import xprof_parsers  # noqa: E402
from serving_analysis import findings as F  # noqa: E402

Finding = F.Finding
Evidence = F.Evidence

# A collective group below this share of profiled op time is not worth a
# mesh move: the move's own risk (re-sharding, a new compile) outweighs it.
T1_MIN_PCT = 5.0
T3_MIN_PCT = 5.0
T4_MIN_PCT = 5.0
# Peak HBM over this fraction of capacity leaves no room for a move that
# replicates more (a smaller fsdp, a larger data axis).
T5_MIN_PEAK = 0.90


def trainer(fn: Callable) -> Callable:
    fn.workloads = ("trainer", )
    return fn


@dataclasses.dataclass
class TrainerContext:
    """One training job's profile and the facts the trainer rules read."""

    mesh: dict[str, int]
    topology: str | None = None
    platform: str | None = None
    ops: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    breakdown: dict[str, Any] = dataclasses.field(default_factory=dict)
    sequence_length: int | None = None
    memory: dict[str, float] | None = None
    dcn_pct: float = 0.0
    num_slices: int = 1
    compile: dict[str, Any] | None = None
    # The trainer's config / logical sharding plan, when given. Only rules a
    # build adds read it; the public ones never do.
    plan: dict[str, Any] | None = None
    notes: list[str] = dataclasses.field(default_factory=list)

    @property
    def cores_per_chip(self) -> int:
        return (mesh_topology.get_devices_per_chip(self.platform)
                if self.platform else None) or 1


def build_context(inputs: Mapping[str, Any]) -> TrainerContext:
    """A `TrainerContext` from the request's `trainer` object (paths or values)."""
    mesh = mesh_search.parse_mesh(inputs["mesh"])
    if mesh and set(mesh) <= rank_mesh_proposals.SERVING_AXES:
        raise ValueError(
            "every axis of the mesh is a serving axis (tp/dp/ep/sp/pcp/dcp/pp):"
            " that is a vLLM layout, which the vllm workload owns")
    notes: list[str] = []
    ops: list[dict[str, Any]] = []
    breakdown: dict[str, Any] = {}
    if inputs.get("ops_json"):
        ops = xprof_parsers.parse_hlo_op_profile(inputs["ops_json"])
        breakdown = collective_breakdown.summarize(
            ops, mesh, sequence_length=inputs.get("sequence_length"))
    memory = None
    if inputs.get("memory_profile"):
        memory, note = rank_mesh_proposals.memory_evidence(
            inputs["memory_profile"],
            memory_viewer_module=inputs.get("memory_viewer"))
        notes.append(note)
    num_slices = int(inputs.get("num_slices") or 1)
    dcn_pct = 0.0
    if inputs.get("dcn_pct") is not None:
        dcn_pct = float(inputs["dcn_pct"])
    elif inputs.get("megascale_stats") and num_slices > 1:
        dcn_pct, note = rank_mesh_proposals.dcn_evidence(
            inputs["megascale_stats"],
            overview_page=inputs.get("overview_page"),
            num_hosts=int(inputs.get("num_hosts") or 1))
        notes.append(note)
    compile_inputs = None
    if inputs.get("candidate_dump_dir"):
        compile_inputs = {
            "candidate_dir": inputs["candidate_dump_dir"],
            "baseline_dir": inputs.get("baseline_dump_dir"),
            "compile_log": inputs.get("compile_log") or "",
            "exit_code": int(inputs.get("compile_exit_code") or 0),
            "module": inputs.get("module"),
        }
    plan = None
    if inputs.get("trainer_plan"):
        plan = rank_mesh_proposals._load_mapping(inputs["trainer_plan"])  # pylint: disable=protected-access
    return TrainerContext(mesh=mesh,
                          topology=inputs.get("topology"),
                          platform=inputs.get("platform"),
                          ops=ops,
                          breakdown=breakdown,
                          sequence_length=inputs.get("sequence_length"),
                          memory=memory,
                          dcn_pct=dcn_pct,
                          num_slices=num_slices,
                          compile=compile_inputs,
                          plan=plan,
                          notes=notes)


def _axes_evidence(axes: str) -> Evidence:
    return Evidence(metric="axes", value=axes, detail="mesh axes to shrink")


@trainer
def t1_axis_collective_bound(t: TrainerContext) -> list[Finding]:
    group = (t.breakdown or {}).get("largest_reducible") or {}
    pct = float(group.get("pct") or 0.0)
    if pct < T1_MIN_PCT:
        return []
    axes = ",".join(group.get("exact_axes") or [group.get("axes") or ""])
    per_axis = (t.breakdown or {}).get("per_axis") or {}
    return [
        Finding(
            detector_id="T1_axis_collective_bound",
            title=
            f"{group.get('kind')} over `{group.get('axes')}` is the largest"
            " collective a mesh move can shrink",
            phase="all",
            summary=(f"{pct:.1f}% of profiled op time is {group.get('kind')}"
                     f" ({group.get('role')}) over `{group.get('axes')}`"
                     f" ({group.get('devices')} devices). Moving factors off"
                     " that axis shrinks the group; the portfolio prices each"
                     " move."),
            evidence=[
                _axes_evidence(axes),
                Evidence(metric="group_pct", value=round(pct, 2), unit="%"),
                Evidence(metric="per_axis_reducible_pct",
                         value=", ".join(f"{a}={v:.1f}%"
                                         for a, v in per_axis.items())),
                Evidence(metric="example", value=str(group.get("example"))),
            ],
            knob_changes=[],
            risk=F.Risk.PERF_ONLY,
            confidence=(F.Confidence.MEDIUM if "ambiguous" in str(
                group.get("axes")) else F.Confidence.HIGH),
            est_step_fraction_saved=pct / 100.0,
            validation="AOT-compile the move (T7 checks it landed), then run"
            " the step on hardware.",
            lever="mesh",
        )
    ]


@trainer
def t2_torus_misfit(t: TrainerContext) -> list[Finding]:
    if not t.topology:
        return []
    fit = mesh_topology.check_mesh_topology_fit(
        t.mesh, t.topology, cores_per_chip=t.cores_per_chip)
    if fit.get("fits_without_split") and fit.get("buildable"):
        return []
    if not fit.get("device_count_matches", True):
        title = "The mesh does not cover the slice"
        risk, conf = F.Risk.DIAGNOSTIC, F.Confidence.HIGH
    elif not fit.get("buildable"):
        title = "The mesh cannot be laid out on this torus"
        risk, conf = F.Risk.PERF_ONLY, F.Confidence.HIGH
    else:
        title = ("The mesh needs allow_split_physical_axes: some axes own no"
                 " whole torus dimension")
        risk, conf = F.Risk.PERF_ONLY, F.Confidence.MEDIUM
    return [
        Finding(
            detector_id="T2_torus_misfit",
            title=title,
            phase="all",
            summary=str(fit.get("reason") or title),
            evidence=[
                Evidence(metric="topology", value=t.topology),
                Evidence(metric="buildable", value=str(fit.get("buildable"))),
                Evidence(metric="fits_without_split",
                         value=str(fit.get("fits_without_split"))),
            ],
            knob_changes=[],
            risk=risk,
            confidence=conf,
            validation="Prefer a portfolio move whose mesh fits without split"
            " axes; strided rings run collectives over partial rings.",
            lever="mesh",
        )
    ]


@trainer
def t3_global_collective(t: TrainerContext) -> list[Finding]:
    glob = (t.breakdown or {}).get("global") or {}
    pct = float(glob.get("pct") or 0.0)
    if pct < T3_MIN_PCT:
        return []
    return [
        Finding(
            detector_id="T3_global_collective",
            title="All-device collectives no mesh move reduces",
            phase="all",
            summary=(
                f"{pct:.1f}% of profiled op time is collectives over every"
                " device (weight gathers / gradient reductions). A move"
                " between mesh axes does not shrink them; the logical"
                " sharding of the weights or optimizer state does."),
            evidence=[
                Evidence(metric="global_pct", value=round(pct, 2), unit="%")
            ],
            knob_changes=[],
            risk=F.Risk.DIAGNOSTIC,
            confidence=F.Confidence.MEDIUM,
            lever="logical_sharding",
        )
    ]


@trainer
def t4_dcn_exposed(t: TrainerContext) -> list[Finding]:
    if t.num_slices <= 1 or t.dcn_pct < T4_MIN_PCT:
        return []
    return [
        Finding(
            detector_id="T4_dcn_exposed",
            title="Cross-slice (DCN) time is exposed in the step",
            phase="all",
            summary=(f"{t.dcn_pct:.1f}% of the step waits on DCN across"
                     f" {t.num_slices} slices. Keep the gradient reduction on"
                     " the data / replica axis that crosses slices and every"
                     " per-layer gather inside a slice."),
            # Diagnostic only: naming `data` would argue for moves that take
            # factors off it, the opposite of keeping the reduction there.
            evidence=[
                Evidence(metric="dcn_pct", value=round(t.dcn_pct, 2),
                         unit="%"),
            ],
            knob_changes=[],
            risk=F.Risk.PERF_ONLY,
            confidence=F.Confidence.MEDIUM,
            est_step_fraction_saved=t.dcn_pct / 100.0,
            lever="mesh",
        )
    ]


@trainer
def t5_hbm_pressure(t: TrainerContext) -> list[Finding]:
    peak = (t.memory or {}).get("peak_fraction")
    if peak is None or float(peak) < T5_MIN_PEAK:
        return []
    return [
        Finding(
            detector_id="T5_hbm_pressure",
            title="Peak HBM is near capacity",
            phase="all",
            summary=(
                f"Peak HBM is {100 * float(peak):.0f}% of the device. A"
                " move that replicates more (a smaller fsdp, a larger data"
                " axis) risks OOM; the portfolio marks each move's memory"
                " fraction."),
            evidence=[
                Evidence(metric="peak_fraction", value=round(float(peak), 3))
            ],
            knob_changes=[],
            risk=F.Risk.MEMORY,
            confidence=F.Confidence.HIGH,
            lever="mesh",
        )
    ]


@trainer
def t6_mesh_mismatch(t: TrainerContext) -> list[Finding]:
    if not (t.breakdown or {}).get("mesh_mismatch"):
        return []
    return [
        Finding(
            detector_id="T6_mesh_mismatch",
            title="The profile's replica groups do not match the given mesh",
            phase="all",
            summary=(
                "Collective group sizes in the HLO do not factor into the"
                " mesh the request gave, so axis attribution is unreliable."
                " Check the mesh (and its axis order) the job ran with."),
            evidence=[Evidence(metric="mesh", value=str(t.mesh))],
            knob_changes=[],
            risk=F.Risk.DIAGNOSTIC,
            confidence=F.Confidence.HIGH,
        )
    ]


@trainer
def t7_compile_not_landed(t: TrainerContext) -> list[Finding]:
    if not t.compile:
        return []
    c = t.compile
    log = c.get("compile_log") or ""
    if log and os.path.isfile(log):
        with open(log, encoding="utf-8", errors="replace") as f:
            log = f.read()
    res = compile_verdict.decide_verdict(
        compile_passed=c.get("exit_code", 0) == 0,
        compile_log=log,
        baseline_dir=c.get("baseline_dir"),
        candidate_dir=c["candidate_dir"],
        module=c.get("module"),
    )
    if res.verdict == compile_verdict.Verdict.LANDED:
        return []
    return [
        Finding(
            detector_id="T7_compile_not_landed",
            title=f"The compiled change did not land ({res.verdict.value})",
            phase="all",
            summary=(
                f"{res.verdict.value}: {res.evidence}" +
                (f" (error class {res.error_class})" if res.error_class else
                 "") + ". Do not spend slice time on it: fix the launcher or"
                " config wiring (NO_OP) or pick the next move (DROPPED)."),
            evidence=[
                Evidence(metric="verdict", value=res.verdict.value),
                Evidence(metric="error_class",
                         value=str(res.error_class or "")),
            ],
            knob_changes=[],
            risk=F.Risk.DIAGNOSTIC,
            confidence=F.Confidence.HIGH,
        )
    ]


ALL_DETECTORS: tuple[Callable[[TrainerContext], list[Finding]], ...] = (
    t1_axis_collective_bound,
    t2_torus_misfit,
    t3_global_collective,
    t4_dcn_exposed,
    t5_hbm_pressure,
    t6_mesh_mismatch,
    t7_compile_not_landed,
)


def run(
    t: TrainerContext,
    detectors: tuple[Callable, ...] = ALL_DETECTORS
) -> tuple[list[Finding], list[str]]:
    """Runs each detector; one failure never aborts the rest."""
    out, errors = [], []
    for d in detectors:
        try:
            out.extend(d(t))
        except Exception as e:  # pylint: disable=broad-exception-caught
            errors.append(
                f"{getattr(d, '__name__', d)}: {type(e).__name__}: {e}")
    return out, errors

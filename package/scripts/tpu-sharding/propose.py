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
"""Turns analyzer findings into at most N ranked candidates to measure.

    python3 propose.py --findings <work>/findings.json \\
        --deployments <inference_work>/deployments.json \\
        --launch-recipe <inference_work>/launch_vllm.sh \\
        --points 1024:1024:128,8192:1024:128 --image <digest> \\
        --hf-config <model>/config.json --hbm-gib-per-device 94.75 \\
        [--knobs-present <work>/knobs_present.json] --max 3 \\
        [--hypotheses <work>/hypotheses.json] [--ttft-insensitive] \\
        --out <work>/candidates.json --changes-dir <work>/changes

Two kinds of candidate, each tested alone against the baseline:

- knob candidates: one per finding with a knob change the server has not
  set (env vars, vLLM flags), on the baseline mesh;
- mesh candidates: TP / DP layouts from `oss_meshes.enumerate_oss_meshes`,
  which argues for a mesh change only when the trace shows it (a
  collective-bound prefill, D7) and scores each layout at every benchmark
  point.

Each candidate gets a status: `workload_dependent` for a mesh whose
benchmark points disagree, else `unmeasured`. Every candidate is measured
on this deployment; no earlier result on another model keeps one from being
tried. Knobs the serving image does not have (`--knobs-present`, from
`knob_probe.py`) are reported, never launched.
Ranking and selection are fixed rules; nothing is chosen by a model.

`--hypotheses` adds serving changes another agent argues for (the hill-climb's
gap triage). Each is vetted as `serving_analysis/hypotheses.py` describes,
then dedup, image, gates and ranking treat it as one more candidate; one the
proposer already makes is merged into it, and `vetted_hypotheses` reports
what became of each.

Each candidate carries `serving_change`: the `env`, `vllm_args`, `tp`, `dp`,
`max_num_seqs` and `patches` of the server that runs it, already merged with
the baseline. With `--changes-dir`, each also gets
`<changes-dir>/<cand_id>/deployments.json`: the baseline manifest with the
change applied, which tpu-model-onboarding launches the way it launched the
baseline (its `env` and `vllm_patches` go into the launch recipe).

`--workload trainer --findings <work>/findings.json [--max N] --out
<work>/candidates.json` turns a trainer findings.json (analyze.py
`--workload trainer`) into mesh moves instead: the portfolio prices every
legal move, the findings decide which ones they argue for, and the
registry's trainer gates refuse what they must
(`training_mesh/trainer_optimize.py`).
"""

import argparse
import json
import os
import sys
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
# serving_analysis sits beside this script; oss_meshes in scripts/common;
# training_mesh's modules import each other bare, so its directory joins too.
for _p in (_HERE, os.path.join(_HERE, "training_mesh"),
           os.path.join(os.path.dirname(_HERE), "common")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# pylint: disable=g-import-not-at-top,wrong-import-position
import deployment  # noqa: E402
import oss_meshes  # noqa: E402
import sol_scoring  # noqa: E402
from serving_analysis import composer  # noqa: E402
from serving_analysis import gates  # noqa: E402
from serving_analysis import knobs  # noqa: E402
from serving_analysis import hypotheses as hypotheses_lib  # noqa: E402

# Baseline fields that are vLLM flags.
_FIELD_FLAGS = deployment.FIELD_FLAGS


def image_digest(image: str | None) -> str | None:
    if not image:
        return None
    return image.split("@", 1)[1] if "@" in image else image


def bench_points(bench: dict[str, Any]) -> list[dict[str, int]]:
    return [{
        "isl": i,
        "osl": o,
        "c": c
    } for i, o, c in bench.get("points") or []]


def _label(point: tuple[int, int, int]) -> str:
    isl, osl, c = point
    return oss_meshes.Point.from_dict({"isl": isl, "osl": osl, "c": c}).label


_PREFILL_PHASES = ("prefill", "prefill_or_mixed", "prefill_heavy", "mixed")


def _phase_kind(phase: str | None) -> str | None:
    """`prefill`, `decode`, `all`, or None for a finding's phase label."""
    if not phase:
        return None
    if phase == "decode" or phase.startswith("decode"):
        return "decode"
    if phase in _PREFILL_PHASES or phase.startswith("prefill"):
        return "prefill"
    return "all" if phase == "all" else None


def _window_steps(prof: dict[str, Any],
                  role: str) -> tuple[float, float | None] | None:
    """(mean step ms, mean token bucket) of one phase window's capture.

    The window decides the phase, not the segmenter's label: it labels steps
    by token bucket, so a decode window at high concurrency (or with
    speculative tokens) comes out `prefill_or_mixed`. Its `all` row is the
    window's steps; a row of the window's own kind is preferred only when it
    holds at least half of them, so a few tail steps cannot stand for it.
    """
    rows = [
        st for st in (prof.get("result") or {}).get("phase_stats") or []
        if st.get("mean_dur_ms")
    ]
    own = [st for st in rows if _phase_kind(st.get("phase")) == role]
    every = [st for st in rows if st.get("phase") == "all"]
    if own and every:
        n_own = own[0].get("n_steps_per_device") or 0
        n_all = every[0].get("n_steps_per_device") or 0
        if n_all and n_own < 0.5 * n_all:
            own = []
    pick = (own or every or [None])[0]
    if pick is None:
        return None
    return float(pick["mean_dur_ms"]), pick.get("mean_bucket")


def phase_mix(findings: dict[str, Any],
              point: tuple[int, int, int],
              dp: int = 1) -> dict[str, Any]:
    """Where the time goes at one benchmark point: prefill vs decode.

    The phased captures time each phase in its own window, so their step
    counts say nothing about the mix. The mix comes from the request shape
    instead: per engine, prefill runs ISL x C / DP tokens in steps of the
    captured prefill bucket, and decode runs OSL steps.
    """
    isl, osl, c = point
    pre_runs, dec_runs = [], []
    for prof in findings.get("profiles") or []:
        if tuple(prof.get("point") or ()) != tuple(point):
            continue
        role = prof.get("role")
        if role not in ("prefill", "decode"):
            continue
        st = _window_steps(prof, role)
        if st is None:
            continue
        dur, bucket = st
        if role == "decode":
            dec_runs.append(dur)
        elif bucket:
            pre_runs.append((dur, bucket))
    pre = ((sum(d for d, _ in pre_runs) / len(pre_runs),
            sum(b for _, b in pre_runs) / len(pre_runs)) if pre_runs else None)
    dec = sum(dec_runs) / len(dec_runs) if dec_runs else None
    if pre is None or dec is None:
        phase = "prefill" if isl >= 2 * osl else "decode"
        return {
            "phase": phase,
            "prefill_share": None,
            "basis": "input/output lengths (no captured step times)"
        }
    prefill_ms = isl * c / max(dp, 1) / pre[1] * pre[0]
    decode_ms = osl * dec
    share = prefill_ms / (prefill_ms + decode_ms)
    return {
        "phase": "prefill" if share >= 0.5 else "decode",
        "prefill_share": round(share, 3),
        "basis": "captured step times at this point"
    }


def _finding_phases(findings: dict[str, Any],
                    points: list[tuple[int, int, int]]) -> dict[str, set]:
    """Phase kinds each detector fired in, at the given points."""
    out: dict[str, set] = {}
    for prof in findings.get("profiles") or []:
        if points and tuple(prof.get("point") or ()) not in points:
            continue
        for f in (prof.get("result") or {}).get("findings") or []:
            kind = _phase_kind(f.get("phase"))
            if kind:
                out.setdefault(f.get("detector_id"), set()).add(kind)
    return out


def _set_flag(args: list[str], flag: str, value: str | None) -> list[str]:
    """`args` with `flag` set to `value` (None: a bare flag), once."""
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if a == flag or a.startswith(flag + "="):
            skip = (a == flag and i + 1 < len(args)
                    and not args[i + 1].startswith("--"))
            i += 2 if skip else 1
            continue
        out.append(a)
        i += 1
    return out + ([flag] if value is None else [flag, value])


def _drop_flag(args: list[str], flag: str) -> list[str]:
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if a == flag or a.startswith(flag + "="):
            skip = (a == flag and i + 1 < len(args)
                    and not args[i + 1].startswith("--"))
            i += 2 if skip else 1
            continue
        out.append(a)
        i += 1
    return out


def serving_change(c: composer.Candidate, bench: dict[str,
                                                      Any]) -> dict[str, Any]:
    """The server fields that run candidate `c`, merged with the baseline."""
    env = dict(bench.get("env") or {})
    env.update(c.env_set)
    args = [str(a) for a in bench.get("vllm_args") or []]
    fields: dict[str, Any] = {}
    for flag, value in c.argv_set.items():
        if flag in _FIELD_FLAGS:
            fields[_FIELD_FLAGS[flag]] = int(value)
        else:
            args = _set_flag(args, flag, str(value))
    for flag in c.argv_add_flags:
        args = _set_flag(args, flag, None)
    for flag in c.argv_remove_flags:
        args = _drop_flag(args, flag)
    if c.additional_config_set:
        args = _set_flag(args, "--additional-config",
                         json.dumps(c.additional_config_set, sort_keys=True))
    if c.mesh:
        fields.setdefault("tp", int(c.mesh.get("tp", bench.get("tp", 1))))
        fields.setdefault("dp", int(c.mesh.get("dp", bench.get("dp", 1))))
    out = {
        "env": env,
        "vllm_args": args,
        "patches": list(bench.get("patches") or [])
    }
    for key in ("tp", "dp", "max_num_seqs", "max_model_len"):
        if key in fields or bench.get(key) is not None:
            out[key] = fields.get(key, bench.get(key))
    return out


def _patch_for(name: str) -> str:
    """The package patch that adds knob `name`, or ''."""
    for k in knobs.REGISTRY.values():
        if k.name == name and k.requires_patch.endswith(".patch"):
            return k.requires_patch
    return ""


def select_kinds(
        ranked: list[tuple[int, float, dict[str, Any]]],
        max_candidates: int) -> list[tuple[int, float, dict[str, Any]]]:
    """`ranked` reordered so the first `max_candidates` hold the best of each
    kind (mesh, knob) when both exist: a run of mesh candidates cannot crowd
    out every serving setting, or the reverse."""
    ranked = list(ranked)
    for kind in ("mesh", "knob"):
        top = [r for r in ranked[:max_candidates] if r[2]["kind"] == kind]
        rest = [r for r in ranked[max_candidates:] if r[2]["kind"] == kind]
        if max_candidates > 1 and not top and rest:
            others = ranked[:max_candidates]
            last = max(i for i, r in enumerate(others) if sum(
                o[2]["kind"] == r[2]["kind"] for o in others) > 1)
            ranked.remove(rest[0])
            ranked.insert(last, rest[0])
    return ranked


def _same_change(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two serving changes set the same values; package patches that
    only make a knob exist are not part of the change."""

    def strip(sc: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in sc.items() if k != "patches"}

    return strip(a) == strip(b)


def _knobs_absent(c: composer.Candidate,
                  probe: dict[str, Any] | None,
                  strict: bool = False) -> tuple[list[str], list[str]]:
    """(knobs the image lacks and no patch adds, patches that add the rest).

    A knob the image lacks is still measurable when a package patch adds it
    and the probe did not find that the patch fails to apply. With `strict`
    (a caller's hypothesis), a name the probe never looked at counts as
    absent: only a finding's knobs are known to exist in some image.
    """
    if probe is None:
        return [], []
    present = probe.get("present") or {}
    status = probe.get("patches") or {}
    names = list(c.env_set) + [
        f for f in list(c.argv_set) + c.argv_add_flags if f not in _FIELD_FLAGS
    ]
    absent, patches = [], []
    for n in names:
        found = present.get(n)
        if found is True or (found is None and not strict):
            continue
        patch = _patch_for(n)
        if patch and status.get(os.path.basename(patch)) != "fails":
            if patch not in patches:
                patches.append(patch)
        else:
            absent.append(n)
    return absent, patches


def _kv_dtype_bytes(bench: dict[str, Any]) -> int | None:
    """1 for an fp8/int8 `--kv-cache-dtype` (the SoL sweep's KV sizing), else None."""
    flags = dict(
        deployment.split_args([str(a) for a in bench.get("vllm_args") or []]))
    kv_flag = str(flags.get("--kv-cache-dtype") or "").lower()
    return 1 if ("fp8" in kv_flag or "int8" in kv_flag) else None


def propose(findings: dict[str, Any] | None,
            bench: dict[str, Any],
            hf_config: dict[str, Any],
            hbm_gib_per_device: float,
            *,
            devices: int | None = None,
            knobs_present: dict[str, Any] | None = None,
            max_candidates: int = 3,
            target_points: list[tuple[int, int, int]] | None = None,
            target_phase: str | None = None,
            accelerator: str | None = None,
            hypotheses: list[dict[str, Any]] | None = None,
            ttft_sensitive: bool = True,
            sol_sweep: dict[str, Any] | None = None) -> dict[str, Any]:
    """The candidates.json payload.

    `target_points` default to the points the profiles were captured at (each
    regime's peak unless the user named traffic), else every point. Candidates whose findings fired in the target
    phase rank first; with no `target_phase`, it is the phase that dominates
    the target points' time (`phase_mix`).

    `hypotheses` are serving changes another agent argues for (the request's
    `hypotheses`). Each is vetted by `serving_analysis.hypotheses.vet`, then
    goes through the same dedup, image, gate and ranking steps as the
    detectors' candidates; `vetted_hypotheses` says what became of each.

    `sol_sweep` (a `sol_analyzer --e2e_sweep` report) ranks vLLM-expressible
    same-precision meshes by modeled E2E throughput (`sol_scoring`); with it,
    `findings` may be None (no events parquet).
    """
    findings = findings or {"findings": [], "profiles": []}
    served = hypotheses_lib.baseline_axes(bench)
    tp, dp = served["tp"], served["dp"]
    devices = devices or tp * dp * served["pp"] * served["pcp"]
    image = image_digest(bench.get("image"))
    points = bench_points(bench)
    meshes = sol_scoring.enumerate_with_sol(
        hf_config,
        devices=devices,
        hbm_gib=hbm_gib_per_device,
        framework="vllm_torchtpu",
        image=image,
        baseline=served,
        serving=findings,
        points=points or None,
        accelerator=accelerator,
        max_candidates=max_candidates,
        kv_dtype_bytes=_kv_dtype_bytes(bench),
        sol_sweep=sol_sweep)
    labels = [oss_meshes.Point.from_dict(p).label for p in points]
    plan = composer.compose_plan(findings,
                                 target_points=labels,
                                 oss_meshes=meshes,
                                 baseline_mesh=served)
    # Default targets: the points the profiles were captured at, which the
    # round takes at each regime's peak unless the user named traffic.
    captured = []
    for prof in findings.get("profiles") or []:
        pt = tuple(prof.get("point") or ())
        if len(pt) == 3 and pt not in captured:
            captured.append(pt)
    targets = [tuple(p) for p in target_points or []
               ] or captured or [tuple(p) for p in bench.get("points") or []]
    mixes = {_label(t): phase_mix(findings, t, dp) for t in targets}
    if target_phase:
        phases, source = {target_phase}, "requested"
    else:
        # Each target point's own dominant phase: a decode-heavy and a
        # prefill-heavy target both count, rather than one outvoting the other.
        phases = {m["phase"] for m in mixes.values() if m.get("phase")}
        source = "dominant at each target point"
    phase = (next(iter(phases))
             if len(phases) == 1 else "mixed" if phases else None)
    fired = _finding_phases(findings, targets)
    ranked, reported, seen = [], [], []
    vetted_log: dict[str, dict[str, Any]] = {}

    def consider(c: composer.Candidate,
                 hyp: hypotheses_lib.Hypothesis | None = None,
                 warnings: list[str] | None = None) -> None:
        status = ("workload_dependent" if c.mesh is not None and not c.env_set
                  and c.workload_dependent else "unmeasured")
        entry = c.to_json(0)
        entry["status"] = status
        entry["kind"] = "mesh" if c.mesh is not None else "knob"
        entry["serving_change"] = serving_change(c, bench)
        if hyp is not None:
            entry["provenance"].update({
                "source": hyp.source,
                "sources": [hyp.source],
                "hypotheses": [hyp.id],
            })
            if hyp.expected_gain_pct is not None:
                entry["expected_gain_pct"] = hyp.expected_gain_pct
            # A hypothesis the proposer already makes is one candidate with
            # both sources, not two measurements of the same change.
            same = next(
                (e for e in seen + reported
                 if _same_change(e["serving_change"], entry["serving_change"])
                 and not e.get("refused")), None)
            if same is not None:
                prov = same["provenance"]
                prov.setdefault("sources",
                                [prov.get("source") or "tpu-sharding"])
                prov["sources"] = list(
                    dict.fromkeys(prov["sources"] + [hyp.source]))
                prov["hypotheses"] = prov.get("hypotheses", []) + [hyp.id]
                vetted_log[hyp.id] = {
                    "hypothesis": hyp.id,
                    "source": hyp.source,
                    "outcome": "merged",
                    "cand_id": same["cand_id"],
                }
                return
        # One detector can fire at several target points with different
        # values (D45 / D46 block sizes per context length): give each its
        # own id so its manifest is not overwritten, and drop exact repeats.
        twin = next((e for e in seen if e["cand_id"] == entry["cand_id"]),
                    None)
        if twin is not None:
            if twin["serving_change"] == entry["serving_change"]:
                entry["reason"] = f"same change as {twin['cand_id']}"
                reported.append(entry)
                return
            n = sum(e["cand_id"].startswith(entry["cand_id"]) for e in seen)
            entry["cand_id"] = f"{entry['cand_id']}-{n + 1}"
        seen.append(entry)
        if hyp is not None:
            entry["target_phase_match"] = bool(phases and hyp.phase in phases)
        else:
            prov_findings = (entry.get("provenance")
                             or {}).get("findings") or []
            cand_phases = set().union(
                *[fired.get(fid, set()) for fid in prov_findings] or [set()])
            if "SOL_e2e_sweep" in prov_findings:
                # sol_analyzer --e2e_sweep models steady-state E2E step time
                # across both prefill and decode phases.
                cand_phases.add("all")
            entry["target_phase_match"] = bool(
                phases and (phases & cand_phases or "all" in cand_phases))
        absent, patches = _knobs_absent(c,
                                        knobs_present,
                                        strict=hyp is not None)
        if patches and not absent:
            entry["serving_change"]["patches"] += [
                p for p in patches
                if p not in entry["serving_change"]["patches"]
            ]
            entry["needs_patches"] = patches
        sc = entry["serving_change"]
        issues = gates.check(
            gates.settings_from(sc.get("env"),
                                sc.get("vllm_args") or (), sc),
            "vllm_torchtpu")
        blocked = [i for i in issues if i.severity == gates.ERROR]
        warned = [
            f"{i.rule}: {i.message}"
            for i in issues if i.severity == gates.WARNING
        ] + list(warnings or [])
        if warned:
            entry["gate_warnings"] = warned
        if absent:
            entry["reason"] = f"not in the serving image: {', '.join(absent)}"
            entry["refused"] = True
            reported.append(entry)
            if hyp is not None:
                vetted_log[hyp.id] = {
                    "hypothesis": hyp.id,
                    "source": hyp.source,
                    "outcome": "rejected",
                    "kind": "not_in_image",
                    "rule": "knobs_present",
                    "reason": entry["reason"],
                }
        elif blocked:
            entry["reason"] = "; ".join(f"gate {i.rule}: {i.message}"
                                        for i in blocked)
            entry["refused"] = True
            reported.append(entry)
            if hyp is not None:
                vetted_log[hyp.id] = {
                    "hypothesis": hyp.id,
                    "source": hyp.source,
                    "outcome": "rejected",
                    "kind": "gate",
                    "rule": blocked[0].rule,
                    "reason": entry["reason"],
                }
        else:
            phase_bucket = 0 if entry["target_phase_match"] else 1
            ranked.append((phase_bucket, -c.score, entry))

    for c in plan.candidates:
        consider(c)
    to_vet = list(hypotheses or [])
    passed, refused = hypotheses_lib.vet(to_vet,
                                         bench=bench,
                                         meshes=meshes,
                                         devices=devices,
                                         ttft_sensitive=ttft_sensitive)
    for v in passed:
        consider(v.candidate, v.hypothesis, v.warnings)
    for r in refused:
        vetted_log[r["hypothesis"]] = r
    # Candidates for the target phase first, then strictly by score. `status`
    # (`workload_dependent` vs `unmeasured`) is measurement-scope metadata, not
    # a superiority tier: a candidate that regresses at some concurrencies must
    # not outrank a higher-scoring candidate that is positive everywhere.
    ranked.sort(key=lambda x: (x[0], x[1]))
    ranked = select_kinds(ranked, max_candidates)
    chosen = [e for _, _, e in ranked[:max_candidates]]
    for rank, e in enumerate(chosen, 1):
        e["rank"] = rank
    for _, _, e in ranked[max_candidates:]:
        e["reason"] = f"beyond the first {max_candidates} candidates"
        reported.append(e)
    for e in chosen + reported:
        for hid in (e.get("provenance") or {}).get("hypotheses") or []:
            log = vetted_log.setdefault(
                hid, {
                    "hypothesis": hid,
                    "source": e["provenance"].get("source", ""),
                })
            log["cand_id"] = e["cand_id"]
            if any(e is x for x in chosen):
                log.setdefault("outcome", "candidate")
                log["rank"] = e["rank"]
            elif log.get("outcome") in (None, "merged"):
                # Merged into an entry the cap or a gate left out: nothing
                # measures it, so it is reported, not merged.
                log["outcome"] = "reported_only"
                log["reason"] = e.get("reason", "")
    for e in reported:
        e.pop("refused", None)
    notes = list(plan.notes)
    frontier = meshes.get("precision_frontier")
    if isinstance(frontier, dict) and frontier.get("note"):
        if frontier["note"] not in notes:
            notes.append(frontier["note"])
    return {
        "baseline": {
            **served,
            "devices": devices,
            "image": image,
            "points": labels,
        },
        "target": {
            "points": [_label(t) for t in targets],
            "phase": phase,
            "phase_source": source,
            "phase_mix": mixes,
        },
        "candidates":
        chosen,
        "reported_only":
        reported,
        "rejected_meshes": [{
            "label": m["label"],
            "rejected_by": m["rejected_by"]
        } for m in meshes["meshes"] if not m["feasible"]],
        "rejected":
        plan.rejected,
        "notes":
        notes,
        "prefill_collective_bound":
        meshes["prefill_collective_bound"],
        "kv_head_padding":
        meshes.get("kv_head_padding"),
        "sol_sweep_precision":
        meshes.get("sol_sweep_precision"),
        "precision_frontier":
        frontier,
        "not_argued_for":
        meshes.get("not_argued_for", []),
        "vetted_hypotheses": [
            vetted_log[str(h.get("id") or "")] for h in hypotheses or []
            if str(h.get("id") or "") in vetted_log
        ],
    }


def main_trainer(argv: list[str]) -> int:
    """`--workload trainer`: mesh moves from a trainer findings.json."""
    import trainer_optimize  # pylint: disable=g-import-not-at-top
    parser = argparse.ArgumentParser(description="Trainer mesh candidates")
    parser.add_argument("--workload", choices=("trainer", ))
    parser.add_argument("--findings", required=True)
    parser.add_argument("--max", type=int, default=3)
    parser.add_argument("--hypotheses")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    with open(args.findings, encoding="utf-8") as f:
        findings = json.load(f)
    hyps = None
    if args.hypotheses:
        with open(args.hypotheses, encoding="utf-8") as f:
            hyps = json.load(f)
        if isinstance(hyps, dict):
            hyps = hyps.get("hypotheses") or []
    payload = trainer_optimize.propose(findings, args.max, hyps)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, default=str)
    priced = (len(payload["candidates"]) + len(payload["reported_only"]) +
              len(payload["not_argued_for"]) + len(payload["rejected_meshes"]))
    print(f"Trainer mesh portfolio: {priced} moves priced,"
          f" {len(payload['candidates']) + len(payload['reported_only'])}"
          f" argued for, {len(payload['rejected_meshes'])} refused")
    for e in payload["candidates"]:
        print(f"#{e['rank']} {e['cand_id']}"
              f" ~{e.get('estimated_gain_pct')}% (modelled)"
              f" [{', '.join(e['provenance']['findings'])}]")
    if not payload["candidates"]:
        print("No candidate to launch: keep the baseline mesh.")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--workload" in argv and argv[argv.index("--workload") + 1:][:1] == [
            "trainer"
    ] or "--workload=trainer" in argv:
        return main_trainer(argv)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workload",
                        choices=("vllm", "trainer"),
                        default="vllm",
                        help="vllm (default): a served engine; trainer: see"
                        " main_trainer")
    parser.add_argument(
        "--findings",
        help=
        "findings.json from analyze.py (optional when --sol-sweep is given)")
    parser.add_argument(
        "--sol-sweep",
        help="sol_e2e_sweep.json from sol_analyzer --e2e_sweep; ranks"
        " vLLM-expressible same-precision meshes monotonically by modeled E2E"
        " throughput")
    parser.add_argument("--deployments",
                        required=True,
                        help="The baseline's deployments.json")
    parser.add_argument("--launch-recipe",
                        help="The baseline's launch_vllm.sh")
    parser.add_argument("--points",
                        required=True,
                        help="ISL:OSL:C,... the baseline was measured at")
    parser.add_argument("--image", help="The serving image's digest")
    parser.add_argument("--hf-config", required=True)
    parser.add_argument("--hbm-gib-per-device", type=float, required=True)
    parser.add_argument(
        "--accelerator",
        help="TPU type the deployment runs on (e.g. tpu7x); scopes the"
        " chip-specific mesh constraints. Without it they apply everywhere.")
    parser.add_argument("--devices",
                        type=int,
                        help="Devices one deployment gets (default TP x DP)")
    parser.add_argument("--knobs-present",
                        help="knob_probe.py output for the serving image")
    parser.add_argument("--target-points",
                        help="ISL:OSL:C,... to optimize (default: each"
                        " regime's peak point, else every point)")
    parser.add_argument("--target-phase",
                        choices=("prefill", "decode"),
                        help="Phase to optimize (default: the one that"
                        " dominates the target points)")
    parser.add_argument("--max", type=int, default=3)
    parser.add_argument(
        "--hypotheses",
        help="JSON file: the request's `hypotheses` (a list, or an object"
        " with that key), serving changes another agent argues for; each is"
        " vetted like a candidate and reported in vetted_hypotheses")
    parser.add_argument(
        "--ttft-insensitive",
        action="store_true",
        help="The request's ttft_sensitive is false: the guardrails a"
        " hypothesis passes allow changes that trade TTFT for throughput")
    parser.add_argument("--out", required=True)
    parser.add_argument("--changes-dir",
                        help="Also write each candidate's deployments.json"
                        " under <dir>/<cand_id>/")
    args = parser.parse_args(argv)
    if not args.findings and not args.sol_sweep:
        parser.error("provide at least one of --findings or --sol-sweep")
    with open(args.hf_config, encoding="utf-8") as f:
        hf_config = json.load(f)
    findings = None
    if args.findings:
        with open(args.findings, encoding="utf-8") as f:
            findings = json.load(f)
    sol_sweep = None
    if args.sol_sweep:
        with open(args.sol_sweep, encoding="utf-8") as f:
            sol_sweep = json.load(f)
    recipe = None
    if args.launch_recipe:
        with open(args.launch_recipe, encoding="utf-8") as f:
            recipe = f.read()
    dep = deployment.load(args.deployments)
    points = [
        tuple(int(x) for x in p.split(":")) for p in args.points.split(",")
        if p.strip()
    ]
    bench = deployment.baseline(dep, recipe, args.image, points)
    present = None
    if args.knobs_present:
        with open(args.knobs_present, encoding="utf-8") as f:
            present = json.load(f)
    hyps = None
    if args.hypotheses:
        with open(args.hypotheses, encoding="utf-8") as f:
            hyps = json.load(f)
        if isinstance(hyps, dict):
            hyps = hyps.get("hypotheses") or []
    payload = propose(
        findings,
        bench,
        hf_config,
        args.hbm_gib_per_device,
        devices=args.devices,
        knobs_present=present,
        max_candidates=args.max,
        target_points=[
            tuple(int(x) for x in p.split(":"))
            for p in (args.target_points or "").split(",") if p.strip()
        ] or None,
        target_phase=args.target_phase,
        accelerator=args.accelerator,
        hypotheses=hyps,
        ttft_sensitive=not args.ttft_insensitive,
        sol_sweep=sol_sweep)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, default=str)
    if args.changes_dir:
        for e in payload["candidates"]:
            d = os.path.join(args.changes_dir, str(e["cand_id"]))
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, "deployments.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "deployments": [
                            deployment.apply_change(dep, e["serving_change"],
                                                    bench)
                        ]
                    },
                    f,
                    indent=2)
            e["deployments_json"] = path
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1, default=str)
    for e in payload["candidates"]:
        print(f"#{e['rank']} {e['cand_id']} [{e['kind']}, {e['status']}]")
    for e in payload["reported_only"]:
        print(f"  reported: {e['cand_id']} ({e['reason']})")
    if not payload["candidates"]:
        print("No candidate to launch: keep the baseline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

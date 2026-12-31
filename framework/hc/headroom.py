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
"""On-the-fly roofline headroom calculation for `runtime.py hc hypothesis search`."""

from __future__ import annotations

import dataclasses
import math
import pathlib
from typing import Any, Mapping, Sequence

from framework.hc import constants, schemas

Path = pathlib.Path

LeafOp = tuple[str, str]
EndpointKey = tuple[str, str] | None
EdgeKey = tuple[EndpointKey, EndpointKey]
_ROOFLINE_ROLES = frozenset({"op", "sub", "fused", "total"})


@dataclasses.dataclass(frozen=True)
class RegimeRoofline:
    """Expanded leaf operator floors and fused-to-sub mappings for one regime."""

    regime_name: str
    leaf_floors: dict[LeafOp, float]
    expansion: dict[LeafOp, frozenset[LeafOp]]


@dataclasses.dataclass(frozen=True)
class CanonicalBlock:
    """One agent-reconciled canonical-op timing block within a regime."""

    leaves: frozenset[LeafOp]
    measured_ms: float


@dataclasses.dataclass(frozen=True)
class RelayoutBlock:
    """One agent-reconciled redundant-relayout timing block within a regime."""

    edges: frozenset[EdgeKey]
    measured_ms: float


@dataclasses.dataclass(frozen=True)
class ProfileRegime:
    """Validated regime combining `roofline_data.json` floors and reconciled `--profile` timings."""

    name: str
    step_ms: float
    weight: float
    roofline: RegimeRoofline
    canonical_blocks: tuple[CanonicalBlock, ...]
    relayout_blocks: tuple[RelayoutBlock, ...]


def _parse_passes(raw: Any, ctx: str) -> int:
    if raw is None:
        return 1
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise constants.ValidationError(
            f"{ctx}.passes must be a positive integer, got {raw!r}")
    return raw


def _build_regime_roofline(
    rname: str,
    rows: Sequence[Mapping[str, Any]],
    meta_passes: int | None,
) -> RegimeRoofline:
    leaf_floors: dict[LeafOp, float] = {}
    fused_children: dict[LeafOp, list[LeafOp]] = {}
    expansion: dict[LeafOp, frozenset[LeafOp]] = {}
    fused_keys_order: list[LeafOp] = []
    seen_passes: int | None = meta_passes

    for idx, row in enumerate(rows):
        ctx = f"Roofline Data.rows[{rname!r}][{idx}]"
        role = row.get("role")
        if not isinstance(role, str) or role not in _ROOFLINE_ROLES:
            raise constants.ValidationError(
                f"{ctx}.role must be one of {sorted(_ROOFLINE_ROLES)}, got {role!r}"
            )
        if role == "total":
            continue
        lk = schemas.require_text(row.get("layer_kind"), f"{ctx}.layer_kind")
        op = schemas.require_text(row.get("operator"), f"{ctx}.operator")
        raw_ms = row.get("layer_total_ms")
        ms = None
        if not isinstance(raw_ms, bool) and isinstance(raw_ms, (int, float)):
            try:
                ms = float(raw_ms)
            except OverflowError:
                ms = None
        if ms is None or not math.isfinite(ms) or ms < 0.0:
            raise constants.ValidationError(
                f"{ctx}.layer_total_ms must be a finite number >= 0.0")
        passes = _parse_passes(
            row.get("passes")
            if row.get("passes") is not None else meta_passes,
            ctx,
        )
        if seen_passes is not None and passes != seen_passes:
            raise constants.ValidationError(
                f"{ctx}.passes ({passes}) conflicts with regime passes ({seen_passes})"
            )
        seen_passes = passes

        key = (lk, op)
        if role == "fused":
            fused_keys_order.append(key)
            continue
        if key in leaf_floors:
            raise constants.ValidationError(
                f"Roofline Data duplicate operator {key!r} in regime {rname!r}"
            )
        # Single-pass per-PP-stage floor across layers of `lk` (`layer_total_ms` scales by 1/pp).
        leaf_floors[key] = ms / passes
        expansion[key] = frozenset({key})
        if role == "sub":
            parent = schemas.require_text(row.get("parent"), f"{ctx}.parent")
            fused_children.setdefault((lk, parent), []).append(key)

    fused_keys: set[LeafOp] = set()
    for key in fused_keys_order:
        if key in expansion:
            raise constants.ValidationError(
                f"Roofline Data duplicate/colliding fused operator {key!r} in regime {rname!r}"
            )
        kids = fused_children.get(key)
        if not kids:
            raise constants.ValidationError(
                f"Roofline Data fused operator {key!r} in regime {rname!r} has no 'sub' children"
            )
        fused_keys.add(key)
        expansion[key] = frozenset(kids)

    orphan_parents = sorted(set(fused_children) - fused_keys)
    if orphan_parents:
        raise constants.ValidationError(
            f"Roofline Data 'sub' rows in regime {rname!r} reference missing "
            f"'fused' parent(s): {orphan_parents}")
    if not leaf_floors:
        raise constants.ValidationError(
            f"Roofline Data regime {rname!r} has no leaf ('op' or 'sub') rows")

    return RegimeRoofline(
        regime_name=rname,
        leaf_floors=leaf_floors,
        expansion=expansion,
    )


def load_roofline_regimes(roofline_path: Path) -> dict[str, RegimeRoofline]:
    """Load and index regimes from a `roofline_data.json` file."""
    raw = schemas.load_json_object(roofline_path, "Roofline Data")
    raw_rows = raw.get("rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise constants.ValidationError(
            "Roofline Data.rows must be a non-empty list")

    regimes_meta = raw.get("regimes")
    if regimes_meta is not None and not isinstance(regimes_meta, Mapping):
        raise constants.ValidationError(
            "Roofline Data.regimes must be an object when present")

    by_regime: dict[str, list[Mapping[str, Any]]] = {}
    for idx, row in enumerate(raw_rows):
        if not isinstance(row, Mapping):
            raise constants.ValidationError(
                f"Roofline Data.rows[{idx}] must be an object")
        rname = schemas.require_text(row.get("regime"),
                                     f"Roofline Data.rows[{idx}].regime")
        by_regime.setdefault(rname, []).append(row)

    out: dict[str, RegimeRoofline] = {}
    for rname, rrows in by_regime.items():
        meta_passes: int | None = None
        if isinstance(regimes_meta, Mapping) and rname in regimes_meta:
            rmeta = regimes_meta[rname]
            if not isinstance(rmeta, Mapping):
                raise constants.ValidationError(
                    f"Roofline Data.regimes[{rname!r}] must be an object")
            if rmeta.get("passes") is not None:
                meta_passes = _parse_passes(
                    rmeta.get("passes"), f"Roofline Data.regimes[{rname!r}]")
        out[rname] = _build_regime_roofline(rname, rrows, meta_passes)
    return out


def _edge_key(raw_edge: Mapping[str, Any]) -> EdgeKey:
    prod, cons = raw_edge["producer"], raw_edge["consumer"]
    return (
        (str(prod["layer_kind"]),
         str(prod["operator"])) if prod is not None else None,
        (str(cons["layer_kind"]),
         str(cons["operator"])) if cons is not None else None,
    )


def load_and_validate_profile(
    profile_path: Path,
    regime_lookup: Mapping[str, RegimeRoofline],
) -> list[ProfileRegime]:
    """Parse and validate `--profile` JSON (`hc-profile.json`) against `regime_lookup`."""
    profile = schemas.validate_profile_config(
        schemas.load_json_object(profile_path, "Profile"))

    validated: list[ProfileRegime] = []
    for regime in profile["regimes"]:
        rname = str(regime["name"])
        rctx = f"Profile.regimes[{rname!r}]"
        rf_key = str(regime["roofline_regime"] or rname)
        if rf_key not in regime_lookup:
            raise constants.ValidationError(
                f"{rctx} ({rf_key!r}) did not match any regime in roofline_data.json "
                f"(available: {sorted(regime_lookup.keys())})")
        regime_rf = regime_lookup[rf_key]

        seen_leaves: set[LeafOp] = set()
        c_blocks: list[CanonicalBlock] = []
        for bidx, block in enumerate(regime["canonical_ops"]):
            expanded: set[LeafOp] = set()
            for raw_op in block["ops"]:
                op_key = (str(raw_op["layer_kind"]), str(raw_op["operator"]))
                expanded.update(regime_rf.expansion.get(op_key, {op_key}))
            overlap = seen_leaves & expanded
            if overlap:
                raise constants.ValidationError(
                    f"{rctx}.canonical_ops[{bidx}] overlaps leaf canonical op(s) "
                    f"with an earlier block in regime {rname!r}: {sorted(overlap)}"
                )
            seen_leaves.update(expanded)
            c_blocks.append(
                CanonicalBlock(leaves=frozenset(expanded),
                               measured_ms=float(block["measured_ms"])))

        seen_edges: set[EdgeKey] = set()
        e_blocks: list[RelayoutBlock] = []
        for bidx, block in enumerate(regime["relayout_edges"]):
            edge_set = frozenset(_edge_key(e) for e in block["edges"])
            if seen_edges & edge_set:
                raise constants.ValidationError(
                    f"{rctx}.relayout_edges[{bidx}] overlaps relayout edge(s) "
                    f"with an earlier block in regime {rname!r}")
            seen_edges.update(edge_set)
            e_blocks.append(
                RelayoutBlock(edges=edge_set,
                              measured_ms=float(block["measured_ms"])))

        validated.append(
            ProfileRegime(
                name=rname,
                step_ms=float(regime["step_ms"]),
                weight=float(regime["weight"]),
                roofline=regime_rf,
                canonical_blocks=tuple(c_blocks),
                relayout_blocks=tuple(e_blocks),
            ))
    return validated


def _format_regime_metrics(
    regime: ProfileRegime,
    status: constants.HeadroomStatus,
    measured_ms: float | None = None,
    floor_ms: float | None = None,
) -> dict[str, Any]:
    if (status == constants.HeadroomStatus.UNPROFILED or measured_ms is None
            or floor_ms is None):
        return {
            "regime": regime.name,
            "weight": regime.weight,
            "step_ms": regime.step_ms,
            "headroom_status": constants.HeadroomStatus.UNPROFILED.value,
            "measured_ms": None,
            "floor_ms": None,
            "gap_ms": None,
            "share_pct": None,
            "headroom_pct": None,
            "ceiling_pct": None,
        }

    gap_ms = max(0.0, measured_ms - floor_ms)
    return {
        "regime": regime.name,
        "weight": regime.weight,
        "step_ms": regime.step_ms,
        "headroom_status": status.value,
        "measured_ms": measured_ms,
        "floor_ms": floor_ms,
        "gap_ms": gap_ms,
        "share_pct": (measured_ms / regime.step_ms) * 100.0,
        "headroom_pct":
        (gap_ms / measured_ms) * 100.0 if measured_ms > 0.0 else 0.0,
        "ceiling_pct": (gap_ms / regime.step_ms) * 100.0,
    }


def _evaluate_hypothesis_in_regime(
    hyp_doc: Mapping[str, Any],
    regime: ProfileRegime,
) -> dict[str, Any]:
    scope = constants.TargetScope(hyp_doc["target_scope"])
    if scope == constants.TargetScope.STEP:
        return _format_regime_metrics(
            regime,
            constants.HeadroomStatus.EXACT,
            regime.step_ms,
            sum(regime.roofline.leaf_floors.values()),
        )

    if scope == constants.TargetScope.CANONICAL_OPS:
        target_leaves: set[LeafOp] = set()
        for raw_op in hyp_doc["target_canonical_ops"]:
            op_key = (str(raw_op["layer_kind"]), str(raw_op["operator"]))
            if op_key not in regime.roofline.expansion:
                return _format_regime_metrics(
                    regime, constants.HeadroomStatus.UNPROFILED)
            target_leaves.update(regime.roofline.expansion[op_key])

        touching = [
            b for b in regime.canonical_blocks if b.leaves & target_leaves
        ]
        covered = set().union(*(b.leaves for b in touching))
        if (not target_leaves.issubset(covered)
                or any(leaf not in regime.roofline.leaf_floors
                       for leaf in covered)):
            return _format_regime_metrics(regime,
                                          constants.HeadroomStatus.UNPROFILED)

        status = (constants.HeadroomStatus.EXACT if covered == target_leaves
                  else constants.HeadroomStatus.SUBSUMED)
        return _format_regime_metrics(
            regime,
            status,
            sum(b.measured_ms for b in touching),
            sum(regime.roofline.leaf_floors[leaf] for leaf in covered),
        )

    # scope == REDUNDANT_RELAYOUT (`floor_ms = 0.0`)
    target_edges = {_edge_key(e) for e in hyp_doc["target_relayout_edges"]}
    touching_e = [b for b in regime.relayout_blocks if b.edges & target_edges]
    covered_e = set().union(*(b.edges for b in touching_e))
    if not target_edges.issubset(covered_e):
        return _format_regime_metrics(regime,
                                      constants.HeadroomStatus.UNPROFILED)

    status = (constants.HeadroomStatus.EXACT if covered_e == target_edges else
              constants.HeadroomStatus.SUBSUMED)
    return _format_regime_metrics(regime, status,
                                  sum(b.measured_ms for b in touching_e), 0.0)


def load_profile_regimes(
    roofline_path: Path,
    profile_path: Path,
) -> list[ProfileRegime]:
    """Load and cross-validate `roofline_data.json` and `--profile` JSON."""
    return load_and_validate_profile(profile_path,
                                     load_roofline_regimes(roofline_path))


def evaluate_hypothesis_headroom(
    hyp_doc: Mapping[str, Any],
    regimes: Sequence[ProfileRegime],
) -> dict[str, Any]:
    """Compute live headroom for one hypothesis against pre-validated `regimes`."""
    per_regime = [_evaluate_hypothesis_in_regime(hyp_doc, r) for r in regimes]
    statuses = {r["headroom_status"] for r in per_regime}
    if constants.HeadroomStatus.UNPROFILED.value in statuses:
        overall = constants.HeadroomStatus.UNPROFILED.value
        e2e_ceiling: float | None = None
    else:
        overall = (constants.HeadroomStatus.SUBSUMED.value
                   if constants.HeadroomStatus.SUBSUMED.value in statuses else
                   constants.HeadroomStatus.EXACT.value)
        e2e_ceiling = sum(
            float(r["weight"]) * float(r["ceiling_pct"]) for r in per_regime)
    return {
        "headroom_status": overall,
        "e2e_ceiling_pct": e2e_ceiling,
        "regimes": per_regime,
    }

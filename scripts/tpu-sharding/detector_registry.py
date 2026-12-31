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
"""One registry of detectors and candidate gates, for every workload.

Optimize mode runs one pipeline: a profile goes through the detectors that
apply to its workload, their findings argue for changes, and the changes go
through the gates that apply to the same workload. This module is the one
place that says which detector and gate exist and which workload each
applies to:

- `vllm`: a served vLLM engine's profile. The serving detectors
  (`serving_analysis.detectors`, `catalog_detectors`, `headroom_detectors`),
  signature `(features, ctx, session_id) -> list[Finding]`.
- `trainer`: an SPMD training job's exported profile. The ICI-mesh
  detectors (`training_mesh/trainer_detectors.py`), signature `(tctx) -> list[Finding]`.

Build-time extensions (`serving_analysis/extensions/*.py`) add detectors
(`DETECTORS`) and candidate gates (`CANDIDATE_GATES`). An entry names its
workloads with `for_workloads`; an untagged detector is a serving one, as
every extension detector was before trainers joined the registry.

Applicability is the only thing that keeps serving and training apart: a
trainer profile never reaches a serving detector, so it never yields a vLLM
flag, and a vLLM profile never reaches a mesh detector.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "training_mesh")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

WORKLOADS = ("vllm", "trainer")
_DEFAULT = ("vllm", )


def for_workloads(*workloads: str) -> Callable[[Callable], Callable]:
    """Tags a detector or gate with the workloads it applies to."""
    bad = [w for w in workloads if w not in WORKLOADS]
    if bad or not workloads:
        raise ValueError(f"unknown workloads {bad or workloads}; "
                         f"known: {WORKLOADS}")

    def tag(fn: Callable) -> Callable:
        fn.workloads = tuple(workloads)
        return fn

    return tag


def workloads_of(fn: Any) -> tuple[str, ...]:
    """The workloads an entry applies to (untagged entries are serving)."""
    return tuple(getattr(fn, "workloads", _DEFAULT))


def _check(workload: str) -> None:
    if workload not in WORKLOADS:
        raise ValueError(f"unknown workload {workload!r}; known: {WORKLOADS}")


def _builtin_detectors(workload: str | None = None) -> tuple[Callable, ...]:
    """Built-in detectors; only `workload`'s when it is given.

    The serving detectors need pandas, so a trainer-only call never imports
    them (CI runs the trainer path without pandas).
    """
    # Imported here: serving_analysis.analyze imports this module.
    import trainer_detectors  # noqa: E402
    trainer = tuple(trainer_detectors.ALL_DETECTORS)
    if workload is not None and workload != "vllm":
        return trainer
    from serving_analysis import (catalog_detectors, detectors,
                                  headroom_detectors)

    serving = tuple(
        for_workloads("vllm")(d) if not hasattr(d, "workloads") else d
        for d in (detectors.ALL_DETECTORS + catalog_detectors.ALL_DETECTORS +
                  headroom_detectors.ALL_DETECTORS))
    return serving + trainer


def _extensions(attr: str) -> tuple[Any, ...]:
    from serving_analysis import extensions
    return extensions.collect(attr)


def detectors(workload: str) -> tuple[Callable, ...]:
    """Every detector that applies to `workload`, built-ins first."""
    _check(workload)
    pool = _builtin_detectors(workload) + _extensions("DETECTORS")
    return tuple(d for d in pool if workload in workloads_of(d))


def candidate_gates(workload: str) -> tuple[Callable, ...]:
    """Extension gates for `workload`'s candidates.

    A gate is `(candidate, ctx) -> (errors, notes)`: any error refuses the
    candidate, with the gate's name as the rule; notes are warnings.
    """
    _check(workload)
    gates = _extensions("CANDIDATE_GATES")
    # Only trainer candidates go through extension gates (serving candidates
    # go through gates.py): a gate not tagged for the trainer would never
    # run, so registering one is an error, not a silent no-op.
    serving = [
        getattr(g, "__name__", repr(g)) for g in gates
        if "trainer" not in workloads_of(g)
    ]
    if serving:
        raise ValueError(
            "CANDIDATE_GATES apply to trainer candidates only; tag these with"
            f" for_workloads('trainer'): {', '.join(serving)}")
    return tuple(g for g in gates if workload in workloads_of(g))


def catalog() -> list[dict[str, Any]]:
    """Name and workloads of every registered detector (for docs and tests)."""
    pool = _builtin_detectors() + _extensions("DETECTORS")
    return [{
        "name": getattr(d, "__name__", repr(d)),
        "workloads": list(workloads_of(d))
    } for d in pool]

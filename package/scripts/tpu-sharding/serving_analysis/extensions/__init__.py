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
"""Build-time extensions to the serving rules: detectors and knobs.

Every `*.py` module beside this file is imported, in name order. A module may
define either or both of:

- `DETECTORS`: detector callables. An entry applies to the workloads its
  `workloads` attribute names (`detector_registry.for_workloads`): a `vllm`
  one takes `(features, ctx, session_id)` like `detectors.ALL_DETECTORS`, a
  `trainer` one takes `(tctx)` like `training_mesh/trainer_detectors.py`.
  An untagged entry is a `vllm` detector;
- `CANDIDATE_GATES`: callables `(candidate, ctx) -> (errors, notes)`, tagged
  the same way; an error refuses the candidate (trainer candidates today);
- `KNOBS`: `knobs.Knob` entries, each with its own `framework` so it only
  applies to the serving stack it names;
- `STEP_FRAMEWORKS`: serving engines the segmenter should recognize, each
  with `name`, `detect(families, op_meta)`, `step_families(families)` and
  `phase(family, bucket)` (see `segmenter.pick_step_families`);
- `GUARDRAILS`: callables `(finding, ctx) -> (knob names to drop, notes)`
  that `guardrails.apply` runs on every finding before its own rules.

The public package ships none: this directory holds only this file. A private
build adds modules here through an overlay, so rules for a stack that is not
public never enter the public tree. A module that fails to import is an error,
never skipped silently. An extension module should be imported through this
loader (analyze.py and knobs.py do), not first on its own: knobs.py collects
KNOBS when it is imported, so a module mid-import contributes none.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any


def _modules() -> list[Any]:
    return [
        importlib.import_module(f'{__name__}.{m.name}')
        for m in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name)
        if not m.name.startswith('_') and not m.name.endswith('_test')
    ]


def collect(attr: str) -> tuple[Any, ...]:
    """Every extension module's `attr` entries, concatenated."""
    out: list[Any] = []
    for mod in _modules():
        out.extend(getattr(mod, attr, ()) or ())
    return tuple(out)

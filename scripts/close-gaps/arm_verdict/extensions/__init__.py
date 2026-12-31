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
"""Build-time extensions to `arm_verdict`.

Every `*.py` module beside this file is imported, in name order. A module may
define:

- `COMMANDS`: extra CLI subcommands, each with `name`, `help`,
  `add_arguments(parser)` and `run(args) -> int`; a name clash with a
  built-in subcommand is an error.
- `FAILURE_PATTERNS`: `lessons.FailurePattern` entries, checked before the
  built-in ones (most specific first).

The public package ships none: this directory holds only this file. A private
build adds modules here through an overlay. A module that fails to import is
an error, never skipped silently.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any


def collect(attr: str) -> tuple[Any, ...]:
    """Every extension module's `attr` entries, concatenated."""
    out: list[Any] = []
    for m in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if m.name.startswith('_') or m.name.endswith('_test'):
            continue
        mod = importlib.import_module(f'{__name__}.{m.name}')
        out.extend(getattr(mod, attr, ()) or ())
    return tuple(out)

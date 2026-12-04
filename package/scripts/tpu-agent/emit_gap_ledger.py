#!/usr/bin/env python3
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
"""SessionEnd hook: refresh E2E roofline gap closure artifacts (`json` + `md`).

Uses the shared `_hook_utils` root resolution and bounded traversal to scan the
session's run artifacts directory for `sol_e2e_gaps*.json` passes and any
hill-climb `ledger.md` statuses, refreshing `e2e_gap_closure.{json,md}` when
inputs are newer while preserving any existing `--action` annotations.

Always returns `{"decision": "allow"}` and never fails session teardown.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

_THIS_DIR = pathlib.Path(__file__).resolve().parent
_SOL_DIR = _THIS_DIR.parent / "sol_analyzer"
for _p in (str(_THIS_DIR), str(_SOL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _hook_utils  # noqa: E402


def run_hook(
    payload: dict[str, Any],
    *,
    home_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Refreshes `e2e_gap_closure.{json,md}` if gap traces exist."""
    try:
        import gap_ledger  # noqa: PLC0415
    except ImportError:
        return {"decision": "allow"}

    try:
        ctx = payload.get("context") or {}
        if not isinstance(ctx, dict):
            ctx = {}
        search_roots, workspace, _ = _hook_utils.resolve_search_roots(
            ctx, home_dir=home_dir)
        out_dirs = [r for r in search_roots if r.is_dir()]
        if search_roots and out_dirs:
            gap_ledger.refresh_run_gap_ledger(
                search_roots,
                out_dirs=out_dirs,
                workspace=workspace,
                force=False,
            )
    except Exception:  # noqa: BLE001 — never block SessionEnd teardown.
        pass
    return {"decision": "allow"}


def main() -> int:
    payload = _hook_utils.parse_hook_stdin()
    json.dump(run_hook(payload), sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

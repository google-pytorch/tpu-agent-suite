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
"""Thin hook-wiring smoke tests for the emit-sol-gap-ledger SessionEnd hook."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parents[2]
_SOL_DIR = _ROOT / "package" / "scripts" / "sol_analyzer"
if str(_SOL_DIR) not in sys.path:
    sys.path.insert(0, str(_SOL_DIR))

import fixtures_for_test as fx  # noqa: E402

_HOOK = _ROOT / "package" / "scripts" / "tpu-agent" / "emit_gap_ledger.py"
_spec = importlib.util.spec_from_file_location("emit_gap_ledger", _HOOK)
assert _spec is not None and _spec.loader is not None
hook = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hook)


class TestEmitGapLedgerHook(unittest.TestCase):

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        self.ws = self.root / "ws"
        self.home.mkdir()
        self.ws.mkdir()
        self.run_id = "20261201T000000Z-gaptest"
        self.artifacts = (self.home / ".tpu-agent-suite" / "runs" /
                          self.run_id / "artifacts")
        self.artifacts.mkdir(parents=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_noop_without_gap_traces_still_allows(self) -> None:
        res = hook.run_hook(
            {"context": {
                "run_id": self.run_id,
                "workspace": str(self.ws)
            }},
            home_dir=self.home,
        )
        self.assertEqual(res, {"decision": "allow"})
        self.assertFalse((self.artifacts / "e2e_gap_closure.json").exists())

    def test_wires_workspace_current_run_id_to_refresh(self) -> None:
        active = self.ws / ".tpu-agent-suite" / "current_run_id"
        active.parent.mkdir(parents=True)
        active.write_text(self.run_id + "\n", encoding="utf-8")
        d0 = self.artifacts / "tpu-diagnostics" / "sol"
        d0.mkdir(parents=True)
        (d0 / "sol_e2e_gaps.json").write_text(
            json.dumps(
                fx.make_gap_payload(
                    sharding="TP4xDP2",
                    t_avg_measured_ms=36.0,
                    t_avg_sol_ms=24.0,
                    predicted_e2e_tps=3500.0,
                    current_sol_tps=5300.0,
                    target_sol_tps=12000.0,
                    gaps=[("gdn_prefill", 1.8, 5.0)],
                )),
            encoding="utf-8",
        )
        res = hook.run_hook({"context": {
            "workspace": str(self.ws)
        }},
                            home_dir=self.home)
        self.assertEqual(res, {"decision": "allow"})
        self.assertTrue((self.artifacts / "e2e_gap_closure.json").is_file())
        self.assertTrue((self.artifacts / "e2e_gap_closure.md").is_file())

    def test_main_handles_malformed_and_non_dict_stdin(self) -> None:
        for raw_in in ("not-json{", "[]", ""):
            stdout = io.StringIO()
            with mock.patch.object(sys, "stdin", io.StringIO(raw_in)):
                with mock.patch.object(sys, "stdout", stdout):
                    rc = hook.main()
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(stdout.getvalue()),
                             {"decision": "allow"})


if __name__ == "__main__":
    unittest.main()

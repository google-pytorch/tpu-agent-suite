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
"""Tests for eval/run.py's optional hook for earlier HC results.

The hook stages earlier HC results; in a checkout without google/ (the
public export) it is a no-op, and run.py runs as with the flag off.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from eval.staging import StagingResult

_RUN_PY_PATH = Path(__file__).resolve().parent.parent / "run.py"
if "eval_run" in sys.modules:
    _RUN_MOD = sys.modules["eval_run"]
else:
    _SPEC = importlib.util.spec_from_file_location("eval_run", _RUN_PY_PATH)
    assert _SPEC and _SPEC.loader
    _RUN_MOD = importlib.util.module_from_spec(_SPEC)
    sys.modules["eval_run"] = _RUN_MOD
    _SPEC.loader.exec_module(_RUN_MOD)


class NoHcResultsHookTest(unittest.TestCase):
    """Without google/, run.py runs as if the flag were off."""

    def setUp(self):
        # As the public export has it: no google.eval.
        with patch.dict(sys.modules, {"google.eval": None}):
            self.assertIsNone(_RUN_MOD.hc_results_hook.__wrapped__())
        hook = patch.object(_RUN_MOD, "hc_results_hook", return_value=None)
        hook.start()
        self.addCleanup(hook.stop)
        env = patch.dict(os.environ, {"EVAL_HC_RESULTS": "1"})
        env.start()
        self.addCleanup(env.stop)

    def test_the_job_name_and_mounts_are_the_flag_off_ones(self):
        args = Mock(job_name=None, run_label="nightly")
        cfg = {
            "agents": [{
                "name": "claude-code",
                "env": {
                    "AGENT_PERSONA": ""
                }
            }],
            "environment": {
                "mounts": []
            },
            "tasks": []
        }
        with patch.object(_RUN_MOD, "resolve_target_slug",
                          return_value="onboard-hillclimb-glm"), \
                patch.object(_RUN_MOD, "resolve_sut_slug",
                             return_value="cc-agent-suite"), \
                patch.object(_RUN_MOD, "resolve_accelerator_slug",
                             return_value=""):
            name = _RUN_MOD.generate_job_name(cfg,
                                              Path("/tmp/agent-suite.yaml"),
                                              args,
                                              timestamp="20261215-000000")
        self.assertNotIn("hcr", name)
        result = StagingResult(
            staged_root=Path("/tmp/staged_root"),
            staged_workspace=Path("/tmp/staged_root/workspace"),
            staged_dist=Path("/tmp/staged_root/claude-code/pkg"),
            central_pkg_dir=Path("/tmp/central"),
            is_empty=False,
        )
        with patch.object(_RUN_MOD,
                          "stage_composite_package",
                          return_value=result):
            updates = _RUN_MOD.stage_package_if_needed(
                cfg, Path("/tmp/agent-suite.yaml"))
        self.assertNotIn("HC_RESULTS_DIR", updates.env)
        self.assertFalse(
            any(m.get("target") == "/opt/hc-results" for m in updates.mounts))


if __name__ == "__main__":
    unittest.main()

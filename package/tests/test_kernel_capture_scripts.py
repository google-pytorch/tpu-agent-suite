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
"""Runs the kernel capture, harness generator, and replay gate script tests.

These suites live under package/scripts/ as *_test.py in directories that are
not importable packages, so `make test-package` (and CI presubmit) does not
discover them directly. This module loads each one by path so CI runs them.
"""

import importlib.util
import unittest
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
_SUITES = (
    ("common_vllm_patches_kernel_capture_test",
     "common/vllm_patches/kernel_capture_test.py"),
    ("tpu_pallas_gen_kernel_harness_test",
     "tpu-pallas/gen_kernel_harness_test.py"),
    ("tpu_pallas_kernel_replay_gate_test",
     "tpu-pallas/kernel_replay_gate_test.py"),
)


def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_tests(loader, tests, pattern):
    """Adds every test case of each script suite in `_SUITES`."""
    del pattern
    for name, rel in _SUITES:
        tests.addTests(
            loader.loadTestsFromModule(
                _load_script_module(name, _SCRIPTS / rel)))
    return tests


if __name__ == "__main__":
    unittest.main()

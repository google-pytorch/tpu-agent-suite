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
"""Unit tests for the analytic_roofline engine and CLI."""

from __future__ import annotations

import importlib
import pathlib
import sys
from types import ModuleType

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
ROOFLINE_SCRIPTS_DIR = (REPO_ROOT / "package" / "scripts" /
                        "tpu-train-roofline").resolve()

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class RooflineImportGuard:
    """Snapshots and restores sys.path and sys.modules around a test module."""

    def __init__(self) -> None:
        self._saved_path: list[str] = []
        self._saved_modules: dict[str, ModuleType] = {}

    def enter(self, *module_names: str) -> tuple[ModuleType, ...]:
        self._saved_path = list(sys.path)
        self._saved_modules = dict(sys.modules)
        scripts_str = str(ROOFLINE_SCRIPTS_DIR)
        try:
            if scripts_str not in sys.path:
                sys.path.insert(0, scripts_str)
            return tuple(
                importlib.import_module(name) for name in module_names)
        except Exception:
            self.exit()
            raise

    def exit(self) -> None:
        sys.path[:] = self._saved_path
        for mod_name in list(sys.modules.keys()):
            if mod_name not in self._saved_modules:
                mod = sys.modules.get(mod_name)
                mod_file = getattr(mod, "__file__", None)
                if mod_file is not None and pathlib.Path(mod_file).resolve(
                ).is_relative_to(ROOFLINE_SCRIPTS_DIR):
                    sys.modules.pop(mod_name, None)
        for mod_name, prev_mod in self._saved_modules.items():
            if sys.modules.get(mod_name) is not prev_mod:
                sys.modules[mod_name] = prev_mod

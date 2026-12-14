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
"""Dynamic component discovery and loader for scripts/tpu-train-roofline/components/."""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path
from types import ModuleType
from typing import Any

from core.types import ComponentContext, ComponentOutput

COMPONENTS_DIR = Path(__file__).parent.parent / "components"
_CANONICAL_COMPONENT_ID_RE = re.compile(r"^[a-z0-9_]+/[a-z0-9_]+$")
_BARE_COMPONENT_ID_RE = re.compile(r"^[a-z0-9_]+$")


class ComponentNotFoundError(LookupError):
    """Raised when a requested component ID cannot be found in scripts/tpu-train-roofline/components/."""


def list_available_components() -> list[str]:
    """Returns a sorted list of all canonical component IDs (e.g., 'attention/mla')."""
    found: list[str] = []
    if not COMPONENTS_DIR.is_dir():
        return found
    for py_file in sorted(COMPONENTS_DIR.rglob("*.py")):
        if py_file.name.startswith("__"):
            continue
        rel = py_file.relative_to(COMPONENTS_DIR).with_suffix("").as_posix()
        found.append(rel)
    return found


def resolve_component_path(component_id: str) -> Path:
    """Resolves a component identifier (e.g., 'attention/mla' or 'mla') strictly inside COMPONENTS_DIR."""
    cleaned = component_id.strip().removesuffix(".py")
    components_root = COMPONENTS_DIR.resolve()

    if _CANONICAL_COMPONENT_ID_RE.fullmatch(cleaned):
        direct = (components_root / f"{cleaned}.py").resolve()
        if not direct.is_relative_to(components_root):
            raise ValueError(
                f"Component '{component_id}' escapes {components_root}")
        if direct.is_file():
            return direct
        raise ComponentNotFoundError(
            f"Component '{component_id}' not found under {COMPONENTS_DIR}")

    if _BARE_COMPONENT_ID_RE.fullmatch(cleaned):
        matches = [
            p.resolve() for p in components_root.rglob(f"{cleaned}.py")
            if not p.name.startswith("__")
            and p.resolve().is_relative_to(components_root)
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            opts = [
                m.relative_to(components_root).with_suffix("").as_posix()
                for m in matches
            ]
            raise ComponentNotFoundError(
                f"Ambiguous component name '{component_id}'; matches: {opts}")
        raise ComponentNotFoundError(
            f"Component '{component_id}' not found under {COMPONENTS_DIR}")

    raise ValueError(
        f"Invalid component identifier '{component_id}'; expected"
        " '<category>/<name>' under scripts/tpu-train-roofline/components/.")


_MODULE_CACHE: dict[Path, ModuleType] = {}
_PKG_ROOT = (__package__ or "analytic_roofline.core").rsplit(".", 1)[0]


def load_component_module(component_id: str) -> ModuleType:
    """Loads and caches the Python module for ``component_id``."""
    path = resolve_component_path(component_id)
    if path in _MODULE_CACHE:
        return _MODULE_CACHE[path]

    components_root = COMPONENTS_DIR.resolve()
    if not path.is_relative_to(components_root):
        raise ValueError(f"Component path {path} escapes {components_root}")
    rel_id = (
        path.relative_to(components_root).with_suffix("").as_posix().replace(
            "/", "."))
    mod_name = f"{_PKG_ROOT}.components.{rel_id}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ComponentNotFoundError(f"Could not load module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _MODULE_CACHE[path] = module
    return module


def inspect_component_metadata(component_id: str) -> dict[str, Any]:
    """Returns structured documentation, accepted `params`, and symbols for ``component_id``."""
    path = resolve_component_path(component_id)
    module = load_component_module(component_id)
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    doc = (ast.get_docstring(tree) or "").strip()
    params_info: dict[str, Any] = {}
    symbols_used: set[str] = set()

    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "param" and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)):
            pname = node.args[0].value
            default_repr = None
            if len(node.args) >= 2:
                try:
                    default_repr = ast.literal_eval(node.args[1])
                except (ValueError, SyntaxError):
                    default_repr = ast.unparse(node.args[1])
            params_info.setdefault(pname, default_repr)
        elif (isinstance(node, ast.Subscript)
              and isinstance(node.value, ast.Attribute)
              and node.value.attr == "symbols"
              and isinstance(node.slice, ast.Constant)
              and isinstance(node.slice.value, str)):
            symbols_used.add(node.slice.value)
        elif (isinstance(node, ast.Call)
              and isinstance(node.func, ast.Attribute)
              and node.func.attr == "get"
              and isinstance(node.func.value, ast.Attribute)
              and node.func.value.attr == "symbols" and node.args
              and isinstance(node.args[0], ast.Constant)
              and isinstance(node.args[0].value, str)):
            symbols_used.add(node.args[0].value)

    canonical_id = getattr(
        module,
        "COMPONENT_ID",
        path.relative_to(COMPONENTS_DIR).with_suffix("").as_posix()
        if path.is_relative_to(COMPONENTS_DIR) else str(path),
    )
    return {
        "component": str(canonical_id),
        "category": str(getattr(module, "DEFAULT_CATEGORY", "Component")),
        "description": doc,
        "params": params_info,
        "symbols_referenced": sorted(symbols_used),
    }


def list_components_catalog() -> list[dict[str, Any]]:
    """Returns metadata summaries for all built-in analytic_roofline components."""
    return [
        inspect_component_metadata(cid) for cid in list_available_components()
    ]


def invoke_component(component_id: str,
                     ctx: ComponentContext) -> ComponentOutput:
    """Loads ``component_id`` and executes its ``compute_component(ctx)`` entrypoint."""
    module = load_component_module(component_id)
    if hasattr(module, "compute_component"):
        out: ComponentOutput = module.compute_component(ctx)
        return out
    fn_name = f"compute_{ctx.regime}"
    if hasattr(module, fn_name):
        out_regime: ComponentOutput = getattr(module, fn_name)(ctx)
        return out_regime
    raise AttributeError(
        f"Component '{component_id}' must define 'compute_component(ctx)' or"
        f" '{fn_name}(ctx)'")

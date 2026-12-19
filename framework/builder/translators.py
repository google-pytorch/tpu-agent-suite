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
"""Turns a package into the files one harness needs.

Every harness wants agents and skills in its own format: Claude Code takes
Markdown agent files, Codex takes TOML, and Antigravity has its own layout.
Each harness's `build.py` writes that format
(`HarnessBuild.translate`); `translate()` runs it, then adds the runtime
files, install plan and build metadata, which are the same for every harness.
"""

from __future__ import annotations

import pathlib
import shutil
from typing import Any, Sequence

from framework import harnesses, jsonio, utils
from framework.builder import (dist_assets, hook_config, output_checks,
                               package_checks, package_loader)

Path = pathlib.Path


def translate(
    package_dir: Path,
    harness: str,
    output: Path,
    include_internal: bool = False,
    allow_extra_fields: bool = False,
    skills: Sequence[str] | None = None,
    manifest_name: str = package_loader.DEFAULT_MANIFEST,
) -> None:
    """Translate a package into a target harness distribution."""
    manifest = package_loader.load_package(
        package_dir,
        allow_extra_fields=allow_extra_fields,
        skills=skills,
        manifest=manifest_name)
    target = package_loader.target_for(manifest, harness)

    if output.exists():
        marker = output / "tpu-agent-suite-build.json"
        if not marker.is_file() or not jsonio.load_json(marker).get(
                "generated"):
            raise utils.TpuAgentSuiteError(
                f"refusing to replace non-generated output directory: {output}"
            )
        shutil.rmtree(output)

    output.mkdir(parents=True)

    harnesses.require(harness).build.translate(package_dir, output, manifest,
                                               target, include_internal)
    jsonio.write_json(
        output / "tpu-agent-suite-install.json",
        dist_assets.build_install_plan(package_dir, manifest, target, harness),
    )

    dist_assets.copy_runtime_assets(package_dir, output, manifest, harness)
    dist_assets.emit_distribution_requirements(package_dir, output, manifest)

    agents_by_name = package_loader.get_manifest_agent_map(manifest)
    contracts = {
        name: {
            "accepts": a.get("accepts", ""),
            "produces": a.get("produces", ""),
        }
        for name, a in agents_by_name.items()
    }

    # The graph the build walked, published so the delegate hook can check
    # each delegation against it at runtime; `roots` is what the main session
    # may call when no skill is active.
    delegation = {
        "graph": {
            name: list(node.get("delegates", []))
            for name, node in package_checks.delegation_nodes(
                manifest.get("skills", []), agents_by_name).items()
        },
        "roots": package_checks.root_delegates(manifest.get("skills", [])),
        "max_depth": package_checks.MAX_DELEGATION_DEPTH,
    }

    build_doc: dict[str, Any] = {
        "version":
        manifest.get("version", utils.TPU_AGENT_SUITE_VERSION),
        "source":
        manifest["name"],
        "compatibility_target":
        target["name"],
        "harness":
        harness,
        "version_range":
        target["versions"],
        "include_internal":
        include_internal,
        "contracts":
        contracts,
        "delegation":
        delegation,
        "skill_allowed_tools":
        hook_config.hook_allowed_skill_tools(manifest, harness),
        "agent_tools": {
            agent["name"]: list(agent.get("tools", []))
            for agent in manifest["agents"]
        },
        "generated":
        True,
    }
    if "hillclimber" in manifest:
        build_doc["hillclimber"] = manifest["hillclimber"]
    jsonio.write_json(output / "tpu-agent-suite-build.json", build_doc)

    dist_assets.bundle_standalone_distribution(output, manifest, harness)
    output_checks.check_emitted_output(output, manifest)

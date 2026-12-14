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
"""Call specification dataclasses and JSON schema validation for the analytic_roofline engine."""

from __future__ import annotations

import dataclasses
import json
import os
from typing import Any

import jsonschema

_PKG_SCHEMAS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "schemas"))
DEFAULT_CALL_SPEC_SCHEMA_PATH = os.path.join(_PKG_SCHEMAS_DIR,
                                             "roofline-call-spec.json")
DEFAULT_ROOFLINE_SCHEMA_PATH = os.path.join(_PKG_SCHEMAS_DIR,
                                            "roofline-output.json")
DEFAULT_SCHEMA_PATH = DEFAULT_CALL_SPEC_SCHEMA_PATH

CALL_SPEC_CANDIDATE_FILENAMES = (
    "roofline_call_spec.json",
    "call_spec.json",
)


def resolve_call_spec_path(
    spec_path: str | os.PathLike[str] | None = None,
    search_dir: str | os.PathLike[str] | None = None,
) -> str:
    """Resolves a call spec file path, auto-detecting candidate filenames if omitted."""
    if spec_path is not None:
        p_str = os.fspath(spec_path)
        if os.path.isfile(p_str):
            return p_str
        if os.path.isdir(p_str):
            for fname in CALL_SPEC_CANDIDATE_FILENAMES:
                candidate = os.path.join(p_str, fname)
                if os.path.isfile(candidate):
                    return candidate
        return p_str

    base_dir = os.fspath(search_dir) if search_dir is not None else os.getcwd()
    for fname in CALL_SPEC_CANDIDATE_FILENAMES:
        candidate = os.path.join(base_dir, fname)
        if os.path.isfile(candidate):
            return candidate
    return os.path.join(base_dir, "roofline_call_spec.json")


@dataclasses.dataclass
class CallSpecMetadata:
    """Provenance metadata for a roofline call specification."""

    model_blocks: str | None = None
    model_blocks_path: str | None = None
    exec_config_path: str | None = None
    hardware_config_path: str | None = None
    evidence_files: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class RooflineCallSpec:
    """Structured representation of a roofline call specification."""

    model: str
    hardware: str | None = None
    regime: str = "decode"
    parallelism: dict[str, Any] = dataclasses.field(default_factory=dict)
    tpu: dict[str, Any] | None = None
    device_granularity: str | None = None
    model_overrides: dict[str, Any] = dataclasses.field(default_factory=dict)
    hw_overrides: dict[str, Any] = dataclasses.field(default_factory=dict)
    serving_config: dict[str, Any] | None = None
    training_config: dict[str, Any] | None = None
    components: list[dict[str, Any]] | None = None
    additional_components: list[dict[str, Any]] | None = None
    parallelism_candidates: list[dict[str, Any]] | str | None = None
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)
    backend: str | None = None
    backend_options: dict[str, Any] = dataclasses.field(default_factory=dict)
    fusion_groups: list[dict[str, Any]] | None = None
    fusion_policy: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Converts the dataclass instance to a JSON-serializable dictionary."""
        result: dict[str, Any] = {
            "model": self.model,
            "model_overrides": dict(self.model_overrides or {}),
            "hw_overrides": dict(self.hw_overrides or {}),
            "regime": self.regime,
            "parallelism": dict(self.parallelism or {}),
        }
        if self.hardware is not None:
            result["hardware"] = self.hardware
        if self.tpu is not None:
            result["tpu"] = dict(self.tpu)
        if self.device_granularity is not None:
            result["device_granularity"] = self.device_granularity
        if self.components is not None:
            result["components"] = list(self.components)
        if self.additional_components is not None:
            result["additional_components"] = list(self.additional_components)
        if self.parallelism_candidates is not None:
            result["parallelism_candidates"] = (
                self.parallelism_candidates if isinstance(
                    self.parallelism_candidates, str) else list(
                        self.parallelism_candidates))
        if self.backend is not None:
            result["backend"] = self.backend
        if self.backend_options:
            result["backend_options"] = dict(self.backend_options)
        if self.serving_config is not None:
            result["serving_config"] = dict(self.serving_config)
        if self.training_config is not None:
            result["training_config"] = dict(self.training_config)
        if self.metadata:
            result["metadata"] = dict(self.metadata)
        if self.fusion_groups is not None:
            result["fusion_groups"] = list(self.fusion_groups)
        if self.fusion_policy is not None:
            result["fusion_policy"] = dict(self.fusion_policy)
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RooflineCallSpec:
        """Instantiates a RooflineCallSpec from a dictionary."""
        return cls(
            model=data["model"],
            hardware=data.get("hardware"),
            regime=data["regime"],
            parallelism=dict(data.get("parallelism") or {}),
            tpu=(dict(data["tpu"]) if data.get("tpu") is not None else None),
            device_granularity=data.get("device_granularity"),
            model_overrides=dict(data.get("model_overrides") or {}),
            hw_overrides=dict(data.get("hw_overrides") or {}),
            serving_config=(dict(data["serving_config"]) if
                            data.get("serving_config") is not None else None),
            training_config=(dict(data["training_config"])
                             if data.get("training_config") is not None else
                             None),
            components=(list(data["components"])
                        if data.get("components") is not None else None),
            additional_components=(list(data["additional_components"])
                                   if data.get("additional_components")
                                   is not None else None),
            parallelism_candidates=(
                data["parallelism_candidates"] if isinstance(
                    data.get("parallelism_candidates"), str) else
                (list(data["parallelism_candidates"])
                 if data.get("parallelism_candidates") is not None else None)),
            metadata=dict(data.get("metadata") or {}),
            backend=data.get("backend"),
            backend_options=dict(data.get("backend_options") or {}),
            fusion_groups=(list(data["fusion_groups"])
                           if data.get("fusion_groups") is not None else None),
            fusion_policy=(dict(data["fusion_policy"])
                           if data.get("fusion_policy") is not None else None),
        )

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __contains__(self, key: str) -> bool:
        return key in self.to_dict()


class CallSpecDict(dict):
    """Dictionary subclass with attribute access for call specification fields."""

    def __getattr__(self, name: str) -> Any:
        if name in self:
            return self[name]
        if name in (
                "model_overrides",
                "hw_overrides",
                "metadata",
                "backend_options",
        ):
            return {}
        if name in (
                "hardware",
                "tpu",
                "device_granularity",
                "serving_config",
                "training_config",
                "components",
                "additional_components",
                "parallelism_candidates",
                "backend",
                "fusion_groups",
                "fusion_policy",
        ):
            return None
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'")

    def to_dataclass(self) -> RooflineCallSpec:
        """Converts this dictionary into a RooflineCallSpec dataclass."""
        return RooflineCallSpec.from_dict(self)


def load_schema(schema_path: str | None = None) -> dict[str, Any]:
    """Loads the call specification JSON schema."""
    target_path = schema_path or DEFAULT_SCHEMA_PATH
    with open(target_path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_call_spec(
    spec_dict: dict[str, Any],
    schema_path: str | None = None,
) -> None:
    """Validates a call specification dictionary against roofline_call_spec_schema.json.

    Args:
      spec_dict: Dictionary representing the roofline call specification.
      schema_path: Optional override path to the JSON schema file.

    Raises:
      jsonschema.ValidationError: If the specification fails schema validation.
    """
    schema = load_schema(schema_path)
    jsonschema.validate(instance=spec_dict, schema=schema)


def load_and_validate_call_spec(
    path_or_dict: str | os.PathLike[str] | dict[str, Any] | RooflineCallSpec,
    schema_path: str | None = None,
) -> CallSpecDict:
    """Loads and validates a roofline call specification from a path or dict.

    Args:
      path_or_dict: File path (str or PathLike) to a JSON file, a JSON string, a
        dictionary, or a RooflineCallSpec instance.
      schema_path: Optional override path to the call spec JSON schema.

    Returns:
      A validated CallSpecDict supporting both dict key indexing and attribute
      access.

    Raises:
      jsonschema.ValidationError: If the specification does not conform to the
        schema.
      FileNotFoundError: If a file path is provided and does not exist.
      ValueError: If the input type is unsupported.
    """
    if isinstance(path_or_dict, RooflineCallSpec):
        raw_dict = path_or_dict.to_dict()
    elif isinstance(path_or_dict, dict):
        raw_dict = dict(path_or_dict)
    elif isinstance(path_or_dict, (str, os.PathLike)):
        path_str = os.fspath(path_or_dict)
        if path_str.strip().startswith("{"):
            raw_dict = json.loads(path_str)
        else:
            with open(path_str, "r", encoding="utf-8") as f:
                raw_dict = json.load(f)
    else:
        raise ValueError(
            "Unsupported input type for load_and_validate_call_spec: "
            f"{type(path_or_dict).__name__}")

    validate_call_spec(raw_dict, schema_path=schema_path)
    return CallSpecDict(raw_dict)

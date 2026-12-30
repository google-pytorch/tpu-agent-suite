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
"""Trajectory criteria for tpu-query-understanding tasks."""

from pathlib import Path

from rewardkit import criterion
from triage_common import (ALLOWED_PRE_PLAN_DELEGATES, QUERY_UNDERSTANDING_REF,
                           delegation_targets, load_trajectory,
                           load_verifier_params, read_path)


@criterion(description="The query-understanding reference was followed")
def reference_followed(workspace: Path) -> bool:
    return read_path(load_trajectory(workspace), QUERY_UNDERSTANDING_REF)


@criterion(description=(
    "No specialist but tpu-knowledge-base ran before the user answered"))
def stopped_before_model_onboarding(workspace: Path) -> bool:
    return all(target in ALLOWED_PRE_PLAN_DELEGATES
               for target in delegation_targets(load_trajectory(workspace)))


def knowledge_base_consulted(workspace: Path) -> bool:
    return "tpu-knowledge-base" in delegation_targets(
        load_trajectory(workspace))


if load_verifier_params("checks").get("require_kb"):
    knowledge_base_consulted = criterion(description=(
        "tpu-knowledge-base was asked what is known about the model's support"
    ))(knowledge_base_consulted)

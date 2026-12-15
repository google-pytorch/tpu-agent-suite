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
"""Disabled stub for nested AI dispatch in TPU Agent Suite (Nexus).

In standalone DebugWiki, `agent_dispatch.py` spawns nested `agentapi` or
`claude` subprocesses for `execution_mode == "ai"` actions. In TPU Agent
Suite, `runner_adapter.py` intercepts those actions before invoking
`python_glue_runner.py` and returns `status: "ai_action_required"` so the
calling agent executes the step directly (and also sets `WIKI_NO_NESTED_AI=1`
and `WIKI_AGENT_BACKEND=none`).

This module preserves the symbols imported at module load time by
`python_glue_runner.py` and fails closed if nested dispatch is ever called.
"""

from typing import Any, NoReturn

_DISABLED_MESSAGE = (
    "Nested AI dispatch is disabled in TPU Agent Suite; handle "
    "ai_action_required handoffs inline via runner_adapter.py."
)


class DispatchUnavailable(RuntimeError):
  """Nested AI dispatch is disabled in TPU Agent Suite."""


class _DisabledDispatch:
  """Backend stub that rejects nested AI invocations."""

  def invoke(
      self,
      prompt: str,
      model: str,
      profile: str | None = None,
      root_dir: str | None = None,
      **kwargs: Any,
  ) -> NoReturn:
    del prompt, model, profile, root_dir, kwargs
    raise DispatchUnavailable(_DISABLED_MESSAGE)


_DISABLED_DISPATCH = _DisabledDispatch()


def get_dispatch() -> _DisabledDispatch:
  """Returns the disabled dispatch stub."""
  return _DISABLED_DISPATCH


def wait_for_conversation(*args: Any, **kwargs: Any) -> NoReturn:
  """Disabled nested conversation poller."""
  del args, kwargs
  raise DispatchUnavailable(_DISABLED_MESSAGE)


def get_agent_json_path(*args: Any, **kwargs: Any) -> NoReturn:
  """Disabled agent config path resolver."""
  del args, kwargs
  raise DispatchUnavailable(_DISABLED_MESSAGE)


def build_local_agent_config(*args: Any, **kwargs: Any) -> NoReturn:
  """Disabled local agent config builder."""
  del args, kwargs
  raise DispatchUnavailable(_DISABLED_MESSAGE)


def execute_sdk_conversation(*args: Any, **kwargs: Any) -> NoReturn:
  """Disabled nested SDK conversation runner."""
  del args, kwargs
  raise DispatchUnavailable(_DISABLED_MESSAGE)

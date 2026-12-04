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
"""Which agent owns a serving change: the mesh or the serving settings.

One engine (propose.py) serves two agents. tpu-optimization-proposer owns the
layout, tpu-serving-tuning owns everything else the server is launched with.
The split is one fixed rule: a change is `mesh` when it moves a parallel axis
-- TP / DP / EP / PP / DCP / PCP, a flag that only means something with one of
them (the EP weight filter, the context-parallel KV interleave), or the
`sharding` block of vLLM-TPU's additional config -- and `serving` otherwise:
batching, scheduling, KV cache, attention backend, speculative decoding and
every env var.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import oss_meshes

SCOPES = ('mesh', 'serving', 'all')

# vLLM flags that set or only qualify a parallel axis.
MESH_FLAGS = frozenset({
    oss_meshes.FLAG_TP,
    oss_meshes.FLAG_DP,
    oss_meshes.FLAG_PP,
    oss_meshes.FLAG_DCP,
    oss_meshes.FLAG_PCP,
    oss_meshes.FLAG_EP,
    '--enable-ep-weight-filter',
    '--cp-kv-cache-interleave-size',
    '--dcp-kv-cache-interleave-size',
})
# The additional-config block that holds vLLM-TPU's sharding strategy.
MESH_CONFIG_KEYS = frozenset({'sharding'})


def _flag(arg: str) -> str:
    return str(arg).split('=', 1)[0]


def of_change(*,
              mesh: Mapping[str, Any] | None = None,
              flags: Iterable[str] = (),
              additional_config: Mapping[str, Any] | None = None,
              axes: Mapping[str, Any] | None = None) -> str:
    """`mesh` or `serving` for one change, by the rule above."""
    if mesh or axes:
        return 'mesh'
    if any(_flag(f) in MESH_FLAGS for f in flags):
        return 'mesh'
    if any(k in MESH_CONFIG_KEYS for k in (additional_config or {})):
        return 'mesh'
    return 'serving'


def of_candidate(c: Any) -> str:
    """The scope of a `composer.Candidate`."""
    return of_change(mesh=c.mesh,
                     flags=list(c.argv_set) + list(c.argv_add_flags) +
                     list(c.argv_remove_flags),
                     additional_config=c.additional_config_set)


def of_hypothesis(h: Any) -> str:
    """The scope of a normalized `hypotheses.Hypothesis`."""
    return of_change(axes=h.axes,
                     flags=[a for a in h.vllm_args if str(a).startswith('--')])


def owner(scope: str) -> str:
    """The agent that proposes changes of `scope`."""
    return ('tpu-optimization-proposer'
            if scope == 'mesh' else 'tpu-serving-tuning')


def in_scope(change_scope: str, requested: str) -> bool:
    return requested == 'all' or change_scope == requested

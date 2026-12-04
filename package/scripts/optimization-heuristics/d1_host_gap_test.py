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
"""D1 makes no host-bound claim from a window of a few steps.

Qwen3.5-397B at 7373:922:1024, DP8: one decode rank's capture held 6 steps
of 170 ms with 1.6 s of idle each (the window's start, the stop_trace stall,
a DP rank waiting on its peers in gloo all_reduce), so D1 read 90% host idle
while the served TPOT was 133 ms and the other ranks showed none.
"""

import os
import sys
import types
import unittest
from unittest import mock

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from serving_analysis import detectors  # noqa: E402


def _run(steps):
    stats = {
        'idle_frac': 0.90,
        'mean_idle_ns': 1_600_000_000,
        'n_steps_per_device': steps
    }
    f = types.SimpleNamespace(host_gap={'decode': pd.DataFrame()},
                              seg=types.SimpleNamespace(step_families=set()))
    with mock.patch.object(detectors, '_active_phases', lambda _: ['decode']), \
            mock.patch.object(detectors, '_stat',
                              lambda _f, _p, k: stats[k]), \
            mock.patch.object(detectors, '_framework',
                              lambda *_: 'vllm_torchtpu'), \
            mock.patch.object(detectors, '_step_evidence',
                              lambda *_: detectors.Evidence('s', 1, '')), \
            mock.patch.object(detectors, '_step_link', lambda *_: None):
        return detectors.d1_host_gap(f, types.SimpleNamespace(), 'sid')


class HostGapWindow(unittest.TestCase):

    def test_a_few_steps_make_no_host_bound_claim(self):
        self.assertEqual(_run(6), [])

    def test_enough_steps_still_fire(self):
        got = _run(detectors.D1_MIN_STEPS)
        self.assertEqual([x.detector_id for x in got], ['D1_host_gap'])


if __name__ == '__main__':
    unittest.main()

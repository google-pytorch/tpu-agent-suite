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
"""Per-detector regression tests, each from a case a real run hit.

- D1 makes no host-bound claim from a window of a few steps. Qwen3.5-397B at
  7373:922:1024, DP8: one decode rank's capture held 6 steps of 170 ms with
  1.6 s of idle each (the window's start, the stop_trace stall, a DP rank
  waiting on its peers in gloo all_reduce), so D1 read 90% host idle while
  the served TPOT was 133 ms and the other ranks showed none.
- D9 matches the RoPE cos/sin table, not any op with a max_position_embeddings
  dim. On Mistral-Small-24B (max_position_embeddings 32768 =
  intermediate_size) D9 took the gate/up projection for the RoPE cache copy
  and claimed 22.6% of the decode step; the real RoPE share was 0.03%.
- D27 never reads a model dimension as max_num_seqs: a max_num_seqs equal to
  the dense MLP width, the sliding window, or a width split over the TP ranks
  is ambiguous on an op axis, so D27 says nothing.
"""

import os
import sys
import types
import unittest
from unittest import mock

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from serving_analysis import catalog_detectors  # noqa: E402
from serving_analysis import detectors  # noqa: E402
from serving_analysis import context as context_lib  # noqa: E402
from serving_analysis import op_classes as oc  # noqa: E402

# D1


def _d1_run(steps):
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
        self.assertEqual(_d1_run(6), [])

    def test_enough_steps_still_fire(self):
        got = _d1_run(detectors.D1_MIN_STEPS)
        self.assertEqual([x.detector_id for x in got], ['D1_host_gap'])


# D9

MAX_POS = 32768


def _d9_hits(*rows):
    return pd.DataFrame([{
        'phase': 'decode',
        'module': 'm',
        'op': op,
        'op_class': cls,
        'out_dims': dims,
        'ns_per_step': 1000.0,
        'out_dtype': 'bf16',
        'tf_op_name': '',
    } for op, cls, dims in rows])


class RopeTableOps(unittest.TestCase):

    def test_gate_up_projection_does_not_match(self):
        hits = _d9_hits(('fusion.12', oc.MATMUL, (32, MAX_POS)),
                        ('dot.3', oc.MATMUL, (MAX_POS, 5120)))
        self.assertTrue(detectors.rope_table_ops(hits, MAX_POS, 128).empty)

    def test_a_projection_fusion_classed_other_does_not_match(self):
        # the fused SiLU(gate) * up output, [tokens, intermediate], max_pos last
        hits = _d9_hits(('fusion.40', oc.OTHER, (32, MAX_POS)),
                        ('fusion.41', oc.DATA_FORMATTING, (MAX_POS, 5120)))
        self.assertTrue(detectors.rope_table_ops(hits, MAX_POS, 128).empty)

    def test_rope_table_copy_matches(self):
        hits = _d9_hits(('copy.7', oc.DATA_FORMATTING, (MAX_POS, 128)),
                        ('fusion.2', oc.ROPE, (16, MAX_POS, 64)),
                        ('dot.3', oc.MATMUL, (32, MAX_POS)))
        got = detectors.rope_table_ops(hits, MAX_POS, 128)
        self.assertEqual(sorted(got['op']), ['copy.7', 'fusion.2'])

    def test_packed_cos_sin_within_two_heads(self):
        hits = _d9_hits(('copy.8', oc.DATA_FORMATTING, (MAX_POS, 1, 256)),
                        ('copy.9', oc.DATA_FORMATTING, (MAX_POS, 2, 256)))
        got = detectors.rope_table_ops(hits, MAX_POS, 128)
        self.assertEqual(list(got['op']), ['copy.8'])

    def test_empty(self):
        self.assertTrue(
            detectors.rope_table_ops(pd.DataFrame(), MAX_POS, 128).empty)


# D27


class D27ModelDims(unittest.TestCase):

    def test_dense_width_window_and_per_rank_sizes(self):
        m = context_lib.ModelConfig.from_hf_dict({
            'hidden_size': 5120,
            'intermediate_size': 32768,
            'num_attention_heads': 32,
            'num_key_value_heads': 8,
            'head_dim': 128,
            'sliding_window': 4096,
        })
        self.assertEqual(m.intermediate_size, 32768)
        dims = catalog_detectors.d27_model_dims(m, tp=4)
        for d in (32768, 4096, 8192, 1280, 8, 2, 128):
            self.assertIn(d, dims)
        self.assertNotIn(256, dims)

    def test_tp1_adds_no_split_sizes(self):
        m = context_lib.ModelConfig(hidden_size=4096,
                                    head_dim=128,
                                    intermediate_size=14336)
        self.assertEqual(catalog_detectors.d27_model_dims(m, None),
                         {4096, 128, 14336})


if __name__ == '__main__':
    unittest.main()

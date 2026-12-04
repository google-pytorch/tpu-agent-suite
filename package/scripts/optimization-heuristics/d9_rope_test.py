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
"""D9 matches the RoPE cos/sin table, not any op with a max_position_embeddings dim.

On Mistral-Small-24B (max_position_embeddings 32768 = intermediate_size) D9 took the gate/up
projection for the RoPE cache copy and claimed 22.6% of the decode step; the real RoPE share
was 0.03%.
"""

import os
import sys
import unittest

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from serving_analysis import detectors  # noqa: E402
from serving_analysis import op_classes as oc  # noqa: E402

MAX_POS = 32768


def _hits(*rows):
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
        hits = _hits(('fusion.12', oc.MATMUL, (32, MAX_POS)),
                     ('dot.3', oc.MATMUL, (MAX_POS, 5120)))
        self.assertTrue(detectors.rope_table_ops(hits, MAX_POS, 128).empty)

    def test_a_projection_fusion_classed_other_does_not_match(self):
        # the fused SiLU(gate) * up output, [tokens, intermediate], max_pos last
        hits = _hits(('fusion.40', oc.OTHER, (32, MAX_POS)),
                     ('fusion.41', oc.DATA_FORMATTING, (MAX_POS, 5120)))
        self.assertTrue(detectors.rope_table_ops(hits, MAX_POS, 128).empty)

    def test_rope_table_copy_matches(self):
        hits = _hits(('copy.7', oc.DATA_FORMATTING, (MAX_POS, 128)),
                     ('fusion.2', oc.ROPE, (16, MAX_POS, 64)),
                     ('dot.3', oc.MATMUL, (32, MAX_POS)))
        got = detectors.rope_table_ops(hits, MAX_POS, 128)
        self.assertEqual(sorted(got['op']), ['copy.7', 'fusion.2'])

    def test_packed_cos_sin_within_two_heads(self):
        hits = _hits(('copy.8', oc.DATA_FORMATTING, (MAX_POS, 1, 256)),
                     ('copy.9', oc.DATA_FORMATTING, (MAX_POS, 2, 256)))
        got = detectors.rope_table_ops(hits, MAX_POS, 128)
        self.assertEqual(list(got['op']), ['copy.8'])

    def test_empty(self):
        self.assertTrue(
            detectors.rope_table_ops(pd.DataFrame(), MAX_POS, 128).empty)


if __name__ == '__main__':
    unittest.main()

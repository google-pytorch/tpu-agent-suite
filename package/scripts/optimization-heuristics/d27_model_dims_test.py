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
"""D27 never reads a model dimension as max_num_seqs.

A max_num_seqs equal to the dense MLP width, the sliding window, or a width
split over the TP ranks is ambiguous on an op axis, so D27 says nothing.
"""

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from serving_analysis import catalog_detectors  # noqa: E402
from serving_analysis import context as context_lib  # noqa: E402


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

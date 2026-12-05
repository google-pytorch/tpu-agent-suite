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
"""serving_analysis.gates: known-bad combinations, scoped and expiring."""

import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from serving_analysis import gates  # noqa: E402


def _ids(issues, severity=None):
    return sorted(i.rule for i in issues
                  if severity is None or i.severity == severity)


class GatesTest(unittest.TestCase):

    def test_tpu_inference_rules_do_not_fire_on_vllm_torchtpu(self):
        bad = {
            '--prefill-context-parallel-size': '3',
            '--data-parallel-size': '2',
            'TPU_MULTIPROCESS_DP': '0'
        }
        self.assertEqual(_ids(gates.check(bad, 'vllm_tpu'), gates.ERROR),
                         ['pcp_must_be_even', 'pcp_vs_dp'])
        self.assertEqual(gates.check(bad, 'vllm_torchtpu'), [])

    def test_vllm_rules_apply_to_every_backend(self):
        c = {'VLLM_XLA_CHECK_RECOMPILATION': 'true'}
        for fw in ('vllm_tpu', 'vllm_torchtpu'):
            self.assertEqual(_ids(gates.check(c, fw)),
                             ['recompilation_check_needs_int'])

    def test_multiprocess_dp_resolves_like_tpu_platform(self):
        c = {
            '--prefill-context-parallel-size': '2',
            '--data-parallel-size': '2'
        }
        # Unset resolves on (one engine per DP rank): no SPMD DP to refuse.
        self.assertNotIn('pcp_vs_dp', _ids(gates.check(c, 'vllm_tpu')))
        c['sharding.sharding_strategy.enable_dp_attention'] = '1'
        self.assertIn('pcp_vs_dp', _ids(gates.check(c, 'vllm_tpu')))
        c['TPU_MULTIPROCESS_DP'] = '1'
        self.assertIn('multiprocess_dp_vs_attention_dp',
                      _ids(gates.check(c, 'vllm_tpu'), gates.ERROR))

    def test_dcp_rules(self):
        self.assertIn(
            'tp_divisible_by_dcp',
            _ids(
                gates.check(
                    {
                        '--tensor-parallel-size': '4',
                        '--decode-context-parallel-size': '3'
                    }, 'vllm_tpu')))
        self.assertEqual(
            gates.check(
                {
                    '--tensor-parallel-size': '8',
                    '--decode-context-parallel-size': '2'
                }, 'vllm_tpu'), [])

    def test_w4a8_needs_fused_ep_and_ep(self):
        c = {'MOE_FUSED_EP_ENABLE_W4A8': '1'}
        self.assertIn('w4a8_requires_fused_ep_and_ep_enabled',
                      _ids(gates.check(c, 'vllm_torchtpu')))
        c.update({
            'USE_MOE_FUSED_EP_KERNEL': '1',
            '--enable-expert-parallel': 'true'
        })
        self.assertEqual(gates.check(c, 'vllm_torchtpu'), [])

    def test_warnings(self):
        c = {
            'MOE_HIERARCHICAL_DISPATCH': 'True',
            'USE_GMM_FUSED_RS_KERNEL': 'True',
            'SKIP_MAMBA_SCHEDULER_BLOCKS': 'True',
            '--enable-prefix-caching': 'true'
        }
        self.assertEqual(_ids(gates.check(c, 'vllm_tpu'), gates.WARNING), [
            'hierarchical_moe_vs_fused_rs',
            'skip_mamba_blocks_vs_prefix_caching'
        ])

    def test_a_rule_whose_evidence_left_the_checkout_expires(self):
        c = {
            '--tensor-parallel-size': '4',
            '--decode-context-parallel-size': '3'
        }
        with tempfile.TemporaryDirectory() as d:
            rule = next(r for r in gates.RULES
                        if r.id == 'tp_divisible_by_dcp')
            path = os.path.join(d, rule.evidence.path)
            os.makedirs(os.path.dirname(path))
            with open(path, 'w', encoding='utf-8') as f:
                f.write('# the check moved\n')
            out = gates.check(c, 'vllm_tpu', {gates.TPU_INFERENCE: d})
        (i, ) = [x for x in out if x.rule == 'tp_divisible_by_dcp']
        self.assertEqual(i.severity, gates.INFO)
        self.assertIn('expired', i.message)

    def test_settings_from_argv(self):
        s = gates.settings_from({'A': '1'}, [
            '--enable-expert-parallel', '--max-num-seqs', '64',
            '--no-enable-prefix-caching', '--block-size=256'
        ], {
            'tp': 2,
            'dp': 4
        })
        self.assertEqual(s['--enable-expert-parallel'], 'true')
        self.assertEqual(s['--max-num-seqs'], '64')
        self.assertEqual(s['--enable-prefix-caching'], 'false')
        self.assertEqual(s['--block-size'], '256')
        self.assertEqual(s['--tensor-parallel-size'], '2')
        self.assertEqual(s['--data-parallel-size'], '4')
        self.assertEqual(s['A'], '1')


if __name__ == '__main__':
    unittest.main()

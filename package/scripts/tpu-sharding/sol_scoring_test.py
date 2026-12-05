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
"""Unit tests for `sol_scoring` integration with `oss_meshes`."""

from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), 'common'))

import oss_meshes  # noqa: E402
import sol_scoring  # noqa: E402

_HBM = 94.75

_D7_PREFILL = {
    'profiles': [{
        'role': 'prefill',
        'point': [8192, 1024, 256],
        'result': {
            'findings': [{
                'detector_id': 'D7_collective_bound',
                'phase': 'prefill_or_mixed',
            }],
        },
    }],
}

_GEMMA4_MOE = {
    'model_type': 'gemma4_text',
    'dtype': 'bfloat16',
    'hidden_size': 2816,
    'intermediate_size': 2112,
    'moe_intermediate_size': 704,
    'num_hidden_layers': 30,
    'num_attention_heads': 16,
    'num_key_value_heads': 8,
    'head_dim': 256,
    'num_global_key_value_heads': 2,
    'global_head_dim': 512,
    'num_experts': 128,
    'sliding_window': 1024,
    'tie_word_embeddings': True,
    'vocab_size': 262144,
    'layer_types': ['sliding_attention'] * 25 + ['full_attention'] * 5,
}

_DENSE_32B = {
    'model_type': 'qwen3',
    'dtype': 'bfloat16',
    'hidden_size': 5120,
    'intermediate_size': 17408,
    'num_hidden_layers': 32,
    'num_attention_heads': 32,
    'num_key_value_heads': 8,
    'head_dim': 128,
    'vocab_size': 151936,
    'tie_word_embeddings': False,
}


def _grid_pt(
    tp: int,
    dp: int,
    tps: float,
    *,
    ep: int = 1,
    fits_hbm: bool = True,
    meets_slo: bool = True,
    precision: str = 'bf16',
) -> dict[str, object]:
    return {
        'precision': precision,
        'tp': tp,
        'dp': dp,
        'ep': ep,
        'output_tok_s': tps,
        'mem_gib': 30.0,
        'avail_gib': 86.4,
        'fits_hbm': fits_hbm,
        'meets_slo': meets_slo,
    }


class SolScoringTest(unittest.TestCase):

    def test_sol_sweep_ranks_no_ep_ahead_of_slower_ep_on_gemma4_moe(self):
        sol_sweep = {
            'hardware': {
                'devices': 8
            },
            'workload': {
                'isl': 8192,
                'osl': 1024,
                'concurrency': 256
            },
            'ceilings': {
                'same_precision': 'bf16',
                'same_precision_sol_tps': 20640.0,
                'target_precision': 'fp8_full',
                'quantized_target_sol_tps': 34981.3,
            },
            'grid': [
                # Non-vLLM intra-replica EP2 must be filtered out.
                _grid_pt(2, 4, 20640.0, ep=2),
                _grid_pt(2, 4, 19698.1, ep=1),
                _grid_pt(2, 4, 15640.3, ep=8),
                _grid_pt(4, 2, 15403.6, ep=1),
                _grid_pt(4, 2, 11261.2, ep=8),
            ],
        }
        r = sol_scoring.enumerate_with_sol(
            _GEMMA4_MOE,
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            serving=_D7_PREFILL,
            image='sha256:51a392f6',
            accelerator='tpu7x',
            points=[
                {
                    'isl': 1024,
                    'osl': 1024,
                    'c': 32
                },
                {
                    'isl': 8192,
                    'osl': 1024,
                    'c': 256
                },
            ],
            sol_sweep=sol_sweep,
        )
        labels = [c['label'] for c in r['candidates']]
        self.assertEqual(labels[0], 'TP2xDP4')
        self.assertNotIn('TP2xDP4+EP8', labels)
        self.assertNotIn('TP4xDP2+EP8', labels)
        self.assertTrue(r['candidates'][0].get('sol_scored'))
        self.assertIn('sol_analyzer', r['candidates'][0]['rationale'])
        self.assertIsNotNone(r['precision_frontier'])
        self.assertEqual(r['precision_frontier']['target_precision'],
                         'fp8_full')
        self.assertGreater(r['precision_frontier']['gain_pct'], 60.0)

    def test_negative_sol_branches_fits_hbm_meets_slo_and_sub_threshold(self):
        m = oss_meshes.ModelShape.from_hf_config(_DENSE_32B)
        base = oss_meshes.Mesh(tp=4, dp=2)
        sweep = {
            'hardware': {
                'devices': 8
            },
            'workload': {
                'isl': 8192,
                'osl': 1024,
                'concurrency': 256
            },
            'ceilings': {
                'same_precision': 'bf16',
                'same_precision_sol_tps': 5000.0
            },
            'grid': [
                _grid_pt(4, 2, 5000.0),
                # Sub-threshold gain (+1% < +3% SOL_MIN_GAIN_RATIO).
                _grid_pt(2, 4, 5050.0),
                # HBM overflow.
                _grid_pt(1, 8, 9000.0, fits_hbm=False),
                # Latency SLO miss.
                _grid_pt(8, 1, 6000.0, meets_slo=False),
            ],
        }
        scorer = sol_scoring.SolScorer.from_sweep(sweep, m, devices=8)
        assert scorer is not None

        score_sub, why_sub, _ = scorer.score_mesh(oss_meshes.Mesh(tp=2, dp=4),
                                                  base, ())
        self.assertLess(score_sub, 0.0)
        self.assertIn('below +3% threshold', why_sub)

        score_oom, why_oom, _ = scorer.score_mesh(oss_meshes.Mesh(tp=1, dp=8),
                                                  base, ())
        self.assertEqual(score_oom, -2.0)
        self.assertIn('overflows HBM', why_oom)

        score_slo, why_slo, _ = scorer.score_mesh(oss_meshes.Mesh(tp=8, dp=1),
                                                  base, ())
        self.assertEqual(score_slo, -2.0)
        self.assertIn('misses latency SLO', why_slo)

    def test_workload_mismatch_and_secondary_heuristic_non_override(self):
        # 1. Explicit top-level workload != sol_workload must NOT apply SoL directly.
        sweep = {
            'hardware': {
                'devices': 8
            },
            'workload': {
                'isl': 8192,
                'osl': 1024,
                'concurrency': 256
            },
            'ceilings': {
                'same_precision': 'bf16',
                'same_precision_sol_tps': 5500.0
            },
            'grid': [
                _grid_pt(4, 2, 5000.0),
                _grid_pt(2, 4,
                         5500.0),  # +10% -> SoL score = 4*log2(1.1) = 0.550
            ],
        }
        r_mismatch = sol_scoring.enumerate_with_sol(
            _DENSE_32B,
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            serving=_D7_PREFILL,
            input_len=1024,
            output_len=1024,
            concurrency=32,
            sol_sweep=sweep,
        )
        tp2_mm = next(c for c in r_mismatch['candidates']
                      if c['label'] == 'TP2xDP4')
        self.assertFalse(tp2_mm.get('sol_scored', False))
        self.assertNotIn('sol_analyzer', tp2_mm['rationale'])

        # 2. When top-level matches sol_workload (+10%, score ~0.550) and a
        # secondary point has a higher heuristic score (+0.75 from D7), the
        # SoL-scored candidate's `score` must stay 0.550 (not 0.75!).
        r_match = sol_scoring.enumerate_with_sol(
            _DENSE_32B,
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            serving=_D7_PREFILL,
            input_len=8192,
            output_len=1024,
            concurrency=256,
            points=[
                {
                    'isl': 8192,
                    'osl': 1024,
                    'c': 256
                },
                {
                    'isl': 4096,
                    'osl': 512,
                    'c': 128
                },  # prefill_heavy -> D7 heuristic = +0.75
            ],
            sol_sweep=sweep,
        )
        tp2 = next(c for c in r_match['candidates'] if c['label'] == 'TP2xDP4')
        self.assertTrue(tp2.get('sol_scored'))
        self.assertAlmostEqual(tp2['score'], 0.55, places=2)

    def test_verified_sol_candidate_outranks_unverified_pp_heuristic(self):
        # A +10% SoL-proven verified TP2xDP4 mesh (score ~0.55) must strictly
        # outrank an unverified PP mesh whose heuristic fallback would score +1.0.
        sweep = {
            'hardware': {
                'devices': 8
            },
            'workload': {
                'isl': 8192,
                'osl': 1024,
                'concurrency': 256
            },
            'ceilings': {
                'same_precision': 'bf16',
                'same_precision_sol_tps': 5500.0
            },
            'grid': [
                _grid_pt(4, 2, 5000.0),
                _grid_pt(2, 4, 5500.0),
            ],
        }
        r = sol_scoring.enumerate_with_sol(
            _DENSE_32B,
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            serving=_D7_PREFILL,
            input_len=8192,
            output_len=1024,
            concurrency=256,
            sol_sweep=sweep,
        )
        self.assertEqual(r['candidates'][0]['label'], 'TP2xDP4')
        self.assertTrue(r['candidates'][0].get('sol_scored'))
        for cand in r['candidates'][1:]:
            if cand['unverified_on_torch_tpu']:
                self.assertLess(cand['score'], r['candidates'][0]['score'])

    def test_sweep_without_workload_still_scores_verified_meshes(self):
        sweep = {
            'hardware': {
                'devices': 8
            },
            'ceilings': {
                'same_precision': 'bf16',
                'same_precision_sol_tps': 5500.0
            },
            'grid': [
                _grid_pt(4, 2, 5000.0),
                _grid_pt(2, 4, 5500.0),
            ],
        }
        r = sol_scoring.enumerate_with_sol(
            _DENSE_32B,
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            input_len=8192,
            output_len=1024,
            concurrency=256,
            sol_sweep=sweep,
        )
        self.assertEqual(r['candidates'][0]['label'], 'TP2xDP4')
        self.assertTrue(r['candidates'][0].get('sol_scored'))

    def test_unset_workload_with_mismatched_points_does_not_force_sol_match(
            self):
        # When input_len/output_len/concurrency are unset (as in propose.py)
        # and benchmark points do not match sol_sweep's workload, oss_meshes
        # must fall back to pts[0] instead of forcing top_matches_sol=True.
        sweep = {
            'hardware': {
                'devices': 8
            },
            'workload': {
                'isl': 8192,
                'osl': 1024,
                'concurrency': 256
            },
            'ceilings': {
                'same_precision': 'bf16',
                'same_precision_sol_tps': 5500.0
            },
            'grid': [
                _grid_pt(4, 2, 5000.0),
                _grid_pt(2, 4, 5500.0),
            ],
        }
        r = sol_scoring.enumerate_with_sol(
            _DENSE_32B,
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            serving=_D7_PREFILL,
            points=[{
                'isl': 2048,
                'osl': 256,
                'c': 64
            }],
            sol_sweep=sweep,
        )
        tp2 = next(c for c in r['candidates'] if c['label'] == 'TP2xDP4')
        self.assertFalse(tp2.get('sol_scored', False))

    def test_unset_workload_same_isl_osl_lower_baseline_c_adopts_sol_sweep(
            self):
        # Baselines often stop at lower concurrency (e.g. c=128) than the target
        # capacity swept by sol_analyzer (e.g. c=256/512) for the same (isl,
        # osl). When top-level workload args are unset (as in propose.py),
        # same-(isl, osl) sweeps must still price candidates instead of being
        # silently dropped.
        sweep = {
            'hardware': {
                'devices': 8
            },
            'workload': {
                'isl': 8192,
                'osl': 1024,
                'concurrency': 256
            },
            'ceilings': {
                'same_precision': 'bf16',
                'same_precision_sol_tps': 5500.0
            },
            'grid': [
                _grid_pt(4, 2, 5000.0),
                _grid_pt(2, 4, 5500.0),
            ],
        }
        r = sol_scoring.enumerate_with_sol(
            _DENSE_32B,
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            points=[{
                'isl': 8192,
                'osl': 1024,
                'c': 128
            }],
            sol_sweep=sweep,
        )
        self.assertEqual(r['candidates'][0]['label'], 'TP2xDP4')
        self.assertTrue(r['candidates'][0].get('sol_scored'))


if __name__ == '__main__':
    unittest.main()

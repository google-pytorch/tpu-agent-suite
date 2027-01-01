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
"""Tests for oss_meshes, on the HF configs of real vLLM-TorchTPU baselines."""

import dataclasses
import json
import os
import unittest

import oss_meshes

_CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'testdata',
                        'oss_configs')
_HBM = 94.75
# A collective-bound prefill diagnosis, in the serving analyzer's output shape.
_D7_PREFILL = {
    'profiles': [{
        'role': 'prefill',
        'result': {
            'findings': [{
                'detector_id': 'D7_collective_bound',
                'phase': 'prefill_or_mixed',
            }]
        },
    }]
}


def _config(name: str) -> dict[str, object]:
    with open(os.path.join(_CONFIGS, name)) as f:
        return json.load(f)


def _by_label(result):
    return {m['label']: m for m in result['meshes']}


class OssMeshesTest(unittest.TestCase):

    def test_model_shape_reads_text_config_and_layer_types(self):
        m = oss_meshes.ModelShape.from_hf_config(_config('Qwen3.8-27B.json'))
        self.assertEqual((m.num_heads, m.num_kv_heads), (24, 4))
        self.assertEqual(m.linear_num_value_heads, 48)
        self.assertEqual(m.layer_types.count('full_attention'), 16)
        g4 = oss_meshes.ModelShape.from_hf_config(
            _config('gemma-4-31B-it.json'))
        self.assertEqual(g4.num_global_kv_heads, 4)

    def test_gemma4_global_heads_from_per_layer_config(self):
        # transformers 5.17's to_dict() drops num_global_key_value_heads and
        # global_head_dim; the full-attention layers carry them instead.
        cfg = _config('gemma-4-31B-it.json')
        text = dict(cfg['text_config'])
        heads = text.pop('num_global_key_value_heads')
        dim = text.pop('global_head_dim')
        text['per_layer_config'] = {
            f'{i:02d}': {
                'head_dim': dim,
                'num_key_value_heads': heads
            }
            for i, lt in enumerate(text['layer_types'])
            if lt == 'full_attention'
        }
        g4 = oss_meshes.ModelShape.from_hf_config(dict(cfg, text_config=text))
        self.assertEqual((g4.num_global_kv_heads, g4.global_head_dim),
                         (heads, dim))

    def test_gemma3_hbm_matches_server_log(self):
        # Server log (TP8): 6.86 GiB weights/device, 1,273,536 KV tokens.
        m = oss_meshes.ModelShape.from_hf_config(
            _config('gemma-3-27b-it.json'))
        est = oss_meshes.hbm_estimate(m,
                                      oss_meshes.Mesh(8, 1),
                                      _HBM,
                                      weights_gib=6.86 * 8)
        self.assertAlmostEqual(est.weights_gib_per_device, 6.86, places=2)
        self.assertEqual(est.kv_bytes_per_token_per_device,
                         62 * 2 * 2 * 128 * 2)
        self.assertAlmostEqual(est.kv_tokens_per_replica,
                               1_273_536,
                               delta=30_000)

    def test_kv_need_counts_sliding_windows(self):
        m = oss_meshes.ModelShape.from_hf_config(
            _config('gemma-4-31B-it.json'))
        self.assertEqual(m.sliding_window, 1024)
        mesh = oss_meshes.Mesh(8, 1)
        est = oss_meshes.hbm_estimate(m,
                                      mesh,
                                      _HBM,
                                      weights_gib=58.3,
                                      max_len=9216,
                                      concurrency=128)
        self.assertTrue(est.kv_ok)
        full = dataclasses.replace(m, sliding_window=None)
        self.assertGreater(oss_meshes.kv_bytes_per_sequence(full, mesh, 9216),
                           2 * oss_meshes.kv_bytes_per_sequence(m, mesh, 9216))

    def test_qwen38_tp8_is_image_scoped(self):
        r = oss_meshes.enumerate_oss_meshes(
            _config('Qwen3.8-27B.json'),
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            image='sha256:0123abcd',
        )
        rec = _by_label(r)['TP8xDP1']
        self.assertTrue(rec['feasible'])
        self.assertIn('qwen38_tp8_engine_init',
                      [x['id'] for x in rec['warnings']])

    def test_no_baseline_never_clears_a_recorded_crash(self):
        # Plan and start mode pass no baseline; the default TP = devices must
        # not be treated as a layout that already serves.
        r = oss_meshes.enumerate_oss_meshes(
            _config('Qwen3.8-27B.json'),
            devices=8,
            hbm_gib=_HBM,
            image='sha256:107753fc',
            accelerator='tpu7x',
        )
        rec = _by_label(r)['TP8xDP1']
        self.assertFalse(rec['feasible'])
        self.assertIn('qwen38_tp8_engine_init',
                      [x['id'] for x in rec['rejected_by']])

    def test_an_explicit_baseline_that_serves_is_still_legal(self):
        r = oss_meshes.enumerate_oss_meshes(
            _config('Qwen3.8-27B.json'),
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 8,
                'dp': 1
            },
            image='sha256:107753fc',
            accelerator='tpu7x',
        )
        self.assertTrue(_by_label(r)['TP8xDP1']['feasible'])

    def test_qwen38_only_pp_alternative(self):
        r = oss_meshes.enumerate_oss_meshes(
            _config('Qwen3.8-27B.json'),
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            serving=_D7_PREFILL,
            image='sha256:107753fc',
            input_len=1024,
            output_len=1024,
            concurrency=1024,
        )
        meshes = _by_label(r)
        self.assertEqual(meshes['TP2xDP4']['rejected_by'][0]['id'],
                         'gdn_v3_triangular_block')
        self.assertEqual(meshes['TP8xDP1']['rejected_by'][0]['id'],
                         'qwen38_tp8_engine_init')
        self.assertFalse(meshes['TP1xDP8']['feasible'])
        self.assertTrue(meshes['TP4xDP2']['feasible'])
        # DCP for GQA needs TP > 4 KV heads. vllm-torchtpu runs PCP on its own
        # path (not upstream's MLA-only GPU runner), so TP4xPCP2 is legal but
        # carries the never-run-on-torch_tpu risk.
        self.assertEqual(meshes['TP4xDP2+DCP2']['rejected_by'][0]['id'],
                         'head_divisibility')
        pcp = meshes['TP4xPCP2xDP1']
        self.assertTrue(pcp['feasible'])
        self.assertIn('PCP=2 unverified on torch_tpu', ' '.join(pcp['risks']))
        # TP1 is refused only for a 1-device engine (tp * pp * pcp == 1):
        # torch_tpu has a 2-device topology, so TP1 with PP or PCP is legal.
        self.assertFalse(meshes['TP1xDP8']['feasible'])
        feasible = sorted(label for label, m in meshes.items()
                          if m["feasible"])
        self.assertEqual(feasible, [
            'TP1xPCP2xDP4', 'TP1xPCP4xDP2', 'TP1xPCP8xDP1', 'TP1xPP2xDP4',
            'TP1xPP4xDP2', 'TP1xPP8xDP1', 'TP4xDP2', 'TP4xPCP2xDP1'
        ])
        # Every alternative is infeasible once torchtpu_pp_with_tp_unsupported is
        # enforced; when ignored (or on non-torchtpu), TP4xPP2xDP1 is proposed.
        self.assertIn(
            'torchtpu_pp_with_tp_unsupported',
            [x['id'] for x in meshes['TP4xPP2xDP1']['rejected_by']],
        )
        # D7 argues for a smaller TP group. TP1xPP4 keeps 4 devices per engine
        # (the same per-device weights as TP4) and is the one exploratory,
        # unverified candidate.
        self.assertEqual([c['label'] for c in r['candidates']],
                         ['TP1xPP4xDP2'])
        self.assertEqual(r['candidates'][0]['unverified_on_torch_tpu'], ['pp'])
        r_ignore = oss_meshes.enumerate_oss_meshes(
            _config('Qwen3.8-27B.json'),
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            serving=_D7_PREFILL,
            input_len=1024,
            output_len=1024,
            concurrency=1024,
            image='sha256:107753fc',
            ignore_constraints=('torchtpu_pp_with_tp_unsupported', ),
        )
        # With PP-with-TP allowed, the one unverified slot still goes to the
        # best-scoring PP mesh, and the rest are reported as not argued for.
        self.assertEqual([c['label'] for c in r_ignore['candidates']],
                         ['TP1xPP4xDP2'])
        c = r_ignore['candidates'][0]
        self.assertEqual(
            c['argv_set'],
            {
                '--tensor-parallel-size': '1',
                '--data-parallel-size': '2',
                '--pipeline-parallel-size': '4',
            },
        )
        self.assertIn('unverified on torch_tpu', ' '.join(c['risks']))
        self.assertIn('TP4xPP2xDP1',
                      [x['label'] for x in r_ignore['not_argued_for']])

    def test_qwen38_pp_not_proposed_without_diagnosis(self):
        r = oss_meshes.enumerate_oss_meshes(
            _config('Qwen3.8-27B.json'),
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            input_len=1024,
            output_len=1024,
            concurrency=1024,
        )
        self.assertFalse(r['candidates'])

    def test_gemma4_prefill_bound_proposes_tp2pp2_then_tp2dp4(self):
        r = oss_meshes.enumerate_oss_meshes(
            _config('gemma-4-31B-it.json'),
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            serving=_D7_PREFILL,
            input_len=8192,
            output_len=1024,
            concurrency=128,
        )
        self.assertEqual(r['regime'], 'prefill_heavy')
        labels = [c['label'] for c in r['candidates']]
        # On vllm_torchtpu, PP>1 with TP>1 is rejected by
        # torchtpu_pp_with_tp_unsupported. TP2xDP4 (verified) ranks first; the
        # one unverified slot goes to TP1xPP4, which keeps 4 devices per engine.
        self.assertEqual(labels, ['TP2xDP4', 'TP1xPP4xDP2'])
        only = r['candidates'][0]
        self.assertEqual(
            only['vllm_args'],
            {
                '--tensor-parallel-size': 2,
                '--data-parallel-size': 4
            },
        )
        self.assertIn('decode-regressing', only['risks'][0])
        self.assertFalse(only['unverified_on_torch_tpu'])
        self.assertNotIn('TP8xDP1', labels)
        # When torchtpu_pp_with_tp_unsupported is ignored, TP2xPP2xDP2 ranks first.
        r_pp = oss_meshes.enumerate_oss_meshes(
            _config('gemma-4-31B-it.json'),
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            serving=_D7_PREFILL,
            input_len=8192,
            output_len=1024,
            concurrency=128,
            ignore_constraints=('torchtpu_pp_with_tp_unsupported', ),
        )
        first, second = r_pp['candidates'][:2]
        self.assertEqual(
            first['vllm_args'],
            {
                '--tensor-parallel-size': 2,
                '--data-parallel-size': 2,
                '--pipeline-parallel-size': 2,
            },
        )
        self.assertNotIn('decode-regressing', ' '.join(first['risks']))
        self.assertIn('PP=2 unverified on torch_tpu', ' '.join(first['risks']))
        self.assertEqual(
            second['vllm_args'],
            {
                '--tensor-parallel-size': 2,
                '--data-parallel-size': 4
            },
        )

    def test_gemma4_without_diagnosis_keeps_mesh(self):
        r = oss_meshes.enumerate_oss_meshes(
            _config('gemma-4-31B-it.json'),
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            input_len=1024,
            output_len=1024,
        )
        self.assertFalse(r['candidates'])

    def test_pp_bubbles_at_low_concurrency(self):
        r = oss_meshes.enumerate_oss_meshes(
            _config('gemma-4-31B-it.json'),
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            serving=_D7_PREFILL,
            input_len=8192,
            output_len=1024,
            concurrency=8,
        )
        # 2 sequences per stage: PP bubbles cancel the D7 gain.
        self.assertEqual([c['label'] for c in r['candidates']], ['TP2xDP4'])

    def test_all_meshes_vllm_semantics(self):
        m = oss_meshes.ModelShape(num_heads=32, num_kv_heads=8)
        meshes = oss_meshes.all_meshes(m, 8)
        self.assertTrue(all(x.devices == 8 for x in meshes))
        self.assertTrue(all(x.tp % x.dcp == 0 for x in meshes))
        labels = {x.label for x in meshes}
        self.assertLessEqual(
            {'TP4xPP2xDP1', 'TP8xDP1+DCP2', 'TP4xPCP2xDP1', 'TP2xPP2xDP2'},
            labels,
        )
        self.assertNotIn('TP4xDP1+DCP2', labels)  # DCP adds no devices.

    def test_dcp_gqa_rules(self):
        for name, kv, tp, dcp, error in (
            ('tp_not_above_kv', 8, 4, 2, 'needs tp=4 > num_key_value_heads=8'),
            ('ok', 4, 8, 2, None),
            ('dcp_too_big', 4, 8, 4, 'dcp=4 > tp // num_key_value_heads=2'),
        ):
            with self.subTest(name):
                m = oss_meshes.ModelShape(num_heads=32, num_kv_heads=kv)
                errors = oss_meshes.head_divisibility(
                    m, oss_meshes.Mesh(tp, 1, dcp=dcp))
                if error is None:
                    self.assertFalse(errors)
                else:
                    self.assertTrue(any(error in e for e in errors), errors)

    def test_dcp_proposed_for_long_context_decode(self):
        cfg = {
            'model_type': 'llama',
            'hidden_size': 4096,
            'intermediate_size': 14336,
            'num_hidden_layers': 32,
            'num_attention_heads': 32,
            'num_key_value_heads': 4,
            'vocab_size': 128256,
        }
        r = oss_meshes.enumerate_oss_meshes(
            cfg,
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 8,
                'dp': 1
            },
            input_len=4096,
            output_len=65536,
            concurrency=64,
        )
        first = r['candidates'][0]
        self.assertEqual(first['label'], 'TP8xDP1+DCP2')
        self.assertEqual(first['argv_set']['--decode-context-parallel-size'],
                         '2')
        self.assertEqual(first['unverified_on_torch_tpu'], ['dcp'])
        rec = _by_label(r)['TP8xDP1+DCP2']
        base = _by_label(r)['TP8xDP1']
        self.assertAlmostEqual(
            rec['hbm']['kv_bytes_per_token_per_device'] * 2,
            base['hbm']['kv_bytes_per_token_per_device'],
        )

    def test_weight_bytes_count_mamba_projections(self):
        cfg = {
            "hidden_size": 1024,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "intermediate_size": 4096,
            "vocab_size": 1000,
            "attn_layer_period": 4,
            "torch_dtype": "bfloat16",
        }

        def dense(**kw):
            return oss_meshes.weight_bytes(
                oss_meshes.ModelShape.from_hf_config({
                    **cfg,
                    **kw
                }))[0]

        # Three of four layers hold x, gate and output projections, each
        # hidden x (expand x hidden), at two bytes.
        self.assertEqual(
            dense(mamba_expand=4) - dense(), 3 * 3 * 2 * 1024 * 1024 * 2)

    def test_weight_bytes_follow_the_quantization_config(self):
        # mxfp4 experts (4 bits + a scale per 32), attention left in bf16:
        # gpt-oss-20b is ~12.8 GiB on disk, not the bf16 ~39 GiB.
        cfg = _config('gpt-oss-20b.json')
        dense, experts = oss_meshes.weight_bytes(
            oss_meshes.ModelShape.from_hf_config(cfg))
        self.assertAlmostEqual((dense + experts) / 2**30, 12.8, delta=1.0)
        bf16 = dict(cfg)
        bf16.pop('quantization_config')
        d16, e16 = oss_meshes.weight_bytes(
            oss_meshes.ModelShape.from_hf_config(bf16))
        self.assertEqual(dense, d16)  # attention / embeddings unconverted
        self.assertGreater(e16 / experts, 3.5)
        q = oss_meshes.quantized_weight_bytes
        self.assertEqual(q({'quant_method': 'fp8'}), (1.0, 1.0))
        self.assertEqual(
            q({
                'quant_method': 'compressed-tensors',
                'config_groups': {
                    'group_0': {
                        'weights': {
                            'num_bits': 8
                        }
                    }
                }
            }), (1.0, 1.0))
        self.assertEqual(q({'quant_method': 'gptq', 'bits': 4}), (0.5, 0.5))
        self.assertEqual(q(None), (None, None))
        self.assertEqual(q({'quant_method': 'unknown'}), (None, None))

    def test_moe_experts_split_over_tp_pcp_dp_without_ep(self):
        # vLLM's FusedMoEParallelConfig flattens tp * pcp * dp for the experts
        # whether or not expert parallelism is on.
        m = oss_meshes.ModelShape.from_hf_config(_config('gpt-oss-20b.json'))
        no_ep = oss_meshes.hbm_estimate(m, oss_meshes.Mesh(2, 4), _HBM)
        ep = oss_meshes.hbm_estimate(m, oss_meshes.Mesh(2, 4, 8), _HBM)
        self.assertEqual(no_ep.weights_gib_per_device,
                         ep.weights_gib_per_device)
        dp1 = oss_meshes.hbm_estimate(m, oss_meshes.Mesh(2, 1), _HBM)
        self.assertLess(no_ep.weights_gib_per_device,
                        dp1.weights_gib_per_device)

    def test_torchtpu_pcp_limits(self):
        # vllm-torchtpu's own PCP limits, not upstream's MLA-only GPU runner.
        m = oss_meshes.ModelShape.from_hf_config(_config('gpt-oss-20b.json'))

        def pcp_reasons(mesh):
            rec = oss_meshes.evaluate_mesh(m,
                                           mesh,
                                           hbm_gib=_HBM,
                                           framework='vllm_torchtpu',
                                           image=None)
            return [
                x['reason'] for x in rec['rejected_by']
                if x['id'] == 'torchtpu_pcp_limits'
            ]

        self.assertIn('requires --enable-expert-parallel',
                      ' '.join(pcp_reasons(oss_meshes.Mesh(4, 1, pcp=2))))
        self.assertEqual(pcp_reasons(oss_meshes.Mesh(4, 1, 8, pcp=2)), [])
        self.assertIn(
            'does not support DCP',
            ' '.join(pcp_reasons(oss_meshes.Mesh(4, 1, 8, pcp=2, dcp=2))))

    def test_pp_rejections_quote_their_own_failure(self):
        # Each PP refusal carries the failure its own rule names, never the
        # PCP+DCP one.
        m = oss_meshes.ModelShape.from_hf_config(_config('gpt-oss-20b.json'))

        def rejected(mesh):
            rec = oss_meshes.evaluate_mesh(m,
                                           mesh,
                                           hbm_gib=_HBM,
                                           framework='vllm_torchtpu',
                                           image=None)
            return {x['id']: x for x in rec['rejected_by']}

        pcp = rejected(oss_meshes.Mesh(1, 1, 4, pp=2, pcp=4))
        self.assertIn('torchtpu_pp_multi_device_stage', pcp)
        self.assertNotIn('torchtpu_pcp_limits', pcp)
        self.assertNotIn(
            'DCP', pcp['torchtpu_pp_multi_device_stage']['failure_signature'])
        ep = rejected(oss_meshes.Mesh(1, 4, 4, pp=2))
        self.assertIn('expert parallelism across DP',
                      ep['torchtpu_pp_multi_device_stage']['reason'])
        self.assertNotIn('torchtpu_pp_multi_device_stage',
                         rejected(oss_meshes.Mesh(1, 4, pp=2)))
        with_tp = rejected(oss_meshes.Mesh(2, 2, pp=2))
        self.assertIn('torchtpu_pp_with_tp_unsupported', with_tp)
        self.assertNotIn('torchtpu_pp_multi_device_stage', with_tp)

    def test_tp1_with_expert_parallel_is_a_multi_device_engine(self):
        # TP1 x DP8 + EP8 is one 8-device engine (Qwen3.5-397B serves it on
        # tpu7x); TP1 x DP8 without EP is eight 1-device engines.
        m = oss_meshes.ModelShape.from_hf_config(_config('gpt-oss-20b.json'))

        def ids(mesh):
            rec = oss_meshes.evaluate_mesh(m,
                                           mesh,
                                           hbm_gib=_HBM,
                                           framework='vllm_torchtpu',
                                           image=None,
                                           accelerator='tpu7x')
            return [x['id'] for x in rec['rejected_by']]

        self.assertEqual(oss_meshes.engine_devices(oss_meshes.Mesh(1, 8, 8)),
                         8)
        self.assertEqual(oss_meshes.engine_devices(oss_meshes.Mesh(1, 8)), 1)
        self.assertNotIn('torchtpu_tp1_no_layout',
                         ids(oss_meshes.Mesh(1, 8, 8)))
        self.assertIn('torchtpu_tp1_no_layout', ids(oss_meshes.Mesh(1, 8)))

    def test_gptoss_ep_fused_gate_up_not_lane_aligned(self):
        # gpt-oss-20b under EP: N = 2 x 2880 = 5760, gmm_v2 needs a multiple
        # of 256 (failed engine start, image sha256:63137128). TP alone and
        # dense models are untouched.
        m = oss_meshes.ModelShape.from_hf_config(_config('gpt-oss-20b.json'))

        def ids(mesh, image, key='rejected_by'):
            rec = oss_meshes.evaluate_mesh(m,
                                           mesh,
                                           hbm_gib=_HBM,
                                           framework='vllm_torchtpu',
                                           image=image)
            return [x['id'] for x in rec[key]]

        seen = 'sha256:63137128193d'
        self.assertIn('torchtpu_gmm_v2_ep_fused_act',
                      ids(oss_meshes.Mesh(4, 2, 8), seen))
        self.assertNotIn('torchtpu_gmm_v2_ep_fused_act',
                         ids(oss_meshes.Mesh(4, 2), seen))
        # Image-scoped: EP served gpt-oss on an older image.
        self.assertNotIn('torchtpu_gmm_v2_ep_fused_act',
                         ids(oss_meshes.Mesh(4, 2, 8), 'sha256:581bcde5'))
        self.assertIn(
            'torchtpu_gmm_v2_ep_fused_act',
            ids(oss_meshes.Mesh(4, 2, 8), 'sha256:581bcde5', 'warnings'))
        aligned = dataclasses.replace(m, intermediate_size=3072)
        self.assertIsNone(
            oss_meshes._gmm_v2_ep_fused_act(aligned, oss_meshes.Mesh(4, 2, 8)))

    def test_served_baseline_is_never_refused(self):
        # The request's baseline serves, so a rule that would refuse it turns
        # into a warning on it (TP1 x DP8 without EP is refused elsewhere).
        r = oss_meshes.enumerate_oss_meshes(
            _config('Qwen3.8-27B.json'),
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 1,
                'dp': 8
            },
            image='sha256:107753fc',
            accelerator='tpu7x',
            input_len=8192,
            output_len=1024,
            concurrency=64,
        )
        base = next(x for x in r['meshes'] if x['is_baseline'])
        self.assertTrue(base['feasible'])
        self.assertEqual(base['rejected_by'], [])
        self.assertTrue(
            any(w['id'] == 'torchtpu_tp1_no_layout'
                and 'baseline serves' in w['reason']
                for w in base['warnings']))

    def test_qwen38_pcp_proposed_only_for_long_prefills(self):
        # Dense multimodal GDN model: PCP is legal on vllm-torchtpu, and is
        # argued for only when long prefills dominate.
        def labels(input_len):
            r = oss_meshes.enumerate_oss_meshes(
                _config('Qwen3.8-27B.json'),
                devices=8,
                hbm_gib=_HBM,
                baseline={
                    'tp': 4,
                    'dp': 2
                },
                serving=_D7_PREFILL,
                image='sha256:107753fc',
                input_len=input_len,
                output_len=1024,
                concurrency=16,
            )
            return [c['label'] for c in r['candidates']]

        # On sha256:107753fc, gdn_v3_triangular_block refuses TP2 of 48 value
        # heads, so TP1 is the only PCP layout left.
        self.assertEqual(labels(65536), ['TP1xPCP2xDP4'])
        self.assertEqual(labels(8192), [])

    def test_pcp_allowed_for_mla_text_model(self):
        m = oss_meshes.ModelShape.from_hf_config({
            'model_type': 'deepseek_v3',
            'num_attention_heads': 128,
            'num_key_value_heads': 128,
            'kv_lora_rank': 512,
        })
        self.assertTrue(m.use_mla)
        rec = oss_meshes.evaluate_mesh(
            m,
            oss_meshes.Mesh(4, 1, pcp=2),
            hbm_gib=_HBM,
            framework='vllm_torchtpu',
            image=None,
        )
        self.assertNotIn('torchtpu_pcp_limits',
                         [x['id'] for x in rec['rejected_by']])
        self.assertIn('PCP=2 unverified on torch_tpu', rec['risks'][0])

    def test_baseline_pp_emits_explicit_pp1(self):
        mesh = oss_meshes.Mesh(4, 2)
        self.assertEqual(
            mesh.argv_set(oss_meshes.Mesh(4, 1, pp=2)),
            {
                '--tensor-parallel-size': '4',
                '--data-parallel-size': '2',
                '--pipeline-parallel-size': '1',
            },
        )

    def test_gptoss_ep_row_partitions_is_image_scoped(self):
        for image, rejected in (
            ('sha256:ec855bc5', True),
            ('sha256:581bcde5', False),
            (None, False),
        ):
            with self.subTest(image=image):
                r = oss_meshes.enumerate_oss_meshes(
                    _config('gpt-oss-20b.json'),
                    devices=8,
                    hbm_gib=_HBM,
                    baseline={
                        'tp': 2,
                        'dp': 4
                    },
                    image=image,
                )
                rec = _by_label(r)['TP8xDP1+EP8']
                where = 'rejected_by' if rejected else 'warnings'
                self.assertIn('torchtpu_ep_row_partitions',
                              [x['id'] for x in rec[where]])

    def test_gptoss_kv_head_padding_proposes_tp4(self):
        # D8 on gpt-oss TP 8: 8 KV heads give 1 per device, below the bf16
        # packing of 2. Without D7 the mesh step used to argue for nothing.
        d8 = {
            'findings': [{
                'detector_id':
                'D8_kv_head_padding',
                'phase':
                'decode',
                'evidence': [{
                    'name': 'KV packing factor',
                    'value': 2
                }],
            }]
        }
        kwargs = dict(devices=8,
                      hbm_gib=_HBM,
                      baseline={
                          'tp': 8,
                          'dp': 1
                      },
                      image='sha256:7cb2b493')
        without = oss_meshes.enumerate_oss_meshes(_config('gpt-oss-20b.json'),
                                                  **kwargs)
        self.assertNotIn('TP4xDP2',
                         [c['label'] for c in without['candidates']])
        self.assertIn('TP4xDP2',
                      [x['label'] for x in without['not_argued_for']])
        r = oss_meshes.enumerate_oss_meshes(_config('gpt-oss-20b.json'),
                                            serving=d8,
                                            **kwargs)
        self.assertEqual(r['kv_head_padding'], 2)
        labels = [c['label'] for c in r['candidates']]
        self.assertIn('TP4xDP2', labels)
        self.assertNotIn('TP2xDP4', labels)  # one halving reaches 2 heads
        tp4 = next(c for c in r['candidates'] if c['label'] == 'TP4xDP2')
        self.assertIn('D8:', tp4['rationale'])

    def test_measured_weights_kept_without_shape_estimate(self):
        # No hidden_size (a d_model / n_embd config): the shape estimate is
        # 0, so the measured weights are split over TP instead of dropped.
        m = oss_meshes.ModelShape(num_layers=10,
                                  num_heads=8,
                                  num_kv_heads=8,
                                  head_dim=128)
        est = oss_meshes.hbm_estimate(m,
                                      oss_meshes.Mesh(tp=4, dp=1),
                                      _HBM,
                                      weights_gib=40.0)
        self.assertAlmostEqual(est.weights_gib_per_device, 10.0)

    def test_tp1_is_scoped_to_tpu7x(self):
        m = oss_meshes.ModelShape(num_heads=8, num_kv_heads=8, head_dim=128)

        def rejected(accelerator):
            rec = oss_meshes.evaluate_mesh(m,
                                           oss_meshes.Mesh(tp=1, dp=1),
                                           hbm_gib=_HBM,
                                           framework='vllm_torchtpu',
                                           image='sha256:0123abcd',
                                           accelerator=accelerator)
            return [r['id'] for r in rec['rejected_by']]

        self.assertIn('torchtpu_tp1_no_layout', rejected('tpu7x'))
        self.assertIn('torchtpu_tp1_no_layout', rejected(None))  # unknown
        self.assertNotIn('torchtpu_tp1_no_layout', rejected('tpu-v6e-slice'))
        self.assertEqual(oss_meshes.generation('v5litepod'), 'v5e')

    def test_d8_packing_read_from_findings_json(self):
        # The analyzer's findings.json labels evidence `metric`, not `name`.
        d8 = {
            'findings': [{
                'detector_id':
                'D8_kv_head_padding',
                'evidence': [{
                    'metric': 'KV packing factor',
                    'value': 4,
                    'unit': '',
                    'detail': 'fp8'
                }],
            }]
        }
        self.assertEqual(oss_meshes.kv_head_padding(d8), 4)

    def test_d8_packing_unknown_without_evidence(self):
        d8 = {'findings': [{'detector_id': 'D8_kv_head_padding'}]}
        self.assertIsNone(oss_meshes.kv_head_padding(d8))

    def test_kv_waste_counts_global_heads(self):
        # Local heads fill the bf16 packing at TP 8 (2 per device), but 4
        # global heads leave half a head per device: replicated rows.
        ctx = oss_meshes._Context(  # pylint: disable=protected-access
            **{
                f.name: None
                for f in dataclasses.fields(oss_meshes._Context)  # pylint: disable=protected-access
                if f.default is dataclasses.MISSING
            },
            kv_packing=2,
            kv_heads=16,
            head_dim=256,
            global_kv_heads=4,
            global_head_dim=512)
        self.assertGreater(oss_meshes._kv_waste(ctx, 8), 0)  # pylint: disable=protected-access
        local_only = dataclasses.replace(ctx, global_kv_heads=0)
        self.assertEqual(oss_meshes._kv_waste(local_only, 8), 0)  # pylint: disable=protected-access

    def test_expert_parallel_costs_one_change(self):
        # EP = TP x PCP x DP follows from the mesh: turning it on is one flag.
        r = oss_meshes.enumerate_oss_meshes(_config('gpt-oss-20b.json'),
                                            devices=8,
                                            hbm_gib=_HBM,
                                            baseline={
                                                'tp': 8,
                                                'dp': 1
                                            },
                                            image='sha256:7cb2b493')
        self.assertIn('TP8xDP1+EP8', [c['label'] for c in r['candidates']])

    def test_dp_hang_is_image_scoped(self):
        for image, feasible in (
            ('sha256:581bcde5aa', False),
            ('us-docker.pkg.dev/x/vllm@sha256:ec855bc5ff', False),
            ('sha256:107753fc', True),
            (None, True),
        ):
            with self.subTest(image=image):
                r = oss_meshes.enumerate_oss_meshes(
                    _config('gemma-3-27b-it.json'),
                    devices=8,
                    hbm_gib=_HBM,
                    baseline={
                        'tp': 8,
                        'dp': 1
                    },
                    image=image,
                )
                rec = _by_label(r)['TP4xDP2']
                self.assertEqual(rec['feasible'], feasible)
                ids = [x['id'] for x in rec['rejected_by'] + rec['warnings']]
                self.assertIn('dp_engine_hang', ids)

    def test_head_divisibility(self):
        m = oss_meshes.ModelShape(num_heads=24, num_kv_heads=4)
        self.assertEqual(
            oss_meshes.head_divisibility(m, oss_meshes.Mesh(16, 1)),
            ['num_attention_heads=24 % tp=16 != 0'],
        )
        self.assertFalse(oss_meshes.head_divisibility(m, oss_meshes.Mesh(8,
                                                                         1)))

    def test_constraint_table_records_image(self):
        for c in oss_meshes.KERNEL_CONSTRAINTS:
            self.assertTrue(c.failure_signature, c.id)
            self.assertTrue(c.source, c.id)
            if not c.structural:
                self.assertTrue(c.observed_on, c.id)

    def test_gemma4_per_point_regime_split(self):
        # Measured 1016a/1016b (TP4xDP2 -> TP2xDP4): +27.8% at 8k1k c128,
        # -24.9% at 1k1k c32.
        r = oss_meshes.enumerate_oss_meshes(
            _config('gemma-4-31B-it.json'),
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            serving=_D7_PREFILL,
            points=[
                {
                    'isl': 8192,
                    'osl': 1024,
                    'c': 128
                },
                {
                    'isl': 1024,
                    'osl': 1024,
                    'c': 32
                },
            ],
        )
        self.assertEqual([p['label'] for p in r['points']],
                         ['8k1k c128', '1k1k c32'])
        # The first point is the main point when no --input_len is given.
        self.assertEqual(r['regime'], 'prefill_heavy')
        by_label = {c['label']: c for c in r['candidates']}
        c = by_label['TP2xDP4']
        pp = c['per_point_assessment']
        self.assertEqual(pp['8k1k c128']['regime'], 'prefill_heavy')
        self.assertEqual(pp['8k1k c128']['expected_direction'], 'positive')
        self.assertIn('D7', pp['8k1k c128']['rationale'])
        self.assertEqual(pp['1k1k c32']['regime'], 'balanced')
        self.assertEqual(pp['1k1k c32']['expected_direction'], 'negative')
        self.assertIn('D7 not credited', pp['1k1k c32']['rationale'])
        self.assertIn('HBM-bound decode', pp['1k1k c32']['rationale'])
        self.assertTrue(c['workload_dependent'])
        self.assertIn('reduction order changes', c['determinism_risk'])
        self.assertIn('greedy outputs may differ', ' '.join(c['risks']))

    def test_points_only_low_concurrency_balanced_keeps_mesh(self):
        r = oss_meshes.enumerate_oss_meshes(
            _config('gemma-4-31B-it.json'),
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
            points=[{
                'input_len': 1024,
                'output_len': 1024,
                'concurrency': 32
            }],
        )
        # Single-point scoring still credits D7 on balanced traffic; the per-point
        # assessment is what shows the decode regression.
        by_label = {c['label']: c for c in r['candidates']}
        a = by_label['TP2xDP4']['per_point_assessment']['1k1k c32']
        self.assertEqual(a['expected_direction'], 'negative')
        self.assertFalse(by_label['TP2xDP4']['workload_dependent'])

    def test_single_point_output_unchanged_without_points(self):
        r = oss_meshes.enumerate_oss_meshes(
            _config('gemma-4-31B-it.json'),
            devices=8,
            hbm_gib=_HBM,
            baseline={
                'tp': 4,
                'dp': 2
            },
            serving=_D7_PREFILL,
            input_len=8192,
            output_len=1024,
            concurrency=128,
        )
        c = r['candidates'][0]
        self.assertNotIn('per_point_assessment', c)
        self.assertNotIn('workload_dependent', c)
        self.assertEqual(r['points'], [])
        self.assertEqual(c['score'], 0.75)

    def test_point_parsing(self):
        p = oss_meshes.Point.from_dict({'isl': 1000, 'osl': 2048, 'c': 4})
        self.assertEqual(p.label, '1000/2k c4')
        p = oss_meshes.Point.from_dict({
            'isl': 1024,
            'osl': 1024,
            'c': 4,
            'label': 'chat'
        })
        self.assertEqual(p.label, 'chat')
        with self.assertRaisesRegex(ValueError, 'lacks'):
            oss_meshes.Point.from_dict({'isl': 1024, 'c': 4})
        with self.assertRaisesRegex(ValueError, 'positive'):
            oss_meshes.Point.from_dict({'isl': 0, 'osl': 1, 'c': 1})

    def test_determinism_risk_only_for_tp_dp_changes(self):
        base = oss_meshes.Mesh(4, 2)
        self.assertIsNone(
            oss_meshes.determinism_risk(oss_meshes.Mesh(4, 2), base))
        self.assertIsNone(
            oss_meshes.determinism_risk(oss_meshes.Mesh(4, 2, ep=8), base))
        self.assertIn(
            'TP4xDP2 -> TP2xDP4',
            oss_meshes.determinism_risk(oss_meshes.Mesh(2, 4), base),
        )

    def test_a_truncated_digest_matches_nothing(self):
        digests = ('sha256:581bcde5', )
        self.assertTrue(
            oss_meshes._image_matches('repo/img@sha256:581bcde5ff', digests))
        self.assertFalse(oss_meshes._image_matches('sha256:5', digests))
        self.assertFalse(oss_meshes._image_matches('sha256:581b', digests))

    def test_max_candidates_is_the_callers_budget(self):
        # gpt-oss-20b on 16 devices from TP8xDP2: six meshes are argued for.
        kwargs = dict(devices=16,
                      hbm_gib=_HBM,
                      baseline={
                          'tp': 8,
                          'dp': 2
                      },
                      serving=_D7_PREFILL,
                      input_len=8192,
                      output_len=1024,
                      concurrency=128)
        cfg = _config('gpt-oss-20b.json')
        default = oss_meshes.enumerate_oss_meshes(cfg, **kwargs)
        self.assertEqual(len(default['candidates']), oss_meshes.MAX_CANDIDATES)
        five = oss_meshes.enumerate_oss_meshes(cfg, max_candidates=5, **kwargs)
        self.assertEqual(len(five['candidates']), 5)
        self.assertEqual([c['rank'] for c in five['candidates']],
                         [1, 2, 3, 4, 5])
        # The first three are the default's: a larger budget only appends.
        self.assertEqual([c['label'] for c in five['candidates'][:3]],
                         [c['label'] for c in default['candidates']])
        everything = oss_meshes.enumerate_oss_meshes(cfg,
                                                     max_candidates=99,
                                                     **kwargs)
        unverified = [
            c for c in everything['candidates'] if c['unverified_on_torch_tpu']
        ]
        self.assertLessEqual(len(unverified),
                             oss_meshes.MAX_UNVERIFIED_CANDIDATES)

    def test_gdn_v3_triangular_block_is_image_scoped(self):
        for image, rejected in (
            ('sha256:107753fc', True),
            ('sha256:51a392f6', False),
            (None, False),
        ):
            with self.subTest(image=image):
                r = oss_meshes.enumerate_oss_meshes(
                    _config('Qwen3.8-27B.json'),
                    devices=8,
                    hbm_gib=_HBM,
                    baseline={
                        'tp': 4,
                        'dp': 2
                    },
                    image=image,
                )
                rec = _by_label(r)['TP2xDP4']
                self.assertEqual(rec['feasible'], not rejected)
                where = 'rejected_by' if rejected else 'warnings'
                self.assertIn('gdn_v3_triangular_block',
                              [x['id'] for x in rec[where]])

    def test_tp1_with_ep_allowed_on_tpu7x_while_dense_tp1_refused(self):
        m = oss_meshes.ModelShape(num_heads=64,
                                  num_kv_heads=64,
                                  head_dim=192,
                                  num_experts=256,
                                  use_mla=True,
                                  kv_lora_rank=512,
                                  qk_rope_head_dim=64)
        dense_tp1 = oss_meshes.evaluate_mesh(m,
                                             oss_meshes.Mesh(tp=1, dp=16),
                                             hbm_gib=_HBM,
                                             framework='vllm_torchtpu',
                                             image='sha256:51a392f6',
                                             accelerator='tpu7x')
        self.assertIn('torchtpu_tp1_no_layout',
                      [r['id'] for r in dense_tp1['rejected_by']])
        ep_tp1 = oss_meshes.evaluate_mesh(m,
                                          oss_meshes.Mesh(tp=1, dp=16, ep=16),
                                          hbm_gib=_HBM,
                                          framework='vllm_torchtpu',
                                          image='sha256:51a392f6',
                                          accelerator='tpu7x')
        self.assertNotIn('torchtpu_tp1_no_layout',
                         [r['id'] for r in ep_tp1['rejected_by']])

    def test_fp8_moe_mla_hbm_fits_lower_tp_ep_meshes(self):
        # GLM-5.2-FP8 style shape: dtype=bfloat16 + quantization_config fp8,
        # 78 layers (3 dense + 75 MoE with 256 routed + 1 shared expert), MLA.
        glm52_cfg = {
            'model_type': 'glm_moe_dsa',
            'dtype': 'bfloat16',
            'quantization_config': {
                'quant_method': 'fp8',
                'fmt': 'e4m3',
            },
            'hidden_size': 6144,
            'intermediate_size': 12288,
            'moe_intermediate_size': 2048,
            'num_hidden_layers': 78,
            'num_attention_heads': 64,
            'num_key_value_heads': 64,
            'head_dim': 192,
            'n_routed_experts': 256,
            'n_shared_experts': 1,
            'first_k_dense_replace': 3,
            'moe_layer_freq': 1,
            'kv_lora_rank': 512,
            'qk_rope_head_dim': 64,
            'index_head_dim': 128,
            'index_topk': 2048,
            'tie_word_embeddings': False,
            'vocab_size': 154880,
        }
        m = oss_meshes.ModelShape.from_hf_config(glm52_cfg)
        self.assertEqual((m.linear_weight_bytes, m.expert_weight_bytes),
                         (1.0, 1.0))
        self.assertEqual(m.num_moe_layers, 75)
        self.assertTrue(m.use_mla)
        est = oss_meshes.hbm_estimate(m,
                                      oss_meshes.Mesh(tp=2, dp=8, ep=16),
                                      _HBM,
                                      max_len=9216,
                                      concurrency=64,
                                      kv_dtype_bytes=1)
        self.assertTrue(est.fits_weights)
        self.assertTrue(est.kv_ok)
        self.assertLess(est.weights_gib_per_device, 65.0)
        est_tp1 = oss_meshes.hbm_estimate(m,
                                          oss_meshes.Mesh(tp=1, dp=16, ep=16),
                                          _HBM,
                                          max_len=9216,
                                          concurrency=64,
                                          kv_dtype_bytes=1)
        self.assertTrue(est_tp1.fits_weights)
        self.assertTrue(est_tp1.kv_ok)

    def test_quantized_weight_bytes_and_aligned_mla_kv(self):
        self.assertEqual(
            oss_meshes.quantized_weight_bytes({'quant_method': 'fp8'}),
            (1.0, 1.0))
        self.assertEqual(
            oss_meshes.quantized_weight_bytes({'quant_method': 'fbgemm_fp8'}),
            (1.0, 1.0))
        lin_mx, exp_mx = oss_meshes.quantized_weight_bytes(
            {'quant_method': 'mxfp4'})
        self.assertIsNone(lin_mx)
        self.assertAlmostEqual(exp_mx, 0.5 + 1 / 32)
        self.assertEqual(
            oss_meshes.quantized_weight_bytes({
                'quant_method': 'awq',
                'bits': 4
            }), (0.5, 0.5))
        self.assertEqual(
            oss_meshes.quantized_weight_bytes({
                'quant_method': 'gptq',
                'bits': 8
            }), (1.0, 1.0))
        lin_ct, exp_ct = oss_meshes.quantized_weight_bytes({
            'quant_method': 'compressed-tensors',
            'config_groups': {
                'g0': {
                    'weights': {
                        'num_bits': 4
                    }
                }
            },
        })
        self.assertAlmostEqual(lin_ct, 0.5 + 1 / 32)
        self.assertAlmostEqual(exp_ct, 0.5 + 1 / 32)
        self.assertEqual(oss_meshes.quantized_weight_bytes(None), (None, None))

        # MLA KV bytes/token matches sol_analyzer formula:
        # (kv_lora_rank + rope_pad) * kv_b + (index_head_dim + 4).
        m_mla = oss_meshes.ModelShape(use_mla=True,
                                      kv_lora_rank=512,
                                      qk_rope_head_dim=64,
                                      index_head_dim=128)
        self.assertEqual(
            oss_meshes.mla_kv_bytes_per_token(m_mla, kv_dtype_bytes=1),
            (512 + 64) * 1 + (128 + 4))
        m_nope = oss_meshes.ModelShape(use_mla=True,
                                       kv_lora_rank=512,
                                       qk_rope_head_dim=0,
                                       index_head_dim=0)
        self.assertEqual(
            oss_meshes.mla_kv_bytes_per_token(m_nope, kv_dtype_bytes=2),
            (512 + 64) * 2)


class LayerScheduleTest(unittest.TestCase):

    def test_the_config_states_its_layers(self):
        sched = oss_meshes.layer_schedule
        self.assertEqual(
            sched({'layer_types': ['attention', 'linear_attention']}, 2),
            ('full_attention', 'linear_attention'))
        self.assertEqual(
            sched({
                'full_attention_interval': 2,
                'linear_num_value_heads': 8
            }, 2), ('linear_attention', 'full_attention'))
        self.assertEqual(sched({}, 4), ())

    def test_state_layers_add_no_kv_per_token(self):
        # Replacing attention layers by state layers only lowers the KV
        # cache, in proportion to the attention layers left.
        base = {
            'hidden_size': 2048,
            'num_hidden_layers': 12,
            'num_attention_heads': 16,
            'num_key_value_heads': 4,
            'head_dim': 128,
            'intermediate_size': 6144,
            'vocab_size': 32000,
        }
        mesh = oss_meshes.Mesh(1, 1)
        full = oss_meshes.kv_bytes_per_token_per_device(
            oss_meshes.ModelShape.from_hf_config(base), mesh)
        for state in ('linear_attention', 'mamba'):
            for every in (1, 2, 3, 4, 6, 12):
                types = [
                    'full_attention' if (i + 1) % every == 0 else state
                    for i in range(12)
                ]
                m = oss_meshes.ModelShape.from_hf_config(
                    dict(base, layer_types=types))
                self.assertEqual(
                    oss_meshes.kv_bytes_per_token_per_device(m, mesh) * every,
                    full, state)


_MLA = {
    'model_type': 'synthetic_mla_moe',
    'hidden_size': 7168,
    'num_hidden_layers': 78,
    'first_k_dense_replace': 3,
    'num_attention_heads': 128,
    'num_key_value_heads': 128,
    'q_lora_rank': 1536,
    'kv_lora_rank': 512,
    'qk_rope_head_dim': 64,
    'qk_nope_head_dim': 128,
    'v_head_dim': 128,
    'intermediate_size': 18432,
    'n_routed_experts': 256,
    'num_experts_per_tok': 8,
    'moe_intermediate_size': 1776,
    'n_shared_experts': 1,
    'vocab_size': 129280,
    'tie_word_embeddings': False,
    'torch_dtype': 'bfloat16',
    'quantization_config': {
        'quant_method': 'fp8'
    },
}


class MlaWeightTest(unittest.TestCase):
    """MLA attention is counted from its low-rank projections."""

    @staticmethod
    def _attn(cfg):
        m = oss_meshes.ModelShape.from_hf_config(cfg)
        return oss_meshes._attn_params_per_layer(m, m.num_kv_heads, m.head_dim)

    def test_projection_count_on_unseen_shapes(self):
        for h, n, q_rank, kv_rank in ((7168, 128, 1536, 512),
                                      (4096, 32, 0, 256), (2048, 16, 768,
                                                           128)):
            with self.subTest(h=h, n=n, q_rank=q_rank):
                cfg = dict(_MLA,
                           hidden_size=h,
                           num_attention_heads=n,
                           num_key_value_heads=n,
                           q_lora_rank=q_rank,
                           kv_lora_rank=kv_rank)
                q = (h * q_rank + q_rank * n * 192 if q_rank else h * n * 192)
                want = q + h * (kv_rank + 64) + kv_rank * n * 256 + n * 128 * h
                self.assertEqual(self._attn(cfg), want)
                # No per-head K/V projection from the hidden state: the KV
                # head count of the config does not move it.
                self.assertEqual(self._attn(dict(cfg, num_key_value_heads=1)),
                                 want)
                self.assertLess(
                    self._attn(dict(cfg, kv_lora_rank=kv_rank // 2)), want)

    def test_a_measured_start_is_reproduced(self):
        # An fp8 MLA MoE checkpoint of 703.74 GiB at TP1 x DP16 with EP16,
        # 0.9 utilization and an fp8 cache loaded 62.5 GiB per rank and
        # reported 545,792 KV tokens per rank.
        m = oss_meshes.ModelShape.from_hf_config(_MLA)
        dense, experts = oss_meshes.weight_bytes(m)
        self.assertAlmostEqual((dense + experts) / 2**30, 703.74, delta=7)
        est = oss_meshes.hbm_estimate(m,
                                      oss_meshes.Mesh(tp=1, dp=16, ep=16),
                                      94.75,
                                      gpu_memory_utilization=0.9,
                                      reserve_gib=0.0,
                                      kv_dtype_bytes=1)
        self.assertAlmostEqual(est.weights_gib_per_device,
                               62.5,
                               delta=62.5 * 0.05)
        self.assertAlmostEqual(est.kv_tokens_per_replica,
                               545792,
                               delta=545792 * 0.1)


if __name__ == '__main__':
    unittest.main()

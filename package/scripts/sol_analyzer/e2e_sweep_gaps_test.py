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
"""Unit tests for steady-state E2E sharding sweeps and multi-phase gap ranking."""

from __future__ import annotations

import json
import pathlib
import sys
import types
import unittest
from unittest import mock

_SELF_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SELF_DIR not in sys.path:
    sys.path.insert(0, _SELF_DIR)

import e2e_format  # noqa: E402
import e2e_gaps  # noqa: E402
import e2e_sweep  # noqa: E402
import fixtures_for_test as fx  # noqa: E402
import hf_model  # noqa: E402
import roofline_model  # noqa: E402
import tpu_attribution  # noqa: E402
import tpu_op_match  # noqa: E402
import xprof_reader  # noqa: E402


def _qwen_phases():
    dec_ex = hf_model.extract(fx.QWEN36_JSON,
                              fx.BASE_SERVING_JSON,
                              phase='decode')
    pf_ex = hf_model.extract(fx.QWEN36_JSON,
                             fx.BASE_SERVING_JSON,
                             phase='prefill')
    assert dec_ex.program is not None and pf_ex.program is not None
    dec_roof = roofline_model.evaluate(dec_ex.params,
                                       list(dec_ex.program.collectives),
                                       program=dec_ex.program)
    pf_roof = roofline_model.evaluate(pf_ex.params,
                                      list(pf_ex.program.collectives),
                                      program=pf_ex.program)
    ss = roofline_model.steady_state_e2e(dec_ex.program, pf_ex.program)
    return ss, pf_roof, list(pf_ex.program.collectives), dec_roof, list(
        dec_ex.program.collectives)


class E2ESweepGapsTest(unittest.TestCase):

    def test_e2e_sweep_picks_tp2_at_c256_and_reports_dual_ceilings(self):
        report = e2e_sweep.run_e2e_sweep(
            fx.QWEN36_JSON,
            fx.BASE_SERVING_JSON,
            allowed_precisions=('bf16', 'fp8_selective', 'fp8_full'),
            concurrency=256,
            chunk_budget=2048,
            isl=8192,
            osl=1024,
        )
        self.assertFalse(report.precision_locked)
        self.assertFalse(report.sharding_changes_with_precision)
        self.assertIsNotNone(report.baseline_best)
        self.assertIsNotNone(report.target_best)
        assert report.baseline_best is not None
        assert report.target_best is not None
        self.assertEqual(report.baseline_best.result.label, 'TP2xDP4')
        self.assertEqual(report.target_best.result.label, 'TP2xDP4')
        self.assertGreater(
            report.target_best.result.output_tok_s,
            report.baseline_best.result.output_tok_s * 1.6,
        )
        payload = report.to_dict()
        self.assertEqual(payload['schema_version'], e2e_sweep.SCHEMA_VERSION)
        self.assertIn('grid', payload)
        self.assertIn('E2E Sharding x Precision Sweep',
                      e2e_format.format_e2e_sweep(report))

    def test_e2e_sweep_detects_sharding_flip_at_high_concurrency(self):
        report = e2e_sweep.run_e2e_sweep(
            fx.QWEN36_JSON,
            fx.BASE_SERVING_JSON,
            allowed_precisions=('bf16', 'fp8_full'),
            concurrency=768,
            chunk_budget=2048,
            isl=8192,
            osl=1024,
        )
        assert report.baseline_best is not None
        assert report.target_best is not None
        self.assertNotEqual(report.baseline_best.result.label, 'TP1xDP8')
        self.assertEqual(report.target_best.result.label, 'TP1xDP8')
        self.assertTrue(report.sharding_changes_with_precision)

    def test_e2e_sweep_respects_locked_precision(self):
        report = e2e_sweep.run_e2e_sweep(
            fx.QWEN36_JSON,
            fx.BASE_SERVING_JSON,
            allowed_precisions=('bf16', ),
        )
        self.assertTrue(report.precision_locked)
        self.assertFalse(report.sharding_changes_with_precision)
        self.assertEqual(report.allowed_precisions, ('bf16', ))

    def test_e2e_sweep_rejects_invalid_presets(self):
        for name, presets in (
            ('empty_presets', ()),
            ('unknown_preset', ('int3_bogus', )),
            ('dropped_alias', ('fp8_fused', )),
        ):
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    e2e_sweep.run_e2e_sweep(
                        fx.QWEN36_JSON,
                        fx.BASE_SERVING_JSON,
                        allowed_precisions=presets,
                    )

    def test_combine_e2e_gaps_weights_ragged_decode_at_100pct(self):
        fp8_serving = json.dumps({
            'model': 'Qwen/Qwen3.6-27B',
            'hardware': 'tpu7x=2x2x1',
            'tp': 2,
            'batch': 256,
            'prompt_len': 8192,
            'output_len': 1024,
            'prefill_tokens': 2048,
            'weight_dtype': 'fp8',
            'act_dtype': 'fp8',
            'kv_cache_dtype': 'fp8',
            'gdn_state_dtype': 'bf16',
            'mlp_dtype': 'fp8',
            'attn_proj_dtype': 'fp8',
            'gdn_in_proj_dtype': 'fp8',
            'gdn_ba_proj_dtype': 'bf16',
            'gdn_out_proj_dtype': 'bf16',
            'lm_head_dtype': 'bf16',
            'hbm_reserved_gib': 11.7,
        })
        dec_ex = hf_model.extract(fx.QWEN36_JSON, fp8_serving, phase='decode')
        pf_ex = hf_model.extract(fx.QWEN36_JSON, fp8_serving, phase='prefill')
        assert dec_ex.program is not None and pf_ex.program is not None
        dec_colls = list(dec_ex.program.collectives)
        pf_colls = list(pf_ex.program.collectives)
        dec_roof = roofline_model.evaluate(dec_ex.params,
                                           dec_colls,
                                           program=dec_ex.program)
        pf_roof = roofline_model.evaluate(pf_ex.params,
                                          pf_colls,
                                          program=pf_ex.program)
        ss = roofline_model.steady_state_e2e(dec_ex.program, pf_ex.program)

        pf_sol = {o.key: o.t_ms for o in pf_roof.ops_mean}
        dec_sol = {o.key: o.t_ms for o in dec_roof.ops_mean}
        pf_measured = dict(pf_sol)
        pf_measured['attn_prefill'] = pf_sol['attn_prefill'] + 3.2
        pf_measured['ovh_runtime'] = 2.0
        dec_measured = dict(dec_sol)
        dec_measured['gdn_recurrence'] = dec_sol['gdn_recurrence'] + 1.5
        dec_measured['ovh_runtime'] = 0.5

        pf_xr = fx.make_xprof_result(
            pf_measured,
            row_tops={
                'ovh_runtime': [('gdn_2d_wrapper', 1.4), ('rpam_copy', 0.6)]
            },
        )
        dec_xr = fx.make_xprof_result(
            dec_measured,
            row_tops={'ovh_runtime': [('mrope_copy', 0.5)]},
        )

        report = e2e_gaps.combine_e2e_gaps(
            ss,
            pf_result=pf_xr,
            pf_roofline=pf_roof,
            pf_specs=pf_colls,
            dec_result=dec_xr,
            dec_roofline=dec_roof,
            dec_specs=dec_colls,
            pf_hlo_ok=True,
            dec_hlo_ok=True,
            target_sol_tps=14317.0,
        )
        keys = [g.key for g in report.gaps]
        self.assertEqual(keys[0], 'gdn_recurrence')
        self.assertEqual(report.gaps[0].weight_rule, 'ragged_decode_100pct')
        self.assertAlmostEqual(report.gaps[0].e2e_delta_ms, 1.5, places=2)
        self.assertEqual(keys[1], 'attn_prefill')
        self.assertEqual(report.gaps[1].weight_rule, 'prefill_only')
        self.assertAlmostEqual(
            report.gaps[1].e2e_delta_ms,
            ss.mixed_step_frac * 3.2,
            places=2,
        )
        self.assertEqual([g.key for g in report.unmodeled_gaps],
                         ['ovh_runtime'])
        self.assertTrue(report.unmodeled_gaps[0].sub_ops)
        self.assertLess(report.coverage_pct, 100.0)
        self.assertGreater(report.coverage_pct, 80.0)
        payload = report.to_dict()
        self.assertEqual(payload['stopping_signal']['top_decode_gap_key'],
                         'gdn_recurrence')
        self.assertEqual(payload['stopping_signal']['recommended_route'],
                         'kernel')
        self.assertIn('E2E-Weighted Biggest Gaps',
                      e2e_format.format_e2e_gaps(report))

    def test_summarize_mixed_session_detects_step_mix_and_decode_spills(self):
        durations_ms = [
            0.2, 74.0, 0.5, 14.0, 14.2, 13.9, 21.0, 76.0, 14.1, 14.0
        ]
        runs = []
        t_ps = 0
        for idx, dur_ms in enumerate(durations_ms):
            dur_ps = int(dur_ms * 1e9)
            runs.append(
                xprof_reader.ProgramRun(
                    program_id=idx,
                    name=f'prog_{idx}',
                    start_ps=t_ps,
                    end_ps=t_ps + dur_ps,
                ))
            t_ps += dur_ps
        stats = e2e_gaps.summarize_mixed_session([
            xprof_reader.CoreTrace(device='/device:TPU:0', runs=runs, ops=[])
        ])
        assert stats is not None
        self.assertEqual(stats.total_steps, 8)
        self.assertEqual(stats.mixed_steps, 2)
        self.assertEqual(stats.decode_steps, 6)
        self.assertAlmostEqual(stats.empirical_f_mix, 0.25, places=3)
        self.assertEqual(stats.decode_spill_steps, 1)

    def test_incomplete_model_config_raises_clean_error(self):
        bad_cfg = json.dumps({
            'model_type': 'llama4_unknown',
            'num_hidden_layers': 4
        })
        with self.assertRaisesRegex(
                e2e_sweep.UnsupportedModelFamilyError,
                'missing required Transformer fields',
        ):
            e2e_sweep.run_e2e_sweep(bad_cfg, fx.BASE_SERVING_JSON)

    def test_generic_llama3_70b_e2e_sweep_works_without_model_type_allowlist(
        self, ):
        serving = json.dumps({
            'model': 'meta-llama/Llama-3.1-70B-Instruct',
            'hardware': 'tpu7x=2x2x1',
            'tp': 4,
            'batch': 256,
            'prompt_len': 4096,
            'output_len': 1024,
            'prefill_tokens': 2048,
        })
        report = e2e_sweep.run_e2e_sweep(
            fx.LLAMA3_70B_JSON,
            serving,
            allowed_precisions=('bf16', 'fp8_full'),
            concurrency=256,
        )
        assert report.baseline_best is not None and report.target_best is not None
        self.assertTrue(report.baseline_best.result.fits_hbm)
        self.assertGreater(
            report.target_best.result.output_tok_s,
            report.baseline_best.result.output_tok_s,
        )

    def test_gemma4_sweep_and_moe_routing_skew_calibration(self):
        serving = json.dumps({
            'model': 'google/gemma-4-26B-A4B-it',
            'hardware': 'tpu7x=1x1x1',
            'tp': 2,
            'ep': 1,
            'batch': 32,
            'prompt_len': 1024,
            'output_len': 1024,
            'prefill_tokens': 2048,
            'weight_dtype': 'fp8',
            'act_dtype': 'fp8',
            'kv_cache_dtype': 'fp8',
        })
        sweep = e2e_sweep.run_e2e_sweep(
            fx.GEMMA4_26B_JSON,
            serving,
            allowed_precisions=('bf16', 'fp8_full'),
            concurrency=32,
            isl=1024,
            osl=1024,
        )
        self.assertIsNotNone(sweep.target_best)
        self.assertIn('EP1xETP', e2e_format.format_e2e_sweep(sweep))

        dec_ex = hf_model.extract(fx.GEMMA4_26B_JSON, serving, phase='decode')
        pf_ex = hf_model.extract(fx.GEMMA4_26B_JSON, serving, phase='prefill')
        assert dec_ex.program is not None and pf_ex.program is not None
        dec_colls = list(dec_ex.program.collectives)
        pf_colls = list(pf_ex.program.collectives)
        dec_roof = roofline_model.evaluate(dec_ex.params,
                                           dec_colls,
                                           program=dec_ex.program)
        pf_roof = roofline_model.evaluate(pf_ex.params,
                                          pf_colls,
                                          program=pf_ex.program)
        ss = roofline_model.steady_state_e2e(dec_ex.program, pf_ex.program)
        pf_sol = {o.key: o.t_ms for o in pf_roof.ops_mean}
        dec_sol = {o.key: o.t_ms for o in dec_roof.ops_mean}

        dec_meas = dict(dec_sol)
        dec_meas['moe_gate_up'] = dec_sol['moe_gate_up'] * 0.98
        dec_meas['moe_down'] = dec_sol['moe_down'] * 1.40
        dec_meas['ovh_runtime'] = 0.8

        report_unscaled = e2e_gaps.combine_e2e_gaps(
            ss,
            pf_result=fx.make_xprof_result(pf_sol),
            pf_roofline=pf_roof,
            pf_specs=pf_colls,
            dec_result=fx.make_xprof_result(dec_meas),
            dec_roofline=dec_roof,
            dec_specs=dec_colls,
            pf_hlo_ok=True,
            dec_hlo_ok=True,
        )
        self.assertIsNone(report_unscaled.moe_decode_routing_scale)
        self.assertTrue(
            any(n.key == 'moe_gate_up' for n in report_unscaled.negative_gaps))
        self.assertTrue(
            any('Zipf routing' in w for w in report_unscaled.warnings))

        report = e2e_gaps.combine_e2e_gaps(
            ss,
            pf_result=fx.make_xprof_result(pf_sol),
            pf_roofline=pf_roof,
            pf_specs=pf_colls,
            dec_result=fx.make_xprof_result(dec_meas),
            dec_roofline=dec_roof,
            dec_specs=dec_colls,
            pf_hlo_ok=True,
            dec_hlo_ok=True,
            moe_active_expert_frac=0.45,
        )
        self.assertAlmostEqual(report.moe_decode_routing_scale or 0.0, 0.45)
        sig = report.to_dict()['stopping_signal']
        self.assertIn(sig['top_actionable_gap_key'],
                      ('moe_gate_up', 'moe_down'))
        self.assertEqual(sig['recommended_route'], 'kernel')
        self.assertTrue(sig['continue_recommended'])

    def test_glm5_native_fp8_default_precisions_and_2x2x4_sweep(self):
        self.assertEqual(
            e2e_sweep.default_allowed_precisions(fx.GLM52_FP8_JSON),
            ('current', 'fp8_full'),
        )
        self.assertEqual(
            e2e_sweep.default_allowed_precisions(fx.QWEN36_JSON),
            e2e_sweep.DEFAULT_ALLOWED_PRECISIONS,
        )
        # compressed-tensors: fp8 when all its groups hold 8-bit floats.
        default = e2e_sweep.DEFAULT_ALLOWED_PRECISIONS
        for groups, want in (
            ((('float', 8), ), ('current', 'fp8_full')),
            ((('int', 8), ), default),
            ((('float', 4), ), default),
            ((('float', 8), ('int', 8)), default),
        ):
            packed = json.loads(fx.QWEN36_JSON)
            packed['quantization_config'] = {
                'quant_method': 'compressed-tensors',
                'config_groups': {
                    f'group_{i}': {
                        'weights': {
                            'type': kind,
                            'num_bits': bits
                        }
                    }
                    for i, (kind, bits) in enumerate(groups)
                },
            }
            self.assertEqual(
                e2e_sweep.default_allowed_precisions(json.dumps(packed)), want)
        serving = json.dumps({
            'model': 'zai-org/GLM-5-FP8',
            'hardware': 'tpu7x=2x2x4',
            'tp': 2,
            'ep': 32,
            'batch': 256,
            'prompt_len': 8192,
            'output_len': 1024,
            'prefill_tokens': 2048,
        })
        report = e2e_sweep.run_e2e_sweep(
            fx.GLM52_FP8_JSON,
            serving,
            allowed_precisions=e2e_sweep.default_allowed_precisions(
                fx.GLM52_FP8_JSON),
        )
        assert report.baseline_best is not None
        self.assertEqual(report.baseline_best.result.label, 'TP1xDP32·EP32')
        self.assertTrue(report.baseline_best.result.fits_hbm)
        report_tp2 = e2e_sweep.run_e2e_sweep(
            fx.GLM52_FP8_JSON,
            serving,
            allowed_precisions=e2e_sweep.default_allowed_precisions(
                fx.GLM52_FP8_JSON),
            min_tp=2,
        )
        assert report_tp2.baseline_best is not None
        self.assertEqual(report_tp2.baseline_best.result.label,
                         'TP2xDP16·EP32')
        self.assertTrue(report_tp2.baseline_best.result.fits_hbm)

    def test_stopping_signal_continues_for_large_or_target_headroom(self):

        def _make_report(
            *,
            achieved_current: float,
            achieved_target: float,
            top_pct: float,
            key: str = 'gdn_prefill',
        ) -> e2e_gaps.E2EGapsReport:
            gap = e2e_gaps.E2EGapEntry(
                rank=1,
                key=key,
                label=key,
                kind='row',
                weight_rule='prefill_only',
                pf_gap_ms=5.0,
                dec_gap_ms=0.0,
                pf_measured_ms=10.0,
                dec_measured_ms=0.0,
                e2e_delta_ms=5.0,
                e2e_delta_pct=top_pct,
                lever_hint='pallas_kernel',
                sub_ops=(),
            )
            return e2e_gaps.E2EGapsReport(
                label='TP2xDP4',
                analytical_f_mix=1.0,
                t_mix_sol_ms=50.0,
                t_dec_sol_ms=15.0,
                t_avg_sol_ms=50.0,
                t_mix_measured_ms=60.0,
                t_dec_measured_ms=18.0,
                t_avg_measured_ms=60.0,
                current_sol_tps=10000.0,
                target_sol_tps=16000.0,
                predicted_e2e_tps=achieved_current * 100.0,
                achieved_pct_current_sol=achieved_current,
                achieved_pct_target_sol=achieved_target,
                pf_hlo_ok=True,
                dec_hlo_ok=True,
                mixed_stats=None,
                gaps=(gap, ),
            )

        r_continue = _make_report(achieved_current=83.5,
                                  achieved_target=50.8,
                                  top_pct=8.1)
        self.assertTrue(
            r_continue.to_dict()['stopping_signal']['continue_recommended'])
        self.assertIn('50.8% target SOL',
                      e2e_format.format_e2e_gaps(r_continue))
        self.assertTrue(
            _make_report(achieved_current=86.0,
                         achieved_target=80.0,
                         top_pct=8.5).to_dict()['stopping_signal']
            ['continue_recommended'])
        self.assertTrue(
            _make_report(achieved_current=86.0,
                         achieved_target=55.0,
                         top_pct=5.0).to_dict()['stopping_signal']
            ['continue_recommended'])
        self.assertFalse(
            _make_report(achieved_current=88.0,
                         achieved_target=80.0,
                         top_pct=3.0).to_dict()['stopping_signal']
            ['continue_recommended'])

    def test_e2e_sweep_min_tp_bf16_fp8kv_and_gpu_mem_util(self):
        self.assertIn('bf16_fp8kv', e2e_sweep.DEFAULT_ALLOWED_PRECISIONS)
        report = e2e_sweep.run_e2e_sweep(
            fx.QWEN36_JSON,
            fx.BASE_SERVING_JSON,
            concurrency=768,
            chunk_budget=2048,
            isl=8192,
            osl=1024,
            min_tp=2,
            gpu_memory_utilization=0.80,
        )
        self.assertTrue(all(pt.result.tp >= 2 for pt in report.grid))
        self.assertIn('bf16_fp8kv', {pt.precision for pt in report.grid})
        self.assertLess(report.grid[0].result.hbm_avail_gb, 84.0)
        self.assertIn('ovh_act_quant', e2e_format.format_e2e_sweep(report))

    def test_ovh_ignored_by_stopping_signal_and_negative_gaps_warnings_surfaced(
        self, ):
        dec_ex = hf_model.extract(fx.QWEN36_JSON,
                                  fx.BASE_SERVING_JSON,
                                  phase='decode')
        pf_ex = hf_model.extract(fx.QWEN36_JSON,
                                 fx.BASE_SERVING_JSON,
                                 phase='prefill')
        assert dec_ex.program is not None and pf_ex.program is not None
        dec_roof = roofline_model.evaluate(dec_ex.params,
                                           list(dec_ex.program.collectives),
                                           program=dec_ex.program)
        pf_roof = roofline_model.evaluate(pf_ex.params,
                                          list(pf_ex.program.collectives),
                                          program=pf_ex.program)
        ss = roofline_model.steady_state_e2e(dec_ex.program, pf_ex.program)
        pf_sol = {o.key: o.t_ms for o in pf_roof.ops_mean}
        dec_sol = {o.key: o.t_ms for o in dec_roof.ops_mean}

        dec_meas = dict(dec_sol)
        dec_meas['mlp_down'] = dec_sol['mlp_down'] * 0.80
        dec_meas['ovh_unmodeled'] = 25.0
        pf_meas = dict(pf_sol)
        pf_meas['ovh_runtime'] = 20.0

        pf_xr = fx.make_xprof_result(pf_meas)
        pf_xr.warnings.append('synthetic prefill warning')
        dec_xr = fx.make_xprof_result(dec_meas)
        dec_xr.warnings.append('synthetic decode warning')

        report = e2e_gaps.combine_e2e_gaps(
            ss,
            pf_result=pf_xr,
            pf_roofline=pf_roof,
            pf_specs=list(pf_ex.program.collectives),
            dec_result=dec_xr,
            dec_roofline=dec_roof,
            dec_specs=list(dec_ex.program.collectives),
            pf_hlo_ok=True,
            dec_hlo_ok=True,
            profiled_devices=4,
        )
        payload = report.to_dict()
        sig = payload['stopping_signal']
        self.assertEqual(report.gaps, ())
        self.assertTrue(report.unmodeled_gaps)
        self.assertIsNone(sig['top_actionable_gap_key'])
        self.assertFalse(sig['continue_recommended'])
        self.assertGreater(sig['unmodeled_upper_bound_pct'], 40.0)
        self.assertLess(payload['coverage_pct'], 60.0)
        self.assertEqual(sig['sol_violation_count'], 1)
        self.assertEqual(payload['negative_gaps'][0]['key'], 'mlp_down')
        self.assertLess(payload['negative_gaps'][0]['delta_ms'], 0.0)
        self.assertIn('[prefill] synthetic prefill warning',
                      payload['warnings'])
        self.assertIn('[decode] synthetic decode warning', payload['warnings'])
        self.assertTrue(
            any('Partial device coverage' in w for w in payload['warnings']))

    def test_moe_equal_efficiency_and_ungated_zero_artifact(self):
        ungated_moe_cfg = json.dumps({
            'model_type': 'custom_ungated_moe',
            'dtype': 'bfloat16',
            'hidden_size': 2048,
            'intermediate_size': 4096,
            'moe_intermediate_size': 1024,
            'gated_mlp': False,
            'num_hidden_layers': 8,
            'num_attention_heads': 16,
            'num_key_value_heads': 4,
            'head_dim': 128,
            'num_local_experts': 32,
            'num_experts_per_tok': 4,
            'vocab_size': 32000,
        })
        serving = json.dumps({
            'hardware': 'tpu7x=1x1x1',
            'tp': 2,
            'ep': 1,
            'batch': 32,
            'prompt_len': 1024,
            'output_len': 512,
            'prefill_tokens': 2048,
        })
        dec_ex = hf_model.extract(ungated_moe_cfg, serving, phase='decode')
        pf_ex = hf_model.extract(ungated_moe_cfg, serving, phase='prefill')
        assert dec_ex.program is not None and pf_ex.program is not None
        dec_roof = roofline_model.evaluate(dec_ex.params,
                                           list(dec_ex.program.collectives),
                                           program=dec_ex.program)
        pf_roof = roofline_model.evaluate(pf_ex.params,
                                          list(pf_ex.program.collectives),
                                          program=pf_ex.program)
        ss = roofline_model.steady_state_e2e(dec_ex.program, pf_ex.program)
        pf_sol = {o.key: o.t_ms for o in pf_roof.ops_mean}
        dec_sol = {o.key: o.t_ms for o in dec_roof.ops_mean}

        rep_exact = e2e_gaps.combine_e2e_gaps(
            ss,
            pf_result=fx.make_xprof_result(pf_sol),
            pf_roofline=pf_roof,
            pf_specs=list(pf_ex.program.collectives),
            dec_result=fx.make_xprof_result(dec_sol),
            dec_roofline=dec_roof,
            dec_specs=list(dec_ex.program.collectives),
        )
        self.assertEqual(rep_exact.gaps, ())
        self.assertEqual(rep_exact.negative_gaps, ())

        dec_110 = dict(dec_sol)
        dec_110['moe_gate_up'] = dec_sol['moe_gate_up'] * 1.10
        dec_110['moe_down'] = dec_sol['moe_down'] * 1.10
        rep_110 = e2e_gaps.combine_e2e_gaps(
            ss,
            pf_result=fx.make_xprof_result(pf_sol),
            pf_roofline=pf_roof,
            pf_specs=list(pf_ex.program.collectives),
            dec_result=fx.make_xprof_result(dec_110),
            dec_roofline=dec_roof,
            dec_specs=list(dec_ex.program.collectives),
        )
        by_key = {g.key: g for g in rep_110.gaps}
        self.assertAlmostEqual(by_key['moe_gate_up'].dec_gap_ms,
                               dec_sol['moe_gate_up'] * 0.10,
                               places=4)
        self.assertAlmostEqual(by_key['moe_down'].dec_gap_ms,
                               dec_sol['moe_down'] * 0.10,
                               places=4)

    def test_online_fp8_with_a_bf16_cache_is_priced_apart(self):
        rep = e2e_sweep.run_e2e_sweep(
            fx.QWEN36_JSON,
            fx.BASE_SERVING_JSON,
            allowed_precisions=('fp8_online_unfused', 'fp8_online_bf16kv',
                                'fp8_full'),
            concurrency=256,
            min_tp=2,
        )
        by_p = {
            pt.precision: pt.result.output_tok_s
            for pt in rep.grid if pt.result.label == 'TP2xDP4'
        }
        self.assertLess(by_p['fp8_online_bf16kv'], by_p['fp8_online_unfused'])
        self.assertLess(by_p['fp8_online_unfused'], by_p['fp8_full'])

    def test_fp8_presets_decouple_ssm_state_and_routed_moe_act_quant(self):
        self.assertNotIn('fp8_fused', e2e_sweep.PRECISION_PRESETS)
        for p in ('fp8_w8a16', 'fp8_selective', 'fp8_online_unfused'):
            self.assertEqual(
                e2e_sweep.PRECISION_PRESETS[p].fields['gdn_state_dtype'],
                'fp32')
        rep = e2e_sweep.run_e2e_sweep(
            fx.QWEN36_JSON,
            fx.BASE_SERVING_JSON,
            allowed_precisions=(
                'bf16',
                'fp8_online_unfused',
                'fp8_selective',
                'fp8_full',
            ),
            concurrency=256,
            min_tp=2,
        )
        by_p = {
            pt.precision: pt
            for pt in rep.grid if pt.result.label == 'TP2xDP4'
        }
        self.assertEqual(by_p['fp8_online_unfused'].sol_level, 'L2_expected')
        self.assertEqual(by_p['fp8_selective'].sol_level, 'L1_practical')
        self.assertAlmostEqual(
            by_p['fp8_selective'].result.output_tok_s /
            by_p['fp8_online_unfused'].result.output_tok_s,
            1.12,
            places=2,
        )
        self.assertGreater(
            by_p['fp8_full'].result.output_tok_s,
            by_p['fp8_selective'].result.output_tok_s,
        )

        fp8_serving = json.dumps({
            'hardware': 'tpu7x=2x2x1',
            'tp': 2,
            'batch': 256,
            'weight_dtype': 'fp8',
            'act_dtype': 'fp8',
            'kv_cache_dtype': 'fp8',
        })
        ex = hf_model.extract(fx.MIXTRAL_8X7B_JSON,
                              fp8_serving,
                              phase='decode')
        assert ex.program is not None
        self.assertIn('moe_act_quant', {op.key for op in ex.program.ops})

    def test_max_num_seqs_slo_mtp_clock_mode_and_measured_mix(self):
        rep_mns = e2e_sweep.run_e2e_sweep(
            fx.QWEN36_JSON,
            fx.BASE_SERVING_JSON,
            allowed_precisions=('bf16', ),
            concurrency=1024,
            min_tp=2,
            max_num_seqs=32,
        )
        self.assertTrue(
            all(pt.result.n_dec_per_copy <= 32.0 + 1e-6
                for pt in rep_mns.grid))

        rep_slo = e2e_sweep.run_e2e_sweep(
            fx.QWEN36_JSON,
            fx.BASE_SERVING_JSON,
            allowed_precisions=('bf16', 'fp8_full'),
            concurrency=256,
            min_tp=2,
            max_ttft_ms=300.0,
            max_itl_ms=25.0,
        )
        self.assertTrue(rep_slo.slo_pareto()
                        and all(pt.meets_slo for pt in rep_slo.slo_pareto()))
        for pt in rep_slo.grid:
            self.assertGreaterEqual(pt.result.l0_sol_output_tok_s,
                                    pt.result.overlapped_output_tok_s)
            self.assertGreaterEqual(pt.result.overlapped_output_tok_s,
                                    pt.result.output_tok_s)

        rep_base = e2e_sweep.run_e2e_sweep(fx.QWEN36_JSON,
                                           fx.BASE_SERVING_JSON,
                                           allowed_precisions=('bf16', ),
                                           concurrency=16,
                                           min_tp=2)
        rep_mtp = e2e_sweep.run_e2e_sweep(
            fx.QWEN36_JSON,
            fx.BASE_SERVING_JSON,
            allowed_precisions=('bf16', ),
            concurrency=16,
            min_tp=2,
            mtp_tokens=2,
            mtp_acceptance_rate=0.85,
        )
        assert rep_base.baseline_best and rep_mtp.baseline_best
        self.assertGreater(rep_mtp.baseline_best.result.output_tok_s,
                           rep_base.baseline_best.result.output_tok_s)
        self.assertLess(rep_mtp.baseline_best.result.itl_ms,
                        rep_base.baseline_best.result.itl_ms)

        rep_spec = e2e_sweep.run_e2e_sweep(
            fx.QWEN36_JSON,
            fx.BASE_SERVING_JSON,
            allowed_precisions=('bf16', ),
            concurrency=256,
            min_tp=2,
            clock_mode='spec',
        )
        rep_xprof = e2e_sweep.run_e2e_sweep(
            fx.QWEN36_JSON,
            fx.BASE_SERVING_JSON,
            allowed_precisions=('bf16', ),
            concurrency=256,
            min_tp=2,
            clock_mode='xprof',
        )
        hw_info = rep_spec.to_dict()['hardware']
        self.assertEqual((hw_info['clock_mode'], hw_info['clock_source']),
                         ('spec', 'vendor_datasheet_spec'))
        self.assertAlmostEqual(hw_info['bf16_tflops_vendor'], 1153.5, places=1)
        assert rep_spec.baseline_best and rep_xprof.baseline_best
        self.assertGreater(rep_spec.baseline_best.result.output_tok_s,
                           rep_xprof.baseline_best.result.output_tok_s)

        ss, pf_roof, pf_specs, dec_roof, dec_specs = _qwen_phases()
        rep_mix = e2e_gaps.combine_e2e_gaps(
            ss,
            pf_result=fx.make_xprof_result(
                {o.key: o.t_ms
                 for o in pf_roof.ops_mean}),
            pf_roofline=pf_roof,
            pf_specs=pf_specs,
            dec_result=fx.make_xprof_result(
                {o.key: o.t_ms
                 for o in dec_roof.ops_mean}),
            dec_roofline=dec_roof,
            dec_specs=dec_specs,
            measured_f_mix=0.60,
        )
        self.assertEqual(rep_mix.f_mix_source, 'measured')
        self.assertAlmostEqual(rep_mix.effective_f_mix or 0.0, 0.60)

    def test_analyze_tpu_e2e_gaps_strict_hlo_check_and_deployable_target(self):
        _, pf_roof, pf_specs, dec_roof, dec_specs = _qwen_phases()
        pf_xr = fx.make_xprof_result({o.key: o.t_ms for o in pf_roof.ops_mean})
        dec_xr = fx.make_xprof_result(
            {o.key: o.t_ms
             for o in dec_roof.ops_mean})
        fake_traces = [
            xprof_reader.CoreTrace(device=f'/device:TPU:{i}', runs=[], ops=[])
            for i in range(8)
        ]

        def _run_with_pf_ok(pf_ok: bool, **extra: object):
            with (
                    mock.patch.object(xprof_reader,
                                      'read_session',
                                      autospec=True,
                                      return_value=(fake_traces, {})),
                    mock.patch.object(tpu_attribution,
                                      'infer_compiled_tokens',
                                      autospec=True,
                                      return_value=None),
                    mock.patch.object(
                        e2e_gaps,
                        'analyze_single_tpu_phase',
                        autospec=True,
                        side_effect=[(pf_xr, pf_roof, pf_specs, pf_ok,
                                      '' if pf_ok else 'bad'),
                                     (dec_xr, dec_roof, dec_specs, True, '')],
                    ),
            ):
                return e2e_gaps.analyze_tpu_e2e_gaps(
                    fx.QWEN36_JSON,
                    fx.BASE_SERVING_JSON,
                    prefill_session_dir='pf',
                    decode_session_dir='dec',
                    **extra,
                )

        with self.assertRaisesRegex(ValueError, 'HLO collective check failed'):
            _run_with_pf_ok(False, strict_hlo_check=True)

        rep = _run_with_pf_ok(True,
                              concurrency=768,
                              min_tp=2,
                              gpu_memory_utilization=0.90)
        expected = e2e_sweep.run_e2e_sweep(
            fx.QWEN36_JSON,
            fx.BASE_SERVING_JSON,
            allowed_precisions=('fp8_full', ),
            concurrency=768,
            min_tp=2,
            gpu_memory_utilization=0.90,
        )
        assert expected.target_best is not None
        self.assertAlmostEqual(rep.target_sol_tps,
                               expected.target_best.result.output_tok_s,
                               places=1)
        self.assertEqual((rep.profiled_devices, rep.expected_devices), (8, 8))

    def test_seven_reference_models_golden_sweep_regression(self):
        cases = (
            ('qwen36_27b', fx.QWEN36_JSON, 'tpu7x=2x2x1', 256, 'bf16',
             'TP2xDP4', (7500.0, 9500.0)),
            ('llama3_70b', fx.LLAMA3_70B_JSON, 'tpu7x=2x2x2', 256, 'bf16',
             'TP4xDP4', (3000.0, 9000.0)),
            ('qwen3_32b', fx.QWEN3_32B_JSON, 'tpu7x=2x2x1', 256, 'bf16',
             'TP8xDP1', (1500.0, 6000.0)),
            ('gemma4_26b_a4b', fx.GEMMA4_26B_JSON, 'tpu7x=2x2x1', 256, 'bf16',
             'TP2xDP4·EP2', (17000.0, 24000.0)),
            ('mixtral_8x7b', fx.MIXTRAL_8X7B_JSON, 'tpu7x=2x2x1', 256, 'bf16',
             'TP2xDP4·EP2', (5000.0, 15000.0)),
            ('deepseek_v3_fp8', fx.DEEPSEEK_V3_FP8_JSON, 'tpu7x=2x2x4', 256,
             'current', 'TP2xDP16·EP32', (4000.0, 12000.0)),
            ('glm52_fp8', fx.GLM52_FP8_JSON, 'tpu7x=2x2x4', 256, 'current',
             'TP2xDP16·EP32', (4500.0, 7500.0)),
        )
        for name, cfg, hw, conc, preset, exp_label, (lo, hi) in cases:
            with self.subTest(model=name):
                rep = e2e_sweep.run_e2e_sweep(
                    cfg,
                    json.dumps({
                        'hardware': hw,
                        'tp': 2,
                        'batch': conc,
                        'prompt_len': 8192,
                        'output_len': 1024,
                        'prefill_tokens': 2048,
                    }),
                    allowed_precisions=(preset, ),
                    concurrency=conc,
                    min_tp=2,
                    gpu_memory_utilization=0.90,
                )
                assert rep.baseline_best is not None
                self.assertEqual(rep.baseline_best.result.label, exp_label)
                self.assertTrue(rep.baseline_best.result.fits_hbm)
                self.assertGreaterEqual(rep.baseline_best.result.output_tok_s,
                                        lo)
                self.assertLessEqual(rep.baseline_best.result.output_tok_s, hi)

    def test_ovh_act_quant_promoted_as_actionable_gap(self):
        ss, pf_roof, pf_specs, dec_roof, dec_specs = _qwen_phases()
        pf_meas = {o.key: o.t_ms for o in pf_roof.ops_mean}
        dec_meas = {o.key: o.t_ms for o in dec_roof.ops_mean}
        pf_meas['ovh_act_quant'] = 15.0
        pf_meas['ovh_runtime'] = 5.0
        report = e2e_gaps.combine_e2e_gaps(
            ss,
            pf_result=fx.make_xprof_result(pf_meas),
            pf_roofline=pf_roof,
            pf_specs=pf_specs,
            dec_result=fx.make_xprof_result(dec_meas),
            dec_roofline=dec_roof,
            dec_specs=dec_specs,
        )
        sig = report.to_dict()['stopping_signal']
        self.assertEqual(report.gaps[0].key, 'ovh_act_quant')
        self.assertEqual(
            (sig['top_actionable_gap_key'], sig['recommended_route']),
            ('ovh_act_quant', 'code'))
        self.assertTrue(sig['continue_recommended'])
        self.assertEqual([g.key for g in report.unmodeled_gaps],
                         ['ovh_runtime'])

    def test_traces_show_w8a8_fp8_distinguishes_w8a8_from_w8a16_fp8kv(self):

        def _mk(tf_op: str, name: str, text: str):
            return types.SimpleNamespace(
                ops=[types.SimpleNamespace(tf_op=tf_op, name=name, text=text)])

        w8a8 = _mk('jit(_quantized_matmul_jax)/abs_reduce', 'fusion.1',
                   'f8e4m3fn[2048,5120]')
        w8a8_dot = _mk('linear', 'dot.42',
                       'dot(f8e4m3fn[2048,5120], f8e4m3fn[5120,8704])')
        w8a16_fp8kv = types.SimpleNamespace(ops=[
            types.SimpleNamespace(
                tf_op='paged_kv_cast',
                name='fusion.kv',
                text='convert(bf16[2048,256]) -> f8e4m3fn[2048,256]'),
            types.SimpleNamespace(
                tf_op='linear',
                name='dot.1',
                text='dot(bf16[2048,5120], f8e4m3fn[5120,8704])'),
        ])
        self.assertTrue(tpu_op_match.traces_show_w8a8_fp8([w8a8]))
        self.assertTrue(tpu_op_match.traces_show_w8a8_fp8([w8a8_dot]))
        self.assertFalse(tpu_op_match.traces_show_w8a8_fp8([w8a16_fp8kv]))

    def test_capacity_frontier_and_ep_overlap_upside_from_low_c_glm52_sweep(
            self):
        serving = json.dumps({
            'model': 'zai-org/GLM-5.2-FP8',
            'hardware': 'tpu7x=2x2x4',
            'tp': 2,
            'ep': 32,
            'batch': 32,
            'prompt_len': 1000,
            'output_len': 1000,
            'prefill_tokens': 128,
        })
        rep = e2e_sweep.run_e2e_sweep(
            fx.GLM52_FP8_JSON,
            serving,
            allowed_precisions=('current', 'fp8_full'),
            concurrency=32,
            chunk_budget=128,
            min_tp=2,
            gpu_memory_utilization=0.90,
        )
        assert rep.peak_capacity is not None
        self.assertEqual(rep.peak_capacity.label, 'TP2xDP16·EP32')
        self.assertGreaterEqual(rep.peak_capacity.concurrency, 1024)
        self.assertGreaterEqual(rep.peak_capacity.ep_overlap_gain_pct, 15.0)
        self.assertGreater(rep.peak_capacity.overlapped_output_tok_s,
                           rep.peak_capacity.output_tok_s * 1.15)
        concs = [pt.concurrency for pt in rep.capacity_frontier]
        self.assertTrue(len(concs) > 3 and concs == sorted(concs))
        text = e2e_format.format_e2e_sweep(rep)
        self.assertIn('Peak capacity', text)
        self.assertIn('EP overlap headroom', text)
        payload = rep.to_dict()
        self.assertTrue('peak_capacity' in payload
                        and 'capacity_frontier' in payload)

    def test_fused_ep_floor_folding_and_low_coverage_stopping_guard(self):

        def _row(key: str,
                 meas: float,
                 roof: float,
                 fused: bool = False) -> dict[str, object]:
            r: dict[str, object] = {
                'key': key,
                'label': key,
                'measured_ms': meas,
                'roofline_ms': roof,
                'gap_ms': max(0.0, meas - roof),
                'top': []
            }
            if fused:
                r['fused_into'] = [('moe_down', 'HLO fusion')]
            return r

        comp = {
            'rows': [
                _row('moe_down', 30.0, 5.0),
                _row('moe_gate_up', 0.0, 10.0, True),
                _row('moe_comm_in', 0.5, 12.5, True),
                _row('moe_comm_out', 0.0, 12.0, True)
            ],
            'overhead': []
        }
        gmap = e2e_gaps.extract_gap_maps(comp)
        self.assertAlmostEqual(gmap['moe_down']['roofline_ms'], 24.0)
        self.assertAlmostEqual(gmap['moe_down']['gap_ms'], 6.0)
        for k in ('moe_gate_up', 'moe_comm_in', 'moe_comm_out'):
            self.assertAlmostEqual(gmap[k]['raw_gap_ms'], 0.0)

        unmodeled = e2e_gaps.E2EGapEntry(
            rank=1,
            key='ovh_runtime',
            label='ovh_runtime',
            kind='overhead',
            weight_rule='shared',
            pf_gap_ms=90.0,
            dec_gap_ms=90.0,
            pf_measured_ms=90.0,
            dec_measured_ms=90.0,
            e2e_delta_ms=90.0,
            e2e_delta_pct=93.5,
            lever_hint='mixed_layout_or_flag',
            sub_ops=(),
        )
        rep = e2e_gaps.E2EGapsReport(
            label='TP2xDP16·EP32',
            analytical_f_mix=1.0,
            t_mix_sol_ms=65.0,
            t_dec_sol_ms=18.0,
            t_avg_sol_ms=65.0,
            t_mix_measured_ms=116.0,
            t_dec_measured_ms=116.0,
            t_avg_measured_ms=116.0,
            current_sol_tps=6921.0,
            target_sol_tps=10583.0,
            predicted_e2e_tps=3914.0,
            achieved_pct_current_sol=56.6,
            achieved_pct_target_sol=37.0,
            pf_hlo_ok=False,
            dec_hlo_ok=False,
            mixed_stats=None,
            gaps=(),
            unmodeled_gaps=(unmodeled, ),
            coverage_pct=6.5,
        )
        sig = rep.to_dict()['stopping_signal']
        self.assertTrue(sig['low_coverage_guard']
                        and sig['continue_recommended'])
        self.assertFalse(sig['below_2pct_floor'])
        self.assertIn('LOW_COVERAGE_GUARD=True',
                      e2e_format.format_e2e_gaps(rep))

    def test_fused_ep_moe_kernel_kinds_and_row_routing(self):

        def _mk(cat: str, tf_op: str, name: str = 'custom-call.1'):
            return xprof_reader.Op(0, 1000, name, cat, tf_op, '', 1, '')

        self.assertEqual(
            tpu_op_match.kernel_kind_from_op(
                _mk(
                    'custom-call',
                    'jit(moe_with_score_bias)/shard_map/fused_ep_moe_v2_g8_c128_nb1/pallas_call:'
                )), 'moe_fused_ep')
        self.assertEqual(
            tpu_op_match.kernel_kind_from_op(
                _mk('custom-call',
                    'MLA-sparsecore-p_512-bz_16-gcz_256/pallas_call:')), 'mla')
        self.assertEqual(
            tpu_op_match.kernel_kind_from_op(
                _mk('async-done',
                    'sc_native_sc_gather_a16_rw16_overlap_rope_pipe_live:',
                    'async-done.42')), 'mla_gather')
        self.assertEqual(
            tpu_op_match.kernel_row('moe_fused_ep', frozenset({'moe_down'})),
            'moe_down')

    def test_unmapped_gap_keys_leave_route_null_instead_of_code(self):
        ss, pf_roof, pf_specs, dec_roof, dec_specs = _qwen_phases()
        pf_rows = {o.key: o.t_ms for o in pf_roof.ops_mean}
        dec_rows = {o.key: o.t_ms for o in dec_roof.ops_mean}
        pf_rows['gdn_prefill'] = pf_rows.get('gdn_prefill', 0.0) + 12.0
        pf_rows['attn_decode'] = pf_rows.get('attn_decode', 0.0) + 8.0
        dec_rows['mlp_down'] = dec_rows.get('mlp_down', 0.0) + 5.0
        dec_rows['mlp_out_comm'] = dec_rows.get('mlp_out_comm', 0.0) + 4.0
        rep = e2e_gaps.combine_e2e_gaps(
            ss,
            pf_result=fx.make_xprof_result(pf_rows),
            pf_roofline=pf_roof,
            pf_specs=pf_specs,
            dec_result=fx.make_xprof_result(dec_rows),
            dec_roofline=dec_roof,
            dec_specs=dec_specs,
        )
        by_key = {g.key: g for g in rep.gaps}
        self.assertEqual(
            (by_key['gdn_prefill'].route, by_key['mlp_out_comm'].route),
            ('kernel', 'code'))
        self.assertIsNone(by_key['attn_decode'].route)
        self.assertIsNone(by_key['mlp_down'].route)

    def test_tp1_infer_compiled_tokens_ep_fused_and_dense(self):
        # Hybrid 3 dense + 6 MoE MLA model at TP=1, DP=16, EP=16
        hf_cfg = json.dumps({
            'model_type': 'deepseek_v3',
            'hidden_size': 6144,
            'intermediate_size': 12288,
            'moe_intermediate_size': 2048,
            'num_hidden_layers': 9,
            'first_k_dense_replace': 3,
            'num_attention_heads': 64,
            'num_key_value_heads': 64,
            'q_lora_rank': 2048,
            'kv_lora_rank': 512,
            'qk_nope_head_dim': 192,
            'qk_rope_head_dim': 64,
            'v_head_dim': 256,
            'n_routed_experts': 256,
            'num_experts_per_tok': 8,
            'n_shared_experts': 1,
            'vocab_size': 154880,
        })
        srv = json.dumps({
            'hardware': 'tpu7x=2x2x2',
            'tp': 1,
            'ep': 16,
            'batch': 256,  # 16 tokens/replica requested
            'prefill_tokens': 2048,
            'weight_dtype': 'fp8',
            'kv_cache_dtype': 'bf16',
        })
        dec_ex = hf_model.extract(hf_cfg, srv, phase='decode')
        dec_roof = roofline_model.evaluate(dec_ex.params,
                                           list(dec_ex.program.collectives),
                                           program=dec_ex.program)

        def _make_trace(ops_list):
            prog_run = xprof_reader.ProgramRun(42, 'main_prog(42)', 0, 100_000)
            return xprof_reader.CoreTrace(
                device='/device:TPU:0',
                runs=[prog_run],
                ops=ops_list,
            )

        # Case 1a: EP AllGather shows 2048 tokens/replica (32768 = 16*2048),
        # while moe_router_allgather [6144,256] (T=384 -> ep_dp*T*n_experts
        # divisible by ep_dp*d_model and 6144==d_model) must NOT pollute it.
        router_ag_ops = [
            xprof_reader.Op(
                i * 100,
                i * 100 + 20,
                f'all-gather.router.{i}',
                'all-gather',
                'moe_router_allgather',
                '',
                42,
                '%rag = f32[6144,256] all-gather(f32[384,256])',
            ) for i in range(6)
        ]
        self.assertIsNone(
            tpu_attribution.infer_compiled_tokens([_make_trace(router_ag_ops)],
                                                  dec_roof.env,
                                                  dec_ex.program))
        ep_ops = router_ag_ops + [
            xprof_reader.Op(
                i * 100 + 30,
                i * 100 + 50,
                f'all-gather.{i}',
                'all-gather',
                'distributed.all_gather_into_tensor',
                '',
                42,
                '%ag = bf16[32768,6144] all-gather(bf16[2048,6144])',
            ) for i in range(6)
        ]
        self.assertEqual(
            tpu_attribution.infer_compiled_tokens([_make_trace(ep_ops)],
                                                  dec_roof.env,
                                                  dec_ex.program),
            2048,
        )

        # Case 1a-tiled: TPU-tiled EP AllGather f8e4m3fn[8192,48,128] (48*128 == d_model=6144)
        # alongside metadata all-gather [16,1,4864] must infer 512 tokens/replica.
        tiled_ag_ops = router_ag_ops + [
            xprof_reader.Op(
                i * 100 + 25,
                i * 100 + 35,
                f'all-gather.meta.{i}',
                'all-gather',
                'moe_meta_allgather',
                '',
                42,
                '%mag = s32[16,1,4864] all-gather(s32[1,1,4864])',
            ) for i in range(6)
        ] + [
            xprof_reader.Op(
                i * 100 + 40,
                i * 100 + 60,
                f'all-gather.tiled.{i}',
                'all-gather',
                'distributed.all_gather_into_tensor',
                '',
                42,
                '%tag = f8e4m3fn[8192,48,128] all-gather(f8e4m3fn[512,48,128])',
            ) for i in range(6)
        ]
        self.assertEqual(
            tpu_attribution.infer_compiled_tokens([_make_trace(tiled_ag_ops)],
                                                  dec_roof.env,
                                                  dec_ex.program),
            512,
        )

        # Case 1b: EP ReduceScatter (`ep_rs_by_tok`) at 256 tokens/replica
        rs_ops = [
            xprof_reader.Op(
                i * 100,
                i * 100 + 50,
                f'reduce-scatter.{i}',
                'reduce-scatter',
                'distributed.reduce_scatter_tensor',
                '',
                42,
                '%rs = bf16[256,6144] reduce-scatter(bf16[4096,6144])',
            ) for i in range(6)
        ]
        self.assertEqual(
            tpu_attribution.infer_compiled_tokens([_make_trace(rs_ops)],
                                                  dec_roof.env,
                                                  dec_ex.program),
            256,
        )

        # Case 2: FusedEP (no standalone EP collectives, 6 moe_fused_ep at 512 tokens)
        fused_ops = [
            xprof_reader.Op(
                i * 10_000,
                i * 10_000 + 5_000,
                f'custom-call.{i}',
                'custom-call',
                'jit(moe)/shard_map/fused_ep_moe_v2/pallas_call:',
                '',
                42,
                '%cc = bf16[512,6144] custom-call(bf16[512,6144])',
            ) for i in range(6)
        ]
        self.assertEqual(
            tpu_attribution.infer_compiled_tokens([_make_trace(fused_ops)],
                                                  dec_roof.env,
                                                  dec_ex.program),
            512,
        )
        # 3D capacity-padded fused_ep_moe tuple output (4352, 48, 128) must NOT be
        # mistaken for 4352 tokens/replica in fused_by_tok.
        padded_fused_ops = [
            xprof_reader.Op(
                i * 10_000,
                i * 10_000 + 5_000,
                f'custom-call.pad.{i}',
                'custom-call',
                'jit(moe)/shard_map/fused_ep_moe_v2/pallas_call:',
                '',
                42,
                '%cc = (f8e4m3fn[4352,48,128], f32[580,128]) custom-call()',
            ) for i in range(6)
        ]
        self.assertIsNone(
            tpu_attribution.infer_compiled_tokens(
                [_make_trace(padded_fused_ops)], dec_roof.env, dec_ex.program))

        # Case 3: Hybrid dense+MoE FP8 main-program picker (3 dense fused away -> 6/9 moe ops)
        # Helper pid=7 has 0 down ops and runs 10x more often; main pid=42 has 6 moe_fused_ep ops.
        helper_runs = [
            xprof_reader.ProgramRun(7, 'norm_prog(7)', 200_000 + j * 1000,
                                    200_000 + j * 1000 + 100)
            for j in range(10)
        ]
        mixed_trace = xprof_reader.CoreTrace(
            device='/device:TPU:0',
            runs=[xprof_reader.ProgramRun(42, 'main_prog(42)', 0, 100_000)] +
            helper_runs,
            ops=fused_ops + [
                xprof_reader.Op(200_010, 200_050, 'fusion.1', 'loop fusion',
                                'rms_norm', '', 7,
                                '%f = bf16[512,6144] fusion()')
            ],
        )
        steps = tpu_attribution.find_step_programs([mixed_trace], dec_roof.env,
                                                   dec_ex.program)
        self.assertEqual(steps.main, 42)
        self.assertFalse(any('no TP=1 program' in w for w in steps.warnings))
        # Verify moe_* telemetry kernels are attributed to region 'ffn'.
        xr_moe = tpu_attribution.analyze([mixed_trace],
                                         dec_ex.program,
                                         dec_roof.env,
                                         steps,
                                         keep_kernels=True)
        moe_kernels = [
            k for step in (xr_moe.kernels or []) for k in step
            if k.row == 'moe_down'
        ]
        self.assertEqual(len(moe_kernels), 6)
        self.assertTrue(all(k.region == 'ffn' for k in moe_kernels))
        self.assertTrue(all(k.end_ns > k.start_ns for k in moe_kernels))

        # Case 3b: TP > 1 MoE telemetry kernels (moe_gate_up / moe_down) also land under 'ffn'.
        tp2_srv = json.dumps({
            'hardware': 'tpu7x=2x2x2',
            'tp': 2,
            'ep': 16,
            'batch': 256,
            'prefill_tokens': 2048,
            'weight_dtype': 'fp8',
            'kv_cache_dtype': 'bf16',
        })
        tp2_ex = hf_model.extract(hf_cfg, tp2_srv, phase='decode')
        tp2_roof = roofline_model.evaluate(tp2_ex.params,
                                           list(tp2_ex.program.collectives),
                                           program=tp2_ex.program)
        tp2_ops = [
            xprof_reader.Op(
                i * 2_000,
                i * 2_000 + 400,
                f'all-reduce.{i}',
                'all-reduce',
                'distributed.all_reduce',
                '',
                99,
                '%ar = bf16[32,6144] all-reduce(bf16[32,6144])',
            ) for i in range(18)
        ] + [
            xprof_reader.Op(
                50_000 + i * 2_000,
                50_000 + i * 2_000 + 800,
                f'custom-call.gmm_up.{i}',
                'custom-call',
                'jit(moe)/gmm_v2-g_16-k_6144-act_silu-n_2048:',
                '',
                99,
                '%gu = bf16[32,2048] custom-call(bf16[32,6144])',
            ) for i in range(6)
        ] + [
            xprof_reader.Op(
                70_000 + i * 2_000,
                70_000 + i * 2_000 + 800,
                f'custom-call.gmm_dn.{i}',
                'custom-call',
                'jit(moe)/gmm_v2-g_16-k_2048-act_None-n_6144:',
                '',
                99,
                '%dn = bf16[32,6144] custom-call(bf16[32,2048])',
            ) for i in range(6)
        ]
        tp2_trace = xprof_reader.CoreTrace(
            device='/device:TPU:0',
            runs=[xprof_reader.ProgramRun(99, 'tp2_main(99)', 0, 100_000)],
            ops=tp2_ops,
        )
        tp2_steps = tpu_attribution.find_step_programs([tp2_trace],
                                                       tp2_roof.env,
                                                       tp2_ex.program)
        xr_tp2 = tpu_attribution.analyze([tp2_trace],
                                         tp2_ex.program,
                                         tp2_roof.env,
                                         tp2_steps,
                                         keep_kernels=True)
        tp2_moe_ks = [
            k for step in (xr_tp2.kernels or []) for k in step
            if k.row in ('moe_gate_up', 'moe_down')
        ]
        self.assertEqual(len(tp2_moe_ks), 12)
        self.assertTrue(all(k.region == 'ffn' for k in tp2_moe_ks))

        # Case 4: Dense TP=1 (`gemm_by_tok` + `_out_proj_gemm_tokens` + out-proj fallback)
        # Includes T == d_model (4096) gate/up GEMM [4096,11008] which must NOT be
        # misread as tok=11008, and o_proj [4096,4096] GEMMs picking main over helper.
        dense_cfg = json.dumps({
            'model_type': 'llama',
            'hidden_size': 4096,
            'intermediate_size': 11008,
            'num_hidden_layers': 4,
            'num_attention_heads': 32,
            'num_key_value_heads': 8,
            'vocab_size': 32000,
        })
        dense_srv = json.dumps({
            'hardware': 'tpu7x=2x2x1',
            'tp': 1,
            'ep': 1,
            'batch': 4096,
            'prefill_tokens': 4096,
            'weight_dtype': 'bf16',
            'kv_cache_dtype': 'bf16',
        })
        dense_ex = hf_model.extract(dense_cfg, dense_srv, phase='prefill')
        dense_roof = roofline_model.evaluate(dense_ex.params,
                                             list(
                                                 dense_ex.program.collectives),
                                             program=dense_ex.program)
        # Gate/up GEMMs alone ([4096,11008] when T==d_model) must NOT return 11008.
        gate_only = [
            xprof_reader.Op(
                i * 100,
                i * 100 + 40,
                f'dot.gate.{i}',
                'convolution',
                'mlp/gate_proj',
                '',
                42,
                '%g = bf16[4096,11008] dot(bf16[4096,4096], bf16[4096,11008])',
            ) for i in range(4)
        ]
        self.assertIsNone(
            tpu_attribution.infer_compiled_tokens([_make_trace(gate_only)],
                                                  dense_roof.env,
                                                  dense_ex.program))
        # o_proj GEMMs [4096,4096] (no mlp_down ops present) trigger gemm_by_tok
        # and the out-proj fallback in find_step_programs over a frequent helper.
        oproj_ops = gate_only + [
            xprof_reader.Op(
                i * 100 + 50,
                i * 100 + 90,
                f'dot.oproj.{i}',
                'convolution',
                'attn/o_proj',
                '',
                42,
                '%o = bf16[4096,4096] dot(bf16[4096,4096], bf16[4096,4096])',
            ) for i in range(4)
        ]
        dense_trace = xprof_reader.CoreTrace(
            device='/device:TPU:0',
            runs=[xprof_reader.ProgramRun(42, 'dense_main(42)', 0, 100_000)] +
            helper_runs,
            ops=oproj_ops + [
                xprof_reader.Op(200_010, 200_050, 'fusion.1', 'loop fusion',
                                'rms_norm', '', 7,
                                '%f = bf16[4096,4096] fusion()')
            ],
        )
        self.assertEqual(
            tpu_attribution.infer_compiled_tokens([dense_trace],
                                                  dense_roof.env,
                                                  dense_ex.program),
            4096,
        )
        dense_steps = tpu_attribution.find_step_programs([dense_trace],
                                                         dense_roof.env,
                                                         dense_ex.program)
        self.assertEqual(dense_steps.main, 42)
        self.assertTrue(
            any('4 output-proj GEMMs' in w for w in dense_steps.warnings),
            f'Expected out-proj count in warning, got {dense_steps.warnings}',
        )

    def test_analyze_single_tpu_phase_fused_ep_strict_hlo_check(self):
        hf_cfg = json.dumps({
            'model_type': 'deepseek_v3',
            'hidden_size': 6144,
            'intermediate_size': 12288,
            'moe_intermediate_size': 2048,
            'num_hidden_layers': 4,
            'first_k_dense_replace': 1,
            'num_attention_heads': 64,
            'num_key_value_heads': 64,
            'q_lora_rank': 2048,
            'kv_lora_rank': 512,
            'qk_nope_head_dim': 192,
            'qk_rope_head_dim': 64,
            'v_head_dim': 256,
            'n_routed_experts': 256,
            'num_experts_per_tok': 8,
            'n_shared_experts': 1,
            'vocab_size': 154880,
        })
        srv = json.dumps({
            'hardware': 'tpu7x=2x2x2',
            'tp': 1,
            'ep': 16,
            'batch': 256,
            'prefill_tokens': 2048,
            'weight_dtype': 'fp8',
            'kv_cache_dtype': 'bf16',
        })
        dec_ex = hf_model.extract(hf_cfg, srv, phase='decode')

        def _fused_trace(n_fused: int,
                         n_windows: int = 1) -> xprof_reader.CoreTrace:
            # find_step_programs builds inter-step windows with zip(mains, mains[1:]),
            # so n_windows > 1 needs n_windows + 1 runs to yield n_windows step windows.
            n_runs = n_windows + 1 if n_windows > 1 else 1
            runs = []
            ops = []
            for w in range(n_runs):
                base = w * 20_000
                runs.append(
                    xprof_reader.ProgramRun(42, 'main_prog(42)', base,
                                            base + 10_000))
                ops.extend(
                    xprof_reader.Op(
                        base + i * 1000,
                        base + i * 1000 + 500,
                        f'custom-call.{w}.{i}',
                        'custom-call',
                        'jit(moe)/shard_map/fused_ep_moe_v2/pallas_call:',
                        '',
                        42,
                        '%cc = bf16[16,6144] custom-call(bf16[16,6144])',
                    ) for i in range(n_fused))
            return xprof_reader.CoreTrace(
                device='/device:TPU:0',
                runs=runs,
                ops=ops,
            )

        trace_all = _fused_trace(3, n_windows=2)

        # (a) No HloModule read at all -> chk_ok must be None (not checked),
        # and fused_kernels scales by 1/n across 2 step windows (3.0, not 6.0).
        xr, _, _, chk_ok, _ = e2e_gaps.analyze_single_tpu_phase(
            '', dec_ex, preloaded=([trace_all], {}))
        self.assertIsNone(chk_ok)
        self.assertEqual(xr.n_steps, 2)
        self.assertIn('moe_down', xr.rows['moe_comm_in'].fused_into)
        self.assertIn('moe_down', xr.rows['moe_comm_out'].fused_into)
        self.assertAlmostEqual(xr.rows['moe_comm_in'].fused_kernels, 3.0)
        self.assertAlmostEqual(xr.rows['moe_comm_out'].fused_kernels, 3.0)

        # (b) Compiled HLO present with one unrelated collective (no standalone
        # EP collectives): all 3 MoE layers fused -> strict check passes.
        unrelated_row = {
            'name': 'all-reduce.unrelated',
            'opcode': 'all-reduce',
            'kind': 'AllReduce',
            'group_size': 16,
            'multiplicity': 1,
            'result_bytes': 64.0,
            'operand_bytes': 64.0,
        }
        with mock.patch.object(tpu_attribution,
                               'compiled_collectives',
                               return_value=([unrelated_row], [])):
            _, _, _, chk_ok, chk_detail = e2e_gaps.analyze_single_tpu_phase(
                '', dec_ex, preloaded=([trace_all], {}))
        self.assertTrue(
            chk_ok,
            f'Expected FusedEP strict HLO check to pass, got {chk_detail!r}')

        # (b2) Compiled HLO present with zero collectives (real TP=1, vocab_tp=1
        # fused-EP trace): steps.main not in missing -> strict check still passes.
        with mock.patch.object(tpu_attribution,
                               'compiled_collectives',
                               return_value=([], [])):
            _, _, _, chk_ok_empty, chk_detail_empty = (
                e2e_gaps.analyze_single_tpu_phase('',
                                                  dec_ex,
                                                  preloaded=([trace_all], {})))
        self.assertTrue(
            chk_ok_empty,
            f'Expected zero-collective FusedEP HLO check to pass, got'
            f' {chk_detail_empty!r}')

        # (c) Partial fused-EP (only 1 of 3 MoE layers fused, 0 standalone EP
        # collectives): remaining 2 layers are still checked and must fail.
        trace_partial = _fused_trace(1)
        with mock.patch.object(tpu_attribution,
                               'compiled_collectives',
                               return_value=([unrelated_row], [])):
            _, _, _, chk_ok_part, chk_detail_part = (
                e2e_gaps.analyze_single_tpu_phase('',
                                                  dec_ex,
                                                  preloaded=([trace_partial],
                                                             {})))
        self.assertFalse(chk_ok_part)
        self.assertIn('expected 2x', chk_detail_part)

        # (c2) Multi-op-per-layer guard: 2 fused ops assigned to the same HLO layer
        # count as 1 fused layer, not 2, so 2 of 3 layers still require standalone EP.
        trace_dup_layer = _fused_trace(2)
        dup_attrs = [
            tpu_attribution._Attr(
                'moe_down',
                'fused_ep_moe_v2',
                'ffn',
                layer=1,
                layer_type='moe',
                src='hlo_dag',
                fused_roles=('moe_gate_up', 'moe_permute', 'moe_combine',
                             'moe_comm_in', 'moe_comm_out'),
            ) for _ in range(2)
        ]
        with (
                mock.patch.object(tpu_attribution,
                                  '_window_attrs',
                                  return_value=dup_attrs),
                mock.patch.object(tpu_attribution,
                                  'compiled_collectives',
                                  return_value=([unrelated_row], [])),
        ):
            xr_dup, _, _, chk_ok_dup, chk_detail_dup = (
                e2e_gaps.analyze_single_tpu_phase('',
                                                  dec_ex,
                                                  preloaded=([trace_dup_layer],
                                                             {})))
        self.assertAlmostEqual(xr_dup.rows['moe_comm_in'].fused_kernels, 1.0)
        self.assertFalse(chk_ok_dup)
        self.assertIn('expected 2x', chk_detail_dup)

        # (d) Remaining nonzero non-EP collectives (vocab_tp=2 emb/logits) are
        # still checked: pass when matched, fail when missing.
        dec_vtp = hf_model.override(dec_ex, {'vocab_tp': 2.0}, 'test')
        vtp_roof = roofline_model.evaluate(dec_vtp.params,
                                           list(dec_vtp.program.collectives),
                                           program=dec_vtp.program)
        non_ep_specs = [
            c for c in dec_vtp.program.collectives
            if c.row not in ('moe_comm_in', 'moe_comm_out')
            and round(e2e_gaps.expr.evaluate(c.count, vtp_roof.env)) > 0
        ]
        self.assertTrue(non_ep_specs)
        lm_rows = []
        for idx, spec in enumerate(non_ep_specs):
            payload = e2e_gaps.expr.evaluate(spec.payload, vtp_roof.env)
            group = (round(
                e2e_gaps.expr.evaluate(spec.group_expr, vtp_roof.env))
                     if spec.group_expr else spec.group_size)
            lm_rows.append({
                'name':
                f'vocab-coll-{idx}',
                'opcode':
                spec.kind.lower(),
                'kind':
                spec.kind,
                'group_size':
                group,
                'multiplicity':
                round(e2e_gaps.expr.evaluate(spec.count, vtp_roof.env)),
                'result_bytes':
                payload,
                'operand_bytes':
                payload,
            })
        with mock.patch.object(tpu_attribution,
                               'compiled_collectives',
                               return_value=(lm_rows, [])):
            _, _, _, ok_match, det_match = e2e_gaps.analyze_single_tpu_phase(
                '', dec_vtp, preloaded=([trace_all], {}))
        self.assertTrue(ok_match, det_match)
        with mock.patch.object(tpu_attribution,
                               'compiled_collectives',
                               return_value=([unrelated_row], [])):
            _, _, _, ok_miss, det_miss = e2e_gaps.analyze_single_tpu_phase(
                '', dec_vtp, preloaded=([trace_all], {}))
        self.assertFalse(ok_miss)
        for spec in non_ep_specs:
            self.assertIn(spec.key, det_miss)

    def test_analyze_tpu_e2e_gaps_hf_tok_alignment_and_padded_bucket_warning(
            self):
        # Verify hf_tok alignment: matching inferred tokens emits NO auto-align
        # note, while decode matching a large prefill chunk emits the warning.
        _, pf_roof, _, dec_roof, _ = _qwen_phases()
        pf_xr = fx.make_xprof_result({})
        dec_xr = fx.make_xprof_result({})
        dummy_trace = xprof_reader.CoreTrace(device='/device:TPU:0',
                                             runs=[],
                                             ops=[])
        pf_want = round(pf_roof.env['hf_tok'])
        dec_want = round(dec_roof.env['hf_tok'])
        with (
                mock.patch.object(xprof_reader,
                                  'read_session',
                                  return_value=([dummy_trace], {})),
                mock.patch.object(tpu_attribution,
                                  'infer_compiled_tokens',
                                  side_effect=[pf_want, dec_want]),
                mock.patch.object(e2e_gaps,
                                  'analyze_single_tpu_phase',
                                  side_effect=[
                                      (pf_xr, pf_roof, [], True, ''),
                                      (dec_xr, dec_roof, [], True, ''),
                                  ]),
        ):
            rep_exact = e2e_gaps.analyze_tpu_e2e_gaps(
                fx.QWEN36_JSON,
                fx.BASE_SERVING_JSON,
                prefill_session_dir='pf',
                decode_session_dir='dec',
                strict_hlo_check=False,
            )
        self.assertFalse(any('auto-aligned' in w for w in rep_exact.warnings),
                         rep_exact.warnings)
        self.assertFalse(
            any('matching prefill chunk' in w for w in rep_exact.warnings),
            rep_exact.warnings)

        # Decode inferred == prefill chunk (2048 >= 4 * dec_want) -> warning.
        with (
                mock.patch.object(xprof_reader,
                                  'read_session',
                                  return_value=([dummy_trace], {})),
                mock.patch.object(tpu_attribution,
                                  'infer_compiled_tokens',
                                  side_effect=[2048, 2048]),
                mock.patch.object(e2e_gaps,
                                  'analyze_single_tpu_phase',
                                  side_effect=[
                                      (pf_xr, pf_roof, [], True, ''),
                                      (dec_xr, dec_roof, [], True, ''),
                                  ]),
        ):
            rep_pad = e2e_gaps.analyze_tpu_e2e_gaps(
                fx.QWEN36_JSON,
                fx.BASE_SERVING_JSON,
                prefill_session_dir='pf',
                decode_session_dir='dec',
                strict_hlo_check=False,
            )
        self.assertTrue(
            any('auto-aligned concurrency' in w for w in rep_pad.warnings),
            rep_pad.warnings)
        self.assertTrue(
            any('matching prefill chunk 2048' in w for w in rep_pad.warnings),
            rep_pad.warnings)

        # Decode inferred >> dec_want but != prefill chunk -> NO padded-bucket warning.
        with (
                mock.patch.object(xprof_reader,
                                  'read_session',
                                  return_value=([dummy_trace], {})),
                mock.patch.object(tpu_attribution,
                                  'infer_compiled_tokens',
                                  side_effect=[2048, 1024]),
                mock.patch.object(e2e_gaps,
                                  'analyze_single_tpu_phase',
                                  side_effect=[
                                      (pf_xr, pf_roof, [], True, ''),
                                      (dec_xr, dec_roof, [], True, ''),
                                  ]),
        ):
            rep_diff = e2e_gaps.analyze_tpu_e2e_gaps(
                fx.QWEN36_JSON,
                fx.BASE_SERVING_JSON,
                prefill_session_dir='pf',
                decode_session_dir='dec',
                strict_hlo_check=False,
            )
        self.assertTrue(
            any('auto-aligned concurrency' in w for w in rep_diff.warnings),
            rep_diff.warnings)
        self.assertFalse(
            any('matching prefill chunk' in w for w in rep_diff.warnings),
            rep_diff.warnings)


if __name__ == '__main__':
    unittest.main()

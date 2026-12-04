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


if __name__ == '__main__':
    unittest.main()

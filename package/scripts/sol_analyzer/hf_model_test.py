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
"""Unit tests for the generic Hugging Face LLM adapter (`hf_model`)."""

from __future__ import annotations

import json
import pathlib
import sys
import unittest
from collections.abc import Mapping

_DIR = str(pathlib.Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

import expr  # noqa: E402
import fixtures_for_test as fx  # noqa: E402
import hf_model  # noqa: E402
import hw_config  # noqa: E402
import roofline_model  # noqa: E402

_QWEN3_6_27B = fx.QWEN36_DICT
_GEMMA4_26B_MOE = fx.GEMMA4_26B_DICT
_GLM5_2_FP8 = fx.GLM52_FP8_DICT
_DEEPSEEK_V3 = fx.DEEPSEEK_V3_DICT
_LLAMA3_1_70B = fx.LLAMA3_70B_DICT

_GEMMA4_31B_DENSE = fx.clone_with(
    _GEMMA4_26B_MOE,
    text_overrides={
        'hidden_size': 5376,
        'intermediate_size': 21504,
        'num_hidden_layers': 60,
        'num_attention_heads': 32,
        'num_key_value_heads': 16,
        'num_global_key_value_heads': 4,
        'enable_moe_block': False,
        'layer_types': (['sliding_attention'] * 5 + ['full_attention']) * 10,
    },
)

_GLM5_3_FLASH = fx.make_hf_config(
    'glm5_next',
    hidden=4096,
    ffn=8192,
    layers=40,
    heads=32,
    kv_heads=32,
    vocab=154880,
    moe_intermediate_size=1024,
    first_k_dense_replace=1,
    q_lora_rank=1536,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    index_head_dim=128,
    index_n_heads=16,
    index_topk=1024,
    index_kpool=4,
    linear_attn_config={
        'num_heads': 32,
        'head_dim': 128,
        'short_conv_kernel_size': 4
    },
    mhc=True,
    hc_mult=4,
    hc_sinkhorn_iters=20,
    layer_types=(['linear_attention'] * 3 + ['full_attention']) * 10,
    n_routed_experts=128,
    n_shared_experts=1,
    num_experts_per_tok=8,
)

_QWEN3_235B_MOE = fx.make_hf_config(
    'qwen3_moe',
    hidden=4096,
    ffn=12288,
    layers=94,
    heads=64,
    kv_heads=4,
    vocab=151936,
    head_dim=128,
    moe_intermediate_size=1536,
    num_experts=128,
    num_experts_per_tok=8,
    decoder_sparse_step=1,
    mlp_only_layers=[],
)

_GPT_OSS_120B_MXFP4 = fx.make_hf_config(
    'gpt_oss',
    hidden=2880,
    ffn=2880,
    layers=36,
    heads=64,
    kv_heads=8,
    vocab=201088,
    head_dim=64,
    sliding_window=128,
    layer_types=['sliding_attention', 'full_attention'] * 18,
    num_local_experts=128,
    num_experts_per_tok=4,
    quantization_config={'quant_method': 'mxfp4'},
)

_DEEPSEEK_V2_LITE = fx.make_hf_config(
    'deepseek_v2',
    hidden=2048,
    ffn=10944,
    layers=27,
    heads=16,
    kv_heads=16,
    vocab=102400,
    moe_intermediate_size=1408,
    first_k_dense_replace=1,
    q_lora_rank=None,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    n_routed_experts=64,
    n_shared_experts=2,
    num_experts_per_tok=6,
)

_MISTRAL_7B_SWA = fx.make_hf_config('mistral',
                                    hidden=4096,
                                    ffn=14336,
                                    layers=32,
                                    heads=32,
                                    kv_heads=8,
                                    vocab=32000,
                                    sliding_window=4096)

_GPT2_XL_UNGATED = fx.make_hf_config('gpt2',
                                     hidden=1600,
                                     ffn=6400,
                                     layers=48,
                                     heads=25,
                                     vocab=50257,
                                     tie=True)

_SERVING = {
    'model': 'Qwen/Qwen3.6-27B',
    'hardware': 'tpu7x=1x2x1',
    'tp': 4,
    'batch': 64,
    'prompt_len': 8192,
    'output_len': 1024,
}
_TOKENS = 64
_BF16 = 2


def _extract(
    config: Mapping[str, object] | None = None,
    *,
    phase: str = 'decode',
    serving_overrides: Mapping[str, object] | None = None,
    **serving: object,
) -> hf_model.Extracted:
    merged: dict[str, object] = dict(_SERVING)
    if serving_overrides:
        merged.update(serving_overrides)
    merged.update(serving)
    return hf_model.extract(
        json.dumps(config or _QWEN3_6_27B),
        json.dumps(merged),
        phase=phase,
    )


def _env(ex: hf_model.Extracted) -> dict[str, float]:
    assert ex.program is not None
    return expr.evaluate_all(list(ex.program.derived),
                             roofline_model.with_default_params(ex.params))


def _evaluate(ex: hf_model.Extracted) -> roofline_model.RooflineResult:
    assert ex.program is not None
    return roofline_model.evaluate(ex.params,
                                   ex.program.collectives,
                                   program=ex.program)


class ConfigTest(unittest.TestCase):

    def test_text_config_unwraps_nested_multimodal_configs(self):
        cfg = hf_model.text_config({
            'model_type': 'qwen3_5',
            'text_config': {
                'model_type': 'qwen3_5_text'
            },
        })
        self.assertEqual(cfg['model_type'], 'qwen3_5_text')
        cfg2 = hf_model.text_config({
            'model_type': 'vlm',
            'language_config': {
                'hidden_size': 4096
            },
        })
        self.assertEqual(cfg2['hidden_size'], 4096)

    def test_layer_kinds_from_layer_types_or_interval(self):
        kinds = hf_model.layer_kinds(_QWEN3_6_27B['text_config'])
        self.assertEqual(len(kinds), 64)
        self.assertEqual(kinds[:4], ['LOCAL', 'LOCAL', 'LOCAL', 'GLOBAL'])
        self.assertEqual(
            hf_model.layer_kinds({
                'num_hidden_layers': 8,
                'full_attention_interval': 4,
            }),
            ['LOCAL'] * 3 + ['GLOBAL'] + ['LOCAL'] * 3 + ['GLOBAL'],
        )

    def test_rejects_invalid_configs(self):
        cases = (
            (
                'missing_required_fields',
                {
                    'model_type': 'custom_unknown',
                    'num_hidden_layers': 2
                },
                {},
                'missing required Transformer fields',
            ),
            (
                'bad_layer_type',
                {
                    'model_type': 'gemma4',
                    'hidden_size': 1024,
                    'num_attention_heads': 8,
                    'vocab_size': 32000,
                    'num_hidden_layers': 1,
                    'layer_types': ['bogus_attention'],
                },
                {},
                'Unsupported layer type',
            ),
            (
                'unknown_serving_field',
                _QWEN3_6_27B,
                {
                    'max_num_seqs': 64
                },
                'Unknown serving fields',
            ),
            (
                'non_divisor_tp',
                _QWEN3_6_27B,
                {
                    'tp': 3
                },
                'not a multiple of tp=3',
            ),
        )
        for name, cfg, serving, regex in cases:
            with self.subTest(case=name):
                with self.assertRaisesRegex(ValueError, regex):
                    _extract(cfg, serving_overrides=serving)

    def test_rejects_unsupported_phase(self):
        with self.assertRaisesRegex(NotImplementedError, 'kv_transfer'):
            hf_model.extract(json.dumps(_QWEN3_6_27B), phase='kv_transfer')


class GenericHfModelSurveyTest(unittest.TestCase):

    def test_extract_and_evaluate_diverse_hf_models(self):
        cases = (
            ('llama3_1_70b', _LLAMA3_1_70B, {
                'hardware': 'tpu7x=2x2x1',
                'tp': 4,
                'batch': 64
            }, 70.55, 68.45, ('attn_qkv_proj', 'attn_core', 'mlp_gate_up',
                              'mlp_down'), ('swa_core', 'gdn_recurrence',
                                            'mla_core', 'moe_gate_up')),
            ('qwen3_235b_moe', _QWEN3_235B_MOE, {
                'hardware': 'tpu7x=2x2x1',
                'tp': 2,
                'ep': 8,
                'batch': 64
            }, 235.1, 22.2, ('attn_core', 'moe_gate_up', 'moe_down',
                             'moe_comm_in', 'moe_comm_out'),
             ('mlp_gate_up', 'shared_gate_up', 'gdn_recurrence')),
            ('gpt_oss_120b_mxfp4', _GPT_OSS_120B_MXFP4, {
                'hardware': 'tpu7x=2x2x1',
                'tp': 2,
                'ep': 8,
                'batch': 64
            }, 116.8, 4.55, ('swa_core', 'attn_core', 'moe_gate_up',
                             'moe_down'), ('mlp_gate_up', 'gdn_recurrence',
                                           'mla_core')),
            ('deepseek_v2_lite_no_qlora', _DEEPSEEK_V2_LITE, {
                'hardware': 'tpu7x=2x2x1',
                'tp': 2,
                'ep': 8,
                'batch': 64
            }, 15.7, 2.4, ('mla_qkv_a_proj', 'mla_q_b_proj', 'mla_core',
                           'mlp_gate_up', 'shared_gate_up', 'moe_gate_up'),
             ('dsa_indexer_score', 'kda_recurrence', 'mhc_sinkhorn')),
            ('mistral_7b_pure_swa', _MISTRAL_7B_SWA, {
                'hardware': 'tpu7x=1x1x1',
                'tp': 2,
                'batch': 64
            }, 7.24, 6.98, ('swa_qkv_proj', 'swa_core', 'mlp_gate_up',
                            'mlp_down'), ('attn_core', 'attn_qkv_proj',
                                          'moe_gate_up')),
            ('gpt2_xl_ungated_ffn', _GPT2_XL_UNGATED, {
                'hardware': 'tpu7x=1x1x1',
                'tp': 1,
                'batch': 32
            }, 1.55, 1.47, ('attn_qkv_proj', 'attn_core', 'mlp_gate_up',
                            'mlp_down'), ('swa_core', 'moe_gate_up',
                                          'gdn_recurrence')),
        )
        for name, cfg, serving, exp_tot, exp_act, want, ban in cases:
            with self.subTest(model=name):
                ex_dec = _extract(cfg,
                                  phase='decode',
                                  serving_overrides=serving)
                ex_pf = _extract(cfg,
                                 phase='prefill',
                                 serving_overrides=serving)
                self.assertEqual(ex_dec.family, 'hf_llm')
                assert ex_dec.program is not None and ex_pf.program is not None
                res_dec, res_pf = _evaluate(ex_dec), _evaluate(ex_pf)
                self.assertAlmostEqual(res_dec.env['total_p'] / 1e9,
                                       exp_tot,
                                       delta=max(0.5, exp_tot * 0.05))
                self.assertAlmostEqual(res_dec.env['act_p'] / 1e9,
                                       exp_act,
                                       delta=max(0.5, exp_act * 0.10))
                self.assertGreater(res_dec.step_ms('mean'), 0.0)
                self.assertGreater(res_pf.step_ms('mean'), 0.0)
                self.assertEqual(
                    roofline_model.validate_sharding(res_dec.env,
                                                     program=ex_dec.program),
                    [])
                row_keys = {o.key for o in res_dec.ops_mean}
                for key in want:
                    self.assertIn(key, row_keys)
                for key in ban:
                    self.assertNotIn(key, row_keys)

    def test_gpt_oss_mxfp4_auto_detects_fp4_moe_weights(self):
        ex = _extract(
            _GPT_OSS_120B_MXFP4,
            serving_overrides={
                'hardware': 'tpu7x=2x2x1',
                'tp': 2,
                'ep': 8
            },
        )
        self.assertEqual(ex.params['exp_w_b'], 0.5)
        self.assertEqual(ex.params['attn_w_b'], 2.0)

    def test_deepseek_v2_lite_without_qlora_projects_q_from_d_model(self):
        ex = _extract(
            _DEEPSEEK_V2_LITE,
            serving_overrides={
                'hardware': 'tpu7x=1x1x1',
                'tp': 2,
                'ep': 2
            },
        )
        env = _env(ex)
        self.assertEqual(env['q_lora_rank'], 0.0)
        self.assertEqual(env['hf_q_b_in'], 2048.0)
        self.assertEqual(env['hf_qkv_a_cols'], 512.0 + 64.0)

    def test_gpt2_ungated_ffn_charges_two_projections(self):
        ex = _extract(
            _GPT2_XL_UNGATED,
            serving_overrides={
                'hardware': 'tpu7x=1x1x1',
                'tp': 1,
                'batch': 32
            },
        )
        res = _evaluate(ex)
        rows = {o.key: o for o in res.ops_mean}
        self.assertEqual(res.env['n_ffn_projs'], 2.0)
        self.assertEqual(rows['mlp_gate_up'].flops_each, 2 * 16 * 1600 * 6400)


class QwenGdnParityTest(unittest.TestCase):

    def setUp(self):
        super().setUp()
        self.ex = _extract()
        self.res = _evaluate(self.ex)
        self.env = self.res.env
        self.rows = {o.key: o for o in self.res.ops_mean}

    def test_every_parameter_has_a_value_and_a_source(self):
        self.assertEqual(self.ex.family, 'hf_llm')
        self.assertEqual(self.ex.config_name, 'Qwen/Qwen3.6-27B')
        self.assertIs(self.ex.hardware, hw_config.TPU7X)
        assert self.ex.program is not None
        for spec in self.ex.program.param_specs:
            self.assertIn(spec.name, self.ex.params, spec.name)
            self.assertTrue(self.ex.provenance[spec.name], spec.name)
        self.assertEqual(self.ex.params['gpus'], 4.0)
        self.assertEqual(
            (
                self.ex.params['tpu_mesh_x'],
                self.ex.params['tpu_mesh_y'],
                self.ex.params['tpu_mesh_z'],
            ),
            (1.0, 2.0, 1.0),
        )
        self.assertEqual(self.ex.params['gdn_state_b'], 4.0)
        self.assertEqual(self.ex.params['gdn_conv_state_b'], 2.0)
        self.assertEqual(self.ex.params['accepted'], 1.0)

    def test_layer_schedule_and_per_device_shapes(self):
        assert self.ex.program is not None
        kinds = self.ex.program.layer_kinds
        self.assertEqual(kinds.count('local'), 48)
        self.assertEqual(kinds.count('global'), 16)
        self.assertEqual([i for i, k in enumerate(kinds) if k == 'global'][:3],
                         [3, 7, 11])
        self.assertEqual(self.env['hf_global_qkv_cols'], 3584)
        self.assertEqual(self.env['hf_global_o_rows'], 1536)
        self.assertEqual(self.env['hf_gdn_qkvz_cols'], 4096)
        self.assertEqual(self.env['hf_gdn_ba_cols'], 24)
        self.assertEqual(self.env['hf_gdn_conv_dim'], 2560)
        self.assertEqual(self.env['hf_gdn_val_dim'], 1536)
        self.assertEqual(2 * self.env['hf_dense_cols'], 8704)
        self.assertEqual(self.env['vocab_text'] / self.env['vocab_tp'], 62080)
        self.assertEqual(self.env['hf_kv_tok_global_std_b'], 2 * 256 * _BF16)

    def test_collectives_parameter_counts_and_memory(self):
        assert self.ex.program is not None
        by_kind: dict[str, float] = {}
        for c in self.ex.program.collectives:
            self.assertEqual(round(expr.evaluate(c.group_expr, self.env)), 4)
            by_kind[c.kind] = by_kind.get(c.kind, 0.0) + expr.evaluate(
                c.count, self.env)
            payload = expr.evaluate(c.payload, self.env)
            if c.kind == 'AllReduce':
                self.assertEqual(payload, _TOKENS * 5120 * _BF16)
            else:
                self.assertEqual(payload, 256 * 62080 * _BF16)
        self.assertEqual(by_kind, {'AllReduce': 129.0, 'AllGather': 1.0})

        attn = 5120 * (24 * 256 * 2 + 2 * 4 * 256) + 24 * 256 * 5120
        gdn = (5120 * (2 * 16 * 128 + 2 * 48 * 128 + 2 * 48) +
               (2 * 16 * 128 + 48 * 128) * 4 + 48 * 128 * 5120)
        layers = 16 * attn + 48 * gdn + 64 * 3 * 5120 * 17408
        self.assertEqual(self.env['act_p'], layers)
        self.assertEqual(self.env['total_p'], layers + 2 * 248320 * 5120)
        self.assertAlmostEqual(self.env['total_p'] / 1e9, 26.895, places=3)

        state = 12 * 128 * 128 * 4 + 2560 * 3 * _BF16
        self.assertAlmostEqual(self.env['mem_gdn_state'],
                               64 * 48 * state / 1e9)
        self.assertAlmostEqual(self.env['mem_kv_global'],
                               64 * 16 * (8192 + 1024) * 1024 / 1e9)

    def test_weight_gemms_attention_gdn_and_validation(self):
        hbm = self.env['hbm_bw']
        for key, layers, k, n in (
            ('mlp_gate_up', 64, 5120, 8704),
            ('mlp_down', 64, 4352, 5120),
            ('gdn_in_proj', 48, 5120, 4096),
            ('gdn_in_proj_ba', 48, 5120, 24),
            ('gdn_out_proj', 48, 1536, 5120),
            ('attn_qkv_proj', 16, 5120, 3584),
            ('attn_o_proj', 16, 1536, 5120),
            ('unembed', 1, 5120, 62080),
        ):
            row = self.rows[key]
            self.assertEqual(row.bound, 'HBM BW', key)
            nbytes = (k * n + _TOKENS * (k + n)) * _BF16
            self.assertAlmostEqual(row.t_ms,
                                   layers * nbytes / hbm / 1e6,
                                   msg=key)

        self.assertAlmostEqual(self.env['tf_matrix'], 1028.75 * 0.95)
        self.assertEqual(roofline_model.validate_sharding(self.env), [])

    def test_qwen_moe_extract_and_sweep(self):
        moe = json.loads(json.dumps(_QWEN3_6_27B))
        moe['model_type'] = 'qwen3_6_moe'
        moe['text_config']['model_type'] = 'qwen3_6_moe_text'
        moe['text_config']['num_experts'] = 128
        moe['text_config']['num_experts_per_tok'] = 8
        moe['text_config']['moe_intermediate_size'] = 1024
        moe['text_config']['shared_expert_intermediate_size'] = 1024
        ex_dec = _extract(moe,
                          phase='decode',
                          hardware='tpu7x=2x2x1',
                          tp=2,
                          ep=8)
        ex_pf = _extract(moe,
                         phase='prefill',
                         hardware='tpu7x=2x2x1',
                         tp=2,
                         ep=8)
        assert ex_dec.program is not None and ex_pf.program is not None
        res = _evaluate(ex_dec)
        row_keys = {o.key for o in res.ops_mean}
        self.assertIn('moe_gate_up', row_keys)
        self.assertIn('moe_down', row_keys)
        self.assertIn('shared_gate_up', row_keys)
        self.assertIn('moe_comm_in', row_keys)
        pts = roofline_model.e2e_sharding_sweep(ex_dec.program,
                                                ex_pf.program,
                                                concurrency=256,
                                                chunk_budget=2048)
        labels = {p.label for p in pts}
        self.assertIn('TP2xDP4·EP1xETP2', labels)
        self.assertIn('TP2xDP4·EP8', labels)

    def test_prefill_mixed_fp8_and_active_seqs(self):
        ex_p = _extract(phase='prefill')
        res_p = _evaluate(ex_p)
        self.assertEqual(res_p.env['hf_tok'], 2048)
        self.assertEqual(res_p.env['hf_head_tok'], 8)
        self.assertLess(res_p.env['mem_act'], 1.0)

        ex_mix = hf_model.override(
            ex_p,
            {
                'prefill_tokens': 2047.0,
                'decode_seqs': 1.0,
                'decode_kv': 8192.0,
            },
            '--set',
        )
        res_mix = _evaluate(ex_mix)
        rows_mix = {o.key: o for o in res_mix.ops_mean}
        self.assertEqual(res_mix.env['hf_tok'], 2048)
        self.assertEqual(rows_mix['attn_decode'].count, 16)
        self.assertEqual(rows_mix['gdn_decode'].count, 48)

        ex_fp8 = _extract(
            phase='prefill',
            hardware='tpu7x=1x1x1',
            tp=2,
            mlp_dtype='fp8',
            attn_proj_dtype='fp8',
            gdn_in_proj_dtype='fp8',
            kv_cache_dtype='fp8',
            gdn_state_dtype='bf16',
        )
        assert ex_fp8.program is not None
        res_fp8 = _evaluate(ex_fp8)
        ops_fp8 = {op.key: op for op in ex_fp8.program.ops}
        self.assertEqual(ops_fp8['mlp_gate_up'].pipe, 'tf_matrix_fp8')
        self.assertEqual(ops_fp8['gdn_in_proj'].pipe, 'tf_matrix_fp8')
        self.assertEqual(ops_fp8['gdn_out_proj'].pipe, 'tf_matrix')
        self.assertEqual(ops_fp8['unembed'].pipe, 'tf_matrix')
        self.assertEqual(res_fp8.env['hf_gdn_q_elems'], 5120.0)

        ex_part = _extract(batch=64, active_seqs=49)
        res_part = _evaluate(ex_part)
        rows_part = {o.key: o for o in res_part.ops_mean}
        self.assertAlmostEqual(
            rows_part['attn_core'].t_ms / self.rows['attn_core'].t_ms,
            49.0 / 64.0,
            places=4,
        )
        with self.assertRaisesRegex(ValueError, 'active_seqs'):
            _extract(batch=64, active_seqs=65)

    def test_steady_state_e2e_sweep(self):
        ex_tp8 = _extract(hardware='tpu7x=2x2x1', tp=8, batch=256)
        assert ex_tp8.program is not None
        res_tp8 = _evaluate(ex_tp8)
        self.assertTrue(roofline_model.validate_sharding(res_tp8.env))
        self.assertEqual(
            roofline_model.validate_sharding(res_tp8.env,
                                             program=ex_tp8.program),
            [],
        )

        r2_kwargs = dict(
            hardware='tpu7x=2x2x1',
            tp=2,
            batch=256,
            prompt_len=8192,
            output_len=1024,
            prefill_tokens=2048,
            gdn_chunk_size=128,
            mlp_dtype='fp8',
            attn_proj_dtype='fp8',
            gdn_in_proj_dtype='fp8',
            kv_cache_dtype='fp8',
            gdn_state_dtype='bf16',
            hbm_reserved_gib=11.7,
        )
        ex_dec = _extract(phase='decode', **r2_kwargs)
        ex_pf = _extract(phase='prefill', **r2_kwargs)
        assert ex_dec.program is not None and ex_pf.program is not None
        sweep_256 = roofline_model.e2e_sharding_sweep(
            ex_dec.program,
            ex_pf.program,
            concurrency=256,
            chunk_budget=2048,
            isl=8192,
            osl=1024,
        )
        self.assertEqual(sweep_256[0].tp, 2)
        sweep_768 = roofline_model.e2e_sharding_sweep(
            ex_dec.program,
            ex_pf.program,
            concurrency=768,
            chunk_budget=2048,
            isl=8192,
            osl=1024,
        )
        self.assertEqual(sweep_768[0].tp, 1)


class Gemma4ParityTest(unittest.TestCase):

    def _extract_g4(
        self,
        config: Mapping[str, object] | None = None,
        *,
        phase: str = 'decode',
        **serving: object,
    ) -> hf_model.Extracted:
        base: dict[str, object] = {
            'model': 'google/gemma-4-26B-A4B-it',
            'hardware': 'tpu7x=2x2x1',
            'tp': 2,
            'batch': 256,
            'prompt_len': 8192,
            'output_len': 1024,
            'prefill_tokens': 2048,
        }
        base.update(serving)
        return hf_model.extract(json.dumps(config or _GEMMA4_26B_MOE),
                                json.dumps(base),
                                phase=phase)

    def test_extract_moe_26b_shapes_k_eq_v_and_cross_dp_ep(self):
        ex = self._extract_g4()
        self.assertEqual(ex.family, 'hf_llm')
        assert ex.program is not None
        kinds = ex.program.layer_kinds
        self.assertEqual(kinds.count('local'), 25)
        self.assertEqual(kinds.count('global'), 5)

        env = _env(ex)
        self.assertEqual(env['hf_q_heads'], 8.0)
        self.assertEqual(env['hf_kv_local_heads'], 4.0)
        self.assertEqual(env['hf_kv_global_heads'], 1.0)
        self.assertEqual(env['hf_global_kv_proj_mult'], 1.0)
        self.assertEqual(env['hf_dense_cols'], 1056.0)
        self.assertEqual(env['hf_exp_per_dev'], 128.0)
        self.assertEqual(env['hf_moe_cols'], 352.0)
        self.assertAlmostEqual(env['total_p'] / 1e9, 25.23, delta=0.5)
        self.assertAlmostEqual(env['act_p'] / 1e9, 3.084, delta=0.05)

        env_stock = _env(self._extract_g4(k_eq_v_kv_dedup=0))
        env_dedup = _env(self._extract_g4(k_eq_v_kv_dedup=1))
        self.assertAlmostEqual(env_stock['mem_kv_global'],
                               2.0 * env_dedup['mem_kv_global'],
                               places=6)

        res_etp = _evaluate(self._extract_g4(tp=2, ep=1))
        res_ep8 = _evaluate(self._extract_g4(tp=2, ep=8))
        by_etp = {o.key: o.t_ms for o in res_etp.ops_mean}
        by_ep8 = {o.key: o.t_ms for o in res_ep8.ops_mean}
        self.assertEqual(by_etp['moe_comm_in'], 0.0)
        self.assertGreater(by_ep8['moe_comm_in'], 0.0)
        self.assertGreater(by_ep8['moe_comm_out'], 0.0)
        self.assertLess(res_ep8.env['mem_experts'], res_etp.env['mem_experts'])

    def test_dense_31b_and_ep_etp_sweep(self):
        ex_dense = self._extract_g4(_GEMMA4_31B_DENSE,
                                    model='google/gemma-4-31B-it',
                                    tp=4)
        res_dense = _evaluate(ex_dense)
        row_keys = {o.key: o for o in res_dense.ops_mean}
        self.assertNotIn('moe_gate_up', row_keys)
        self.assertIn('mlp_gate_up', row_keys)
        self.assertIn('swa_core', row_keys)
        self.assertIn('attn_core', row_keys)

        dec = self._extract_g4(phase='decode')
        pf = self._extract_g4(phase='prefill')
        assert dec.program is not None and pf.program is not None
        pts = roofline_model.e2e_sharding_sweep(dec.program,
                                                pf.program,
                                                concurrency=256,
                                                chunk_budget=2048)
        labels = {p.label for p in pts}
        self.assertIn('TP2xDP4·EP1xETP2', labels)
        self.assertIn('TP2xDP4·EP2', labels)
        self.assertIn('TP2xDP4·EP8', labels)

        pf_ep8 = self._extract_g4(phase='prefill',
                                  tp=2,
                                  ep=8,
                                  batch=256,
                                  prefill_tokens=2048)
        by_key = {o.key: o.t_ms for o in _evaluate(pf_ep8).ops_mean}
        self.assertGreater(by_key['moe_comm_in'], 12.0)


class Glm5DeepSeekParityTest(unittest.TestCase):

    def test_compressed_tensors_fp8_weights(self):
        # Weight-only: activations and KV stay wide unless the config says.
        config = dict(_QWEN3_6_27B)
        group = {'weights': {'type': 'float', 'num_bits': 8}}
        config['quantization_config'] = {
            'quant_method': 'compressed-tensors',
            'config_groups': {
                'group_0': group
            },
        }
        ex = _extract(config)
        pipes = {op.key: op.pipe for op in ex.program.ops}
        self.assertEqual(pipes['mlp_gate_up'], 'tf_matrix')
        self.assertEqual((ex.params['mlp_w_b'], ex.params['act_b'],
                          ex.params['kv_b_global']), (1.0, 2.0, 2.0))
        config['quantization_config']['kv_cache_scheme'] = group['weights']
        ex = _extract(config)  # the KV cache alone: activations stay wide
        self.assertEqual((ex.params['act_b'], ex.params['kv_b_global']),
                         (2.0, 1.0))
        group['input_activations'] = group['weights']
        ex = _extract(config)
        pipes = {op.key: op.pipe for op in ex.program.ops}
        self.assertEqual((pipes['mlp_gate_up'], pipes['unembed']),
                         ('tf_matrix_fp8', 'tf_matrix'))
        self.assertEqual(ex.params['kv_b_global'], 1.0)

    def test_glm5_2_fp8_auto_detects_fp8_and_ici_comm(self):
        serving = {
            'model': 'zai-org/GLM-5-FP8',
            'hardware': 'tpu7x=2x2x4',
            'tp': 2,
            'ep': 32,
            'batch': 256,
            'prompt_len': 8192,
            'output_len': 1024,
            'prefill_tokens': 2048,
        }
        dec = hf_model.extract(json.dumps(_GLM5_2_FP8),
                               json.dumps(serving),
                               phase='decode')
        pf = hf_model.extract(json.dumps(_GLM5_2_FP8),
                              json.dumps(serving),
                              phase='prefill')
        self.assertEqual(dec.family, 'hf_llm')
        self.assertEqual(dec.params['exp_w_b'], 1.0)
        assert dec.program is not None and pf.program is not None
        self.assertAlmostEqual(_env(dec)['total_p'] / 1e9, 744.0, delta=10.0)

        pts = roofline_model.e2e_sharding_sweep(dec.program,
                                                pf.program,
                                                concurrency=256,
                                                chunk_budget=2048)
        by_label = {p.label: p for p in pts}
        self.assertTrue(by_label['TP2xDP16·EP32'].fits_hbm)
        self.assertFalse(by_label['TP32xDP1·EP32'].fits_hbm)

        pf_ici = hf_model.extract(
            json.dumps(_GLM5_2_FP8),
            json.dumps(dict(serving, tp=16, ep=32, batch=64)),
            phase='prefill',
        )
        by_key = {o.key: o.t_ms for o in _evaluate(pf_ici).ops_mean}
        self.assertGreater(by_key['moe_comm_in'], 30.0)
        self.assertGreater(by_key['moe_out_comm'], 1.0)
        pts_odd = roofline_model.e2e_sharding_sweep(dec.program,
                                                    pf.program,
                                                    concurrency=830,
                                                    chunk_budget=2048)
        self.assertIn('TP2xDP16·EP32', {p.label for p in pts_odd})

    def test_glm5_3_flash_kda_dsa_mhc_and_deepseek_v3_omission(self):
        dec_flash = hf_model.extract(
            json.dumps(_GLM5_3_FLASH),
            json.dumps({
                'hardware': 'tpu7x=2x2x1',
                'tp': 8,
                'ep': 8,
                'batch': 128,
                'prompt_len': 4096,
                'output_len': 1024,
            }),
            phase='decode',
        )
        assert dec_flash.program is not None
        res_flash = _evaluate(dec_flash)
        row_keys = {o.key for o in res_flash.ops_mean}
        cat_keys = {c for c, _ in dec_flash.program.categories}
        mem_keys = {m for m, _ in dec_flash.program.memory_rows}
        self.assertIn('mhc', cat_keys)
        self.assertIn('mhc_sinkhorn', row_keys)
        self.assertIn('kda_recurrence', row_keys)
        self.assertIn('dsa_indexer_score', row_keys)
        self.assertIn('mla_core', row_keys)
        self.assertIn('mem_kda', mem_keys)
        self.assertIn('mem_mhc', mem_keys)
        self.assertIn('mem_kda_state', mem_keys)

        dec_ds = hf_model.extract(
            json.dumps(_DEEPSEEK_V3),
            json.dumps({
                'hardware': 'tpu7x=2x2x4',
                'tp': 4,
                'ep': 32,
                'batch': 128,
            }),
            phase='decode',
        )
        ds_rows = {o.key for o in _evaluate(dec_ds).ops_mean}
        self.assertIn('mla_core', ds_rows)
        self.assertIn('moe_gate_up', ds_rows)
        self.assertNotIn('dsa_indexer_score', ds_rows)
        self.assertNotIn('kda_recurrence', ds_rows)
        self.assertNotIn('mhc_sinkhorn', ds_rows)


if __name__ == '__main__':
    unittest.main()

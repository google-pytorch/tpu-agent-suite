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
"""Generic Hugging Face LLM adapter for `sol_analyzer` (TPU serving).

Infers the model architecture structurally from any Hugging Face `config.json`
(top-level or nested `text_config` / `language_config` / `llm_config`) with no
hardcoded `model_type` allowlist, composing only the active `hf_blocks`
primitives. Reuses `package/scripts/common/oss_meshes.py:ModelShape` for core
dimension extraction when available.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import pathlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import dtypes
import hf_blocks
import hw_config
import program
import roofline_model

FAMILY_NAME = 'hf_llm'

MANUAL_DEFAULTS: dict[str, tuple[float, str]] = {
    'vocab_text': (262144.0, 'DEFAULT: text vocab size'),
    'vocab_in': (262144.0, 'DEFAULT: input embedding vocab size'),
    'accepted': (1.0, 'DEFAULT: 1 token per sequence per step'),
    'imbalance': (1.0, 'DEFAULT: balanced MoE routing'),
    'overlap': (0.0, 'DEFAULT: 0 = serial step (set 0..1 for overlap)'),
    'overlap_layer': (-1.0, 'DEFAULT: -1 = use global overlap'),
    'overlap_embed': (-1.0, 'DEFAULT: -1 = use global overlap'),
    'overlap_head': (-1.0, 'DEFAULT: -1 = use global overlap'),
    'coll_b': (2.0, 'DEFAULT: bf16 collective payloads'),
    'act_b': (2.0, 'DEFAULT: bf16 intermediate activations'),
    'router_w_b': (2.0, 'DEFAULT: bf16 router weights'),
    'head_ops': (1.0, 'DEFAULT: include final RMSNorm + LM head + sampling'),
    'coll_wire': (1.0, 'DEFAULT: collectives charge wire bytes'),
}


@dataclasses.dataclass(frozen=True)
class Extracted:
    """Roofline inputs extracted from a model config, with per-param provenance."""

    params: dict[str, float]
    provenance: dict[str, str]
    hardware: hw_config.HardwareSpec
    config_name: str
    warnings: list[str]
    program: program.PhaseProgram | None = None
    phase: program.PhaseKind = 'decode'
    family: str = 'hf_llm'
    rebuild_program: (Callable[[Mapping[str, float], Mapping[str, str]],
                               program.PhaseProgram]
                      | None) = None

    @property
    def n_layers(self) -> int:
        return int(self.params.get('n_layers', 0))


def override(
    ex: Extracted,
    values: Mapping[str, float],
    source: str = '--set',
) -> Extracted:
    """Returns a copy of `ex` with selected numeric params replaced."""
    params = dict(ex.params)
    prov = dict(ex.provenance)
    for k, v in values.items():
        params[k] = float(v)
        prov[k] = source
    prog: program.PhaseProgram | None = None
    if ex.rebuild_program is not None:
        prog = ex.rebuild_program(params, prov)
    elif ex.program is not None:
        prog = roofline_model.build_phase_program(
            params,
            ex.program.collectives,
            phase=ex.phase,
            family=ex.family,
            config_name=ex.config_name,
            provenance=prov,
            hardware=ex.hardware,
            token_geometry=ex.program.token_geometry,
            blocks=ex.program.blocks,
            attention_pattern=ex.program.layer_kinds,
            warnings=ex.warnings,
            sharding_keys=ex.program.sharding_keys,
        )
    return dataclasses.replace(ex,
                               params=params,
                               provenance=prov,
                               program=prog)


_GLOBAL_LAYER_TYPES = frozenset({
    'full_attention',
    'mla',
    'deepseek_sparse_attention',
    'global_attention',
})
_SWA_LAYER_TYPES = frozenset({
    'sliding_attention',
    'sliding_window',
    'local_attention',
    'chunked_attention',
})
_LINEAR_LAYER_TYPES = frozenset({
    'linear_attention',
    'gdn',
    'gated_deltanet',
    'kda',
    'mamba',
    'mamba2',
})
_UNGATED_MODEL_TYPES = frozenset({
    'gpt2',
    'opt',
    'bloom',
    'gpt_neox',
    'gptj',
    'falcon',
})

_OSS_MODEL_SHAPE: Any = None
_OSS_MODEL_SHAPE_LOADED = False


def _get_oss_model_shape() -> Any:
    """Loads `common/oss_meshes.py:ModelShape` when present in the package."""
    global _OSS_MODEL_SHAPE, _OSS_MODEL_SHAPE_LOADED
    if _OSS_MODEL_SHAPE_LOADED:
        return _OSS_MODEL_SHAPE
    _OSS_MODEL_SHAPE_LOADED = True
    cand = (pathlib.Path(__file__).resolve().parent.parent / 'common' /
            'oss_meshes.py')
    if cand.is_file():
        spec = importlib.util.spec_from_file_location('_sol_oss_meshes', cand)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(mod)
                _OSS_MODEL_SHAPE = getattr(mod, 'ModelShape', None)
            except Exception:  # pylint: disable=broad-except
                _OSS_MODEL_SHAPE = None
    return _OSS_MODEL_SHAPE


class UnsupportedModelConfigError(ValueError):
    """Raised when a `config.json` lacks required decoder Transformer fields."""


@dataclasses.dataclass(frozen=True)
class ServingConfig:
    """Unified serving setup for any Hugging Face LLM roofline evaluation."""

    model: str = ''
    hardware: str = 'tpu7x=1x2x1'
    tp: int | None = None
    ep: int | None = None
    expert_tp: int | None = None
    batch: int = 64
    active_seqs: int | None = None
    prompt_len: int = 8192
    output_len: int = 1024
    prefill_tokens: int = 2048
    decode_seqs: int = 0
    decode_kv: int | None = None
    head_seqs: int = 8
    gdn_chunk_size: int = 64
    kda_chunk_size: int = 64
    k_eq_v_kv_dedup: int = 1
    weight_dtype: str | None = None
    kv_cache_dtype: str | None = None
    act_dtype: str | None = None
    mlp_dtype: str | None = None
    moe_dtype: str | None = None
    shared_dtype: str | None = None
    attn_proj_dtype: str | None = None
    mla_dtype: str | None = None
    kda_dtype: str | None = None
    dsa_wq_dtype: str | None = None
    gdn_in_proj_dtype: str | None = None
    gdn_ba_proj_dtype: str | None = None
    gdn_out_proj_dtype: str | None = None
    lm_head_dtype: str | None = None
    gdn_state_dtype: str | None = None
    hbm_reserved_gib: float | None = None
    clock_mode: str = 'xprof'

    @classmethod
    def from_json(cls, text: str) -> ServingConfig:
        """Parses the serving JSON; unknown fields raise `ValueError`."""
        raw = json.loads(text) if text.strip() else {}
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(
                f'Unknown serving fields {unknown}; known: {sorted(known)}')
        return cls(**raw)


@dataclasses.dataclass(frozen=True)
class HfArchSpec:
    """Structural architectural traits inferred purely from `config.json`."""

    kinds: tuple[str, ...]
    local_mixer: str | None
    global_mixer: str | None
    has_dsa: bool
    has_out_gate: bool
    has_mhc: bool
    has_dense: bool
    has_moe: bool
    has_shared: bool
    parallel_dense_moe: bool
    sandwich_norms: bool
    fused_add_norm: bool


def text_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Returns the text-model fields of a (possibly multimodal) `config.json`."""
    sub_key = None
    for candidate in ('text_config', 'language_config', 'llm_config'):
        if isinstance(config.get(candidate), Mapping):
            sub_key = candidate
            break
    if sub_key is None:
        return dict(config)
    merged = {k: v for k, v in config.items() if k != sub_key}
    merged.update(config[sub_key])
    if 'quantization_config' not in merged and 'quantization_config' in config:
        merged['quantization_config'] = config['quantization_config']
    return merged


def _has_gdn_fields(cfg: Mapping[str, Any]) -> bool:
    return bool(
        cfg.get('linear_num_key_heads') or cfg.get('linear_num_value_heads'))


def _has_kda_fields(cfg: Mapping[str, Any]) -> bool:
    return bool(cfg.get('linear_attn_config') or cfg.get('linear_num_heads'))


def _infer_layer_schedule(
    cfg: Mapping[str, Any], ) -> tuple[list[str], str | None]:
    """Infers per-layer `'LOCAL'`/`'GLOBAL'` kinds and local mixer primitive."""
    n_layers = int(cfg['num_hidden_layers'])
    types_raw = cfg.get('layer_types')
    if types_raw is not None:
        if len(types_raw) != n_layers:
            raise ValueError(
                f'layer_types has {len(types_raw)} entries for {n_layers} layers'
            )
        kinds: list[str] = []
        saw_swa = False
        saw_linear = False
        saw_kda = False
        for entry in types_raw:
            t = str(entry)
            if t in _GLOBAL_LAYER_TYPES:
                kinds.append('GLOBAL')
            elif t in _SWA_LAYER_TYPES:
                kinds.append('LOCAL')
                saw_swa = True
            elif t in _LINEAR_LAYER_TYPES:
                kinds.append('LOCAL')
                saw_linear = True
                if t == 'kda':
                    saw_kda = True
            else:
                raise ValueError(f'Unsupported layer type {t!r}')
        if saw_swa:
            return kinds, 'swa'
        if saw_linear:
            if saw_kda or (_has_kda_fields(cfg) and not _has_gdn_fields(cfg)):
                return kinds, 'kda'
            return kinds, 'gdn'
        return kinds, None

    if _has_gdn_fields(cfg):
        interval = max(1, int(cfg.get('full_attention_interval', 4) or 4))
        kinds = [
            'GLOBAL' if (i + 1) % interval == 0 else 'LOCAL'
            for i in range(n_layers)
        ]
        return kinds, ('gdn' if 'LOCAL' in kinds else None)

    if _has_kda_fields(cfg):
        interval = max(1, int(cfg.get('full_attention_interval', 4) or 4))
        kinds = [
            'GLOBAL' if (i + 1) % interval == 0 else 'LOCAL'
            for i in range(n_layers)
        ]
        return kinds, ('kda' if 'LOCAL' in kinds else None)

    full_interval = int(cfg.get('full_attention_interval') or 0)
    if full_interval > 1:
        kinds = [
            'GLOBAL' if (i + 1) % full_interval == 0 else 'LOCAL'
            for i in range(n_layers)
        ]
        use_swa = cfg.get('use_sliding_window')
        swa_enabled = use_swa is None or bool(use_swa)
        swa_win = cfg.get('sliding_window')
        local_kind = ('swa' if (swa_enabled and isinstance(swa_win, int)
                                and swa_win > 0) else 'gdn')
        return kinds, (local_kind if 'LOCAL' in kinds else None)

    use_swa = cfg.get('use_sliding_window')
    swa_enabled = use_swa is None or bool(use_swa)
    swa_win = cfg.get('sliding_window')
    swa_pattern = cfg.get('sliding_window_pattern')
    if swa_enabled and swa_pattern and int(swa_pattern) > 1:
        pat = int(swa_pattern)
        kinds = [
            'GLOBAL' if (i + 1) % pat == 0 else 'LOCAL'
            for i in range(n_layers)
        ]
        return kinds, ('swa' if 'LOCAL' in kinds else None)

    if swa_enabled and isinstance(swa_win, int) and swa_win > 0:
        max_win_layers = cfg.get('max_window_layers')
        if isinstance(max_win_layers, int) and 0 < max_win_layers < n_layers:
            kinds = [
                'GLOBAL' if i < max_win_layers else 'LOCAL'
                for i in range(n_layers)
            ]
            return kinds, 'swa'
        if (cfg.get('query_pre_attn_scalar') is not None
                and cfg.get('final_logit_softcapping') is not None):
            kinds = [
                'LOCAL' if i % 2 == 0 else 'GLOBAL' for i in range(n_layers)
            ]
            return kinds, 'swa'
        return ['LOCAL'] * n_layers, 'swa'

    return ['GLOBAL'] * n_layers, None


def layer_kinds(cfg: Mapping[str, Any]) -> list[str]:
    """Returns per-layer `'LOCAL'` or `'GLOBAL'` kinds from a HF config dict."""
    kinds, _ = _infer_layer_schedule(cfg)
    return kinds


def _quant_config(raw: Mapping[str, Any]) -> Mapping[str, Any] | None:
    qc = raw.get('quantization_config') or (raw.get('text_config')
                                            or {}).get('quantization_config')
    return qc if isinstance(qc, Mapping) else None


def _not_converted_patterns(raw: Mapping[str, Any]) -> set[str]:
    """Extracts unquantized module suffix patterns from `quantization_config`."""
    qc = _quant_config(raw)
    if qc is None:
        return set()
    out: set[str] = set()
    # compressed-tensors names them in `ignore`; `re:` patterns are skipped.
    for item in [
            *(qc.get('modules_to_not_convert') or ()),
            *(i
              for i in qc.get('ignore') or () if not str(i).startswith('re:'))
    ]:
        s = str(item)
        parts = s.split('.')
        if (len(parts) >= 4 and parts[0] == 'model' and parts[1] == 'layers'
                and parts[2].isdigit()):
            out.add('.'.join(parts[3:]))
        else:
            out.add(s)
    return out


def checkpoint_quant_method(raw: Mapping[str, Any]) -> str:
    """The checkpoint's `quant_method`, or 'fp8' when its `config_groups`
    (compressed-tensors) all hold 8-bit float weights."""
    qc = _quant_config(raw)
    if qc is None:
        return ''
    groups = [
        g.get('weights') or {}
        for g in (qc.get('config_groups') or {}).values()
    ]
    if groups and all(
            w.get('type') == 'float' and w.get('num_bits') == 8
            for w in groups):
        return 'fp8'
    return str(qc.get('quant_method', '')).lower()


def _fp8_acts_and_kv(raw: Mapping[str, Any]) -> tuple[bool, bool]:
    """For an fp8 checkpoint, whether its activations and KV cache are fp8.

    compressed-tensors states both (`input_activations`, `kv_cache_scheme`),
    so a weight-only one keeps them at the model dtype; other formats are
    taken as fp8 throughout.
    """
    qc = _quant_config(raw) or {}
    groups = list((qc.get('config_groups') or {}).values())
    if not groups:
        return True, True
    acts = all((g.get('input_activations') or {}).get('type') == 'float' and (
        g.get('input_activations') or {}).get('num_bits') == 8 for g in groups)
    kv = (qc.get('kv_cache_scheme') or {}).get('num_bits') == 8
    return acts, kv


def _detect_routed_experts(cfg: Mapping[str, Any]) -> int:
    """Returns the number of routed MoE experts, or 0 for dense models."""
    enable_moe = cfg.get('enable_moe_block')
    if enable_moe is not None and not enable_moe:
        return 0
    for key in (
            'n_routed_experts',
            'num_routed_experts',
            'num_local_experts',
            'num_experts',
    ):
        val = cfg.get(key)
        if val is not None and int(val) > 0:
            return int(val)
    return 0


def _detect_top_k(cfg: Mapping[str, Any], has_moe: bool) -> int:
    """Returns the active routed experts per token, or 0 when MoE is off."""
    if not has_moe:
        return 0
    for key in (
            'num_experts_per_tok',
            'top_k_experts',
            'moe_top_k',
            'router_top_k',
    ):
        val = cfg.get(key)
        if val is not None and int(val) > 0:
            return int(val)
    return 2


def _detect_ffn_layers(
    cfg: Mapping[str, Any],
    n_layers: int,
    *,
    has_moe: bool,
    parallel_dense_moe: bool,
) -> tuple[int, int]:
    """Returns `(n_dense_mlp, n_moe_layers)`."""
    if parallel_dense_moe:
        return n_layers, n_layers
    if not has_moe:
        return n_layers, 0
    mlp_types = cfg.get('mlp_layer_types')
    if mlp_types and len(mlp_types) == n_layers:
        n_dense = sum(1 for t in mlp_types if t == 'dense')
        n_moe = sum(1 for t in mlp_types if t == 'sparse')
        return n_dense, n_moe
    if ('mlp_only_layers' in cfg or 'decoder_sparse_step' in cfg
            or 'interleave_moe_layer_step' in cfg):
        mlp_only = set(cfg.get('mlp_only_layers') or ())
        step = max(
            1,
            int(
                cfg.get('decoder_sparse_step')
                or cfg.get('interleave_moe_layer_step') or 1),
        )
        n_moe = sum(1 for i in range(n_layers)
                    if i not in mlp_only and (i + 1) % step == 0)
        return n_layers - n_moe, n_moe
    if 'first_k_dense_replace' in cfg and cfg['first_k_dense_replace']:
        n_dense = min(int(cfg['first_k_dense_replace']), n_layers)
        return n_dense, n_layers - n_dense
    return 0, n_layers


def _detect_n_ffn_projs(cfg: Mapping[str, Any]) -> int:
    if 'gated_mlp' in cfg:
        return 3 if cfg['gated_mlp'] else 2
    mtype = str(cfg.get('model_type', '')).lower()
    if mtype in _UNGATED_MODEL_TYPES:
        return 2
    return 3


def _validate_core_config(cfg: Mapping[str, Any]) -> None:
    """Verifies that `cfg` describes a decoder Transformer with core dims."""
    required = (
        'num_hidden_layers',
        'hidden_size',
        'num_attention_heads',
        'vocab_size',
    )
    missing = [k for k in required if not cfg.get(k)]
    if missing:
        mtype = str(cfg.get('model_type') or '')
        raise UnsupportedModelConfigError(
            f'Unsupported config.json (model_type={mtype!r}): missing required'
            f' Transformer fields {missing}')


def infer_arch(cfg: Mapping[str, Any]) -> HfArchSpec:
    """Infers all structural architecture traits from a normalized HF config."""
    _validate_core_config(cfg)
    kinds, local_mixer = _infer_layer_schedule(cfg)
    n_layers = len(kinds)
    n_global = kinds.count('GLOBAL')
    has_mla = int(cfg.get('kv_lora_rank') or 0) > 0
    global_mixer: str | None = (None if n_global == 0 else
                                ('mla' if has_mla else 'full_attn'))
    index_topk = int(cfg.get('index_topk') or 0)
    index_n_heads = int(cfg.get('index_n_heads') or 0)
    index_head_dim = int(cfg.get('index_head_dim') or 0)
    has_dsa = (global_mixer == 'mla' and index_topk > 0 and index_n_heads > 0
               and index_head_dim > 0)
    has_out_gate = bool(cfg.get('attn_output_gate', False))
    has_mhc = bool(cfg.get('mhc', False)) and int(cfg.get('hc_mult', 1)
                                                  or 1) > 1

    n_experts = _detect_routed_experts(cfg)
    has_moe = n_experts > 0
    parallel_dense_moe = bool(cfg.get('enable_moe_block', False)) and has_moe
    n_dense_mlp, n_moe_layers = _detect_ffn_layers(
        cfg, n_layers, has_moe=has_moe, parallel_dense_moe=parallel_dense_moe)
    has_dense = n_dense_mlp > 0
    has_shared = (has_moe and not parallel_dense_moe and bool(
        cfg.get('shared_expert_intermediate_size')
        or cfg.get('n_shared_experts') or cfg.get('num_shared_experts')))
    sandwich_norms = bool(
        parallel_dense_moe or 'enable_moe_block' in cfg
        or cfg.get('final_logit_softcapping') is not None
        or cfg.get('query_pre_attn_scalar') is not None
        or (local_mixer == 'swa' and cfg.get('global_head_dim') is not None))
    fused_add_norm = not sandwich_norms and not has_mla and local_mixer != 'kda'
    return HfArchSpec(
        kinds=tuple(kinds),
        local_mixer=local_mixer,
        global_mixer=global_mixer,
        has_dsa=has_dsa,
        has_out_gate=has_out_gate,
        has_mhc=has_mhc,
        has_dense=has_dense,
        has_moe=has_moe and n_moe_layers > 0,
        has_shared=has_shared,
        parallel_dense_moe=parallel_dense_moe,
        sandwich_norms=sandwich_norms,
        fused_add_norm=fused_add_norm,
    )


def build_program(
    params: Mapping[str, float],
    provenance: Mapping[str, str],
    *,
    hardware: hw_config.HardwareSpec,
    arch: HfArchSpec,
    config_name: str = '',
    warnings: Sequence[str] = (),
    phase: program.PhaseKind = 'decode',
    pipes: Mapping[str, str] | None = None,
) -> program.PhaseProgram:
    """Builds a self-contained `PhaseProgram` for any Hugging Face LLM."""
    if phase not in ('decode', 'prefill'):
        raise NotImplementedError(
            f'{FAMILY_NAME}: only decode and prefill are modeled (got {phase!r})'
        )
    resid_b = params.get('resid_b', 2.0)
    has_dense = arch.has_dense and params.get('n_dense_mlp', 0.0) > 0.0
    has_moe = (arch.has_moe and params.get('n_experts', 0.0) > 0.0
               and params.get('n_moe_layers', 0.0) > 0.0)
    has_shared = arch.has_shared and params.get('d_ff_shared', 0.0) > 0.0
    has_dsa = arch.has_dsa and params.get('n_full_indexer', 0.0) > 0.0
    has_mhc = arch.has_mhc and params.get('hc_mult', 1.0) > 1.0
    act_quant = {
        'attn':
        params.get('attn_act_b', resid_b) < resid_b,
        'mla':
        params.get('mla_act_b', resid_b) < resid_b,
        'gdn':
        any(
            params.get(k, resid_b) < resid_b
            for k in ('gdn_act_b', 'gdn_ba_act_b', 'gdn_out_act_b')),
        'mlp':
        params.get('mlp_act_b', resid_b) < resid_b,
        'moe':
        params.get('moe_act_b', resid_b) < resid_b,
        'embed':
        params.get('embed_act_b', resid_b) < resid_b,
    }
    blocks = hf_blocks.mount_blocks(
        local_mixer=arch.local_mixer,
        global_mixer=arch.global_mixer,
        has_dsa=has_dsa,
        has_out_gate=arch.has_out_gate,
        has_mhc=has_mhc,
        has_dense=has_dense,
        has_moe=has_moe,
        has_shared=has_shared,
        parallel_dense_moe=arch.parallel_dense_moe,
        sandwich_norms=arch.sandwich_norms,
        fused_add_norm=arch.fused_add_norm,
        pipes=pipes,
        act_quant=act_quant,
        phase=phase,
    )
    tg = None
    if phase == 'prefill':
        tg = program.TokenGeometry(
            phase='prefill',
            batch_expr='batch',
            q_tokens_per_seq_expr='1',
            kv_first_expr='prefill_tokens / 2',
            kv_last_expr=
            'MAX(kv_init - prefill_tokens / 2, prefill_tokens / 2)',
            kv_mean_expr='MAX(kv_init / 2, prefill_tokens / 2)',
            causal_mask_factor=0.5,
            hlo_module_regex=r'prefill',
        )
    sharding_keys = (('attn_tp', 'ep', 'expert_tp', 'vocab_tp') if has_moe else
                     ('attn_tp', 'vocab_tp'))
    return roofline_model.build_phase_program(
        params,
        hf_blocks.collectives(
            round(params['attn_tp']),
            round(params['ep']),
            round(params['vocab_tp']),
            local_mixer=arch.local_mixer,
            has_global=arch.global_mixer is not None,
            has_dense=has_dense,
            has_moe=has_moe,
            parallel_dense_moe=arch.parallel_dense_moe,
        ),
        phase=phase,
        family=FAMILY_NAME,
        config_name=config_name,
        provenance=provenance,
        hardware=hardware,
        token_geometry=tg,
        blocks=blocks,
        attention_pattern=arch.kinds,
        warnings=warnings,
        extra_derived=hf_blocks.DERIVED,
        extra_param_specs=hf_blocks.PARAM_SPECS,
        sharding_keys=sharding_keys,
    )


def _extract_attention_dims(
    cfg: Mapping[str, Any],
    arch: HfArchSpec,
    shape: Any,
    serving: ServingConfig,
    put: Callable[[str, float, str], None],
) -> tuple[int, int, int]:
    """Populates attention, MLA/DSA, SWA, GDN, KDA, and mHC geometry params."""
    n_layers = len(arch.kinds)
    n_global = arch.kinds.count('GLOBAL')
    n_local = arch.kinds.count('LOCAL')
    put('n_layers', n_layers, 'config.json num_hidden_layers')
    put(
        'global_frac',
        n_global / n_layers,
        f'config.json layers ({n_global} global, {n_local} local of {n_layers})',
    )
    d_model = shape.hidden_size if shape else int(cfg['hidden_size'])
    put('d_model', d_model, 'config.json hidden_size')
    n_q = shape.num_heads if shape else int(cfg['num_attention_heads'])
    put('n_q', n_q, 'config.json num_attention_heads')
    n_kv = shape.num_kv_heads if shape else int(
        cfg.get('num_key_value_heads') or n_q)
    put('n_kv', n_kv, 'config.json num_key_value_heads')
    n_kv_global = int((shape.num_global_kv_heads if shape else None)
                      or cfg.get('num_global_key_value_heads') or n_kv)
    put(
        'n_kv_global',
        n_kv_global,
        'config.json num_global_key_value_heads'
        if 'num_global_key_value_heads' in cfg else
        'config.json num_key_value_heads',
    )

    if arch.global_mixer == 'mla':
        q_lora = int(cfg.get('q_lora_rank') or 0)
        kv_lora = int(cfg['kv_lora_rank'])
        qk_nope = int(cfg.get('qk_nope_head_dim') or 128)
        qk_rope = int(cfg.get('qk_rope_head_dim') or 0)
        v_hd = int(cfg.get('v_head_dim') or qk_nope)
        head_dim = qk_nope + qk_rope
        global_head_dim = head_dim
        mla_rope_pad = qk_rope if qk_rope > 0 else 64
    else:
        q_lora = kv_lora = qk_nope = qk_rope = v_hd = mla_rope_pad = 0
        head_dim = (shape.head_dim if shape and shape.head_dim else int(
            cfg.get('head_dim') or (d_model // n_q)))
        global_head_dim = int((shape.global_head_dim if shape else None)
                              or cfg.get('global_head_dim') or head_dim)

    put('head_dim', head_dim, 'config.json head_dim (or hidden_size / n_q)')
    put(
        'global_head_dim',
        global_head_dim,
        'config.json global_head_dim'
        if 'global_head_dim' in cfg else 'config.json head_dim',
    )
    put('q_lora_rank', q_lora, 'config.json q_lora_rank')
    put('kv_lora_rank', kv_lora, 'config.json kv_lora_rank')
    put('qk_nope_head_dim', qk_nope, 'config.json qk_nope_head_dim')
    put('qk_rope_head_dim', qk_rope, 'config.json qk_rope_head_dim')
    put('v_head_dim', v_hd, 'config.json v_head_dim')
    put('mla_kv_rope_pad', mla_rope_pad, 'MLA KV-cache RoPE width (or 64 pad)')

    if arch.has_dsa:
        index_topk = int(cfg['index_topk'])
        index_n_heads = int(cfg['index_n_heads'])
        index_head_dim = int(cfg['index_head_dim'])
        index_kpool = max(1, int(cfg.get('index_kpool') or 1))
        idx_types = cfg.get('indexer_types')
        if idx_types and len(idx_types) == n_layers:
            n_full_idx = sum(1 for l_kind, it in zip(arch.kinds, idx_types)
                             if l_kind == 'GLOBAL' and it == 'full')
        else:
            n_full_idx = n_global
        idx_b_tok = ((4 * index_head_dim) if index_kpool > 1 else
                     (index_head_dim + 4))
    else:
        index_topk = index_n_heads = index_head_dim = n_full_idx = idx_b_tok = 0
        index_kpool = 1
    put('n_full_indexer', n_full_idx, 'config.json sparse indexer layers')
    put('index_n_heads', index_n_heads, 'config.json index_n_heads')
    put('index_head_dim', index_head_dim, 'config.json index_head_dim')
    put('index_topk', index_topk, 'config.json index_topk')
    put('index_kpool', index_kpool, 'config.json index_kpool')
    put('idx_cache_b_tok', idx_b_tok, 'sparse indexer K-cache bytes/token')

    window = (int(cfg.get('sliding_window') or 1024)
              if arch.local_mixer == 'swa' else 0)
    put('window', window, 'config.json sliding_window')
    k_eq_v = bool(cfg.get('attention_k_eq_v', False))
    put('attn_k_eq_v', 1.0 if k_eq_v else 0.0, 'config.json attention_k_eq_v')
    put(
        'k_eq_v_kv_dedup',
        float(serving.k_eq_v_kv_dedup),
        'serving k_eq_v_kv_dedup (1=SoL 1x K=V cache, 0=2x K+V)',
    )
    put(
        'attn_out_gate',
        1.0 if arch.has_out_gate else 0.0,
        'config.json attn_output_gate',
    )
    rope_params = cfg.get('rope_parameters') or {}
    default_rotary = float(cfg.get('partial_rotary_factor', 1.0) or 1.0)
    local_rope = float((rope_params.get('sliding_attention')
                        or {}).get('partial_rotary_factor', default_rotary))
    global_rope_def = (0.25 if ('rope_parameters' not in cfg
                                and 'partial_rotary_factor' not in cfg
                                and k_eq_v) else default_rotary)
    global_rope = float((rope_params.get('full_attention')
                         or {}).get('partial_rotary_factor', global_rope_def))
    put('rope_dim_local', local_rope * head_dim,
        'config.json local partial_rotary_factor x head_dim')
    put('rope_dim_global', global_rope * global_head_dim,
        'config.json global partial_rotary_factor x global_head_dim')

    if arch.local_mixer == 'gdn':
        gdn_k_h = int(cfg.get('linear_num_key_heads') or 16)
        gdn_v_h = int(cfg.get('linear_num_value_heads') or 32)
        gdn_k_d = int(cfg.get('linear_key_head_dim') or 128)
        gdn_v_d = int(cfg.get('linear_value_head_dim') or 128)
        gdn_ck = int(cfg.get('linear_conv_kernel_dim') or 4)
    else:
        gdn_k_h = gdn_v_h = gdn_k_d = gdn_v_d = gdn_ck = 0
    put('gdn_k_heads', gdn_k_h, 'config.json linear_num_key_heads')
    put('gdn_v_heads', gdn_v_h, 'config.json linear_num_value_heads')
    put('gdn_k_dim', gdn_k_d, 'config.json linear_key_head_dim')
    put('gdn_v_dim', gdn_v_d, 'config.json linear_value_head_dim')
    put('gdn_conv_k', gdn_ck, 'config.json linear_conv_kernel_dim')
    put('gdn_chunk_size', serving.gdn_chunk_size, 'serving gdn_chunk_size')

    if arch.local_mixer == 'kda':
        kda_cfg = cfg.get('linear_attn_config') or {}
        kda_h = int(
            cfg.get('linear_num_heads') or kda_cfg.get('num_heads') or 0)
        kda_d = int(
            cfg.get('linear_head_dim') or kda_cfg.get('head_dim') or 128)
        kda_ck = int(
            cfg.get('linear_conv_kernel_dim')
            or kda_cfg.get('short_conv_kernel_size') or 4)
    else:
        kda_h = kda_d = kda_ck = 0
    put('kda_heads', kda_h, 'config.json linear_attn_config.num_heads')
    put('kda_head_dim', kda_d, 'config.json linear_attn_config.head_dim')
    put('kda_conv_k', kda_ck, 'config.json KDA short conv kernel size')
    put('kda_chunk_size', serving.kda_chunk_size, 'serving kda_chunk_size')

    hc_mult = int(cfg.get('hc_mult', 1) or 1) if arch.has_mhc else 1
    hc_iters = int(cfg.get('hc_sinkhorn_iters', 0) or 0) if arch.has_mhc else 0
    put('hc_mult', hc_mult, 'config.json hc_mult (mHC)')
    put('hc_sinkhorn_iters', hc_iters, 'config.json hc_sinkhorn_iters')
    return n_layers, d_model, n_full_idx


def _extract_moe_dims(
    cfg: Mapping[str, Any],
    arch: HfArchSpec,
    shape: Any,
    n_layers: int,
    d_model: int,
    put: Callable[[str, float, str], None],
) -> tuple[int, int, int, int]:
    """Populates dense MLP, MoE, shared-expert, and vocab params."""
    n_experts = _detect_routed_experts(cfg)
    top_k = _detect_top_k(cfg, arch.has_moe)
    n_dense_mlp, n_moe_layers = _detect_ffn_layers(
        cfg,
        n_layers,
        has_moe=arch.has_moe,
        parallel_dense_moe=arch.parallel_dense_moe,
    )
    n_ffn_projs = _detect_n_ffn_projs(cfg)
    d_ff_dense = int(
        cfg.get('intermediate_size_mlp') or cfg.get('intermediate_size')
        or cfg.get('moe_intermediate_size') or (4 * d_model))
    d_ff_moe = (int(
        cfg.get('moe_intermediate_size') or cfg.get('intermediate_size') or 0)
                if arch.has_moe else 0)
    if arch.has_shared:
        if cfg.get('shared_expert_intermediate_size'):
            d_ff_shared = int(cfg['shared_expert_intermediate_size'])
        else:
            n_sh = int(
                cfg.get('n_shared_experts') or cfg.get('num_shared_experts')
                or 0)
            d_ff_shared = n_sh * d_ff_moe
    else:
        d_ff_shared = 0

    put('n_dense_mlp', n_dense_mlp, 'config.json dense MLP layers')
    put('n_moe_layers', n_moe_layers, 'config.json sparse MoE layers')
    put('n_ffn_projs', n_ffn_projs,
        'config.json FFN projections (3=gated, 2=std)')
    put('d_ff_dense', d_ff_dense, 'config.json intermediate_size')
    put('d_ff_moe', d_ff_moe, 'config.json moe_intermediate_size')
    put('d_ff_shared', d_ff_shared,
        'config.json shared expert intermediate size')
    put('n_experts', n_experts, 'config.json routed experts')
    put('top_k', top_k, 'config.json top-k routed experts')

    vocab = shape.vocab_size if shape else int(cfg['vocab_size'])
    put('vocab_text', vocab, 'config.json vocab_size')
    put('vocab_in', vocab, 'config.json vocab_size')
    put('head_ops', 1.0, 'final RMSNorm + LM head + sampling every step')
    return n_experts, n_moe_layers, n_ffn_projs, d_ff_moe


def _extract_dtypes(
    raw: Mapping[str, Any],
    cfg: Mapping[str, Any],
    arch: HfArchSpec,
    serving: ServingConfig,
    n_full_idx: int,
    p: dict[str, float],
    src: dict[str, str],
    put: Callable[[str, float, str], None],
) -> dict[str, str]:
    """Populates per-module weight/activation/KV/state dtype bytes and pipes."""
    model_dtype = str(cfg.get('dtype') or cfg.get('torch_dtype') or 'bfloat16')
    quant_method = checkpoint_quant_method(raw)
    ckpt_is_fp8 = quant_method == 'fp8'
    ckpt_is_fp4 = quant_method in ('mxfp4', 'fp4')
    not_conv = _not_converted_patterns(raw)
    default_w = 'fp8' if ckpt_is_fp8 else model_dtype
    acts_fp8, kv_fp8 = _fp8_acts_and_kv(raw) if ckpt_is_fp8 else (False, False)
    default_a = 'fp8' if acts_fp8 else model_dtype
    default_kv = 'fp8' if (n_full_idx > 0 or kv_fp8) else model_dtype

    def put_dtype(
        name: str,
        chosen: str | None,
        default: str,
        what: str,
        *,
        chosen_source: str = 'serving',
    ) -> str:
        spec = chosen or default
        put(
            name,
            dtypes.dtype_bytes(spec),
            f'{what}: {spec} ({chosen_source if chosen else "config.json"})',
        )
        return spec

    def put_module_dtypes(
        w_name: str,
        a_name: str,
        override_spec: str | None,
        what: str,
        *,
        excluded: bool = False,
        ckpt_w_override: str | None = None,
        ckpt_a_override: str | None = None,
    ) -> str:
        if override_spec:
            w_choice = a_choice = override_spec
            w_src = a_src = f'serving {what} override'
        elif excluded and serving.weight_dtype is None:
            w_choice = a_choice = None
            w_src = a_src = 'config.json modules_to_not_convert'
        else:
            w_choice = serving.weight_dtype
            a_choice = serving.act_dtype
            if acts_fp8 and a_choice is None and serving.weight_dtype is not None:
                a_choice = serving.weight_dtype
            w_src = 'serving weight_dtype'
            a_src = 'serving act_dtype'
        w_def = (model_dtype if (excluded and not override_spec) else
                 (ckpt_w_override or default_w))
        a_def = (model_dtype if (excluded and not override_spec) else
                 (ckpt_a_override or default_a))
        w_spec = put_dtype(w_name,
                           w_choice,
                           w_def,
                           f'{what} weights',
                           chosen_source=w_src)
        a_spec = put_dtype(a_name,
                           a_choice,
                           a_def,
                           f'{what} input',
                           chosen_source=a_src)
        return program.pipe_for_family(a_spec, w_spec)

    kda_excluded = any(pat in not_conv for pat in (
        'self_attn.q_proj',
        'self_attn.fused_qkvbfg_a_proj',
        'self_attn.o_proj',
    ))
    dsa_wq_excluded = 'self_attn.indexer.wq_b' in not_conv
    lm_head_excluded = 'lm_head' in not_conv or ckpt_is_fp8

    base_pipe = program.pipe_for_family(model_dtype)
    pipes: dict[str, str] = {
        'attn':
        put_module_dtypes('attn_w_b', 'attn_act_b', serving.attn_proj_dtype,
                          'attention proj'),
        'mla':
        put_module_dtypes('mla_w_b', 'mla_act_b', serving.mla_dtype, 'MLA'),
        'kvb':
        base_pipe,
        'dsa_wq':
        put_module_dtypes('dsa_wq_w_b',
                          'dsa_wq_act_b',
                          serving.dsa_wq_dtype,
                          'DSA wq_b',
                          excluded=dsa_wq_excluded),
        'dsa_wk':
        base_pipe,
        'gdn':
        put_module_dtypes('gdn_w_b', 'gdn_act_b', serving.gdn_in_proj_dtype,
                          'GDN in_proj_qkvz'),
        'gdn_ba':
        put_module_dtypes('gdn_ba_w_b', 'gdn_ba_act_b',
                          serving.gdn_ba_proj_dtype, 'GDN in_proj_ba'),
        'gdn_out':
        put_module_dtypes('gdn_out_w_b', 'gdn_out_act_b',
                          serving.gdn_out_proj_dtype, 'GDN out_proj'),
        'kda':
        put_module_dtypes('kda_w_b',
                          'kda_act_b',
                          serving.kda_dtype,
                          'KDA',
                          excluded=kda_excluded),
        'mlp':
        put_module_dtypes('mlp_w_b', 'mlp_act_b', serving.mlp_dtype,
                          'dense MLP'),
        'shared':
        put_module_dtypes('shared_w_b', 'shared_act_b', serving.shared_dtype
                          or serving.mlp_dtype, 'shared expert'),
        'moe':
        put_module_dtypes(
            'exp_w_b',
            'moe_act_b',
            serving.moe_dtype,
            'routed MoE',
            ckpt_w_override='fp4' if ckpt_is_fp4 else None,
            ckpt_a_override=model_dtype if ckpt_is_fp4 else None),
        'router':
        base_pipe,
        'embed':
        put_module_dtypes('embed_b',
                          'embed_act_b',
                          serving.lm_head_dtype,
                          'LM head',
                          excluded=lm_head_excluded),
        'attn_kernel':
        base_pipe,
        'gdn_kernel':
        base_pipe,
    }
    if arch.global_mixer == 'mla':
        put('attn_w_b', p['mla_w_b'], src['mla_w_b'])
    put_dtype('mla_kvb_b', None, model_dtype, 'MLA absorbed BMM weights')
    put_dtype('dsa_wk_w_b', None, model_dtype, 'DSA wk/weights/gate weights')
    put_dtype('router_w_b', None, model_dtype, 'MoE router weights')

    if bool(cfg.get('tie_word_embeddings', False)):
        put('embed_in_b', 0.0,
            'config.json tie_word_embeddings (LM head table)')
    else:
        put_dtype('embed_in_b', None, model_dtype, 'input embedding')

    put_dtype('kv_b_local', serving.kv_cache_dtype, default_kv,
              'local KV cache')
    put_dtype('kv_b_global', serving.kv_cache_dtype, default_kv,
              'global KV cache')
    put('kv_scale_b', 0.0, 'KV cache without per-token scales')
    weight_dtype = serving.weight_dtype or default_w
    act_dtype = put_dtype(
        'act_b',
        serving.act_dtype or (serving.weight_dtype if acts_fp8 else None),
        default_a,
        'GEMM activations',
    )
    pipes['gemm'] = program.pipe_for_family(act_dtype, weight_dtype)
    put_dtype('resid_b', None, model_dtype, 'residual stream')
    put_dtype('coll_b', None, model_dtype, 'collectives')
    put_dtype('dispatch_b', None, model_dtype, 'EP dispatch')
    put_dtype(
        'gdn_state_b',
        serving.gdn_state_dtype,
        str(cfg.get('mamba_ssm_dtype') or model_dtype),
        'Gated DeltaNet recurrent state',
    )
    put_dtype('gdn_conv_state_b', None, model_dtype,
              'Gated DeltaNet conv state')
    put_dtype('kda_state_b', None, 'fp32', 'KDA recurrent state')
    put_dtype('kda_conv_state_b', None, 'fp32', 'KDA conv state')
    return pipes


def extract(
    hf_config_text: str,
    serving_text: str = '',
    *,
    phase: str = 'decode',
) -> Extracted:
    """Extracts roofline parameters and `PhaseProgram` from any HF `config.json`."""
    if phase not in ('decode', 'prefill'):
        raise NotImplementedError(
            f'{FAMILY_NAME}: only decode and prefill are modeled (got {phase!r})'
        )
    phase_kind: program.PhaseKind = ('prefill'
                                     if phase == 'prefill' else 'decode')
    raw = json.loads(hf_config_text)
    cfg = text_config(raw)
    arch = infer_arch(cfg)

    model_shape_cls = _get_oss_model_shape()
    shape = (model_shape_cls.from_hf_config(cfg)
             if model_shape_cls is not None else None)

    serving = ServingConfig.from_json(serving_text)
    hw, devices, mesh_dims = hw_config.parse_slice_dims(serving.hardware)
    hw = hw_config.with_clock_mode(hw, serving.clock_mode)
    tp = serving.tp or devices
    if devices % tp:
        raise ValueError(f'{devices} devices are not a multiple of tp={tp}')

    p: dict[str, float] = {}
    src: dict[str, str] = {}
    warns: list[str] = []
    if 'gated_mlp' not in cfg:
        mtype = str(cfg.get('model_type', '')).lower()
        if mtype in _UNGATED_MODEL_TYPES:
            warns.append(
                'config.json omits gated_mlp; assuming ungated 2-proj FFN for'
                f' legacy model_type={mtype!r}')

    def put(name: str, value: float, source: str) -> None:
        p[name] = float(value)
        src[name] = source

    n_layers, d_model, n_full_idx = _extract_attention_dims(
        cfg, arch, shape, serving, put)
    n_experts, n_moe_layers, n_ffn_projs, d_ff_moe = _extract_moe_dims(
        cfg, arch, shape, n_layers, d_model, put)
    pipes = _extract_dtypes(raw, cfg, arch, serving, n_full_idx, p, src, put)

    # ---- serving & parallelism ----
    if arch.has_moe:
        if serving.ep is not None:
            ep = serving.ep
        else:
            est_moe_gb = (n_moe_layers * n_experts * n_ffn_projs * d_model *
                          d_ff_moe * p['exp_w_b'] / max(tp, 1) / 1e9)
            if est_moe_gb < hw.hbm_capacity_gib * 0.75 and (
                    tp == 1 or d_ff_moe % tp == 0):
                ep = 1
            elif n_experts % devices == 0:
                ep = devices
            elif n_experts % tp == 0:
                ep = tp
            else:
                ep = 1
        if serving.expert_tp is not None:
            etp = serving.expert_tp
        elif ep <= tp and tp % ep == 0:
            etp = tp // ep
        else:
            etp = 1
    else:
        ep, etp = 1, 1

    put('gpus', devices,
        f'serving hardware {serving.hardware} ({devices} devices)')
    put('attn_tp', tp, 'serving tp')
    put('attn_cp', 1.0, 'serving attn_cp')
    put('ep', ep, 'serving ep (MoE expert parallelism)')
    put('expert_tp', etp, 'serving expert_tp (MoE FFN width sharding)')
    put('vocab_tp', tp, 'serving vocab_tp (= tp)')
    put('res_tok_rep', tp, 'residual stream replicated across TP')
    put('moe_tok_rep', tp, 'MoE input token replication')
    put('batch', serving.batch, 'serving batch (sequences on the slice)')
    if phase_kind == 'decode' and serving.active_seqs is not None:
        if serving.active_seqs <= 0 or serving.active_seqs > serving.batch:
            raise ValueError(
                f'active_seqs ({serving.active_seqs}) must be in 1..batch'
                f' ({serving.batch})')
        put('active_seqs', serving.active_seqs,
            'serving active_seqs (unpadded ragged decode sequences)')
    else:
        put('active_seqs', 0.0, 'defaults to batch')
    put('kv_init', serving.prompt_len, 'serving prompt_len')
    put('out_len', serving.output_len, 'serving output_len')
    put('accepted', 1.0, 'no speculative decoding: 1 token per seq per step')
    put('gen_cache', serving.output_len, 'serving output_len')
    if phase_kind == 'prefill':
        put('prefill_tokens', serving.prefill_tokens, 'serving prefill_tokens')
        put('decode_seqs', serving.decode_seqs, 'serving decode_seqs')
        put('decode_tokens', 0.0, 'prefill phase')
        put(
            'decode_kv', serving.decode_kv if serving.decode_kv is not None
            else serving.prompt_len, 'serving decode_kv')
        put('head_seqs', serving.head_seqs, 'serving head_seqs')
    else:
        put('prefill_tokens', 0.0, 'decode phase')
        put('decode_seqs', 0.0, 'decode phase')
        put('decode_tokens', 0.0, 'decode phase (defaults to batch/dp)')
        put('decode_kv', 0.0, 'decode phase')
        put('head_seqs', 0.0, 'decode phase')
    put('kv_cap_includes_prompt', 1.0, 'paged KV cache includes prompt + gen')
    put('exp_scale_b', 0.0, 'folded/per-tensor scales')
    put('subchannel', 0.0, 'no subchannel scales')

    for k in ('n_q', 'n_kv'):
        if p[k] % tp and tp % p[k]:
            warns.append(f'{k}={p[k]:g} does not divide or tile tp={tp}')
    for k in ('gdn_k_heads', 'gdn_v_heads', 'kda_heads'):
        if p[k] > 0 and p[k] % tp:
            warns.append(f'{k}={p[k]:g} is not a multiple of tp={tp}')

    # ---- defaults & hardware ----
    for name, (value, source) in MANUAL_DEFAULTS.items():
        if name not in p:
            put(name, value, source)
    for name, value in hw.to_params().items():
        put(name, value, hw.source_for(name))
    if serving.hbm_reserved_gib is not None:
        put('hbm_reserved_gib', serving.hbm_reserved_gib,
            'serving hbm_reserved_gib')
    if hw.tpu is not None:
        for axis, dim in zip(('tpu_mesh_x', 'tpu_mesh_y', 'tpu_mesh_z'),
                             mesh_dims):
            put(axis, dim, f'serving hardware {serving.hardware}')

    missing = [
        s.name for s in roofline_model.PARAM_SPECS + hf_blocks.PARAM_SPECS
        if s.name not in p
    ]
    if missing:
        raise ValueError(f'{FAMILY_NAME}: no value for {missing}')

    model_type = str(
        raw.get('model_type') or cfg.get('model_type') or 'hf_llm')
    config_name = serving.model or model_type

    def rebuild(params: Mapping[str, float],
                provenance: Mapping[str, str]) -> program.PhaseProgram:
        return build_program(
            params,
            provenance,
            hardware=hw,
            arch=arch,
            config_name=config_name,
            warnings=warns,
            phase=phase_kind,
            pipes=pipes,
        )

    return Extracted(
        params=p,
        provenance=src,
        hardware=hw,
        config_name=config_name,
        warnings=warns,
        program=rebuild(p, src),
        phase=phase_kind,
        family=FAMILY_NAME,
        rebuild_program=rebuild,
    )

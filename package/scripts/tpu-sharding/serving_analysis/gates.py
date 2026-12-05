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
"""Known-bad serving setting combinations, each tied to the code that proves it.

A rule names the framework it applies to and the source line that is its
evidence (a file in one of the public repos below, and a token in it). Given a
checkout of that repo, a rule whose token is gone is reported as expired and
not applied, so rules retire with the code they describe. Without a checkout
every rule applies. Ported from the Copilot serving optimizer's gates
(2026-11-12), with every evidence line re-checked on public main: vLLM
v0.33.0, tpu-inference main, vllm-torchtpu 7986514.

Stdlib only: arm_preflight and propose.py both use it.

Settings are one flat mapping: env vars by name, CLI flags by flag
(`--data-parallel-size`), and `--additional-config` sharding fields by dotted name
(`sharding.sharding_strategy.enable_dp_attention`).
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Callable, Mapping, Sequence

ERROR = 'error'
WARNING = 'warning'
INFO = 'info'

# Public repos a rule's evidence lives in.
VLLM = 'vllm'
TPU_INFERENCE = 'tpu-inference'
VLLM_TORCHTPU = 'vllm-torchtpu'

_TRUE = frozenset({'1', 'true', 'yes', 'on'})


@dataclasses.dataclass(frozen=True)
class Evidence:
    """A token in a file of one public repo (path relative to its root)."""

    repo: str
    path: str
    token: str


@dataclasses.dataclass(frozen=True)
class Rule:
    """A known-bad setting or combination for one framework."""

    id: str
    severity: str
    # 'vllm' applies to every vLLM backend; 'vllm_tpu' (tpu-inference) and
    # 'vllm_torchtpu' to that backend only.
    framework: str
    evidence: Evidence
    violated: Callable[[Mapping[str, str]], str | None]


@dataclasses.dataclass(frozen=True)
class Issue:
    """One rule outcome."""

    severity: str
    rule: str
    message: str


def _on(c: Mapping[str, str], *names: str) -> bool:
    return any(str(c.get(n, '')).strip().lower() in _TRUE for n in names)


def _int(c: Mapping[str, str], *names: str) -> int:
    for n in names:
        v = str(c.get(n, '')).strip()
        if v:
            try:
                return int(v)
            except ValueError:
                return 0
    return 0


def _tp(c):
    return _int(c, '--tensor-parallel-size', 'tensor_parallel_size', '-tp')


def _dp(c):
    return _int(c, '--data-parallel-size', 'data_parallel_size', '-dp')


def _dcp(c):
    return _int(c, '--decode-context-parallel-size',
                'decode_context_parallel_size', '-dcp')


def _pcp(c):
    return _int(c, '--prefill-context-parallel-size',
                'prefill_context_parallel_size', '-pcp')


def _attention_dp(c: Mapping[str, str]) -> bool:
    return _on(c, 'sharding.sharding_strategy.enable_dp_attention')


def _pathways(c: Mapping[str, str]) -> bool:
    # vllm/envs.py: VLLM_TPU_USING_PATHWAYS is 'proxy' in JAX_PLATFORMS.
    return 'proxy' in str(c.get('JAX_PLATFORMS', '')).lower()


def _multiprocess_dp(c: Mapping[str, str]) -> bool:
    """Whether TPU_MULTIPROCESS_DP resolves on (tpu_platform.py): an explicit
    value wins; unset is on unless attention DP or Pathways."""
    v = str(c.get('TPU_MULTIPROCESS_DP', '')).strip()
    if v:
        return v.lower() in _TRUE
    return not (_attention_dp(c) or _pathways(c))


def _recompilation_check_int(c):
    v = str(c.get('VLLM_XLA_CHECK_RECOMPILATION', '0')).strip()
    if v in ('', '0', '1'):
        return None
    return ('vLLM parses VLLM_XLA_CHECK_RECOMPILATION with int(): use 0 or 1,'
            f' not {v!r}.')


def _multiprocess_dp_vs_attention_dp(c):
    if (_dp(c) > 1 and _on(c, 'TPU_MULTIPROCESS_DP')
            and (_attention_dp(c) or _pathways(c))):
        return ('TPU_MULTIPROCESS_DP=1 with data_parallel_size > 1 raises'
                ' ValueError under attention DP (enable_dp_attention) or on'
                ' Pathways.')
    return None


def _requantize_vs_disable(c):
    if (_on(c, 'DISABLE_WEIGHT_REQUANTIZATION')
            and str(c.get('MOE_REQUANTIZE_WEIGHT_DTYPE', '')).strip()):
        return ('MOE_REQUANTIZE_WEIGHT_DTYPE is asserted unset when'
                ' DISABLE_WEIGHT_REQUANTIZATION is on.')
    return None


def _pad_to_expert0_under_dp(c):
    if _on(c, 'MOE_ROUTE_PADDING_TO_EXPERT0') and _attention_dp(c):
        return 'MOE_ROUTE_PADDING_TO_EXPERT0 is ignored under attention DP.'
    return None


def _tp_divisible_by_dcp(c):
    tp, dcp, pcp = _tp(c), _dcp(c), _pcp(c)
    if dcp > 1 and tp > 0 and (tp * max(1, pcp)) % dcp:
        if pcp > 1:
            return (f'tensor_parallel_size * prefill_context_parallel_size'
                    f' ({tp} * {pcp}) must be divisible by'
                    f' decode_context_parallel_size ({dcp}).')
        return (f'tensor_parallel_size ({tp}) must be divisible by'
                f' decode_context_parallel_size ({dcp}): DCP reuses the TP'
                ' axis.')
    return None


def _pcp_must_be_even(c):
    pcp = _pcp(c)
    if pcp > 1 and pcp % 2:
        return (f'prefill_context_parallel_size ({pcp}) must be even (the ring'
                ' KV cache phase rotates shards between rank pairs).')
    return None


def _pcp_vs_dp(c):
    # sharding.py sets data_parallelism to 1 under TPU_MULTIPROCESS_DP, so only
    # single-process SPMD DP trips the check.
    pcp, dp = _pcp(c), _dp(c)
    if pcp > 1 and dp > 1 and not _multiprocess_dp(c):
        return (f'prefill_context_parallel_size ({pcp}) is not compatible with'
                f' SPMD data parallelism (data_parallel_size {dp},'
                ' TPU_MULTIPROCESS_DP off).')
    return None


def _hierarchical_moe_vs_fused_rs(c):
    if (_on(c, 'MOE_HIERARCHICAL_DISPATCH', 'MOE_HIERARCHICAL_COLLECT')
            and _on(c, 'USE_GMM_FUSED_RS_KERNEL')):
        return ('MOE_HIERARCHICAL_DISPATCH / MOE_HIERARCHICAL_COLLECT are'
                ' ignored when USE_GMM_FUSED_RS_KERNEL is enabled.')
    return None


def _w4a8_requires_fused_ep(c):
    if _on(c, 'MOE_FUSED_EP_ENABLE_W4A8') and not (
            _on(c, 'USE_MOE_FUSED_EP_KERNEL')
            and _on(c, '--enable-expert-parallel', 'enable_expert_parallel')):
        return ('MOE_FUSED_EP_ENABLE_W4A8 requires both'
                ' USE_MOE_FUSED_EP_KERNEL=1 and --enable-expert-parallel.')
    return None


def _dcp_competes_with_dp_attention(c):
    if _dcp(c) > 1 and _attention_dp(c):
        return ('decode_context_parallel_size > 1 divides the TP degree before'
                ' enable_dp_attention sizes attention DP from what is left, so'
                ' attention DP gets at most TP / DCP ranks (an explicit'
                ' attn_dp_size must divide TP / DCP).')
    return None


def _skip_mamba_blocks_vs_prefix_caching(c):
    if (_on(c, 'SKIP_MAMBA_SCHEDULER_BLOCKS')
            and _on(c, '--enable-prefix-caching', 'enable_prefix_caching')):
        return ('SKIP_MAMBA_SCHEDULER_BLOCKS is ignored when prefix caching is'
                " enabled (mamba cache mode not 'none'); GDN layers keep their"
                ' scheduler blocks.')
    return None


_SHARDING = 'tpu_inference/layers/common/sharding.py'
_FUSED_MOE_GMM = 'tpu_inference/layers/common/fused_moe_gmm.py'
RULES: tuple[Rule, ...] = (
    Rule(
        'recompilation_check_needs_int', ERROR, 'vllm',
        Evidence(VLLM, 'vllm/envs.py',
                 'int(os.getenv("VLLM_XLA_CHECK_RECOMPILATION", "0"))'),
        _recompilation_check_int),
    Rule(
        'multiprocess_dp_vs_attention_dp', ERROR, 'vllm_tpu',
        Evidence(TPU_INFERENCE, 'tpu_inference/platforms/tpu_platform.py',
                 'TPU_MULTIPROCESS_DP=1 is not supported with attention DP'),
        _multiprocess_dp_vs_attention_dp),
    Rule(
        'requantize_vs_disable_requantization', ERROR, 'vllm_tpu',
        Evidence(TPU_INFERENCE,
                 'tpu_inference/layers/common/process_weights/moe_weights.py',
                 'assert not envs.MOE_REQUANTIZE_WEIGHT_DTYPE'),
        _requantize_vs_disable),
    Rule(
        'pad_to_expert0_needs_no_attention_dp', WARNING, 'vllm_tpu',
        Evidence(TPU_INFERENCE, 'tpu_inference/layers/vllm/interface/moe.py',
                 'if envs.MOE_ROUTE_PADDING_TO_EXPERT0 and not is_dp:'),
        _pad_to_expert0_under_dp),
    Rule(
        'tp_divisible_by_dcp', ERROR, 'vllm_tpu',
        Evidence(TPU_INFERENCE, _SHARDING,
                 'if tensor_parallelism % decode_context_parallelism != 0:'),
        _tp_divisible_by_dcp),
    Rule(
        'pcp_must_be_even', ERROR, 'vllm_tpu',
        Evidence(TPU_INFERENCE, _SHARDING,
                 'if sharding_strategy.prefill_context_parallelism % 2 != 0:'),
        _pcp_must_be_even),
    Rule(
        'pcp_vs_dp', ERROR, 'vllm_tpu',
        Evidence(TPU_INFERENCE, _SHARDING,
                 'Prefill context parallelism is not compatible with data'),
        _pcp_vs_dp),
    Rule(
        'hierarchical_moe_vs_fused_rs', WARNING, 'vllm_tpu',
        Evidence(TPU_INFERENCE, _FUSED_MOE_GMM,
                 'if envs.MOE_HIERARCHICAL_DISPATCH and (not use_ep'),
        _hierarchical_moe_vs_fused_rs),
    Rule(
        'w4a8_requires_fused_ep_and_ep_enabled', WARNING, 'vllm_torchtpu',
        Evidence(VLLM_TORCHTPU,
                 'src/vllm_torchtpu/layers/adapter/quantization/nvfp4.py',
                 'envs.MOE_FUSED_EP_ENABLE_W4A8'), _w4a8_requires_fused_ep),
    Rule(
        'dcp_competes_with_dp_attention', WARNING, 'vllm_tpu',
        Evidence(
            TPU_INFERENCE, _SHARDING,
            'tensor_parallelism = tensor_parallelism //'
            ' decode_context_parallelism'), _dcp_competes_with_dp_attention),
    Rule(
        'skip_mamba_blocks_vs_prefix_caching', WARNING, 'vllm_tpu',
        Evidence(TPU_INFERENCE, 'tpu_inference/core/runner_slot_mamba.py',
                 "not 'none' (prefix caching)"),
        _skip_mamba_blocks_vs_prefix_caching),
)


def applies(rule: Rule, framework: str) -> bool:
    """'vllm' rules apply to every vLLM backend; others to theirs only."""
    return (not framework or rule.framework == framework
            or framework.startswith(rule.framework + '_'))


def evidence_present(rule: Rule, repo_root: str) -> bool:
    """Whether the rule's evidence token is still in its file under repo_root."""
    try:
        with open(os.path.join(repo_root, rule.evidence.path),
                  encoding='utf-8',
                  errors='ignore') as f:
            return rule.evidence.token in f.read()
    except OSError:
        return False


def check(settings: Mapping[str, str],
          framework: str,
          repos: Mapping[str, str] | None = None,
          rules: Sequence[Rule] = RULES) -> list[Issue]:
    """Rule outcomes for `settings` on `framework`.

    `repos` maps a repo name (VLLM, TPU_INFERENCE, VLLM_TORCHTPU) to a
    checkout; a rule whose evidence is gone from its checkout is reported as an
    INFO `expired` issue and not applied. Repos not given are not checked.
    """
    out: list[Issue] = []
    for r in rules:
        if not applies(r, framework):
            continue
        root = (repos or {}).get(r.evidence.repo)
        if root and not evidence_present(r, root):
            out.append(
                Issue(
                    INFO, r.id,
                    f'expired: {r.evidence.token!r} is no longer in'
                    f' {r.evidence.path} ({r.evidence.repo}); not applied.'))
            continue
        msg = r.violated(settings)
        if msg:
            out.append(Issue(r.severity, r.id, msg))
    return out


def settings_from(
        env: Mapping[str, str] | None = None,
        args: Sequence[str] = (),
        fields: Mapping[str, object] | None = None) -> dict[str, str]:
    """One flat settings mapping from env vars, a vLLM argv and server fields.

    A bare flag (`--enable-expert-parallel`) reads as 'true'; `--no-<flag>`
    as `--<flag>` = 'false'. Server fields `tp` / `dp` map to their flags.
    """
    out = {str(k): str(v) for k, v in (env or {}).items()}
    i, args = 0, [str(a) for a in args]
    while i < len(args):
        a = args[i]
        if a.startswith('--'):
            if '=' in a:
                k, v = a.split('=', 1)
                out[k] = v
            elif i + 1 < len(args) and not args[i + 1].startswith('--'):
                out[a] = args[i + 1]
                i += 1
            elif a.startswith('--no-'):
                out['--' + a[5:]] = 'false'
            else:
                out[a] = 'true'
        i += 1
    for field, flag in (('tp', '--tensor-parallel-size'),
                        ('dp', '--data-parallel-size')):
        if fields and fields.get(field) is not None:
            out[flag] = str(fields[field])
    return out

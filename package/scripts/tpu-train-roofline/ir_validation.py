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
"""Self-contained Roofline IR parameter and formula validation helpers."""

from __future__ import annotations

import re
from typing import Any

BUILTIN_MATH_FUNCTIONS: frozenset[str] = frozenset([
    'abs', 'ceil', 'ceil_div', 'clamp', 'cos', 'exp', 'float', 'floor', 'int',
    'log', 'log10', 'log2', 'max', 'min', 'pad_to', 'round', 'sin', 'sqrt',
    'tan'
])

NOTATION_ALIASES: dict[str, list[str]] = {
    'B': ['N', 'batch_size'],
    'batch_size': ['B', 'N'],
    'N': ['B', 'batch_size'],
    'B_local': ['local_batch_size'],
    'local_batch_size': ['B_local'],
    'S': ['L_seq', 'T', 'seq_len'],
    'seq_len': ['L_seq', 'S', 'T'],
    'T': ['L_seq', 'S', 'seq_len', 'tgt_len'],
    'L_seq': ['S', 'T', 'seq_len'],
    'tgt_len': ['T'],
    'D': ['H', 'd_model', 'hidden_size'],
    'd_model': ['D', 'H', 'hidden_size'],
    'hidden_size': ['D', 'H', 'd_model'],
    'H': ['D', 'd_model', 'hidden_size'],
    'F': ['H_ffn', 'd_ff', 'intermediate_size'],
    'd_ff': ['F', 'H_ffn', 'intermediate_size'],
    'intermediate_size': ['F', 'H_ffn', 'd_ff'],
    'H_ffn': ['F', 'd_ff', 'intermediate_size'],
    'F_shared': ['shared_expert_intermediate_size'],
    'shared_expert_intermediate_size': ['F_shared'],
    'F_expert': ['expert_intermediate_size', 'moe_intermediate_size'],
    'moe_intermediate_size': ['F_expert', 'expert_intermediate_size'],
    'expert_intermediate_size': ['F_expert', 'moe_intermediate_size'],
    'V': ['vocab_size'],
    'vocab_size': ['V'],
    'L': ['N_layers', 'num_hidden_layers', 'num_layers'],
    'num_layers': ['L', 'N_layers', 'num_hidden_layers'],
    'num_hidden_layers': ['L', 'N_layers', 'num_layers'],
    'N_layers': ['L', 'num_hidden_layers', 'num_layers'],
    'H_q': ['h_q', 'num_attention_heads'],
    'h_q': ['H_q', 'num_attention_heads'],
    'num_attention_heads': ['H_q', 'h_q'],
    'H_kv': ['H_s', 'h_kv', 'h_s', 'num_key_value_heads', 'num_state_heads'],
    'h_kv': ['H_kv', 'num_key_value_heads'],
    'num_key_value_heads': ['H_kv', 'h_kv'],
    'D_h': ['d', 'd_kv', 'size_per_head'],
    'd': ['D_h', 'd_kv', 'size_per_head'],
    'd_kv': ['D_h', 'd', 'size_per_head'],
    'size_per_head': ['D_h', 'd', 'd_kv'],
    'H_idx': ['indexer_n_heads'],
    'indexer_n_heads': ['H_idx'],
    'D_idx': ['indexer_head_dim'],
    'indexer_head_dim': ['D_idx'],
    'K_idx': ['indexer_topk'],
    'indexer_topk': ['K_idx'],
    'D_c': ['kv_lora_rank'],
    'kv_lora_rank': ['D_c'],
    'D_c_q': ['D_cq', 'q_lora_rank'],
    'q_lora_rank': ['D_c_q', 'D_cq'],
    'D_cq': ['D_c_q', 'q_lora_rank'],
    'D_v': ['D_h_v', 'd_v', 'v_head_dim', 'value_dim'],
    'v_head_dim': ['D_h_v', 'D_v', 'd_v', 'value_dim'],
    'value_dim': ['D_h_v', 'D_v', 'd_v', 'v_head_dim'],
    'd_v': ['D_h_v', 'D_v', 'v_head_dim', 'value_dim'],
    'D_h_v': ['D_v', 'd_v', 'v_head_dim', 'value_dim'],
    'D_q_nope': ['q_nope_dim', 'qk_nope_head_dim'],
    'q_nope_dim': ['D_q_nope', 'qk_nope_head_dim'],
    'qk_nope_head_dim': ['D_q_nope', 'q_nope_dim'],
    'D_q_rope': ['q_rope_dim', 'qk_rope_head_dim'],
    'q_rope_dim': ['D_q_rope', 'qk_rope_head_dim'],
    'qk_rope_head_dim': ['D_q_rope', 'q_rope_dim'],
    'H_s': ['H_kv', 'h_s', 'num_state_heads'],
    'num_state_heads': ['H_kv', 'H_s', 'h_s'],
    'h_s': ['H_kv', 'H_s', 'num_state_heads'],
    'D_k': ['D_h_qk', 'd_k', 'key_dim'],
    'key_dim': ['D_h_qk', 'D_k', 'd_k'],
    'd_k': ['D_h_qk', 'D_k', 'key_dim'],
    'D_h_qk': ['D_k', 'd_k', 'key_dim'],
    'C': ['chunk_size', 'expert_capacity'],
    'chunk_size': ['C', 'expert_capacity'],
    'expert_capacity': ['C', 'chunk_size'],
    'D_decay_lora': ['decay_rank', 'lora_rank_decay'],
    'decay_rank': ['D_decay_lora', 'lora_rank_decay'],
    'lora_rank_decay': ['D_decay_lora', 'decay_rank'],
    'E': ['num_experts'],
    'num_experts': ['E'],
    'K': ['top_k'],
    'top_k': ['K'],
    'D_latent': ['d_latent', 'latent_dim'],
    'latent_dim': ['D_latent', 'd_latent'],
    'd_latent': ['D_latent', 'latent_dim'],
    'E_routed': ['num_routed_experts'],
    'num_routed_experts': ['E_routed'],
    'E_shared': ['num_shared_experts'],
    'num_shared_experts': ['E_shared'],
    'F_dense': ['dense_intermediate_size'],
    'dense_intermediate_size': ['F_dense'],
    'L_kda': ['num_kda_layers'],
    'num_kda_layers': ['L_kda'],
    'L_mla': ['num_mla_layers'],
    'num_mla_layers': ['L_mla'],
    'D_conv': ['conv_dim', 'in_channels', 'out_channels'],
    'conv_dim': ['D_conv', 'in_channels', 'out_channels'],
    'in_channels': ['D_conv', 'conv_dim', 'out_channels'],
    'out_channels': ['D_conv', 'conv_dim', 'in_channels'],
    'K_conv': ['conv_kernel_size', 'k', 'kernel_size'],
    'kernel_size': ['K_conv', 'conv_kernel_size', 'k'],
    'k': ['K_conv', 'conv_kernel_size', 'kernel_size'],
    'conv_kernel_size': ['K_conv', 'k', 'kernel_size'],
    'W_alpha': ['W_decay', 'W_g'],
    'W_g': ['W_alpha', 'W_decay'],
    'W_decay': ['W_alpha', 'W_g'],
    'W_beta': ['W_b'],
    'W_b': ['W_beta'],
    'W_gate': ['W_g_out'],
    'W_g_out': ['W_gate'],
    'W_down_lat': ['W_down_latent'],
    'W_down_latent': ['W_down_lat'],
    'W_up_lat': ['W_up_latent'],
    'W_up_latent': ['W_up_lat'],
    'W_1': ['W_up'],
    'W_up': ['W_1'],
    'W_2': ['W_down'],
    'W_down': ['W_2'],
    'P': ['world_size'],
    'world_size': ['P'],
    'TP': ['n_dev', 'tensor_parallel_size'],
    'n_dev': ['TP', 'tensor_parallel_size'],
    'tensor_parallel_size': ['TP', 'n_dev'],
    'DP': ['data_parallel_size'],
    'data_parallel_size': ['DP'],
    'FSDP': ['fsdp_size', 'fully_sharded_data_parallel_size'],
    'fsdp_size': ['FSDP', 'fully_sharded_data_parallel_size'],
    'fully_sharded_data_parallel_size': ['FSDP', 'fsdp_size'],
    'EP': ['expert_parallel_size'],
    'expert_parallel_size': ['EP'],
    'CP': ['context_parallel_size'],
    'context_parallel_size': ['CP'],
    'SP': ['sequence_parallel_size'],
    'sequence_parallel_size': ['SP'],
    'M': ['Local Device Memory', 'payload_size'],
    'payload_size': ['Local Device Memory', 'M'],
    'Local Device Memory': ['M', 'payload_size'],
    'N_links': ['#link'],
    '#link': ['N_links'],
    'BW': ['bandwidth'],
    'bandwidth': ['BW'],
    'BW_bi': ['bidirectional BW'],
    'bidirectional BW': ['BW_bi'],
    'BW_uni': ['unidirectional BW'],
    'unidirectional BW': ['BW_uni'],
    'BW_ici': ['BW_ICI', 'Beta', 'ici_bandwidth'],
    'BW_ICI': ['BW_ici', 'Beta', 'ici_bandwidth'],
    'Beta': ['BW_ICI', 'BW_ici', 'ici_bandwidth'],
    'ici_bandwidth': ['BW_ICI', 'BW_ici', 'Beta'],
    'BW_hbm': ['BW_HBM', 'hbm_bandwidth'],
    'BW_HBM': ['BW_hbm', 'hbm_bandwidth'],
    'hbm_bandwidth': ['BW_HBM', 'BW_hbm'],
    't_net_lat': ['L_net', 'alpha'],
    'alpha': ['L_net', 't_net_lat'],
    'L_net': ['alpha', 't_net_lat'],
    'T_allreduce': ['allreduce_time', 't_comm'],
    't_comm': ['T_allreduce', 'allreduce_time'],
    'allreduce_time': ['T_allreduce', 't_comm']
}


def extract_symbols_from_expression(formula_str: Any) -> list[str]:
    """Extracts identifier symbols used in a formula string."""
    if not formula_str or not isinstance(formula_str, str):
        return []

    formula_str = formula_str.strip()
    if formula_str in ("0", "None", "null", ""):
        return []

    formula_str = formula_str.replace("**", "^")
    tokens = re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", formula_str)
    return [t for t in tokens if t not in BUILTIN_MATH_FUNCTIONS]


def collect_defined_symbols(
    data: dict[str, Any], ) -> tuple[dict[str, Any], dict[str, str]]:
    """Collects defined parameter symbols and their values from JSON parameters."""
    defined_values: dict[str, Any] = {}
    defined_locations: dict[str, str] = {}

    params = data.get("parameters", {})
    if not isinstance(params, dict):
        return defined_values, defined_locations
    for cat, items in params.items():
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            sym = item.get("symbol")
            if not sym or not isinstance(sym, str):
                continue
            val = item.get("value")
            defined_values[sym] = val
            defined_locations[sym] = cat

            for alias in NOTATION_ALIASES.get(sym, []):
                if alias not in defined_values:
                    defined_values[alias] = val
                    defined_locations[alias] = f"{cat} (alias of {sym})"

    return defined_values, defined_locations


def _dfs_find_cycles(
    start_node: str,
    current_node: str,
    path: list[str],
    visited: set[str],
    adjacency: dict[str, set[str]],
    cycles: list[list[str]],
) -> None:
    """Recursive DFS helper to find simple cycles using canonical node ordering."""
    for neighbor in sorted(adjacency.get(current_node, set())):
        if neighbor == start_node:
            cycles.append(path + [start_node])
        elif neighbor > start_node and neighbor not in visited:
            visited.add(neighbor)
            _dfs_find_cycles(
                start_node,
                neighbor,
                path + [neighbor],
                visited,
                adjacency,
                cycles,
            )
            visited.remove(neighbor)


def _find_formula_cycles(adjacency: dict[str, set[str]], ) -> list[list[str]]:
    """Finds all simple cycles in a directed dependency graph."""
    cycles: list[list[str]] = []
    for node in sorted(adjacency.keys()):
        _dfs_find_cycles(node, node, [node], {node}, adjacency, cycles)
    return cycles


def check_parameter_circular_dependencies(data: dict[str, Any]) -> list[str]:
    """Checks for circular dependencies in parameter formulas."""
    params = data.get("parameters", {})
    if not isinstance(params, dict):
        return []
    all_param_items: list[dict[str, Any]] = []
    for items in params.values():
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    all_param_items.append(item)

    defined_symbols: set[str] = {
        item["symbol"]
        for item in all_param_items if isinstance(item.get("symbol"), str)
    }
    canonical_map: dict[str, str] = {sym: sym for sym in defined_symbols}
    for sym in defined_symbols:
        for alias in NOTATION_ALIASES.get(sym, []):
            canonical_map.setdefault(alias, sym)

    adjacency: dict[str, set[str]] = {sym: set() for sym in defined_symbols}
    for item in all_param_items:
        sym = item.get("symbol")
        if not sym or not isinstance(sym, str):
            continue
        formula = item.get("formula")
        if formula and isinstance(formula, str) and formula.strip():
            for token in extract_symbols_from_expression(formula):
                dep_sym = canonical_map.get(token, token)
                if dep_sym in defined_symbols:
                    adjacency[sym].add(dep_sym)

    return [
        f"Circular dependency detected in parameter formulas: {' -> '.join(cycle)}"
        for cycle in _find_formula_cycles(adjacency)
    ]


def validate_json_parameters(data: dict[str, Any]) -> list[str]:
    """Validates that all symbols in formulas have raw values in parameters."""
    errors: list[str] = []
    defined_values, _ = collect_defined_symbols(data)

    used_symbols: list[tuple[str, str]] = []

    params = data.get("parameters", {})
    if isinstance(params, dict):
        for cat, items in params.items():
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                param_sym = item.get("symbol", "unknown")
                param_formula = item.get("formula")
                for sym in extract_symbols_from_expression(param_formula):
                    used_symbols.append((
                        sym,
                        f"parameters.{cat} symbol '{param_sym}' formula '{param_formula}'",
                    ))

    raw_modules = data.get("modules", [])
    modules = list(raw_modules) if isinstance(raw_modules, list) else []
    for tier in data.get("hierarchy_tiers") or []:
        if isinstance(tier, dict) and isinstance(tier.get("modules"), list):
            modules.extend(tier["modules"])
    for mod in modules:
        if not isinstance(mod, dict):
            continue
        mod_id = mod.get("id", "?")
        mod_name = mod.get("name", "Unnamed")
        context_prefix = f"Module {mod_id} ({mod_name})"

        for formula_key in (
                "flop_formula",
                "mem_bytes_formula",
                "comm_bytes_formula",
        ):
            formula_val = mod.get(formula_key)
            for sym in extract_symbols_from_expression(formula_val):
                used_symbols.append(
                    (sym,
                     f"{context_prefix} -> {formula_key} '{formula_val}'"))

        for terms_key in ("flop_terms", "mem_bytes_terms", "comm_bytes_terms"):
            terms = mod.get(terms_key, [])
            if not isinstance(terms, list):
                continue
            for term in terms:
                if not isinstance(term, dict):
                    continue
                term_name = term.get("name", "Unnamed term")
                term_formula = term.get("formula")
                for sym in extract_symbols_from_expression(term_formula):
                    used_symbols.append((
                        sym,
                        f"{context_prefix} -> {terms_key} '{term_name}' formula '{term_formula}'",
                    ))

                tp_sym = term.get("throughput_symbol")
                if tp_sym and isinstance(tp_sym, str) and tp_sym.strip():
                    used_symbols.append((
                        tp_sym.strip(),
                        f"{context_prefix} -> {terms_key} '{term_name}' throughput_symbol",
                    ))

    for sym, location in used_symbols:
        if sym not in defined_values:
            errors.append(
                f"Symbol '{sym}' (used in {location}) is missing from parameters."
            )
        elif defined_values[sym] is None or str(
                defined_values[sym]).strip() in (
                    "",
                    "null",
                ):
            errors.append(
                f"Symbol '{sym}' (used in {location}) is present in parameters but"
                " has null/empty value.")

    errors.extend(check_parameter_circular_dependencies(data))

    seen: set[str] = set()
    unique_errors: list[str] = []
    for err in errors:
        if err not in seen:
            seen.add(err)
            unique_errors.append(err)

    return unique_errors

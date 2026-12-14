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
"""Deterministic Markdown Report Renderer for Roofline Analysis.

This module consumes evaluated Roofline Analysis JSON structures conforming to
schemas/roofline-output.json and reorganizes them into standardized, multi-phase
Markdown reports.
"""

import json
import os
import re
from typing import Any

import jsonschema

_DEFAULT_SCHEMA_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "schemas", "roofline-output.json"))


def load_and_validate(data: dict[str, Any],
                      schema: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validates input JSON data against the Roofline JSON schema.

    Args:
    data: Parsed Roofline JSON dataset.
    schema: Optional JSON schema dictionary for validation. If None,
      automatically loads roofline-output.json from the schemas directory.

    Returns:
    The validated data dictionary.

    Raises:
    FileNotFoundError: If roofline-output.json cannot be located when schema is
      None.
    jsonschema.exceptions.ValidationError: If the dataset violates the schema.
    """
    if schema is None:
        if not os.path.exists(_DEFAULT_SCHEMA_PATH):
            raise FileNotFoundError(
                f"Could not locate roofline-output.json at {_DEFAULT_SCHEMA_PATH}."
            )
        with open(_DEFAULT_SCHEMA_PATH, "r", encoding="utf-8") as f:
            schema = json.load(f)

    jsonschema.validate(instance=data, schema=schema)
    return data


def parse_parameter_context(
    parameters: dict[str, list[dict[str, Any]]], ) -> dict[str, Any]:
    """Extracts symbol-to-value mappings and metadata from parameters.

    Args:
    parameters: Dictionary containing 'hardware', 'precision', 'model', and
      'sharded' parameter lists.

    Returns:
    A dictionary mapping canonical symbol strings to numerical or string
    values alongside parameter metadata under '__meta__'.

    Raises:
    ValueError: If a parameter entry is missing the required 'symbol' key.
    """
    param_map: dict[str, Any] = {}
    symbol_meta: dict[str, dict[str, Any]] = {}

    for group_name in ("hardware", "precision", "model", "sharded"):
        for item in parameters.get(group_name, []):
            if "symbol" not in item:
                raise ValueError(
                    f"Parameter item in '{group_name}' missing mandatory 'symbol':"
                    f" {item}")
            sym = item["symbol"]
            val = item.get("value")
            param_map[sym] = val
            symbol_meta[sym] = {
                "name": item.get("name", sym),
                "unit": item.get("unit", ""),
                "citation": item.get("citation", item.get("formula", "")),
                "formula": item.get("formula", ""),
            }

    param_map["__meta__"] = symbol_meta
    return param_map


def extract_symbols(formula_str: str,
                    available_symbols: set[str]) -> list[str]:
    """Returns an ordered list of unique parameter symbols in a formula string.

    Args:
    formula_str: Algebraic equation string to scan for symbols.
    available_symbols: Set of valid parameter symbols defined in context.

    Returns:
    Ordered list of unique parameter symbols appearing in formula_str, sorted
    by their order of initial appearance.
    """
    if not formula_str or formula_str.strip() in ("0", "None", "null", ""):
        return []

    matches: list[tuple[int, str]] = []
    sorted_symbols: list[str] = sorted(available_symbols,
                                       key=len,
                                       reverse=True)
    for sym in sorted_symbols:
        if sym.startswith("__"):
            continue
        pattern = r"\b" + re.escape(sym) + r"\b"
        match = re.search(pattern, formula_str)
        if match:
            matches.append((match.start(), sym))

    matches.sort(key=lambda x: x[0])
    return [sym for _, sym in matches]


def literal_substitute(formula_str: str, param_map: dict[str, Any]) -> str:
    """Performs exact textual substitution of symbols without simplification.

    Args:
    formula_str: Algebraic equation string containing symbol variables.
    param_map: Dictionary mapping symbol names to concrete numeric values.

    Returns:
    The formula string with all variable symbols replaced by literal numbers.
    """
    if not formula_str or formula_str.strip() in ("0", "None", "null", ""):
        return "0"

    expr = formula_str
    sorted_symbols = sorted(
        [k for k in param_map if not k.startswith("__")],
        key=len,
        reverse=True,
    )

    for sym in sorted_symbols:
        val = param_map.get(sym)
        if val is None:
            continue
        val_str = (str(int(val)) if isinstance(val, float)
                   and val.is_integer() else str(val))
        pattern = r"\b" + re.escape(sym) + r"\b"
        expr = re.sub(pattern, val_str, expr)

    return expr


def format_number(val: Any) -> str:
    """Formats numbers with comma grouping for integers and precision for floats.

    Args:
    val: Numerical value (int or float) to format.

    Returns:
    Formatted string representation of the number.
    """
    if isinstance(val, int) or (isinstance(val, float) and val.is_integer()):
        return f"{int(val):,}"
    if isinstance(val, float):
        return f"{val:.6f}"
    return str(val)


def _render_phase0(meta: dict[str, Any], num_modules: int) -> list[str]:
    """Renders Phase 0: Artifact Parsing & Triage section."""
    lines = ["## Phase 0: Artifact Parsing & Triage", ""]
    sources = meta.get("source_files", {})
    mod_blocks_file = sources.get("model_blocks")
    exec_cfg_file = sources.get("exec_config")
    hw_cfg_file = sources.get("hardware_config")
    ev_files = sources.get("evidence_files", [])

    step = 1
    if mod_blocks_file:
        lines.append(
            f"{step}. **Read Mappings:** Ingested `{mod_blocks_file}` to identify"
            f" all {num_modules} chronological forward-pass computational blocks"
            " and active algorithmic options (`[YES]`).")
        step += 1

    ev_parts = []
    if exec_cfg_file:
        ev_parts.append(f"`{exec_cfg_file}`")
    for ef in ev_files:
        if ef:
            ev_parts.append(f"`{ef}`")
    ev_str = ", ".join(ev_parts)

    if ev_parts or hw_cfg_file:
        hw_str = f" along with `{hw_cfg_file}`" if hw_cfg_file else ""
        lines.append(
            f"{step}. **Load Evidence:** Ingested `<MODEL_EVIDENCE_FILES>`"
            f" ({ev_str}){hw_str} to extract quantitative values for all"
            " operational parameters.")
        step += 1

    hw_name = meta.get("hardware")
    engine_name = meta.get("roofline_engine")
    if hw_name or engine_name:
        parts = []
        if hw_name:
            parts.append(f"Hardware `{hw_name}`")
        if engine_name:
            parts.append(f"Roofline Engine `{engine_name}`")
        lines.append(f"{step}. **Target Environment:** {', '.join(parts)}.")
    lines.append("")
    lines.append("---")
    lines.append("")
    return lines


def _render_module_section_ab(mod: dict[str, Any],
                              header_str: str) -> tuple[list[str], bool]:
    """Renders Sections A (Header & Options) and B (Skill Attribution)."""
    lines = [header_str, "", "#### A. Header & Option Extraction"]
    lines.append(f"*   **Replicated Header:** `{header_str}`")

    options = mod.get("options", [])
    if options:
        lines.append("*   **Active Options [YES]:**")
        for opt in options:
            opt_name = opt.get("name", "")
            opt_status = opt.get("status", "[YES]")
            cit_val = opt.get("citation")
            cit_str = f" (Citation: `({cit_val})`)" if cit_val else ""
            lines.append(
                f"    *   `* **{opt_name}** - **{opt_status}**`{cit_str}")
    else:
        lines.append("*   **Active Options [YES]:** None specified.")
    lines.append("")

    lines.append("#### B. Skill Discovery & Attribution")
    flop_terms = mod.get("flop_terms", [])
    mem_terms = mod.get("mem_bytes_terms", [])
    comm_terms = mod.get("comm_bytes_terms", [])
    skill_ref = mod.get("skill_reference", {})
    skill_file = skill_ref.get("skill_file")

    if not flop_terms and not mem_terms and not comm_terms:
        err_msg = skill_ref.get("error_message")
        if err_msg:
            lines.extend([f"`{err_msg}`", "", "---", ""])
        elif skill_file:
            lines.extend(
                [f"*   **Discovered Skill:** `{skill_file}`", "", "---", ""])
        else:
            lines.extend([
                "`No roofline skill or terms provided for this block.`",
                "",
                "---",
                "",
            ])
        return lines, False

    if skill_file:
        lines.extend([f"*   **Discovered Skill:** `{skill_file}`", ""])
    return lines, True


def _render_module_math(mod: dict[str, Any],
                        param_map: dict[str, Any]) -> list[str]:
    """Renders Sections C, D, E, F, and G for a computationally active module."""
    lines: list[str] = []
    meta_map = param_map.get("__meta__", {})
    available_symbols = set(meta_map.keys())
    flop_terms = mod.get("flop_terms", [])
    mem_terms = mod.get("mem_bytes_terms", [])
    comm_terms = mod.get("comm_bytes_terms", [])
    all_terms = flop_terms + mem_terms + comm_terms

    # Section C: Formula Mapping
    lines.append("#### C. Rule-Based Formula Mapping")
    all_syms: set[str] = set()

    groups: list[str] = []
    for t in all_terms:
        g = t.get("group")
        if g and g not in groups:
            groups.append(g)

    if groups:
        for grp in groups:
            lines.append(f"*   **{grp}:**")
            for t in all_terms:
                if t.get("group") == grp:
                    form = t.get("formula", "0")
                    all_syms.update(extract_symbols(form, available_symbols))
                    cit_val = t.get("citation")
                    cit = f" (Citation: `({cit_val})`)" if cit_val else ""
                    lines.append(
                        f"    *   {t.get('name', '')}: $${form}$${cit}")
        ungrouped = [t for t in all_terms if not t.get("group")]
        if ungrouped:
            for t in ungrouped:
                form = t.get("formula", "0")
                all_syms.update(extract_symbols(form, available_symbols))
                cit_val = t.get("citation")
                cit = f" (Citation: `({cit_val})`)" if cit_val else ""
                lines.append(f"*   {t.get('name', '')}: $${form}$${cit}")
    else:
        for t in all_terms:
            form = t.get("formula", "0")
            all_syms.update(extract_symbols(form, available_symbols))
            cit_val = t.get("citation")
            cit = f" (Citation: `({cit_val})`)" if cit_val else ""
            lines.append(f"*   {t.get('name', '')}: $${form}$${cit}")
    lines.append("")

    # Section D: Parameter Inventory & Section E: Cross-Referencing
    sorted_syms = sorted(all_syms, key=lambda x: (len(x), x), reverse=True)
    lines.append("#### D. Operational Parameter Inventory")
    for s in sorted_syms:
        lines.append(f"*   ${s}$: {meta_map.get(s, {}).get('name', s)}")
    lines.extend(["", "#### E. Strict Parameter Evidence Cross-Referencing"])
    for s in sorted_syms:
        val = param_map.get(s)
        if val is None:
            raise ValueError(
                f"Required parameter symbol '{s}' referenced in formula is missing"
                " from parameters dictionary.")
        m_info = meta_map.get(s, {})
        cit_val = m_info.get("citation") or m_info.get("formula")
        cit_str = f" `({cit_val})`" if cit_val else ""
        val_str = (str(int(val)) if isinstance(val, float)
                   and val.is_integer() else str(val))
        lines.append(f"*   ${s} = {val_str}${cit_str}")
    lines.append("")

    # Section F: Value Substitution
    lines.append("#### F. Value Substitution")
    if groups:
        for grp in groups:
            lines.append(f"*   **{grp}:**")
            for t in all_terms:
                if t.get("group") == grp:
                    sub_form = literal_substitute(t.get("formula", "0"),
                                                  param_map)
                    lines.append(
                        f"    *   {t.get('name', '')}: $${sub_form}$$")
        ungrouped = [t for t in all_terms if not t.get("group")]
        if ungrouped:
            for t in ungrouped:
                sub_form = literal_substitute(t.get("formula", "0"), param_map)
                lines.append(f"*   {t.get('name', '')}: $${sub_form}$$")
    else:
        for t in all_terms:
            sub_form = literal_substitute(t.get("formula", "0"), param_map)
            lines.append(f"*   {t.get('name', '')}: $${sub_form}$$")
    lines.append("")

    # Section G: Computation Block
    lines.extend([
        "#### G. Deterministic Computation Block",
        "```python",
        f"# Block {mod.get('id', 0)} Calculation ({mod.get('name', '')})",
    ])
    metrics = mod.get("metrics", {})
    comp_ms = float(metrics.get("compute_time_ms", 0.0))
    mem_ms = float(metrics.get("memory_time_ms", 0.0))
    comm_ms = float(metrics.get("comm_time_ms", 0.0))
    step_ms = float(metrics.get("overall_step_time_ms", 0.0))
    lines.extend([
        f"print(f'Compute Time:       {{ {comp_ms} :.6f}} ms')",
        f"print(f'Memory Access Time: {{ {mem_ms} :.6f}} ms')",
        f"print(f'Communication Time: {{ {comm_ms} :.6f}} ms')",
        f"print(f'Overall Step Time:  {{ {step_ms} :.6f}} ms')",
        "```",
    ])

    if ("arithmetic_intensity" in metrics
            and metrics["arithmetic_intensity"] is not None):
        ai = float(metrics["arithmetic_intensity"])
        lines.append(f"*   **Arithmetic Intensity:** {ai:.2f} FLOPs/Byte")
    if "total_flops" in metrics and metrics["total_flops"] is not None:
        tf = format_number(metrics["total_flops"])
        lines.append(f"*   **Total FLOPs:** {tf}")
    if "total_bytes" in metrics and metrics["total_bytes"] is not None:
        tb = format_number(metrics["total_bytes"])
        lines.append(f"*   **Total Byte Transfers:** {tb} Bytes")

    if metrics.get("comm_payload_bytes", 0) > 0:
        lines.append(
            "*   **All-Reduce Payload Size:**"
            f" {format_number(metrics.get('comm_payload_bytes', 0))} Bytes")

    gb_list = metrics.get("group_breakdown", [])
    if len(gb_list) > 1:
        for g_info in gb_list:
            b_str = f" ({g_info['bound']})" if g_info.get("bound") else ""
            lines.append(
                f"*   **{g_info.get('group_name', '')} Step Time:**"
                f" {float(g_info.get('step_time_ms', 0.0)):.6f} ms{b_str}")
    b_str = f" ({metrics['bound']})" if metrics.get("bound") else ""
    lines.extend([
        f"*   **Compute Time:** {comp_ms:.6f} ms",
        f"*   **Memory Access Time:** {mem_ms:.6f} ms",
        f"*   **Communication Time:** {comm_ms:.6f} ms",
        f"*   **Overall Step Time:** {step_ms:.6f} ms{b_str}",
        "",
        "---",
        "",
    ])
    return lines


def _render_phase2(data: dict[str, Any]) -> list[str]:
    """Renders Phase 2: Total Forward Pass Step Time Estimation."""
    lines = [
        "## Phase 2: Total Forward Pass Step Time Estimation",
        "",
        "### Summary Table of Evaluated Blocks (Per Instance / Single Layer)",
        "",
        ("| Block Name | Compute Time (ms) | Memory Access Time (ms) |"
         " Communication Time (ms) | Overall Step Time (ms) |"),
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for mod in data.get("modules", []):
        metrics = mod.get("metrics", {})
        if float(metrics.get("overall_step_time_ms", 0.0)) > 0:
            name_short = str(mod.get("name", "")).split(" (")[0]
            lines.append(
                f"| **Block {mod.get('id', 0)}: {name_short}** |"
                f" {float(metrics.get('compute_time_ms', 0.0)):.6f} |"
                f" {float(metrics.get('memory_time_ms', 0.0)):.6f} |"
                f" {float(metrics.get('comm_time_ms', 0.0)):.6f} |"
                f" {float(metrics.get('overall_step_time_ms', 0.0)):.6f} |")
    lines.extend(
        ["", "### Summary Table Across Complete Model Forward Pass", ""])
    summary = data.get("summary", {})
    cat_breakdown = summary.get("category_breakdown", {})
    total_model_layers = max(
        [mod.get("num_layers") or 1 for mod in data.get("modules", [])] or [1])

    lines.append(
        f"A single forward pass of the model contains {total_model_layers} total"
        " evaluated layer iterations:")
    for cat_name, c_data in cat_breakdown.items():
        if float(c_data["step_ms"]) > 0:
            lines.append(f"*   {c_data['layer_count']} {cat_name} layers")
    lines.extend([
        "",
        ("| Block Category | Layer Count | Total Compute (ms) | Total Memory"
         " (ms) | Total Comm (ms) | Total Step Time (ms) | Contribution (%) |"
         ),
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    tot_step = float(summary.get("total_step_time_ms", 0.0))
    for cat_name, c_data in cat_breakdown.items():
        pct = (float(c_data["step_ms"]) / tot_step *
               100.0) if tot_step > 0 else 0.0
        lines.append(
            f"| **{cat_name}** | {c_data['layer_count']} |"
            f" {float(c_data['compute_ms']):.4f} |"
            f" {float(c_data['memory_ms']):.4f} | {float(c_data['comm_ms']):.4f} |"
            f" {float(c_data['step_ms']):.4f} | {pct:.2f}% |")
    lines.append(
        f"| **TOTAL FORWARD PASS** | **{total_model_layers}** |"
        f" **{float(summary.get('total_compute_time_ms', 0.0)):.4f}** |"
        f" **{float(summary.get('total_memory_time_ms', 0.0)):.4f}** |"
        f" **{float(summary.get('total_comm_time_ms', 0.0)):.4f}** |"
        f" **{tot_step:.4f}** | **100.00%** |")
    lines.extend([
        "",
        "### Bottleneck Identification & Overall Bound",
    ])
    b_name = summary.get("primary_bottleneck_name")
    if b_name:
        lines.append(
            "*   **Primary Bottleneck:** The"
            f" **{b_name}** is the dominant contributor, responsible for"
            f" **{float(summary.get('primary_bottleneck_percentage', 0.0)):.2f}%**"
            " of the total forward pass latency.")
    overall_b = summary.get("overall_bound")
    if overall_b:
        lines.append(
            f"*   **Overall Bound:** The workload is **{overall_b}** across"
            " evaluated operational boundaries.")
    lines.extend([
        "",
        "---",
        "",
    ])
    return lines


def _render_phase3(data: dict[str, Any], total_model_layers: int) -> list[str]:
    """Renders Phase 3: Summary Generation section."""
    lines = ["## Phase 3: Summary Generation", ""]
    summary = data.get("summary", {})

    for mod in data.get("modules", []):
        m_id = mod.get("id", 0)
        m_name = mod.get("name", "")
        l_range = mod.get("layer_range", "")
        l_range_str = f" [{l_range}]" if l_range else ""
        lines.append(f"### {m_id}. {m_name}{l_range_str}")
        m = mod.get("metrics", {})
        step_ms = float(m.get("overall_step_time_ms", 0.0))

        if (step_ms == 0.0 and not mod.get("flop_terms")
                and not mod.get("mem_bytes_terms")):
            skill_ref = mod.get("skill_reference", {})
            err_msg = skill_ref.get("error_message")
            if err_msg:
                lines.append(f"*   **Status:** {err_msg}")
            else:
                lines.append(
                    "*   **Status:** No roofline skill or terms provided for this"
                    " block.")
        else:
            gb_list = m.get("group_breakdown", [])
            if len(gb_list) > 1:
                comp_parts = [
                    f"{g['group_name']}: {float(g['compute_time_ms']):.6f} ms"
                    for g in gb_list
                ]
                mem_parts = [
                    f"{g['group_name']}: {float(g['memory_time_ms']):.6f} ms"
                    for g in gb_list
                ]
                comp_str = (
                    f"{float(m.get('compute_time_ms', 0.0)):.6f} ms (" +
                    ", ".join(comp_parts) + ")")
                mem_str = (f"{float(m.get('memory_time_ms', 0.0)):.6f} ms (" +
                           ", ".join(mem_parts) + ")")
            else:
                comp_str = f"{float(m.get('compute_time_ms', 0.0)):.6f} ms"
                mem_str = f"{float(m.get('memory_time_ms', 0.0)):.6f} ms"

            b_str = f" ({m['bound']})" if m.get("bound") else ""
            lines.extend([
                f"*   **Compute Time:** {comp_str}",
                f"*   **Memory Access Time:** {mem_str}",
                ("*   **Communication Time:**"
                 f" {float(m.get('comm_time_ms', 0.0)):.6f} ms"),
                f"*   **Overall Step Time:** {step_ms:.6f} ms{b_str}",
            ])
        lines.append("")

    lines.extend([
        "---",
        "",
        "### Final Aggregated Results & Bottleneck Analysis",
        (f"*   **Total Forward Pass Step Time ({total_model_layers} Layers):**"
         f" **{float(summary.get('total_step_time_ms', 0.0)):.4f} ms**"),
        ("    *   **Total Compute Time:**"
         f" {float(summary.get('total_compute_time_ms', 0.0)):.4f} ms"),
        ("    *   **Total Memory Access Time:**"
         f" {float(summary.get('total_memory_time_ms', 0.0)):.4f} ms"),
        ("    *   **Total Communication Time:**"
         f" {float(summary.get('total_comm_time_ms', 0.0)):.4f} ms"),
    ])
    b_name = summary.get("primary_bottleneck_name")
    if b_name:
        lines.append(
            "*   **Primary Bottleneck:**"
            f" **{b_name}** accounts for"
            f" **{float(summary.get('primary_bottleneck_percentage', 0.0)):.2f}%**"
            " of the total forward pass latency.")
    overall_b = summary.get("overall_bound")
    if overall_b:
        lines.append(
            f"*   **Overall Bound:** The workload is **{overall_b}**.")
    hw_assumptions = data.get("hardware_assumptions")
    if isinstance(hw_assumptions, list) and hw_assumptions:
        lines.extend(["", "### Assumptions", ""])
        for item in hw_assumptions:
            if not isinstance(item, dict):
                continue
            sym = item.get("symbol") or item.get("name") or "Parameter"
            val = item.get("value")
            unit = item.get("unit", "")
            basis = (item.get("basis") or item.get("citation")
                     or item.get("source") or "")
            unit_str = f" {unit}" if unit else ""
            basis_str = f" ({basis})" if basis else ""
            lines.append(f"*   **{sym}:** {val}{unit_str}{basis_str}")
    lines.append("")
    return lines


_MEGAKERNEL_CLASS_LABELS = (
    ("weight", "Weights"),
    ("kv_cache", "KV cache / recurrent state"),
    ("gradient", "Weight gradients"),
    ("optimizer_state", "Optimizer state"),
    ("io", "Model I/O (embeddings, logits)"),
    ("activation_stash", "Activations saved for backward"),
    ("unknown", "Untagged (counted as unavoidable)"),
)


def _fmt_ms(val: Any) -> str:
    """Formats a millisecond value with 4 decimals, or 'N/A'."""
    try:
        return f"{float(val):.4f}"
    except (TypeError, ValueError):
        return "N/A"


def _render_megakernel_section(data: dict[str, Any]) -> list[str]:
    """Renders the MegaKernel Bounds section from `summary.megakernel`."""
    summary = data.get("summary") or {}
    mk = summary.get("megakernel") if isinstance(summary, dict) else None
    if not isinstance(mk, dict):
        return []
    naive = mk.get("naive") or {}
    unavoid = mk.get("unavoidable_memory") or {}
    per_kernel = mk.get("per_kernel_step_time_ms")

    def _speedup(variant: dict[str, Any]) -> str:
        sp = variant.get("speedup_vs_per_kernel")
        return f"{float(sp):.3f}x" if sp is not None else "N/A"

    lines = [
        "---",
        "",
        "## MegaKernel Roofline Bounds",
        "",
        ("A MegaKernel fuses the whole step into one kernel, so compute, HBM"
         " traffic, and collectives can overlap across the entire pass. The"
         " step is bounded by `max(total compute, total memory, total comm)`"
         " instead of the per-kernel `sum(max(compute, memory, comm))`."),
        "",
        ("| Bound | Step Time (ms) | Compute (ms) | Memory (ms) | Comm (ms) |"
         " Bound Type | Speedup vs Per-Kernel |"),
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        (f"| **Per-kernel roofline** | {_fmt_ms(per_kernel)} |"
         f" {_fmt_ms(summary.get('total_compute_time_ms'))} |"
         f" {_fmt_ms(summary.get('total_memory_time_ms'))} |"
         f" {_fmt_ms(summary.get('total_comm_time_ms'))} |"
         f" {summary.get('overall_bound', 'N/A')} | 1.000x |"),
        ("| **MegaKernel (naive memory)** |"
         f" {_fmt_ms(naive.get('step_time_ms'))} |"
         f" {_fmt_ms(naive.get('compute_time_ms'))} |"
         f" {_fmt_ms(naive.get('memory_time_ms'))} |"
         f" {_fmt_ms(naive.get('comm_time_ms'))} | {naive.get('bound', 'N/A')}"
         f" | {_speedup(naive)} |"),
        ("| **MegaKernel (unavoidable memory)** |"
         f" {_fmt_ms(unavoid.get('step_time_ms'))} |"
         f" {_fmt_ms(unavoid.get('compute_time_ms'))} |"
         f" {_fmt_ms(unavoid.get('memory_time_ms'))} |"
         f" {_fmt_ms(unavoid.get('comm_time_ms'))} |"
         f" {unavoid.get('bound', 'N/A')} | {_speedup(unavoid)} |"),
        "",
    ]
    if mk.get("uses_raw_busy_times"):
        lines.extend([
            ("> Compute and memory totals in the MegaKernel rows use raw"
             " (pre-overlap) busy times, so they can exceed the per-kernel"
             " totals."),
            "",
        ])

    by_class = unavoid.get("memory_bytes_by_class") or {}
    if isinstance(by_class, dict) and any(
            float(v or 0.0) > 0.0 for v in by_class.values()):
        lines.extend([
            "### Unavoidable HBM Traffic by Tensor Class (per device, per step)",
            "",
            "| Tensor Class | Bytes | GiB |",
            "| :--- | :--- | :--- |",
        ])
        for key, label in _MEGAKERNEL_CLASS_LABELS:
            val = float(by_class.get(key) or 0.0)
            if val > 0.0:
                lines.append(
                    f"| {label} | {val:.4e} | {val / float(1 << 30):.4f} |")
        avoided = float(unavoid.get("avoided_activation_bytes") or 0.0)
        lines.append(f"| *Avoided inter-op activations* | {avoided:.4e} |"
                     f" {avoided / float(1 << 30):.4f} |")
        lines.append("")
    coverage = unavoid.get("classification_coverage")
    cov_str = f"{float(coverage) * 100.0:.1f}%" if coverage is not None else "N/A"
    lines.extend([
        ("*   **Memory classification:** provenance"
         f" `{unavoid.get('provenance', 'N/A')}`, coverage {cov_str} of HBM"
         " bytes."),
    ])
    cap = mk.get("onchip_capacity_mib_per_device")
    ws = mk.get("max_activation_working_set_mib")
    if cap is not None or ws is not None:
        cap_str = f"{float(cap):.1f} MiB" if cap is not None else "N/A"
        ws_str = f"{float(ws):.1f} MiB" if ws is not None else "N/A"
        lines.append(
            f"*   **On-chip capacity per device:** {cap_str}; largest per-op"
            f" activation working set: {ws_str}.")
    assumptions = mk.get("assumptions") or []
    if assumptions:
        lines.extend(["", "**Assumptions:**", ""])
        lines.extend(f"*   {a}" for a in assumptions)
    warn_list = mk.get("warnings") or []
    if warn_list:
        lines.extend(["", "**Warnings:**", ""])
        lines.extend(f"*   {w}" for w in warn_list)
    lines.append("")
    return lines


def _render_what_if_section(data: dict[str, Any]) -> list[str]:
    """Renders precision what-if headroom table when present."""
    scenarios = data.get("what_if_scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        return []
    baseline = data.get("what_if_baseline")
    if isinstance(baseline, dict):
        summary = baseline.get("summary") or {}
        hbm = baseline.get("hbm_budget") or {}
    else:
        summary = data.get("summary") or {}
        hbm = data.get("hbm_budget") or {}
    has_m1 = any("model1_peak_output_tok_s" in s for s in scenarios
                 if isinstance(s, dict))
    has_m2 = any("model2_peak_output_tok_s" in s for s in scenarios
                 if isinstance(s, dict))
    lines = [
        "---",
        "",
        "## Precision What-If Scenarios",
        "",
    ]
    header_cols = [
        "Scenario",
        "Precision",
        "Step Time (ms)",
        "Speedup",
        "Weights (GiB)",
        "KV (GiB)",
        "Bound",
    ]
    align_cols = [
        ":---",
        ":---",
        "---:",
        "---:",
        "---:",
        "---:",
        ":---",
    ]
    if has_m1:
        header_cols.append("Model1 Peak (tok/s)")
        align_cols.append("---:")
    if has_m2:
        header_cols.append("Model2 Peak (tok/s)")
        align_cols.append("---:")
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("| " + " | ".join(align_cols) + " |")

    def _fmt_tps(val: Any) -> str:
        return "N/A" if val is None else f"{float(val):.1f}"

    base_step = float(summary.get("total_step_time_ms") or 0.0)
    base_w = float(hbm.get("weights_gib") or 0.0)
    base_kv = float(hbm.get("kv_cache_gib") or 0.0)
    base_bound = str(summary.get("overall_bound") or "N/A")
    base_models = (data.get("serving_schedule") or {}).get("models") or {}
    base_cells = [
        "**baseline**",
        "current",
        f"{base_step:.4f}",
        "1.000x",
        f"{base_w:.2f}",
        f"{base_kv:.2f}",
        base_bound,
    ]
    if has_m1:
        m1_val = (base_models.get("model1") or {}).get("peak_output_tok_s")
        base_cells.append(_fmt_tps(m1_val))
    if has_m2:
        m2_val = (base_models.get("model2") or {}).get("peak_output_tok_s")
        base_cells.append(_fmt_tps(m2_val))
    lines.append("| " + " | ".join(base_cells) + " |")

    for sc in scenarios:
        if not isinstance(sc, dict):
            continue
        name = str(sc.get("scenario", ""))
        label = str(sc.get("label", ""))
        step_ms = float(sc.get("step_time_ms") or 0.0)
        sp = float(sc.get("speedup_vs_baseline") or 1.0)
        w_gib = float(sc.get("weights_gib") or 0.0)
        kv_gib = float(sc.get("kv_cache_gib") or 0.0)
        bound = str(sc.get("overall_bound") or "N/A")
        row_cells = [
            f"`{name}`",
            label,
            f"{step_ms:.4f}",
            f"{sp:.3f}x",
            f"{w_gib:.2f}",
            f"{kv_gib:.2f}",
            bound,
        ]
        if has_m1:
            row_cells.append(_fmt_tps(sc.get("model1_peak_output_tok_s")))
        if has_m2:
            row_cells.append(_fmt_tps(sc.get("model2_peak_output_tok_s")))
        lines.append("| " + " | ".join(row_cells) + " |")
    lines.append("")
    return lines


_AUTO_SWEEP_LABEL_RE = re.compile(
    r"^fsdp=\d+,tp=\d+(?:,(?:pp|ep|cp|dp)=\d+)*/[^/]+(?:/mbs=\d+)?(?:/ga=\d+)?(?:#\d+)?$"
)


def _format_sweep_mesh(par: dict[str, Any]) -> str:
    """Formats a parallelism dict into a compact mesh descriptor."""
    parts = [
        f"dp={int(par.get('dp', 1))}",
        f"fsdp={int(par.get('fsdp', 1))}",
        f"tp={int(par.get('tp', 1))}",
    ]
    if int(par.get("pp", 1)) > 1:
        parts.append(f"pp={int(par['pp'])}")
    if int(par.get("ep", 1)) > 1:
        parts.append(f"ep={int(par['ep'])}")
    if int(par.get("cp", 1)) > 1:
        parts.append(f"cp={int(par['cp'])}")
    return ", ".join(parts)


def _render_parallelism_sweep_section(data: dict[str, Any]) -> list[str]:
    """Renders deterministic multi-parallelism sweep table when present."""
    sweep = data.get("parallelism_sweep")
    if not isinstance(sweep, dict):
        return []

    ranked = sweep.get("ranked_candidates") or []
    rejected = sweep.get("rejected_infeasible") or []
    best = sweep.get("best")
    hbm_margin = float(sweep.get("hbm_margin") or 0.90)
    hbm_budget = float(sweep.get("hbm_budget_gib") or 0.0)
    num_eval = int(sweep.get("num_evaluated") or 0)
    num_feas = int(sweep.get("num_feasible") or 0)
    num_infeas = int(sweep.get("num_infeasible") or 0)

    def _esc_cell(text: str) -> str:
        return " ".join(text.splitlines()).replace("|",
                                                   "\\|").replace("`", "'")

    truncated_from = sweep.get("truncated_from")
    trunc_note = (f" (capped from `{int(truncated_from)}` auto-enumerated)"
                  if truncated_from else "")
    margin_pct_str = f"{hbm_margin * 100.0:.2f}".rstrip("0").rstrip(".")
    lines: list[str] = [
        "## Parallelism Scheme Sweep",
        "",
        ("Modeled analytical sweep across candidate parallelism and"
         " rematerialization schemes (all numbers are modeled estimates,"
         " ranked by lowest step time with HBM headroom tie-breaking):"),
        "",
        (f"- **HBM Budget**: `{hbm_budget:.2f} GiB`"
         f" ({margin_pct_str}% usable capacity)"),
        (f"- **Candidates**: `{num_eval}` evaluated (`{num_feas}` feasible,"
         f" `{num_infeas}` infeasible){trunc_note}"),
    ]
    if isinstance(best, dict):
        best_sp = best.get("speedup_vs_baseline")
        sp_str = f", `{float(best_sp):.3f}x` vs baseline" if best_sp is not None else ""
        lines.append(
            f"- **Best HBM-Feasible**: `{_esc_cell(str(best.get('label', '')))}` —"
            f" `{float(best.get('step_time_ms') or 0.0):.3f} ms`"
            f" (`{float(best.get('tokens_per_s_per_chip') or 0.0):.1f}`"
            f" modeled tok/s/chip, `{float(best.get('hbm_total_gib') or 0.0):.2f} GiB`"
            f" HBM{sp_str})")
    elif num_eval == 0:
        lines.append(
            "- **Best HBM-Feasible**: `None` (no valid candidates were"
            " evaluated)")
    else:
        lines.append(
            "- **Best HBM-Feasible**: `None` (all evaluated candidates exceeded"
            " the HBM budget or failed validation)")

    lines.extend([
        "",
        ("| Mesh | Remat | Step Time (ms) | Modeled tok/s/chip |"
         " HBM (GiB) / Headroom | Bound By | Speedup vs Baseline | Feasible |"
         ),
        "| :--- | :--- | ---: | ---: | ---: | :--- | ---: | :--- |",
    ])

    def _row_line(entry: dict[str, Any], is_best: bool = False) -> str:
        par = entry.get("parallelism") or {}
        mesh_str = _format_sweep_mesh(par)
        extra_tags: list[str] = []
        if entry.get("microbatch_size") is not None:
            extra_tags.append(f"mbs={int(entry['microbatch_size'])}")
        ga = entry.get("gradient_accumulation_steps")
        if ga is not None and int(ga) > 1:
            extra_tags.append(f"ga={int(ga)}")
        if extra_tags:
            mesh_str = f"{mesh_str}, {', '.join(extra_tags)}"
        label = _esc_cell(str(entry.get("label") or "").strip())
        if (label and not _AUTO_SWEEP_LABEL_RE.fullmatch(label)
                and label != mesh_str):
            mesh_cell = (f"**`{label}`** (`{mesh_str}`)"
                         if is_best else f"`{label}` (`{mesh_str}`)")
        else:
            mesh_cell = f"**`{mesh_str}`**" if is_best else f"`{mesh_str}`"
        remat = _esc_cell(str(entry.get("remat_mode") or "default"))
        step_ms = float(entry.get("step_time_ms") or 0.0)
        tps = float(entry.get("tokens_per_s_per_chip") or 0.0)
        hbm_tot = float(entry.get("hbm_total_gib") or 0.0)
        hbm_head = float(entry.get("hbm_headroom_gib") or 0.0)
        bound = _esc_cell(str(entry.get("bound_by") or "N/A"))
        sp = entry.get("speedup_vs_baseline")
        sp_cell = f"{float(sp):.3f}x" if sp is not None else "N/A"
        cand_budget = entry.get("hbm_budget_gib")
        budget_note = (f" (budget {float(cand_budget):.2f})" if
                       (cand_budget is not None
                        and abs(float(cand_budget) - hbm_budget) > 1e-3) else
                       "")
        if entry.get("feasible"):
            hbm_cell = f"{hbm_tot:.2f} / +{hbm_head:.2f}{budget_note}"
            feas_cell = "**Yes (best)**" if is_best else "Yes"
        else:
            reason = _esc_cell(str(entry.get("rejection_reason") or "HBM_OOM"))
            deficit = entry.get("hbm_deficit_gib")
            if deficit is not None:
                def_val = float(deficit)
                def_str = (f"{def_val:.4f}"
                           if 0.0 < def_val < 0.01 else f"{def_val:.2f}")
                hbm_cell = f"{hbm_tot:.2f} / -{def_str}{budget_note}"
                feas_cell = f"No ({reason}, +{def_str} GiB)"
            else:
                hbm_cell = f"{hbm_tot:.2f} / N/A"
                feas_cell = f"No ({reason})"
        return (f"| {mesh_cell} | `{remat}` | {step_ms:.3f} | {tps:.1f} |"
                f" {hbm_cell} | {bound} | {sp_cell} | {feas_cell} |")

    for idx, entry in enumerate(ranked):
        if isinstance(entry, dict):
            lines.append(_row_line(entry, is_best=(idx == 0)))
    max_md_rejected = 20
    rejected_dicts = [e for e in rejected if isinstance(e, dict)]
    for entry in rejected_dicts[:max_md_rejected]:
        lines.append(_row_line(entry, is_best=False))
    if len(rejected_dicts) > max_md_rejected:
        omitted = len(rejected_dicts) - max_md_rejected
        lines.append("")
        lines.append(
            f"_({omitted} additional infeasible candidate(s) omitted from"
            f" Markdown; see `roofline_data.json` for the complete list.)_")

    lines.append("")
    return lines


def render_markdown(data: dict[str, Any]) -> str:
    """Renders evaluated Roofline JSON dataset into a full Markdown report.

    Args:
    data: Complete evaluated Roofline JSON analysis dataset.

    Returns:
    Formatted string containing the complete multi-phase markdown document.
    """
    lines: list[str] = []
    meta = data.get("metadata", {})
    model_name = meta.get("model_name", "")
    phase = meta.get("execution_phase", "")
    num_mods = len(data.get("modules", []))

    title_parts = [p for p in (model_name, phase) if p]
    title_str = " ".join(title_parts) if title_parts else "AI Model"

    lines.extend([f"# {title_str} Roofline Analysis", ""])
    lines.extend(_render_phase0(meta, num_mods))

    lines.extend(["## Phase 1: Sequential Block Rooflining", ""])
    param_map = parse_parameter_context(data.get("parameters", {}))

    for mod in data.get("modules", []):
        l_range = mod.get("layer_range")
        l_range_str = f" [{l_range}]" if l_range else ""
        header_str = f"### {mod.get('id', 0)}. {mod.get('name', '')}{l_range_str}"
        sec_ab, has_math = _render_module_section_ab(mod, header_str)
        lines.extend(sec_ab)
        if has_math:
            lines.extend(_render_module_math(mod, param_map))

    lines.extend(_render_phase2(data))
    total_model_layers = max(
        [mod.get("num_layers") or 1 for mod in data.get("modules", [])] or [1])
    lines.extend(_render_phase3(data, total_model_layers))
    lines.extend(_render_megakernel_section(data))
    lines.extend(_render_what_if_section(data))
    lines.extend(_render_parallelism_sweep_section(data))

    return "\n".join(lines)


render_markdown_report = render_markdown
format_report = render_markdown

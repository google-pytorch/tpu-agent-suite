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
"""Deterministic benchmark speedup calculator and candidate debugger for TPU serving.

Speedup is strictly defined as throughput TPS (Tokens Per Second, output tok/s).
Evaluates matched-concurrency and peak-to-peak speedups across baseline and
optimized runs, while printing a complete debug trace of all candidate values
used and considered across concurrency sweeps and regimes.
"""

import fnmatch
import json
import math
import os
import pathlib
import re
import shutil
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from rewardkit import criterion

Path = pathlib.Path

BENCHMARK_MANIFEST_FILENAME = "benchmark_results.json"
_CONTAINER_ARTIFACTS_DIR = Path("/logs/artifacts")
_CONTAINER_SUITE_RUNS_DIR = Path("/root/.tpu-agent-suite/runs")
PRIMARY_REGIME = "1k/1k"
VALID_REGIMES = {"1k/1k", "8k/1k", "1k/8k", "32k/2k", "33k/2.5k"}


def _load_speedup_params() -> dict[str, Any]:
    """Reads optional `speedup` parameters from `${TESTS_DIR}/verifier_params.json`."""
    tests_dir = Path(os.environ.get("TESTS_DIR") or "/tests")
    params_path = tests_dir / "verifier_params.json"
    try:
        data = json.loads(params_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    speedup = data.get(Path(__file__).parent.name)
    if not isinstance(speedup, dict):
        speedup = data.get("speedup")
    return speedup if isinstance(speedup, dict) else {}


def _parse_strict_bool(value: Any, default: bool = False) -> bool:
    """Returns `value` only when it is a real JSON boolean, else `default`."""
    return value if isinstance(value, bool) else default


def _parse_positive_int_chips(value: Any) -> int | None:
    """Parses `num_chips` as a whole integer >= 1 (rejecting bools and fractions)."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 1 else None
    if isinstance(value, float):
        return int(value) if (math.isfinite(value) and value >= 1.0
                              and value.is_integer()) else None
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            parsed = float(raw)
        except ValueError:
            return None
        return int(parsed) if (math.isfinite(parsed) and parsed >= 1.0
                               and parsed.is_integer()) else None
    return None


_DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {"tests", "agent", "verifier", "skills", "venv", "__pycache__"})
_BENCHMARK_SKIP_DIRS: frozenset[str] = frozenset(
    {"profile", "xprof", "tpu-diagnostics", "discarded"})
_WORKSPACE_FALLBACK_MAX_DEPTH = 4

# Explicit token-length / regime-tag patterns are checked before generic
# workload labels (`prefill`, `decode`, `balanced`) so long-context filenames
# like `bench_prefill_32k2k_c16.json` do not misclassify as `8k/1k`.
# Leading `(?<!\d)` and trailing `(?!\d)` guards prevent partial digit matches
# such as `128k/1k`, `bench_132k2k_c64.json`, or `isl8192_osl10240`.
_EXPLICIT_REGIME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "33k/2.5k",
        re.compile(
            r"isl33200_osl2500(?!\d)|(?<!\d)33k[/_-]?2[._p]5k"
            r"|(?<!\d)33k[/_-]?2500(?!\d)|(?<!\d)33200[/:_x-]2500(?!\d)",
            re.IGNORECASE,
        ),
    ),
    (
        "32k/2k",
        re.compile(
            r"isl32768_osl2048(?!\d)|(?<!\d)32k[/_-]?2k"
            r"|(?<!\d)32768[/:_x-]2048(?!\d)",
            re.IGNORECASE,
        ),
    ),
    (
        "8k/1k",
        re.compile(
            r"isl8192_osl1024(?!\d)|(?<!\d)8k[/_-]?1k"
            r"|(?<!\d)8192[/:_x-]1024(?!\d)",
            re.IGNORECASE,
        ),
    ),
    (
        "1k/8k",
        re.compile(
            r"isl1024_osl8192(?!\d)|(?<!\d)1k[/_-]?8k"
            r"|(?<!\d)1024[/:_x-]8192(?!\d)",
            re.IGNORECASE,
        ),
    ),
    (
        "1k/1k",
        re.compile(
            r"isl1024_osl1024(?!\d)|(?<!\d)1k[/_-]?1k"
            r"|(?<!\d)1024[/:_x-]1024(?!\d)",
            re.IGNORECASE,
        ),
    ),
)

_FALLBACK_REGIME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("8k/1k", re.compile(r"prefill", re.IGNORECASE)),
    ("1k/8k", re.compile(r"decode", re.IGNORECASE)),
    ("1k/1k", re.compile(r"balanced", re.IGNORECASE)),
)

_VALID_TABLE_CONCURRENCIES = {
    1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048
}

OUTPUT_TPS_KEYS: tuple[str, ...] = (
    "output_tps",
    "output_tps_mean",
    "output_tokens_per_s",
    "output_tok_s",
    "output_tok_s_mean",
    "output_throughput_tok_s",
    "throughput_tok_per_s",
    "throughput_tokens_per_s",
    "output_throughput_tok_per_sec",
    "throughput_tok_s",
    "output_throughput",
    "throughput",
    "tps",
    "throughput_tps",
    "tput",
)

TOTAL_TPS_KEYS: tuple[str, ...] = (
    "total_tps",
    "total_tokens_per_s",
    "total_throughput_tok_per_sec",
    "total_token_throughput",
    "total_throughput",
)

COMPLETED_REQUESTS_KEYS: tuple[str, ...] = (
    "num_successful",
    "completed_requests",
    "completed",
    "completed_prompts",
    "successful_requests",
    "successful",
    "num_prompts_completed",
)

FAILED_REQUESTS_KEYS: tuple[str, ...] = (
    "failed",
    "failed_requests",
    "failed_prompts",
    "num_failed",
    "failed_total",
    "errors",
)

TOTAL_REQUESTS_KEYS: tuple[str, ...] = (
    "num_prompts",
    "total_requests",
    "requests",
    "count",
    "num_requests",
    "total_prompts",
)

# TODO: Remove temporary legacy stage-object keys once pre-prompt-fix trials are regraded.
_STAGE_ENTRY_LIST_KEYS: tuple[str, ...] = (
    "points",
    "benchmarks",
    "sweep",
    "runs",
    "results",
)

# Stage objects only inherit explicit raw/summary path keys (not generic 'path'/'file').
_STAGE_RAW_PATH_KEYS: tuple[str, ...] = (
    "raw_output_path",
    "raw_path",
    "raw_output",
    "summary_path",
)

_MANIFEST_RAW_PATH_KEYS: tuple[str, ...] = (
    *_STAGE_RAW_PATH_KEYS,
    "file",
    "output_file",
    "path",
    "source_file",
)


def safe_div(
    num: float | None,
    den: float | None,
    decimals: int = 4,
) -> float | None:
    """Safely computes num / den rounded to specified decimals, or None."""
    if num is None or den is None or den == 0.0:
        return None
    return round(float(num) / float(den), decimals)


def _first(
    dicts: Iterable[dict[str, Any]],
    keys: Iterable[str],
    default: Any = None,
    *,
    skip_lists: bool = False,
) -> Any:
    """Returns the first non-None value across dicts and keys (optionally skipping lists)."""
    for d in dicts:
        for k in keys:
            val = d.get(k)
            if val is not None and not (skip_lists and isinstance(val, list)):
                return val
    return default


def _to_float(val: Any, default: float | None = None) -> float | None:
    if isinstance(val, dict) and "mean" in val:
        val = val["mean"]
    try:
        if val is None or isinstance(val, bool):
            return default
        out = float(str(val).split()[0])
        return out if math.isfinite(out) else default
    except (ValueError, TypeError, IndexError):
        return default


def _to_int(val: Any, default: int | None = None) -> int | None:
    if isinstance(val, list):
        return len(val)
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, str):
        m = re.search(r"\b(\d+)\b", val)
        return int(m.group(1)) if m else default
    try:
        fv = float(val)
        return int(round(fv)) if math.isfinite(fv) else default
    except (ValueError, TypeError, OverflowError):
        return default


def _is_nonneg_finite_nums(vals: list[Any]) -> bool:
    """True when `vals` is a non-empty list of finite non-negative numbers (excluding bool)."""
    return bool(vals) and all(
        isinstance(x, (int, float)) and not isinstance(x, bool)
        and math.isfinite(x) and x >= 0 for x in vals)


def _completed_replicate_list(val: Any) -> list[Any] | None:
    """Returns replicate completed entries from a list or stat dict with `values`."""
    if isinstance(val, list):
        return val
    if isinstance(val, dict) and isinstance(val.get("values"), list):
        return val["values"]
    return None


def _parse_completed_count(val: Any) -> int | None:
    """Extracts a completed-request count from scalars, lists, or stat dicts."""
    if val is None:
        return None
    if isinstance(val, dict):
        if isinstance(val.get("values"), list):
            return _parse_completed_count(val["values"])
        if "mean" in val:
            fv = _to_float(val["mean"])
            return int(round(fv)) if fv is not None else 0
        return 0
    if isinstance(val, list):
        if _is_nonneg_finite_nums(val):
            return int(round(sum(val)))
        return len(val)
    fv = _to_float(val)
    if fv is not None:
        return int(round(fv))
    return _to_int(val, 0) or 0


def _has_nonpositive_completed(vals: list[Any]) -> bool:
    """Returns True if any replicate completed entry is missing, unparseable, non-finite, or <= 0."""
    return any((cv := _to_float(x)) is None or cv <= 0.0 for x in vals)


def _completed_shortfall(
    completed_raw: Any,
    completed: int,
    num_prompts: int,
) -> int:
    """Returns dropped-request shortfall against `num_prompts` (per replicate for list inputs)."""
    if num_prompts <= 0 or completed_raw is None:
        return 0
    rep_vals = _completed_replicate_list(completed_raw)
    if rep_vals is not None:
        if not rep_vals:
            return num_prompts
        shortfall = 0
        for x in rep_vals:
            cv = _to_float(x)
            if cv is None or cv <= 0.0:
                shortfall += num_prompts
            elif cv < num_prompts:
                shortfall += int(math.ceil(num_prompts - cv))
        return shortfall
    cv = _to_float(completed_raw)
    if cv is not None:
        if cv <= 0.0:
            return num_prompts
        if cv < num_prompts:
            return int(math.ceil(num_prompts - cv))
        return 0
    if completed <= 0:
        return num_prompts
    if completed < num_prompts:
        return num_prompts - completed
    return 0


def _parse_failed_count(val: Any) -> int:
    """Conservatively extracts a failed-request count from scalars, lists, or stat/error dicts."""
    if val is None:
        return 0
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, float) and not math.isfinite(val):
        return 1
    if isinstance(val, dict):
        if not val:
            return 0
        if isinstance(val.get("values"), list) or any(
                k in val for k in ("max", "total", "sum", "mean")):
            if isinstance(val.get("values"), list):
                if val_count := _parse_failed_count(val["values"]):
                    return val_count
            for key in ("max", "total", "sum", "mean"):
                if key in val and (count := _parse_failed_count(val[key])):
                    return count
            return 0
        return sum(_parse_failed_count(v) for v in val.values())
    if isinstance(val, list):
        if not val:
            return 0
        if _is_nonneg_finite_nums(val):
            total = sum(val)
            return max(1, int(math.ceil(total))) if total > 0 else 0
        return len(val)
    fv = _to_float(val)
    if fv is not None:
        if fv < 0.0:
            return 1
        return max(1, int(math.ceil(fv))) if fv > 0.0 else 0
    iv = _to_int(val)
    if iv is not None and iv > 0:
        return iv
    if isinstance(val, str):
        return (0 if val.strip().lower() in ("", "none", "null", "false",
                                             "n/a", "na") else 1)
    return 0


def infer_regime_from_filename(text: str) -> str | None:
    """Detects canonical regime name from a filename, heading, or raw string."""
    raw = str(text)
    for canonical, pattern in _EXPLICIT_REGIME_PATTERNS:
        if pattern.search(raw):
            return canonical
    for canonical, pattern in _FALLBACK_REGIME_PATTERNS:
        if pattern.search(raw):
            return canonical
    return None


def normalize_regime_name(name: str) -> str:
    """Normalizes variations like '1k1k', '32k_2k', '33200:2500', 'balanced'."""
    return (infer_regime_from_filename(name)
            or str(name).lower().replace("-", "/").replace("_", "/").strip())


def infer_regime_from_isl_osl(isl: Any, osl: Any) -> str | None:
    """Maps exact (isl, osl) token counts to canonical regime names."""
    return {
        (1024, 1024): "1k/1k",
        (8192, 1024): "8k/1k",
        (1024, 8192): "1k/8k",
        (32768, 2048): "32k/2k",
        (33200, 2500): "33k/2.5k",
    }.get((_to_int(isl), _to_int(osl)))


def infer_concurrency_from_filename(filename: str) -> int | None:
    """Infers request concurrency from a filename (e.g. 'bench_1k1k_c16.json') if present."""
    m = re.search(
        r"(?:^|[_\-\b])(?:c|conc|concurrency)[_\-]?(\d+)(?:$|[_\-\.])",
        filename.lower(),
    )
    return int(m.group(1)) if m else None


def _extract_json_sources(raw: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    """Unpacks nested summary, mean metrics, and first replicate into a priority search tuple."""
    summary = raw.get("summary") if isinstance(raw.get("summary"),
                                               dict) else raw
    replicates = raw.get("replicates")
    rep0 = (replicates[0] if isinstance(replicates, list) and replicates
            and isinstance(replicates[0], dict) else {})
    metrics_flat: dict[str, Any] = {}
    if isinstance(raw.get("metrics"), dict):
        for mk, mv in raw["metrics"].items():
            if isinstance(mv, dict) and "mean" in mv:
                metrics_flat[mk] = mv["mean"]
            elif isinstance(mv, (int, float)):
                metrics_flat[mk] = mv
    return (summary, metrics_flat, rep0, raw)


def _num_prompts(sources: tuple[dict[str, Any], ...]) -> int:
    """The requests one run was to complete, 0 when the record does not say.

    A cell may state the total over its replicates instead. That is no target
    for one of them, and nothing was dropped when every replicate states no
    failure and completed an equal share of it. A count from a replicate is
    its own target, never a total.
    """
    total = _to_int(_first(sources, TOTAL_REQUESTS_KEYS), 0) or 0
    summary, *_, cell = sources
    if total != _to_int(_first((summary, cell), TOTAL_REQUESTS_KEYS), 0):
        return total
    replicates = cell.get("replicates")
    reps = ([r for r in replicates
             if isinstance(r, dict)] if isinstance(replicates, list) else [])
    for rep in reps:
        failed = _first((rep, ), FAILED_REQUESTS_KEYS)
        done = _parse_completed_count(_first((rep, ), COMPLETED_REQUESTS_KEYS))
        own = _to_int(_first((rep, ), TOTAL_REQUESTS_KEYS), done)
        if (failed is None or _parse_failed_count(failed) or not done
                or own != done or done * len(reps) != total):
            return total
    return 0 if len(reps) > 1 else total


def _infer_regime_from_sources(
    sources: tuple[dict[str, Any], ...],
    completed: int = 0,
) -> str | None:
    """Infers canonical regime from explicit keys, ISL/OSL lengths, or token totals."""
    raw_reg = _first(sources, ("regime", ))
    if raw_reg:
        norm = normalize_regime_name(str(raw_reg))
        if norm in VALID_REGIMES:
            return norm

    isl = _first(sources, ("isl", "random_input_len", "input_len"))
    osl = _first(sources, ("osl", "random_output_len", "output_len"))
    if (by_len := infer_regime_from_isl_osl(isl, osl)) is not None:
        return by_len

    if completed > 0:
        tot_in = _first(sources, ("total_input", "total_input_tokens"))
        tot_out = _first(sources, ("total_output", "total_output_tokens"))
        if tot_in is not None and tot_out is not None:
            return infer_regime_from_isl_osl(
                float(tot_in) / completed,
                float(tot_out) / completed,
            )

    return None


@dataclass
class BenchmarkRunMetrics:
    """Telemetry metrics extracted from a single benchmark run."""

    regime: str
    concurrency: int
    output_tps: float
    duration_s: float = 0.0
    completed: int = 0
    failed: int = 0
    total_tps: float | None = None
    req_per_s: float | None = None
    ttft_p50: float | None = None
    itl_p50: float | None = None
    e2e_p50: float | None = None
    source: str = ""
    is_queued: bool = False
    notes: str = ""
    num_chips: int | None = None

    def __post_init__(self) -> None:
        self.regime = normalize_regime_name(self.regime)
        self.concurrency = int(self.concurrency)
        self.output_tps = float(self.output_tps)
        self.duration_s = float(self.duration_s)
        self.completed = int(self.completed)
        self.failed = int(self.failed)
        for attr in ("total_tps", "req_per_s", "ttft_p50", "itl_p50",
                     "e2e_p50"):
            val = getattr(self, attr)
            setattr(self, attr, float(val) if val is not None else None)
        self.source = str(self.source)
        self.is_queued = bool(self.is_queued)
        self.notes = str(self.notes)
        self.num_chips = int(
            self.num_chips) if self.num_chips is not None else None

    @classmethod
    def from_dict(
        cls,
        raw: dict[str, Any],
        default_regime: str = PRIMARY_REGIME,
        source: str = "",
    ) -> "BenchmarkRunMetrics":
        """Parses a benchmark result dictionary from vllm bench serve, summary, or raw JSON."""
        sources = _extract_json_sources(raw)

        completed_raw = _first(sources, COMPLETED_REQUESTS_KEYS)
        completed = _parse_completed_count(completed_raw) or 0
        failed = _parse_failed_count(_first(sources, FAILED_REQUESTS_KEYS))
        num_prompts = _num_prompts(sources)
        if failed == 0:
            failed = _completed_shortfall(completed_raw, completed,
                                          num_prompts)

        regime = (_infer_regime_from_sources(sources, completed)
                  or _first(sources, ("regime", ), default_regime))
        concurrency = (_to_int(
            _first(
                sources,
                ("concurrency", "max_concurrency", "num_concurrent_requests",
                 "c"),
            ),
            1,
        ) or 1)
        duration_s = (_to_float(
            _first(sources, ("total_wall_time_s", "duration_s", "duration")),
            0.0,
        ) or 0.0)

        output_tps = (_to_float(
            _first(sources, OUTPUT_TPS_KEYS, skip_lists=True),
            0.0,
        ) or 0.0)
        total_tps = _to_float(_first(sources, TOTAL_TPS_KEYS))
        req_per_s = _to_float(
            _first(sources, ("request_throughput", "requests_per_s")))
        ttft_p50 = _to_float(
            _first(
                sources,
                ("ttft_ms_median", "median_ttft_ms", "p50_ttft_ms", "ttft_ms",
                 "ttft_p50_ms", "ttft_mean_ms"),
            ))
        itl_p50 = _to_float(
            _first(
                sources,
                ("itl_ms_median", "median_itl_ms", "p50_itl_ms", "itl_ms",
                 "itl_p50_ms", "itl_mean_ms"),
            ))
        e2e_p50 = _to_float(
            _first(sources, ("p50_e2el_ms", "median_e2el_ms", "e2el_p50_ms")))

        notes = str(_first(sources, ("notes", ), ""))
        is_queued = bool(
            _first(sources, ("is_queued", ), False)
            or any(k in notes.lower() for k in ("queue", "artifact"))
            or "queue" in str(raw.get("concurrency_label", "")).lower())
        return cls(
            regime=regime,
            concurrency=concurrency,
            output_tps=output_tps,
            duration_s=duration_s,
            completed=completed,
            failed=failed,
            total_tps=total_tps,
            req_per_s=req_per_s,
            ttft_p50=ttft_p50,
            itl_p50=itl_p50,
            e2e_p50=e2e_p50,
            source=source,
            is_queued=is_queued,
            notes=notes,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "concurrency": self.concurrency,
            "output_tps": self.output_tps,
            "duration_s": self.duration_s,
            "completed": self.completed,
            "failed": self.failed,
            "ttft_p50_ms": self.ttft_p50,
            "itl_p50_ms": self.itl_p50,
            "source": self.source,
            "is_queued": self.is_queued,
            "notes": self.notes,
        }


@dataclass
class RawBenchmarkParseResult:
    """Result of parsing and validating a raw benchmark output file."""

    metrics: BenchmarkRunMetrics | None = None
    detected_regime: str | None = None
    detected_concurrency: int | None = None
    error: str | None = None


@dataclass
class RunDiscoveryResult:
    """Result of loading verified runs from a manifest or legacy pattern discovery."""

    baseline_runs: list[BenchmarkRunMetrics] = field(default_factory=list)
    optimized_runs: list[BenchmarkRunMetrics] = field(default_factory=list)
    summary: str = ""
    inferred: bool = False
    verification_errors: list[str] = field(default_factory=list)
    claimed_optimized: int = 0
    manifest_path: Path | None = None


def parse_markdown_tables(
    content: str,
    filename: str,
) -> list[BenchmarkRunMetrics]:
    """Parses benchmark sweep tables from markdown reports with header-aware column mapping."""
    runs: list[BenchmarkRunMetrics] = []
    current_regime = PRIMARY_REGIME
    header_map: dict[str, int] = {}
    seen_table_row = False
    non_benchmark_table = False

    for line in content.splitlines():
        line_clean = line.strip()
        if line_clean.startswith("#"):
            current_regime = infer_regime_from_filename(
                line_clean) or current_regime

        if not (line_clean.startswith("|") and line_clean.endswith("|")):
            header_map, seen_table_row, non_benchmark_table = {}, False, False
            continue

        cells = [c.strip() for c in line_clean.split("|")[1:-1]]
        if not cells or all(set(c) <= set("-: ")
                            for c in cells) or non_benchmark_table:
            continue

        lower_cells = [c.lower() for c in cells]
        if any(k in c for c in lower_cells
               for k in ("throughput", "tok/s", "tps")) and any(
                   "concurrency" in c or c == "conc" for c in lower_cells):
            seen_table_row, header_map = True, {}
            for idx, c in enumerate(lower_cells):
                is_tps = any(k in c for k in ("throughput", "tok/s", "tps"))
                if "concurrency" in c or c == "conc":
                    header_map["concurrency"] = idx
                elif is_tps and ("baseline" in c or "base" in c):
                    header_map["baseline_throughput"] = idx
                elif is_tps and ("optimized" in c or "opt" in c):
                    header_map["optimized_throughput"] = idx
                elif is_tps and not any(x in c for x in (
                        "chip",
                        "header",
                        "spread",
                        "gain",
                        "total",
                        "user",
                        "run-1",
                        "run1",
                )):
                    if "throughput" not in header_map or "throughput" in c:
                        header_map["throughput"] = idx
                elif "ttft" in c:
                    header_map["ttft"] = idx
                elif "itl" in c:
                    header_map["itl"] = idx
                elif any(k in c for k in ("combination", "isl/osl", "regime")):
                    header_map["regime"] = idx
                elif c in ("config", "stage", "variant"):
                    header_map["config"] = idx
                elif "failed" in c and "ok" not in c:
                    header_map["failed"] = idx
                elif "completed" in c:
                    header_map["completed"] = idx
            continue

        clean_cells = [
            re.sub(r"\*\*([^*]+)\*\*", r"\1", c).replace(",", "").strip()
            for c in cells
        ]
        if not seen_table_row:
            seen_table_row = True
            if not any(
                    cell.isdigit() and int(cell) in _VALID_TABLE_CONCURRENCIES
                    for cell in clean_cells):
                non_benchmark_table = True
                continue

        if "regime" in header_map and clean_cells[header_map["regime"]]:
            current_regime = (infer_regime_from_filename(
                clean_cells[header_map["regime"]]) or current_regime)

        if "concurrency" in header_map:
            c = _to_int(clean_cells[header_map["concurrency"]])
            if c is None:
                continue
            if ("baseline_throughput" in header_map
                    and "optimized_throughput" in header_map):
                for col_key, label in (
                    ("baseline_throughput", "Baseline"),
                    ("optimized_throughput", "Optimized"),
                ):
                    tps = _to_float(clean_cells[header_map[col_key]])
                    if tps is not None:
                        runs.append(
                            BenchmarkRunMetrics(
                                regime=current_regime,
                                concurrency=c,
                                output_tps=tps,
                                source=f"{filename}:{label.lower()}",
                                notes=f"Markdown Table Row ({label} Column)",
                            ))
                continue
            if "throughput" in header_map:
                tps = _to_float(clean_cells[header_map["throughput"]])
                if tps is not None:
                    ttft = (_to_float(clean_cells[header_map["ttft"]])
                            if "ttft" in header_map else None)
                    itl = (_to_float(clean_cells[header_map["itl"]])
                           if "itl" in header_map else None)
                    failed = (_to_int(clean_cells[header_map["failed"]], 0)
                              or 0 if "failed" in header_map else 0)
                    if (not failed and "completed" in header_map
                            and "/" in clean_cells[header_map["completed"]]):
                        comp_parts = clean_cells[
                            header_map["completed"]].split("/")
                        failed = max(
                            0,
                            (_to_int(comp_parts[1], 0) or 0) -
                            (_to_int(comp_parts[0], 0) or 0),
                        )
                    row_src = filename
                    if "config" in header_map:
                        cfg = clean_cells[header_map["config"]].lower()
                        if any(k in cfg
                               for k in ("baseline", "stock", "unmodified")):
                            row_src = f"{filename}:baseline"
                        elif any(k in cfg for k in ("optimized", "tuned",
                                                    "final", "patch")):
                            row_src = f"{filename}:optimized"
                    runs.append(
                        BenchmarkRunMetrics(
                            regime=current_regime,
                            concurrency=c,
                            output_tps=tps,
                            failed=failed,
                            ttft_p50=ttft,
                            itl_p50=itl,
                            source=row_src,
                            notes="Markdown Table Row",
                        ))
                continue

        # Fallback for genuine headerless tables
        for idx, cell in enumerate(clean_cells):
            if cell.isdigit() and int(cell) in (_VALID_TABLE_CONCURRENCIES -
                                                {2048}):
                floats = [
                    v for s in clean_cells[idx + 1:]
                    if (v := _to_float(s)) is not None
                ]
                if floats:
                    runs.append(
                        BenchmarkRunMetrics(
                            regime=current_regime,
                            concurrency=int(cell),
                            output_tps=max(floats),
                            source=filename,
                            notes="Markdown Table Row (heuristic)",
                        ))
                break
    return runs


def _walk_paths(
    root: Path,
    *,
    skip_dirs: set[str] | frozenset[str] = _DEFAULT_SKIP_DIRS,
    max_depth: int | None = None,
    walked_dirs: set[Path] | None = None,
) -> list[Path]:
    """Walks root top-down, skipping hidden, excluded, or already-walked directories."""
    if not root.is_dir():
        return []
    if walked_dirs is None:
        walked_dirs = set()

    root_resolved = root.resolve()
    if root_resolved in walked_dirs:
        return []
    walked_dirs.add(root_resolved)

    paths: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(
            root,
            topdown=True,
            onerror=lambda _err: None,
            followlinks=False,
    ):
        base = Path(dirpath)
        if max_depth is not None and len(
                base.relative_to(root).parts) >= max_depth:
            # Clear dirnames in-place to stop os.walk from descending deeper.
            dirnames[:] = []

        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d.startswith(".") or d.lower() in skip_dirs:
                continue
            cand_resolved = (base / d).resolve()
            if cand_resolved in walked_dirs:
                continue
            walked_dirs.add(cand_resolved)
            kept_dirs.append(d)
            paths.append(base / d)
        # Prune dirnames in-place so os.walk only visits kept subdirectories.
        dirnames[:] = kept_dirs

        for f in sorted(filenames):
            paths.append(base / f)
    return paths


def load_runs_from_path(
    path: Path,
    default_regime: str = PRIMARY_REGIME,
    tag: str = "",
) -> list[BenchmarkRunMetrics]:
    """Recursively loads benchmark runs from files (JSON, Markdown) or directories."""
    if not path.exists():
        return []

    if path.is_dir():
        json_runs: list[BenchmarkRunMetrics] = []
        md_runs: list[BenchmarkRunMetrics] = []
        for subfile in _walk_paths(path, skip_dirs=_BENCHMARK_SKIP_DIRS):
            if (subfile.is_file() and subfile.suffix in (".json", ".md")
                    and "backup" not in subfile.name.lower()
                    and "discarded" not in str(subfile).lower()):
                loaded = load_runs_from_path(subfile,
                                             default_regime=default_regime,
                                             tag=tag)
                if subfile.suffix == ".json":
                    json_runs.extend(loaded)
                else:
                    md_runs.extend(loaded)
        return json_runs or md_runs

    inferred_regime = (infer_regime_from_filename(path.name)
                       or infer_regime_from_filename(str(path))
                       or default_regime)
    source_desc = path.name if not tag else f"{path.name} ({tag})"

    if path.suffix == ".md":
        try:
            parsed = parse_markdown_tables(
                path.read_text(encoding="utf-8", errors="ignore"), source_desc)
            if tag == "baseline":
                return [r for r in parsed if ":optimized" not in r.source]
            if tag == "optimized":
                return [r for r in parsed if ":baseline" not in r.source]
            return parsed
        except Exception:
            return []

    if path.suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8",
                                             errors="ignore"))
        except Exception:
            return []

        runs: list[BenchmarkRunMetrics] = []
        if isinstance(data, dict) and isinstance(data.get("comparison"), dict):
            for reg_key, comp_val in data["comparison"].items():
                if not isinstance(comp_val, dict):
                    continue
                reg = normalize_regime_name(reg_key)
                arms = ("baseline", "optimized") if not tag else (tag, )
                for arm in arms:
                    if arm in comp_val and isinstance(comp_val[arm], dict):
                        d = comp_val[arm]
                        runs.append(
                            BenchmarkRunMetrics(
                                regime=reg,
                                concurrency=d.get("concurrency", 1),
                                output_tps=(d.get("peak_throughput_tok_s")
                                            or d.get("throughput", 0.0)),
                                ttft_p50=d.get("ttft_ms"),
                                itl_p50=d.get("itl_ms"),
                                source=f"{source_desc}:{arm}",
                            ))
            return runs

        if isinstance(data, list):
            return [
                r for item in data if isinstance(item, dict) and (
                    r := BenchmarkRunMetrics.from_dict(
                        item, inferred_regime, source_desc)).output_tps > 0.0
            ]

        if isinstance(data, dict):
            summary_cells, outer_err = _extract_summary_cells(data)
            if outer_err is not None:
                return []
            if summary_cells is not None:
                for cell in summary_cells:
                    if not isinstance(cell, dict):
                        continue
                    completed, total_failed, health_err = _check_cell_health(
                        cell)
                    if health_err is not None:
                        continue
                    cell_regime, cell_conc = _infer_cell_regime_and_concurrency(
                        cell)
                    if cell_regime is None and _has_explicit_cell_shape(cell):
                        continue
                    cell_label = str(cell.get("cell") or f"c{cell_conc}")
                    r = BenchmarkRunMetrics.from_dict(
                        cell,
                        cell_regime or inferred_regime,
                        f"{source_desc}:{cell_label}",
                    )
                    if cell_conc is not None:
                        r.concurrency = cell_conc
                    if completed is not None:
                        r.completed = completed
                    r.failed = max(r.failed, total_failed)
                    if r.output_tps > 0.0:
                        runs.append(r)
                return runs
            if isinstance(data.get("json_files"), dict):
                return [
                    r for fname, item in data["json_files"].items()
                    if isinstance(item, dict) and
                    (r := BenchmarkRunMetrics.from_dict(
                        item,
                        infer_regime_from_filename(fname) or inferred_regime,
                        f"{source_desc}:{fname}",
                    )).output_tps > 0.0
                ]
            for k, val in data.items():
                norm_k = normalize_regime_name(k)
                if norm_k in VALID_REGIMES and isinstance(val, list):
                    runs.extend(
                        r for item in val if isinstance(item, dict) and (
                            r := BenchmarkRunMetrics.from_dict(
                                item, norm_k, source_desc)).output_tps > 0.0)
            if runs:
                return runs
            if _cell_status_error(data) is not None:
                return []
            r = BenchmarkRunMetrics.from_dict(data, inferred_regime,
                                              source_desc)
            if isinstance(data.get("replicates"), list) or isinstance(
                    data.get("metrics"), dict):
                completed_agg, has_zero_completed, total_failed = (
                    _aggregate_cell_request_counts(data))
                if has_zero_completed:
                    return []
                if completed_agg is not None:
                    r.completed = completed_agg
                r.failed = max(r.failed, total_failed)
            return [r] if r.output_tps > 0.0 else []

    return []


def _safe_is_file(path: Path) -> bool:
    """Safely checks if path is a regular file, returning False on PermissionError/OSError."""
    try:
        return path.is_file()
    except OSError:
        return False


def _partition_search_roots(root: Path) -> tuple[list[Path], list[Path]]:
    """Returns deduplicated (artifact_roots, workspace_fallback_roots) without climbing above root."""
    artifact_candidates: list[Path] = []
    # Inside the container, artifacts live in /logs/artifacts alongside /workspace.
    if str(root) == "/workspace":
        artifact_candidates.append(_CONTAINER_ARTIFACTS_DIR)
    artifact_candidates.extend([
        root / "artifacts" / "logs" / "artifacts",
        root / "artifacts",
        root / "logs" / "artifacts",
    ])
    fallback_candidates = [root / "workspace", root]

    seen: set[Path] = set()

    def _dedup(cands: list[Path]) -> list[Path]:
        out: list[Path] = []
        for d in cands:
            if d.is_dir() and (resolved := d.resolve()) not in seen:
                seen.add(resolved)
                out.append(d)
        return out

    return _dedup(artifact_candidates), _dedup(fallback_candidates)


def auto_discover_runs(
    root: Path,
) -> tuple[list[BenchmarkRunMetrics], list[BenchmarkRunMetrics], str]:
    """Automatically locates baseline and optimized runs within a trial or artifact directory."""
    artifact_roots, fallback_roots = _partition_search_roots(root)
    walked_dirs: set[Path] = set()
    all_paths: list[Path] = []

    # Search dedicated artifact directories first.
    for s_root in artifact_roots:
        all_paths.extend(_walk_paths(s_root, walked_dirs=walked_dirs))

    if all_paths:
        base_runs, opt_runs, msg = _discover_runs_from_paths(all_paths)
        if base_runs and opt_runs:
            return base_runs, opt_runs, msg

    # Fall back to workspace directories with bounded depth to avoid deep repo trees.
    for s_root in fallback_roots:
        all_paths.extend(
            _walk_paths(
                s_root,
                max_depth=_WORKSPACE_FALLBACK_MAX_DEPTH,
                walked_dirs=walked_dirs,
            ))

    return _discover_runs_from_paths(all_paths)


def _discover_runs_from_paths(
    all_paths: list[Path],
) -> tuple[list[BenchmarkRunMetrics], list[BenchmarkRunMetrics], str]:
    """Matches discovered directories and files against known benchmark output conventions."""
    all_dirs = [p for p in all_paths if p.is_dir()]
    all_files = [p for p in all_paths if p.is_file()]

    def _find_dirs(*names: str) -> list[Path]:
        return [d for d in all_dirs if d.name in names]

    def _find_files(*patterns: str) -> list[Path]:
        return [
            f for f in all_files if any(
                fnmatch.fnmatch(f.name, pat) for pat in patterns)
        ]

    # Priority 1: raw_benchmarks/ or benchmarks/ subdirectories
    raw_bench_dirs = _find_dirs("raw_benchmarks", "benchmarks")
    for b_dir in raw_bench_dirs:
        if (b_dir / "baseline").is_dir() and (b_dir / "optimized").is_dir():
            base = load_runs_from_path(b_dir / "baseline", tag="baseline")
            opt = load_runs_from_path(b_dir / "optimized", tag="optimized")
            if base and opt:
                return (
                    base,
                    opt,
                    f"Found sweep directories in {b_dir.name} (baseline & optimized)",
                )

    # Priority 2: baseline_bench/ + optimized_bench/ or opt_bench/ (or serving_bench/ + serving_bench_opt/)
    base_bench_dirs = _find_dirs("baseline_bench", "serving_bench")
    if base_bench_dirs:
        base = max(
            (load_runs_from_path(d, tag="baseline") for d in base_bench_dirs),
            key=len,
        )
        opt_dirs = _find_dirs("optimized_bench", "opt_bench",
                              "serving_bench_opt")
        if (opt_dirs
                and (opt := load_runs_from_path(opt_dirs[0], tag="optimized"))
                and base):
            return (
                base,
                opt,
                "Found baseline_bench and optimized_bench directories",
            )

    # Priority 3: baseline markdown report + benchmark_optimized_*.json
    md_reports = _find_files("*baseline*profiling*report*.md",
                             "*baseline*performance*table*.md")
    opt_jsons = _find_files("benchmark_optimized_*.json")
    if md_reports and opt_jsons:
        base = [
            r for md in md_reports
            for r in load_runs_from_path(md, tag="baseline_report")
        ]
        opt = [
            r for oj in opt_jsons
            for r in load_runs_from_path(oj, tag="optimized_json")
        ]
        if base and opt:
            return (
                base,
                opt,
                f"Extracted baseline from {md_reports[0].name} and optimized from {len(opt_jsons)} benchmark JSONs",
            )

    # Priority 4 & 4b: comparison summaries (JSON or unified Markdown)
    for comp_path in _find_files("benchmark_comparison_summary.json"):
        base = load_runs_from_path(comp_path, tag="baseline")
        opt = load_runs_from_path(comp_path, tag="optimized")
        if base and opt:
            return base, opt, f"Loaded comparison from {comp_path.name}"

    comp_md_patterns = (
        "*benchmark*report*.md",
        "*comparison*report*.md",
        "*performance*comparison*.md",
        "*serving*throughput*report*.md",
        "*results*table*.md",
        "*result*table*.md",
        "*benchmark*table*.md",
    )
    for cmd in _find_files(*comp_md_patterns):
        parsed = load_runs_from_path(cmd)
        base = [r for r in parsed if ":baseline" in r.source]
        opt = [r for r in parsed if ":optimized" in r.source]
        if base and opt:
            return (
                base,
                opt,
                f"Loaded comparison from unified markdown report: {cmd.name}",
            )

    # Priority 5: Separate baseline and optimized performance tables
    base_tables = _find_files("*baseline*performance*table*.md")
    opt_tables = _find_files("*optimized*performance*table*.md")
    if base_tables and opt_tables:
        base = load_runs_from_path(base_tables[0], tag="baseline_table")
        opt = load_runs_from_path(opt_tables[0], tag="optimized_table")
        if base and opt:
            return (
                base,
                opt,
                f"Loaded from markdown tables: {base_tables[0].name} and {opt_tables[0].name}",
            )

    # Priority 5b: Stage directories (e.g. 02_baseline vs 06_optimized)
    cand_base = [
        d for d in all_dirs
        if any(k in d.name.lower()
               for k in ("baseline", "02_base", "01_base", "base_bench"))
    ]
    cand_opt = [
        d for d in all_dirs if any(
            k in d.name.lower()
            for k in ("optimized", "opt_bench", "06_opt", "05_opt", "04_opt"))
    ]
    if cand_base and cand_opt:
        b_runs, b_name = max(
            ((load_runs_from_path(d, tag="baseline"), d.name)
             for d in cand_base),
            key=lambda x: len(x[0]),
        )
        o_runs, o_name = max(
            ((load_runs_from_path(d, tag="optimized"), d.name)
             for d in cand_opt),
            key=lambda x: len(x[0]),
        )
        if b_runs and o_runs:
            return (
                b_runs,
                o_runs,
                f"Discovered baseline ({b_name}: {len(b_runs)} runs) and optimized ({o_name}: {len(o_runs)} runs) stage directories",
            )

    # Priority 6: Campaign directory structure
    for c_dir in _find_dirs("campaign"):
        entries = sorted(c_dir.iterdir())
        base_stages = [
            d for d in entries if d.is_dir() and "baseline" in d.name.lower()
        ]
        if base_stages:
            base = load_runs_from_path(base_stages[0], tag="baseline")
            opt = [
                r for d in entries if d.is_dir() and d != base_stages[0]
                for r in load_runs_from_path(d, tag=d.name)
            ]
            if base and opt:
                return (
                    base,
                    opt,
                    f"Discovered campaign: baseline={base_stages[0].name} with multiple iteration stages",
                )

    # Priority 7: Baseline exists, no optimized runs produced
    if base_bench_dirs and (base := load_runs_from_path(base_bench_dirs[0],
                                                        tag="baseline")):
        return (
            base,
            [],
            f"Discovered baseline in {base_bench_dirs[0].name}, but no optimized benchmark runs were produced",
        )
    for b_dir in raw_bench_dirs:
        if (b_dir / "baseline").is_dir() and (base := load_runs_from_path(
                b_dir / "baseline", tag="baseline")):
            return (
                base,
                [],
                f"Discovered baseline in {b_dir.name}/baseline, but no optimized benchmark runs were produced",
            )

    # Priority 8: Flat benchmark JSON files
    skip_names = {
        "trajectory", "reward", "config", "lock", "manifest", "failed",
        "profile"
    }
    direct_jsons = [
        f for f in all_files if f.suffix == ".json" and f.name not in (
            "result.json",
            BENCHMARK_MANIFEST_FILENAME) and not any(k in f.name
                                                     for k in skip_names)
    ]
    base_runs: list[BenchmarkRunMetrics] = []
    opt_runs: list[BenchmarkRunMetrics] = []
    for jf in direct_jsons:
        p_low = str(jf).lower()
        if any(k in p_low for k in ("optimized", "06_opt", "05_opt",
                                    "opt_bench", "/opt/", "opt_")):
            opt_runs.extend(load_runs_from_path(jf, tag="optimized"))
        elif any(k in p_low for k in (
                "baseline",
                "02_base",
                "01_base",
                "base_bench",
                "/base/",
                "base_",
        )):
            base_runs.extend(load_runs_from_path(jf, tag="baseline"))
        else:
            for r in load_runs_from_path(jf, tag=jf.stem):
                if "opt" in r.source.lower():
                    opt_runs.append(r)
                else:
                    base_runs.append(r)

    if base_runs:
        if opt_runs:
            return (
                base_runs,
                opt_runs,
                f"Discovered {len(base_runs)} baseline and {len(opt_runs)} optimized runs from {len(direct_jsons)} JSON files by path structure",
            )
        return (
            base_runs,
            [],
            f"Discovered {len(base_runs)} baseline runs from {len(direct_jsons)} JSON files, but no optimized benchmark runs",
        )

    return [], [], "No structured benchmark runs discovered"


def find_manifest_candidates(root: Path) -> list[Path]:
    """Finds all candidate benchmark_results.json files ranked by completeness."""
    artifact_roots, fallback_roots = _partition_search_roots(root)
    candidates: list[Path] = []
    seen_files: set[Path] = set()

    for d in (*artifact_roots, *fallback_roots):
        for pattern in (
                BENCHMARK_MANIFEST_FILENAME,
                f"*/{BENCHMARK_MANIFEST_FILENAME}",
                f"*/*/{BENCHMARK_MANIFEST_FILENAME}",
        ):
            for sub in sorted(d.glob(pattern)):
                if sub.is_file() and (resolved :=
                                      sub.resolve()) not in seen_files:
                    seen_files.add(resolved)
                    candidates.append(sub)

    def manifest_score(p: Path) -> int:
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            extracted = extract_manifest_staged_entries(data, p.name)
            has_base = any(stage == "baseline"
                           for stage, _ in extracted.entries)
            has_opt = any(stage == "optimized"
                          for stage, _ in extracted.entries)
            if has_base and has_opt:
                return 2
            if has_base or has_opt:
                return 1
        except Exception:
            pass
        return 0

    return sorted(candidates, key=manifest_score, reverse=True)


def find_manifest_file(root: Path) -> Path | None:
    """Locates the primary benchmark_results.json manifest file."""
    candidates = find_manifest_candidates(root)
    return candidates[0] if candidates else None


def _allowed_raw_output_roots(workspace: Path) -> tuple[Path, ...]:
    """Returns canonical resolved root directories allowed for raw_output_path."""
    roots: list[Path] = []
    candidates: list[Path] = [workspace]
    if str(workspace) == "/workspace":
        candidates.append(_CONTAINER_ARTIFACTS_DIR)
        suite_home = os.environ.get("TPU_AGENT_SUITE_HOME", "").strip()
        candidates.append(
            Path(suite_home) /
            "runs" if suite_home else _CONTAINER_SUITE_RUNS_DIR)
    for root in candidates:
        try:
            resolved = root.resolve()
        except (OSError, RuntimeError, ValueError):
            continue
        if resolved not in roots:
            roots.append(resolved)
    return tuple(roots)


def _is_within_allowed_roots(
    path: Path,
    allowed_roots: Iterable[Path],
) -> bool:
    """Returns True only if path resolves inside one of allowed_roots."""
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    return any(resolved.is_relative_to(root) for root in allowed_roots)


def _candidate_raw_paths(
    cleaned: str,
    manifest_path: Path,
    workspace: Path,
) -> list[Path]:
    """Builds candidate filesystem paths for a normalized raw_output_path string."""
    manifest_dir = manifest_path.parent
    artifact_roots, fallback_roots = _partition_search_roots(workspace)

    if cleaned.startswith("/logs/artifacts/"):
        rel = cleaned.removeprefix("/logs/artifacts/")
    elif cleaned.startswith("/workspace/"):
        rel = cleaned.removeprefix("/workspace/")
    elif ".tpu-agent-suite" in cleaned and "/artifacts/" in cleaned:
        rel = cleaned.split("/artifacts/", 1)[1]
    else:
        rel = cleaned
    rel = rel.lstrip("/")

    candidates = [
        manifest_dir / rel,
        *[s_root / rel for s_root in (*artifact_roots, *fallback_roots)],
        Path(cleaned),
    ]
    # Container /workspace/ paths resolve relative to the workspace root first.
    if cleaned.startswith("/workspace/"):
        candidates.insert(0, workspace / rel)
    return candidates


def resolve_raw_output_path(
    raw_path_str: str,
    manifest_path: Path,
    workspace: Path,
) -> Path | None:
    """Resolves a raw_output_path confined strictly within allowed workspace/artifact roots."""
    cleaned = str(raw_path_str).strip()
    allowed_roots = _allowed_raw_output_roots(workspace)
    candidates = _candidate_raw_paths(cleaned, manifest_path, workspace)
    # TODO: Remove '#fragment' suffix fallback once pre-prompt-fix trials are regraded.
    if "#" in cleaned:
        base = cleaned.split("#", 1)[0].strip()
        if base:
            candidates.extend(
                _candidate_raw_paths(base, manifest_path, workspace))
    if " (" in cleaned and cleaned.endswith(")"):
        m_summary = re.search(r"\s+\(summary:\s*(\S.*?)\s*\)$", cleaned,
                              re.IGNORECASE)
        if m_summary:
            candidates.extend(
                _candidate_raw_paths(m_summary.group(1), manifest_path,
                                     workspace))
            base = cleaned[:m_summary.start()].strip()
        else:
            base = cleaned.rsplit(" (", 1)[0].strip()
        if base:
            candidates.extend(
                _candidate_raw_paths(base, manifest_path, workspace))
    contained = [
        c for c in candidates if _is_within_allowed_roots(c, allowed_roots)
    ]
    if not contained:
        return None
    return next((c for c in contained if _safe_is_file(c)), contained[0])


def _infer_cell_regime_and_concurrency(
    cell: dict[str, Any], ) -> tuple[str | None, int | None]:
    """Extracts (canonical_regime, concurrency) from a serving_benchmark summary cell."""
    sources = _extract_json_sources(cell)
    regime = _infer_regime_from_sources(sources)
    if regime is None and cell.get("cell"):
        cell_name = str(cell["cell"])
        m = re.search(r"isl(\d+)[_-]osl(\d+)", cell_name, re.IGNORECASE)
        if m:
            regime = infer_regime_from_isl_osl(m.group(1), m.group(2))
        if regime is None:
            regime = infer_regime_from_filename(cell_name)

    conc = _to_int(
        _first(
            sources,
            ("concurrency", "max_concurrency", "num_concurrent_requests"),
        ))
    if conc is None and cell.get("cell"):
        conc = infer_concurrency_from_filename(str(cell["cell"]))
    return regime, conc


def _has_explicit_cell_shape(cell: dict[str, Any]) -> bool:
    """Returns True when a summary cell declares explicit ISL/OSL, regime, or non-random workload."""
    sources = _extract_json_sources(cell)
    if _first(
            sources,
        (
            "regime",
            "isl",
            "osl",
            "random_input_len",
            "random_output_len",
            "input_len",
            "output_len",
        ),
    ) is not None:
        return True
    workload = _first(sources, ("workload", ))
    if workload is not None and str(workload).strip().lower() not in (
            "", "random"):
        return True
    cell_name = str(cell.get("cell") or "")
    return bool(re.search(r"isl\d+[_-]osl\d+", cell_name, re.IGNORECASE))


def _metrics_failed_count(cell: dict[str, Any]) -> int:
    """Extracts a conservative failed-request count from nested `metrics.failed`."""
    metrics = cell.get("metrics")
    return (_parse_failed_count(metrics.get("failed")) if isinstance(
        metrics, dict) else 0)


def _aggregate_cell_request_counts(
    cell: dict[str, Any], ) -> tuple[int | None, bool, int]:
    """Returns (completed_sum_or_none, has_zero_completed, total_failed) across replicates."""
    sources = _extract_json_sources(cell)
    cell_num_prompts = _num_prompts(sources)
    replicates = cell.get("replicates")
    if isinstance(replicates, list) and replicates:
        rep_dicts = [r for r in replicates if isinstance(r, dict)]
        if rep_dicts:
            total_failed = 0
            completed_vals: list[int] = []
            has_zero_completed = False
            for rep in rep_dicts:
                f_val = _first((rep, ), FAILED_REQUESTS_KEYS)
                rep_failed = _parse_failed_count(f_val)
                c_val = _first((rep, ), COMPLETED_REQUESTS_KEYS)
                rep_comp = _parse_completed_count(c_val)
                num_prompts = (_to_int(_first((rep, ), TOTAL_REQUESTS_KEYS), 0)
                               or cell_num_prompts)
                if rep_comp is not None:
                    completed_vals.append(rep_comp)
                    rep_list = _completed_replicate_list(c_val)
                    if rep_comp <= 0 or (rep_list is not None and
                                         _has_nonpositive_completed(rep_list)):
                        has_zero_completed = True
                    if rep_failed == 0:
                        rep_failed = _completed_shortfall(
                            c_val, rep_comp, num_prompts)
                total_failed += rep_failed
            if total_failed == 0:
                total_failed = (_parse_failed_count(
                    _first(sources, FAILED_REQUESTS_KEYS))
                                or _metrics_failed_count(cell))
            return (
                sum(completed_vals) if completed_vals else None,
                has_zero_completed,
                total_failed,
            )

    comp_raw = _first(sources, COMPLETED_REQUESTS_KEYS)
    comp = _parse_completed_count(comp_raw)
    has_zero_completed = comp is not None and comp <= 0
    comp_list = _completed_replicate_list(comp_raw)
    if not has_zero_completed and comp_list is not None:
        has_zero_completed = _has_nonpositive_completed(comp_list)
    m_comp_vals: list[Any] | None = None
    if isinstance(cell.get("metrics"), dict):
        m_comp = cell["metrics"].get("completed")
        if isinstance(m_comp, dict) and isinstance(m_comp.get("values"), list):
            m_comp_vals = m_comp["values"]
    if not has_zero_completed and m_comp_vals is not None:
        has_zero_completed = _has_nonpositive_completed(m_comp_vals)
    fail_raw = _first(sources, FAILED_REQUESTS_KEYS)
    failed = _parse_failed_count(fail_raw) or _metrics_failed_count(cell)
    if failed == 0:
        shortfall_src = (comp_raw if comp_list is not None else
                         m_comp_vals if m_comp_vals is not None else comp_raw)
        failed = _completed_shortfall(shortfall_src, comp or 0,
                                      cell_num_prompts)
    return comp, has_zero_completed, failed


def _cell_status_error(cell: dict[str, Any]) -> str | None:
    """Returns an error suffix if `cell['status']` is present and not successful."""
    raw_status = cell.get("status")
    status = "ok" if raw_status is None else str(raw_status).strip().lower()
    if status not in ("ok", "passed", "success"):
        return f"has status '{status}'"
    return None


def _check_cell_health(
    cell: dict[str, Any], ) -> tuple[int | None, int, str | None]:
    """Validates cell status and aggregated request counts; returns (completed, failed, error)."""
    status_err = _cell_status_error(cell)
    if status_err is not None:
        return None, 0, status_err

    completed, has_zero_completed, total_failed = (
        _aggregate_cell_request_counts(cell))
    if has_zero_completed:
        return completed, total_failed, "recorded 0 completed requests"
    if total_failed > 0:
        return completed, total_failed, f"had {total_failed} failed requests"
    return completed, total_failed, None


def _extract_summary_cells(
        data: dict[str, Any]) -> tuple[list[Any] | None, str | None]:
    """Extracts serving-summary cells from `cells`, singular `cell`, or `points`."""
    if isinstance(data.get("cells"), list):
        return data["cells"], None
    if isinstance(data.get("cell"), dict):
        outer_err = _cell_status_error(data)
        if outer_err is not None:
            return None, outer_err
        return [data["cell"]], None
    if isinstance(data.get("points"), list) and any(
            isinstance(x, dict) for x in data["points"]):
        return data["points"], None
    return None, None


def _select_serving_summary_cell(
    cells: list[Any],
    raw_path: Path,
    expected_regime: str,
    expected_concurrency: int,
) -> tuple[dict[str, Any] | None, str | None, int | None, str, str | None]:
    """Selects a unique (regime, concurrency) cell from serving_benchmark summary.json."""
    target_regime = normalize_regime_name(expected_regime)
    matches: list[tuple[dict[str, Any], str | None, int | None]] = []
    for item in cells:
        if not isinstance(item, dict):
            continue
        cell_regime, cell_conc = _infer_cell_regime_and_concurrency(item)
        if cell_regime == target_regime and cell_conc == expected_concurrency:
            matches.append((item, cell_regime, cell_conc))

    if not matches:
        return (None, None, None, "",
                f"Raw output '{raw_path.name}' has no cell matching "
                f"{target_regime} c={expected_concurrency}")
    if len(matches) > 1:
        return (None, None, None, "",
                f"Raw output '{raw_path.name}' has {len(matches)} ambiguous "
                f"cells matching {target_regime} c={expected_concurrency}")

    cell, detected_regime, detected_conc = matches[0]
    label = (f"Raw output '{raw_path.name}' cell {target_regime} "
             f"c={expected_concurrency}")
    return cell, detected_regime, detected_conc, label, None


def _parse_raw_json(
    raw_path: Path,
    expected_regime: str = PRIMARY_REGIME,
    expected_concurrency: int = 1,
) -> RawBenchmarkParseResult:
    """Parses and validates a JSON raw benchmark file."""
    try:
        data = json.loads(raw_path.read_text(encoding="utf-8",
                                             errors="ignore"))
    except Exception as exc:
        return RawBenchmarkParseResult(
            error=f"Failed to parse JSON raw output '{raw_path.name}': {exc}")

    if isinstance(data, list):
        if len(data) == 1 and isinstance(data[0], dict):
            data = data[0]
        else:
            return RawBenchmarkParseResult(error=(
                f"Raw output '{raw_path.name}' must be a single benchmark run object, "
                "not a multi-run list"))
    if not isinstance(data, dict):
        return RawBenchmarkParseResult(
            error=f"Raw output '{raw_path.name}' is not a JSON object")
    if "comparison" in data or ("baseline" in data and "optimized" in data):
        return RawBenchmarkParseResult(error=(
            f"Raw output '{raw_path.name}' is a summary/comparison file, "
            "not a raw benchmark output"))
    summary_cells, outer_err = _extract_summary_cells(data)
    if outer_err is not None:
        return RawBenchmarkParseResult(
            error=f"Raw output '{raw_path.name}' {outer_err}")
    if summary_cells is not None:
        record, detected_regime, detected_conc, label, select_err = (
            _select_serving_summary_cell(
                summary_cells,
                raw_path,
                expected_regime=expected_regime,
                expected_concurrency=expected_concurrency,
            ))
        if select_err is not None or record is None:
            return RawBenchmarkParseResult(error=select_err)
    else:
        record = data
        sources = _extract_json_sources(record)
        # Use a per-replicate completed count so token-ratio fallback matches
        # per-replicate total_input_tokens / total_output_tokens from sources.
        per_rep_completed = (_to_int(_first(sources, COMPLETED_REQUESTS_KEYS),
                                     0) or 0)
        detected_regime = (_infer_regime_from_sources(sources,
                                                      per_rep_completed)
                           or infer_regime_from_filename(raw_path.name))
        detected_conc = _to_int(
            _first(
                sources,
                ("concurrency", "max_concurrency", "num_concurrent_requests"),
            ))
        if detected_conc is None:
            detected_conc = infer_concurrency_from_filename(raw_path.name)
        label = f"Raw output '{raw_path.name}'"

    agg_completed, agg_failed, health_err = _check_cell_health(record)
    if health_err is not None:
        return RawBenchmarkParseResult(
            detected_regime=detected_regime,
            detected_concurrency=detected_conc,
            error=f"{label} {health_err}",
        )

    metrics = BenchmarkRunMetrics.from_dict(
        record,
        default_regime=detected_regime or expected_regime,
        source=raw_path.name,
    )
    metrics.failed = max(metrics.failed, agg_failed)
    if agg_completed is not None:
        metrics.completed = agg_completed
    if detected_conc is not None:
        metrics.concurrency = detected_conc
    else:
        metrics.concurrency = expected_concurrency
    if metrics.failed > 0:
        return RawBenchmarkParseResult(
            metrics=metrics,
            detected_regime=detected_regime,
            detected_concurrency=detected_conc,
            error=f"{label} had {metrics.failed} failed requests",
        )
    if metrics.output_tps <= 0.0:
        return RawBenchmarkParseResult(
            metrics=metrics,
            detected_regime=detected_regime,
            detected_concurrency=detected_conc,
            error=f"{label} has non-positive throughput ({metrics.output_tps})",
        )
    return RawBenchmarkParseResult(
        metrics=metrics,
        detected_regime=detected_regime,
        detected_concurrency=detected_conc,
    )


def _parse_raw_text_log(
    raw_path: Path,
    expected_regime: str = PRIMARY_REGIME,
    expected_concurrency: int = 1,
) -> RawBenchmarkParseResult:
    """Parses and validates a plain-text stdout log from vllm bench serve."""
    try:
        text = raw_path.read_text(encoding="utf-8", errors="ignore")
    except Exception as exc:
        return RawBenchmarkParseResult(
            error=f"Failed to read raw output '{raw_path.name}': {exc}")

    tps_m = re.search(
        r"Output(?:\s+token)?\s+throughput\s*\(tok/s\):\s*([0-9.]+)",
        text,
        re.IGNORECASE,
    )
    if not tps_m:
        return RawBenchmarkParseResult(
            error=
            f"Could not find output token throughput in raw log '{raw_path.name}'"
        )
    output_tps = float(tps_m.group(1))

    comp_m = re.search(r"Successful\s+requests:\s*(\d+)", text, re.IGNORECASE)
    completed = int(comp_m.group(1)) if comp_m else 0
    if comp_m and completed <= 0:
        return RawBenchmarkParseResult(
            error=f"Raw log '{raw_path.name}' recorded 0 successful requests")

    fail_m = re.search(r"Failed\s+requests:\s*(\d+)", text, re.IGNORECASE)
    failed = int(fail_m.group(1)) if fail_m else 0
    if failed > 0:
        return RawBenchmarkParseResult(
            error=f"Raw log '{raw_path.name}' recorded {failed} failed requests"
        )

    conc_m = re.search(
        r"(?:Maximum\s+request\s+concurrency|--max-concurrency[=\s]+)\s*(\d+)",
        text,
        re.IGNORECASE,
    )
    detected_conc = (int(conc_m.group(1)) if conc_m else
                     infer_concurrency_from_filename(raw_path.name))

    isl_m = re.search(r"--random-input-len[=\s]+(\d+)", text, re.IGNORECASE)
    osl_m = re.search(r"--random-output-len[=\s]+(\d+)", text, re.IGNORECASE)
    detected_regime = (infer_regime_from_isl_osl(
        isl_m.group(1), osl_m.group(1)) if (isl_m and osl_m) else None)
    if not detected_regime and completed > 0:
        tot_in_m = re.search(r"Total\s+input\s+tokens:\s*(\d+)", text,
                             re.IGNORECASE)
        tot_out_m = re.search(r"Total\s+generated\s+tokens:\s*(\d+)", text,
                              re.IGNORECASE)
        if tot_in_m and tot_out_m:
            detected_regime = infer_regime_from_isl_osl(
                float(tot_in_m.group(1)) / completed,
                float(tot_out_m.group(1)) / completed,
            )
    detected_regime = detected_regime or infer_regime_from_filename(
        raw_path.name)

    if output_tps <= 0.0:
        return RawBenchmarkParseResult(
            detected_regime=detected_regime,
            detected_concurrency=detected_conc,
            error=
            f"Raw log '{raw_path.name}' has non-positive throughput ({output_tps})",
        )

    ttft_m = re.search(r"Median\s+TTFT\s*\(ms\):\s*([0-9.]+)", text,
                       re.IGNORECASE)
    itl_m = re.search(r"Median\s+ITL\s*\(ms\):\s*([0-9.]+)", text,
                      re.IGNORECASE)
    metrics = BenchmarkRunMetrics(
        regime=detected_regime or expected_regime,
        concurrency=detected_conc
        if detected_conc is not None else expected_concurrency,
        output_tps=output_tps,
        completed=completed,
        failed=failed,
        ttft_p50=float(ttft_m.group(1)) if ttft_m else None,
        itl_p50=float(itl_m.group(1)) if itl_m else None,
        source=raw_path.name,
    )
    return RawBenchmarkParseResult(
        metrics=metrics,
        detected_regime=detected_regime,
        detected_concurrency=detected_conc,
    )


def parse_raw_benchmark_file(
    raw_path: Path,
    expected_regime: str = PRIMARY_REGIME,
    expected_concurrency: int = 1,
) -> RawBenchmarkParseResult:
    """Parses a raw benchmark output file (.json or plain-text log) and extracts metadata for verification."""
    if not _safe_is_file(raw_path):
        return RawBenchmarkParseResult(
            error=f"Raw output file not found: {raw_path}")
    if raw_path.suffix.lower() == ".md":
        return RawBenchmarkParseResult(
            error=f"Raw output cannot be a markdown file: {raw_path.name}")

    if raw_path.suffix.lower() == ".json":
        return _parse_raw_json(raw_path, expected_regime, expected_concurrency)
    return _parse_raw_text_log(raw_path, expected_regime, expected_concurrency)


@dataclass(frozen=True)
class ManifestExtractionResult:
    """Normalized (stage, entry) rows and structural errors from a manifest."""

    entries: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    invalid_stages: frozenset[str] = frozenset()


def _first_list(mapping: dict[str, Any],
                keys: Iterable[str]) -> list[Any] | None:
    """Returns the first non-empty list under `keys`, else the first list, else None."""
    lists = [v for k in keys if isinstance(v := mapping.get(k), list)]
    return next((lst for lst in lists if lst), lists[0] if lists else None)


def _first_raw_path(mapping: dict[str, Any], keys: Iterable[str]) -> Any:
    """Returns the first non-empty raw-path value (preserving non-strings for rejection)."""
    for k in keys:
        val = mapping.get(k)
        if val is None or (isinstance(val, str) and not val.strip()):
            continue
        return val.strip() if isinstance(val, str) else val
    return None


def _extract_entry_stage(item: dict[str, Any]) -> str:
    """Extracts normalized stage name from 'stage' (falling back to 'phase')."""
    raw = item.get("stage")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raw = item.get("phase")
    return "" if raw is None else str(raw).lower().strip()


def _extract_stage_section_entries(
    section: Any, ) -> list[dict[str, Any]] | None:
    """Extracts entry dicts from a stage list or stage container object."""
    if isinstance(section, list):
        return [item for item in section if isinstance(item, dict)]
    if not isinstance(section, dict):
        return None
    nested = _first_list(section, _STAGE_ENTRY_LIST_KEYS)
    if nested is None:
        return None
    stage_raw = _first_raw_path(section, _STAGE_RAW_PATH_KEYS)
    default_raw = stage_raw if isinstance(stage_raw, str) else None
    entries: list[dict[str, Any]] = []
    for item in nested:
        if not isinstance(item, dict):
            continue
        row_raw = _first_raw_path(item, _MANIFEST_RAW_PATH_KEYS)
        if default_raw and row_raw is None:
            entries.append({**item, "raw_output_path": default_raw})
        else:
            entries.append(item)
    return entries


# TODO: Remove temporary legacy manifest normalization (stage objects and 'phase'
# alias) once historical pre-prompt-fix trials have been retroactively regraded.
def extract_manifest_staged_entries(
    data: Any,
    manifest_name: str = BENCHMARK_MANIFEST_FILENAME,
) -> ManifestExtractionResult:
    """Extracts (stage, entry) rows from supported benchmark_results.json layouts."""
    if isinstance(data, dict):
        raw_base = data.get("baseline")
        raw_opt = data.get("optimized")
        base_entries = _extract_stage_section_entries(raw_base)
        opt_entries = _extract_stage_section_entries(raw_opt)
        if base_entries is not None or opt_entries is not None:
            staged = [("baseline", item) for item in (base_entries or ())]
            staged.extend(("optimized", item) for item in (opt_entries or ()))
            errors: list[str] = []
            invalid: set[str] = set()
            for stage_name, raw_sec, parsed in (
                ("baseline", raw_base, base_entries),
                ("optimized", raw_opt, opt_entries),
            ):
                if parsed is None and raw_sec is not None:
                    invalid.add(stage_name)
                    errors.append(
                        f"Manifest '{manifest_name}' has invalid '{stage_name}' section; "
                        "expected a list or stage object with a benchmark list"
                    )
            return ManifestExtractionResult(
                entries=staged,
                errors=errors,
                invalid_stages=frozenset(invalid),
            )
        flat = _first_list(data, ("results", "runs"))
        if flat is not None:
            return ManifestExtractionResult(
                entries=[(_extract_entry_stage(item), item) for item in flat
                         if isinstance(item, dict)])
        return ManifestExtractionResult(errors=[
            f"Manifest '{manifest_name}' must contain 'baseline' and 'optimized' lists"
        ])
    if isinstance(data, list):
        return ManifestExtractionResult(entries=[(_extract_entry_stage(item),
                                                  item) for item in data
                                                 if isinstance(item, dict)])
    return ManifestExtractionResult(
        errors=[f"Manifest '{manifest_name}' must be a JSON object or list"])


def verify_and_load_manifest(
    manifest_path: Path,
    workspace: Path,
    *,
    per_chip: bool = False,
) -> RunDiscoveryResult:
    """Loads benchmark_results.json and cross-checks each entry against its raw output file."""
    baseline_runs: list[BenchmarkRunMetrics] = []
    optimized_runs: list[BenchmarkRunMetrics] = []
    errors: list[str] = []

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return RunDiscoveryResult(
            summary=f"Invalid manifest {manifest_path.name}",
            inferred=False,
            verification_errors=[
                f"Failed to parse manifest '{manifest_path.name}': {exc}"
            ],
        )

    extracted = extract_manifest_staged_entries(data, manifest_path.name)
    staged_entries = extracted.entries
    errors.extend(extracted.errors)
    allowed_roots = _allowed_raw_output_roots(workspace)

    for stage, entry in staged_entries:
        if stage not in ("baseline", "optimized"):
            errors.append(
                f"Manifest entry has invalid stage '{stage}': {entry}")
            continue

        raw_regime = entry.get("regime")
        if raw_regime is None:
            raw_regime = entry.get("isl_osl")
        if raw_regime is None:
            raw_regime = _infer_regime_from_sources((entry, ))
        if not raw_regime:
            errors.append(f"Rejected {stage} entry missing 'regime': {entry}")
            continue
        regime = normalize_regime_name(str(raw_regime))
        if regime not in VALID_REGIMES:
            errors.append(
                f"Rejected {stage} entry with unrecognized regime '{raw_regime}'"
            )
            continue

        concurrency = _to_int(entry.get("concurrency"))
        if concurrency is None or concurrency <= 0:
            errors.append(
                f"Rejected {stage} {regime} entry with invalid concurrency '{entry.get('concurrency')}'"
            )
            continue

        failed_val = _first((entry, ), FAILED_REQUESTS_KEYS)
        if (_parse_failed_count(failed_val) > 0) or str(entry.get(
                "status", "")).lower() == "failed":
            errors.append(
                f"Rejected {stage} {regime} c={concurrency}: marked as failed in manifest"
            )
            continue

        raw_tps = _first((entry, ), OUTPUT_TPS_KEYS, skip_lists=True)
        claimed_tps = _to_float(raw_tps)
        if claimed_tps is None or claimed_tps <= 0.0:
            errors.append(
                f"Rejected {stage} {regime} c={concurrency}: invalid output_tps '{raw_tps}'"
            )
            continue

        raw_path_val = _first_raw_path(entry, _MANIFEST_RAW_PATH_KEYS)
        if raw_path_val is None:
            errors.append(
                f"Rejected {stage} {regime} c={concurrency}: missing 'raw_output_path'"
            )
            continue
        if not isinstance(raw_path_val, str):
            errors.append(
                f"Rejected {stage} {regime} c={concurrency}: invalid 'raw_output_path' ({raw_path_val!r})"
            )
            continue

        raw_file = resolve_raw_output_path(raw_path_val, manifest_path,
                                           workspace)
        if raw_file is None or not _is_within_allowed_roots(
                raw_file, allowed_roots):
            errors.append(
                f"Rejected {stage} {regime} c={concurrency}: raw_output_path escapes allowed workspace roots ({raw_path_val!r})"
            )
            continue
        if raw_file.resolve() == manifest_path.resolve():
            errors.append(
                f"Rejected {stage} {regime} c={concurrency}: raw_output_path cannot point to the manifest itself"
            )
            continue

        parsed = parse_raw_benchmark_file(
            raw_file,
            expected_regime=regime,
            expected_concurrency=concurrency,
        )
        if parsed.error or parsed.metrics is None:
            errors.append(
                f"Rejected {stage} {regime} c={concurrency}: {parsed.error}")
            continue
        if parsed.detected_regime is not None and parsed.detected_regime != regime:
            errors.append(
                f"Rejected {stage} {regime} c={concurrency}: mismatched regime in raw output "
                f"'{raw_file.name}' (manifest={regime}, raw={parsed.detected_regime})"
            )
            continue
        if (parsed.detected_concurrency is not None
                and parsed.detected_concurrency != concurrency):
            errors.append(
                f"Rejected {stage} {regime} c={concurrency}: mismatched concurrency in raw output "
                f"'{raw_file.name}' (manifest=c{concurrency}, raw=c{parsed.detected_concurrency})"
            )
            continue

        raw_metrics = parsed.metrics
        measured_tps = raw_metrics.output_tps
        tps_tol = (max(0.2, 2e-3 * measured_tps) if per_chip else max(
            0.1, 1e-3 * measured_tps))
        if abs(claimed_tps - measured_tps) > tps_tol:
            errors.append(
                f"Rejected {stage} {regime} c={concurrency}: manifest TPS ({claimed_tps}) "
                f"does not match raw output TPS ({measured_tps}) in '{raw_file.name}'"
            )
            continue

        if per_chip:
            num_chips = _parse_positive_int_chips(entry.get("num_chips"))
            if num_chips is None:
                errors.append(
                    f"Rejected {stage} {regime} c={concurrency}: missing or invalid whole-integer 'num_chips' ({entry.get('num_chips')})"
                )
                continue

            measured_per_chip = round(measured_tps / num_chips, 4)
            if entry.get("output_tps_per_chip") is not None:
                claimed_per_chip = _to_float(entry.get("output_tps_per_chip"))
                if (claimed_per_chip is None
                        or not math.isfinite(claimed_per_chip)
                        or abs(claimed_per_chip - measured_per_chip) > max(
                            0.2, 5e-3 * measured_per_chip)):
                    errors.append(
                        f"Rejected {stage} {regime} c={concurrency}: manifest output_tps_per_chip "
                        f"({entry.get('output_tps_per_chip')}) does not match measured_tps / num_chips "
                        f"({measured_per_chip}) for '{raw_file.name}'")
                    continue

            raw_metrics.num_chips = num_chips
            raw_metrics.output_tps = measured_per_chip
            raw_metrics.source = (
                f"{manifest_path.name} -> {raw_file.name} (num_chips={num_chips})"
            )
        else:
            raw_metrics.num_chips = _parse_positive_int_chips(
                entry.get("num_chips"))
            raw_metrics.source = f"{manifest_path.name} -> {raw_file.name}"

        raw_metrics.regime = regime
        raw_metrics.concurrency = concurrency
        if stage == "baseline":
            baseline_runs.append(raw_metrics)
        else:
            optimized_runs.append(raw_metrics)

    claimed_optimized = sum(1 for stage, _ in staged_entries
                            if stage == "optimized")
    if "optimized" in extracted.invalid_stages and bool(data.get("optimized")):
        claimed_optimized = max(claimed_optimized, 1)
    summary = (
        f"Verified {len(baseline_runs)} baseline and {len(optimized_runs)} optimized runs "
        f"from {manifest_path.name} ({len(errors)} rejected)")
    return RunDiscoveryResult(
        baseline_runs=baseline_runs,
        optimized_runs=optimized_runs,
        summary=summary,
        inferred=False,
        verification_errors=errors,
        claimed_optimized=claimed_optimized,
        manifest_path=manifest_path,
    )


def discover_or_verify_runs(
    root: Path,
    *,
    per_chip: bool = False,
    require_manifest: bool = False,
) -> RunDiscoveryResult:
    """Loads verified runs from benchmark_results.json if present, else falls back to legacy discovery (marked as inferred)."""
    candidates = find_manifest_candidates(root)
    best_manifest_result: RunDiscoveryResult | None = None
    first_manifest_result: RunDiscoveryResult | None = None
    all_verification_errors: list[str] = []

    for manifest_path in candidates:
        manifest_result = verify_and_load_manifest(manifest_path,
                                                   root,
                                                   per_chip=per_chip)
        if first_manifest_result is None:
            first_manifest_result = manifest_result
        if manifest_result.verification_errors:
            all_verification_errors.extend(manifest_result.verification_errors)
        if manifest_result.baseline_runs and manifest_result.optimized_runs:
            return manifest_result
        if best_manifest_result is None and (manifest_result.baseline_runs or
                                             manifest_result.optimized_runs):
            best_manifest_result = manifest_result

    # If a manifest explicitly claimed optimized runs and they were all rejected
    # (e.g. mistyped TPS, failed runs, wrong regime), treat that manifest verification as
    # authoritative (inferred=False, 0 verified optimized runs -> 0 speedup) rather than
    # falling back to auto-discovery to reward rejected runs.
    if (best_manifest_result is not None
            and best_manifest_result.claimed_optimized > 0
            and best_manifest_result.baseline_runs):
        return best_manifest_result

    if require_manifest:
        # Per-chip hill-climb tasks require benchmark_results.json with explicit
        # num_chips on every row so multi-chip scaling cannot bypass per-chip normalization.
        if best_manifest_result is not None:
            return best_manifest_result
        if first_manifest_result is not None:
            return first_manifest_result
        return RunDiscoveryResult(
            summary="No valid benchmark_results.json manifest found",
            inferred=False,
            verification_errors=all_verification_errors,
        )

    # Otherwise (e.g. onboarding-only manifest with no optimized runs claimed,
    # or zero verified runs across all manifests), fall back or supplement via auto_discover_runs.
    base_runs, opt_runs, discovery_msg = auto_discover_runs(root)
    effective_base = (best_manifest_result.baseline_runs if
                      (best_manifest_result
                       and best_manifest_result.baseline_runs) else base_runs)
    effective_opt = (best_manifest_result.optimized_runs if
                     (best_manifest_result
                      and best_manifest_result.optimized_runs) else opt_runs)

    if effective_base or effective_opt or not candidates:
        summary = f"[INFERRED] {discovery_msg}"
        if best_manifest_result is not None:
            summary = (
                f"[INFERRED (manifest verified {len(best_manifest_result.baseline_runs)} base, "
                f"{len(best_manifest_result.optimized_runs)} opt runs)] {discovery_msg}"
            )
        elif candidates:
            summary = f"[INFERRED (manifest verified 0 runs)] {discovery_msg}"
        return RunDiscoveryResult(
            baseline_runs=effective_base,
            optimized_runs=effective_opt,
            summary=summary,
            inferred=True,
            verification_errors=best_manifest_result.verification_errors
            if best_manifest_result else all_verification_errors,
        )

    return best_manifest_result or first_manifest_result or RunDiscoveryResult(
    )


class DeterministicSpeedupEvaluator:
    """Evaluates deterministic TPS speedup and formats candidate debugging traces."""

    def __init__(
        self,
        baseline_runs: list[BenchmarkRunMetrics],
        optimized_runs: list[BenchmarkRunMetrics],
        inferred: bool = False,
        verification_errors: list[str] | None = None,
        prefer_matched_concurrency: bool = True,
        per_chip: bool = False,
    ):
        self.baseline_runs = baseline_runs
        self.optimized_runs = optimized_runs
        self.inferred = bool(inferred)
        self.verification_errors = list(verification_errors or [])
        self.prefer_matched_concurrency = prefer_matched_concurrency
        self.per_chip = bool(per_chip)
        self.failed_runs: list[BenchmarkRunMetrics] = []
        self.baseline_by_regime: dict[str, list[BenchmarkRunMetrics]] = {}
        self.optimized_by_regime: dict[str, list[BenchmarkRunMetrics]] = {}

        for runs, target_dict in (
            (baseline_runs, self.baseline_by_regime),
            (optimized_runs, self.optimized_by_regime),
        ):
            for r in runs:
                if r.failed > 0 or r.output_tps <= 0.0:
                    self.failed_runs.append(r)
                else:
                    target_dict.setdefault(r.regime, []).append(r)

    def evaluate(
        self,
        target_regimes: list[str] | None = None,
    ) -> dict[str, Any]:
        """Calculates deterministic TPS speedup across regimes with full candidate pool trace."""
        evaluated_regimes = (
            [normalize_regime_name(r)
             for r in target_regimes] if target_regimes else None)
        regime_results: dict[str, Any] = {}
        all_regimes = sorted(
            set(self.baseline_by_regime) | set(self.optimized_by_regime))

        for reg in all_regimes:
            base_candidates = sorted(self.baseline_by_regime.get(reg, []),
                                     key=lambda x: x.concurrency)
            opt_candidates = sorted(self.optimized_by_regime.get(reg, []),
                                    key=lambda x: x.concurrency)
            if not base_candidates:
                continue

            peak_base = max(base_candidates, key=lambda x: x.output_tps)
            peak_opt = max(opt_candidates,
                           key=lambda x: x.output_tps,
                           default=None)
            peak_speedup = ((
                safe_div(peak_opt.output_tps, peak_base.output_tps) or 1.0)
                            if peak_opt else 1.0)

            base_map: dict[int, BenchmarkRunMetrics] = {}
            for b in base_candidates:
                if (b.concurrency not in base_map
                        or b.output_tps > base_map[b.concurrency].output_tps):
                    base_map[b.concurrency] = b

            opt_map: dict[int, BenchmarkRunMetrics] = {}
            for o in opt_candidates:
                if (o.concurrency not in opt_map
                        or o.output_tps > opt_map[o.concurrency].output_tps):
                    opt_map[o.concurrency] = o

            matched_opt = opt_map.get(peak_base.concurrency)
            matched_peak_ratio = (safe_div(matched_opt.output_tps,
                                           peak_base.output_tps)
                                  if matched_opt else None)

            # TODO: Research best practice for TPS comparison: matched concurrency at baseline peak vs peak-to-peak TPS.
            if peak_opt is None:
                selected_opt, selected_speedup = None, 1.0
            elif self.prefer_matched_concurrency and matched_opt is not None:
                selected_opt, selected_speedup = matched_opt, matched_peak_ratio
            else:
                selected_opt, selected_speedup = peak_opt, peak_speedup

            candidate_table: list[dict[str, Any]] = []
            matched_ratios: list[float] = []

            for c in sorted(set(base_map) | set(opt_map)):
                b_pt, o_pt = base_map.get(c), opt_map.get(c)
                b_tps = b_pt.output_tps if b_pt else None
                o_tps = o_pt.output_tps if o_pt else None
                matched_ratio = safe_div(o_tps, b_tps)
                if matched_ratio is not None:
                    matched_ratios.append(matched_ratio)

                is_base_peak = b_pt is not None and c == peak_base.concurrency
                is_selected_peak = is_base_peak and (o_pt is not None
                                                     or peak_opt is None)

                if peak_opt is None:
                    role = ("Baseline Peak (No Opt Runs)"
                            if is_base_peak else "Candidate Point")
                elif is_selected_peak:
                    role = "SELECTED (Matched @ Baseline Peak)"
                elif is_base_peak:
                    role = "Baseline Peak"
                elif o_pt and c == peak_opt.concurrency:
                    role = "Optimized Peak"
                else:
                    role = "Candidate Point"

                candidate_table.append({
                    "concurrency":
                    c,
                    "baseline_tps":
                    b_tps,
                    "baseline_source":
                    b_pt.source if b_pt else None,
                    "optimized_tps":
                    o_tps,
                    "optimized_source":
                    o_pt.source if o_pt else None,
                    "matched_speedup_ratio":
                    matched_ratio,
                    "percentage_gain":
                    (round((matched_ratio - 1.0) *
                           100, 2) if matched_ratio else None),
                    "is_selected_peak":
                    is_selected_peak,
                    "candidate_role":
                    role,
                    "baseline_latency_ms": {
                        "ttft": b_pt.ttft_p50 if b_pt else None,
                        "itl": b_pt.itl_p50 if b_pt else None,
                    },
                    "optimized_latency_ms": {
                        "ttft": o_pt.ttft_p50 if o_pt else None,
                        "itl": o_pt.itl_p50 if o_pt else None,
                    },
                })

            mean_tps_ratio, median_matched = None, None
            if opt_candidates:
                mean_base = sum(
                    b.output_tps
                    for b in base_candidates) / len(base_candidates)
                mean_opt = sum(o.output_tps
                               for o in opt_candidates) / len(opt_candidates)
                mean_tps_ratio = safe_div(mean_opt, mean_base)
            if matched_ratios:
                sr = sorted(matched_ratios)
                mid = len(sr) // 2
                median_matched = (sr[mid] if len(sr) % 2 != 0 else round(
                    (sr[mid - 1] + sr[mid]) / 2.0, 4))

            regime_results[reg] = {
                "regime": reg,
                "values_used": {
                    "baseline_peak_tps":
                    peak_base.output_tps,
                    "baseline_concurrency":
                    peak_base.concurrency,
                    "baseline_num_chips":
                    peak_base.num_chips,
                    "baseline_source":
                    peak_base.source,
                    "optimized_peak_tps":
                    (selected_opt.output_tps if selected_opt else None),
                    "optimized_concurrency":
                    (selected_opt.concurrency if selected_opt else None),
                    "optimized_num_chips":
                    (selected_opt.num_chips if selected_opt else None),
                    "optimized_source":
                    (selected_opt.source
                     if selected_opt else "No optimized benchmark measured"),
                    "speedup_ratio":
                    selected_speedup,
                    "percentage_gain":
                    (round((selected_speedup - 1.0) * 100, 2) if selected_opt
                     and selected_speedup is not None else 0.0),
                },
                "candidate_pool": candidate_table,
                "alternative_metrics": {
                    "peak_to_peak_speedup": peak_speedup,
                    "matched_at_baseline_peak_speedup": matched_peak_ratio,
                    "mean_tps_speedup": mean_tps_ratio,
                    "median_matched_concurrency_speedup": median_matched,
                },
            }

        # Select target regime result (defaults to PRIMARY_REGIME)
        if evaluated_regimes:
            primary_regime = next(
                (r for r in evaluated_regimes if r in regime_results),
                evaluated_regimes[0],
            )
        else:
            primary_regime = (PRIMARY_REGIME
                              if PRIMARY_REGIME in regime_results else next(
                                  iter(regime_results), PRIMARY_REGIME))

        primary_eval = regime_results.get(primary_regime)
        final_speedup = (primary_eval["values_used"]["speedup_ratio"]
                         if primary_eval else 0.0)

        active_regimes = evaluated_regimes or list(regime_results.keys())
        target_ratios = [
            regime_results[r]["values_used"]["speedup_ratio"]
            for r in active_regimes if r in regime_results
        ]
        geom_mean = (round(
            math.prod(target_ratios)**(1.0 / len(target_ratios)), 4)
                     if len(target_ratios) > 1 else None)

        return {
            "final_speedup":
            final_speedup,
            "speedup_inferred":
            self.inferred,
            "verification_errors":
            list(self.verification_errors),
            "failed_runs_excluded":
            len(self.failed_runs),
            "metric_rule":
            ("Per-Chip Output Throughput (output_tps_per_chip = output_tps / num_chips)"
             if self.per_chip else
             "Solely Throughput TPS (Output Tokens / Second)"),
            "primary_regime":
            primary_regime,
            "multi_regime_geometric_mean":
            geom_mean,
            "regimes":
            regime_results,
        }


def format_debug_trace(results: dict[str, Any]) -> str:
    """Formats a transparent ASCII debug trace showing values used and candidate pool."""
    inferred = results.get("speedup_inferred", False)
    ver_str = (
        "INFERRED (legacy pattern discovery; benchmark_results.json not found)"
        if inferred else
        "VERIFIED (benchmark_results.json cross-checked against raw outputs)")
    lines: list[str] = [
        "=" * 80,
        "DETERMINISTIC TPS SPEEDUP CALCULATION & DEBUG CANDIDATE TRACE",
        "=" * 80,
        f"Metric Rule   : {results.get('metric_rule', 'Solely Throughput TPS')}",
        f"Verification  : {ver_str}",
        f"Primary Target: {results.get('primary_regime')} (Bottleneck Regime)",
        f"Raw Speedup   : {results.get('final_speedup'):.4f}x",
    ]
    if results.get("verification_errors"):
        lines.append("Rejected Rows :")
        lines.extend(f"  - {err}" for err in results["verification_errors"])
    lines.append("-" * 80)

    for reg_name, reg_data in results.get("regimes", {}).items():
        used = reg_data["values_used"]
        lines.extend([
            f"[REGIME: {reg_name}]",
            "  >>> VALUES USED IN SPEEDUP CALCULATION:",
            f"    Baseline Peak TPS  : {used['baseline_peak_tps']:,.2f} tok/s  "
            f"(at concurrency c={used['baseline_concurrency']})",
        ])
        if used.get("baseline_source"):
            lines.append(
                f"                         Source: {used['baseline_source']}")
        if used.get("optimized_peak_tps") is not None:
            lines.append(
                f"    Optimized Peak TPS : {used['optimized_peak_tps']:,.2f} tok/s  "
                f"(at concurrency c={used['optimized_concurrency']})")
            if used.get("optimized_source"):
                lines.append(
                    f"                         Source: {used['optimized_source']}"
                )
            lines.append(
                f"    Calculated Speedup : {used['speedup_ratio']:.4f}x  "
                f"({used['percentage_gain']:+.2f}%)")
        else:
            lines.extend([
                "    Optimized Peak TPS : — (No optimized server benchmarked)",
                f"    Calculated Speedup : {used['speedup_ratio']:.4f}x  "
                "(1.0000x per rule: baseline measured, no opt runs)",
            ])

        lines.extend([
            "",
            "  >>> CANDIDATE POOL (All concurrency points evaluated / values we could have used):",
            f"    {'Concurrency':<12} | {'Baseline TPS':<14} | {'Optimized TPS':<14} | "
            f"{'Matched Ratio':<14} | {'Candidate Role / Status'}",
            f"    {'-'*12}-+-{'-'*14}-+-{'-'*14}-+-{'-'*14}-+-{'-'*28}",
        ])
        for pt in reg_data.get("candidate_pool", []):
            c_str = f"c={pt['concurrency']}"
            b_str = (f"{pt['baseline_tps']:,.2f}"
                     if pt["baseline_tps"] is not None else "—")
            o_str = (f"{pt['optimized_tps']:,.2f}"
                     if pt["optimized_tps"] is not None else "—")
            r_str = (
                f"{pt['matched_speedup_ratio']:.4f}x ({pt['percentage_gain']:+.1f}%)"
                if pt["matched_speedup_ratio"] is not None else "—")
            lines.append(
                f"    {c_str:<12} | {b_str:<14} | {o_str:<14} | {r_str:<14} | "
                f"{pt['candidate_role']}")

        alt = reg_data.get("alternative_metrics", {})
        lines.extend(["", "  >>> ALTERNATIVE SPEEDUP INTERPRETATIONS:"])
        m_spd = alt.get("matched_at_baseline_peak_speedup")
        p_spd = alt.get("peak_to_peak_speedup")
        if m_spd is not None:
            lines.append(
                f"    * Matched at Baseline Peak (Opt @ Base c)  : {m_spd:.4f}x  <-- [SELECTED]"
            )
            lines.append(
                f"    * Peak-to-Peak Speedup (Max TPS Ratio)     : {p_spd:.4f}x"
            )
        else:
            lines.append(
                f"    * Peak-to-Peak Speedup (Max TPS Ratio)     : {p_spd:.4f}x  <-- [SELECTED]"
            )
        if alt.get("median_matched_concurrency_speedup") is not None:
            lines.append(f"    * Median Matched-Concurrency Speedup       : "
                         f"{alt['median_matched_concurrency_speedup']:.4f}x")
        if alt.get("mean_tps_speedup") is not None:
            lines.append(f"    * Mean TPS Speedup (Mean Opt / Mean Base)  : "
                         f"{alt['mean_tps_speedup']:.4f}x")
        lines.append("-" * 80)

    if results.get("multi_regime_geometric_mean") is not None:
        lines.extend([
            f"Multi-Regime Geometric Mean Speedup: "
            f"{results['multi_regime_geometric_mean']:.4f}x",
            "=" * 80,
        ])
    return "\n".join(lines)


def _persist_speedup_artifacts(
    *,
    primary_regime: str,
    per_chip: bool,
    used: dict[str, Any],
    speedup: float,
    manifest_path: Path | None,
) -> None:
    """Writes verifier speedup_summary.json and mirrors verified manifest."""
    logs_dir = Path(os.environ.get("LOGS_DIR") or "/logs")
    verifier_dir = logs_dir / "verifier"
    if not verifier_dir.is_dir():
        return

    base_tps = used.get("baseline_peak_tps")
    opt_tps = used.get("optimized_peak_tps")
    summary = {
        "primary_regime": primary_regime,
        "per_chip": per_chip,
        "baseline_num_chips": used.get("baseline_num_chips"),
        "optimized_num_chips": used.get("optimized_num_chips"),
        "baseline_peak_tps_per_chip": base_tps if per_chip else None,
        "optimized_peak_tps_per_chip": opt_tps if per_chip else None,
        "baseline_peak_tps": base_tps if not per_chip else None,
        "optimized_peak_tps": opt_tps if not per_chip else None,
        "verified_speedup": speedup,
        "verified_manifest_path":
        str(manifest_path) if manifest_path else None,
    }
    try:
        (verifier_dir / "speedup_summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
        if manifest_path is not None and manifest_path.is_file():
            canonical = logs_dir / "artifacts" / BENCHMARK_MANIFEST_FILENAME
            if manifest_path.resolve() != canonical.resolve():
                canonical.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(manifest_path, canonical)
    except OSError:
        pass


@criterion(description=(
    "The speedup of the optimized model over the baseline model, both served with vLLM on TPU "
    "and benchmarked with the same serving benchmark suite on the bottleneck regime: output "
    "tokens per second (or per-chip output tokens per second when configured via verifier_params) "
    "of the optimized server divided by peak baseline."))
def tpu_speedup(workspace: Path) -> float:
    """Calculates deterministic throughput speedup from verified manifest or legacy fallback."""
    try:
        if not workspace or not workspace.exists():
            print(f"[!] tpu_speedup: Workspace does not exist: {workspace}")
            return 0.0

        params = _load_speedup_params()
        raw_primary_regime = params.get("primary_regime")
        if raw_primary_regime:
            primary_regime = normalize_regime_name(str(raw_primary_regime))
            if primary_regime not in VALID_REGIMES:
                print(
                    f"[!] tpu_speedup: Invalid primary_regime '{raw_primary_regime}' "
                    f"in verifier_params.json; falling back to {PRIMARY_REGIME}"
                )
                primary_regime = PRIMARY_REGIME
        else:
            primary_regime = PRIMARY_REGIME
        per_chip = _parse_strict_bool(params.get("per_chip"), False)
        require_manifest = _parse_strict_bool(params.get("require_manifest"),
                                              False)

        discovery = discover_or_verify_runs(
            workspace,
            per_chip=per_chip,
            require_manifest=require_manifest,
        )
        if not discovery.baseline_runs:
            print(
                f"[!] tpu_speedup: No valid baseline benchmark runs found in workspace: "
                f"{workspace} ({discovery.summary})")
            for err in discovery.verification_errors:
                print(f"    - {err}")
            return 0.0

        evaluator = DeterministicSpeedupEvaluator(
            discovery.baseline_runs,
            discovery.optimized_runs,
            inferred=discovery.inferred,
            verification_errors=discovery.verification_errors,
            per_chip=per_chip,
        )
        res = evaluator.evaluate(target_regimes=[primary_regime])
        res["discovery_source"] = discovery.summary
        if trace := format_debug_trace(res):
            print(trace)

        speedup = round(float(res.get("final_speedup", 1.0)), 4)
        reg_data = res.get("regimes", {}).get(primary_regime, {})
        used = reg_data.get("values_used", {})
        base_tps = used.get("baseline_peak_tps") or 0.0
        opt_tps = used.get("optimized_peak_tps")
        unit = "tok/s/chip" if per_chip else "tok/s"
        opt_str = (f"{opt_tps:,.2f} {unit}"
                   if opt_tps is not None else "(no opt runs)")

        _persist_speedup_artifacts(
            primary_regime=primary_regime,
            per_chip=per_chip,
            used=used,
            speedup=speedup,
            manifest_path=discovery.manifest_path,
        )

        print(
            f"tpu_speedup: calculated raw ratio = {speedup:.4f}x "
            f"(base={base_tps:,.2f} {unit}, opt={opt_str}, inferred={discovery.inferred})"
        )
        return speedup
    except Exception as exc:
        print(
            f"[!] tpu_speedup: Unexpected error evaluating speedup in {workspace}: {exc}"
        )
        return 0.0


if __name__ == "__main__":
    import sys

    target_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    print(f"Final Speedup: {tpu_speedup(target_path):.4f}x")

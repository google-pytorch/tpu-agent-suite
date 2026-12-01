#!/usr/bin/env python3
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
"""Golden Config pages: parse, check, and build the model index.

A model page, `pages/golden-config-<slug>.md`, is the only copy of its
facts. Its frontmatter holds the model and its architecture; each config is
a fenced `yaml` block with `id` and `slice`, followed, for complete configs,
by a `bash` Run-it block this module renders from the config, and then by
one or more `workload` blocks, each followed by its performance table.

Only the model index, `pages/golden-configs.md`, is generated, from the
model pages' frontmatter and config slices.

    golden_configs.py check            # every model page and the index
    golden_configs.py render-index     # rewrite pages/golden-configs.md

This is a maintainer tool. It reads files and writes only the index page.
"""

import argparse
import math
import pathlib
import re
import shlex
import sys

HERE = pathlib.Path(__file__).resolve().parent
PACKAGE_DIR = HERE.parents[1]
KB_DIR = PACKAGE_DIR / "data" / "tpu-knowledge-base"
PAGE_DIR = KB_DIR / "pages"
TABLE = KB_DIR / "index" / "golden-configs.jsonl"
INDEX_PAGE = PAGE_DIR / "golden-configs.md"
MODEL_PAGE_GLOB = "golden-config-*.md"

LICENSE_HEADER = """<!--
Copyright 2026 Google LLC

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
"""

# Devices per chip, and the most chips one host carries.
CHIPS = {
    "tpu7x": {
        "devices_per_chip": 2,
        "chips_per_host": 4
    },
    "v6e": {
        "devices_per_chip": 1,
        "chips_per_host": 8
    },
    "v5e": {
        "devices_per_chip": 1,
        "chips_per_host": 8
    },
    "v5p": {
        "devices_per_chip": 1,
        "chips_per_host": 4
    },
}

SOURCE_KINDS = {
    "published-recipe", "ci-baseline", "third-party-benchmark",
    "suite-measurement"
}
VERIFICATION = {"source-checked", "reproduced"}
RUNNABLE = {"yes", "partial", "no"}
COMPLETENESS = {"full", "partial"}
FRONT_KEYS = ("entry", "keyword", "url", "authority", "retrieved",
              "source_updated", "generator", "model", "architecture")
MODEL_KEYS = ("hf_id", "hf_revision", "family", "license", "gated")
CONFIG_KEYS = ("id", "slice", "backend", "completeness", "source",
               "runnable_as_written", "verification_state")
WORKLOAD_KEYS = ("tool", "dataset", "isl", "osl")

# Backends whose Run-it command this module can render, and the image flags
# their own docker guides give (vllm-torchtpu docs/getting_started/docker.md;
# tpu-inference's install page): TPU devices and shared host memory.
DOCKER = ("sudo docker run --rm --privileged --net=host "
          "-v /dev/shm:/dev/shm --shm-size 150gb")
VLLM_BACKENDS = {"vllm-torchtpu", "tpu-inference"}

# `tunable` keys and the `vllm serve` flag each becomes, in this order.
VLLM_FLAGS = (
    ("tp", "--tensor-parallel-size={}"),
    ("dp", "--data-parallel-size={}"),
    ("ep", {
        True: "--enable-expert-parallel",
        False: None
    }),
    ("api_server_count", "--api-server-count={}"),
    ("kv_cache_dtype", "--kv-cache-dtype={}"),
    ("attention_backend", "--attention-backend={}"),
    ("max_model_len", "--max-model-len={}"),
    ("max_num_batched_tokens", "--max-num-batched-tokens={}"),
    ("max_num_seqs", "--max-num-seqs={}"),
    ("gpu_memory_utilization", "--gpu-memory-utilization={}"),
    ("async_scheduling", {
        True: "--async-scheduling",
        False: "--no-async-scheduling"
    }),
    ("prefix_caching", {
        True: "--enable-prefix-caching",
        False: "--no-enable-prefix-caching"
    }),
)
TUNABLE_KEYS = {k for k, _ in VLLM_FLAGS} | {"args"}
RECOMMENDED = {"default", "throughput", "latency"}
BASES = {"source-designated", "same-commit-ranking", "only-option"}
REQUIRED_KEYS = {"quantization", "args", "env"}

FENCE = re.compile(r"^```(\w*)\n(.*?)^```", re.M | re.S)


def _yaml():
    import yaml  # maintainer tool; the runtime lookup never imports this
    return yaml


def split_page(text: str) -> tuple[dict, str]:
    """A page's frontmatter as a dict, and its body."""
    if text.startswith("<!--"):
        text = text[text.index("-->") + 3:].lstrip("\n")
    if not text.startswith("---\n"):
        raise ValueError("no frontmatter")
    head, body = text[4:].split("\n---\n", 1)
    return _yaml().safe_load(head) or {}, body


def parse_page(text: str) -> tuple[dict, list[dict]]:
    """Frontmatter, and the configs in page order with their blocks."""
    front, body = split_page(text)
    configs: list[dict] = []
    for m in FENCE.finditer(body):
        lang, block = m.group(1), m.group(2)
        if lang == "yaml":
            data = _yaml().safe_load(block)
            if isinstance(data, dict) and "id" in data and "slice" in data:
                configs.append({
                    "config": data,
                    "run_it": None,
                    "workloads": []
                })
            elif isinstance(data, dict) and "workload" in data:
                if not configs:
                    raise ValueError("workload block before any config")
                rest = body[m.end():]
                nxt = FENCE.search(rest)
                region = rest[:nxt.start()] if nxt else rest
                configs[-1]["workloads"].append({
                    "workload": data["workload"],
                    "table": _table(region)
                })
        elif lang == "bash" and configs and not configs[-1]["workloads"] \
                and configs[-1]["run_it"] is None:
            configs[-1]["run_it"] = block.strip()
    return front, configs


def _table(region: str) -> list[dict] | None:
    """The first markdown table in `region`, as rows keyed by header."""
    lines: list[str] = []
    for ln in region.splitlines():
        if ln.strip().startswith("|"):
            lines.append(ln)
        elif lines:
            break  # the first table has ended
    if len(lines) < 3:
        return None
    header = _cells(lines[0])
    return [dict(zip(header, _cells(ln))) for ln in lines[2:]]


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def render_run_it(front: dict, config: dict) -> str:
    """The Run-it command for a complete vLLM config, from its fields.

    Values in the config are raw (one argv token per `args` item, no shell
    quoting); this is the only place they get quoted. A config names its own
    `hf_id` when it runs another checkpoint of the page's model (e.g. an FP8
    variant). A multi-host slice gets the `vllm serve` for the head host of
    a Ray cluster formed across the slice, not a single `docker run`.
    """
    model = front["model"]
    required = config.get("required") or {}
    tunable = config.get("tunable") or {}
    env = dict(required.get("env") or {})
    hosts = (config.get("slice") or {}).get("hosts", 1)
    serve = f"vllm serve {shlex.quote(config.get('hf_id', model['hf_id']))} \\"
    if hosts > 1:
        lines = [
            f"# {hosts} hosts: start a Ray cluster across the slice's hosts, "
            f"all running {config['image']}; then on the head host:"
        ]
        if model.get("gated"):
            lines.append("# HF_TOKEN must be set on every host.")
        lines += [f"export {k}={shlex.quote(str(v))}" for k, v in env.items()]
        lines.append(serve)
    else:
        lines = [DOCKER + " \\"]
        if model.get("gated"):
            lines.append("  -e HF_TOKEN \\")  # passed through from the host
        lines += [f"  -e {k}={shlex.quote(str(v))} \\" for k, v in env.items()]
        lines.append(f"  {config['image']} \\")
        lines.append("  " + serve)
    flags = []
    if required.get("quantization"):
        flags.append(
            f"--quantization={shlex.quote(str(required['quantization']))}")
    for key, fmt in VLLM_FLAGS:
        if key not in tunable:
            continue
        value = tunable[key]
        flag = (fmt.get(value) if isinstance(fmt, dict) else fmt.format(
            shlex.quote(str(value))))
        if flag:
            flags.append(flag)
    flags += [
        shlex.quote(str(a)) for a in list(required.get("args") or []) +
        list(tunable.get("args") or [])
    ]
    flags.append("--port 8000")
    indent = "  " if hosts > 1 else "    "
    lines += [f"{indent}{f} \\" for f in flags[:-1]] + [f"{indent}{flags[-1]}"]
    return "\n".join(lines)


def _number(cell: str) -> float | None:
    cell = cell.replace(",", "").strip()
    try:
        return float(cell)
    except ValueError:
        return None


def check_config(front: dict, item: dict) -> list[str]:
    cfg = item["config"]
    where = f"config {cfg.get('id', '?')}"
    errs = [f"{where}: missing `{k}`" for k in CONFIG_KEYS if k not in cfg]
    if errs:
        return errs
    sl = cfg["slice"]
    chip = CHIPS.get(sl.get("chip_gen"))
    if chip is None:
        errs.append(f"{where}: unknown chip_gen {sl.get('chip_gen')!r}")
    else:
        chips = sl.get("chips")
        dims = [
            int(d) for d in str(sl.get("topology", "")).split("x")
            if d.isdigit()
        ]
        if not dims or math.prod(dims) != chips:
            errs.append(f"{where}: topology {sl.get('topology')} is not "
                        f"{chips} chips")
        if sl.get("devices") != chips * chip["devices_per_chip"]:
            errs.append(f"{where}: devices should be "
                        f"{chips * chip['devices_per_chip']}")
        if sl.get("hosts", 0) < math.ceil(chips / chip["chips_per_host"]):
            errs.append(f"{where}: {chips} chips need at least "
                        f"{math.ceil(chips / chip['chips_per_host'])} hosts")
    src = cfg["source"]
    if src.get("kind") not in SOURCE_KINDS:
        errs.append(f"{where}: source kind {src.get('kind')!r}")
    elif src["kind"] == "third-party-benchmark":
        if not (src.get("url") and src.get("retrieved")):
            errs.append(f"{where}: a third-party source needs url and "
                        "retrieved")
    elif not (src.get("repo") and src.get("sha")):
        errs.append(f"{where}: source needs repo and sha")
    if cfg["verification_state"] not in VERIFICATION:
        errs.append(f"{where}: verification_state "
                    f"{cfg['verification_state']!r}")
    if cfg["runnable_as_written"] not in RUNNABLE:
        errs.append(f"{where}: runnable_as_written "
                    f"{cfg['runnable_as_written']!r}")
    elif cfg["runnable_as_written"] != "yes" and not cfg.get("reason"):
        errs.append(f"{where}: runnable_as_written "
                    f"{cfg['runnable_as_written']} needs a reason")
    if cfg["completeness"] not in COMPLETENESS:
        errs.append(f"{where}: completeness {cfg['completeness']!r}")
    elif cfg["completeness"] == "full":
        for key in ("image", "required", "tunable"):
            if key not in cfg:
                errs.append(f"{where}: a full config needs `{key}`")
        extra = set(cfg.get("tunable") or {}) - TUNABLE_KEYS
        extra |= set(cfg.get("required") or {}) - REQUIRED_KEYS
        if extra:
            errs.append(f"{where}: unknown settings {sorted(extra)}; put "
                        "other flags in `args`")
        if cfg["backend"] not in VLLM_BACKENDS:
            errs.append(f"{where}: no Run-it renderer for backend "
                        f"{cfg['backend']}; mark it partial")
        elif not errs:
            want = render_run_it(front, cfg)
            if item["run_it"] != want:
                errs.append(f"{where}: Run-it block is missing or stale; "
                            f"it should read:\n{want}")
    else:
        if not cfg.get("missing"):
            errs.append(f"{where}: a partial config lists `missing`")
        if item["run_it"] is not None:
            errs.append(f"{where}: a partial config has no Run-it block")
    errs += _check_values(where, cfg)
    errs += _check_fit(where, cfg, item["workloads"])
    rec = cfg.get("recommended_for") or []
    if set(rec) - RECOMMENDED:
        errs.append(f"{where}: recommended_for takes {sorted(RECOMMENDED)}")
    if rec and cfg.get("basis") not in BASES:
        errs.append(f"{where}: recommended_for needs a basis from "
                    f"{sorted(BASES)}")
    if rec and not cfg.get("basis_detail"):
        errs.append(f"{where}: recommended_for needs a basis_detail saying "
                    "what the basis is")
    if rec and cfg.get("completeness") != "full":
        errs.append(f"{where}: only a full config can be recommended")
    for w in item["workloads"]:
        wl = w["workload"] or {}
        errs += [
            f"{where}: workload missing `{k}`" for k in WORKLOAD_KEYS
            if k not in wl
        ]
        if "concurrency" not in wl and "request_rate" not in wl:
            errs.append(f"{where}: workload needs concurrency or "
                        "request_rate")
        errs += _check_table(where, w["table"], sl.get("chips"))
    return errs


def _check_values(where: str, cfg: dict) -> list[str]:
    """Values are raw: no shell quotes around args items or env values."""
    errs = []
    for sec in ("required", "tunable"):
        block = cfg.get(sec) or {}
        for a in block.get("args") or []:
            a = str(a)
            if a and (a[0] in "'\"" or a[-1] in "'\""):
                errs.append(f"{where}: {sec}.args item {a[:40]!r} is shell-"
                            "quoted; store the raw token")
        for k, v in (block.get("env") or {}).items():
            v = str(v)
            if len(v) >= 2 and v[0] in "'\"" and v[-1] == v[0]:
                errs.append(f"{where}: env {k} is shell-quoted; store the "
                            "raw value")
    return errs


def _check_fit(where: str, cfg: dict, workloads: list[dict]) -> list[str]:
    """TP x DP fits the slice, and max_model_len holds every workload."""
    errs = []
    tunable = cfg.get("tunable") or {}
    devices = (cfg.get("slice") or {}).get("devices")
    tp, dp = tunable.get("tp", 1), tunable.get("dp", 1)
    if isinstance(tp, int) and isinstance(dp, int) and devices \
            and tp * dp > devices:
        errs.append(f"{where}: TP {tp} x DP {dp} exceeds {devices} devices")
    mml = tunable.get("max_model_len")
    for w in workloads:
        wl = w["workload"] or {}
        isl, osl = wl.get("isl"), wl.get("osl")
        isl = max(isl) if isinstance(isl, list) else isl
        if isinstance(mml, int) and isinstance(isl, int) \
                and isinstance(osl, int) and isl + osl > mml:
            errs.append(f"{where}: max_model_len {mml} < ISL {isl} + OSL "
                        f"{osl}")
    return errs


def _check_table(where: str, table: list[dict] | None,
                 chips: int | None) -> list[str]:
    """A performance table names its slice's chip count, and its per-chip
    columns are the slice totals over the chips. It reports output tok/s
    (`Output tok/s (N chips)` + `Per chip`), total tok/s (`Total tok/s (N
    chips)` + `Total per chip`, or `Total tok/s per chip`), or both."""
    if not table:
        return [f"{where}: a workload block is not followed by a table"]
    header = list(table[0])
    pairs = [(h, per) for h, per in (
        (next((h for h in header if h.startswith("Output tok/s (")), None),
         "Per chip"),
        (next((h for h in header if h.startswith("Total tok/s (")), None),
         "Total per chip"),
    ) if h]
    if not pairs and "Total tok/s per chip" not in header:
        return [
            f"{where}: the table needs `Output tok/s (N chips)` + `Per chip`"
            " or a total tok/s column"
        ]
    errs = []
    for col, per in pairs:
        m = re.search(r"\((\d+) chips?\)", col)
        if not m or int(m.group(1)) != chips:
            errs.append(f"{where}: `{col}` should name {chips} chips")
            continue
        if per not in header:
            errs.append(f"{where}: `{col}` needs a `{per}` column")
            continue
        for row in table:
            t, p = _number(row[col]), _number(row[per])
            if t is None and p is None:
                continue
            if t is None or p is None or abs(t / chips - p) > 1:
                errs.append(f"{where}: {per.lower()} {row[per]} is not "
                            f"{row[col]} / {chips}")
    return errs


def check_page(path: pathlib.Path) -> list[str]:
    try:
        front, configs = parse_page(path.read_text())
    except ValueError as e:
        return [f"{path.name}: {e}"]
    errs = [f"missing frontmatter `{k}`" for k in FRONT_KEYS if k not in front]
    errs += [
        f"missing model `{k}`" for k in MODEL_KEYS
        if k not in (front.get("model") or {})
    ]
    if front.get("keyword") != path.stem:
        errs.append(f"keyword should be {path.stem}")
    if not configs:
        errs.append("no configs")
    ids = [c["config"].get("id") for c in configs]
    if len(ids) != len(set(ids)):
        errs.append("config ids repeat")
    for item in configs:
        errs += check_config(front, item)
    defaults: dict[tuple, list[str]] = {}
    for item in configs:
        cfg = item["config"]
        if "default" in (cfg.get("recommended_for") or []):
            sl = cfg.get("slice") or {}
            key = (cfg.get("hf_id", (front.get("model") or {}).get("hf_id")),
                   sl.get("chip_gen"), sl.get("topology"), cfg.get("backend"))
            defaults.setdefault(key, []).append(cfg.get("id"))
    errs += [
        f"more than one default for {key}: {ids}"
        for key, ids in defaults.items() if len(ids) > 1
    ]
    return [f"{path.name}: {e}" for e in errs]


def _describe(arch: dict) -> tuple[str, str, str, str]:
    """Kind, attention, special blocks and size for the index table."""
    moe = arch.get("moe")
    kind = "dense"
    if arch.get("kind") == "moe" and moe:
        kind = f"MoE, {moe['experts']} experts, top-{moe['per_token']}"
        if moe.get("shared_expert"):
            kind += ", shared expert"
    att = arch.get("attention") or {}
    attention = (f"{att.get('type', '?').upper()} {att.get('q_heads')}/"
                 f"{att.get('kv_heads')}, head {att.get('head_dim')}")
    if att.get("sliding_window"):
        attention += f", sliding window {att['sliding_window']}"
    mix = arch.get("layer_mix")
    if mix:
        attention += "; " + ", ".join(f"{n} {k.replace('_', ' ')}"
                                      for k, n in mix.items())
    special = ", ".join(s.replace("_", " ") for s in arch.get("special", []))
    params = arch.get("params") or {}
    size = str(params.get("total", "?"))
    if params.get("active"):
        size += f" total / {params['active']} active"
    quant = (arch.get("quant") or {}).get("method")
    if quant:
        size += f"; {quant}"
    return kind, attention, special or "none", size


def _coverage(configs: list[dict]) -> str:
    seen: dict[str, set] = {}
    for item in configs:
        cfg = item["config"]
        sl = cfg.get("slice") or {}
        hosts = sl.get("hosts", 1)
        key = (
            f"{sl.get('chip_gen')} {sl.get('topology')} "
            f"({sl.get('chips')} chip{'' if sl.get('chips') == 1 else 's'}" +
            (f", {hosts} hosts" if hosts > 1 else "") + ")")
        seen.setdefault(key, set()).add(cfg.get("backend"))
    return "; ".join(f"{k}: {', '.join(sorted(v))}"
                     for k, v in sorted(seen.items()))


def render_index() -> str:
    rows = []
    for path in sorted(PAGE_DIR.glob(MODEL_PAGE_GLOB)):
        front, configs = parse_page(path.read_text())
        kind, attention, special, size = _describe(front["architecture"])
        rows.append(f"| `{front['model']['hf_id']}` | {kind} | {attention} "
                    f"| {special} | {size} | {_coverage(configs)} "
                    f"| `index.py get {path.stem}` |")
    return LICENSE_HEADER + """---
entry: golden-configs
keyword: golden-configs
url: not applicable -- generated from the golden-config-* pages
authority: first-party-verified
generator: package/scripts/tpu-knowledge-base/golden_configs.py render-index
---

# Golden Configs: model index

Published serving configs for models on TPU, one page per model. This table
is generated from those pages; edit the model pages, not this one.

Use it to find a model's page, or similar models when yours has none. Which
traits matter depends on the problem: head counts for TP layouts, MoE and
expert counts for EP, weight size for how many chips, special blocks
(linear attention, sliding window, vision, MTP) for kernel and backend
support. A config is a starting point, not a guarantee: check its source,
image and caveats on the model page, and measure on your own deployment.

| Model | Kind | Attention | Special blocks | Size | Configs on | Page |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
""" + "\n".join(rows) + "\n"


def check_all() -> list[str]:
    import json
    errs = []
    pages = sorted(PAGE_DIR.glob(MODEL_PAGE_GLOB))
    for path in pages:
        errs += check_page(path)
    if not INDEX_PAGE.exists():
        errs.append("golden-configs.md is missing; run render-index")
    elif INDEX_PAGE.read_text() != render_index():
        errs.append("golden-configs.md is stale; run render-index")
    rows = [
        json.loads(ln) for ln in TABLE.read_text().splitlines() if ln.strip()
    ] if TABLE.exists() else []
    by_page = {}
    for row in rows:
        by_page.setdefault(row.get("page"), []).append(row)
    for path in pages + [INDEX_PAGE]:
        found = by_page.get(path.name, [])
        if len(found) != 1:
            errs.append(f"{path.name}: needs exactly one row in "
                        f"{TABLE.name}, has {len(found)}")
        elif path.stem not in found[0].get("keywords", []):
            errs.append(f"{path.name}: its row lacks keyword {path.stem}")
    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("check", "render-index"))
    args = ap.parse_args(argv)
    if args.command == "render-index":
        INDEX_PAGE.write_text(render_index())
        print(f"wrote {INDEX_PAGE}")
        return 0
    errs = check_all()
    for e in errs:
        print(e)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())

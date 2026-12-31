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
"""Golden Config pages: parse, check, build the model index, and select.

A model page, `pages/golden-config-<slug>.md`, is the only copy of its
facts. Its frontmatter holds the model and its architecture; each config is
a fenced `yaml` block with `id` and `slice`, followed, for complete configs,
by a `bash` Run-it block this module renders from the config, and then by
one or more `workload` blocks, each followed by its performance table.

The model pages are also the model registry: `model` names the family, and
optionally the model's `aliases` (other Hugging Face ids and names),
`version`, `size` and `release_date`. `size` is the nominal size in the
model's name (`31B`, `397B-A17B`), not the parameter count in
`architecture`. Any other `model` key is an error. A page with no configs
is valid; it registers a model that has no golden config yet. `models()`
reads the registry. A config block may carry a `scope` tag
(`schemas/kb-scope.json`) so an evaluation can remove it; it never reaches a
command or engine args.

Only the model index, `pages/golden-configs.md`, is generated, from the
model pages' frontmatter and config slices.

A config block's shape is `schemas/golden-config.json`, which `check`
validates every block against; what `select` writes is
`schemas/golden-config-selection.json`. Change a field in the schema, this
module and the pages together.

    golden_configs.py check            # every model page and the index
    golden_configs.py render-index     # rewrite pages/golden-configs.md
    golden_configs.py select --model zai-org/GLM-5.2-FP8 --accelerator tpu7x \\
        --devices 16 --hosts 2 --engine vllm --points 8192:1024:8 \\
        [--objective latency|throughput] [--image <ref>] [--out <file>]

`check` and `render-index` are maintainer commands; `render-index` writes
only the index page. `select` only reads: it picks the config a deployment
starts from (the one the page recommends for the request) and writes one
JSON object, with `match` `exact`, `different_image`, `compatible` or `none`.
"""
if __name__ == '__main__':
    import contextlib as _c, os as _o, pathlib as _p, sys as _s
    if _o.environ.get('TPU_AGENT_SUITE_VENV_ACTIVE') != '1' and _o.environ.get('TPU_AGENT_SUITE_SKIP_AUTO_VENV') != '1':
        with _c.suppress(OSError):
            for _d in _p.Path(__file__).resolve().parents:
                if (_d / 'tpu-agent-suite-build.json').is_file() and (_d / 'framework' / 'plugin_env.py').is_file():
                    _s.path[:0] = [] if str(_d) in _s.path else [str(_d)]
                    from framework import plugin_env as _p_env; _p_env.maybe_reexec_in_host_venv(__file__); break

import argparse
import datetime
import functools
import importlib.util
import json
import math
import os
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
# One config block's shape, and what `select` writes: the contracts between
# the pages, this module and the onboarding agent that reads its output.
SCHEMA = PACKAGE_DIR / "schemas" / "golden-config.json"
SELECTION_SCHEMA = PACKAGE_DIR / "schemas" / "golden-config-selection.json"


@functools.cache
def _catalog():
    """catalog.py, loaded only by `check`: `select` ships to agents that
    carry this file without the rest of the knowledge base."""
    spec = importlib.util.spec_from_file_location("kb_catalog",
                                                  HERE / "catalog.py")
    catalog = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(catalog)
    return catalog


def scope_errors(scope, where: str = "scope") -> list[str]:
    """What is wrong with a `scope` tag (`catalog.scope_errors`)."""
    return _catalog().scope_errors(scope, where)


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

FRONT_KEYS = ("entry", "keyword", "url", "authority", "retrieved",
              "source_updated", "generator", "model", "architecture")
MODEL_KEYS = ("hf_id", "hf_revision", "family", "license", "gated")
# Optional `model` keys: the registry's names and facts for the model; a
# `model` key in neither tuple is an error.
MODEL_OPTIONAL = ("aliases", "version", "size", "release_date")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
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
# Recommendations that may repeat within a model, checkpoint, slice and
# backend when each names the workloads it is for (`recommended_workloads`).
OBJECTIVES = {"throughput", "latency"}
# A recommended workload: the concurrencies it is recommended at, and
# optionally the ISL and OSL (absent: any) and a dataset name (for readers).
WORKLOAD_FIELDS = {"isl", "osl", "concurrency", "dataset"}

FENCE = re.compile(r"^```(\w*)\n(.*?)^```", re.M | re.S)


def _yaml():
    import yaml  # pyyaml: a host dependency of the agents that run select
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


def _validate_instance():
    """framework's JSON Schema validator: the package's own framework in a
    build, the repository's in the repository."""
    for root in (PACKAGE_DIR, PACKAGE_DIR.parent):
        if (root / "framework").is_dir():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            break
    from framework import utils  # pylint: disable=import-outside-toplevel
    return utils.validate_instance


def schema_errors(instance: dict, schema: pathlib.Path = SCHEMA) -> list[str]:
    """`instance`'s errors against `schema`; YAML dates count as ISO
    strings."""
    data = json.loads(json.dumps(instance, default=str))
    return _validate_instance()(data, json.loads(schema.read_text()))


def check_config(front: dict, item: dict) -> list[str]:
    """One config block: its shape (SCHEMA), then the rules across fields."""
    cfg = item["config"]
    where = f"config {cfg.get('id', '?')}"
    errs = [
        f"{where}: {e}" + ("; put other flags in `args`" if re.match(
            r"\$/(tunable|required)/[^/]+: additional property", e) else "")
        for e in schema_errors(cfg)
    ]
    if errs:
        return errs
    if "scope" in cfg:
        errs += scope_errors(cfg["scope"], f"{where}: scope")
        family = (front.get("model") or {}).get("family")
        stated = (cfg["scope"].get("model_family") if isinstance(
            cfg["scope"], dict) else None)
        if stated and family and str(stated) != str(family):
            errs.append(f"{where}: scope model_family {stated!r} is not the "
                        f"page's family {family!r}")
    sl = cfg["slice"]
    chip = CHIPS.get(sl["chip_gen"])
    # The schema's chip_gen enum is CHIPS (ContractTest), so this only fires
    # if the two drift apart.
    if chip is None:
        errs.append(f"{where}: no devices-per-chip entry for chip_gen "
                    f"{sl['chip_gen']!r} in CHIPS")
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
    if src["kind"] == "third-party-benchmark":
        if not (src.get("url") and src.get("retrieved")):
            errs.append(f"{where}: a third-party source needs url and "
                        "retrieved")
    elif not (src.get("repo") and src.get("sha")):
        errs.append(f"{where}: source needs repo and sha")
    if cfg["runnable_as_written"] != "yes" and not cfg.get("reason"):
        errs.append(f"{where}: runnable_as_written "
                    f"{cfg['runnable_as_written']} needs a reason")
    if cfg["completeness"] == "full":
        for key in ("image", "required", "tunable"):
            if key not in cfg:
                errs.append(f"{where}: a full config needs `{key}`")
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
    if rec and not (cfg.get("basis") and cfg.get("basis_detail")):
        errs.append(f"{where}: recommended_for needs a basis and a "
                    "basis_detail saying what the basis is")
    if rec and cfg.get("completeness") != "full":
        errs.append(f"{where}: only a full config can be recommended")
    rw = cfg.get("recommended_workloads")
    if rw is not None:
        errs += _workload_errors(where, rw)
        if not set(rec) & OBJECTIVES:
            errs.append(f"{where}: recommended_workloads needs a "
                        "latency or throughput recommendation")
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
    errs += model_errors(front.get("model") or {})
    ids = [c["config"].get("id") for c in configs]
    if len(ids) != len(set(ids)):
        errs.append("config ids repeat")
    for item in configs:
        errs += check_config(front, item)
    tagged: dict[tuple, list[dict]] = {}
    for item in configs:
        cfg = item["config"]
        for tag in cfg.get("recommended_for") or []:
            tagged.setdefault((tag, _group(front, cfg)), []).append(cfg)
    for (tag, key), cfgs in tagged.items():
        if len(cfgs) < 2:
            continue
        ids = [c.get("id") for c in cfgs]
        if tag not in OBJECTIVES:
            errs.append(f"more than one {tag} for {key}: {ids}")
            continue
        if not all(
                c.get("recommended_workloads")
                and not _workload_errors("", c["recommended_workloads"])
                for c in cfgs):
            errs.append(f"more than one {tag} for {key}: {ids}; give each "
                        "its recommended_workloads")
            continue
        for i, a in enumerate(cfgs):
            for b in cfgs[i + 1:]:
                shared = _shared_points(a["recommended_workloads"],
                                        b["recommended_workloads"])
                if shared:
                    errs.append(f"{tag} recommended_workloads of {a['id']} "
                                f"and {b['id']} share {shared}")
    return [f"{path.name}: {e}" for e in errs]


def model_errors(model: dict) -> list[str]:
    """The optional registry keys of a page's `model`, when present."""
    errs = [
        f"unknown model key `{k}`" for k in model
        if k not in MODEL_KEYS + MODEL_OPTIONAL
    ]
    if "aliases" in model:
        aliases = model["aliases"]
        if not (isinstance(aliases, list)
                and all(isinstance(a, str) and a.strip() for a in aliases)):
            errs.append("model `aliases` is a list of names")
        elif len(
            {a.lower()
             for a in aliases}) != len(aliases) or str(
                 model.get("hf_id")).lower() in {a.lower()
                                                 for a in aliases}:
            errs.append("model `aliases` repeat a name or the hf_id")
    for key in ("version", "size"):
        if key in model and not (isinstance(model[key], str)
                                 and model[key].strip()):
            errs.append(f"model `{key}` is a string; quote it")
    if "release_date" in model and _date(model["release_date"]) is None:
        errs.append("model `release_date` is a date, YYYY-MM-DD")
    return errs


def _date(value) -> str | None:
    """A YYYY-MM-DD date as written (YAML reads an unquoted one as a date),
    or None; a timestamp is not a date."""
    if isinstance(value,
                  datetime.date) and not isinstance(value, datetime.datetime):
        return value.isoformat()
    if isinstance(value, str) and DATE.match(value):
        try:
            return datetime.date.fromisoformat(value).isoformat()
        except ValueError:
            return None
    return None


def models(page_dir: pathlib.Path | None = None) -> dict[str, list[dict]]:
    """The model registry: family -> its models, from the model pages.

    Each model is {page, hf_id, aliases, version, size, release_date,
    config_ids}; an absent key is None (aliases and config_ids: empty).
    `aliases` holds the page's other names for the model and any other
    checkpoint its configs name, never the hf_id itself. A page with no
    `family` is left out; `check` reports it.
    """
    out: dict[str, list[dict]] = {}
    for path in sorted((page_dir or PAGE_DIR).glob(MODEL_PAGE_GLOB)):
        front, configs = parse_page(path.read_text())
        model = front.get("model") or {}
        if not model.get("family"):
            continue  # check_page reports it; the registry can't place it
        hf_id = model.get("hf_id")
        aliases = list(model.get("aliases") or [])
        for item in configs:
            other = item["config"].get("hf_id")
            if other and other != hf_id and other not in aliases:
                aliases.append(other)
        out.setdefault(str(model.get("family")), []).append({
            "page":
            path.stem,
            "hf_id":
            hf_id,
            "aliases":
            aliases,
            "version":
            model.get("version"),
            "size":
            model.get("size"),
            "release_date":
            _date(model.get("release_date")),
            "config_ids": [c["config"].get("id") for c in configs],
        })
    return out


def _group(front: dict, cfg: dict) -> tuple:
    """The model checkpoint, slice and backend a recommendation is for."""
    sl = cfg.get("slice") or {}
    return (cfg.get("hf_id", (front.get("model") or {}).get("hf_id")),
            sl.get("chip_gen"), sl.get("topology"), cfg.get("backend"))


def _posint(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 1


def _workload_errors(where: str, rw) -> list[str]:
    """`recommended_workloads`: a list of {isl, osl, concurrency, dataset},
    each with the concurrencies it is recommended at."""
    if not isinstance(rw, list) or not rw:
        return [
            f"{where}: recommended_workloads is a list of "
            "{isl, osl, concurrency: [...]}"
        ]
    errs = []
    for w in rw:
        if not isinstance(w, dict):
            errs.append(f"{where}: a recommended workload is a mapping")
            continue
        extra = set(w) - WORKLOAD_FIELDS
        if extra:
            errs.append(f"{where}: a recommended workload takes "
                        f"{sorted(WORKLOAD_FIELDS)}, not {sorted(extra)}")
        conc = w.get("concurrency")
        if not (isinstance(conc, list) and conc
                and all(_posint(x)
                        for x in conc) and len(set(conc)) == len(conc)):
            errs.append(f"{where}: a recommended workload lists its "
                        "concurrency values, whole numbers from 1, each once")
        for k in ("isl", "osl"):
            if k in w and not _posint(w[k]):
                errs.append(f"{where}: a recommended workload's {k} is a "
                            "whole number")
    return errs


def _shared_points(a: list[dict], b: list[dict]) -> list[str]:
    """Points two configs' recommended workloads both claim. An absent ISL
    or OSL matches any."""
    out = []
    for wa in a:
        for wb in b:
            if any(k in wa and k in wb and wa[k] != wb[k]
                   for k in ("isl", "osl")):
                continue
            for c in sorted(set(wa["concurrency"]) & set(wb["concurrency"])):
                lens = "/".join(
                    str(wa.get(k, wb.get(k, "any"))) for k in ("isl", "osl"))
                out.append(f"{lens} concurrency {c}")
    return out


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
    glob = arch.get("global_attention")
    if glob:
        attention += (f"; global KV {glob.get('kv_heads')}, head"
                      f" {glob.get('head_dim')}")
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
        kind, attention, special, size = _describe(
            front.get("architecture") or {})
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
    errs += row_scope_errors()
    return errs


def row_scope_errors(rows: list[dict] | None = None) -> list[str]:
    """The `scope` tags and `generic` replacements on every index row (or
    `rows`): each against the schema, and no generic keyword another row
    lists."""
    catalog = _catalog()
    rows = catalog.rows() if rows is None else rows
    errs = []
    for row in rows:
        if "scope" in row and "generic" not in row:
            errs += scope_errors(row["scope"], f"row {row.get('id')}: scope")
        errs += [f"row {e}" for e in catalog.generic_errors(row)]
    errs += [f"row {e}" for e in catalog.generic_keyword_errors(rows)]
    return errs


# --- select ---------------------------------------------------------------

# Onboarding's engine names, to the page backend each deploys.
ENGINE_BACKENDS = {"vllm": "vllm-torchtpu"}
# Env and engine args the deployment owns -- where weights, caches and logs
# go, and how the hosts find each other -- which a page's Run-it sets for a
# bare host but a deployment sets for itself.
DEPLOYMENT_ENV = re.compile(
    r"^(HF_HOME|TMPDIR|VLLM_CACHE_ROOT|TPU_MULTIHOST_BACKEND|TPU_PROCESS_\w+|"
    r"TPU_ACCELERATOR_TYPE|TPU_SKIP_MDS_QUERY|PJRT_DEVICE|VLLM_TARGET_DEVICE|"
    r"PYTHONUNBUFFERED|RAY_\w+|VLLM_TORCH_COMPILE_CACHE_DIR|VLLM_XLA_CACHE_PATH|"
    r"XLA_CACHE_DIR|\w+_CACHE_(DIR|PATH|ROOT))$")
DEPLOYMENT_ARGS = {
    "host", "port", "download_dir", "served_model_name", "tokenizer"
}
# `tunable` keys whose engine argument has another name.
ENGINE_ARG = {
    "tp": "tensor_parallel_size",
    "dp": "data_parallel_size",
    "ep": "enable_expert_parallel",
    "prefix_caching": "enable_prefix_caching"
}
# With no recommendation on the page, the strongest evidence first.
EVIDENCE = {
    "suite-measurement": 0,
    "ci-baseline": 1,
    "published-recipe": 2,
    "third-party-benchmark": 3
}

# Accelerator spellings to the generation the pages use, as
# framework/compute/drivers/probe.py's `_ALIASES` has them (GKE machine types,
# marketing names), plus `ironwood`. Matched after dropping `-` and `_`.
_GENERATION_ALIASES = {
    "v4": ("v4", "ct4p"),
    "v5e": ("v5e", "v5lite", "ct5lp", "ct5e"),
    "v5p": ("v5p", "ct5p"),
    "v6e": ("v6e", "v6", "ct6e", "trillium"),
    "tpu7x": ("tpu7x", "tpu7", "v7", "7x", "ironwood"),
}


def normalize_accelerator(name: str) -> str:
    """`v7x`, `tpu7x`, `tpu7x-standard-4t`, `ironwood` -> `tpu7x`; `v6e-8`,
    `ct6e-standard-4t`, `trillium` -> `v6e`; `v5litepod-8`, `ct5lp-*` -> `v5e`;
    `ct5p-*` -> `v5p`; `ct4p-*` -> `v4`. Another name is returned lowercased,
    and matches no page."""
    low = name.strip().lower()
    squashed = low.replace("-", "").replace("_", "")
    for gen, aliases in _GENERATION_ALIASES.items():
        if any(a in squashed for a in aliases):
            return gen
    return low


def _flag(token: str) -> tuple[str | None, object]:
    """`--max-logprobs=0` -> ("max_logprobs", "0"); `--no-x` -> ("x", False).

    A value stays the string the page gives, as the command line would pass
    it, except a JSON object or array (`--speculative-config={...}`), which
    is parsed so the manifest holds it as an object."""
    token = str(token)
    if not token.startswith("--"):
        return None, None
    name, eq, value = token[2:].partition("=")
    if not eq and " " in name:  # tolerate "--flag value" in one item
        name, _, value = name.partition(" ")
        eq = "="
    key = name.replace("-", "_")
    if not eq:
        return (key[3:], False) if key.startswith("no_") else (key, True)
    if value.lstrip()[:1] in ("{", "["):
        try:
            return key, json.loads(value)
        except ValueError:
            pass
    return key, value


def engine_args(cfg: dict) -> dict:
    """A config's engine arguments, keyed by vLLM's argument names."""
    required = cfg.get("required") or {}
    tunable = cfg.get("tunable") or {}
    out: dict = {}
    if required.get("quantization"):
        out["quantization"] = required["quantization"]
    for key, value in tunable.items():
        if key != "args":
            out[ENGINE_ARG.get(key, key)] = value
    typed = set(out)
    for token in list(required.get("args") or []) + list(
            tunable.get("args") or []):
        key, value = _flag(token)
        # An args token that repeats a `tunable` key (a source command that
        # passes a flag twice) keeps `tunable`'s typed value.
        if key and key not in DEPLOYMENT_ARGS and key not in typed:
            out[key] = value
    if cfg.get("completeness") == "full":
        out.setdefault("tensor_parallel_size", 1)  # vLLM's default
    return out


def deployment_env(cfg: dict) -> dict:
    """A config's env, less what the deployment sets for itself."""
    env = (cfg.get("required") or {}).get("env") or {}
    return {k: str(v) for k, v in env.items() if not DEPLOYMENT_ENV.match(k)}


def _points(spec: str) -> tuple[int | None, tuple[int, int, int] | None]:
    """`ISL:OSL:C,...` -> (longest ISL + OSL, the highest-concurrency point)."""
    points = []
    for p in (spec or "").split(","):
        parts = p.strip().split(":")
        if len(parts) == 3 and all(x.strip().isdigit() for x in parts):
            point = tuple(int(x) for x in parts)
            if min(point) >= 1:  # as the engine check requires
                points.append(point)
    if not points:
        return None, None
    return (max(i + o for i, o, _ in points), max(points, key=lambda p: p[2]))


# The distance `_fit` gives a recommended workload with no ISL or OSL.
UNKNOWN_LENGTHS = 1000.0


def _fit(cfg: dict, peak: tuple[int, int, int] | None):
    """How close the request's peak point is to a config's recommended
    workloads: (key, workload, concurrency), smaller key closer. ISL, OSL and
    concurrency are compared on a log scale (8 is as near 4 as 16); the
    workload's lengths count before concurrency, and on a tie the higher
    concurrency wins. A config without recommended workloads comes after
    every config that has them."""
    rw = cfg.get("recommended_workloads")
    if peak is None:
        return (0.0, 0.0, 0), None, None
    if not rw or _workload_errors("", rw):
        # Says nothing about the request's workload: after every config whose
        # workloads can be compared, near or not.
        return (2 * UNKNOWN_LENGTHS, 0.0, 0), None, None
    isl, osl, c = peak
    best = None
    for w in rw:
        # A workload that gives no lengths (a trace set) cannot be compared
        # with the request's: it comes after every workload that can.
        wd = sum(
            abs(math.log2(v / w[k])) for k, v in (("isl", isl), ("osl", osl))
            if k in w) if "isl" in w or "osl" in w else UNKNOWN_LENGTHS
        for x in w["concurrency"]:
            key = (round(wd, 6), round(abs(math.log2(c / x)), 6), -x)
            if best is None or key < best[0]:
                best = (key, w, x)
    return best


def _pick(cands: list[dict], objective: str | None,
          peak: tuple[int, int, int] | None) -> tuple[dict, str]:
    """The candidate the page recommends for the request, and why."""

    def rec(c):
        return c["config"].get("recommended_for") or []

    def nearest(cs, why):
        fits = [(_fit(c["config"], peak), c) for c in cs]
        (key, w, x), best = min(fits,
                                key=lambda f: (f[0][0], f[1]["config"]["id"]))
        if w is not None:
            lens = ("/".join(str(w.get(k, "any"))
                             for k in ("isl", "osl")) if "isl" in w
                    or "osl" in w else w.get("dataset", "any workload"))
            why += f" at {lens}, concurrency {x}"
            if key[0] == UNKNOWN_LENGTHS:
                why += (f" (the workload gives no lengths to compare with the "
                        f"request's {peak[0]}/{peak[1]}; concurrency "
                        f"{'matches' if key[1] == 0 else 'is the nearest'})")
            elif key[0] == 0 and key[1] == 0:
                why += " (exact)"
            else:
                why += (f" (nearest to the request's {peak[0]}/{peak[1]}, "
                        f"concurrency {peak[2]})")
        return best, why

    if objective:
        tagged = [c for c in cands if objective in rec(c)]
        if tagged:
            return nearest(tagged, f"recommended for {objective}")
    default = [c for c in cands if "default" in rec(c)]
    if default:
        why = "recommended default"
        if objective:
            why += f" (no config is recommended for {objective})"
        return nearest(default, why)
    tagged = [c for c in cands if rec(c)]
    if tagged:
        best, why = nearest(tagged, "recommended")
        return best, why.replace("recommended",
                                 f"recommended for {', '.join(rec(best))}", 1)
    best = min(cands,
               key=lambda c:
               (c["config"].get("verification_state") != "reproduced",
                EVIDENCE.get((c["config"].get("source") or {}).get("kind"), 9),
                c["config"]["id"]))
    return best, ("no config is recommended; picked by evidence "
                  "(reproduced, then measured, CI baseline, published recipe)")


def _select_page_dir() -> pathlib.Path:
    """$TPU_AGENT_SUITE_KNOWLEDGE_BASE_HOME/pages when it holds model pages
    (the same override preflight_check.py reads for the knowledge base's
    pages), else the package's."""
    home = os.environ.get("TPU_AGENT_SUITE_KNOWLEDGE_BASE_HOME", "")
    if home and any((pathlib.Path(home) / "pages").glob(MODEL_PAGE_GLOB)):
        return pathlib.Path(home) / "pages"
    return PAGE_DIR


def load_configs() -> list[dict]:
    out = []
    for path in sorted(_select_page_dir().glob(MODEL_PAGE_GLOB)):
        front, configs = parse_page(path.read_text())
        for item in configs:
            out.append({
                "page": path.stem,
                "front": front,
                "config": item["config"]
            })
    return out


def select(model: str,
           accelerator: str,
           devices: int,
           hosts: int,
           engine: str,
           points: str = "",
           objective: str | None = None,
           image: str | None = None,
           configs: list[dict] | None = None) -> dict:
    """The golden config a deployment of `model` on this slice starts from.

    Configs of the engine's backend, for this exact checkpoint and chip
    generation, take part. A full one on this slice's devices and hosts
    whose max_model_len holds the request's points is an `exact` match
    (`different_image` when `image` is another image; the config's env
    still comes along, since some of it -- a startup timeout,
    quantize-on-load -- is how the config runs, not its image's tuning).
    Otherwise a config whose TP is known and divides the devices, and whose
    layout does not rely on expert parallelism, gives only that TP
    (`compatible`).
    """
    max_len, peak = _points(points)
    result = {"match": "none", "model": model, "skipped": []}
    backend = ENGINE_BACKENDS.get(engine)
    if backend is None:
        result["reason"] = f"no golden configs for engine {engine}"
        return result
    acc = normalize_accelerator(accelerator)
    exact, compatible = [], []
    for c in configs if configs is not None else load_configs():
        cfg = c["config"]
        ckpt = cfg.get("hf_id") or (c["front"].get("model") or {}).get("hf_id")
        if str(ckpt).lower() != model.strip().lower():
            continue
        sl = cfg.get("slice") or {}
        if cfg.get("backend") != backend or sl.get("chip_gen") != acc:
            continue
        args = engine_args(cfg)
        mml = args.get("max_model_len")
        # What keeps a config from being deployed as it stands; it can still
        # lend its TP (`compatible`), which is all that carries over.
        unusable = None
        if cfg.get("completeness") != "full":
            unusable = "not a full config"
        elif max_len and isinstance(mml, int) and mml < max_len:
            unusable = f"max_model_len {mml} < ISL + OSL {max_len}"
        on_slice = (sl.get("devices") == devices
                    and sl.get("hosts", 1) == hosts)
        if on_slice and unusable is None:
            exact.append(c)
            continue
        why_not_exact = (unusable
                         or f"for {sl.get('topology')} ({sl.get('devices')} "
                         "devices)")
        # `skipped` holds only configs that take no part; one that lends its
        # TP says why it is not exact in the result's `reason`.
        tp = (cfg.get("tunable") or {}).get("tp")
        if tp is None and cfg.get("completeness") == "full":
            tp = 1  # vLLM's default
        if not isinstance(tp, int) or isinstance(tp, bool):
            why_out = "no TP to lend"
        elif args.get("enable_expert_parallel"):
            # Only the TP carries over to another slice, and with EP the TP
            # alone may not hold the experts (TP1 x DP8 + EP keeps 1/8 of
            # them per device; TP1 without EP would keep all of them).
            why_out = ("its layout relies on expert parallelism, which does "
                       "not carry over to another slice")
        elif 0 < tp <= devices and devices % tp == 0:
            compatible.append(dict(c, why_not_exact=why_not_exact, tp=tp))
            continue
        else:
            why_out = (f"slice {sl.get('topology')} and TP {tp} do not fit "
                       f"{devices} devices")
        result["skipped"].append(f"{cfg['id']}: " +
                                 (f"{unusable}; " if unusable else "") +
                                 why_out)
    if not exact and not compatible:
        result["reason"] = (f"no full {backend} config for {model} on {acc} "
                            f"with {devices} devices" +
                            ("; see skipped" if result["skipped"] else ""))
        return result
    chosen, why = _pick(exact or compatible, objective, peak)
    cfg = chosen["config"]
    args = engine_args(cfg)
    result.update({
        "config_id":
        cfg["id"],
        "page":
        chosen["page"],
        "picked_by":
        why,
        "recommended_for":
        cfg.get("recommended_for") or [],
        "basis":
        cfg.get("basis"),
        "basis_detail":
        cfg.get("basis_detail"),
        "candidates": [c["config"]["id"] for c in exact or compatible],
    })
    if not exact:
        result["match"] = "compatible"
        result["reason"] = (f"{cfg['id']} is {chosen['why_not_exact']}; only "
                            "its TP carries over")
        result["deployment"] = {
            "engine_args": {
                "tensor_parallel_size": chosen["tp"]
            }
        }
        return result
    other = bool(image) and not same_image(image, cfg)
    result["match"] = "different_image" if other else "exact"
    result["deployment"] = {
        # The caller's image when given (a mirror of the same digest stays the
        # image the cluster can pull), else the page's.
        "image":
        image or cfg.get("image"),
        "image_digest":
        None if other else cfg.get("image_digest"),
        "image_ref":
        (image if other and "@sha256:" in image else None if other else
         _pinned(image or cfg.get("image"), cfg.get("image_digest"))),
        "engine_args":
        args,
        "env":
        deployment_env(cfg),
    }
    # Tells readers (the eval's golden_config_pickup) that `env` is to be
    # applied in full on either match; files without it predate that.
    result["env_carries_over"] = True
    result["caveats"] = list(cfg.get("measurement_caveats") or [])
    result["runnable_as_written"] = cfg.get("runnable_as_written")
    return result


def _image_parts(ref: str) -> tuple[str, str | None, str | None]:
    """An image reference as (repository, tag, digest), with Docker Hub's
    registry and `library/` spelled one way."""
    ref = ref.strip()
    digest = None
    if "@" in ref:
        ref, digest = ref.split("@", 1)
    repo, tag = ref, None
    head, _, last = ref.rpartition("/")
    if ":" in last:
        name, _, tag = last.rpartition(":")
        repo = f"{head}/{name}" if head else name
    for registry in ("docker.io/", "index.docker.io/",
                     "registry-1.docker.io/"):
        if repo.startswith(registry):
            repo = repo[len(registry):]
    if "/" not in repo:
        repo = f"library/{repo}"
    return repo, tag, digest


def same_image(image: str, cfg: dict) -> bool:
    """Whether `image` names the config's image: by digest when it has one,
    else by repository and tag, however the registry is written."""
    given = _image_parts(image)
    own = _image_parts(cfg.get("image") or "")
    if given[2]:
        return given[2] in (cfg.get("image_digest"), own[2])
    return given[0] == own[0] and (given[1] or "latest") == (own[1]
                                                             or "latest")


def _pinned(image: str | None, digest: str | None) -> str | None:
    """`repo:tag` and `sha256:...` -> `repo@sha256:...`; None without a
    digest."""
    if not image or not digest:
        return None
    if "@" in image:
        return image
    repo, _, tag = image.rpartition(":")
    if not repo or "/" in tag:  # no tag: the colon was a registry port
        repo = image
    return f"{repo}@{digest}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="check every model page and the index")
    sub.add_parser("render-index", help="rewrite pages/golden-configs.md")
    sp = sub.add_parser("select", help="pick the config a deployment uses")
    sp.add_argument("--model", required=True, help="Hugging Face model id")
    sp.add_argument("--accelerator",
                    required=True,
                    help="e.g. tpu7x, v7x, v6e")
    sp.add_argument("--devices", type=int, required=True)
    sp.add_argument("--hosts", type=int, default=1)
    sp.add_argument("--engine", required=True, help="vllm or sglang")
    sp.add_argument("--points", default="", help="ISL:OSL:C,...")
    sp.add_argument("--objective", choices=sorted(OBJECTIVES))
    sp.add_argument("--image",
                    help="the image the deployment runs on, when "
                    "it cannot use the config's")
    sp.add_argument("--out", help="write the JSON here instead of stdout")
    args = ap.parse_args(argv)
    if args.command == "render-index":
        INDEX_PAGE.write_text(render_index())
        print(f"wrote {INDEX_PAGE}")
        return 0
    if args.command == "select":
        res = select(args.model, args.accelerator, args.devices, args.hosts,
                     args.engine, args.points, args.objective, args.image)
        text = json.dumps(res, indent=2) + "\n"
        if args.out:
            out = pathlib.Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text)
            print(f"{res['match']}: {res.get('config_id', res.get('reason'))}")
        else:
            sys.stdout.write(text)
        return 0
    errs = check_all()
    for e in errs:
        print(e)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())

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
"""Generate tpu-pallas instruments from a kernel capture.

    gen_kernel_harness.py --capture <dir> --ops <regex> --out <instruments> \
        [--trace-names NAME ...] [--family paged_attention|generic] \
        [--kv-group 0] [--force]

Reads what kernel_capture.py wrote (registrations, trace-time signatures,
sampled runner steps) and writes, under `--out`:

- capture_cells.json  the cells: per phase, one real captured step, its
                      integer metadata exactly as captured, the op's argument
                      signature for that step's token bucket, and the static
                      kwargs production bound into the op.
- cells.py            loads them; fault injection and invariants in plain
                      Python; build_inputs() makes device arrays (floats are
                      synthesized, seeded; integers are the captured ones).
- incumbent.py        imports the installed plugin function by module and
                      qualname from capture_cells.json and rebinds the captured
                      kwargs: Arm 0 is the served code by construction, never a
                      copy of it.
- bench.py            M1/M2 timing (callables built first, M-sweep slope on a
                      chained carry, custom-call count).
- test_accuracy.py    float64 oracle per family, fault control, catch rates.
- GENERATED.md        provenance: capture manifests and sha256 of every file.

The four runtime `.py` files are copied verbatim from `harness_templates/` and
read op metadata (`module`, `qualname`, `trace_names`, `family`, `kv_shape`)
from `capture_cells.json` at runtime. Whatever the generator cannot know (a KV
pool layout, an argument with no captured source) is a `TODO(tpu-pallas)` that
raises, never a guess. The files implement the protocol kernel_replay_gate.py
runs.

Exit codes: 0 written; 2 usage; 3 the capture holds no call of the ops or
`--ops` matched more than one op; 4 `--out` exists and is not empty (pass
--force).

Standard library only; the generated files need numpy and jax on the target.
"""

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import sys

GENERATOR = "gen_kernel_harness.py"
VERSION = 1
FAMILIES = ("paged_attention", "generic")
TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "harness_templates")
TEMPLATE_FILES = ("cells.py", "incumbent.py", "bench.py", "test_accuracy.py")
# Parameter names, as plugin entry points spell them, for each role the
# paged-attention cells fill from runner metadata.
ROLE_NAMES = {
    "q": ("q", "queries", "query"),
    "kv_lens": ("kv_lens", "seq_lens", "context_lens", "kv_seq_lens"),
    "page_indices": ("page_indices", "block_tables", "block_table",
                     "page_table", "kv_page_indices"),
    "cu_q_lens":
    ("cu_q_lens", "query_start_loc", "cu_seqlens_q", "cu_query_lens"),
    "distribution": ("distribution", "request_distribution"),
    "kv_cache": ("kv_cache", "kv_caches", "kv_pages", "kv_cache_pool"),
}
INT_ROLES = ("kv_lens", "page_indices", "cu_q_lens", "distribution")
FILES = ("capture_cells.json", "cells.py", "incumbent.py", "bench.py",
         "test_accuracy.py")


class CaptureError(Exception):
    """The capture cannot produce instruments for the requested ops."""


# --------------------------------------------------------------------------
# Reading a capture


def _jsonl(path):
    out = []
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    return out


def process_dirs(capture):
    """The per-process directories of a capture (or the capture itself)."""
    dirs = []
    if os.path.isfile(os.path.join(capture, "manifest.json")) or any(
            os.path.isfile(os.path.join(capture, n))
            for n in ("registrations.jsonl", "runner_steps.jsonl")):
        dirs.append(capture)
    for name in sorted(os.listdir(capture)):
        sub = os.path.join(capture, name)
        if os.path.isdir(sub) and (
                os.path.isfile(os.path.join(sub, "manifest.json"))
                or os.path.isfile(os.path.join(sub, "registrations.jsonl"))):
            dirs.append(sub)
    return dirs


def load_capture(capture):
    doc = {
        "dirs": [],
        "manifests": {},
        "registrations": [],
        "signatures": [],
        "steps": [],
    }
    for d in process_dirs(capture):
        rel = os.path.relpath(d, capture)
        doc["dirs"].append(rel)
        manifest = os.path.join(d, "manifest.json")
        if os.path.isfile(manifest):
            with open(manifest, "rb") as f:
                raw = f.read()
            doc["manifests"][rel] = hashlib.sha256(raw).hexdigest()
        for key, name in (("registrations", "registrations.jsonl"),
                          ("signatures", "signatures.jsonl"),
                          ("steps", "runner_steps.jsonl")):
            for record in _jsonl(os.path.join(d, name)):
                record["_dir"] = rel
                doc[key].append(record)
    return doc


def read_blob(capture, record):
    rel = record.get("arrays")
    if not rel:
        return {}
    path = os.path.join(capture, record["_dir"], rel)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f).get("arrays", {})


# --------------------------------------------------------------------------
# Choosing cells


def concrete(dim):
    if isinstance(dim, int):
        return dim
    if isinstance(dim, dict) and isinstance(dim.get("hint"), int):
        return dim["hint"]
    return None


def roles_for(params, args):
    """{role: arg index} by parameter name; the int args left unmapped."""
    roles, names = {}, list(params or [])
    for role, spellings in ROLE_NAMES.items():
        for i, name in enumerate(names[:len(args)]):
            if name in spellings:
                roles[role] = i
                break
    mapped = set(roles.values())
    unmapped = [
        i for i, a in enumerate(args)
        if a.get("kind") == "tensor" and i not in mapped
        and str(a.get("dtype", "")).startswith(("int", "uint"))
    ]
    return roles, unmapped


def leading_tokens(signature):
    for a in signature.get("args", []):
        if a.get("kind") == "tensor" and a.get("shape"):
            return concrete(a["shape"][0])
    return None


def pick_signature(signatures, total_tokens, bucket):
    """The trace-time signature of the step's bucket: exact, else nearest."""
    by_tokens = [(leading_tokens(s), s) for s in signatures]
    by_tokens = [(t, s) for t, s in by_tokens if t is not None]
    if not by_tokens:
        return (signatures[0], "none") if signatures else (None, "none")
    if isinstance(bucket, int):
        for t, s in by_tokens:
            if t == bucket:
                return s, "exact"
    above = sorted(
        (t, i) for i, (t, _) in enumerate(by_tokens) if t >= total_tokens)
    if above:
        return by_tokens[above[0][1]][1], "nearest"
    return max(by_tokens, key=lambda ts: ts[0])[1], "largest"


def choose_steps(steps):
    """{phase cell: step record}: one real captured step per phase."""
    decode = [s for s in steps if s.get("phase") == "decode"]
    prefill = [s for s in steps if s.get("phase") in ("prefill", "mixed")]

    def kv(s, k):
        return s.get("summary", {}).get(k, 0)

    chosen = {}
    if prefill:
        chosen["prefill"] = max(prefill, key=lambda s: kv(s, "total_tokens"))
    if decode:
        chosen["decode_first"] = min(decode, key=lambda s: kv(s, "kv_mean"))
        chosen["decode_last"] = max(decode, key=lambda s: kv(s, "kv_mean"))
        ragged = max(decode, key=lambda s: kv(s, "kv_max") - kv(s, "kv_min"))
        if ragged is not chosen["decode_first"] and (
                ragged is not chosen["decode_last"]):
            chosen["ragged_decode"] = ragged
    return chosen


def _arr(arrays, name):
    a = arrays.get(name)
    return list(a["data"]) if a else None


def paged_metadata(arrays, num_reqs, kv_group):
    """The paged-attention integer metadata of one step, and its sources."""
    meta, sources = {}, {}
    q = _arr(arrays, "query_lens") or []
    kv = _arr(arrays, "runner.seq_lens_cpu")
    if kv is not None:
        kv, sources["kv_lens"] = kv[:num_reqs], "runner.seq_lens_cpu"
    else:
        kv, sources["kv_lens"] = _arr(arrays, "seq_lens"), "seq_lens (derived)"
    if kv is not None:
        meta["kv_lens"] = kv
    cu = _arr(arrays, "runner.query_start_loc_cpu")
    if cu is not None:
        meta["cu_q_lens"] = cu[:num_reqs + 1]
        sources["cu_q_lens"] = "runner.query_start_loc_cpu"
    elif q:
        acc = [0]
        for n in q:
            acc.append(acc[-1] + n)
        meta["cu_q_lens"], sources["cu_q_lens"] = acc, "query_lens (derived)"
    table = arrays.get(f"block_table.g{kv_group}") or arrays.get(
        "runner.block_table_cpu")
    if table and len(table["shape"]) == 2:
        rows, cols = table["shape"]
        data = table["data"]
        meta["page_indices"] = [
            data[r * cols:(r + 1) * cols] for r in range(min(rows, num_reqs))
        ]
        sources["page_indices"] = (f"block_table.g{kv_group}"
                                   if f"block_table.g{kv_group}" in arrays else
                                   "runner.block_table_cpu")
        if isinstance(table.get("block_size"), int):
            meta["block_size"] = table["block_size"]
        if isinstance(table.get("full_columns"), int):
            meta["page_indices_cols"] = table["full_columns"]
    dist = _arr(arrays, "runner._request_distribution_cpu")
    if dist is not None:
        meta["distribution"] = dist
        sources["distribution"] = "runner._request_distribution_cpu"
    elif q:
        decode = 0
        while decode < len(q) and q[decode] == 1:
            decode += 1
        meta["distribution"] = [decode, decode, len(q)]
        sources["distribution"] = ("query_lens (derived; TODO(tpu-pallas):"
                                   " confirm the kernel's distribution"
                                   " semantics)")
    meta["query_lens"] = q
    sources["query_lens"] = "scheduler output"
    return meta, sources


def build_cells(doc, capture, ops_re, family, kv_group):
    regs = [r for r in doc["registrations"] if ops_re.fullmatch(r["op"])]
    if not regs:
        raise CaptureError(
            "no registration of an op matching the pattern;"
            " recorded: " +
            ", ".join(sorted({r["op"]
                              for r in doc["registrations"]}))
            if doc["registrations"] else
            "no registration of an op matching the pattern;"
            " the capture recorded none")
    by_op = {}
    for r in regs:
        by_op.setdefault(r["op"], r)
    sigs = [
        s for s in doc["signatures"]
        if ops_re.fullmatch(s["op"]) and s.get("origin") == "trace"
    ] or [s for s in doc["signatures"] if ops_re.fullmatch(s["op"])]
    if not sigs:
        raise CaptureError("no captured call (trace-time signature) of the"
                           " ops: " + ", ".join(sorted(by_op)))
    matched_ops = sorted({s["op"] for s in sigs})
    if len(matched_ops) > 1:
        raise CaptureError(
            "--ops matched multiple ops (" + ", ".join(matched_ops) +
            "); generate one harness per op with an exact --ops pattern")
    op = matched_ops[0]
    op_sigs = [s for s in sigs if s["op"] == op]
    registration = by_op.get(op) or regs[0]
    cells, todos = [], []
    if family == "paged_attention":
        chosen = choose_steps(doc["steps"])
        if not chosen:
            todos.append("no runner step was captured: the cells carry"
                         " shapes only; integer metadata must be supplied")
        for phase, step in chosen.items():
            arrays = read_blob(capture, step)
            num_reqs = step.get("summary", {}).get("num_reqs", 0)
            meta, sources = paged_metadata(arrays, num_reqs, kv_group)
            signature, match = pick_signature(
                op_sigs,
                step.get("summary", {}).get("total_tokens", 0),
                step.get("bucket"))
            roles, unmapped = roles_for((signature or {}).get("params")
                                        or registration["fn"].get("params"),
                                        (signature or {}).get("args", []))
            for role in INT_ROLES + ("kv_cache", ):
                if role not in roles:
                    todos.append(f"{phase}: no argument named for {role!r}"
                                 " in the op's parameters; map it in"
                                 " capture_cells.json `roles`")
            pool = None
            if "kv_cache" in roles and signature:
                shape = signature["args"][roles["kv_cache"]].get("shape")
                pool = concrete(shape[0]) if shape else None
            cells.append({
                "name":
                phase,
                "phase":
                phase,
                "production":
                phase in ("decode_first", "decode_last", "prefill"),
                "op":
                op,
                "source": {
                    "dir": step["_dir"],
                    "step": step.get("step"),
                    "key": step.get("key"),
                    "summary": step.get("summary", {}),
                },
                "bucket":
                step.get("bucket"),
                "signature":
                signature,
                "signature_match":
                match,
                "roles":
                roles,
                "unmapped_int_args":
                unmapped,
                "pool_pages":
                pool,
                "metadata":
                meta,
                "metadata_sources":
                sources,
            })
    else:
        seen_cell_names = set()
        for i, signature in enumerate(op_sigs):
            roles, unmapped = roles_for(
                signature.get("params") or registration["fn"].get("params"),
                signature.get("args", []))
            base_name = f"bucket_{leading_tokens(signature) or i}"
            name = (base_name if base_name not in seen_cell_names else
                    f"{base_name}_{i}")
            seen_cell_names.add(name)
            cells.append({
                "name": name,
                "phase": "bucket",
                "production": True,
                "op": op,
                "source": {
                    "signature": i
                },
                "bucket": leading_tokens(signature),
                "signature": signature,
                "signature_match": "exact",
                "roles": roles,
                "unmapped_int_args": unmapped,
                "pool_pages": None,
                "metadata": {},
                "metadata_sources": {},
            })
        if any(c["unmapped_int_args"] for c in cells):
            todos.append("generic family: integer arguments have no captured"
                         " source; supply them before the gate")
    for c in cells:
        for i in c["unmapped_int_args"]:
            todos.append(f"{c['name']}: integer argument {i} has no captured"
                         " source")
    return op, registration, cells, sorted(set(todos))


# --------------------------------------------------------------------------
# Writing


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def kv_shape(cells):
    for c in cells:
        i = c["roles"].get("kv_cache")
        if i is not None and c.get("signature"):
            return c["signature"]["args"][i].get("shape")
    return None


def generate(capture,
             ops,
             out,
             trace_names=(),
             family="paged_attention",
             kv_group=0,
             force=False):
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    ops_re = re.compile(ops)
    doc = load_capture(capture)
    if not doc["dirs"]:
        raise CaptureError(f"{capture} holds no kernel capture")
    op, registration, cells, todos = build_cells(doc, capture, ops_re, family,
                                                 kv_group)
    fn = registration["fn"]
    shape = kv_shape(cells)
    if not fn.get("importable"):
        todos.append(f"{fn.get('qualname')} is not importable by qualname;"
                     " write incumbent._target() by hand")
    todos.append("incumbent.identity_overrides: return the tile config the"
                 " heuristic chose; gate G2 is incomplete until it does")
    if family == "paged_attention":
        todos.append("test_accuracy.gather_kv: implement the KV pool layout"
                     f" {json.dumps(shape)}; the oracle raises"
                     " until it does")
    else:
        todos.append(
            f"test_accuracy.oracle: implement the float64 oracle for family"
            f" `{family}`; the oracle raises until it does")
    if os.path.isdir(out) and os.listdir(out) and not force:
        raise FileExistsError(out)
    os.makedirs(out, exist_ok=True)
    keywords = fn.get("keywords", {})
    for c in cells:
        c["keywords"] = {
            k: v
            for k, v in keywords.items()
            if isinstance(v, (int, float, str, bool, type(None)))
        }
    data = {
        "generator": GENERATOR,
        "version": VERSION,
        "family": family,
        "op": op,
        "registration": registration,
        "trace_names": list(trace_names),
        "kv_shape": shape,
        "cells": cells,
        "todos": todos,
    }
    with open(os.path.join(out, "capture_cells.json"), "w",
              encoding="utf-8") as f:
        json.dump(data, f, indent=1, default=str)
        f.write("\n")
    for name in TEMPLATE_FILES:
        shutil.copyfile(os.path.join(TEMPLATES_DIR, name),
                        os.path.join(out, name))
    write_generated_md(out, capture, doc, op, fn, cells, todos, trace_names,
                       family)
    return {
        "op": op,
        "cells": [c["name"] for c in cells],
        "todos": todos,
    }


def write_generated_md(out, capture, doc, op, fn, cells, todos, trace_names,
                       family):
    lines = [
        "# GENERATED instruments", "",
        f"Generated by `{GENERATOR}` v{VERSION} from the capture at"
        f" `{os.path.abspath(capture)}`, family `{family}`.", "",
        f"- op: `{op}`",
        f"- incumbent: `{fn.get('module')}:{fn.get('qualname')}` imported"
        " from the installed plugin, with the captured static kwargs.",
        "- integer metadata: verbatim from the runner steps named below.",
        "- floats: synthesized, seeded normal(0, 0.5). The KV pool is zeros"
        " except the referenced pages.", "", "## Capture manifests (sha256)",
        ""
    ]
    for rel in doc["dirs"]:
        lines.append(f"- `{rel}`: {doc['manifests'].get(rel, 'no manifest')}")
    lines += [
        "", "## Cells", "",
        "| cell | step | bucket | signature | reqs | kv min/max |",
        "| --- | --- | --- | --- | --- | --- |"
    ]
    for c in cells:
        s = c["source"].get("summary", {})
        lines.append(f"| {c['name']} | {c['source'].get('step')} |"
                     f" {c['bucket']} | {c['signature_match']} |"
                     f" {s.get('num_reqs', '')} |"
                     f" {s.get('kv_min', '')}/{s.get('kv_max', '')} |")
    lines += ["", "## Trace names", ""]
    lines.append(f"- requested: {list(trace_names) or 'none'}")
    lines += ["", "## TODO(tpu-pallas)", ""]
    lines += [f"- {t}" for t in todos] or ["- none"]
    lines += ["", "## Files (sha256)", ""]
    for name in FILES:
        lines.append(f"- `{name}`: {sha256(os.path.join(out, name))}")
    with open(os.path.join(out, "GENERATED.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--capture", required=True)
    parser.add_argument("--ops",
                        required=True,
                        help="regex over captured jax_op names (fullmatch)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--trace-names", nargs="*", default=[])
    parser.add_argument("--family",
                        choices=FAMILIES,
                        default="paged_attention")
    parser.add_argument("--kv-group", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    if not os.path.isdir(args.capture):
        print(f"no capture directory {args.capture}", file=sys.stderr)
        return 2
    try:
        re.compile(args.ops)
    except re.error as e:
        print(f"bad argument: {e}", file=sys.stderr)
        return 2
    try:
        result = generate(args.capture, args.ops, args.out, args.trace_names,
                          args.family, args.kv_group, args.force)
    except CaptureError as e:
        print(f"no instruments: {e}", file=sys.stderr)
        return 3
    except FileExistsError:
        print(f"{args.out} is not empty; pass --force to overwrite",
              file=sys.stderr)
        return 4
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

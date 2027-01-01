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
"""Which knobs a serving image has, read from its installed source.

    python3 knob_probe.py [--findings findings.json] \
        [--hypotheses hypotheses.json ...] --out knobs_present.json \
        [--patch rpa_decode_block_override.patch ...]

Run it in the serving image (it needs nothing else from this package). For
every knob a finding proposes, it looks for the knob in the source of the
installed `vllm`, `vllm_torchtpu` and `tpu_inference` packages: an env var
as a quoted literal, a CLI flag as the flag or its argparse dest, an XLA
flag also by name in the libtpu library. The packages are located, never
imported, so no TPU runtime starts.

With `--patch`, it also dry-runs each vllm_torchtpu patch against the
installed plugin: "applies", "applied" (already in the image) or "fails". A
knob the image lacks but a patch that applies adds can still be measured,
with the patch.

Writes {"present": {"<name>": true|false}, "patches": {"<file>": status},
"roots": [...], "tpu_env": {the image's own LIBTPU_INIT_ARGS}} for
propose.py's --knobs-present. An image that lacks a knob would run the
candidate as the baseline and spend a measurement on nothing.
"""

import argparse
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

_PACKAGES = ("vllm", "vllm_torchtpu", "tpu_inference")


def package_roots(packages=_PACKAGES):
    """Installed directories of `packages`, located without importing them."""
    roots = []
    for name in packages:
        spec = importlib.util.find_spec(name)
        if spec is not None and spec.submodule_search_locations:
            roots += list(spec.submodule_search_locations)
    return roots


def source_text(roots):
    parts = []
    for root in roots:
        for dirpath, _, files in os.walk(root):
            for f in files:
                if f.endswith(".py"):
                    try:
                        with open(os.path.join(dirpath, f),
                                  errors="replace",
                                  encoding="utf-8") as fh:
                            parts.append(fh.read())
                    except OSError:
                        continue
    return "\n".join(parts)


def in_libtpu(name):
    """Whether the installed libtpu library names flag `name`."""
    libs = [pathlib.Path(r, "libtpu.so") for r in package_roots(("libtpu", ))]
    # Read per name (a probe asks for a few) and matched as a substring: a
    # name that only prefixes a longer flag reads as present.
    return any(
        name.lstrip("-").encode() in lib.read_bytes() for lib in libs
        if lib.is_file())


def tokens(name, kind):
    """Strings, any of which shows knob `name` exists in the source."""
    if kind == "cli" or name.startswith("--"):
        return (name, name.lstrip("-").replace("-", "_"))
    leaf = name.rsplit(".", 1)[-1]
    return (f'"{leaf}"', f"'{leaf}'")


def patch_status(patch, plugin_src):
    """Whether `patch` applies to the plugin source under `plugin_src`."""
    if shutil.which("patch"):
        argv = [
            "patch", "-p1", "--dry-run", "--silent", "-f", "-d", plugin_src
        ]
        reverse = argv[:2] + ["-R"] + argv[2:]
    else:
        argv = ["git", "-C", plugin_src, "apply", "-p1", "--check"]
        reverse = argv[:4] + ["-R"] + argv[4:]

    def ok(cmd):
        with open(patch, "rb") as f:
            return subprocess.run(cmd,
                                  stdin=f,
                                  capture_output=True,
                                  check=False).returncode == 0

    if ok(reverse):
        return "applied"
    return "applies" if ok(argv) else "fails"


def knob_names(findings):
    """(name, kind) of every knob change in an analyze.py findings.json."""
    seen = {}
    for profile in findings.get("profiles", []):
        for f in (profile.get("result") or {}).get("findings", []):
            for kc in f.get("knob_changes", []):
                seen.setdefault(kc["name"], kc.get("kind", ""))
    return seen


_ENV_TOKEN = re.compile(r"\b([A-Z][A-Z0-9_]{2,})=")
_FLAG_TOKEN = re.compile(r"(--[a-z][a-z0-9_-]+)")


def hypothesis_knob_names(hypotheses):
    """(name, kind) of every env var and vLLM flag the request's hypotheses set.

    Reads `serving_change` (`env`, `vllm_args`) or the `lever` text, so an
    unknown name a hypothesis asks for is probed like a finding's knob.
    """
    seen = {}
    for h in hypotheses or []:
        sc = h.get("serving_change") or {}
        for name, value in (sc.get("env") or {}).items():
            if name == "LIBTPU_INIT_ARGS":  # libtpu's own: probe each flag
                for flag in str(value).split():
                    seen.setdefault(flag.split("=", 1)[0], "cli")
            else:
                seen.setdefault(name, "env")
        for a in sc.get("vllm_args") or []:
            if str(a).startswith("--"):
                seen.setdefault(str(a).split("=", 1)[0], "cli")
        lever = str(h.get("lever") or "")
        for name in _ENV_TOKEN.findall(lever):
            seen.setdefault(name, "env")
        for flag in _FLAG_TOKEN.findall(lever):
            seen.setdefault(flag, "cli")
    return seen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--findings")
    parser.add_argument("--out", required=True)
    parser.add_argument("--patch",
                        action="append",
                        default=[],
                        help="A vllm_torchtpu patch to dry-run; repeatable")
    parser.add_argument("--hypotheses",
                        action="append",
                        default=[],
                        help="JSON list: the request's hypotheses; their env"
                        " vars and flags are probed too; repeatable")
    args = parser.parse_args(argv)
    names = {}
    if args.findings:
        with open(args.findings, encoding="utf-8") as f:
            names = knob_names(json.load(f))
    for path in args.hypotheses:
        with open(path, encoding="utf-8") as f:
            for n, k in hypothesis_knob_names(json.load(f)).items():
                names.setdefault(n, k)
    roots = package_roots()
    if not roots:
        print("CRITICAL ERROR: none of vllm, vllm_torchtpu, tpu_inference is"
              f" installed for {sys.executable}")
        return 1
    text = source_text(roots)
    present = {
        n:
        any(t in text
            for t in tokens(n, k)) or (n.startswith("--xla_") and in_libtpu(n))
        for n, k in names.items()
    }
    patches = {}
    plugin = importlib.util.find_spec("vllm_torchtpu")
    for patch in args.patch:
        if plugin is None or not plugin.submodule_search_locations:
            patches[os.path.basename(patch)] = "fails"
            continue
        src = os.path.dirname(
            os.path.abspath(list(plugin.submodule_search_locations)[0]))
        patches[os.path.basename(patch)] = patch_status(patch, src)
    own = os.environ.get("LIBTPU_INIT_ARGS")
    doc = dict(present=present, patches=patches, roots=roots)
    doc["tpu_env"] = {"LIBTPU_INIT_ARGS": own} if own else {}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    for n, ok in sorted(present.items()):
        print(f"{'present' if ok else 'ABSENT '}  {n}")
    for name, status in sorted(patches.items()):
        print(f"patch {status:8s} {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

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
"""The stack's own serving config after a serving row wins.

A flags-only win (TP2xDP4 over TP4xDP2) changes the stack's
`deployments.json` but not the source `launch_vllm.sh`, whose
`--tensor-parallel-size 4 --data-parallel-size 2` then wins again when a
later round reads the two together (`deployment.baseline`: the recipe's
flags win). This writes the stack's pair beside the ledger: a copy of the
winning manifest, and the source recipe with every flag and env var the
manifest sets put in its place, so the two agree and a later round's
`changes/<cand_id>/deployments.json` cannot overwrite them.

    python3 stack_recipe.py --deployments <winning deployments.json> \
        --launch-recipe <the stack's current launch_vllm.sh> \
        --out-dir <ledger dir>/serving/stack-r<round>

Writes `deployments.json` and `launch_vllm.sh` in `--out-dir`. Exit 2 on
bad input.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import deployment  # noqa: E402


def manifest_flags(dep: dict[str, Any]) -> dict[str, str | None]:
    """`vllm serve` flags a manifest sets (None: a bare flag)."""
    out: dict[str, str | None] = {}
    for k, v in dep.items():
        if deployment._is_record(k, v):  # pylint: disable=protected-access
            continue
        if isinstance(v, bool):
            if v:
                out[deployment.flag(k)] = None
            continue
        if isinstance(v, (dict, list)):
            v = json.dumps(v, sort_keys=True)
        out[deployment.flag(k)] = str(v)
    return out


def _tokens(line: str) -> list[tuple[str, str]]:
    """`line` split like the shell splits it, each word as (raw, value): `raw`
    keeps the word's own quoting, so a word such as "$(cat weights_path.txt)"
    is written back exactly as it was and still expands; `value` is the
    unquoted word, used only to recognise flags."""
    lex = shlex.shlex(line, posix=False)
    lex.whitespace_split = True
    lex.commenters = "#"
    out = []
    for raw in lex:
        try:
            parts = shlex.split(raw)
        except ValueError:
            parts = [raw]
        out.append((raw, parts[0] if parts else ""))
    return out


def _rewrite_serve(words: list[tuple[str, str]],
                   flags: dict[str, str | None]) -> list[str]:
    """The raw words of a serve command with each of `flags` set to the
    manifest's value. Every word the manifest does not change is kept as it
    was written, quoting and shell expansions included."""
    out, i, done = [], 0, set()
    while i < len(words):
        raw, w = words[i]
        name = w.split("=", 1)[0]
        if name in flags and w.startswith("--"):
            takes_value = ("=" not in w and i + 1 < len(words)
                           and not words[i + 1][1].startswith("--"))
            v = flags[name]
            out += [name] if v is None else [name, shlex.quote(v)]
            done.add(name)
            i += 2 if takes_value else 1
            continue
        out.append(raw)
        i += 1
    for name, v in flags.items():
        if name not in done:
            out += [name] if v is None else [name, shlex.quote(v)]
    return out


def render(recipe: str, dep: dict[str, Any]) -> str:
    """`recipe` with the manifest's flags on its serve line and its env and
    patches exported/applied before it."""
    flags = manifest_flags(dep)
    env = {str(k): str(v) for k, v in (dep.get("env") or {}).items()}
    patches = list(dep.get("vllm_patches") or [])
    joined = recipe.replace("\\\n", " ")
    lines = joined.splitlines()
    out: list[str] = []
    seen_env: set[str] = set()
    for line in lines:
        s = line.strip()
        try:
            toks = _tokens(s) if s else []
        except ValueError:
            toks = []
        words = [v for _, v in toks]
        if words and words[0] == "export":
            kept = []
            for raw, w in toks[1:]:
                k = w.split("=", 1)[0]
                if k in env:
                    kept.append(f"{k}={shlex.quote(env[k])}")
                    seen_env.add(k)
                else:
                    kept.append(raw)
            out.append("export " + " ".join(kept))
            continue
        if words and ("serve_vllm.sh" in s or words[:2] == ["vllm", "serve"]):
            for k, v in env.items():
                if k not in seen_env:
                    out.append(f"export {k}={shlex.quote(v)}")
                    seen_env.add(k)
            for p in patches:
                if not any(p in x for x in lines):
                    out.append(f"bash apply_vllm_patch.sh {shlex.quote(p)}")
            indent = re.match(r"\s*", line).group(0)
            out.append(indent + " ".join(_rewrite_serve(toks, flags)))
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--deployments", required=True)
    p.add_argument("--launch-recipe", required=True)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args(argv)
    try:
        with open(a.deployments, encoding="utf-8") as f:
            doc = json.load(f)
        with open(a.launch_recipe, encoding="utf-8") as f:
            recipe = f.read()
    except (OSError, json.JSONDecodeError) as e:
        print(f"stack_recipe: {e}", file=sys.stderr)
        return 2
    deps = doc.get("deployments", [doc]) if isinstance(doc, dict) else doc
    if not deps:
        print("stack_recipe: no deployment in --deployments", file=sys.stderr)
        return 2
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "deployments.json"),
              "w",
              encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    path = os.path.join(a.out_dir, "launch_vllm.sh")
    with open(path, "w", encoding="utf-8") as f:
        f.write(render(recipe, deps[0]))
    os.chmod(path, 0o755)
    print(f"Wrote {a.out_dir}/deployments.json and launch_vllm.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())

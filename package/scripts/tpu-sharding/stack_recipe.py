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


# vLLM flags on unless the serve line says `--no-<flag>`: turning one off
# takes the flag away and adds that.
DEFAULT_ON = frozenset({"--enable-prefix-caching", "--async-scheduling"})
# Words a boolean flag may be given as its value.
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no"})


def _canon(name: str) -> str:
    """A flag's name as the manifest spells it: `--enable_expert_parallel`
    -> `--enable-expert-parallel`."""
    return "--" + name[2:].replace("_", "-") if name.startswith("--") else name


def manifest_off(dep: dict[str, Any]) -> set[str]:
    """`vllm serve` flags a manifest turns off (a `false` boolean): the
    recipe's serve line must not keep them."""
    return {
        deployment.flag(k)
        for k, v in dep.items()
        if v is False and not deployment._is_record(k, v)  # pylint: disable=protected-access
    }


_tokens = deployment.shell_tokens


def _rewrite_serve(
    words: list[tuple[str, str]],
    flags: dict[str, str | None],
    off: frozenset[str] | set[str] = frozenset()
) -> list[str]:
    """The raw words of a serve command with each of `flags` set to the
    manifest's value and each of `off` taken off: the flag goes (with a
    boolean word after it), and a flag that is on by default
    (`DEFAULT_ON`) becomes `--no-<flag>`; any other `--no-<flag>` the line
    already has stays. A bare `--no-<flag>` in `flags` (how
    `deployment.apply_change` writes a flag turned off) counts as off too
    and is written once, unless `flags` also sets `--<flag>`, which wins.
    A flag the manifest sets drops a `--no-<flag>` the line had. Names
    match in either spelling (`-` or `_`). Every word the manifest does not
    change is kept as it was written, quoting and shell expansions
    included."""
    neg = {f for f, v in flags.items() if f.startswith("--no-") and v is None}
    flags = {f: v for f, v in flags.items() if f not in neg}
    # Off flags written as `--no-<flag>` at the end, never twice.
    asked = {"--" + f[5:] for f in neg if "--" + f[5:] not in flags}
    off = set(off) | asked
    no_at_end = {f for f in off if f in DEFAULT_ON} | asked
    negated = {"--no-" + f[2:] for f in flags}
    out, i, done = [], 0, set()
    while i < len(words):
        raw, w = words[i]
        name = _canon(w.split("=", 1)[0])
        is_flag = w.startswith("--")
        if is_flag and name in off:
            i += 2 if ("=" not in w and i + 1 < len(words)
                       and words[i + 1][1].lower() in _BOOL_WORDS) else 1
            continue
        if is_flag and (name in negated or (name.startswith("--no-")
                                            and "--" + name[5:] in no_at_end)):
            # Set by the manifest, or written below (`DEFAULT_ON` or a
            # manifest `--no-<flag>`; any other `--no-<flag>` stays as the
            # off it already is): never twice.
            i += 1
            continue
        if is_flag and name in flags:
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
    out += ["--no-" + f[2:] for f in sorted(no_at_end)]
    return out


def _env_unsets(prefix: list[str], k: str) -> bool:
    for j, tok in enumerate(prefix):
        if tok != "env":
            continue
        i = j + 1
        while i < len(prefix) and prefix[i].startswith("-"):
            w = prefix[i]
            if w in (f"-u{k}", f"--unset={k}"):
                return True
            if w in ("-u", "--unset"):
                if i + 1 < len(prefix) and prefix[i + 1] == k:
                    return True
                i += 2
                continue
            i += 1
    return False


def _emit_export(k: str, v: str, old: str | None) -> str:
    if old is not None and old != "" and v.startswith(old + " "):
        return f'export {k}="${{{k}}}"{shlex.quote(v[len(old):])}'
    return f"export {k}={shlex.quote(v)}"


def render(recipe: str, dep: dict[str, Any]) -> str:
    """`recipe` with manifest overrides appended without rewriting exports."""
    flags = manifest_flags(dep)
    off = manifest_off(dep)
    env = {str(k): str(v) for k, v in (dep.get("env") or {}).items()}
    patches = list(dep.get("vllm_patches") or [])
    joined = recipe.replace("\\\n", " ")
    base_env = deployment.parse_recipe(joined)["env"]
    changed_env = {k: v for k, v in env.items() if base_env.get(k) != v}
    lines = joined.splitlines()
    out: list[str] = []
    for line in lines:
        s = line.strip()
        try:
            toks = _tokens(s) if s else []
        except ValueError:
            toks = []
        words = [v for _, v in toks]
        sidx = deployment.serve_cmd_index(words) if words else None
        if sidx is not None:
            if changed_env:
                prefix = words[:sidx]
                for k in changed_env:
                    if any(w.startswith(f"{k}=") for w in prefix):
                        raise ValueError(f"serve line sets {k} inline")
                    if _env_unsets(prefix, k):
                        raise ValueError(f"serve line unsets {k} via env")
                if "env" in prefix and any("$" in w for w in prefix):
                    raise ValueError(
                        "serve line uses env expansion with env overrides")
            indent = re.match(r"\s*", line).group(0)
            for k, v in changed_env.items():
                out.append(indent + _emit_export(k, v, base_env.get(k)))
            for p in patches:
                if not any(p in x for x in lines):
                    out.append(indent +
                               f"bash apply_vllm_patch.sh {shlex.quote(p)}")
            cut = deployment.split_shell_tail(toks)
            head = _rewrite_serve(toks[:cut], flags, off)
            tail = [raw for raw, _ in toks[cut:]]
            out.append(indent + " ".join(head + tail))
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
    try:
        rendered = render(recipe, deps[0])
    except ValueError as e:
        print(f"stack_recipe: {e}", file=sys.stderr)
        return 2
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "deployments.json"),
              "w",
              encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    path = os.path.join(a.out_dir, "launch_vllm.sh")
    with open(path, "w", encoding="utf-8") as f:
        f.write(rendered)
    os.chmod(path, 0o755)
    print(f"Wrote {a.out_dir}/deployments.json and launch_vllm.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())

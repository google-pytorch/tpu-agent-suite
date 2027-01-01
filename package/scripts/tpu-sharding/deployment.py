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
"""A vLLM deployment as tpu-model-onboarding writes it, and changes to it.

tpu-model-onboarding launches a vLLM server from `deployments.json` (each key
other than a few records is a `vllm serve` flag, `tensor_parallel_size` ->
`--tensor-parallel-size`) and `launch_vllm.sh`, which adds the environment
(`export K=V`), patches (`bash apply_vllm_patch.sh <patch>`) and flags the
manifest does not hold, such as `--attention-backend CUSTOM`.

`baseline()` reads both into the one dict the analyzer and proposer use;
`apply_change()` writes a candidate back as a manifest the same launch path
serves.
"""

import json
import re
import shlex
from typing import Any

# Manifest keys that are records, not `vllm serve` flags.
RECORD_KEYS = frozenset((
    "model_id",
    "engine",
    "port",
    "parallelism",
    "name",
    "notes",
    "env",
    "vllm_patches",
    "checkpoint",
    "sizing",
    "history",
    "reason",
    "caveats",
    "source",
    # What onboarding records about where and from what
    # the server runs: the image, the slice, the
    # checkpoint revision and the job it reproduces.
    "image",
    "tpu",
    "hf_revision",
    "source_job",
    "measured",
    "accelerator",
    "vllm_patches_applied"))


def _is_json_container(v: str) -> bool:
    s = v.strip()
    if not s or s[0] not in ("{", "["):
        return False
    try:
        parsed = json.loads(s)
        return isinstance(parsed, (dict, list))
    except ValueError:
        return False


def _is_record(k: str, v: Any) -> bool:
    """A manifest entry that records something rather than sets a flag.

    Onboarding writes notes into the manifest (how it sized the server, what
    it tried); a value with whitespace is prose, never a flag value, unless it
    is a serialized JSON object/array (e.g. `speculative_config`,
    `additional_config`).
    """
    if k in RECORD_KEYS or k.endswith(("_note", "_notes")):
        return True
    return (isinstance(v, str) and any(c.isspace() for c in v)
            and not _is_json_container(v))


# Flags kept as fields of the baseline rather than in `vllm_args`.
FIELD_FLAGS = {
    "--tensor-parallel-size": "tp",
    "--data-parallel-size": "dp",
    "--max-num-seqs": "max_num_seqs",
    "--max-model-len": "max_model_len",
}
_FIELD_KEYS = {v: k for k, v in FIELD_FLAGS.items()}
# Flags that only say where the server listens; never a change to measure.
_PLACEMENT_FLAGS = ("--host", "--port", "--served-model-name")


def flag(key: str) -> str:
    return "--" + key.replace("_", "-")


def key(flag_name: str) -> str:
    return flag_name.lstrip("-").replace("-", "_")


def load(path: str, model: str | None = None) -> dict[str, Any]:
    """The deployment for `model` in a deployments.json (the first if None)."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    deps = doc.get("deployments", [doc]) if isinstance(doc, dict) else doc
    for d in deps:
        if model is None or d.get("model_id") == model:
            return d
    raise ValueError(f"{path} has no deployment for {model}")


_SERVE_WRAPPERS = frozenset({"exec", "env", "nohup", "bash", "sh"})
_TAIL_OPS = frozenset({"|", "|&", "&&", "||", ";", "&", ">", ">>", "<", ">&"})


def shell_tokens(line: str) -> list[tuple[str, str]]:
    """Split `line` into `(raw, value)` preserving each word's quoting."""
    out = []
    for raw in _split_export(line):
        try:
            parts = shlex.split(raw)
        except ValueError:
            parts = [raw]
        out.append((raw, parts[0] if parts else ""))
    return out


def split_shell_tail(raw_words: list[tuple[str, str]]) -> int:
    """Index of first unquoted shell operator/redirect/comment in `(raw, val)`."""
    for i, (raw, _) in enumerate(raw_words):
        if not raw or raw[0] in ("'", '"', "\\"):
            continue
        if (raw in _TAIL_OPS or raw.startswith(("#", ">", "<", "|", "&", ";"))
                or any(raw.startswith(f"{d}>") for d in "012")):
            return i
    return len(raw_words)


def serve_cmd_index(words: list[str]) -> int | None:
    """Index of `serve_vllm.sh` or `serve` (after `vllm`) as command word."""
    i = 0
    while i < len(words):
        w = words[i]
        if w.endswith("serve_vllm.sh"):
            return i
        if w == "vllm" and i + 1 < len(words) and words[i + 1] == "serve":
            return i + 1
        if w in _SERVE_WRAPPERS or ("=" in w
                                    and w.split("=", 1)[0].isidentifier()):
            i += 1
            while w in ("bash", "sh", "env") and i < len(words) and (
                    words[i].startswith("-") or words[i].startswith("$")):
                i += 2 if (w == "env" and words[i] in ("-u", "--unset")
                           and i + 1 < len(words)) else 1
            continue
        return None
    return None


def _split_export(body: str) -> list[str]:
    """Split `export` assignments keeping `$((...))`, `$(...)`, `${...}`, `` `...` ``."""
    out, cur, i, n = [], [], 0, len(body)
    stack: list[str] = []  # nesting of `'`, `"`, `` ` ``, `$(`, `${`, `(`
    while i < n:
        ch = body[i]
        top = stack[-1] if stack else ""
        if top == "'":
            if ch == "'":
                stack.pop()
        elif ch == "\\" and i + 1 < n:
            cur.append(body[i:i + 2])
            i += 2
            continue
        elif top == "`":
            if ch == "`":
                stack.pop()
        elif ch in ("'", '"', "`"):
            if top == ch:
                stack.pop()
            elif ch != "'" or top != '"':
                stack.append(ch)
        elif body[i:i + 2] in ("$(", "${"):
            stack.append(body[i:i + 2])
            cur.append(body[i:i + 2])
            i += 2
            continue
        elif ch == "(" and top in ("$(", "("):
            stack.append("(")
        elif ch == ")" and top in ("$(", "("):
            stack.pop()
        elif ch == "}" and top == "${":
            stack.pop()
        elif not stack and ch.isspace():
            if cur:
                out.append("".join(cur))
                cur = []
            i += 1
            continue
        elif not stack and ch == "#" and not cur:
            break
        cur.append(ch)
        i += 1
    if stack:
        raise ValueError(f"unclosed {stack[-1]} in export")
    if cur:
        out.append("".join(cur))
    return out


def _unquote_export_val(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == raw[-1] in ("'", '"'):
        inner = raw[1:-1] if raw[0] == "'" else raw[1:-1].replace('\\"', "")
        if raw[0] not in inner:
            return raw[1:-1]
    return raw


def parse_recipe(text: str) -> dict[str, Any]:
    """Env, patches and `vllm serve` arguments of a launch_vllm.sh."""
    env: dict[str, str] = {}
    patches: list[str] = []
    args: list[str] = []
    for line in text.replace("\\\n", " ").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            try:
                toks = _split_export(line[6:].strip())
            except ValueError:
                continue
            for tok in toks:
                if "=" in tok and tok.split("=", 1)[0].isidentifier():
                    k, v = tok.split("=", 1)
                    prefix = f'"${{{k}}}"'
                    if k in env and v.startswith(prefix) and len(v) > len(
                            prefix):
                        tail = v[len(prefix):]
                        try:
                            parts = shlex.split(tail)
                        except ValueError:
                            parts = [tail]
                        env[k] += parts[0] if len(parts) == 1 else tail
                    else:
                        env[k] = _unquote_export_val(v)
            continue
        try:
            raw_words = shell_tokens(line)
        except ValueError:
            continue
        words = [v for _, v in raw_words[:split_shell_tail(raw_words)]]
        if not words:
            continue
        if "apply_vllm_patch.sh" in words[min(1, len(words) - 1)]:
            patches += [w for w in words[2:] if not w.startswith("-")][:1]
            continue
        idx = serve_cmd_index(words)
        if idx is not None:
            rest = words[idx + 1:]
            if rest and not rest[0].startswith("-"):
                rest = rest[1:]
            args = rest
    return {"env": env, "patches": patches, "args": args}


def split_args(args: list[str]) -> list[tuple[str, str | None]]:
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if not a.startswith("--"):
            i += 1
            continue
        if "=" in a:
            f, v = a.split("=", 1)
            out.append((f, v))
            i += 1
        elif i + 1 < len(args) and not args[i + 1].startswith("--"):
            out.append((a, args[i + 1]))
            i += 2
        else:
            out.append((a, None))
            i += 1
    return out


def baseline(
        dep: dict[str, Any],
        recipe: str | None = None,
        image: str | None = None,
        points: list[tuple[int, int, int]] | None = None) -> dict[str, Any]:
    """The baseline the analyzer and proposer read, from manifest + recipe.

    The recipe's flags win over the manifest's where both set one: it is what
    the server ran.
    """
    flags: dict[str, str | None] = {}
    for k, v in dep.items():
        if _is_record(k, v):
            continue
        if isinstance(v, bool):
            if v:
                flags[flag(k)] = None
            continue
        if isinstance(v, (dict, list)):
            v = json.dumps(v, sort_keys=True)
        flags[flag(k)] = str(v)
    parsed = parse_recipe(recipe) if recipe else {
        "env": {},
        "patches": [],
        "args": []
    }
    for f, v in split_args(parsed["args"]):
        flags[f] = v
    env = dict(dep.get("env") or {})
    env.update(parsed["env"])
    out: dict[str, Any] = {
        "model_path": dep.get("model_id") or "/model",
        "env": env,
        "patches": list(dep.get("vllm_patches") or parsed["patches"]),
        "image": image,
        "points": [list(p) for p in points or []],
    }
    args: list[str] = []
    for f, v in flags.items():
        if f in FIELD_FLAGS:
            out[FIELD_FLAGS[f]] = int(v)
        elif f not in _PLACEMENT_FLAGS:
            args += [f] if v is None else [f, v]
    out["vllm_args"] = args
    out.setdefault("tp", 1)
    out.setdefault("dp", 1)
    return out


LIBTPU = "LIBTPU_INIT_ARGS"
# One of its tokens: a flag with its value, quotes kept whole.
_LIBTPU_TOKEN = re.compile(r"""(?:[^\s'"]+|'[^']*'|"[^"]*")+""")


def libtpu_flags(args: str | None) -> dict[str, str]:
    """{flag name: its last token} of a LIBTPU_INIT_ARGS, in its order."""
    return {
        tok.split("=", 1)[0]: tok
        for tok in _LIBTPU_TOKEN.findall(args or "")
    }


def merge_env(base: dict[str, Any],
              change: dict[str, Any],
              image_env: dict[str, Any] | None = None) -> dict[str, Any]:
    """`base` updated with `change`, LIBTPU_INIT_ARGS merged by flag name.

    Without its own LIBTPU_INIT_ARGS the baseline ran with the image's
    (`image_env`), so a change setting it merges into that, not over it.
    After a shell expansion (`${LIBTPU_INIT_ARGS:-} ...`) the change is
    appended, so the launch recipe keeps it live; the last setting wins.
    """
    env = {**base, **change}
    ran = {**(image_env or {}), **base}.get(LIBTPU)
    if ran and LIBTPU in change:
        env[LIBTPU] = (f"{ran} {change[LIBTPU]}" if "$" in ran else " ".join({
            **libtpu_flags(ran),
            **libtpu_flags(change[LIBTPU])
        }.values()))
    return env


def cover_compile_sizes(args: list[str],
                        max_num_seqs: int | None) -> list[str]:
    """`args` with an explicit `compile_sizes` list covering the server's steps.

    vLLM pads a step up to the next compiled size, so with the baseline's
    list a larger decode batch would pad up to a whole prefill chunk. The list
    gains the batch (times the tokens a speculative step emits), and
    `--max-num-batched-tokens` with the powers of two below it past the old
    top; it loses sizes above that budget. No list: `args` as given.
    """
    flags = dict(split_args(args))
    raw = flags.get("--compilation-config")
    dotted = flags.get("--compilation-config.compile_sizes")
    try:
        cfg = json.loads(raw) if raw else {}
        sizes = json.loads(dotted) if dotted else cfg.get("compile_sizes")
        spec = json.loads(flags.get("--speculative-config") or "{}") or {}
        budget = int(flags.get("--max-num-batched-tokens") or 0)
        sizes = {int(s) for s in sizes or []}
        drafts = int(spec.get("num_speculative_tokens") or 0)
    except (AttributeError, TypeError, ValueError):
        return args
    if not sizes:
        return args
    want = set(sizes)
    if budget:
        # Else a prompt's remainder pads from the old top to a whole chunk.
        want = {s for s in sizes if s <= budget}
        top = max(want, default=0).bit_length()
        want |= {1 << k for k in range(top, budget.bit_length())} | {budget}
    if max_num_seqs:
        batch = {max_num_seqs, max_num_seqs * (1 + drafts)}
        want |= {s for s in batch if not budget or s <= budget}
    if want == sizes:
        return args
    name, value = (("--compilation-config.compile_sizes",
                    sorted(want)) if dotted else
                   ("--compilation-config", {
                       **cfg, "compile_sizes": sorted(want)
                   }))
    out = list(args)
    for i, a in enumerate(out):
        if a.startswith(name + "="):
            out[i] = f"{name}={json.dumps(value)}"
        elif a == name and i + 1 < len(out):
            out[i + 1] = json.dumps(value)
    return out


def apply_change(dep: dict[str, Any], change: dict[str, Any],
                 base: dict[str, Any]) -> dict[str, Any]:
    """`dep` with a candidate's change applied, as a new manifest entry.

    `change` holds the candidate's `env`, `vllm_args`, `tp`, `dp`,
    `max_num_seqs`, `max_model_len` and `patches`, each already merged with
    the baseline `base`. Flags the change drops are removed; flags only the
    recipe held (such as `--attention-backend`) are written into the manifest
    so the launch path appends them.
    """
    out = {k: v for k, v in dep.items() if _is_record(k, v)}
    for field, f in _FIELD_KEYS.items():
        if change.get(field) is not None:
            out[key(f)] = int(change[field])
    for f, v in split_args(change.get("vllm_args") or []):
        out[key(f)] = True if v is None else _number(v)
    dep_env = dep.get("env") or {}
    base_env = base.get("env") or {}
    change_env = change.get("env") or {}
    merged_env = {
        k: v
        for k, v in change_env.items() if k in dep_env or base_env.get(k) != v
    }
    if merged_env:
        out["env"] = dict(sorted(merged_env.items()))
    else:
        out.pop("env", None)
    dep_patches = set(dep.get("vllm_patches") or [])
    base_patches = set(base.get("patches") or [])
    change_patches = list(change.get("patches") or [])
    merged_patches = []
    seen_patches: set[str] = set()
    for p in change_patches:
        if (p in dep_patches
                or p not in base_patches) and p not in seen_patches:
            merged_patches.append(p)
            seen_patches.add(p)
    if merged_patches:
        out["vllm_patches"] = merged_patches
    else:
        out.pop("vllm_patches", None)
    return out


def _number(v: str) -> Any:
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            continue
    return v

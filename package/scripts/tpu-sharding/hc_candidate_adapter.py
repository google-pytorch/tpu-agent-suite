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
"""Adapter between Hillclimber candidates (`__flags.json` + patches) and `tpu-sharding`.

Subcommands:
  to-deployment    Materialize transient `deployments.json` + `launch_vllm.sh`.
  apply-candidate  Write a `tpu-sharding` candidate into `<worktree>/__flags.json`
                   (respecting locked `base_server_args`) and apply any shipped
                   `vllm_patches/` inside `<worktree>`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
from typing import Any, Mapping, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deployment  # noqa: E402
import stack_recipe  # noqa: E402

Path = pathlib.Path

# Mirrors flag/env policy in `framework/hc/target_runner.py`.
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_OPT_RE = re.compile(r"^--?[A-Za-z][A-Za-z0-9_-]*$")
_BLOCKED = frozenset({
    "model",
    "model-path",
    "served-model-name",
    "load-format",
    "revision",
    "code-revision",
    "tokenizer",
})
_PLACEMENT_KEYS = frozenset({"host", "port", "served-model-name"})
_ALIASES = {
    "-tp": "--tensor-parallel-size",
    "-pp": "--pipeline-parallel-size",
    "-dp": "--data-parallel-size",
}
_FIELD_TO_FLAG = {v: k for k, v in deployment.FIELD_FLAGS.items()}


class AdapterError(ValueError):
    """Input validation or flag-policy error."""


def _tokens(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            return shlex.split(raw)
        except ValueError as exc:
            raise AdapterError(f"invalid shell quoting: {exc}") from exc
    if isinstance(raw, list) and all(isinstance(x, str) for x in raw):
        return list(raw)
    raise AdapterError("server_args must be a string or list of strings")


def _norm_flag(flag: str) -> str:
    if flag in _ALIASES:
        return _ALIASES[flag]
    return "--" + flag[2:].replace("_", "-") if flag.startswith("--") else flag


def _canon(flag: str) -> str:
    stem = _norm_flag(flag).lstrip("-")
    return stem[3:] if stem.startswith("no-") and len(stem) > 3 else stem


def _split_flags(tokens: Sequence[str]) -> list[tuple[str, str | None]]:
    out: list[tuple[str, str | None]] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--" or not _OPT_RE.fullmatch(tok.split("=", 1)[0]):
            raise AdapterError(f"unexpected server_args token: {tok!r}")
        if "=" in tok:
            f, v = tok.split("=", 1)
            out.append((_norm_flag(f), v))
            i += 1
        elif i + 1 < len(tokens) and not _OPT_RE.fullmatch(tokens[i + 1].split(
                "=", 1)[0]):
            out.append((_norm_flag(tok), tokens[i + 1]))
            i += 2
        else:
            out.append((_norm_flag(tok), None))
            i += 1
    return out


def _coerce_val(val: str) -> Any:
    if val.lstrip().startswith(("{", "[")):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, (dict, list)):
                return parsed
        except json.JSONDecodeError:
            pass
    for conv in (int, float):
        try:
            return conv(val)
        except ValueError:
            pass
    return val


def _normalize_env(raw: Any) -> dict[str, str]:
    if not raw:
        return {}
    if not isinstance(raw, dict):
        raise AdapterError("env must be a JSON object")
    out: dict[str, str] = {}
    for k, v in sorted(raw.items()):
        if not isinstance(k, str) or not _ENV_KEY_RE.fullmatch(k):
            raise AdapterError(f"invalid env var name: {k!r}")
        if isinstance(v, bool):
            out[k] = "true" if v else "false"
        elif isinstance(v, (int, float, str)):
            out[k] = str(v)
        else:
            raise AdapterError(f"env[{k!r}] must be a scalar")
    return out


def _read_json(path: Path) -> dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AdapterError(f"cannot read {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise AdapterError(f"{path} must contain a JSON object")
    return doc


def flags_to_deployment(
    flags: Mapping[str, Any],
    *,
    model_id: str = "/model",
    port: int = 8000,
    base_server_args: str | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Convert `__flags.json` (+ optional `base_server_args`) to a `deployments.json` entry."""
    dep: dict[str, Any] = {
        "model_id": model_id,
        "engine": "vllm",
        "port": int(port)
    }
    ordered: list[tuple[str, str, Any]] = []
    for norm, val in _split_flags(
            _tokens(base_server_args) + _tokens(flags.get("server_args"))):
        ckey = _canon(norm)
        if ckey in ("host", "port"):
            continue
        ordered = [item for item in ordered if item[0] != ckey]
        ordered.append((ckey, deployment.key(norm),
                        True if val is None else _coerce_val(val)))
    for _, k, v in ordered:
        dep[k] = v
    env = _normalize_env(flags.get("env"))
    if env:
        dep["env"] = env
    return dep


def _manifest_cli_flags(
        dep: Mapping[str, Any]) -> list[tuple[str, str | None]]:
    """Resolve `dep` into CLI `(flag, value)` pairs using `stack_recipe` off/`DEFAULT_ON` rules."""
    raw_dep = dict(dep)
    flags = stack_recipe.manifest_flags(raw_dep)
    neg = {f for f, v in flags.items() if f.startswith("--no-") and v is None}
    pos_flags = {f: v for f, v in flags.items() if f not in neg}
    asked = {"--" + f[5:] for f in neg if "--" + f[5:] not in pos_flags}
    off = {
        f
        for f in stack_recipe.manifest_off(raw_dep) if f not in pos_flags
    } | asked
    no_at_end = {f for f in off if f in stack_recipe.DEFAULT_ON} | asked
    out: list[tuple[str, str | None]] = list(pos_flags.items())
    out.extend(("--no-" + f[2:], None) for f in sorted(no_at_end))
    return out


def render_launch_recipe(dep: Mapping[str, Any],
                         *,
                         base_launch_recipe: str | None = None) -> str:
    """Render a transient `launch_vllm.sh` matching `dep`."""
    if base_launch_recipe is not None:
        return stack_recipe.render(base_launch_recipe, dict(dep))
    lines = ["#!/bin/bash", "set -eo pipefail"]
    for k, v in sorted((dep.get("env") or {}).items()):
        lines.append(f"export {k}={shlex.quote(str(v))}")
    cmd = [
        "exec", "bash", "serve_vllm.sh",
        shlex.quote(str(dep.get("model_id") or "/model")), "--port",
        str(dep.get("port", 8000)), "--host", "0.0.0.0"
    ]
    for f, v in _manifest_cli_flags(dep):
        cmd.extend([f] if v is None else [f, shlex.quote(v)])
    lines.append(" ".join(cmd))
    return "\n".join(lines) + "\n"


def _flag_values_equal(norm: str, val: str | None, lock_norm: str,
                       lock_val: str | None) -> bool:
    if norm != lock_norm:
        return False
    if val is None or lock_val is None:
        return val is None and lock_val is None
    return _coerce_val(val) == _coerce_val(lock_val)


def _load_base_server_args(path: Path) -> str | list[str] | None:
    """Read `base_server_args` from `hc-protocol.json` or a flat JSON object."""
    doc = _read_json(path)
    if isinstance(doc.get("execution_spec"), Mapping):
        raw = doc["execution_spec"].get("base_server_args")
    elif "base_server_args" in doc:
        raw = doc["base_server_args"]
    else:
        raise AdapterError(
            f"{path} has no execution_spec or base_server_args field")
    if raw is not None and not (isinstance(raw, str) or
                                (isinstance(raw, list)
                                 and all(isinstance(x, str) for x in raw))):
        raise AdapterError(
            "base_server_args must be null, a string, or a list of strings")
    return raw


def serving_change_to_flags(
    change: Mapping[str, Any],
    *,
    existing_flags: Mapping[str, Any] | None = None,
    base_server_args: str | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build updated `__flags.json` from a `tpu-sharding` `serving_change`."""
    locked = {
        _canon(f): (f, v)
        for f, v in _split_flags(_tokens(base_server_args))
    }
    pairs: list[tuple[str, str | None]] = [
        (flag_name, str(int(change[field])))
        for field, flag_name in _FIELD_TO_FLAG.items()
        if change.get(field) is not None
    ]
    for f, v in _split_flags(_tokens(change.get("vllm_args"))):
        pairs = [(pf, pv) for pf, pv in pairs if _canon(pf) != _canon(f)]
        pairs.append((f, v))

    server_tokens: list[str] = []
    seen_locked: set[str] = set()
    for norm, val in pairs:
        ckey = _canon(norm)
        if ckey in ("host", "port"):
            continue
        if ckey in locked:
            lock_norm, lock_val = locked[ckey]
            if _flag_values_equal(norm, val, lock_norm, lock_val):
                seen_locked.add(ckey)
                continue
            raise AdapterError(
                f"overrides locked base_server_args flag {norm!r}")
        if ckey in _BLOCKED or ckey.startswith("tokenizer-"):
            raise AdapterError(f"cannot set reserved server flag {norm!r}")
        server_tokens.extend([norm] if val is None else [norm, val])

    # More slots than the largest small size would pad to a whole chunk.
    seqs = [v for f, v in pairs if _canon(f) == "max-num-seqs"]
    if seqs and str(seqs[-1]).isdigit():
        server_tokens = deployment.cover_compile_sizes(server_tokens,
                                                       int(seqs[-1]))

    dropped = sorted(k for k in locked
                     if k not in seen_locked and k not in _PLACEMENT_KEYS)
    if dropped:
        raise AdapterError(f"drops locked base_server_args flag(s): "
                           f"{', '.join('--' + k for k in dropped)}")

    out = dict(existing_flags or {})
    if server_tokens:
        out["server_args"] = server_tokens
    else:
        out.pop("server_args", None)
    env = _normalize_env(change.get("env"))
    if env:
        out["env"] = env
    else:
        out.pop("env", None)
    return out


def _load_change(args: argparse.Namespace) -> dict[str, Any]:
    if args.deployments:
        dep = deployment.load(args.deployments)
        vllm_args: list[str] = []
        for f, v in _manifest_cli_flags(dep):
            vllm_args.extend([f] if v is None else [f, v])
        return {
            "vllm_args": vllm_args,
            "env": dict(dep.get("env") or {}),
            "patches": list(dep.get("vllm_patches") or []),
        }
    doc = _read_json(Path(args.serving_change))
    if "candidates" in doc:
        cands = doc["candidates"]
        if not isinstance(cands, list):
            raise AdapterError("candidates must be a list")
        if args.cand_id:
            match = next(
                (c for c in cands
                 if isinstance(c, dict) and c.get("cand_id") == args.cand_id),
                None)
            if match is None:
                raise AdapterError(f"candidate {args.cand_id!r} not found")
            doc = match
        elif len(cands) == 1:
            doc = cands[0]
        elif not cands:
            raise AdapterError("no candidates in serving_change")
        else:
            raise AdapterError("multiple candidates; pass --cand-id")
    return doc["serving_change"] if "serving_change" in doc else doc


_DEFAULT_PATCHES_DIR = (Path(__file__).resolve().parents[1] / "common" /
                        "vllm_patches")
_PATCH_PREFIX = "scripts/common/vllm_patches/"
_PATCH_MARKER_REL = Path("vllm_torchtpu") / ".tpu_agent_suite_patches"


def _resolve_shipped_patch(raw_entry: Any, patches_dir: Path) -> Path:
    """Resolve one shipped patch name strictly inside `patches_dir`."""
    if not isinstance(raw_entry, str) or not raw_entry.strip():
        raise AdapterError(f"invalid patch entry {raw_entry!r}")
    name = raw_entry.strip()
    if name.startswith(_PATCH_PREFIX):
        name = name[len(_PATCH_PREFIX):]
    if ("/" in name or "\\" in name or name in (".", "..")
            or not name.endswith((".patch", ".py"))):
        raise AdapterError(f"unsupported or unsafe vLLM patch {raw_entry!r}")
    root = patches_dir.resolve()
    patch_path = patches_dir / name
    if (patch_path.is_symlink() or not patch_path.is_file()
            or patch_path.resolve().parent != root):
        raise AdapterError(f"shipped vLLM patch not found: {raw_entry!r}")
    return patch_path


def apply_shipped_patches(
    worktree: Path,
    patches: Sequence[Any],
    *,
    patches_dir: Path | None = None,
) -> list[str]:
    """Apply shipped `vllm_patches/` inside `worktree` and strip cache marker."""
    if not patches:
        return []
    pdir = _DEFAULT_PATCHES_DIR if patches_dir is None else Path(patches_dir)
    resolved = [_resolve_shipped_patch(p, pdir) for p in patches]
    applier = pdir / "apply_vllm_patch.sh"
    if applier.is_symlink() or not applier.is_file():
        raise AdapterError(f"patch applier not found: {applier}")
    marker = worktree / _PATCH_MARKER_REL
    applied: list[str] = []
    try:
        for patch_path in resolved:
            proc = subprocess.run(
                ["bash", str(applier),
                 str(patch_path),
                 str(worktree)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout
                          or f"exit {proc.returncode}").strip()
                raise AdapterError(
                    f"patch {patch_path.name!r} failed (exit {proc.returncode}): {detail}"
                )
            applied.append(patch_path.name)
    finally:
        if marker.is_file() or marker.is_symlink():
            marker.unlink(missing_ok=True)
    return applied


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    p_to = sub.add_parser("to-deployment")
    src = p_to.add_mutually_exclusive_group(required=True)
    src.add_argument("--flags")
    src.add_argument("--candidate-json")
    p_to.add_argument("--out-dir", required=True)
    p_to.add_argument("--model", default="/model")
    p_to.add_argument("--port", type=int, default=8000)
    p_to.add_argument("--protocol-json", default=None)
    p_to.add_argument("--base-launch-recipe", default=None)

    p_app = sub.add_parser("apply-candidate")
    p_app.add_argument("--worktree", required=True)
    csrc = p_app.add_mutually_exclusive_group(required=True)
    csrc.add_argument("--serving-change")
    csrc.add_argument("--deployments")
    p_app.add_argument("--cand-id", default=None)
    p_app.add_argument("--protocol-json", default=None)

    args = p.parse_args(argv)
    try:
        base_server_args = (_load_base_server_args(Path(args.protocol_json))
                            if args.protocol_json else None)
        if args.cmd == "to-deployment":
            doc = _read_json(Path(args.flags or args.candidate_json))
            raw_flags = doc.get("flags") if args.candidate_json else doc
            flags = {} if raw_flags is None else raw_flags
            if not isinstance(flags, Mapping):
                raise AdapterError("candidate flags must be a JSON object")
            dep = flags_to_deployment(flags,
                                      model_id=args.model,
                                      port=args.port,
                                      base_server_args=base_server_args)
            base_recipe = (Path(args.base_launch_recipe).read_text(
                encoding="utf-8") if args.base_launch_recipe else None)
            rendered = render_launch_recipe(dep,
                                            base_launch_recipe=base_recipe)
            out_dir = Path(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            dep_path, recipe_path = (out_dir / "deployments.json",
                                     out_dir / "launch_vllm.sh")
            dep_path.write_text(json.dumps({"deployments": [dep]}, indent=2) +
                                "\n",
                                encoding="utf-8")
            recipe_path.write_text(rendered, encoding="utf-8")
            recipe_path.chmod(0o755)
            res: dict[str, Any] = {
                "deployments_json": str(dep_path),
                "launch_recipe": str(recipe_path),
            }
        else:
            worktree = Path(args.worktree)
            if not worktree.is_dir():
                raise AdapterError(f"worktree does not exist: {worktree}")
            change = _load_change(args)
            flags_path = worktree / "__flags.json"
            existing = _read_json(flags_path) if flags_path.is_file() else {}
            updated = serving_change_to_flags(
                change,
                existing_flags=existing,
                base_server_args=base_server_args)
            raw_patches = list(change.get("patches") or [])
            applied_patches = apply_shipped_patches(worktree, raw_patches)
            flags_path.write_text(
                json.dumps(updated, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
            res = {
                "flags_path": str(flags_path),
                "server_args": updated.get("server_args", []),
                "env": updated.get("env", {}),
                "patches": applied_patches,
            }
    except (AdapterError, OSError, ValueError) as exc:
        print(f"hc_candidate_adapter: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

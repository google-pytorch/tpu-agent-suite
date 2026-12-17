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
"""Static checks that runtime scripts work in IPv6-only, offline containers.

Some compute backends run scripts in containers that have no IPv4 loopback
and set `HF_HUB_OFFLINE=1`. A hardcoded `127.0.0.1` hangs there, and a script
that turns offline mode off fails trying to reach the Hugging Face Hub. These
checks catch both in presubmit instead of in a long-running job.
"""

from __future__ import annotations

import ast
import io
import pathlib
import re
import tokenize
import unittest

PACKAGE_DIR = pathlib.Path(__file__).resolve().parents[1]

# A `::1` within this many lines of a `127.0.0.1` counts as an IPv6 fallback.
_FALLBACK_WINDOW = 5
_IPV6_LOOPBACK = re.compile(r"(?<![0-9a-fA-F:])::1(?![0-9a-fA-F])")

# Scripts that already hardcode `127.0.0.1`, and how many times. A new one
# fails the test. When one is fixed, lower or remove its entry so it stays
# fixed.
KNOWN_IPV4_LOOPBACK = {
    "scripts/common/engine_compatibility_check.py": 2,
    "scripts/common/serve_vllm.sh": 1,
    "scripts/common/serving_sweep.py": 1,
    "scripts/tpu-kernel-integrator/inplace_harness.py": 1,
}

_OFFLINE_VAR = r"(?:HF_HUB_OFFLINE|TRANSFORMERS_OFFLINE)"
_OFFLINE_OFF = (
    # VAR=0, VAR="", VAR=false, env["VAR"] = "0", {"VAR": False}, ...
    re.compile(
        _OFFLINE_VAR +
        r"""["']?\]?\s*[=:](?>\s*)["']?(?:0|false|no|off)?["']?"""
        r"""(?=[\s;&|),}]|$)""", re.IGNORECASE),
    # unset VAR, env -u VAR, env.pop("VAR"), del env["VAR"], unsetenv("VAR")
    re.compile(r"""(?:\bunset\s+|\benv\s+-u\s*|\.pop\(\s*|\bdel\s+\S*\[|"""
               r"""\bunsetenv\(\s*)["']?""" + _OFFLINE_VAR),
)


def _strip_sh_comment(line: str) -> str:
    """Returns `line` up to its first unquoted `#` comment."""
    quote = ""
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1].isspace()):
            return line[:i]
    return line


def _code_lines(text: str, suffix: str) -> dict[int, str]:
    """Maps line numbers to their code, without comments or docstrings."""
    lines = text.splitlines()
    if suffix == ".sh":
        code = {n: _strip_sh_comment(line) for n, line in enumerate(lines, 1)}
        return {n: line for n, line in code.items() if line.strip()}

    docstrings = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(
                node,
            (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = node.body[0] if node.body else None
            if (isinstance(doc, ast.Expr)
                    and isinstance(doc.value, ast.Constant)
                    and isinstance(doc.value.value, str)):
                docstrings.update(range(doc.lineno, doc.end_lineno + 1))

    code_lines: set[int] = set()
    comment_col: dict[int, int] = {}
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            comment_col[tok.start[0]] = tok.start[1]
        elif tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
                              tokenize.DEDENT, tokenize.ENDMARKER):
            if not (tok.type == tokenize.STRING
                    and tok.start[0] in docstrings):
                code_lines.update(range(tok.start[0], tok.end[0] + 1))
    return {n: lines[n - 1][:comment_col.get(n)] for n in sorted(code_lines)}


def find_ipv4_loopback(text: str, suffix: str) -> list[int]:
    """Lines that use `127.0.0.1` with no `::1` fallback nearby."""
    code = _code_lines(text, suffix)
    return [
        n for n, line in code.items() if "127.0.0.1" in line and not any(
            _IPV6_LOOPBACK.search(code.get(i, ""))
            for i in range(n - _FALLBACK_WINDOW, n + _FALLBACK_WINDOW + 1))
    ]


def find_offline_off(text: str, suffix: str) -> list[int]:
    """Lines that unset or turn off HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE."""
    return [
        n for n, line in _code_lines(text, suffix).items() if any(
            p.search(line) for p in _OFFLINE_OFF)
    ]


def _runtime_scripts() -> list[pathlib.Path]:
    """The non-test Python and shell scripts under `package/scripts/`."""
    return [
        p for p in sorted((PACKAGE_DIR / "scripts").rglob("*"))
        if p.suffix in (".py", ".sh") and not p.name.endswith("_test.py")
        and not p.name.startswith("test_")
    ]


class RuntimePortabilityTest(unittest.TestCase):

    def test_no_new_hardcoded_ipv4_loopback(self) -> None:
        found = {}
        for path in _runtime_scripts():
            hits = find_ipv4_loopback(path.read_text(encoding="utf-8"),
                                      path.suffix)
            if hits:
                found[str(path.relative_to(PACKAGE_DIR))] = hits
        self.assertEqual(
            {
                rel: len(hits)
                for rel, hits in found.items()
            },
            KNOWN_IPV4_LOOPBACK,
            "127.0.0.1 does not exist in IPv6-only containers; fall back to "
            "[::1] next to it. If you fixed a known site, update "
            f"KNOWN_IPV4_LOOPBACK. Found: {found}",
        )

    def test_runtime_scripts_keep_offline_mode(self) -> None:
        offenders = [
            f"{path.relative_to(PACKAGE_DIR)}:{n}"
            for path in _runtime_scripts()
            for n in find_offline_off(path.read_text(
                encoding="utf-8"), path.suffix)
        ]
        self.assertEqual(
            offenders, [],
            "Do not unset or turn off HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE")

    def test_scanner_sanity(self) -> None:
        py = ('"""127.0.0.1 in docstring"""\n'
              'url = "http://127.0.0.1:8000"\n')
        self.assertEqual(find_ipv4_loopback(py, ".py"), [2])
        self.assertEqual(
            find_ipv4_loopback('hosts = ("::1", "127.0.0.1")\n', ".py"), [])
        sh = ("# HF_HUB_OFFLINE=0\n"
              "export HF_HUB_OFFLINE=1\n"
              "export HF_HUB_OFFLINE=0\n"
              "unset TRANSFORMERS_OFFLINE\n")
        self.assertEqual(find_offline_off(sh, ".sh"), [3, 4])
        self.assertEqual(
            find_offline_off('os.environ.pop("HF_HUB_OFFLINE", None)\n',
                             ".py"), [1])


if __name__ == "__main__":
    unittest.main()

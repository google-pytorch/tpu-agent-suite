# TPU Agent Suite vX.Y.Z

<!--
Copy this file to release-notes/vX.Y.Z.md (matching "version" in
package/package.release.json) in the version-bump PR.

These notes are published verbatim to the public
google-pytorch/tpu-agent-suite Release after passing .ci/check_denylist.py.
Write for external users: no internal links, bug or CL numbers, LDAPs, or
private repository/PR references.
-->

## Highlights

-

## New

-

## Changes

-

## Fixes

-

## Install

Ensure [`uv`](https://docs.astral.sh/uv/) or Python 3.12+ is installed, download the archive for your harness (`claude-code` or `antigravity`) below, and install as a zero-repo native plugin:

```bash
tar -xzf tpu-agent-suite-<harness>-vX.Y.Z.tar.gz
python3 tpu-agent-suite-<harness>-vX.Y.Z/framework/installer.py install-plugin
```

Open a new session in your project directory—the first session walks you through TPU compute setup and runs a quick TPU verification check (for legacy workspace-pinned `installer.py install` setups, see `docs/install.md` inside the archive). Verify downloads against `SHA256SUMS`: `sha256sum -c SHA256SUMS --ignore-missing`

# Vendored External Suites

This directory stores per-suite lockfiles (`<suite>.vendor.json`) for external
agent suites vendored as read-only snapshots into `package/`. Each suite's
upstream repository remains the single writable source of truth: do not edit
vendored files directly in this repository, because local changes are flagged by
checksum verification and overwritten on the next sync.

## Lockfile Format

Each `vendor/<suite>.vendor.json` file records the upstream repo and commit,
license (must be `Apache-2.0`), copied subdirectories, and a sorted map of
per-file SHA-256 digests:

```json
{
  "schema_version": 1,
  "suite": "example-suite",
  "repo": "https://github.com/org/example-suite",
  "license": "Apache-2.0",
  "ref": "v0.1.0",
  "commit": "<40-char-commit-sha>",
  "sha256": "<64-char-tarball-sha256>",
  "include_dirs": ["agents", "references", "schemas", "scripts"],
  "exclude_paths": ["schemas/environment.json"],
  "files": {
    "package/agents/example-agent.md": "<64-char-file-sha256>"
  }
}
```

Shared entrypoints such as `package/skills/tpu-agent/SKILL.md` and
`package/references/tpu-agent/workload-triage.md` are never listed in `files`
and remain maintained directly in this repository.

## Naming and Layout Convention

`package/agents/`, `package/schemas/`, and `package/skills/<name>/` must stay
flat (the package compiler rejects subdirectories under `agents/` and
`skills/<name>/`, and only discovers top-level `schemas/*.json`). Prefix those
files with the suite prefix (for example `llmd-*.md`, `llmd-*.json`,
`llmd-*/`), and place `references/`, `scripts/`, and `data/` inside a nested
`<prefix>/` subdirectory (for example `package/scripts/llmd/`).

## Commands

Verify all lockfiles and on-disk SHA-256 digests offline (also run
automatically by `make test-framework`):

```bash
python3 .ci/sync_vendor.py --check
```

Re-sync a suite to its pinned commit (fails if the tarball digest differs):

```bash
python3 .ci/sync_vendor.py --suite <suite>
```

Bump a suite to a new upstream commit (updates tracked files, removes files
deleted upstream, updates the lockfile, and prints the upstream compare URL):

```bash
python3 .ci/sync_vendor.py --suite <suite> --commit <40-char-sha> --ref v0.2.0
```

Test uncommitted changes from a local checkout without modifying the lockfile
(revert tracked files with `git checkout` and remove any newly added untracked
files under `package/` before committing):

```bash
python3 .ci/sync_vendor.py --suite <suite> --from-local ../<suite>
```

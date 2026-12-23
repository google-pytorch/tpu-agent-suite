# Installer: putting a build on the user's machine

> **Design:** [Overview](README.md) · [Package](package.md) · [Package format](package-format.md) · [Framework](framework.md) · **Installer** · [Runtime](runtime.md) · [Enforcement](enforcement.md) · [TPU agent suite](tpu-agent-suite.md)

The installer is the third stage of the [framework](framework.md) pipeline. It
runs on the user's machine, takes one build from the compiler, and puts it
where each harness will find it, in a way that can be cleanly undone. This page
also lists the harnesses the framework builds for.

## Installer

Packages can be installed either as **zero-repo native plugins**
(`installer.py install-plugin` or a harness marketplace, writing nothing into
the user's Git repository and automatically provisioning a managed Python
`>=3.12` host environment via `plugin_env.py`) or via pinned workspace/user
installs (`installer.py install`):

- **Native plugin mode (`install-plugin` / marketplace).** Skills, agents,
  marketplace metadata, and `${CLAUDE_PLUGIN_ROOT}` / `${PLUGIN_ROOT}` hooks
  stay self-contained inside the plugin bundle; on first
  hook entry (`plugin_env.ensure_plugin_seeded`), the runtime links
  `~/.tpu-agent-suite/packages/<name>@<version>` to the plugin root and seeds
  `~/.tpu-agent-suite/environment.json`.
- **Two `installer.py install` scopes (deprecated in `v0.8.0`; scheduled for removal in `v0.9.0`).** `project` installs into a single workspace. `user` installs
  into the harness's home directory, so the agents are available in every
  project.
- **Locations.** Skills, agents and hooks go into the harness's directory;
  everything they read or run goes into the central directory, which holds one
  copy of each version and counts how many workspaces use it. `environment.json`
  and `ownership.json` sit in `.tpu-agent-suite/` with no package directory, so
  a workspace (or the user scope) holds one package; installing a different one
  fails until the first is uninstalled. See
  [Where files live](README.md#where-files-live).
- **Uninstalls from the central store.** Each version's
  `framework/installer.py` is copied into its central directory, so an install can be removed without the
  distribution it came from. The ledger names the package and version.
- **Asks nothing.** The installer checks only the harness version and Python
  packages on the user's machine. Compute is set up and checked by the first
  session (the `compute-setup` guide, through
  `runtime compute setup plan|apply|verify`).
- **Merges, never replaces.** Changes to the harness's config files only add
  entries (merging list-valued JSON settings such as `permissions.deny` by
  union). If an entry would conflict with an existing setting, the install stops
  with an error.
- **Exact uninstall.** `ownership.json` records every file, config key and
  memory block the installer added. Uninstalling removes exactly those, and
  leaves anything the user edited alone.
  Its header (`ledger_schema`, package, version) never changes shape; only
  an installer that knows `ledger_schema` reads the rest, and uninstall goes
  to the installed version's own installer.

## Harness targets

A harness is supported when the framework can build for it and the package's
`package.release.json` declares a range of versions for it, under
`compatibility_targets`. The ranges change with each harness release, so they
are kept there rather than repeated here.

| Harness | Agent file format | Delegation tool | Config the installer writes |
| --- | --- | --- | --- |
| Claude Code | `agents/<name>.md` | `Agent` | `.claude/settings.json`, `.claude/hooks.json` |
| Codex | `agents/<name>.toml` | `spawn_agent`, `collaborationspawn_agent` | `.codex/config.toml`, `.codex/hooks.json` |
| Antigravity | `agents/<name>.md` | `invoke_subagent` | `.agents/hooks.json`, `.agents/plugin.json` (`~/.gemini/config/` at user scope; no path pre-authorization setting) |

- Tool names and hook event names for each harness live in two tables,
  `tool-mappings.json` and `event-mappings.json`. Each harness has one
  adaptor package under `framework/harnesses/`; a test keeps the adaptors
  and the tables naming the same harnesses.
- Each adaptor also declares what its harness can do, in its `__init__.py`.
  [`Capabilities`](../../framework/harnesses/base.py) lists the fields and
  what each one means.

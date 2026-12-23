# Package format: frontmatter, tokens and the manifest

> **Design:** [Overview](README.md) · [Package](package.md) · **Package format** · [Framework](framework.md) · [Installer](installer.md) · [Runtime](runtime.md) · [Enforcement](enforcement.md) · [TPU agent suite](tpu-agent-suite.md)

[Package](package.md) describes the kinds of
[prose unit](README.md#what-a-package-is-made-of) (a skill, agent, reference,
or memory block) and resource. This page describes how they declare what they
need, so the compiler can find, check and bundle them: each unit's frontmatter,
the tokens its text uses for package files, the release manifest, and the
dependency catalogs.

## Frontmatter

Frontmatter is the one place where a prose unit declares what it needs. The
compiler reads all of it, but only a little of it reaches the harness. The
build keeps what the harness needs to list and match a prose unit, such as its
`name` and `description`, and translates some fields into the harness's own
settings: an agent's `tools`, for example, become the harness's native tool
names. The rest is used up during the build. `delegates`, `accepts` and
`produces` become the execution contract appended to the prompt, `references`
and `scripts` decide which files ship, and a reference loses its frontmatter
entirely. The [frontmatter schemas](../../framework/schemas/) are the
authoritative field lists.

| Field | Skill | Agent | Reference | Meaning |
| --- | --- | --- | --- | --- |
| `name`, `description` | required | required | optional | The harness matches a user's request against the description. |
| `tools` | yes | yes | no | Portable tool names, such as `read` or `shell`. For an agent, the build grants only these tools (or sets the agent's sandbox on Codex). For a skill, the `skill-tools` hook limits the main session to these tools while the skill is active. |
| `services` | yes | yes | no | Shared runtime services the prose unit uses, such as `compute` and `journal`; only those add their guidance to its contract. An agent uses only the services it lists. A skill that leaves it out gets every service its tools can use (both need `shell`); write `[]` to opt out. Declaring a service the tools cannot use fails the build, as does declaring `services` on a skill that delegates to nothing (it gets no contract; it runs with its caller's guidance). See [Compiler](framework.md#compiler). |
| `delegates` | yes | yes | yes | The agents, or rarely skills, that this prose unit may start. |
| `references` | yes | yes | yes | Files or directories under `references/`. |
| `scripts` | yes | yes | yes | Files under `scripts/`. |
| `accepts`, `produces` | no | yes | no | The schemas for the agent's request and result. |
| `effort` | no | yes | no | How much the agent thinks (`low` to `max`), on harnesses that let an agent definition set it (Claude Code). Other harnesses use their default. |
| `host_dependencies`, `tpu_dependencies` | yes | yes | yes | Python packages the prose unit needs on the user's machine and on the TPU host, by name only. Versions and extras are pinned centrally. |

A reference's frontmatter is inherited: every prose unit that reads a reference
gains the scripts, references, delegates and dependencies the reference
declares, and this applies transitively. The compiler strips the frontmatter
before the reference ships.

## Tokens

A prose unit's text never spells out a path to a package file; it uses a token
instead. Tokens exist because (i) the real path is not known when the prompt is
written, since it depends on the harness, the install scope and the package
version, (ii) the compiler can check a token, so a misspelled, moved or
undeclared file fails the build rather than a user's session, and (iii) files
can move without anyone editing prose. The compiler replaces each token with
the installed path when it builds for a harness.

| Token | Replaced with |
| --- | --- |
| `{{agent:<name>}}`, `{{skill:<name>}}` | the prose unit to delegate to, in the form the target harness uses to name it |
| `{{reference:<path>}}` | the installed path of a file under `references/` |
| `{{script:<path>}}` | the installed path of a file under `scripts/` |
| `{{data:<path>}}` | the installed path of a file under `data/` that `package.release.json` copies |
| `{{schema:<path>}}` | the installed path of a file under `schemas/` |
| `{{runs}}` | the central runs directory |
| `{{runtime}}` | the command that runs the installed runtime |
| `{{package_tag}}` | this package's `<name>@<version>` |
| `{{harness}}` | the harness being built |
| `{{built-in:ask_user_question}}` | the harness's tool for asking the user a question, or the words "ask the user" on a harness that has none |

The compiler also knows `{{package}}`, the package's install root, but you
should not build paths on it. `verify` rejects `{{package}}/scripts/foo.py`;
write `{{script:foo.py}}` instead, so the compiler can check that the file
exists.

`verify` also rejects a `{{script:..}}` or `{{reference:..}}` token for a file
the document does not declare, a `{{data:..}}` or `{{schema:..}}` token for a
file the manifest does not copy, a package path typed out in prose, and an
unknown token kind (suggesting the closest one). Workspace paths need a prefix
such as `<workspace>/`, or `verify` cannot tell them from a package path
missing its token. The exact rules are in
[package/README.md](../../package/README.md).

## What `package.release.json` holds

`package.release.json` describes a release, not the prose units in it: its
identity, the released `skills`, `copy` (files no prose unit declares but that
must ship, such as `schemas`), install settings (`environment`, the settings
questions and a schema for `environment.json`; `workspace_memory`; `hooks`)
and `compatibility_targets`, the harness versions it supports. See the
[manifest schema](../../framework/schemas/package-manifest.schema.json) for
every field. Variant manifests such as `package.experimental.json`
[`extend`](../../framework/README.md#variant-packages---manifest-extends-add_skills)
it and name only what differs.

Agents, references and dependencies come from frontmatter; every
`schemas/*.json` is registered automatically and ships through `copy`. A
manifest that still uses one of the old fields for them fails `verify`, with an
error that says where that setting lives now.

## How the compiler finds prose units

The compiler starts from the skills that `package.release.json` releases and follows
their frontmatter:

- `delegates` lead to `agents/<name>.md`, or to another skill.
- `references` lead to files or directories under `references/`.
- Every prose unit that reads a reference inherits the reference's declarations.
- Every `schemas/*.json` file is registered, whether or not a prose unit names
  it.
- A file under `agents/`, `references/` or `scripts/` that no released skill
  reaches is left out of the build. `lint` lists such files so you notice them.

`compiler.py translate --skills a,b` builds the named skills instead of the
released ones. Each skill is built with its full delegation tree. You can build
fewer skills, but you cannot build part of a skill, because that would test
something different from what users install.

## Dependencies

- A prose unit lists the Python packages it needs in its frontmatter, by name
  and without versions.
- Two catalogs at the package root pin every version:
  `requirements-client.txt` for the user's machine and `requirements-tpu.txt`
  for the TPU host.
- A build ships both catalogs trimmed to the packages its prose units declare.
- `verify` fails if a catalog entry has no version pin. `lint` warns about a
  catalog entry that no prose unit declares, since that entry will never ship.

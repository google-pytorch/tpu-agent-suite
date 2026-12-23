# Package Ontology

> **Design:** [Overview](README.md) · **Package** · [Package format](package-format.md) · [Framework](framework.md) · [Installer](installer.md) · [Runtime](runtime.md) · [Enforcement](enforcement.md) · [TPU agent suite](tpu-agent-suite.md)

At a high level, each package has two categories of elements. A skill, an
agent, a reference, and a memory block are each a markdown file of instructions
that a model reads; together we call them **prose units**. Everything else in a
package is a **resource**: the scripts that prose units run, the schemas that
describe what agents exchange, the data that scripts read. You write each of
them once, in a harness-neutral form. The framework finds them, checks that
they fit together, and builds them into the native format of every supported
harness. How each unit declares what it needs is in
[Package format](package-format.md).

## In one minute

- There are four types of **prose unit**: skills, agents, references and memory
  blocks. Each is a single markdown file. Skills, agents and references have
  YAML frontmatter.
- Everything else is a **resource**. **Scripts** are programs the prose units
  run, **schemas** describe the JSON that agents exchange, and **data** is what
  scripts read and write.
- **Memory blocks** are unique: no other prose unit uses them directly. The
  installer adds them to the workspace's memory file, and the harness loads
  that file into every session.
- The kind of a prose unit or resource is determined by the directory it lives
  in. There is no separate registry to keep in sync.
- `package.release.json` lists only the skills a release includes. The compiler finds
  every other prose unit, and the resources they need, by following the
  frontmatter of those skills.
- A prose unit's text never spells out a package path. It uses a token, such as
  `{{script:tpu-knowledge-base/index.py}}`, which the compiler replaces with the
  path the file will have once installed.

## The kinds

Prose units:

| Kind | Can a user start it? | Its own context window? | How it communicates | Location |
| --- | --- | --- | --- | --- |
| Skill | yes | no (it runs in the main session) | plain text | `skills/<name>/SKILL.md` |
| Agent | no | yes (isolated) | JSON, checked against its `accepts` and `produces` schemas | `agents/<name>.md` |
| Reference | no | no (it loads into its reader's context) | none | `references/<dir>/<name>.md` |
| Memory | no | no (it loads into its session's context) | none | `memory/<name>.md` |

- **Skill.** A user starts a skill, either by typing its name or by
  describing a task that the harness matches to the skill's description. A
  skill takes plain text and returns plain text. It can delegate to agents,
  load references and run scripts.
- **Agent.** Only a skill or another agent can start an agent. The harness
  gives it a fresh context window, so whatever it reads does not crowd the
  caller's context. It receives a JSON request and returns a JSON result, and
  the runtime checks both against the agent's schemas.
- **Reference.** A document that a skill or agent loads into its own context
  window when its instructions tell it to.
- **Memory.** A block of text loaded into every session so package-wide rules
  reach conversations before a skill is invoked: shipped in `rules/AGENTS.md` on
  Antigravity plugins, injected via `SessionStart` `additionalContext` on
  Claude Code and Codex native plugins, or merged into `CLAUDE.md` / `AGENTS.md`
  by `installer.py install`. The compiler opens each block by saying that it
  applies only to the package's skills and their agents.

Resources:

| Kind | What it is | Location |
| --- | --- | --- |
| Script | a program that prose units run | `scripts/<dir>/<name>` |
| Schema | a JSON Schema for a request or a result | `schemas/<name>.json` |
| Data | files that scripts read or write | `data/<owner>/` |

- **Script.** A deterministic program, usually a Python script and occasionally
  a shell script. It takes command-line arguments and writes its output to
  stdout or to files. Tests for a script live beside it as `*_test.py` and are
  never shipped.
- **Schema.** A JSON schema describing the structure of data exchange between
  prose units and resources; typically, skill/agent -> agent.
- **Data.** Files that scripts read or write, such as a search index or cached
  web pages. Agents never load them directly into their context. Data ships
  only when it is listed under `copy` in `package.release.json`.

## Choosing a kind

When you add new instructions, ask these three questions in order.

```mermaid
flowchart TD
    Q1{"Will the user start it directly?"}
    Q2{"Does it need its own context window?"}
    Q3{"Is it short, with only one reader?"}
    Q1 -->|yes| S["Skill"]
    Q1 -->|no| Q2
    Q2 -->|yes| A["Agent"]
    Q2 -->|no| Q3
    Q3 -->|yes| I["Write it inline in that reader"]
    Q3 -->|no| R["Reference"]
```

- **A skill is an entry point for a user.** Do not turn an internal procedure
  into a skill just to give it a named entry point. A procedure that only other
  instructions read should be a reference.
- **An agent must justify its own context window.** A prose unit may need a
  separate window for many reasons e.g. it should not know what was done by the
  calling prose unit (to avoid undesirable influence or cheating), it reads a
  lot of content (e.g. analyzing a codebase) which can exhaust the caller, it
  generates a lot of content (e.g. running a loop to iterate on code) that the
  caller doesn't need to have in their context. An agent that only routes work
  to other agents does no work of its own, and belongs inside its caller
  (either directly, or as a reference).
- **A reference is the default** for instructions too long to inline. Create
  references when you want to reuse the same set of instructions from many
  other prose units, or you want to load the reference prose only under some
  conditions (to avoid bloating the caller's context window), or you simply
  want to keep each prose unit small and readable.
- **Inline** instructions that are short and have a single reader. A separate
  file whose entire content is one command is a sign something should have
  been inlined.

## Delegation rules

These are our rules as of this writing, mostly due to the limitations imposed by
one or more harnesses. We may relax these, if all the harnesses allow it.

- **A caller reports only when its delegates have.** It may start an agent in
  the foreground or the background, but it does not finish while a child or
  command it launched is still running: on a run the harness will not resume,
  the runtime's idle gate refuses the stop, names the live work, and tells the
  caller to wait, or to stop the work and report the failure.
- **At most three levels deep.** The compiler rejects a chain of delegation
  more than three levels below a released skill, and rejects cycles.
- **Only a skill may ask the user a question.** A skill runs in the
  conversation the user sees. An agent runs out of view while its caller waits
  for its result, so it has no way to reach the user. When an agent needs an
  answer, it returns the status `needs_input` with its question, and the skill
  asks the user. `verify` rejects an agent that declares the ask tool.
- **A skill may delegate to another skill.** This is allowed but should be
  rare. `verify` and `lint` print a warning when it happens.

## Where everything lives

In the repository:

```
package/
├── package.release.json      the release: identity, released skills, install settings
├── default-prompt.md         the starter prompt a harness suggests to new users; used only at build time
├── skills/<name>/SKILL.md    one directory per skill, with no subdirectories
├── agents/<name>.md          one file per agent
├── references/<dir>/         documents that prose units load; subdirectories are allowed
├── scripts/<dir>/            programs that prose units run; *_test.py files beside them never ship
├── schemas/                  JSON schemas; every *.json is registered and shared by the package
├── environment/              the settings questions and their defaults
├── data/<owner>/             files that scripts read or write; ships only through `copy`
├── memory/<name>.md          memory blocks added to CLAUDE.md or AGENTS.md at install; never shipped as files
└── tests/                    package tests; tests/<unit>/ holds one prose unit's checkers and fixtures
```

From source to installation:

```mermaid
flowchart LR
    subgraph src["Source · package/"]
        direction TB
        s1["skills/&lt;name&gt;/SKILL.md"]
        s2["agents/&lt;name&gt;.md"]
        s3["references/ scripts/<br/>schemas/ data/"]
        s4["memory/&lt;name&gt;.md"]
    end
    subgraph dist["Build · dist/&lt;harness&gt;/&lt;package&gt;/"]
        direction TB
        d1["skills and agents<br/>in the harness's format"]
        d3["references/ scripts/ schemas/<br/>data/ framework/"]
    end
    subgraph inst["Installation"]
        direction TB
        i1["workspace or user harness directory<br/>.claude/ · .codex/ · .agents/"]
        i2["central store<br/>~/.tpu-agent-suite/packages/&lt;name&gt;@&lt;version&gt;/"]
        i3["workspace memory file<br/>CLAUDE.md · AGENTS.md"]
    end
    s1 --> d1
    s2 --> d1
    s3 --> d3
    d1 --> i1
    d3 --> i2
    s4 -->|added at install| i3
```

- Skills and agents are installed where the harness looks for them.
- Everything a prose unit reads or runs is installed once per version, in the
  central store, and shared by every workspace.
- Things that do not depend on the package version live beside the central
  store in `~/.tpu-agent-suite/`: `runs/` and `campaigns/`.
- Each workspace or user-scope install keeps `environment.json` and
  `ownership.json` in `.tpu-agent-suite/` (in `~/.tpu-agent-suite/` for user
  scope), so it holds one package at a time. A plugin install keeps only
  `environment.json`, in `~/.tpu-agent-suite/`.

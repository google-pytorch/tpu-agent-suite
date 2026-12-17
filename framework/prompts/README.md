# Prompt documents

This directory holds the text the framework adds to what the model reads. There's one document for each place that text lands. Every block in a document says when it is included.

Package content (`package/**`) isn't here. That's authored per skill and agent. Text meant for people, such as installer and CLI errors, stays in code.

## Documents

| Document | Where its text lands |
|---|---|
| `contract.md` | Appended to agent prompts, and to the `SKILL.md` of skills that delegate |
| `memory.md` | Frames the workspace memory blocks installed into `CLAUDE.md` / `AGENTS.md`; the Antigravity rules file |
| `session-start.md` | Context added to the conversation when a session starts |

A skill that doesn't delegate gets no contract at all. It's a plain document that drives a runtime command. That rule lives in code, not in `contract.md`.

`framework/prompt_text.py` reads these documents. It ships with the runtime, which composes `session-start.md` from the installed bundle.

## Format

A document is a sequence of blocks. Each block starts with a label, an HTML comment at the beginning of a line:

```markdown
<!-- always -->
## Generated execution contract

<!-- requires: agent, accepts -->
- Take the `run_id` from the request, or, if it has none, from the run namespace line in your context.
<!-- requires: delegates, antigravity | note: reading the transcript instead is a context-filling busy-wait -->
- Then end your turn and wait idle: never read the subagent's transcript, ...
```

- **Labels.** Write `<!-- always -->` or `<!-- requires: tag, tag -->` on one line. Add `| note: <text>` only when the reason for a block isn't obvious from its text and someone might otherwise remove or change it by mistake.
- **Blocks.** A block runs from its label to the next label or the end of the file. Every non-blank line belongs to a block, so a document starts with a label.
- **Selection.** A unit gets a block when it has *every* tag the label names. There's no "not", no "or" and no nesting. If a sentence would need one, rewrite it so one version is true for every unit that gets it.
- **Order.** Blocks appear in the order they are written.
- **Joining.** Label lines are dropped and the selected blocks are joined exactly as written. Blank lines in the file are blank lines in the output. When bullets from several blocks should form one list, leave no blank line between those blocks.
- **Values.** `{{name}}` (lowercase words joined by `_`) is filled in by code, once. Inserted values aren't read again, so a JSON example in a value is safe. Lists, schema examples and other formatted data come in as one value each.
- **Comments.** Labels are the only HTML comments allowed. A rendered preview of a document shows exactly the text the model gets.

## Tags and values

Tags are facts about the unit, the harness or the session, such as `shell` or `codex`. Values are the `{{names}}` filled into the text. Each document's tags and values are declared once, in the code that composes it:

| Document | Declared in | Look for |
|---|---|---|
| `contract.md` | `framework/builder/prompt_contracts.py` | `_TAGS` (each tag next to the rule that sets it) and `_VALUES` |
| `memory.md` | `framework/builder/dist_assets.py` | `MEMORY` and `_MEMORY_VALUES` |
| `session-start.md` | `framework/run_state.py` | `SESSION_START`; the tags are set in `_allow_run` in `framework/hooks/actions.py` |

`compiler.py verify` fails if a document uses a tag or value that isn't declared, and composing fails if the code passes one that isn't. To see which tags a skill or agent has on a harness, and the text it gets, run:

```bash
python3 framework/compiler.py explain package <skill-or-agent> --harness <harness>
```

## Adding a block

1. Pick the document for where the text should land.
2. Put the block where it should appear in the output.
3. Label it with `requires:` and the tags a unit must have to get it. Add a short `note:` only if the reason isn't obvious from the text.
4. Use `{{values}}` for anything the code knows: commands, paths, limits, lists. If you need a value or tag that doesn't exist yet, add it where the document's tags and values are declared (see above).
5. Run `python3 framework/compiler.py verify package`, which checks every document's labels, tags and values. To see what a unit gets, run `python3 framework/compiler.py explain package <unit> --harness <harness>`.

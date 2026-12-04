# KB blackout hand patches

Hand-written patches that `kb_blackout.py plan` applies for content that
cannot be scope-tagged yet. Staging (`eval/staging.py`) passes this
directory as `--hand-patches`.

Each patch is a subdirectory with a `patch.json` (`owner`, `expires`
YYYY-MM-DD, `reason`, `applies_to`) and `<package-relative path>.edits.json`
files; see the `kb_blackout.py` module docstring for the format. An expired
patch, or an edit whose target text is gone, fails the plan.

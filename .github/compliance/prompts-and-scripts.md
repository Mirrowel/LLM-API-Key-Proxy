# Prompts and scripts

When a prompt part, manifest or script changes, verify that every reference resolves and that the batteries still describe the truth.

- Every part, inline and skill directive in a changed manifest exists; no orphan part or skill is introduced.
- Every `${VAR}` a part uses is in the renderer's `envsubst` list (workflow or review kit), and the renderer still receives it.
- Scripts referenced by prompts or workflows exist and are staged to `/tmp` where the lane expects them.
- Changed scripts keep their argument contract, `--dry-run`, failure messages and callers; a renamed option updates every caller and prompt.
- The prompt and scrub fixtures are updated when a machine-checked contract changes; a fixture that was relaxed is explained.
- Removed guidance is removed everywhere: no stale part, skill, manifest line or docs pointer survives the change.

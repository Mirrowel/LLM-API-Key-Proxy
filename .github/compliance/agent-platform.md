# Agent platform

When a workflow or action changes, verify that every script, prompt, manifest, artifact and setting the changed step references still exists and stays consistent with the assembly and runtime pipeline.

- New or renamed `run:` references point at files that exist in `.github/scripts/` or at their trusted `/tmp` copies.
- Every value a step reads from `env:` is defined by the workflow, the action, or repository settings; new secrets and variables are documented in `docs/configuration.md` with a safe absent state.
- Prompt parts and manifests referenced by the lane exist, and the renderer's `envsubst` list covers every placeholder the parts use.
- The permission profile still denies what the steps rely on, and the drift check against the example passes.
- Action inputs and outputs are declared and used consistently; no step reads an output that is not produced, and no declared input is silently ignored.
- The fixture battery covers the changed contract: a new lane step, artifact name or state pointer is pinned somewhere that fails when it breaks.
- A workflow change keeps the default-branch trust model: privileged execution stays on the default branch, and PR-triggered copies never receive secrets.

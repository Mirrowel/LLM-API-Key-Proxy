# Documentation

When workflows, setup steps, secrets, variables or user-facing behavior change, the documentation reflects it.

- README and the relevant `docs/` pages describe the new setup, secret, variable or behavior, and the steps are copy-pasteable against the current files.
- The configuration reference lists new variables and secrets with defaults and what an absent value means.
- Commands, flags and examples in the docs still match the scripts and workflows they describe.
- Internal-only refactors do not need a landing-page change; a docs page that describes the changed internal behavior does.

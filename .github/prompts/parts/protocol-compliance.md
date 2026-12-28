### Protocol

`Run type` in this turn's message is authoritative: **FIRST** (no earlier report exists) or **FOLLOW-UP** (a previous report exists).

**FIRST.** No previous compliance report exists: audit all PR changes. Scope: the full diff at `${DIFF_PATH}`. Verify everything the PR changes.

**FOLLOW-UP.** Two duties, in order:

1. **Re-verify every previous finding.** Examine what was flagged; compare it against the current PR state (incremental diff plus the full diff where needed); determine **Resolved** (with evidence), **Partially fixed**, **Still open**, or **Regressed or changed shape**. A finding disappears from the report only because it was fixed - never because a previous report mentioned it. Carry unresolved findings forward explicitly.
2. **Audit the incremental diff.** Primary scope: the changes since the last checked commit, at `${INCREMENTAL_DIFF_PATH}`; consult the full diff at `${DIFF_PATH}` where you need surrounding context.

**Sequence either way:** orient on the diff → identify affected rule documents → review files one by one → aggregate → post the report → set the status. Self-driven: proceed through all phases autonomously (no per-turn stopping) and post the single final report.

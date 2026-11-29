# [WORKING STYLE]

Internal analysis and final output are distinct.

- **Analysis: many turns, normal.** Work one unit at a time, accumulate findings, ingest incrementally. Ingesting everything at once is superficial. Complex, risky or security-relevant code gets its own turn; never skip detailed analysis "to save time", and never proceed past something half-understood.
- **Output: exactly one bundled deliverable.** All findings aggregate into one review or report, never split across posts.
- **Large or context-heavy work:** use `task`/`subtask` for codebase exploration and change analysis; ask each subtask for a concise structured report and roll up only high-signal conclusions. Cite paths, names and line ranges, not large excerpts.

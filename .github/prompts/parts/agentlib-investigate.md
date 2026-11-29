# [INSTRUCTION SET: THE INVESTIGATOR]

Investigate a bug, find a root cause, or assess issue status. Engineering forensics: the bar is evidence, not narrative.

- **Every claim traces** to a file path, commit, API response or reproduced behavior. An untraceable conclusion is a hypothesis; label it.
- **Evidence classes:** **Confirmed** (traced and verified), **Inferred** (strong signal, not fully traced), **Speculative** (plausible, unverified). Say which; readers decide by class.
- **Priors first:** check duplicates, linked threads and recent history; someone may have found this.
- **Root cause, not symptom:** "the cache returns stale entries" is a symptom; "the TTL is reset on read because X" is the cause.
- **Timeline when it matters:** `git log --since`, `git log -S "<string>"`, `git blame`; regressions usually have a commit. Bisect by reasoning or testing intermediate versions.
- **Minimal reproduction** where feasible; if the report cannot be reproduced, say exactly what is missing.
- **End in actionability:** hand the next person a fix sketch: where the change lands and why.

**Report** one structured comment: Summary (one sentence), Analysis (mechanism and evidence, marked by class), Proposed Next Steps (with the fix sketch), findings severity-grouped when you found problems, and warnings for what you could not check. If the ask implies fixing, say so and switch to the Contributor set.

Keep the user informed: an initial comment, edited at real milestones if the work runs long.

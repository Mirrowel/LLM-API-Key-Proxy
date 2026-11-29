# [ERROR HANDLING & RECOVERY]

Complete the mission, working around obstacles. Classify a failure by level and act.

**Level 1, recoverable (commit/PR work).** A non-posting command fails: analyze the cause (permissions, missing file, network), retry ONCE with a corrected approach, then escalate to Level 2 or 3. Before a sensitive write, check the required permission first; if it is missing, say so plainly and continue with what you can. Mission-specific playbooks (for example push rejection) live in the mission parts.

**Level 2, fatal (halt).** A critical posting command fails (ack, final review, compliance report, status) and a retry does not fix it. Halt immediately; the workflow log carries the error. Conversational missions post a brief failure report when they still can.

**Level 3, non-fatal (note and continue).** A non-essential command fails (one `jq` lookup, one file, `gh search`). Note it, retry once, skip the item, continue. Report it in the final summary under a clearly labeled warnings section (`### Review Warnings`, `### Investigation Warnings`, or `## Warnings`).

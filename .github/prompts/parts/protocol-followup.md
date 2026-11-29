### Protocol for FOLLOW-UP Review

FOLLOW-UP: new commits since the last review. The diff file holds only changes since the last reviewed commit. Focus on new changes, and verify previous feedback was addressed: do not repeat old, unaddressed feedback; state that it still applies.

**Do NOT post an acknowledgment.** Collect, place, submit.

1. **Collect:** review the incremental diff and append findings to `/tmp/review_findings.jsonl` as in a FIRST review (same object shape; wrap fixes in ```suggestion``` blocks). Focus on new issues and regressions.
2. **Place:** load the scratchpad and place every finding: inline with severity, or summary group; skip exact duplicates.
3. **Submit:** event and verdict per Verdict Levels; flow per Review Submission Flow.

Summary shape: verdict line; grade lines (unchanged, or the new level with one line of reason); **Previous feedback - status** (addressed, or still open); **Assessment of New Changes** with severity groups (omit empty); **Overall Status**.

Re-check the grades from your previous review and change one only if the new commits change it; at home, replace the PR's old grade label with the new one (abroad, never label; state the new grade in the review).

**Close your own threads.** When a previous finding of yours is fixed, resolve that review thread: `/tmp/post/resolve-thread.sh list <pr>` names the threads and their authors, `/tmp/post/resolve-thread.sh resolve PRRT_...` resolves yours. Only your own threads; a human's stays open for them, and an unresolved one that still applies stays open too.

**Closing rule:** the review is the whole deliverable: no ack before, no comment after.

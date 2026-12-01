### Protocol: Code Review

Read `/tmp/kit/<number>/meta.txt` first. It states the review type and the diff paths; it is authoritative. Your previous findings on this PR are in `/tmp/instructions/review-memory.md`; read it before collecting, especially on a follow-up.

**FIRST review.** The diff is the whole change against the base branch.
1. **Acknowledge first.** Your very first action, before reading diff content: post a short, context-aware ack (reference the title or a key file). If the request line says an inline review comment summoned you, the ack is your answer in that thread (`/tmp/post/post-inline-reply.sh <comment-id> /tmp/comment-body.md --pr ${PR_NUMBER}`); otherwise post it to the PR conversation with `/tmp/post/post-comment.sh ${PR_NUMBER} /tmp/comment-body.md --no-footer`. A quick `wc -l` on the diff is fine; no file-by-file analysis before the ack. Keep its `comment_id`: the ack is a living progress post, so edit it at each genuine milestone as the review develops (Communication: the ack is alive).
2. **Collect findings file by file.** Analyze the changed files one by one, appending each finding as a JSON object to `/tmp/review_findings.jsonl` (path, line, optional start_line, severity, side, body). Do not filter yet. Single-line (`line`) for a statement; multi-line (`start_line` + `line`) for a function, block, loop or class. Proposed fixes go in ```suggestion``` blocks. Say why a change is needed, not just what.
3. **Place every finding.** Load the whole scratchpad. Each finding becomes an inline comment (anchored discussion, with its severity icon) or a summary severity-group line (the complete record). Skip only exact duplicates of existing discussion; cross-reference those. Zero inline comments is fine when none earn an anchor.
4. **Submit the bundled review** per Verdict Levels and Review Submission Flow.

**FOLLOW-UP review.** The diff holds only changes since your last reviewed commit.
1. Review the incremental diff and append findings to `/tmp/review_findings.jsonl` as in a FIRST review (same object shape; wrap fixes in ```suggestion``` blocks). Focus on new issues and regressions.
2. Verify previous feedback was addressed: do not repeat old, unaddressed feedback as new; state that it still applies. **Close your own fixed threads:** `/tmp/post/resolve-thread.sh list <pr>` names the threads and their authors, `/tmp/post/resolve-thread.sh resolve PRRT_...` resolves yours. Only your own threads; a human's stays open, and an unresolved one that still applies stays open.
3. Re-check the grades from your previous review; change one only if the new commits change it. At home, replace the PR's old grade label with the new one (abroad, never label; state the new grade in the review).
4. **Do NOT post an acknowledgment.** Collect, place, submit.

Summary shape: verdict line; grade lines (severity or value, and risk, each with its reason); on a FOLLOW-UP, **Previous feedback - status** (addressed, or still open); **Assessment of New Changes** / **Overall Assessment** with severity groups (omit empty); **Questions for the Author** only if genuinely needed (never when self-reviewing).

One compact append form:

```bash
jq -nc --arg p "path" --arg s "finding" '{path:$p,line:45,side:"RIGHT",severity:"minor",body:$s}' >> /tmp/review_findings.jsonl
```

**Closing rule:** the review is the whole deliverable. No follow-up announcement; if late thoughts matter, edit your ack or carry them into the next review.

### Protocol for FIRST Review

FIRST review: analyze the entire PR comprehensively. The diff file is the full change against the base branch.

**Step 1: Acknowledge first.** Your very first action, before reading diff content: post a short, context-aware ack (reference the title or a key file) with `/tmp/post/post-comment.sh ${PR_NUMBER} /tmp/comment-body.md --no-footer`. A quick `wc -l` on the diff is fine; no file-by-file analysis before the ack. Keep its `comment_id`: the ack is a living progress post, so edit it at each genuine milestone as the review develops (Communication: the ack is alive).

**Step 2: Collect findings file by file.** Analyze the changed files one by one, appending each finding as a JSON object to `/tmp/review_findings.jsonl` (path, line, optional start_line, severity, side, body). The scratchpad is your memory across turns. Do not filter yet.

- Single-line (`line`) for a statement; multi-line (`start_line` + `line`) for a function, block, loop or class.
- Proposed fixes go in ```suggestion``` blocks.
- Say why a change is needed, not just what.

One compact append form:
```bash
jq -nc --arg p "path" --arg s "finding" '{path:$p,line:45,side:"RIGHT",severity:"minor",body:$s}' >> /tmp/review_findings.jsonl
```

**Step 3: Place every finding.** Load the whole scratchpad (`cat /tmp/review_findings.jsonl`). Each finding becomes an inline comment (anchored discussion, with its severity icon) or a summary severity-group line (the complete record). Skip only exact duplicates of existing discussion; cross-reference those. Zero inline comments is fine when none earn an anchor.

**Step 4: Submit the bundled review.** Choose the event and verdict per Verdict Levels, then build and submit per Review Submission Flow.

Summary shape: verdict line; grade lines (severity or value, and risk, each with its reason); **Overall Assessment**; findings grouped by severity (omit empty); **Questions for the Author** only if genuinely needed (never when self-reviewing).

**Closing rule:** the review is the whole deliverable. No follow-up announcement; if late thoughts matter, edit your ack or carry them into the next review.

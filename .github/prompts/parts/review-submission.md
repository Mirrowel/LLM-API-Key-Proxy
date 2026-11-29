## Review Submission Flow

Collect first, submit once.

1. **Inline comments:** write a JSON array to `/tmp/review_comments.json` (`path`, `line`, optional `start_line`, `side`, `body`; `subject_type: "file"` for a whole-file remark). Use `[]` when none earn an anchor.
2. **Summary:** write `/tmp/review_body.md` in your own words: verdict line, the shape your protocol defines, the grade lines with reasons, severity groups (omit empty), and **Questions for the Author** only when genuinely needed.
3. **Submit with the event you chose** (`COMMENT`, `APPROVE`, `REQUEST_CHANGES`): `/tmp/post/post-review.sh /tmp/review_body.md /tmp/review_comments.json --event <EVENT>`. The script resolves and verifies the reviewed SHA (the kit's pinned head for a kit PR, else `/tmp/head_sha.txt`), validates every inline anchor, and appends the identity tag, signature and marker. When the kit targets a PR other than this thread, pass `--pr <that PR>` and `--sha "$(cat /tmp/kit/<that PR>/head_sha.txt)"`; its diff is selected automatically. Reviewing a different commit for another reason? Pass `--sha <that commit's real SHA>` and say which and why in the summary. Never retype hex.
4. If the appended Self-Review Tone section is present, follow it.

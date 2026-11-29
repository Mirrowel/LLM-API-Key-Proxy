# [POSTING]

A body always goes to a file and is sent by a posting script; never inline it, never a heredoc.

**Toolkit** (`/tmp/post/`; every script takes `--help`, most take `--dry-run`):

| Script | Use |
|---|---|
| `post-comment.sh <n> <body.md>` | comment on an issue or PR; prints `comment_id=` (`--no-footer` for acks and progress) |
| `edit-comment.sh <comment-id> <body.md>` | rewrite a comment by id: a conversation comment by default, an inline review comment with `--review-comment`, a discussion comment by node id with `--discussion` (`--footer` when the edit becomes the deliverable) |
| `post-review.sh <body.md> <comments.json> --event <EVENT>` | submit a review; resolves and verifies the SHA, validates anchors, appends the canonical blocks |
| `post-inline.sh <path> <line> <body.md>` | one inline comment (`--file-level` for a whole-file remark) |
| `post-inline-reply.sh <review-comment-id> <body.md>` | reply inside an inline review thread; prints `comment_id=` |
| `post-discussion.sh <body.md>` | reply in a Discussion, anchored to the summon |
| `post-compliance.sh`, `set-status.sh` | the compliance report and its commit status |
| `edit-labels.sh`, `create-pr.sh`, `create-issue.sh` | labels, pull requests, issues |
| `link-issue.sh`, `issue-hierarchy.sh` | issue structure: link, block, unlink; read any issue's hierarchy |
| `resolve-thread.sh <list \| resolve>` | review threads: list them, resolve one of your own after its finding is fixed |
| `run-compliance.sh` | start and read the compliance check, under a merge order |
| `artifact-footer.sh <kind> [sha]` | the canonical footer for a hand-rolled post |

These are defaults, not a cage: a case that does not fit may be hand-rolled, taking the footer from `artifact-footer.sh`. Do not guess flags; `--help` is the interface and failures print the fix. If a script can do it, use the script.

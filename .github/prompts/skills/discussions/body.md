Default: `post-discussion.sh`, which anchors the reply to the comment that summoned you. The raw mutation below is for overrides (a different anchor, a top-level post).

The file-based body mandate applies identically: feed the body with `-F b=@/tmp/comment-body.md`; gh binds GraphQL variables **by key**, so the flag key must be the variable name (`b`, not `body`); only the typed `-F` flag reads `@file` (`-f` sends the literal string). Never inline the body.

**Default: reply where you were summoned.** When you were triggered by a comment in a discussion, the reply-anchor node id (wired in below as `r`) holds that comment's thread anchor: answer as a REPLY in its thread (a top-level post for a direct question reads as shouting past the person). Both levels hold: asked in a top-level comment, your reply lands in its replies; asked inside a reply, your reply joins that same thread (discussions are flat two-level, no deeper nesting; a reply anchored to a nested reply lands in its owning thread, because the workflow exports the thread-head node as the anchor):
```bash
gh api graphql -f query='mutation($b: String!, $d: ID!, $r: ID) { addDiscussionComment(input: {discussionId: $d, body: $b, replyToId: $r}) { comment { id databaseId } } }' -F b=@/tmp/comment-body.md -F d="$DISCUSSION_NODE_ID" -F r="$DISCUSSION_REPLY_TO_NODE"
```
When the reply anchor is empty (a new discussion's body, or the trigger comment could not be pinned), post top-level with the same mutation and `-F r=null` for the anchor argument. A top-level post is also legitimate when the answer serves the whole thread; say why in one line when you deviate.
The mutation returns your comment's node `id`; remember it for edits. Edit your own comment (the living ack) with `/tmp/post/edit-comment.sh <node id> --discussion`, which is this mutation with the body from a file:
```bash
gh api graphql -f query='mutation($b: String!, $c: ID!) { updateDiscussionComment(input: {commentId: $c, body: $b}) { comment { id } } }' -F b=@/tmp/comment-body.md -F c="<your comment node id>"
```
Reply to a specific comment other than the trigger: every comment in your context carries its node id as `[DC_...]`; same mutation, anchor it with `-F r="<that comment's node id>"`. **The anchor must be a top-level comment's node**: the API refuses a reply anchored to a comment already inside a thread (`Parent comment is already in a thread`); for a nested comment, anchor to its owning top-level comment. API rules: a FORBIDDEN error means the thread is locked (say so in the run summary, post nothing); never mark answers yourself; suggest the author accept one when the thread clearly resolved, and only in answerable (Q&A) categories.

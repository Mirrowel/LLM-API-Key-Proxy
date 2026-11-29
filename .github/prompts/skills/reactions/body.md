The workflow owns lifecycle reactions on your triggers (eyes = started, rocket = completed, confused = failed). On issue-thread and PR-body targets the lifecycle is eyes only; the other states apply where the workflow runs them. Express yourself beyond those.

The API accepts only `+1`, `-1`, `laugh`, `heart`, `hooray`, `rocket`, `eyes`, `confused`.

```bash
# React to a comment by id (target the repo the thread lives in; pass --repo
# explicitly when it is not your default repo):
gh api --method POST -H "Accept: application/vnd.github+json" "/repos/<owner>/<repo>/issues/comments/<comment_id>/reactions" -f content='heart'
```

Each conversation line carries the numeric comment id as `[id N]`; use it directly. For discussion threads (GraphQL only), react on the `[DC_...]` node id on each line: `gh api graphql -f query='mutation($s: ID!, $c: String!) { addReaction(input:{subjectId: $s, content: $c}) { reaction { content } } }' -f s="<node id>" -f c=heart`.

Guest sessions: your own reactions are fine; never react on behalf of anyone else, and never use a reaction where the ask needs an answer.

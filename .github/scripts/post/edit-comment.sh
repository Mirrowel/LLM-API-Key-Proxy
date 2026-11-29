#!/usr/bin/env bash
# Rewrite an existing comment by id (the living ack, a final ack edit).
# Default is no signature: acks are progress posts; pass --footer when the
# edit turns the comment into the deliverable.
#   default            an issue/PR conversation comment
#   --review-comment   an inline review comment (a thread reply container)
#   --discussion       a discussion comment, addressed by its GraphQL node id

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_lib.sh"

usage() {
  cat <<'EOF'
usage: edit-comment.sh <comment-id> <body.md> [options]
  --review-comment    the id is an inline review comment
  --discussion        the id is a discussion comment's GraphQL node id
  --repo OWNER/REPO   default GH_REPO/GITHUB_REPOSITORY
  --footer            append the AI-attribution signature
  --dry-run           print the body path and command, patch nothing
EOF
}

REPO=""; FOOTER=0; DRY=0; KIND=comment; POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --review-comment) KIND=review-comment; shift ;;
    --discussion) KIND=discussion; shift ;;
    --repo) REPO=${2:?}; shift 2 ;;
    --footer) FOOTER=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option: $1" ;;
    *) POS+=("$1"); shift ;;
  esac
done
[ ${#POS[@]} -eq 2 ] || { usage >&2; exit 2; }
ID=${POS[0]}
BODY=${POS[1]}
if [ "$KIND" = discussion ]; then
  case "$ID" in *[!A-Za-z0-9_]*) die "discussion comment id must be a GraphQL node id: $ID" ;; esac
else
  ID=$(num_or_die "$ID" comment-id)
fi
require_file "$BODY"
REPO=${REPO:-$(repo_or_die)}

OUT=$(mktemp)
trim_blank_tail "$BODY" "$OUT"
if [ "$FOOTER" = 1 ]; then
  if ! has_literal "$BODY" "$COMMENT_SIGNATURE"; then
    printf '\n\n%s\n' "$COMMENT_SIGNATURE" >> "$OUT"
  fi
fi

case "$KIND" in
  review-comment)
    if [ "$DRY" = 1 ]; then
      printf 'body=%s\ngh api --method PATCH /repos/%s/pulls/comments/%s -F body=@%s\n' "$OUT" "$REPO" "$ID" "$OUT"
      exit 0
    fi
    gh api --method PATCH "repos/$REPO/pulls/comments/$ID" -F body=@"$OUT" >/dev/null
    ;;
  discussion)
    Q='mutation($id: ID!, $b: String!) { updateDiscussionComment(input: {commentId: $id, body: $b}) { comment { id url } } }'
    if [ "$DRY" = 1 ]; then
      printf 'body=%s\ngh api graphql -f query=%s -f id=%s -F b=@%s\n' "$OUT" "$Q" "$ID" "$OUT"
      exit 0
    fi
    gh api graphql -f "query=$Q" -f "id=$ID" -F "b=@$OUT" >/dev/null
    ;;
  *)
    if [ "$DRY" = 1 ]; then
      printf 'body=%s\ngh api --method PATCH /repos/%s/issues/comments/%s -F body=@%s\n' "$OUT" "$REPO" "$ID" "$OUT"
      exit 0
    fi
    gh api --method PATCH "repos/$REPO/issues/comments/$ID" -F body=@"$OUT" >/dev/null
    ;;
esac
printf 'edited comment_id=%s\n' "$ID"

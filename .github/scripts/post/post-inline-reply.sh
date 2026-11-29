#!/usr/bin/env bash
# Reply inside the inline review thread the agent was summoned in. The reply
# is the conversation container of that thread: keep its printed id and grow
# it with edit-comment.sh --review-comment; --footer marks the final edit.
# No diff validation: the thread already exists, so no anchor is chosen.

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_lib.sh"

usage() {
  cat <<'EOF'
usage: post-inline-reply.sh <review-comment-id> <body.md> [options]
  --pr N             pull request number (default PR_NUMBER/THREAD_NUMBER)
  --repo OWNER/REPO  default GH_REPO/GITHUB_REPOSITORY
  --footer           append the AI-attribution signature (the final edit)
  --dry-run          print the command and body path, post nothing
EOF
}

PR=""; REPO=""; FOOTER=0; DRY=0; POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --pr) PR=${2:?}; shift 2 ;;
    --repo) REPO=${2:?}; shift 2 ;;
    --footer) FOOTER=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option: $1" ;;
    *) POS+=("$1"); shift ;;
  esac
done
[ ${#POS[@]} -eq 2 ] || { usage >&2; exit 2; }
ID=$(num_or_die "${POS[0]}" review-comment-id)
BODY=${POS[1]}
require_file "$BODY"
REPO=${REPO:-$(repo_or_die)}
PR=$(num_or_die "${PR:-$(pr_default)}" PR)

OUT=$(mktemp)
trim_blank_tail "$BODY" "$OUT"
if [ "$FOOTER" = 1 ] && ! has_literal "$BODY" "$COMMENT_SIGNATURE"; then
  printf '\n\n%s\n' "$COMMENT_SIGNATURE" >> "$OUT"
fi

if [ "$DRY" = 1 ]; then
  printf 'gh api --method POST /repos/%s/pulls/%s/comments/%s/replies --input %s\n' "$REPO" "$PR" "$ID" "$OUT"
  exit 0
fi

PAYLOAD=$(mktemp)
jq -n --rawfile body "$OUT" '{body: $body}' > "$PAYLOAD"
note "Replying in the inline thread of $REPO#$PR (review comment $ID)"
resp=$(gh api --method POST -H "Accept: application/vnd.github+json" \
  "repos/$REPO/pulls/$PR/comments/$ID/replies" --input "$PAYLOAD") || exit $?
printf 'comment_id=%s url=%s\n' \
  "$(printf '%s' "$resp" | jq -r '.id')" \
  "$(printf '%s' "$resp" | jq -r '.html_url // empty')"

#!/usr/bin/env bash
# Post a pull-request review: body file, inline comments JSON, event.
#
# Prefills what the API needs and appends the canonical footers (identity tag,
# signature, last_reviewed_sha marker) so they cannot be lost. Defaults are
# overridable on purpose: pass --sha to review a different (real) commit,
# --diff to validate against an explicit patch, --no-validate to skip the hunk
# check when no diff is available.

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_lib.sh"

usage() {
  cat <<'EOF'
usage: post-review.sh <body.md> <comments.json> --event COMMENT|APPROVE|REQUEST_CHANGES [options]
  --sha SHA              reviewed commit (default: a complete kit's pinned head,
                         else /tmp/head_sha.txt, else git HEAD; required for a
                         PR other than the thread's when no kit exists)
  --pr N                 pull request number (default PR_NUMBER/THREAD_NUMBER)
  --repo OWNER/REPO      default GH_REPO/GITHUB_REPOSITORY
  --diff FILE            patch used for inline validation (default: discovery)
  --no-validate          skip the inline hunk check entirely
  --allow-missing-sha    permit a SHA absent from the local repository
  --dry-run              print the payload, post nothing
EOF
}

EVENT=""; SHA_ARG=""; PR=""; REPO=""; DIFF_PATH=""; DRY=0; ALLOW=0; VALIDATE=1; PR_EXPLICIT=0
POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --event) EVENT=${2:?}; shift 2 ;;
    --sha) SHA_ARG=${2:?}; shift 2 ;;
    --pr) PR=${2:?}; PR_EXPLICIT=1; shift 2 ;;
    --repo) REPO=${2:?}; shift 2 ;;
    --diff) DIFF_PATH=${2:?}; shift 2 ;;
    --no-validate) VALIDATE=0; shift ;;
    --allow-missing-sha) ALLOW=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option: $1" ;;
    *) POS+=("$1"); shift ;;
  esac
done
[ ${#POS[@]} -eq 2 ] || { usage >&2; exit 2; }
BODY=${POS[0]}; COMMENTS=${POS[1]}

[ -n "$EVENT" ] || die "--event COMMENT|APPROVE|REQUEST_CHANGES is required"
case "$EVENT" in COMMENT|APPROVE|REQUEST_CHANGES) ;; *) die "invalid --event: $EVENT" ;; esac
require_file "$BODY"
require_file "$COMMENTS"
REPO=${REPO:-$(repo_or_die)}
prthread=$(pr_default)
PR=$(num_or_die "${PR:-$prthread}" PR)
# A complete kit for this PR pins its own head; prefer it over the thread's
# /tmp/head_sha.txt so a review of another PR cannot post at the wrong commit.
if [ -z "$SHA_ARG" ] && [ "$(cat "/tmp/kit/$PR/repo.txt" 2>/dev/null)" = "$REPO" ] && [ -f "/tmp/kit/$PR/.complete" ] && [ -f "/tmp/kit/$PR/head_sha.txt" ]; then
  SHA_ARG=$(cat "/tmp/kit/$PR/head_sha.txt")
fi
if [ -z "$SHA_ARG" ] && [ "$PR_EXPLICIT" = 1 ] && [ "$PR" != "$prthread" ]; then
  die "no reviewed SHA for PR #$PR: run the review kit or pass --sha"
fi
# Likewise for inline validation: a cross-PR review must validate against the
# kit's diff, not an ambient DIFF_FILE_PATH for the thread's PR.
if [ -z "$DIFF_PATH" ] && [ "$PR" != "$prthread" ] && [ "$(cat "/tmp/kit/$PR/repo.txt" 2>/dev/null)" = "$REPO" ] && [ -f "/tmp/kit/$PR/.complete" ]; then
  for cand in full_diff.patch incremental_diff.patch; do
    if [ -f "/tmp/kit/$PR/$cand" ]; then DIFF_PATH="/tmp/kit/$PR/$cand"; break; fi
  done
fi
SHA=$(sha_resolve "$SHA_ARG" "$ALLOW")

jq -e 'type == "array"' "$COMMENTS" >/dev/null 2>&1 \
  || die "comments file must be a JSON array (JSONL is not accepted): $COMMENTS"

if [ "$VALIDATE" = 1 ]; then
  validate_comment_json "$COMMENTS" || die "inline comments failed validation; nothing was posted"
fi

OUT_BODY=$(mktemp)
prepare_review_body "$BODY" "$OUT_BODY" "$SHA"
PAYLOAD=$(mktemp)
jq -n --arg event "$EVENT" --arg sha "$SHA" --rawfile body "$OUT_BODY" --slurpfile comments "$COMMENTS" \
  '{event: $event, commit_id: $sha, body: $body, comments: $comments[0]}' > "$PAYLOAD"

COUNT=$(jq 'length' "$COMMENTS")
if [ "$DRY" = 1 ]; then
  note "payload: $PAYLOAD"
  cat "$PAYLOAD"
  exit 0
fi

note "Posting $EVENT review on $REPO#$PR at $SHA ($COUNT inline comment(s))"
resp=$(gh api --method POST -H "Accept: application/vnd.github+json" \
  "repos/$REPO/pulls/$PR/reviews" --input "$PAYLOAD")
review_id=$(printf '%s' "$resp" | jq -r '.id')
review_url=$(printf '%s' "$resp" | jq -r '.html_url // empty')
printf 'review_id=%s url=%s\n' "$review_id" "$review_url"
# Receipt for the post-turn footer verifier: it fetches this review directly
# instead of sleeping and re-listing every review. The verifier checks repo
# and PR before trusting it, so a cross-PR review cannot be verified here.
jq -n --arg repo "$REPO" --arg pr "$PR" --arg id "$review_id" --arg sha "$SHA" \
  --arg url "$review_url" '{repo: $repo, pr: $pr, id: $id, sha: $sha, url: $url}' \
  > "${REVIEW_RECEIPT_PATH:-/tmp/review-receipt.json}"

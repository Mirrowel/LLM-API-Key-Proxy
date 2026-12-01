#!/usr/bin/env bash
# Start the compliance check for a pull request and report its result. The one
# sanctioned way for an agent session to dispatch a workflow (the brief's
# exception): the ref is fixed to the default branch, so the dispatch can never
# run a branch-side copy of the workflow.

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_lib.sh"

usage() {
  cat <<'EOF'
usage: run-compliance.sh <status|start|wait> <pr> [options]
  status   print the compliance-check state and description on the PR's current head
  start    dispatch compliance-check.yml from the default branch for this PR
  wait     block until the state leaves "pending", then print it
  --max-seconds N     for wait (default 100; the cap is 110, one tool call)
  --repo OWNER/REPO   default GH_REPO/GITHUB_REPOSITORY
  --request FILE      for start: attach an exception argument (<= 65535 bytes,
                      multiline allowed; read by the auditor, who rules on it)
  --dry-run           for start
EOF
}

CTX=compliance-check
REPO=""; MAX=100; DRY=0; REQ_FILE=""; POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --max-seconds) MAX=${2:?}; shift 2 ;;
    --repo) REPO=${2:?}; shift 2 ;;
    --request) REQ_FILE=${2:?}; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option: $1" ;;
    *) POS+=("$1"); shift ;;
  esac
done
[ ${#POS[@]} -eq 2 ] || { usage >&2; exit 2; }
VERB=${POS[0]}
case "$VERB" in status|start|wait) ;; *) die "unknown verb: $VERB (status|start|wait)" ;; esac
if [ -n "$REQ_FILE" ] && [ "$VERB" != start ]; then
  die "--request only applies to start (got $VERB)"
fi
if [ -n "$REQ_FILE" ]; then
  [ -f "$REQ_FILE" ] || die "request file not found: $REQ_FILE"
  REQ_BYTES=$(wc -c < "$REQ_FILE" | tr -d ' ')
  [ "$REQ_BYTES" -le 65535 ] || die "request file is ${REQ_BYTES} bytes; the dispatch input caps at 65535"
fi
case "$MAX" in *[!0-9]*) die "--max-seconds must be numeric: $MAX" ;; esac
[ "$MAX" -le 110 ] || die "--max-seconds is capped at 110 (got $MAX): one wait is one tool call"
REPO=${REPO:-$(repo_or_die)}
PR=$(num_or_die "${POS[1]}" "pull request number")

head_sha() { gh api "repos/$REPO/pulls/$PR" --jq '.head.sha'; }

read_state() { # $1 sha -> sets STATE, DESC, URL (silent)
  local sha=$1 resp
  resp=$(gh api "repos/$REPO/commits/$sha/statuses?per_page=100" \
    --jq '[.[] | select(.context == "'"$CTX"'")] | sort_by(.id) | last // {} | {state, description, target_url}') \
    || die "could not read the $CTX status on $sha"
  STATE=$(printf '%s' "$resp" | jq -r '.state // "none"')
  DESC=$(printf '%s' "$resp" | jq -r '.description // ""')
  URL=$(printf '%s' "$resp" | jq -r '.target_url // ""')
}

show_state() { # $1 sha -> prints one result block
  printf 'compliance: %s head: %s\n' "$STATE" "$1"
  [ -n "$DESC" ] && printf 'description: %s\n' "$DESC"
  [ -n "$URL" ] && printf 'report: %s\n' "$URL"
  return 0
}

case "$VERB" in
  status)
    SHA=$(head_sha) || die "could not read the head of PR #$PR"
    read_state "$SHA"
    show_state "$SHA"
    ;;
  start)
    if [ "$DRY" = 1 ]; then
      if [ -n "$REQ_FILE" ]; then
        printf 'gh workflow run compliance-check.yml --repo %s --ref %s -f pr_number=%s -F request=@%s (%s bytes)\n' "$REPO" "${DEFAULT_BRANCH:-<default branch>}" "$PR" "$REQ_FILE" "$REQ_BYTES"
      else
        printf 'gh workflow run compliance-check.yml --repo %s --ref %s -f pr_number=%s\n' "$REPO" "${DEFAULT_BRANCH:-<default branch>}" "$PR"
      fi
      exit 0
    fi
    BRANCH=$(gh api "repos/$REPO" --jq .default_branch) \
      || die "could not resolve the default branch of $REPO"
    if [ -n "$REQ_FILE" ]; then
      gh workflow run compliance-check.yml --repo "$REPO" --ref "$BRANCH" -f pr_number="$PR" -F "request=@$REQ_FILE" \
        || die "dispatch failed: the session token may lack Actions write, the workflow is not on $BRANCH, or the request input is rejected"
    else
      gh workflow run compliance-check.yml --repo "$REPO" --ref "$BRANCH" -f pr_number="$PR" \
        || die "dispatch failed: the session token may lack Actions write, or the workflow is not on $BRANCH"
    fi
    url=""
    for _ in 1 2 3 4; do
      sleep 3
      url=$(gh run list --repo "$REPO" --workflow compliance-check.yml --event workflow_dispatch --limit 1 \
        --json url --jq '.[0].url // empty' 2>/dev/null || true)
      [ -n "$url" ] && break
    done
    printf 'compliance run started from %s' "$BRANCH"
    [ -n "$url" ] && printf ': %s' "$url"
    printf '\n'
    ;;
  wait)
    elapsed=0; polls=0
    while :; do
      SHA=$(head_sha) || die "could not read the head of PR #$PR"
      read_state "$SHA"
      polls=$((polls + 1))
      case "$STATE" in pending|none) ;; *) break ;; esac
      [ $((elapsed + 15)) -gt "$MAX" ] && break
      sleep 15; elapsed=$((elapsed + 15))
    done
    show_state "$SHA"
    printf 'waited: %ss (%s poll%s)\n' "$elapsed" "$polls" "$([ "$polls" = 1 ] && printf '' || printf 's')"
    ;;
esac

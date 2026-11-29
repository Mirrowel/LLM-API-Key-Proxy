#!/usr/bin/env bash
# Review threads on a pull request: list them, resolve the agent's own.
# The identity guard is the point: a human's thread is never resolved from
# here, only a thread whose root comment one of the agent's identities wrote.

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_lib.sh"

usage() {
  cat <<'EOF'
usage: resolve-thread.sh <verb> <args> [options]
  list <pr>                 threads with node id, resolved/outdated, author, path:line
  resolve <thread-id>       resolve one of the agent's own review threads
  --repo OWNER/REPO   default GH_REPO/GITHUB_REPOSITORY
  --dry-run
  The identity set comes from BOT_NAMES_JSON (exported by bot-config.sh);
  without it nothing is resolved.
EOF
}

REPO=""; DRY=0; POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO=${2:?}; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option: $1" ;;
    *) POS+=("$1"); shift ;;
  esac
done
[ ${#POS[@]} -ge 1 ] || { usage >&2; exit 2; }
VERB=${POS[0]}
REPO=${REPO:-$(repo_or_die)}
owner=${REPO%/*}; name=${REPO#*/}

threads_query() { # $1 pr number
  printf 'query { repository(owner: "%s", name: "%s") { pullRequest(number: %s) { reviewThreads(first: 100) { nodes { id isResolved isOutdated path line comments(first: 1) { nodes { author { login } } } } } } } }' \
    "$owner" "$name" "$1"
}

case "$VERB" in
  list)
    [ ${#POS[@]} -eq 2 ] || { usage >&2; exit 2; }
    PR=$(num_or_die "${POS[1]}" "pull request number")
    resp=$(gh api graphql -f query="$(threads_query "$PR")") \
      || die "could not read the review threads of PR #$PR in $REPO"
    printf '%s' "$resp" | jq -r '
      .data.repository.pullRequest.reviewThreads.nodes[]?
      | "THREAD \(.id) resolved=\(if .isResolved then "yes" else "no" end) outdated=\(if .isOutdated then "yes" else "no" end) author=\(.comments.nodes[0].author.login // "?") at=\(.path // "?")\(if .line then ":" + (.line | tostring) else "" end)"'
    ;;
  resolve)
    [ ${#POS[@]} -eq 2 ] || { usage >&2; exit 2; }
    TID=${POS[1]}
    case "$TID" in PRRT_*) ;; *) die "not a review thread node id (expected PRRT_...): $TID" ;; esac
    ME=$(printf '%s' "${BOT_NAMES_JSON:-[]}" | tr -d '\r' | jq -r 'map(ascii_downcase) | join(",")' 2>/dev/null || true)
    [ -n "$ME" ] || die "no identity set: BOT_NAMES_JSON is empty, so nothing is resolved"
    resp=$(gh api graphql -f query="query { node(id: \"$TID\") { ... on PullRequestReviewThread { isResolved comments(first: 1) { nodes { author { login } } } } } }") \
      || die "could not read review thread $TID"
    found=$(printf '%s' "$resp" | jq -r '.data.node != null')
    [ "$found" = true ] || die "review thread not found: $TID"
    resolved=$(printf '%s' "$resp" | jq -r '.data.node.isResolved')
    author=$(printf '%s' "$resp" | jq -r '.data.node.comments.nodes[0].author.login // "" | ascii_downcase')
    [ "$resolved" = false ] || { printf 'already resolved: %s\n' "$TID"; exit 0; }
    case ",$ME," in
      *",$author,"*) ;;
      *) die "thread $TID was started by ${author:-an unknown author}, not by this agent; a human's thread stays open for them" ;;
    esac
    if [ "$DRY" = 1 ]; then
      printf 'mutation resolveReviewThread(threadId: %s)\n' "$TID"
      exit 0
    fi
    gh api graphql -f query='mutation($t: ID!) { resolveReviewThread(input: {threadId: $t}) { thread { id isResolved } } }' -F t="$TID" >/dev/null \
      || die "GitHub refused to resolve $TID (its message above says why)"
    printf 'resolved: %s\n' "$TID"
    ;;
  *)
    die "unknown verb: $VERB (list | resolve)"
    ;;
esac

#!/usr/bin/env bash
# Print a PR's review threads as TSV: root comment id, resolved, outdated,
# resolver login. Used by the turn context to hide resolved and outdated
# threads from the timeline and to report their transitions compactly.
# Read-only; a failed read prints nothing and exits 1 (callers fail soft).

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_lib.sh"
[ $# -ge 2 ] || { echo "usage: review-threads.sh <OWNER/REPO> <pr>" >&2; exit 2; }
REPO=$1; PR=$2
owner=${REPO%/*}; name=${REPO#*/}
gh api graphql -f query="query {
  repository(owner: \"$owner\", name: \"$name\") {
    pullRequest(number: $PR) {
      reviewThreads(first: 100) {
        pageInfo { hasNextPage endCursor }
        nodes { isResolved isOutdated resolvedBy { login }
          comments(first: 1) { nodes { databaseId } } }
      }
    }
  }
}" 2>/dev/null | jq -r '(.data.repository.pullRequest.reviewThreads.nodes // [])[]
  | [ (.comments.nodes[0].databaseId // ""),
      (.isResolved // false), (.isOutdated // false),
      (.resolvedBy.login // "") ] | @tsv' 2>/dev/null
exit 0

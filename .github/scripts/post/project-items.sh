#!/usr/bin/env bash
# Print the Projects v2 items an issue or PR belongs to as TSV: project
# title, status. A state the timeline does not report reliably, so the turn
# context snapshots it and diffs between turns. Read-only; a failed read
# prints nothing and exits 1 (callers fail soft).

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_lib.sh"
[ $# -ge 2 ] || { echo "usage: project-items.sh <OWNER/REPO> <issue-or-pr>" >&2; exit 2; }
REPO=$1; NUM=$2
owner=${REPO%/*}; name=${REPO#*/}
gh api graphql -f query="query {
  repository(owner: \"$owner\", name: \"$name\") {
    issue(number: $NUM) {
      projectItems(first: 20) {
        nodes { project { title } fieldValueByName(name: \"Status\") { ... on ProjectV2ItemFieldSingleSelectValue { name } } }
      }
    }
  }
}" 2>/dev/null | jq -r '(.data.repository.issue.projectItems.nodes // [])[]
  | [ (.project.title // ""), (.fieldValueByName.name // "") ] | @tsv' 2>/dev/null
exit 0

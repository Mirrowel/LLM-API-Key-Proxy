#!/usr/bin/env bash
# Print the Projects v2 items an issue or PR belongs to as TSV: project
# title, status. A state the timeline does not report reliably, so the turn
# context snapshots it and diffs between turns. Read-only; a failed read
# prints nothing and exits 1 (callers fail soft).

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_lib.sh"
[ $# -ge 2 ] || { echo "usage: project-items.sh <OWNER/REPO> <issue-or-pr>" >&2; exit 2; }
REPO=$1; NUM=$2
owner=${REPO%/*}; name=${REPO#*/}

# An issue-number lookup does not resolve a pull request number, so a PR lane
# silently lost its projects. `issueOrPullRequest` resolves both.
query='query($owner:String!,$repo:String!,$number:Int!) {
  repository(owner: $owner, name: $repo) {
    issueOrPullRequest(number: $number) {
      ... on Issue {
        projectItems(first: 20) {
          nodes { project { title } fieldValueByName(name: "Status") { ... on ProjectV2ItemFieldSingleSelectValue { name } } }
        }
      }
      ... on PullRequest {
        projectItems(first: 20) {
          nodes { project { title } fieldValueByName(name: "Status") { ... on ProjectV2ItemFieldSingleSelectValue { name } } }
        }
      }
    }
  }
}'

gh api graphql -f query="$query" -f owner="$owner" -f repo="$name" -F number="$NUM" 2>/dev/null \
  | jq -r '(.data.repository.issueOrPullRequest.projectItems.nodes // [])[]
    | [ (.project.title // ""), (.fieldValueByName.name // "") ] | @tsv' 2>/dev/null
exit 0

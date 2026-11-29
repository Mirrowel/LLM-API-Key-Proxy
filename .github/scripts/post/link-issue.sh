#!/usr/bin/env bash
# Link issues into a hierarchy: sub-issues and blocked-by. GitHub's node ids
# and mutations stay here; the agent passes issue numbers. Relations are
# between issues only: a pull request sits in the structure through the
# issues it closes.

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_lib.sh"

usage() {
  cat <<'EOF'
usage: link-issue.sh <verb> <issues> [options]
  show <issue>                      print the hierarchy block (parent, sub-issues, blockers)
  add-subissue <parent> <child>     make the child a piece of the parent's work
  remove-subissue <parent> <child>
  block <blocked> <blocking>        the first cannot proceed until the second resolves
  unblock <blocked> <blocking>
  --replace-parent   (add-subissue) move a child that already has a parent
  --repo OWNER/REPO   default GH_REPO/GITHUB_REPOSITORY
  --dry-run
EOF
}

REPO=""; DRY=0; REPLACE=0; POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --replace-parent) REPLACE=1; shift ;;
    --repo) REPO=${2:?}; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option: $1" ;;
    *) POS+=("$1"); shift ;;
  esac
done
[ ${#POS[@]} -ge 1 ] || { usage >&2; exit 2; }
VERB=${POS[0]}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=${REPO:-$(repo_or_die)}

case "$VERB" in
  show)
    [ ${#POS[@]} -eq 2 ] || { usage >&2; exit 2; }
    exec bash "$HERE/issue-hierarchy.sh" "$REPO" "$(num_or_die "${POS[1]}" "issue number")"
    ;;
  add-subissue|remove-subissue|block|unblock)
    [ ${#POS[@]} -eq 3 ] || { usage >&2; exit 2; }
    ;;
  *) die "unknown verb: $VERB (show | add-subissue | remove-subissue | block | unblock)" ;;
esac
[ "$REPLACE" = 0 ] || [ "$VERB" = add-subissue ] || die "--replace-parent applies to add-subissue only"

A=$(num_or_die "${POS[1]}" "first issue number")
B=$(num_or_die "${POS[2]}" "second issue number")
[ "$A" != "$B" ] || die "an issue cannot be linked to itself (#$A)"

case "$VERB" in
  add-subissue)    MUT=addSubIssue;    DONE="linked: #$B is now a sub-issue of #$A" ;;
  remove-subissue) MUT=removeSubIssue; DONE="unlinked: #$B is no longer a sub-issue of #$A" ;;
  block)           MUT=addBlockedBy;   DONE="linked: #$B blocks #$A (#$A cannot proceed until #$B resolves)" ;;
  unblock)         MUT=removeBlockedBy; DONE="unlinked: #$B no longer blocks #$A" ;;
esac
if [ "$VERB" = add-subissue ]; then
  INPUT="issueId: <#$A>, subIssueId: <#$B>, replaceParent: $([ "$REPLACE" = 1 ] && printf true || printf false)"
elif [ "$VERB" = remove-subissue ]; then
  INPUT="issueId: <#$A>, subIssueId: <#$B>"
else
  INPUT="issueId: <#$A>, blockingIssueId: <#$B>"
fi

if [ "$DRY" = 1 ]; then
  printf 'mutation { %s(input: { %s }) { __typename } }\n' "$MUT" "$INPUT"
  exit 0
fi

owner=${REPO%/*}; name=${REPO#*/}
resp=$(gh api graphql -f query="query { repository(owner: \"$owner\", name: \"$name\") { a: issue(number: $A) { id } b: issue(number: $B) { id } } }") \
  || die "could not read issues #$A and #$B in $REPO"
ID_A=$(printf '%s' "$resp" | jq -r '.data.repository.a.id // empty')
ID_B=$(printf '%s' "$resp" | jq -r '.data.repository.b.id // empty')
[ -n "$ID_A" ] || die "issue #$A was not found in $REPO"
[ -n "$ID_B" ] || die "issue #$B was not found in $REPO"

case "$VERB" in
  add-subissue)
    QUERY='mutation($a: ID!, $b: ID!, $r: Boolean) { addSubIssue(input: {issueId: $a, subIssueId: $b, replaceParent: $r}) { __typename } }'
    ARGS=(-F a="$ID_A" -F b="$ID_B" -F r="$([ "$REPLACE" = 1 ] && printf true || printf false)") ;;
  remove-subissue)
    QUERY='mutation($a: ID!, $b: ID!) { removeSubIssue(input: {issueId: $a, subIssueId: $b}) { __typename } }'
    ARGS=(-F a="$ID_A" -F b="$ID_B") ;;
  block)
    QUERY='mutation($a: ID!, $b: ID!) { addBlockedBy(input: {issueId: $a, blockingIssueId: $b}) { __typename } }'
    ARGS=(-F a="$ID_A" -F b="$ID_B") ;;
  *)
    QUERY='mutation($a: ID!, $b: ID!) { removeBlockedBy(input: {issueId: $a, blockingIssueId: $b}) { __typename } }'
    ARGS=(-F a="$ID_A" -F b="$ID_B") ;;
esac
gh api graphql -f query="$QUERY" "${ARGS[@]}" >/dev/null \
  || die "GitHub refused the link; its message above says why (a parent already set, a cycle, a missing permission)"
printf '%s\n' "$DONE"

#!/usr/bin/env bash
# Read issue hierarchy (parent, sub-issues, blocked-by, blocking) in one
# GraphQL request and print it as a context block. Read-only and additive:
# a failed read prints a note, never an error, so a lane's context step
# cannot die on it.

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_lib.sh"

usage() {
  cat <<'EOF'
usage: issue-hierarchy.sh <OWNER/REPO> <issue> [<issue>...]
  prints one <issue_hierarchy> block covering every issue named
  --max-children N     relations listed per issue (default 20)
EOF
}

MAXC=20; POS=(); JSON_OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --max-children) MAXC=${2:?}; shift 2 ;;
    --json) JSON_OUT=${2:?}; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option: $1" ;;
    *) POS+=("$1"); shift ;;
  esac
done
[ ${#POS[@]} -ge 2 ] || { usage >&2; exit 2; }
case "$MAXC" in *[!0-9]*) die "--max-children must be numeric: $MAXC" ;; esac
REPO=${POS[0]}
case "$REPO" in */*) ;; *) die "repository must be OWNER/REPO: $REPO" ;; esac

FIELDS="number title state
  parent { number title state }
  subIssuesSummary { total completed }
  subIssues(first: $MAXC) { totalCount nodes { number title state } }
  blockedBy(first: $MAXC) { totalCount nodes { number title state } }
  blocking(first: $MAXC) { totalCount nodes { number title state } }"
aliases=""
for n in "${POS[@]:1}"; do
  case "$n" in *[!0-9]*) die "issue numbers must be numeric: $n" ;; esac
  aliases+="i$n: issue(number: $n) { $FIELDS }"$'\n'
done
owner=${REPO%/*}; name=${REPO#*/}
query="query { repository(owner: \"$owner\", name: \"$name\") { $aliases } }"

read -r -d '' FILTER <<'JQEOF' || true
def clip: if length > 80 then .[0:77] + "..." else . end;
def ref: "#\(.number) \"\((.title // "") | gsub("\\s+"; " ") | clip)\" (\((.state // "?") | ascii_downcase))";
def lst($n): (.nodes | map(ref) | join(", ")) + (if .totalCount > $n then " (+\(.totalCount - $n) more)" else "" end);
.data.repository
| to_entries[]
| select(.key | test("^i[0-9]+$"))
| if .value == null then "#\(.key[1:]) not found or not visible"
  else .value as $i
  | [ (if $i.parent != null then "  parent: " + ($i.parent | ref) else empty end),
      (if $i.subIssues.totalCount > 0 then "  sub-issues (\($i.subIssuesSummary.completed)/\($i.subIssuesSummary.total) done): " + ($i.subIssues | lst($n)) else empty end),
      (if $i.blockedBy.totalCount > 0 then "  blocked by: " + ($i.blockedBy | lst($n)) else empty end),
      (if $i.blocking.totalCount > 0 then "  blocks: " + ($i.blocking | lst($n)) else empty end) ]
  | ($i | ref) + (if length == 0 then ": no parent, no sub-issues, blocks nothing and is blocked by nothing" else "\n" + join("\n") end)
  end
JQEOF

fallback='(the hierarchy could not be read this run)'
errfile=$(mktemp)
trap 'rm -f "$errfile"' EXIT
{
  printf '<issue_hierarchy>\n'
  # gh exits non-zero when the response carries errors beside its data (one
  # unknown number among valid ones); the data is still what is rendered.
  if resp=$(gh api graphql -f query="$query" 2>"$errfile"); then
    :
  elif [ -n "$resp" ]; then
    note "issue-hierarchy: gh reported an error beside usable data: $(tr '\n' ' ' < "$errfile" | cut -c1-300)"
  else
    resp=""
    note "issue-hierarchy: read failed: $(tr '\n' ' ' < "$errfile" | cut -c1-300)"
  fi
  out=""
  if [ -n "$resp" ] && printf '%s' "$resp" | jq -e '.data.repository' >/dev/null 2>&1; then
    out=$(printf '%s' "$resp" | jq -r --argjson n "$MAXC" "$FILTER" 2>"$errfile") || out=""
    [ -z "$out" ] && note "issue-hierarchy: could not render the response: $(tr '\n' ' ' < "$errfile" | cut -c1-300)"
    if [ -n "$JSON_OUT" ]; then
      # Machine form for the turn cursor: relation sets per issue, so a
      # later turn can diff them instead of re-sending the whole block.
      printf '%s' "$resp" | jq --argjson n "$MAXC" '[.data.repository
        | to_entries[] | select(.key | test("^i[0-9]+$")) | select(.value != null)
        | .value as $i | { number: $i.number,
            parent: ($i.parent.number // null),
            subs: [($i.subIssues.nodes // [])[].number],
            blocked_by: [($i.blockedBy.nodes // [])[].number],
            blocking: [($i.blocking.nodes // [])[].number] }]' \
          > "$JSON_OUT" 2>/dev/null || printf '[]' > "$JSON_OUT"
    fi
  fi
  [ -n "$out" ] && printf '%s\n' "$out" || printf '%s\n' "$fallback"
  printf '</issue_hierarchy>\n'
}

#!/usr/bin/env bash
# Delete superseded state archives for one thread.
#
# A thread keeps one archive: the newest one already contains every earlier
# turn of the same session, so older uploads are prefixes of the same
# history. SESSION_STATE_KEEP_HISTORY=true keeps them until their own
# retention expires instead.
#
# Usage: prune-state-artifacts.sh --repo OWNER/REPO --lane LANE --thread THREAD \
#            --keep ARTIFACT_NAME [--dry-run]
#
# Best-effort by design: a listing or delete failure prints a warning and
# never fails the run; the 30-day retention is the backstop.
set -uo pipefail

repo=""; lane=""; thread=""; keep=""; dry_run=0
while [ $# -gt 0 ]; do
  case "$1" in
    --repo) repo=$2; shift 2 ;;
    --lane) lane=$2; shift 2 ;;
    --thread) thread=$2; shift 2 ;;
    --keep) keep=$2; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    *) echo "prune: unknown argument $1" >&2; exit 0 ;;
  esac
done
[ -n "$repo" ] && [ -n "$lane" ] && [ -n "$thread" ] || { echo "prune: repo/lane/thread required" >&2; exit 0; }
[ -n "$keep" ] || { echo "prune: --keep required (never delete the upload this run just made)" >&2; exit 0; }

# Same slug the exporter applies to lane/thread (artifact names carry the slug).
slug() { printf '%s' "$1" | sed -E 's/[^A-Za-z0-9._-]+/-/g; s/^[-._]+//; s/[-._]+$//' | cut -c1-64; }
lane=$(slug "$lane"); thread=$(slug "$thread")

if [ "${SESSION_STATE_KEEP_HISTORY:-}" = "true" ]; then
  echo "prune: keeping history (SESSION_STATE_KEEP_HISTORY=true)"
  exit 0
fi

prefixes="state-${lane}-${thread}- snapshot-${lane}-${thread}-"
names=""
for page in 1 2 3 4 5 6 7 8 9 10; do
  batch=$(gh api "repos/${repo}/actions/artifacts?per_page=100&page=${page}" --jq \
    '.artifacts[] | select(.expired == false) | "\(.id)\t\(.name)"' 2>/dev/null) || {
    echo "::warning::state prune: artifact list failed on page ${page}; skipped"
    exit 0
  }
  [ -n "$batch" ] || break
  names="${names}${batch}
"
  count=$(printf '%s' "$batch" | grep -c . || true)
  [ "$count" -lt 100 ] && break
done

deleted=0; failed=0
while IFS=$'\t' read -r id name; do
  [ -n "$id" ] || continue
  id=${id%$'\r'}; name=${name%$'\r'}
  [ "$name" = "$keep" ] && continue
  match=0
  for p in $prefixes; do
    case "$name" in "$p"*) match=1; break ;; esac
  done
  [ "$match" = 1 ] || continue
  if [ "$dry_run" = 1 ]; then
    echo "prune: would delete $name"
    deleted=$((deleted + 1))
    continue
  fi
  if gh api -X DELETE "repos/${repo}/actions/artifacts/${id}" >/dev/null 2>&1; then
    echo "prune: deleted superseded archive $name"
    deleted=$((deleted + 1))
  else
    echo "::warning::state prune: could not delete $name"
    failed=$((failed + 1))
  fi
done <<EOF
${names}
EOF

suffix=""
[ "$failed" -gt 0 ] && suffix="; failures: ${failed}"
echo "prune: superseded archives removed: ${deleted}${suffix}"
exit 0

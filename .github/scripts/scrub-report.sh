#!/usr/bin/env bash
# scrub-report.sh — render the turn's scrub lines and the detail report from
# the facts scrub-workspace.sh writes.
#
# Usage:
#   scrub-report.sh --facts FILE [--cursor FILE] [--roster FILE]
#                   [--report FILE] [--lines FILE] [--state-out FILE]
#
# --facts       machine-readable findings (KIND<TAB>AREA<TAB>PATH<TAB>DETAIL)
# --cursor      the previous session cursor; its `scrub` key carries the last
#               turn's signatures, so an unchanged finding is announced short
# --roster      optional file of roster logins (one per line), for the change line
# --report      detail report (default /tmp/scrub-report.md), grouped and sorted
# --lines       prompt block for this turn (omitted when there is nothing to say)
# --state-out   JSON to embed in the next cursor (thread_context.py --scrub-state)
#
# Lines are one per family: a full line when the finding is new or changed,
# "<LABEL>: unchanged." when it is byte-identical to the last turn, and
# "<LABEL>: cleared." when it no longer applies. Silence means clean. The
# states: tainted, explained, stale, unverified (no trust anchor resolved,
# so nothing was compared), foreign, clean.
set -euo pipefail

FACTS=/tmp/scrub-facts.tsv
CURSOR=""
ROSTER=""
REPORT=/tmp/scrub-report.md
LINES=""
STATE_OUT=""

while [ $# -gt 0 ]; do
  case "$1" in
    --facts) FACTS=${2:?}; shift 2 ;;
    --cursor) CURSOR=${2:?}; shift 2 ;;
    --roster) ROSTER=${2:?}; shift 2 ;;
    --report) REPORT=${2:?}; shift 2 ;;
    --lines) LINES=${2:?}; shift 2 ;;
    --state-out) STATE_OUT=${2:?}; shift 2 ;;
    *) echo "scrub-report: unknown argument: $1" >&2; exit 2 ;;
  esac
done

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

[ -f "$FACTS" ] || : > "$FACTS"

summary=$(awk -F'\t' '$1=="SUMMARY"{s=$4} END{print s}' "$FACTS")
state=$(printf '%s' "$summary" | tr ';' '\n' | sed -n 's/^state=//p' | tail -1)
kv() { printf '%s' "$summary" | tr ';' '\n' | sed -n "s/^$1=//p" | tail -1; }

for k in TAINT EXPLAINED DATED REMOVED KEPT; do
  awk -F'\t' -v k="$k" '$1==k{print $2"\t"$3"\t"$4}' "$FACTS" | LC_ALL=C sort > "$tmp/$k"
done

sig_taint=$(printf 'state=%s;commits=%s\n' "${state:-clean}" "$(kv commits)"; { cat "$tmp/TAINT"; cat "$tmp/EXPLAINED"; } | LC_ALL=C sort)
sig_dated=$(cat "$tmp/DATED")
sig_removed=$(cat "$tmp/REMOVED")

prev_taint="" prev_dated="" prev_removed="" prev_roster=""
if [ -n "$CURSOR" ] && [ -s "$CURSOR" ]; then
  prev_taint=$(jq -r '.scrub.taint // ""' "$CURSOR" 2>/dev/null | tr -d '\r' || true)
  prev_dated=$(jq -r '.scrub.dated // ""' "$CURSOR" 2>/dev/null | tr -d '\r' || true)
  prev_removed=$(jq -r '.scrub.removed // ""' "$CURSOR" 2>/dev/null | tr -d '\r' || true)
  prev_roster=$(jq -r '.scrub.roster // [] | .[]' "$CURSOR" 2>/dev/null | tr -d '\r' || true)
fi
# An older cursor stored bare logins; skip the comparison once rather than
# inventing role changes for every entry.
case "$prev_roster" in *$'\t'*) ;; *) prev_roster="" ;; esac

cur_roster=""
if [ -n "$ROSTER" ] && [ -s "$ROSTER" ]; then
  cur_roster=$(awk -F'\t' 'NF { role = (NF > 1 ? $2 : "unknown"); gsub(/^[ \t]+|[ \t]+$/, "", $1); if ($1 != "") print $1 "\t" role }' "$ROSTER" | LC_ALL=C sort -u)
fi

anchor=$(kv anchor)
base=$(kv base)
commits=$(kv commits)
files=$(kv files)
areas=$(kv areas)
anchor=${anchor:-main}
base=${base:-$anchor}

out=""
say() { out="${out}$1"$'\n'; }

case "${state:-clean}" in
  tainted)
    if [ -n "$prev_taint" ] && [ "$sig_taint" = "$prev_taint" ]; then
      say "⚠ TAINT: unchanged."
    else
      say "⚠ TAINT: ${commits:-?} commit(s), ${files:-?} file(s) since ${anchor}; areas: ${areas:-?}. Details: /tmp/scrub-report.md"
    fi ;;
  explained)
    if [ -n "$prev_taint" ] && [ "$sig_taint" = "$prev_taint" ]; then
      say "ℹ TAINT explained: unchanged."
    else
      say "ℹ TAINT explained: ${files:-?} changed protected file(s) are trusted platform content from ${base}; merging sets them to that synced state. Details: /tmp/scrub-report.md"
    fi ;;
  unverified)
    # No anchor resolved, so nothing was compared: the count is what was
    # listed, never what changed.
    if [ -n "$prev_taint" ] && [ "$sig_taint" = "$prev_taint" ]; then
      say "⚠ UNVERIFIED: unchanged."
    else
      say "⚠ UNVERIFIED: trust branch '${anchor}' cannot be resolved in this checkout, so nothing was compared: ${files:-?} file(s) listed; areas: ${areas:-none}. Read the listed protected changes yourself; details: /tmp/scrub-report.md"
    fi ;;
  stale)
    if [ -n "$prev_taint" ] && [ "$sig_taint" = "$prev_taint" ]; then
      say "ℹ STALE BASE: unchanged."
    else
      say "ℹ STALE BASE: .github differs from ${anchor}'s tip only because this branch predates its changes. Context, not an alarm."
    fi ;;
  *)
    case "$prev_taint" in
      *"state=tainted"*|*"state=explained"*|*"state=stale"*|*"state=unverified"*) say "TAINT: cleared." ;;
    esac ;;
esac

if [ -s "$tmp/DATED" ]; then
  n=$(wc -l < "$tmp/DATED" | tr -d ' ')
  if [ -n "$prev_dated" ] && [ "$sig_dated" = "$prev_dated" ]; then
    say "ℹ DATED: unchanged."
  else
    say "ℹ DATED: ${n} auto-load file(s) kept at an older trusted edition. Details: /tmp/scrub-report.md"
  fi
elif [ -n "$prev_dated" ]; then
  say "DATED: cleared."
fi

if [ -s "$tmp/REMOVED" ]; then
  n=$(wc -l < "$tmp/REMOVED" | tr -d ' ')
  if [ -n "$prev_removed" ] && [ "$sig_removed" = "$prev_removed" ]; then
    say "REMOVED: unchanged."
  else
    say "REMOVED: ${n} auto-load file(s) (untrusted); copies: /tmp/scrub-quarantine/; details: /tmp/scrub-report.md"
  fi
elif [ -n "$prev_removed" ]; then
  say "REMOVED: cleared."
fi

if [ -n "$cur_roster" ] && [ -n "$prev_roster" ] && [ "$cur_roster" != "$prev_roster" ]; then
  printf '%s\n' "$prev_roster" | awk 'NF' > "$tmp/roster.prev"
  printf '%s\n' "$cur_roster" | awk 'NF' > "$tmp/roster.cur"
  # Removals, then additions, then role changes, each sorted by login.
  diff=$(awk -F'\t' '
      NR == FNR { prev[$1] = $2; next }
      { cur[$1] = $2 }
      END {
        for (l in prev) if (!(l in cur)) print 0 "\t" l "\t-" l " (" prev[l] ")";
        for (l in cur) if (!(l in prev)) print 1 "\t" l "\t+" l " (" cur[l] ")";
        for (l in cur) if ((l in prev) && prev[l] != cur[l]) print 2 "\t" l "\t" l " " prev[l] "→" cur[l];
      }' "$tmp/roster.prev" "$tmp/roster.cur" | LC_ALL=C sort -t "$(printf '\t')" -k1,1n -k2,2)
  total=$(printf '%s\n' "$diff" | grep -c . || true)
  if [ "${total:-0}" -gt 0 ]; then
    shown=$(printf '%s\n' "$diff" | head -6 | cut -f3 | awk 'NR > 1 { printf ", " } { printf "%s", $0 }')
    if [ "$total" -gt 6 ]; then shown="${shown} (+$((total - 6)) more)"; fi
    say "ROSTER changed: ${shown}."
  fi
fi

# --- detail report -----------------------------------------------------------
{
  echo "# Scrub report for this turn"
  echo
  echo "summary: ${summary:-state=clean}"
  echo
  echo "One item per line: PATH <TAB> AREA <TAB> DETAIL (the section names the kind)."
  echo "Read the summary, then only the group you need; never the whole file."
  if [ -s "$tmp/TAINT" ] || [ -s "$tmp/EXPLAINED" ]; then
    echo
    echo "## TAINT (state=${state:-clean}; ${commits:-0} commit(s), ${files:-0} file(s); areas: ${areas:-none}; base: ${base})"
    { cat "$tmp/TAINT"; cat "$tmp/EXPLAINED"; } | awk -F'\t' '{ printf "%s\t%s\t%s\n", $2, $1, $3 }'
  fi
  if [ -s "$tmp/DATED" ]; then
    echo
    echo "## DATED (kept at an older trusted edition)"
    awk -F'\t' '{ printf "%s\t%s\t%s\n", $2, $1, $3 }' "$tmp/DATED"
  fi
  if [ -s "$tmp/REMOVED" ]; then
    echo
    echo "## REMOVED (taken out of the load path; readable as data)"
    awk -F'\t' '{ printf "%s\t%s\t%s\n", $2, $1, $3 }' "$tmp/REMOVED"
  fi
  if [ -s "$tmp/KEPT" ]; then
    echo
    echo "## KEPT (in place; not loaded; untrusted data)"
    awk -F'\t' '{ printf "%s\t%s\t%s\n", $2, $1, $3 }' "$tmp/KEPT"
  fi
} > "$REPORT"

if [ -n "$LINES" ]; then
  if [ -n "$out" ]; then
    mkdir -p "$(dirname "$LINES")"
    { echo "# [SCRUB REPORT FOR THIS TURN]"; echo; printf '%s' "$out"; } > "$LINES"
  else
    rm -f "$LINES"
  fi
fi

if [ -n "$STATE_OUT" ]; then
  mkdir -p "$(dirname "$STATE_OUT")"
  roster_json=$(printf '%s\n' "$cur_roster" | awk 'NF' | jq -R . | jq -s 'sort')
  jq -n --arg summary "${summary:-state=clean}" \
        --arg taint "$sig_taint" \
        --arg dated "$sig_dated" \
        --arg removed "$sig_removed" \
        --argjson roster "$roster_json" \
        '{summary:$summary, taint:$taint, dated:$dated, removed:$removed, roster:$roster}' \
    > "$STATE_OUT"
fi

echo "scrub-report: state=${state:-clean}; lines=$(printf '%s' "$out" | grep -c . || true); report: $REPORT"

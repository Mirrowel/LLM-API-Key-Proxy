#!/usr/bin/env bash
# run-summary.sh - one canonical run summary for the agent lanes.
#
# Renders the step summary from the facts the exporter sealed into
# summary.json (no live URL, no share id - those are capability locators and
# stay in the encrypted meta). The live share is shown as state only; the
# encrypted block is the paste path, and the decryptor's run browser reads
# the same link from the job's annotations.
#
# Usage:
#   bash run-summary.sh --json <summary.json> --title "Thread turn · PR #32"
#        [--status ok|failed] [--thread "PR #32"] [--trigger "mention by @x"]
#        [--session "resumed"] [--meta <share-link.enc>] [--error <file>]
#        [--extra <markdown file>]
# Prints Markdown to stdout; the caller appends it to GITHUB_STEP_SUMMARY.
set -euo pipefail

json=""; title="Agent run"; status=ok; thread=""; trigger=""; session=""
meta=""; error=""; extra=""
while [ $# -gt 0 ]; do
  case "$1" in
    --json) json="${2:-}"; shift 2 ;;
    --title) title="${2:-}"; shift 2 ;;
    --status) status="${2:-ok}"; shift 2 ;;
    --thread) thread="${2:-}"; shift 2 ;;
    --trigger) trigger="${2:-}"; shift 2 ;;
    --session) session="${2:-}"; shift 2 ;;
    --meta) meta="${2:-}"; shift 2 ;;
    --error) error="${2:-}"; shift 2 ;;
    --extra) extra="${2:-}"; shift 2 ;;
    *) echo "run-summary: unknown argument $1" >&2; shift ;;
  esac
done

j() {
  [ -n "$json" ] && [ -s "$json" ] || return 0
  jq -r "$1 // empty" "$json" 2>/dev/null || true
}
fmt_num() {
  awk -v n="${1:-0}" 'BEGIN {
    n = n + 0
    if (n >= 1000000) printf "%.1fM", n / 1000000
    else if (n >= 1000) printf "%.1fk", n / 1000
    else printf "%d", n
  }'
}
fmt_cost() {
  awk -v c="${1:-0}" 'BEGIN {
    c = c + 0
    if (c >= 0.01) printf "$%.2f", c
    else if (c > 0) printf "$%.4f", c
    else printf "$0.00"
  }'
}
fmt_bytes() {
  awk -v b="${1:-0}" 'BEGIN {
    b = b + 0
    if (b >= 1048576) printf "%.1f MB", b / 1048576
    else if (b >= 1024) printf "%d KB", b / 1024
    else printf "%d B", b
  }'
}

icon="✅"
[ "$status" = "failed" ] && icon="❌"

echo "## ${title} · ${icon}"
echo

warnings="$(j '.warnings | if type == "array" then join("; ") else . end')"
if [ -n "$warnings" ]; then
  echo "> [!WARNING]"
  echo "> ${warnings}"
  echo
fi

rows=""
add_row() { rows="${rows}| $1 | $2 |"$'\n'; }

[ -n "$thread" ] && add_row "Thread" "$thread"
[ -n "$trigger" ] && add_row "Trigger" "$trigger"

sessions="$(j '.sessions')"
messages="$(j '.messages')"
if [ -n "$messages" ]; then
  ses_line="${messages} messages"
  [ -n "$sessions" ] && [ "$sessions" != "1" ] && ses_line="${ses_line} · ${sessions} sessions"
  [ -n "$session" ] && ses_line="${ses_line} · ${session}"
  add_row "Session" "$ses_line"
elif [ -n "$session" ]; then
  add_row "Session" "$session"
fi

tin="$(j '.tokens.input')"
if [ -n "$tin" ]; then
  tok="$(fmt_num "$tin") in · $(fmt_num "$(j '.tokens.output')") out"
  reasoning="$(j '.tokens.reasoning')"
  [ -n "$reasoning" ] && [ "$reasoning" != "0" ] \
    && tok="${tok} · $(fmt_num "$reasoning") reasoning"
  cached="$(j '.tokens.cache_read')"
  [ -n "$cached" ] && [ "$cached" != "0" ] && tok="${tok} · $(fmt_num "$cached") cached"
  tok="${tok} · $(fmt_cost "$(j '.tokens.cost')")"
  ttin="$(j '.turn_tokens.input')"
  if [ -n "$ttin" ]; then
    tok="${tok}<br>this turn $(fmt_num "$ttin") in · $(fmt_num "$(j '.turn_tokens.output')") out · $(fmt_cost "$(j '.turn_tokens.cost')")"
  fi
  add_row "Tokens" "$tok"
fi

live_status="$(j '.live.status')"
if [ "$(j '.live')" = "null" ] || [ -z "$live_status" ]; then
  add_row "Live share" "not created"
else
  gated="$(j '.live.gated')"
  live_line="${live_status:-unknown}"
  if [ "$gated" = "true" ]; then live_line="${live_line} · login-gated"
  elif [ "$gated" = "false" ]; then live_line="${live_line} · UNGATED"; fi
  live_line="${live_line} · encrypted link below"
  add_row "Live share" "$live_line"
fi

family="$(j '.family_artifact')"
if [ -n "$family" ]; then
  add_row "Archive" "\`${family}\` · $(fmt_bytes "$(j '.family_bytes')") · 30 days"
fi

snap_art="$(j '.snapshot_artifact')"
if [ -n "$snap_art" ]; then
  add_row "Snapshot" "\`${snap_art}\` · $(fmt_bytes "$(j '.snapshot_bytes')") · 7 days"
else
  snap_note="$(j '.snapshot_note')"
  add_row "Snapshot" "${snap_note:-not stored}"
fi

if [ -n "$rows" ]; then
  echo "| | |"
  echo "|---|---|"
  printf '%s' "$rows"
  echo
fi

if [ -n "$meta" ] && [ -s "$meta" ]; then
  echo "<details><summary>Encrypted live link</summary>"
  echo
  echo '```'
  cat "$meta"
  echo '```'
  echo
  echo "Decrypt with \`python decrypt_share_link.py\` (paste the block), or open it from"
  echo "the same tool's run browser, which reads this run's annotation directly."
  echo
  echo "</details>"
  echo
fi

details=""
add_detail() { details="${details}- $1"$'\n'; }
sid="$(j '.session_id')"
[ -n "$sid" ] && add_detail "session \`${sid}\`"
head="$(j '.head')"
[ -n "$head" ] && add_detail "head \`$(printf '%s' "$head" | cut -c1-10)\`"
ver="$(j '.opencode_version')"
[ -n "$ver" ] && add_detail "opencode ${ver}"
run_id="$(j '.run_id')"; attempt="$(j '.attempt')"
[ -n "$run_id" ] && add_detail "run ${run_id} attempt ${attempt:-1}"
loaded="$(j '.skills.loaded | if type == "array" then join(", ") else . end')"
if [ -n "$json" ] && [ -s "$json" ]; then
  add_detail "prompt skills loaded: ${loaded:-none}"
  installed="$(j '.skills.installed')"
  [ -n "$installed" ] && add_detail "skills installed: ${installed}"
fi
mc_present="$(j '.mc.present')"
if [ -n "$mc_present" ]; then
  if [ "$mc_present" = "true" ]; then
    add_detail "magic context: schema $(j '.mc.schema') · $(j '.mc.size')"
  else
    add_detail "magic context: not archived"
  fi
fi
keep_files="$(j '.keep.files')"
[ -n "$keep_files" ] && add_detail "keep folder: ${keep_files} file(s)"

if [ "$status" = "failed" ]; then
  echo "<details open><summary>Failure</summary>"
  echo
  if [ -n "$error" ] && [ -s "$error" ]; then
    echo '```'
    head -c 2000 "$error"
    echo '```'
  else
    echo "The run failed; see the failing step's log for the reason."
  fi
  echo
  echo "</details>"
  echo
fi

if [ -n "$details" ] || [ -n "$extra" ]; then
  echo "<details><summary>Run details</summary>"
  echo
  printf '%s' "$details"
  if [ -n "$extra" ] && [ -s "$extra" ]; then
    echo
    cat "$extra"
  fi
  echo
  echo "</details>"
fi

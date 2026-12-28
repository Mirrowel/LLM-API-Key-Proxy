#!/usr/bin/env bash
# wip-patch.sh — carry a failed turn's uncommitted work into the keep folder.
#
# Between turns the workspace is rebuilt, so a turn that dies (a failure or
# the job timeout) loses every uncommitted edit and unpushed commit. The
# thread lane calls this script from its trusted /tmp copy, never from the
# workspace:
#   baseline  before the turn: the checked-out commit and the tracked files
#             already missing from the tree (the scrub's removals)
#   save      after a failed or cancelled turn: one patch in the keep folder
#             (wip.patch) and its sidecar (wip.txt). Fixed names, so a later
#             failure replaces the earlier pair; with nothing to save, the
#             earlier pair stays.
#   clear     after a clean turn: removes that pair and nothing else; every
#             other keep file is the agent's to keep or drop.
#
# The patch is `git diff <base>` with the working tree as it stands. Base is
# the last commit a remote already has, so the diff carries the commits this
# turn made that no remote holds plus the uncommitted edits; once everything
# is pushed, base is HEAD and only uncommitted edits remain. Binary changes
# ride along in full, so the patch applies. New untracked files are listed
# by path only. A file the scrub removed before the turn and that is still
# missing is left out: it is not the agent's work, and re-applying its
# deletion would remove it again. Above WIP_MAX_BYTES the patch is cut and
# marked: no longer applicable, still readable.
#
#   env: MIRROBOT_KEEP_DIR (default /tmp/mirrobot-keep),
#        WIP_BASELINE_FILE (default $RUNNER_TEMP/wip-baseline),
#        WIP_MAX_BYTES (default 250880: the keep archive drops a file at 256 KB)
#   exit: 0 on every path; a failed capture must never fail the turn's
#         remaining steps.
set -uo pipefail

KEEP="${MIRROBOT_KEEP_DIR:-/tmp/mirrobot-keep}"
BASELINE="${WIP_BASELINE_FILE:-${RUNNER_TEMP:-/tmp}/wip-baseline}"
MAX_BYTES="${WIP_MAX_BYTES:-250880}"
mode="${1:?usage: wip-patch.sh <baseline|save|clear>}"

cd "$(git rev-parse --show-toplevel 2>/dev/null)" || {
  echo "::warning::wip: not a git repository; nothing to do."
  exit 0
}

case "$mode" in
  baseline)
    start=$(git rev-parse HEAD)
    mkdir -p "$(dirname "$BASELINE")"
    echo "start=$start" > "$BASELINE"
    # NUL-separated and unquoted, so a path with spaces, glob characters or
    # non-ASCII bytes comes back exactly as git stores it.
    git ls-files -d -z > "$BASELINE.missing"
    echo "wip: baseline recorded (start ${start:0:12})."
    ;;

  save)
    if [ ! -s "$BASELINE" ]; then
      echo "::warning::wip: no baseline for this turn; nothing saved."
      exit 0
    fi
    start=$(sed -n 's/^start=//p' "$BASELINE" | head -1)
    # Commits this turn made that no remote-tracking ref holds: the oldest
    # of them sits on the last commit a remote already has.
    unpushed=$(git rev-list "${start}..HEAD" --not --remotes 2>/dev/null | tail -1)
    if [ -n "$unpushed" ]; then
      base=$(git rev-parse "${unpushed}^")
      base_note="$base (the last commit a remote already has)"
    else
      base="HEAD"
      base_note="none beyond HEAD: everything committed is on a remote, the patch holds uncommitted edits only"
    fi
    # A file still missing was removed before the turn: not the agent's
    # work. One that is back was restored or rewritten since, so it counts.
    excludes=()
    if [ -f "$BASELINE.missing" ]; then
      mapfile -d '' missing < "$BASELINE.missing"
      for p in ${missing[@]+"${missing[@]}"}; do
        [ -e "$p" ] && continue
        # literal: a path is never a glob, so excluding a[b].md leaves ab.md in.
        excludes+=(":(exclude,literal)$p")
      done
    fi
    # --binary: without it a changed binary file is a stub git apply refuses.
    patch=$(git diff --binary --no-color "$base" -- . ${excludes[@]+"${excludes[@]}"} 2>/dev/null || true)
    untracked=$(git ls-files --others --exclude-standard 2>/dev/null | head -200)
    if [ -z "$patch" ] && [ -z "$untracked" ]; then
      echo "wip: nothing uncommitted or unpushed; nothing saved."
      exit 0
    fi
    bytes=$(printf '%s' "$patch" | wc -c | tr -d ' ')
    state="complete"
    mkdir -p "$KEEP"
    if [ "$bytes" -gt "$MAX_BYTES" ]; then
      # Cut mid-line on purpose and write no trailing newline: the file ends
      # exactly at the limit.
      printf '%s' "$patch" | head -c "$MAX_BYTES" > "$KEEP/wip.patch"
      state="CUT at the size limit: the tail is lost, so git apply will refuse it; read it instead"
    else
      printf '%s\n' "$patch" > "$KEEP/wip.patch"
    fi
    {
      echo "Work in progress from the turn that did not finish (run ${GITHUB_RUN_ID:-local})."
      echo "branch: $(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?')"
      echo "head: $(git rev-parse HEAD) (the turn started at $start)"
      echo "base: $base_note"
      echo "new files, content not saved: ${untracked:-none}"
      echo "patch: $bytes byte(s), $state"
    } > "$KEEP/wip.txt"
    echo "wip: saved $bytes byte(s) to $KEEP/wip.patch ($state)."
    ;;

  clear)
    if [ -e "$KEEP/wip.patch" ] || [ -e "$KEEP/wip.txt" ]; then
      rm -f -- "$KEEP/wip.patch" "$KEEP/wip.txt"
      echo "wip: the earlier pair is dropped (the turn ended cleanly)."
    fi
    ;;

  *)
    echo "::warning::wip-patch.sh: unknown mode '$mode' (ignored)."
    ;;
esac
exit 0

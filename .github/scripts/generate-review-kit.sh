#!/usr/bin/env bash
# generate-review-kit.sh — self-serve review context kit for ANY PR in this repo.
#
# Called by the thread-turn workflow (pre-session, for the thread's PR) AND by
# the agent itself (any PR number, from any thread - "review PR #42" asked in
# an unrelated issue works identically). Generates everything a review needs:
#   - review type (FIRST / FOLLOW-UP) from THIS agent's last review marker
#   - full diff (+ incremental diff on FOLLOW-UP) as navigable files
#   - head-SHA file for the target PR (kit-scoped, never clobbers the
#     thread's own /tmp/head_sha.txt)
#   - the review instruction sets + review memory, assembled from the SAME
#     trusted parts the pr-review workflow uses, values baked in
#   - the three discussion blocks (previous reviews / history / thread)
#
# Contract:
#   $1      : PR number (required)
#   env in  : GH_TOKEN (required), GITHUB_REPOSITORY (required),
#             BOT_NAMES_JSON (optional; default = this agent's identities),
#             ELEVATED_REVIEWS_COUNT (optional, default 1)
#   files   : /tmp/kit/<pr>/... (diffs, head_sha.txt; context.env exists
#            only transiently during generation and is deleted after the
#            review-memory extraction),
#             /tmp/instructions/review.md + review-memory.md, and
#             /tmp/kit/<pr>/meta.txt (type, head, last reviewed, diff paths)
#             (kit writes these for the TARGET pr - re-run the kit to switch)
#   stdout  : KIT RESULT summary (type + paths + sizes) - the caller reads
#             this to decide which instruction file to load
#   exit    : 0 success; 1 usage/fetch failure (message on stdout)
set -uo pipefail

PR="${1:-}"
# Repo resolution: KIT_REPO (guest sessions pass the FOREIGN repo) wins,
# then GH_REPO (gh's own default-repo variable), then GITHUB_REPOSITORY
# (home sessions). Never attempt to override GITHUB_REPOSITORY itself -
# GitHub silently ignores assignments to GITHUB_* default variables
# (live-caught 2026-09-15: the override LOOKED set in step env while the
# process kept the home repo, killing every guest kit run).
REPO="${KIT_REPO:-${GH_REPO:-${GITHUB_REPOSITORY:-}}}"
if [ -z "$PR" ] || [ -z "$REPO" ] || [ -z "${GH_TOKEN:-}" ]; then
  echo "KIT ERROR: usage: generate-review-kit.sh <pr_number> (needs GH_TOKEN and KIT_REPO or GITHUB_REPOSITORY in env)"
  exit 1
fi
case "$PR" in ''|*[!0-9]*) echo "KIT ERROR: PR number must be numeric, got '$PR'"; exit 1;; esac

# Lists are LOWERCASE by convention; every comparison downcases the login
# side - GitHub logins are case-insensitive and the API returns canonical
# casing (a rename rewrites history's casing too).
BOT_NAMES_JSON="${BOT_NAMES_JSON:-[\"mirrobot-agent\",\"mirrobot-agent[bot]\"]}"
KIT_DIR="/tmp/kit/$PR"
mkdir -p "$KIT_DIR" /tmp/instructions
# A run in progress must never be mistaken for a complete kit by a posting
# script: the markers are written only after every artifact exists.
rm -f "$KIT_DIR/.complete"

pr_json=$(gh api "/repos/$REPO/pulls/$PR" 2>/dev/null) || {
  echo "KIT ERROR: cannot fetch PR #$PR in $REPO (not found, no access, or API failure)"
  exit 1
}

# REST pulls payloads carry .head.sha; GraphQL carries .headRefOid. Accept
# either (live-caught 2026-09-15: reading .headRefOid from REST silently
# yielded "null" - the kit's head_sha.txt shipped a 5-byte null and the
# PR context said "head: null" while home worked only because the workflow
# wrote the root /tmp/head_sha.txt itself). A kit that cannot pin the head
# SHA fails LOUDLY - never write a null marker downstream flows will trust.
PR_HEAD_SHA=$(printf '%s' "$pr_json" | jq -r '.headRefOid // .head.sha // empty')
if [ -z "$PR_HEAD_SHA" ] || [ "$PR_HEAD_SHA" = "null" ]; then
  echo "KIT ERROR: could not resolve the PR head SHA for #$PR in $REPO - refusing to generate a kit with an unpinned head."
  exit 1
fi
PR_BASE=$(printf '%s' "$pr_json" | jq -r '.base.ref')
PR_AUTHOR=$(printf '%s' "$pr_json" | jq -r '.user.login')
PR_TITLE=$(printf '%s' "$pr_json" | jq -r '.title')
# Self-review detection mirrors the workflow: lowercase login, exact identity set.
PR_IS_SELF=false
if printf '%s' "$BOT_NAMES_JSON" | jq -e --arg a "$(printf '%s' "$PR_AUTHOR" | tr '[:upper:]' '[:lower:]')" 'map(ascii_downcase) | index($a) != null' >/dev/null 2>&1; then
  PR_IS_SELF=true
fi

# --- review type: latest review by THIS agent carrying the marker ----------
# (single retry: GitHub intermittently 500s this endpoint; a failed fetch
# degrades to FIRST = full-diff review, which is safe but wasteful)
# Memory-bounded: jq sits OUTSIDE gh api and streams page documents one at a
# time, keeping ONLY this agent's review bodies (a 300-review PR never lands
# whole in shell memory); reviews arrive chronologically, so the LAST marker
# in the stream is the newest.
# HIDDEN = GONE: minimized reviews never count as reviewed coverage. The
# node-id join below drops them; a failed hidden-state fetch warns and
# proceeds unfiltered (fail-open here only loses hide-fidelity, never data).
LAST_REVIEWED_SHA=""
HIDDEN_REVIEWS='[]'
if [ -x /tmp/minimized-nodes.sh ]; then
  HIDDEN_REVIEWS=$(bash /tmp/minimized-nodes.sh "$PR" 2>/dev/null | jq '.reviews // []' 2>/dev/null) || HIDDEN_REVIEWS='[]'
  [ -n "$HIDDEN_REVIEWS" ] || HIDDEN_REVIEWS='[]'
fi
bot_review_bodies() {
  # Streams THIS agent's review bodies (chronological, newest last) without
  # ever holding a full review list in memory: jq sits on the pipe outside
  # gh api and passes page documents through one at a time.
  gh api "/repos/$REPO/pulls/$PR/reviews" --paginate 2>/dev/null |
    jq -r --arg bots "$BOT_IDS_CSV" --argjson hidden "$HIDDEN_REVIEWS" \
      '.[] | .node_id as $nid | select(($hidden | index($nid)) == null) | select((.user.login // "" | ascii_downcase) as $u | ($bots | split(",") | index($u))) | (.body // "")'
}
BOT_IDS_CSV=$(printf '%s' "$BOT_NAMES_JSON" | jq -r 'join(",")')
for _attempt in 1 2; do
  # A 5xx from gh fails the substitution (pipefail) and retries; a
  # marker-less stream (genuine FIRST review) is SUCCESS with no output.
  if marker_stream=$(bot_review_bodies); then
    break
  fi
  sleep 2
done
if [ -n "${marker_stream:-}" ]; then
  # Rebase ladder (same doctrine as pr-review.yml): walk ALL marker SHAs
  # newest-first and anchor on the NEWEST REACHABLE reviewed state. After a
  # force-push the old SHAs are orphaned; anchoring on one would present a
  # full diff as "incremental". Newest reachable wins; none reachable ->
  # FOLLOW-UP awareness + full diff + an explicit rebase note.
  git fetch origin "pull/$PR/head" >/dev/null 2>&1 || true
  PR_HEAD_OBJ="${PR_HEAD_SHA:-$(git rev-parse FETCH_HEAD 2>/dev/null || echo "")}"
  all_markers=$(printf '%s\n' "$marker_stream" | grep -o 'last_reviewed_sha:[a-f0-9]\{7,40\}' | cut -d: -f2 | awk 'NF' | tac)
  if [ -n "$PR_HEAD_OBJ" ] && [ -n "$all_markers" ]; then
    for cand in $all_markers; do
      if git cat-file -e "$cand" 2>/dev/null && git merge-base --is-ancestor "$cand" "$PR_HEAD_OBJ" 2>/dev/null; then
        LAST_REVIEWED_SHA="$cand"
        break
      fi
    done
    if [ -z "$LAST_REVIEWED_SHA" ]; then
      newest_mark=$(printf '%s\n' "$all_markers" | head -1)
      REBASE_CONTEXT="NOTE - branch history was rewritten (force-push/rebase) after the last review (newest reviewed state ${newest_mark:0:10} is unreachable from the current head), so no incremental diff exists. The FULL diff is provided. Your prior reviews are in the review-memory blocks: reconstruct what still applies yourself - verify earlier findings against the new state and review the full delta knowingly."
      export REBASE_CONTEXT
    fi
  else
    # No head object to test against: keep the classic newest-marker behavior.
    LAST_REVIEWED_SHA=$(printf '%s\n' "$all_markers" | head -1)
  fi
fi
if [ -n "$LAST_REVIEWED_SHA" ]; then
  REVIEW_TYPE="FOLLOW-UP"
elif [ -n "${REBASE_CONTEXT:-}" ]; then
  # Reviews exist but every reviewed state is unreachable: this is a
  # re-review with full scope, not a virgin FIRST.
  REVIEW_TYPE="FOLLOW-UP"
else
  REVIEW_TYPE="FIRST"
fi

# --- diffs (fetch the PR head AND the base ref; three-dot full diff) -------
git fetch origin "$PR_BASE" >/dev/null 2>&1 || true
git fetch origin "pull/$PR/head" >/dev/null 2>&1 || {
  echo "KIT ERROR: cannot fetch pull/$PR/head"
  exit 1
}
FULL_DIFF="$KIT_DIR/full_diff.patch"
git diff --full-index "origin/$PR_BASE...FETCH_HEAD" > "$FULL_DIFF" 2>/dev/null || git diff --full-index "origin/$PR_BASE..FETCH_HEAD" > "$FULL_DIFF"
# Compact per-file list, git-native (the files API's additions/deletions go
# null on huge PRs and mislabel source files as binary - live-caught
# 2026-09-15). The prompt carries only a one-line summary; this file is the
# on-demand index the summary points at. Same compact shape the prompt's
# regenerate recipe produces (no %-formats: safe inside any printf).
NS_TMP="$KIT_DIR/.numstat.tmp"
git diff --numstat "origin/$PR_BASE...FETCH_HEAD" > "$NS_TMP" 2>/dev/null || true
git diff --name-status "origin/$PR_BASE...FETCH_HEAD" 2>/dev/null | awk -F'\t' '
  NR==FNR { n[$3] = $1 "/" $2; next }
  {
    s = substr($1,1,1)
    p = $NF
    if (s ~ /[CR]/) s = "M"
    c = (p in n) ? n[p] : "0/0"
    print s, p, (c ~ /^-/ ? "(binary)" : "+" c)
  }
' "$NS_TMP" > "$KIT_DIR/changed-files.txt"
rm -f "$NS_TMP"
INCREMENTAL_DIFF=""
if [ "$REVIEW_TYPE" = "FOLLOW-UP" ]; then
  INCREMENTAL_DIFF="$KIT_DIR/incremental_diff.patch"
  if [ -n "$LAST_REVIEWED_SHA" ] && git diff --full-index "$LAST_REVIEWED_SHA..FETCH_HEAD" > "$INCREMENTAL_DIFF" 2>/dev/null; then
    :
  else
    # No reachable anchor (rebase/force-push) or diff failure: the incremental
    # file IS the full diff - say so INSIDE the file (the followup protocol
    # otherwise asserts it reads only incremental changes).
    cp "$FULL_DIFF" "$INCREMENTAL_DIFF"
    { printf '%s\n' "[NOTE: no reachable last-reviewed state; this is the FULL PR diff against the base branch, not an incremental one. Review it with first-review thoroughness.]"; cat "$INCREMENTAL_DIFF"; } > "$INCREMENTAL_DIFF.note" 2>/dev/null && mv "$INCREMENTAL_DIFF.note" "$INCREMENTAL_DIFF"
    echo "KIT NOTE: no reachable last-reviewed state - incremental diff fell back to the full diff"
    LAST_REVIEWED_SHA=""
  fi
fi

# Split-not-truncate: oversized diffs become navigable parts + an index AT the
# same path (the agent's prompts tell it to detect the index and read parts
# selectively). Sibling trusted artifact; skip silently when absent so the kit
# still works under older artifact sets.
if [ -f /tmp/split-diff.sh ]; then
  bash /tmp/split-diff.sh "$FULL_DIFF" "${DIFF_SPLIT_BYTES:-1000000}" >/dev/null
  [ -n "$INCREMENTAL_DIFF" ] && bash /tmp/split-diff.sh "$INCREMENTAL_DIFF" "${DIFF_SPLIT_BYTES:-1000000}" >/dev/null
fi

# --- discussion blocks (shared machinery, GITHUB_ENV redirected to a file) --
# Parse the GITHUB_ENV-style file with awk - NEVER source it: heredoc content
# can contain arbitrary markdown (parens, backticks, quotes) that a shell
# `source` would execute.
extract_env_var() { # $1 file, $2 var name -> prints heredoc value
  awk -v v="$2" '
    index($0, v "<<") == 1 {
      delim = substr($0, length(v) + 3)
      while ((getline line) > 0) {
        if (line == delim) exit
        print line
      }
      exit
    }
  ' "$1"
}
# Always refresh: a re-run (e.g. the agent re-running the kit after posting
# its own review) must see the new discussion state, so any stale context.env
# from a previous run is discarded first (fetch appends to GITHUB_ENV, so
# reuse would both duplicate and serve stale review memory).
if [ -f /tmp/fetch-pr-discussion.sh ]; then
  rm -f "$KIT_DIR/context.env"
  GITHUB_ENV="$KIT_DIR/context.env" BOT_NAMES_JSON="$BOT_NAMES_JSON" \
    ELEVATED_REVIEWS_COUNT="${ELEVATED_REVIEWS_COUNT:-1}" \
    QUERY_REPO="$REPO" \
    bash /tmp/fetch-pr-discussion.sh "$PR" >/dev/null 2>&1 || echo "KIT NOTE: discussion fetch degraded - review memory may be empty"
fi
if [ -f "$KIT_DIR/context.env" ]; then
  PREVIOUS_BOT_REVIEWS=$(extract_env_var "$KIT_DIR/context.env" PREVIOUS_BOT_REVIEWS)
  AGENT_REVIEW_HISTORY=$(extract_env_var "$KIT_DIR/context.env" AGENT_REVIEW_HISTORY)
  # Byproduct hygiene (live-caught 2026-09-15: an agent curiosity-read
  # context.env - it carries a duplicate thread dump and a misleading name;
  # nothing needs it after this extraction). Delete immediately.
  rm -f "$KIT_DIR/context.env"
fi
PREVIOUS_BOT_REVIEWS="${PREVIOUS_BOT_REVIEWS:-none}"
AGENT_REVIEW_HISTORY="${AGENT_REVIEW_HISTORY:-none}"

# --- instruction sets (trusted parts; same source as pr-review) ------------
PULL_REQUEST_CONTEXT="PR #$PR: $PR_TITLE by $PR_AUTHOR (base: $PR_BASE, head: $PR_HEAD_SHA)"
if [ -n "$(printf '%s' "$pr_json" | jq -r '.body // empty')" ]; then
  PULL_REQUEST_CONTEXT="$PULL_REQUEST_CONTEXT

$(printf '%s' "$pr_json" | jq -r '.body')"
fi
# Hierarchy of the issues this PR closes (parent, sub-issues, blockers):
# additive; skipped silently when the toolkit is not staged.
closing_refs=$(gh pr view "$PR" --repo "$REPO" --json closingIssuesReferences --jq '.closingIssuesReferences[].number' 2>/dev/null || true)
if [ -n "$closing_refs" ]; then
  hblock=$(bash "${POST_DIR:-/tmp/post}/issue-hierarchy.sh" "$REPO" $closing_refs 2>/dev/null || true)
  if [ -n "$hblock" ]; then
    PULL_REQUEST_CONTEXT="$PULL_REQUEST_CONTEXT

$hblock"
  fi
fi
# Identity display vars (same derivation as bot-config; BOT_NAMES_JSON is
# in env from the workflow, lowercased there, so recover a display-case
# primary from the raw variable when present, else fall back to the set).
BOT_IDENTITY_LIST=$(printf '%s' "${BOT_NAMES_JSON:-[\"mirrobot-agent\",\"mirrobot-agent[bot]\"]}" | jq -r 'join(",")')
BOT_IDENTITY_PRIMARY=$(printf '%s' "${BOT_IDENTITIES_INPUT:-}" | tr ',;' '\n\n' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' | awk 'NF' | head -1)
[ -n "$BOT_IDENTITY_PRIMARY" ] || BOT_IDENTITY_PRIMARY=$(printf '%s' "$BOT_NAMES_JSON" | jq -r '.[0]')
export BOT_IDENTITY_LIST BOT_IDENTITY_PRIMARY
RVARS='${DIFF_FILE_PATH} ${INCREMENTAL_DIFF_PATH} ${LAST_REVIEWED_SHA} ${PR_HEAD_SHA} ${PREVIOUS_BOT_REVIEWS} ${AGENT_REVIEW_HISTORY} ${PR_NUMBER} ${GITHUB_REPOSITORY} ${THREAD_NUMBER} ${PR_AUTHOR} ${REVIEW_TYPE} ${PULL_REQUEST_CONTEXT} ${BOT_IDENTITY_LIST} ${BOT_IDENTITY_PRIMARY} ${REBASE_CONTEXT} ${LABEL_PALETTE}'
# The review instruction sets are assembled for both lanes. At home the
# workflow has exported the repository's live labels; a guest session has
# none, and never labels a foreign repository. ONE signal decides guest:
# the kit's repo versus the platform repo (the same signal as the guest
# addendum below), never the presence of a palette.
GUEST_SESSION=0
if [ "$REPO" != "${GITHUB_REPOSITORY:-}" ]; then GUEST_SESSION=1; fi
if [ "$GUEST_SESSION" = 1 ]; then
  export LABEL_PALETTE="${LABEL_PALETTE:-(guest session: never label this repository)}"
else
  export LABEL_PALETTE="${LABEL_PALETTE:-(no label palette rendered for this run: state grades and apply nothing)}"
fi
SKILL_SKIP=""
[ "$GUEST_SESSION" = 1 ] && SKILL_SKIP=labels
export THREAD_NUMBER="$PR"
if [ -f /tmp/assemble-prompt.sh ]; then
  bash /tmp/assemble-prompt.sh review-memory-instructions \
    | PREVIOUS_BOT_REVIEWS="$PREVIOUS_BOT_REVIEWS" AGENT_REVIEW_HISTORY="$AGENT_REVIEW_HISTORY" \
      PR_NUMBER="$PR" GITHUB_REPOSITORY="$REPO" envsubst "$RVARS" > /tmp/instructions/review-memory.md
  # ONE review instruction pack, for BOTH review types. The protocol reads
  # the type from the kit meta; first vs follow-up shapes are inside.
  REVIEW_DIFF="$FULL_DIFF"
  if [ "$REVIEW_TYPE" = "FOLLOW-UP" ] && [ -n "${INCREMENTAL_DIFF:-}" ]; then
    REVIEW_DIFF="$INCREMENTAL_DIFF"
  fi
  SKILLS_ENVSUBST="$RVARS" SKILL_INSTALL_SKIP="$SKILL_SKIP" bash /tmp/assemble-prompt.sh agentlib-review \
    | REVIEW_TYPE="$REVIEW_TYPE" DIFF_FILE_PATH="$REVIEW_DIFF" INCREMENTAL_DIFF_PATH="${INCREMENTAL_DIFF:-}" LAST_REVIEWED_SHA="${LAST_REVIEWED_SHA:-}" \
      PR_HEAD_SHA="$PR_HEAD_SHA" PREVIOUS_BOT_REVIEWS="$PREVIOUS_BOT_REVIEWS" AGENT_REVIEW_HISTORY="$AGENT_REVIEW_HISTORY" \
      PR_NUMBER="$PR" GITHUB_REPOSITORY="$REPO" PR_AUTHOR="$PR_AUTHOR" PULL_REQUEST_CONTEXT="$PULL_REQUEST_CONTEXT" \
      envsubst "$RVARS" > /tmp/instructions/review.md
  # GUEST ADDENDUM (kit-side, durable): the review instruction sets are
  # assembled from the same manifests for BOTH lanes, so they carry home
  # phrasing (scope-of-action ladder, APPROVE/REQUEST_CHANGES events).
  # When this kit runs against a FOREIGN repo (any guest run, including an
  # agent-initiated re-run), append the guest override so the two lanes can
  # never disagree. Appended, never edited - the shared sets stay
  # single-source (live-symmetry: the workflow used to do this; the kit
  # doing it survives agent re-runs).
  if [ "$GUEST_SESSION" = 1 ]; then
    for rf in /tmp/instructions/review.md; do
      [ -f "$rf" ] || continue
      printf '%s\n' "" "---" \
        "## GUEST SESSION ADDENDUM (overrides anything above that conflicts)" "" \
        "You are reviewing in a FOREIGN repository as a guest. Where this instruction" \
        "set speaks of home concepts, the guest rules of your mission brief win:" \
        "- Verdicts submit as COMMENT reviews (or a comment); APPROVE/REQUEST_CHANGES" \
        "  are rejected by GitHub for non-collaborators - never attempt them." \
        "- Never merge, never push, never open issues/PRs outside the two write keys." \
        "- Never apply or remove labels or edit metadata here; state the grade in the" \
        "  review text instead." \
        '- The "Scope of Action" ladder above describes HOME standing; abroad your' \
        "  only authority anchors are the allowlist-verified summoner and your own" \
        "  verified leads (per your mission's write-key 1)." \
        "- gh defaults to this repository (GH_REPO); other repos need explicit --repo." >> "$rf"
    done
  fi
  # Self-review tone exists only when the PR author is one of this agent's
  # identities; appended, never part of the shared instruction set.
  if [ "$PR_IS_SELF" = "true" ]; then
    if [ ! -f /tmp/appends/self-review-tone.md ]; then
      echo "KIT ERROR: self-review tone append missing (/tmp/appends/self-review-tone.md)"
      exit 1
    fi
    for rf in /tmp/instructions/review.md; do
      [ -f "$rf" ] || continue
      printf '\n' >> "$rf"
      cat /tmp/appends/self-review-tone.md >> "$rf"
    done
  fi
else
  echo "KIT ERROR: /tmp/assemble-prompt.sh not present - trusted prompt artifacts missing"
  exit 1
fi

# --- result -----------------------------------------------------------------
diff_desc() { # $1 diff file -> "N lines" or "N parts (index; original M bytes)"
  if head -c 12 "$1" | grep -q '^\[DIFF SPLIT'; then
    echo "$(ls "$(dirname "$1")/$(basename "$1").part"* 2>/dev/null | wc -l) parts (this path is the INDEX - read parts selectively)"
  else
    echo "$(wc -l < "$1") lines"
  fi
}
# The head marker is written last: a failed or interrupted run leaves no
# complete kit for a posting script to trust. The repo stamp keeps a
# same-numbered PR in another repository from reusing this kit.
printf '%s\n' "$PR_HEAD_SHA" > "$KIT_DIR/head_sha.txt"
printf '%s\n' "$REPO" > "$KIT_DIR/repo.txt"
{
  printf 'pr: %s\n' "$PR"
  printf 'repo: %s\n' "$REPO"
  printf 'review_type: %s\n' "$REVIEW_TYPE"
  if [ "$REVIEW_TYPE" = "FOLLOW-UP" ]; then printf 'first_review: false\n'; else printf 'first_review: true\n'; fi
  printf 'head: %s\n' "$PR_HEAD_SHA"
  printf 'last_reviewed: %s\n' "${LAST_REVIEWED_SHA:-none}"
  printf 'full_diff: %s\n' "$FULL_DIFF"
  printf 'incremental_diff: %s\n' "${INCREMENTAL_DIFF:-none}"
  printf 'base: %s\n' "$PR_BASE"
  printf 'author: %s\n' "$PR_AUTHOR"
} > "$KIT_DIR/meta.txt"
: > "$KIT_DIR/.complete"
echo "KIT RESULT (PR #$PR):"
echo "  Review type:      $REVIEW_TYPE$([ -n "${LAST_REVIEWED_SHA:-}" ] && echo " (last reviewed: ${LAST_REVIEWED_SHA:0:12})")"
echo "  Instructions:     /tmp/instructions/review.md"
echo "  Review memory:    /tmp/instructions/review-memory.md"
echo "  Full diff:        $FULL_DIFF ($(diff_desc "$FULL_DIFF"))"
[ -n "$INCREMENTAL_DIFF" ] && echo "  Incremental diff: $INCREMENTAL_DIFF ($(diff_desc "$INCREMENTAL_DIFF"))"
echo "  Head SHA file:    $KIT_DIR/head_sha.txt"
echo "  Changed files:    $KIT_DIR/changed-files.txt"
echo "  Kit files are for PR #$PR - re-run the kit to switch PRs."

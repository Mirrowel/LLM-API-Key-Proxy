#!/usr/bin/env bash
# handle-mentions.sh — cross-repo mention & review-request pipeline.
#
# Gives the agent "ears" outside its home repositories: the bot ACCOUNT is
# @mentionable and review-requestable in ANY public repo; GitHub turns those
# into account notifications. This script consumes notifications, applies the
# skip/trust/verification gauntlet, and dispatches bot-reply-guest.yml (GUEST mode).
#
# Two entry modes (same pipeline, same trust logic — in ONE place, battery-
# tested; nothing downstream trusts either source):
#   poll  (default): reads /notifications with the account PAT
#                    (needs the `notifications` scope — the scope gate
#                    tolerates public_repo+notifications).
#   relay (--payload '<json array of notification objects>'): the external
#         mention-worker (see tools/mention-worker/) forwards RAW
#         notifications via repository_dispatch. The payload is UNTRUSTED
#         input: every field is re-fetched from the GitHub API before any
#         decision. The relay holds no logic, no trust, and marks nothing
#         read — this script is the single writer of read-state.
#
# Pipeline per notification:
#   1. reason filter      — only `mention` and `review_requested`
#   2. skip matrix        — repo owned by the HOME owner AND carrying the
#                           platform -> no-op (that repo's own instance owns
#                           it; mark read). Home-owner repo WITHOUT the
#                           platform -> handle (nothing local would answer).
#                           Anyone else's repo -> handle (a fork of this
#                           platform abroad serves THEIR bot identity, not
#                           this account).
#   3. mark read          — BEFORE dispatch (at-most-once; skipped/declined
#                           notifications are also acked so they never
#                           rescan)
#   4. subject re-fetch   — comment / issue body / PR via the GitHub API
#                           (never the relay's or notification's word)
#   5. bot-loop guard     — our own identities never trigger us
#   6. summoner trust     — actor ∈ (home-repo direct collaborators ∪
#                           FOREIGN_MENTIONS_USERS). Deliberately NOT
#                           TRUSTED_AGENT_USERS: cross-repo summoning is a
#                           separate, stricter privilege.
#   7. genuine-mention    — mention mode: the fetched body must contain a
#        verification      real @<account-login> token (case-insensitive).
#                           review mode: the PR timeline's review_requested
#                           ACTOR (who clicked the button) must pass the
#                           trust gate — not merely the PR author.
#   8. dispatch           — bot-reply-guest.yml, the guest lane (capped per run).
#
# INLINE REVIEW COMMENTS (a /pulls/comments/N subject) reach this pipeline as
# ordinary mention notifications abroad (probe-verified 2026-11-29: GitHub
# does deliver them, reason `mention`). They are fetched by id from
# /pulls/comments/{id} and pass the same bot-loop, roster and
# genuine-mention gates; the guest lane replies in the thread. The platform
# repo stays denied here: home inline mentions are routed by the
# pull_request_review_comment stub on the default branch, never by this
# poller.
#
# Contract:
#   env: GH_TOKEN (account PAT with `notifications` scope for poll mode;
#        any token able to read the subject APIs for relay mode),
#        DISPATCH_GH_TOKEN (optional: a token with actions:write on the
#        platform repo for the bot-reply-guest.yml dispatch - pass the workflow's
#        ephemeral github.token; the ACCOUNT PAT usually cannot dispatch
#        (no write access, live-observed) and notifications are
#        user-scoped so the ephemeral token cannot poll - hence two tokens).
#        Falls back to GH_TOKEN when unset.
#        GITHUB_REPOSITORY (the HOST repo = this agent's home),
#        HOME_OWNER (login of the host repo's owner — home repos are
#        "repos owned by the same owner as the poller repo"; derived by
#        the workflow, not hardcoded),
#        FOREIGN_MENTIONS_USERS (optional comma logins — the separate
#        cross-repo allowlist variable),
#        BOT_NAMES_JSON (this agent's identities, case-insensitive),
#        MAX_DISPATCH (optional, default 3 — per-run cost bound).
#   uses: fetch-roster.sh --print from the same directory (trusted /tmp copy).
#   exit: 0 always (a clean decline is a normal outcome); dispatch failures
#         are logged loudly but never fail the run.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAX_DISPATCH="${MAX_DISPATCH:-3}"
dispatched=0
declined=0
acked=0
failures=0

log() { echo "mentions: $*"; }

# ---------------------------------------------------------------- roster ---
# Summoner allowlist: home-repo direct collaborators ∪ FOREIGN_MENTIONS_USERS.
# Never TRUSTED_AGENT_USERS (separate privilege by design). On roster fetch
# failure: FAIL CLOSED (no cross-repo summons this run) — a fabricated or
# partial roster is worse than a skipped cycle.
if ROSTER=$(EXTRA_TRUSTED_USERS="${FOREIGN_MENTIONS_USERS:-}" \
             bash "$SCRIPT_DIR/fetch-roster.sh" --print 2>/dev/null) && [ -n "$ROSTER" ]; then
  log "summoner roster loaded ($(echo "$ROSTER" | tr ',' '\n' | grep -c .) entries)"
else
  log "roster unavailable/empty - failing closed this run (no cross-repo summons)."
  ROSTER=""
fi

in_roster() { # $1 = login (case-insensitive membership in comma list)
  [ -n "$ROSTER" ] || return 1
  [ -n "${1:-}" ] || return 1
  printf ' %s ' "$ROSTER" | tr ',' ' ' | grep -qi " $1 "
}

is_bot() { # $1 = login — this agent's identity family, case-insensitive
  printf '%s' "${1:-}" | tr 'A-Z' 'a-z' | jq -Rn --argjson bots "${BOT_NAMES_JSON:-[\"mirrobot-agent\",\"mirrobot-agent[bot]\"]}" \
    '$bots | index(input | ascii_downcase) != null'
}

has_mention_token() { # $1 = body — contains @<declared user identity>
  # (case-insensitive, FIXED-STRING match — never regex: an identity with
  # metacharacters must not over-match strangers). Dual-form, mirroring the
  # bot-reply guest gate: every identity matches its full @<login> AND an
  # app form additionally matches the bare @<name-without-[bot]> spelling.
  # Command substitution + herestring (NOT process substitution: inside the
  # main read-loop a proc-sub feed proved unreliable on this runner family
  # - silent EOF).
  local b_lc="$1" tokens
  b_lc=$(printf '%s' "$b_lc" | tr 'A-Z' 'a-z')
  tokens=$(printf '%s' "${BOT_NAMES_JSON:-[]}" | jq -r '.[] | "@" + ltrimstr("@") | (., sub("\\[bot\\]$"; ""))' 2>/dev/null | tr -d '\r' | awk 'NF' | sort -u)
  while read -r name; do
    # awk index() = literal substring, case pre-lowered on both sides —
    # no regex, no glob, no grep -F platform quirks. Tokens already carry
    # their @ prefix (emitted by the jq above).
    if printf '%s' "$b_lc" | awk -v t="$name" 'index($0,t){found=1} END{exit found?0:1}'; then
      return 0
    fi
  done <<< "$tokens"
  return 1
}

# ------------------------------------------------------------ notifications --
if [ "${1:-}" = "--payload" ]; then
  RAW="${2:?--payload requires a json array argument}"
  NOTIFS=$(printf '%s' "$RAW" | jq -c 'if type=="array" then . else [.] end' 2>/dev/null) || {
    log "relay payload is not valid json - ignoring."; exit 0; }
  log "relay mode: $(printf '%s' "$NOTIFS" | jq 'length') notification(s) forwarded"
else
  if ! NOTIFS=$(gh api "/notifications?all=false&per_page=30" 2>/dev/null); then
    log "poll failed (403 usually = PAT lacks the 'notifications' scope; regenerate ACCOUNT_GH_TOKEN with public_repo + notifications)."
    exit 0
  fi
  log "poll mode: $(printf '%s' "$NOTIFS" | jq 'length') unread notification(s)"
fi

DEFAULT_BRANCH=$(gh api "/repos/${GITHUB_REPOSITORY}" --jq .default_branch 2>/dev/null || echo main)

# Guest repo rules (GUEST_REPO_RULES): ordered, comma-separated entries of
# "<owner/repo glob>:deny|allow" - opencode-permission semantics: evaluate
# in order, LAST MATCH WINS, default ALLOW. The platform repo itself is
# hard-wired deny (the local instance always owns it; guest mode there is
# always wrong) and cannot be re-allowed. Globs use shell case patterns
# ('*' = within a segment, e.g. 'mirrowel/*', '*/*'); both sides are
# lowercased (GitHub slugs are case-insensitive). Malformed entries are
# logged and ignored per-entry - never a total lockout. The worker
# prefilter runs the IDENTICAL semantics (parity is fixture-pinned).
# Example: '*/*:deny, anomalyco/opencode:allow' - guest mode off everywhere
# except that one repo.
GUEST_RULES="${GUEST_REPO_RULES:-}"
repo_allowed() { # $1 = full repo name -> 0 when guest mode may run there
  local r_lc entry pat verdict
  r_lc="$(printf '%s' "${1:-}" | tr 'A-Z' 'a-z')"
  [ "$r_lc" = "${GITHUB_REPOSITORY,,}" ] && return 1  # platform repo: never guest
  verdict="allow"
  while IFS= read -r entry; do
    [ -n "$entry" ] || continue
    entry="${entry#"${entry%%[![:space:]]*}"}"; entry="${entry%"${entry##*[![:space:]]}"}"
    [ -n "$entry" ] || continue
    entry="$(printf '%s' "$entry" | tr 'A-Z' 'a-z')"
    case "$entry" in
      *:deny|*:allow) ;;
      *)
        log "guest-repo-rules: malformed entry ignored: '$entry'"
        continue
        ;;
    esac
    pat="${entry%:*}"
    case "$r_lc" in
      $pat) verdict="${entry##*:}" ;;
    esac
  done <<< "$(printf '%s' "$GUEST_RULES" | tr ',' '\n')"
  [ "$verdict" = "allow" ]
}

mark_read() { # $1 = notification thread id
  gh api --method PATCH "/notifications/threads/$1" >/dev/null 2>&1 || true
  acked=$((acked + 1))
}

# ------------------------------------------------------------------ main ----
while read -r n; do
  [ -n "$n" ] || continue
  id=$(printf '%s' "$n" | jq -r '.id // empty')
  reason=$(printf '%s' "$n" | jq -r '.reason // empty')
  repo=$(printf '%s' "$n" | jq -r '.repository.full_name // empty')
  owner=$(printf '%s' "$n" | jq -r '.repository.owner.login // empty' | tr 'A-Z' 'a-z')
  subject_type=$(printf '%s' "$n" | jq -r '.subject.type // empty')
  subject_url=$(printf '%s' "$n" | jq -r '.subject.url // empty')
  latest_url=$(printf '%s' "$n" | jq -r '.subject.latest_comment_url // empty')
  [ -n "$id" ] && [ -n "$repo" ] || continue

  # 1. reason filter. mention/review_requested are the direct summons;
  #    subscribed/comment are FOLLOW-UPS in threads whose first mention
  #    already subscribed the account (GitHub's reason taxonomy: once
  #    subscribed, later @mentions in the same thread classify as
  #    "subscribed" - live-observed). They are treated as mention-kind and
  #    gated by the genuine-mention CONTENT check below, which is the real
  #    filter (non-mention comments decline there). Everything else is ack.
  case "$reason" in
    mention|review_requested|subscribed|comment) ;;
    *) mark_read "$id"; declined=$((declined + 1)); continue ;;
  esac

  # 2. guest repo rules — denied repos are locally handled (or unwanted).
  # A /pulls/comments/N subject is an inline review comment abroad; the
  # platform repo stays denied here (home has its own event stub).
  review_comment_id=""
  if [ "$reason" != "review_requested" ]; then
    review_comment_id=$(printf '%s' "${latest_url:-}" | sed -n 's:.*/pulls/comments/\([0-9][0-9]*\)$:\1:p')
  fi
  if ! repo_allowed "$repo"; then
    log "skip $reason in $repo (GUEST_REPO_RULES deny - local instance owns it)"
    mark_read "$id"; declined=$((declined + 1)); continue
  fi

  # 3. mark read BEFORE any dispatch (at-most-once)
  mark_read "$id"

  # 4. subject re-fetch (never trust the notification/relay content fields)
  # Thread number ALWAYS from the subject (issue) URL; the comment id (when
  # the trigger is a comment) separately from latest_comment_url — the
  # combined form ".../issues/comments/N" defeats a single digit pattern.
  # DISCUSSIONS are their own branch: subject.type "Discussion", REST-shaped
  # URL with NO REST endpoints behind it (probe-verified 2026-09-09) — one
  # GraphQL fetch reconstructs trigger + authority. Notifications for
  # discussions carry no comment id, so authority = author of the NEWEST
  # mentioning content (body or comment); the guest lane's resolve re-verifies
  # the full thread independently.
  if [ "$subject_type" = "Discussion" ]; then
    number=$(printf '%s' "$subject_url" | sed -n 's:.*/discussions/\([0-9][0-9]*\)$:\1:p')
    if [ -z "$number" ]; then
      log "decline: could not derive discussion number for $repo"
      declined=$((declined + 1)); continue
    fi
    if [ "$reason" = "review_requested" ]; then
      log "decline: review_requested on a discussion makes no sense ($repo#$number)"
      declined=$((declined + 1)); continue
    fi
    d_owner="${repo%%/*}"; d_name="${repo##*/}"
    disc_json=$(gh api graphql -f owner="$d_owner" -f name="$d_name" -F n="$number" -F ccount=25 \
      -f query='query($owner:String!,$name:String!,$n:Int!,$ccount:Int!) { repository(owner:$owner,name:$name) { discussion(number:$n) { body author { login } comments(last:$ccount) { nodes { author { login } body createdAt replies(last:5) { nodes { author { login } body createdAt } } } } } } }' \
      --jq '.data.repository.discussion' 2>/dev/null) || disc_json=""
    if [ -z "$disc_json" ] || [ "$disc_json" = "null" ]; then
      log "decline: discussion $repo#$number not readable via GraphQL"
      declined=$((declined + 1)); continue
    fi
    # Newest mentioning content wins (body or any comment/reply; flattened
    # bodies — mention tokens never span lines). has_mention_token provides
    # the fixed-string identity matching, same as every other lane.
    # Command substitution + herestring, NOT process substitution (the
    # read-loop proc-sub EOF trap is documented in has_mention_token).
    cand_list=$(printf '%s' "$disc_json" | jq -r '
      [ {a: (.author.login // ""), b: ((.body // "") | gsub("[\\r\\n]+"; " ")), at: "0"} ]
      + [ .comments.nodes[] | {a: (.author.login // ""), b: ((.body // "") | gsub("[\\r\\n]+"; " ")), at: .createdAt} ]
      + [ .comments.nodes[] | ((.replies.nodes // [])[]) | {a: (.author.login // ""), b: ((.body // "") | gsub("[\\r\\n]+"; " ")), at: .createdAt} ]
      | sort_by(.at) | reverse | .[] | [.a, .b, .at] | @tsv' 2>/dev/null)
    trig_author=""; trig_body=""
    while IFS=$'\t' read -r c_author c_flat _at; do
      [ -n "$c_author" ] || continue
      if has_mention_token "$c_flat"; then
        trig_author="$c_author"; trig_body="$c_flat"; break
      fi
    done <<< "$cand_list"
    if [ -z "$trig_author" ] || [ -z "$trig_body" ]; then
      log "decline: no genuine mention found in discussion $repo#$number body or recent comments"
      declined=$((declined + 1)); continue
    fi
    if [ "$(is_bot "$trig_author")" = true ]; then
      declined=$((declined + 1)); continue
    fi
    if ! in_roster "$trig_author"; then
      log "decline: discussion summoner @$trig_author not on the cross-repo allowlist ($repo#$number)"
      declined=$((declined + 1)); continue
    fi
    if [ "$dispatched" -ge "$MAX_DISPATCH" ]; then
      log "cap reached ($MAX_DISPATCH) - @$trig_author's $reason in $repo#$number skipped this run (already acked; re-mention to retry)."
      continue
    fi
    if GH_TOKEN="${DISPATCH_GH_TOKEN:-$GH_TOKEN}" gh workflow run bot-reply-guest.yml --repo "$GITHUB_REPOSITORY" --ref "$DEFAULT_BRANCH" \
         -f "targetRepo=$repo" -f "threadNumber=$number" \
         -f "commentId=" -f "triggerKind=mention" -f "threadType=discussion"; then
      dispatched=$((dispatched + 1))
      log "DISPATCHED guest bot-reply: @$trig_author discussion $repo#$number"
    else
      log "dispatch FAILED for @$trig_author discussion $repo#$number"
      failures=$((failures + 1))
    fi
    continue
  fi
  # Thread number from the subject URL: issues END in /issues/N, but PR
  # subjects use /pulls/N (live-caught 2026-09-15: the opencode PR mention
  # declined with "could not derive thread number" because neither the
  # /issues/N arm nor the comment-id URL matched). The comment id (when the
  # trigger is a comment) comes separately from latest_comment_url - the
  # combined form ".../issues/comments/N" defeats a single digit pattern.
  number=$(printf '%s' "$subject_url" | sed -n 's:.*/issues/\([0-9][0-9]*\)$:\1:p')
  [ -n "$number" ] || number=$(printf '%s' "$subject_url" | sed -n 's:.*/pulls/\([0-9][0-9]*\)$:\1:p')
  [ -n "$number" ] || number=$(printf '%s' "$latest_url" | sed -n 's:.*/issues/\([0-9][0-9]*\)$:\1:p')
  if [ -z "$number" ]; then
    log "decline: could not derive thread number for $repo ($subject_type)"
    declined=$((declined + 1)); continue
  fi
  rel_comment_id=$(printf '%s' "${latest_url:-}" | sed -n 's:.*/issues/comments/\([0-9][0-9]*\)$:\1:p')
  thread_type=""

  if [ -n "$review_comment_id" ]; then
    # Inline review comment: the comment itself is the trigger content, read
    # from /pulls/comments/{id} (an issue-comment fetch would 404, and the
    # old fallback to the PR body failed the mention gate every time). It
    # must belong to the subject PR; the same bot/roster/token gates apply.
    rc_json=$(gh api "/repos/$repo/pulls/comments/$review_comment_id" 2>/dev/null) || rc_json=""
    trigger_author=$(printf '%s' "$rc_json" | jq -r '.user.login // empty')
    body=$(printf '%s' "$rc_json" | jq -r '.body // empty')
    rc_thread=$(printf '%s' "$rc_json" | jq -r '.pull_request_url // empty' | sed -n 's:.*/pulls/\([0-9][0-9]*\)$:\1:p')
    if [ -z "$trigger_author" ] || [ -z "$body" ]; then
      log "decline: could not fetch review comment $review_comment_id in $repo#$number"
      declined=$((declined + 1)); continue
    fi
    if [ "$rc_thread" != "$number" ]; then
      log "decline: review comment $review_comment_id belongs to PR #$rc_thread, not #$number"
      declined=$((declined + 1)); continue
    fi
    if [ "$(is_bot "$trigger_author")" = true ]; then
      declined=$((declined + 1)); continue
    fi
    if ! in_roster "$trigger_author"; then
      log "decline: summoner @$trigger_author not on the cross-repo allowlist (review comment in $repo#$number)"
      declined=$((declined + 1)); continue
    fi
    if ! has_mention_token "$body"; then
      log "decline: no genuine @mention token in review comment $review_comment_id ($repo#$number)"
      declined=$((declined + 1)); continue
    fi
    comment_id="$review_comment_id"
    kind=mention
    thread_type=review-comment
  elif [ "$reason" = "review_requested" ]; then
    # Trust the ACTOR of the review_requested timeline event (who clicked
    # the button), not the PR author.
    actor=$(gh api "/repos/$repo/issues/$number/timeline?per_page=100" 2>/dev/null \
      | jq -r '[.[] | select(.event == "review_requested") | .actor.login] | last // empty')
    if [ -z "$actor" ]; then
      log "decline: no review_requested event found in $repo#$number"
      declined=$((declined + 1)); continue
    fi
    if [ "$(is_bot "$actor")" = true ]; then
      declined=$((declined + 1)); continue
    fi
    if ! in_roster "$actor"; then
      log "decline: review requester @$actor not on the cross-repo allowlist ($repo#$number)"
      declined=$((declined + 1)); continue
    fi
    kind=review-request
    trigger_author="$actor"
  else
    # Mention: the triggering content is the comment (or the issue/PR body
    # when the mention lives there — latest_comment_url then points at the
    # issue itself, without a /comments/ segment).
    if [ -n "$rel_comment_id" ]; then
      comment_id="$rel_comment_id"
      body_json=$(gh api "/repos/$repo/issues/comments/$comment_id" 2>/dev/null) || body_json=""
      trigger_author=$(printf '%s' "$body_json" | jq -r '.user.login // empty')
      body=$(printf '%s' "$body_json" | jq -r '.body // empty')
    else
      comment_id=""
      body_json=$(gh api "/repos/$repo/issues/$number" 2>/dev/null) || body_json=""
      trigger_author=$(printf '%s' "$body_json" | jq -r '.user.login // empty')
      body=$(printf '%s' "$body_json" | jq -r '.body // empty')
    fi
    if [ -z "$trigger_author" ] || [ -z "$body" ]; then
      log "decline: could not fetch trigger content for $repo#$number"
      declined=$((declined + 1)); continue
    fi
    if [ "$(is_bot "$trigger_author")" = true ]; then
      declined=$((declined + 1)); continue
    fi
    if ! in_roster "$trigger_author"; then
      log "decline: summoner @$trigger_author not on the cross-repo allowlist ($repo#$number)"
      declined=$((declined + 1)); continue
    fi
    # Genuine-mention verification: a real @<login> token for one of our
    # USER identities (case-insensitive). Commands like /mirrobot-check and
    # bare "mirrobot" text never create mention notifications, but the
    # re-check holds the line if a relay payload lies.
    if ! has_mention_token "$body"; then
      log "decline: no genuine @mention token in fetched body ($repo#$number)"
      declined=$((declined + 1)); continue
    fi
    kind=mention
  fi

  # 8. dispatch (cap). Uses DISPATCH_GH_TOKEN when provided (the workflow's
  # ephemeral token with actions:write - the account PAT cannot dispatch:
  # notifications are user-scoped, dispatches are repo-write-scoped).
  if [ "$dispatched" -ge "$MAX_DISPATCH" ]; then
    log "cap reached ($MAX_DISPATCH) - @$trigger_author's $reason in $repo#$number skipped this run (already acked; re-mention to retry)."
    continue
  fi
  if GH_TOKEN="${DISPATCH_GH_TOKEN:-$GH_TOKEN}" gh workflow run bot-reply-guest.yml --repo "$GITHUB_REPOSITORY" --ref "$DEFAULT_BRANCH" \
       -f "targetRepo=$repo" -f "threadNumber=$number" \
       -f "commentId=${comment_id:-}" -f "triggerKind=$kind" -f "threadType=${thread_type:-}"; then
    dispatched=$((dispatched + 1))
    log "DISPATCHED guest bot-reply: @$trigger_author $kind in $repo#$number"
  else
    log "dispatch FAILED for $repo#$number (acked already - re-mention to retry)"
  fi
done < <(printf '%s' "$NOTIFS" | jq -c '.[]?' 2>/dev/null)

log "summary: dispatched=$dispatched declined=$declined acked=$acked"

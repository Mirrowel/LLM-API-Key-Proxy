#!/usr/bin/env bash
# route-comment.sh — shared comment-trigger decision logic.
#
# The single source of truth for "does this comment trigger which agent":
# agent-router.yml parses every incoming comment with it, thread-turn.yml
# and bot-reply-guest.yml re-validate routed comments with it (defense in
# depth), and scrub-fixtures.sh exercises IT (not a copy) — so routing
# semantics cannot drift between the copies.
#
# Contract:
#   stdin : the raw comment body
#   $1    : "true" | "false" — is the thread a pull request?
#   stdout: zero or more of  compliance | reply  (space-separated)
#   exit  : 0 always (a no-trigger comment is a normal outcome)
#
# Semantics:
#   - /mirrobot-check  or /mirrobot_check   -> compliance  (PRs only)
#   - @mirrobot or @mirrobot-agent mention  -> reply (the thread agent decides
#     what the request is; the old /mirrobot-review command is retired -
#     "please review this" in natural language is the same request)
#   - compound comments yield ALL matches (parallel agents, as before)
#   - trigger words count ONLY in actual content: HTML comments (<!-- -->),
#     fenced code blocks (``` or ~~~), inline code (`...`), and quoted lines
#     (>) are stripped first. The comment pass runs before the fence pass, so
#     a fence marker inside a comment cannot flip the code state. An
#     unterminated <!-- strips nothing (the mention then still counts).
#   - NOTE (preserved loose matching): @mirrobot matches as a substring,
#     identical to the original contains() guards — e.g. @mirrobotics.com
#     triggers; tightened only if the original semantics are deliberately
#     changed some day.
set -u
is_pr="${1:-false}"

clean=$(perl -0777 -pe 's/<!--.*?-->//gs' | awk '
  /^(```|~~~)/ { in_code = !in_code; next }
  !in_code { print }
' | sed 's/`[^`]*`//g' | grep -v '^[[:space:]]*>' || true)

# ── Trigger matrix (single source: the stems) ───────────────────────────────
# BOT_TRIGGER_STEMS is a comma list of RAW names (no @ or / prefixes) — set
# by bot-config.sh from the BOT_TRIGGERS variable, the resolved identities,
# or the mirrobot fallback. Every stem derives: an @<stem> mention, and a
# /<stem>-check + /<stem>_check command. Stems are regex-escaped, matched
# case-insensitively
# (loose substring, identical to the original contains() guards).
routes=""
stems="${BOT_TRIGGER_STEMS:-mirrobot,mirrobot-agent}"
mention_re=""
check_re=""
first=1
# set -f: a stem is admin-controlled data, but a glob character in it (`*`)
# must never expand against workspace filenames here; the backslash joins
# the escape class so it cannot break the ERE either.
set -f
for stem in $(printf '%s' "$stems" | tr ',' ' '); do
  esc=$(printf '%s' "$stem" | sed 's/[][^.*+?(){}\\$|]/\\&/g')
  sep=""; [ $first = 1 ] || sep="|"
  mention_re="${mention_re}${sep}@${esc}"
  check_re="${check_re}${sep}/${esc}[-_]check"
  first=0
done
set +f
if printf '%s' "$clean" | grep -qiE "$check_re";  then routes="$routes compliance"; fi
if printf '%s' "$clean" | grep -qiE "$mention_re"; then routes="$routes reply"; fi

# The compliance command only applies to pull requests.
if [ "$is_pr" != "true" ]; then
  routes=$(printf '%s' "$routes" | sed 's/ compliance//')
fi

routes="${routes# }"   # trim the single leading space, if any
printf '%s\n' "${routes:-none}"
exit 0

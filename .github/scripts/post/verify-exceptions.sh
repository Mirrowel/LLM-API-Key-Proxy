#!/usr/bin/env bash
# Verify the provenance of every exception a compliance report ACCEPTS.
#
# An accepted exception must rest on a maintainer's words, not on the
# auditor's or the contributing session's. Each Accepted ruling in the
# report's Exceptions section has to cite a waiver comment:
#
#   **Waiver:** @login <comment-url> "<quote>" (C-1)
#   **Ruling:** **Accepted** - C-1.
#
# The script confirms, through the API, that the comment exists, was written
# by that login, the login is on the exact trusted roster (and is not the
# agent itself), the comment belongs to this repository and this PR, the
# quote is really in the comment, and the comment names the finding it
# covers. Every accepted finding needs a verified waiver that names it; one
# waiver line may cover several findings. A request dispatched with the
# summon is an argument to rule on; accepting it still needs that waiver.
#
# The report must have exactly one Exceptions heading (any level, any
# indentation; setext and HTML headings count), no other Ruling line or
# Accepted claim anywhere, and no fenced content in the section.
#
# usage: verify-exceptions.sh --report FILE --roster FILE --repo O/R --number N
#        [--require-request]
#   BOT_NAMES_JSON must be set (the agent's own identities; a bot is never a
#   waiver). --require-request fails when a dispatched request is not quoted
#   with **Request:**.
#
# exit 0 when every Accepted ruling is backed; exit 1 with ::error:: otherwise.

set -euo pipefail

REPORT=""; ROSTER=""; REPO=""; PR=""; REQ=0
while [ $# -gt 0 ]; do
  case "$1" in
    --report) REPORT=${2:?}; shift 2 ;;
    --roster) ROSTER=${2:?}; shift 2 ;;
    --repo) REPO=${2:?}; shift 2 ;;
    --number) PR=${2:?}; shift 2 ;;
    --require-request) REQ=1; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$REPORT" ] && [ -n "$ROSTER" ] && [ -n "$REPO" ] && [ -n "$PR" ] \
  || { echo "--report, --roster, --repo and --number are required" >&2; exit 2; }
[ -f "$REPORT" ] || { echo "report file not found: $REPORT" >&2; exit 2; }
[ -f "$ROSTER" ] || { echo "roster file not found: $ROSTER" >&2; exit 2; }
case "$PR" in *[!0-9]*|'') echo "--number must be numeric: $PR" >&2; exit 2 ;; esac
REPO_LC=$(printf '%s' "$REPO" | tr 'A-Z' 'a-z')

fail() { echo "::error::$*"; exit 1; }
norm() { tr '\n' ' ' | tr -s '[:space:]' ' ' | sed 's/^ //;s/ $//'; }

# A ruling line starts (after an optional list marker) with the Ruling label,
# with or without bold/italic stars; spaces before the colon are tolerated.
RULING_RE='^[[:space:]]*([-*+]|[0-9]+\.)?[[:space:]]*[*_]{0,2}[Rr][Uu][Ll][Ii][Nn][Gg][*_]{0,2}[[:space:]]*:'
# An acceptance-shaped claim in common Markdown, or plain text that pairs the
# word with a finding id ("Accepted C-1", "| C-1 | Accepted |").
ACCEPT_RE='\*\*[^*]*[Aa]ccepted[^*]*\*\*|__[^_]*[Aa]ccepted[^_]*__|_[^_]*[Aa]ccepted[^_]*_|\*[^*]*[Aa]ccepted[^*]*\*|<b>[^<]*[Aa]ccepted[^<]*</b>|>[^<]*[Aa]ccepted|\|[^|]*[Aa]ccepted|^[[:space:]]*#+[[:space:]]+.*[Aa]ccepted'
is_ruling_line() { printf '%s' "$1" | grep -qiE "$RULING_RE"; }
has_accept_claim() {
  printf '%s' "$1" | grep -qiE "$ACCEPT_RE" && return 0
  printf '%s' "$1" | grep -qiE '^[[:space:]]*#+[[:space:]]+.*accepted' && return 0
  printf '%s' "$1" | grep -qiE '[Aa]ccepted' && printf '%s' "$1" | grep -qE 'C-[0-9]+'
}

# Count every heading form (ATX any level, setext, HTML), ignoring fenced
# blocks. An H1/H2/H4 decoy above or below the section must be seen.
atx=$(awk '
  /^[ \t]*(```|~~~)/ { fence = !fence; next }
  fence { next }
  tolower($0) ~ /^[ \t]*#+[ \t].*exceptions[ \t]*$/ { c++ }
  END { print c+0 }
' "$REPORT")
setext=$(awk '
  /^[ \t]*(```|~~~)/ { fence = !fence; prev = ""; next }
  fence { prev = ""; next }
  tolower(prev) ~ /exceptions/ && $0 ~ /^[ \t]*[=-]+[ \t]*$/ { c++ }
  { prev = $0 }
  END { print c+0 }
' "$REPORT")
html=$(awk '
  /^[ \t]*(```|~~~)/ { fence = !fence; next }
  fence { next }
  tolower($0) ~ /<h[1-6][^>]*>[^<]*exceptions/ { c++ }
  END { print c+0 }
' "$REPORT")
heads=$((atx + setext + html))
[ "$heads" -eq 1 ] || fail "Compliance report must contain exactly one Exceptions heading (found ${heads:-0})."

# Extract the canonical section: start at an H3+ Exceptions heading, stop at
# the next H1-H3 heading. An H4 subheading inside stays in the section. Fenced
# lines are tracked and the section must not contain a fence (see below).
section=$(awk '
  /^[ \t]*(```|~~~)/ { fence = !fence; if (f) print; next }
  !fence && tolower($0) ~ /^[ \t]*###.*exceptions[ \t]*$/ { if (!f) { f=1; next } }
  !fence && f && tolower($0) ~ /^[ \t]*#[#]?[#]?[ \t]/ { f=0 }
  f { print }
' "$REPORT")
[ -n "$section" ] || fail "Compliance report has no H3 Exceptions section (### ⚖️ Exceptions)."
if printf '%s' "$section" | grep -qE '^[ \t]*(```|~~~)'; then
  fail "The Exceptions section contains fenced code; rulings must be plain text outside fences."
fi

# An unfilled template is not a ruling.
if printf '%s' "$section" | grep -qF '[AI to complete'; then
  fail "The Exceptions section still holds its template placeholder; it was not ruled on."
fi

# No ruling line or strong acceptance claim may live outside the section,
# where a human still sees it. Plain mid-sentence prose ("the waiver is
# accepted") in the report body is normal and is not a ruling.
all_rulings=$(grep -ciE "$RULING_RE" "$REPORT" || true)
sec_rulings=$(printf '%s\n' "$section" | grep -ciE "$RULING_RE" || true)
[ "$all_rulings" -eq "$sec_rulings" ] || fail "A Ruling line appears outside the Exceptions section."
all_acc=0
while IFS= read -r line; do
  [ -n "$line" ] || continue
  if printf '%s' "$line" | grep -qiE "$ACCEPT_RE" \
     || printf '%s' "$line" | grep -qiE '^[[:space:]]*([-*+][[:space:]]+)?(Status:[[:space:]]*)?[Aa]ccepted\b.*C-[0-9]+'; then
    all_acc=$((all_acc + 1))
  fi
done < "$REPORT"
sec_acc=0
while IFS= read -r line; do
  [ -n "$line" ] || continue
  if printf '%s' "$line" | grep -qiE "$ACCEPT_RE" \
     || printf '%s' "$line" | grep -qiE '^[[:space:]]*([-*+][[:space:]]+)?(Status:[[:space:]]*)?[Aa]ccepted\b.*C-[0-9]+'; then
    sec_acc=$((sec_acc + 1))
  fi
done < <(printf '%s\n' "$section")
[ "$all_acc" -eq "$sec_acc" ] || fail "An Accepted claim appears outside the Exceptions section."

# Classify each Ruling line by its FIRST verdict word after the first Ruling
# label. A later "Ruling:" in the reason cannot flip the verdict. A ruling
# binds to the finding ids it names, or, when it names none, to the waiver
# line(s) immediately above it (a natural report shape: waiver first, then
# the ruling). Either way an Accepted ruling must end up bound to ids.
rulings=0; accepted=0; malformed=""; accepted_ids=""; pending_ids=""
while IFS= read -r line; do
  [ -n "$line" ] || continue
  if is_ruling_line "$line"; then
    rulings=$((rulings + 1))
    clean=$(printf '%s' "$line" | tr -d '*`_')
    rest=$(printf '%s' "$clean" | sed -E 's/^[^:]*:[[:space:]]*//')
    verdict=$(printf '%s' "$rest" | sed -E 's/^[[:space:]]+//; s/[[:space:]].*$//' | tr 'A-Z' 'a-z' | sed 's/\.$//')
    # Finding ids come from the verdict's own sentence, never from the reason
    # ("C-2 is informational" is not an accepted finding).
    seg=$(printf '%s' "$rest" | sed -E 's/^[[:space:]]*//; s/^[^[:space:]]*//; s/\..*$//')
    ids=$(printf '%s' "$seg" | grep -oE 'C-[0-9]+' | sort -u | tr '\n' ' ' || true)
    [ -n "$ids" ] || ids="$pending_ids"
    pending_ids=""
    case "$verdict" in
      accepted)
        accepted=$((accepted + 1))
        [ -n "$ids" ] || malformed="${malformed}${line} (no C-n finding id and no waiver above it) "
        accepted_ids="${accepted_ids}${ids}"$'\n' ;;
      denied) ;;
      *) malformed="${malformed}${line} (verdict: ${verdict:-empty}) " ;;
    esac
    if [ "$verdict" != "accepted" ] && has_accept_claim "$line"; then
      fail "An Accepted claim appears on a ruling that is not Accepted."
    fi
    continue
  fi
  # A waiver line feeds the ruling that follows it.
  if printf '%s' "$line" | grep -qiE '\*\*waiver:\*\*'; then
    wids=$(printf '%s' "$line" | grep -oE 'C-[0-9]+' | sort -u | tr '\n' ' ' || true)
    pending_ids="${pending_ids}${wids} "
  fi
done < <(printf '%s\n' "$section")
[ -z "$malformed" ] || fail "The Exceptions section has a malformed ruling: ${malformed}"

# An acceptance-looking claim on a non-ruling line in the section is not a
# ruling and could steer a human; fail closed when it is a strong claim or a
# line-leading claim. Mid-sentence prose about an accepted waiver is normal.
while IFS= read -r line; do
  [ -n "$line" ] || continue
  is_ruling_line "$line" && continue
  if printf '%s' "$line" | grep -qiE '^[[:space:]]*#+[[:space:]]+.*accepted'; then
    fail "An Accepted statement appears as a heading; every acceptance must be a Ruling."
  fi
  if printf '%s' "$line" | grep -qiE "$ACCEPT_RE"; then
    fail "An Accepted claim appears outside a Ruling line; every acceptance must be a Ruling."
  fi
  if printf '%s' "$line" | grep -qiE '^[[:space:]]*([-*+][[:space:]]+)?(Status:[[:space:]]*)?[Aa]ccepted\b.*C-[0-9]+'; then
    fail "An Accepted claim appears outside a Ruling line; every acceptance must be a Ruling."
  fi
done < <(printf '%s\n' "$section")

if [ "$REQ" = 1 ] && ! printf '%s' "$section" | grep -qF '**Request:**'; then
  fail "An exception request was dispatched but the report does not quote it with a **Request:** line."
fi
if [ "$rulings" -eq 0 ]; then
  if printf '%s' "$section" | grep -qiE "$ACCEPT_RE|\*\*waiver:\*\*|\*\*request:\*\*|ruling[[:space:]]*:|[Aa]ccepted"; then
    fail "The Exceptions section cites a waiver or request, or states a ruling, without a Ruling line."
  fi
  exit 0
fi
if [ "$accepted" -gt 0 ] && ! printf '%s' "$section" | grep -qE '\*\*Waiver:\*\*[[:space:]]*@[A-Za-z0-9-]+[[:space:]]+https://github\.com/[^[:space:]#]+(#issuecomment-[0-9]+|/issues/comments/[0-9]+)'; then
  fail "An exception is accepted without a cited waiver comment (**Waiver:** @login <comment-url> \"<quote>\" (C-n)). Provenance missing."
fi

# Roster: comma/space/semicolon/CRLF separated, any case. A single-character
# paste delimiter is required; a two-character one cycles and fuses logins.
roster_logins=$(tr -s '[:space:],;' '\n' < "$ROSTER" | tr -d '\r' | tr 'A-Z' 'a-z' | awk 'NF' | sort -u)
[ -n "$roster_logins" ] || fail "The trusted roster is empty."
roster=",$(printf '%s' "$roster_logins" | paste -sd, -),"
on_roster() { case "$roster" in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

# The agent is a collaborator, so it is on the roster. It is never a waiver
# source. A missing identity set cannot mean "no bots".
[ -n "${BOT_NAMES_JSON:-}" ] || fail "BOT_NAMES_JSON is required so the agent identity can be excluded from waivers."
bots_raw=$(printf '%s' "$BOT_NAMES_JSON" | jq -r '.[]?' 2>/dev/null | tr -d '\r' | tr 'A-Z' 'a-z' | awk 'NF')
[ -n "$bots_raw" ] || fail "The agent identity set (BOT_NAMES_JSON) is empty or unreadable."
bots=",$(printf '%s' "$bots_raw" | paste -sd, -),"
is_bot() { case "$bots" in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

verified=0; waiver_ids=""; seen_comments=""
while IFS= read -r line; do
  [ -n "$line" ] || continue
  login=$(printf '%s' "$line" | sed -nE 's/.*\*\*Waiver:\*\*[[:space:]]*@([A-Za-z0-9-]+).*/\1/p' | tr 'A-Z' 'a-z')
  if url=$(printf '%s' "$line" | grep -oE 'https://github\.com/[^[:space:]#]+/issues/comments/[0-9]+' | head -1) && [ -n "$url" ]; then
    cid=${url##*/}
    owner_repo=${url#https://github.com/}; owner_repo=${owner_repo%/issues/comments/*}
  elif anchor=$(printf '%s' "$line" | grep -oE 'https://github\.com/[^[:space:]#]+#issuecomment-[0-9]+' | head -1) && [ -n "$anchor" ]; then
    url=$anchor
    cid=${anchor##*#issuecomment-}
    owner_repo=${anchor#https://github.com/}; owner_repo=${owner_repo%%/*}
    owner_repo="${owner_repo}/$(printf '%s' "${anchor#https://github.com/}" | cut -d/ -f2)"
  else
    url=""
  fi
  rest=$(printf '%s' "$line" | sed -E 's@^.*https://github\.com/[^[:space:]#]+(#issuecomment-[0-9]+|/issues/comments/[0-9]+)@@')
  quote=$(printf '%s' "$rest" | sed -nE 's@^[^"]*"([^"]*)".*@\1@p' | tr -s '[:space:]' ' ' | sed 's/^ //;s/ $//')
  wids=$(printf '%s' "$line" | grep -oE 'C-[0-9]+' | sort -u | tr '\n' ' ' || true)
  [ -n "$login" ] || fail "A waiver line names no login."
  [ -n "$url" ] || fail "The waiver from @$login names no comment URL."
  [ -n "$quote" ] || fail "The waiver from @$login carries no quoted text."
  [ -n "$wids" ] || fail "The waiver from @$login names no finding id (C-n)."
  case "$cid" in ''|*[!0-9]*) fail "The waiver from @$login names a malformed comment URL." ;; esac
  case ",$seen_comments," in *",$cid,"*) fail "The waiver comment $cid is cited more than once; cite one line with every finding id it covers." ;; esac
  is_bot "$login" && fail "The waiver author @$login is the agent's own identity; the agent cannot waive a finding."
  on_roster "$login" || fail "The waiver author @$login is not on the trusted roster."
  if [ "$(printf '%s' "$owner_repo" | tr 'A-Z' 'a-z')" != "$REPO_LC" ]; then
    fail "The waiver is from $owner_repo, not from $REPO."
  fi
  if ! fetched=$(gh api "repos/${owner_repo}/issues/comments/${cid}" --jq '{a: (.user.login // "" | ascii_downcase), b: (.body // ""), i: (.issue_url // ""), p: (.pull_request_url // "")}' 2>/dev/null); then
    fail "The waiver comment from @$login could not be read ($url)."
  fi
  author=$(printf '%s' "$fetched" | jq -r '.a')
  [ "$author" = "$login" ] || fail "The cited waiver comment was written by @${author:-unknown}, not by @$login."
  issue_url=$(printf '%s' "$fetched" | jq -r '.i')
  pr_url=$(printf '%s' "$fetched" | jq -r '.p')
  case "$issue_url" in
    *"/issues/${PR}"|*"/issues/${PR}/") ;;
    *)
      case "$pr_url" in
        *"/pulls/${PR}"|*"/pulls/${PR}/") ;;
        *) fail "The waiver from @$login is not on PR #$PR in $REPO." ;;
      esac ;;
  esac
  body=$(printf '%s' "$fetched" | jq -r '.b')
  if ! printf '%s' "$body" | norm | grep -qF -- "$quote"; then
    fail "The quoted waiver text is not in @$login's comment $url."
  fi
  for id in $wids; do
    if ! printf '%s' "$body" | grep -qwF -- "$id"; then
      fail "The waiver comment does not name $id; the maintainer's comment must name the finding it waives."
    fi
  done
  seen_comments="${seen_comments}${cid},"
  waiver_ids="${waiver_ids} ${wids}"
  verified=$((verified + 1))
done < <(printf '%s\n' "$section" | grep -E '\*\*Waiver:\*\*' || true)

for id in $accepted_ids; do
  if ! printf '%s\n' "$waiver_ids" | tr ' ' '\n' | grep -qxF -- "$id"; then
    fail "No verified waiver covers accepted finding $id; each accepted finding needs a waiver line naming it."
  fi
done
echo "Exception provenance: $accepted accepted ruling(s), $verified waiver comment(s) verified against the API."
exit 0

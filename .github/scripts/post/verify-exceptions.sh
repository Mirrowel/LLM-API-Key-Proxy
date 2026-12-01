#!/usr/bin/env bash
# Verify the provenance of every exception a compliance report ACCEPTS.
#
# An accepted exception must rest on a maintainer's words, not on the
# auditor's or the contributing session's. Each Accepted ruling in the
# report's Exceptions section therefore has to cite a waiver comment:
#
#   **Waiver:** @login <comment-url> "<quote>"
#
# and this script confirms, through the API, that the comment exists, was
# written by that login, the login is on the exact trusted roster, and the
# quote is really in the comment. A request dispatched with the summon is an
# argument to rule on; accepting it still needs a cited waiver.
#
# usage: verify-exceptions.sh --report FILE --roster FILE
#   --roster FILE   bare lowercase logins, one per line (fetch-roster.sh --print)
# exit 0 when every Accepted ruling is backed; exit 1 with ::error:: otherwise.

set -euo pipefail

REPORT=""; ROSTER=""
while [ $# -gt 0 ]; do
  case "$1" in
    --report) REPORT=${2:?}; shift 2 ;;
    --roster) ROSTER=${2:?}; shift 2 ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$REPORT" ] && [ -n "$ROSTER" ] || { echo "--report and --roster are required" >&2; exit 2; }
[ -f "$REPORT" ] || { echo "report file not found: $REPORT" >&2; exit 2; }
[ -f "$ROSTER" ] || { echo "roster file not found: $ROSTER" >&2; exit 2; }

fail() { echo "::error::$*"; exit 1; }
# One line, single spaces: comparisons ignore the source's line breaks.
norm() { tr '\n' ' ' | tr -s '[:space:]' ' ' | sed 's/^ //;s/ $//'; }

section=$(awk '/^### .*Exceptions/{f=1;next} f&&/^### /{f=0} f' "$REPORT")
[ -n "$section" ] || fail "Compliance report has no Exceptions section (### ⚖️ Exceptions)."

# An unfilled template is not a ruling: its placeholder carries the literal
# markers the checks below look for.
if printf '%s' "$section" | grep -qF '[AI to complete'; then
  fail "The Exceptions section still holds its template placeholder; it was not ruled on."
fi

accepted=$(printf '%s' "$section" | grep -cE '\*\*Ruling:\*\*[[:space:]]*\*\*Accepted\.?\*\*' || true)
rulings=$(printf '%s' "$section" | grep -c 'Ruling:' || true)
if [ "$rulings" -eq 0 ]; then
  # No ruling line: only ruling-shaped text (a citation or a bare acceptance)
  # is a problem; prose that merely says "waiver request" is not.
  if printf '%s' "$section" | grep -qE '\*\*Waiver:\*\*|\*\*Request:\*\*|\*\*Accepted\*\*|Ruling:'; then
    fail "The Exceptions section cites a waiver or request, or states an acceptance, without a Ruling line."
  fi
  exit 0
fi
if [ "$accepted" -gt 0 ] && ! printf '%s' "$section" | grep -qE '\*\*Waiver:\*\*[[:space:]]*@[A-Za-z0-9-]+[[:space:]]+https://github\.com/[^[:space:]#]+(#issuecomment-[0-9]+|/issues/comments/[0-9]+)'; then
  fail "An exception is accepted without a cited waiver comment (**Waiver:** @login <comment-url> \"<quote>\"). Provenance missing."
fi

# The roster file may separate logins with commas, semicolons or newlines,
# in any case; normalize to ",login,login,".
roster=",$(tr -s '[:space:],;' '\n' < "$ROSTER" | tr 'A-Z' 'a-z' | awk 'NF' | paste -sd ', ' -),"
roster=",$(printf '%s' "$roster" | tr -d ' ' | sed 's/^,//;s/,$//'),"
on_roster() { case "$roster" in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

verified=0
while IFS= read -r line; do
  [ -n "$line" ] || continue
  login=$(printf '%s' "$line" | sed -nE 's/.*\*\*Waiver:\*\*[[:space:]]*@([A-Za-z0-9-]+).*/\1/p' | tr 'A-Z' 'a-z')
  # GitHub prints a PR comment as .../pull/N#issuecomment-ID and an issue
  # comment as .../issues/comments/ID; both name a comment id.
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
  # The quote is the first quoted span after the URL; a ruling may follow it.
  rest=$(printf '%s' "$line" | sed -E 's@^.*https://github\.com/[^[:space:]#]+(#issuecomment-[0-9]+|/issues/comments/[0-9]+)@@')
  quote=$(printf '%s' "$rest" | sed -nE 's@^[^"]*"([^"]*)".*@\1@p' | tr -s '[:space:]' ' ' | sed 's/^ //;s/ $//')
  [ -n "$login" ] || fail "A waiver line names no login."
  [ -n "$url" ] || fail "The waiver from @$login names no comment URL."
  [ -n "$quote" ] || fail "The waiver from @$login carries no quoted text."
  case "$cid" in ''|*[!0-9]*) fail "The waiver from @$login names a malformed comment URL." ;; esac
  on_roster "$login" || fail "The waiver author @$login is not on the trusted roster."
  # One JSON response for both fields: a body with tabs or line breaks must
  # survive intact.
  if ! fetched=$(gh api "repos/${owner_repo}/issues/comments/${cid}" --jq '{a: (.user.login // "" | ascii_downcase), b: (.body // "")}' 2>/dev/null); then
    fail "The waiver comment from @$login could not be read ($url)."
  fi
  author=$(printf '%s' "$fetched" | jq -r '.a')
  [ "$author" = "$login" ] || fail "The cited waiver comment was written by @${author:-unknown}, not by @$login."
  if ! printf '%s' "$fetched" | jq -r '.b' | norm | grep -qF -- "$quote"; then
    fail "The quoted waiver text is not in @$login's comment $url."
  fi
  verified=$((verified + 1))
done < <(printf '%s\n' "$section" | grep -E '\*\*Waiver:\*\*' || true)

if [ "$accepted" -gt "$verified" ]; then
  fail "Only $verified waiver comment(s) verified for $accepted accepted ruling(s)."
fi
echo "Exception provenance: $accepted accepted ruling(s), $verified waiver comment(s) verified against the API."
exit 0

#!/usr/bin/env bash
# Prompt battery: the assembler contract only.
#
# Doctrine (operator-set): prompt prose is fully editable end to end - no
# content pins, not even security rules. Rule deletions belong to diff
# review and the review agent, not to CI. What stays machine-testable:
#   1. every manifest assembles (fail-closed assembler)
#   2. every braced ${VAR} a mode's parts use is in the list its RENDERER
#      passes to envsubst, and every listed var is defined in the dummy env
#      (extracted from the renderers, single source: the workflows and the
#      review kit)
#   3. a render leaves no unresolved placeholder
#   4. the workflow<->prompt marker coupling: the thread lane's review footer
#      verifier greps
#      posted reviews for a marker token; the assembled review modes must
#      teach the toolkit path that writes it
#   5. skill delivery mechanics (inline/install/skip/fail-closed)
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../.." || exit 1
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
PASS=0; FAIL=0
check() { if [ "$2" = "$3" ]; then echo "PASS: $1"; PASS=$((PASS+1)); else echo "FAIL: $1"; echo "  want=[$2]"; echo "  got =[$3]"; FAIL=$((FAIL+1)); fi; }

# ---- assembly cache: renders are deterministic per (parts+manifests+
# assembler) content; cache under .fixture-cache (gitignored, machine-local,
# same discipline as the scrub fixture template). Cold runs build, warm
# runs read - the 13 manifest assemblies are this battery's cost floor.
FIXROOT="${FIXTURE_CACHE:-$(cd "$SCRIPT_DIR/../.." && pwd)/.fixture-cache}"
CACHEKEY="$(cat .github/prompts/parts/*.md .github/prompts/manifests/*.manifest .github/prompts/skills/*/*.md .github/prompts/skills/*/meta.yml .github/scripts/assemble-prompt.sh 2>/dev/null | sha256sum | cut -c1-16)"
PROMPT_CACHE="$FIXROOT/prompts-$CACHEKEY"

# ---- dummy env: every var any renderer lists must resolve non-empty -----
export PR_AUTHOR=octocat PR_NUMBER=42 GITHUB_REPOSITORY=Own/repo PR_HEAD_SHA=abc123 BASE_BRANCH=main
export PULL_REQUEST_CONTEXT='<ctx>' DIFF_FILE_PATH=/tmp/d.txt
export THREAD_CONTEXT='<tc>' NEW_COMMENT_AUTHOR=someone NEW_COMMENT_BODY='<b>'
export GUEST_SUMMONER_LINE='<summoner>' SCRUB_REMOVALS_SUMMARY='<scrub>' TARGET_REPO=Other/x
export THREAD_NUMBER=42 THREAD_AUTHOR=octo IS_FIRST_REVIEW=true
export FULL_DIFF_PATH=/tmp/f.txt INCREMENTAL_DIFF_PATH=/tmp/i.txt LAST_REVIEWED_SHA=abc123
export ISSUE_CONTEXT='<ic>' ISSUE_NUMBER=7 ISSUE_AUTHOR=octo REVIEW_TYPE=FIRST
export DISCUSSION_NODE_ID=D_kwDO_123 DISCUSSION_TITLE='Disc Title' DISCUSSION_REPLY_TO_NODE=''
export PR_TITLE=t PR_BODY=b PR_LABELS=l REPORT_TEMPLATE=r DIFF_PATH=/tmp/c.txt CHANGED_FILES=c CHANGED_FILES_JSON=cj
export TRIGGER_MESSAGE='<tm>' PREVIOUS_BOT_REVIEWS='<pbr>' AGENT_REVIEW_HISTORY='<arh>' PREVIOUS_COMPLIANCE_REPORT='<pcr>'
export WORKING_CONTEXT='<working>' TRUSTED_PEOPLE='<roster>' REQUESTER_TAG='@octocat (OWNER, trusted)'
export SCRUB_LINES='<scrub lines>'
# Guest-lane variables (the guest brief is one user message, not a split).
export REQUESTER_CONTEXT='<requester>' TRUST_CONTEXT='<trust>' TRUST_CONTEXT_WARNING='' TRUST_CONTEXT_ERA=''
export COMPLIANCE_RULES='<rules>' COMPLIANCE_HISTORY='<history>' EXCEPTION_REQUEST='<req>'
export REBASE_CONTEXT='<rc>'
export REVIEW_KIT_SUMMARY='PR #42: Review type: FOLLOW-UP | Instructions: /tmp/instructions/review.md | Incremental diff: /tmp/kit/42/incremental_diff.patch (120 lines)'
export BOT_IDENTITY_LIST='mirrobot-agent,mirrobot-agent[bot]' BOT_IDENTITY_PRIMARY='mirrobot-agent'
export LABEL_PALETTE='<lp>'
export THREAD_IDENTITY='PR #42 "a title" by @octocat in Own/repo, head abc123.'
export EVENTS_SINCE_LAST_RUN='<delta>'
# Assemblies install the skills a manifest declares: keep them out of the
# operator's real ~/.config and note required ones under the scratch dir.
export SKILLS_DIR="$TMP/skills-install" SKILLS_REQUIRED_FILE="$TMP/skills-required.txt"

# ---- renderer lists, extracted from their single sources ----------------
# list_of <file> <VARNAME> -> sorted unique bare names on one line
list_of() {
  awk -v v="$2" -v q="'" '$0 ~ "^ *" v "=" q { print; exit }' "$1" \
    | sed -e "s/^ *//" -e "s/^[A-Z]*=//" \
    | tr -d "'\${}" \
    | tr ' ' '\n' | sed '/^$/d' | sort -u | tr '\n' ' '
}
R_THREAD_SYS=$(list_of .github/workflows/thread-turn.yml SYSVARS)
R_THREAD_USR=$(list_of .github/workflows/thread-turn.yml USERVARS)
R_PACK=$(list_of   .github/workflows/thread-turn.yml    IVARS)
R_KIT=$(list_of .github/scripts/generate-review-kit.sh   RVARS)
R_GUEST=$(list_of .github/workflows/bot-reply-guest.yml  GVARS)
R_CC=$(list_of  .github/workflows/compliance-check.yml   VARS)

# ---- mode -> renderer-list map (the render sites, not copies) -----------
mode_list() { case "$1" in
  thread-system)                                               printf '%s' "$R_THREAD_SYS" ;;
  thread-turn)                                                 printf '%s' "$R_THREAD_USR" ;;
  agentlib-review|review-memory-instructions)                  printf '%s' "$R_KIT" ;;
  agentlib-*)                                                  printf '%s' "$R_PACK" ;;
  bot-reply-guest)                                             printf '%s' "$R_GUEST" ;;
  compliance-first|compliance-followup|compliance-delta)       printf '%s' "$R_CC" ;;
  *)                                                           printf 'UNMAPPED' ;;
esac; }

# ---- 1. assembler self-verify (orphans, duplicate H2, fail-closed) ------
check "assembler --verify (no orphan parts, no duplicate H2)" ok \
  "$(bash .github/scripts/assemble-prompt.sh --verify >/dev/null 2>&1 && echo ok || echo broken)"

# ---- 2. per-manifest: assemble, substitution contract, clean render -----
# One pass per manifest, in parallel (background); raw assemblies are
# cached to $TMP for the marker section. Aggregation is grep-based.
run_mode() { # mode-name
  local mode="$1" raw lst used only_used missing v llist rendered leftover
  if [ -s "$PROMPT_CACHE/raw-$mode" ]; then
    raw="$(cat "$PROMPT_CACHE/raw-$mode")"
  else
    # One install dir per mode: the manifest assemblies run in parallel and
    # each install wipes stale mirrobot-* dirs, so a shared dir would race.
    raw="$(SKILLS_DIR="$TMP/skills-install-$mode" bash .github/scripts/assemble-prompt.sh "$mode" 2>/dev/null)"
    if [ -n "$raw" ]; then
      mkdir -p "$PROMPT_CACHE" 2>/dev/null && printf '%s' "$raw" > "$PROMPT_CACHE/raw-$mode"
    fi
  fi
  printf '%s' "$raw" > "$TMP/raw-$mode"
  [ -n "$raw" ] && check "$mode: assembles non-empty" yes yes || check "$mode: assembles non-empty" yes no

  lst="$(mode_list "$mode")"
  if [ "$lst" = "UNMAPPED" ]; then check "$mode: substitutions resolve (no renderer list)" mapped unmapped; return 0; fi

  # Contract (one-directional by design): every BRACED ${X} placeholder in
  # the assembled prose must be in the renderer's envsubst list - an
  # unlisted placeholder reaches the agent as a literal "${X}". Bare $X is
  # deliberately not counted: prose also legitimately contains shell snippets
  # ($b, $KEY in examples) that are NOT placeholders. Listed-but-unused is
  # fine too - renderers pass union lists shared across mode variants.
  used="$(printf '%s' "$raw" | grep -o '\${[A-Za-z_][A-Za-z0-9_]*}' | tr -d '${}' | sort -u | tr '\n' ' ')"
  only_used=""
  for v in $used; do case " $lst " in *" $v "*) ;; *) only_used="$only_used $v" ;; esac; done
  missing=""
  for v in $lst; do [ "${!v+set}" = set ] || missing="$missing $v"; done
  if [ -z "$only_used" ] && [ -z "$missing" ]; then
    check "$mode: substitutions resolve (placeholders listed, vars defined)" ok ok
  else
    check "$mode: substitutions resolve (unlisted:${only_used:- none}; undefined:${missing:- none})" ok mismatch
  fi

  # render with the mode's own list -> no unresolved ${...} may remain
  llist=""
  for v in $lst; do llist="$llist"'\${'"$v}"; done
  rendered="$(printf '%s' "$raw" | envsubst "$llist")"
  leftover="$(printf '%s' "$rendered" | grep -o '\${[A-Za-z_][A-Za-z0-9_]*}' | head -3 | tr '\n' ' ')"
  check "$mode: renders with no unresolved \${VAR}" none "${leftover:-none}"
}
for man in .github/prompts/manifests/*.manifest; do
  mode="$(basename "$man" .manifest)"
  run_mode "$mode" >> "$TMP/log-$mode" 2>&1 &
done
wait
cat "$TMP"/log-* 2>/dev/null | sort
PASS=$(cat "$TMP"/log-* 2>/dev/null | grep -c '^PASS:')
FAIL=$(cat "$TMP"/log-* 2>/dev/null | grep -c '^FAIL:')

# ---- 3. workflow<->prompt marker coupling -------------------------------
# The footers live in the posting toolkit (_lib.sh is the single writer) and
# the workflow greps the tokens back out of posted reviews. The review modes
# must submit through the toolkit, or the markers never land.
sha_tok="$(grep -o 'last_reviewed_sha' .github/workflows/thread-turn.yml | head -1)"
sig_tok="$(grep -o 'This review was generated by an AI assistant' .github/workflows/thread-turn.yml | head -1)"
lib=".github/scripts/post/_lib.sh"
check "markers: workflow greps both tokens, the toolkit writes both" ok \
  "$([ -n "$sha_tok" ] && [ -n "$sig_tok" ] && grep -qF 'last_reviewed_sha:' "$lib" && grep -qF 'This review was generated by an AI assistant' "$lib" && echo ok || echo broken)"
miss=""
for mode in agentlib-review; do
  grep -qF '/tmp/post/post-review.sh' "$TMP/raw-$mode" 2>/dev/null || miss="$miss $mode"
done
check "markers: every review mode submits through the toolkit" none "${miss:-none}"

# ---- 4. skills: delivery mechanics, fail-closed --------------------------
# One body per skill, two deliveries: inline in the lanes that always need it
# and an installed skill in the conversational lane. A review that must grade
# can never depend on loading a skill.
SKILLS_SRC=".github/prompts/skills"
check "skills: inline delivery renders, installs nothing, injects no routing block" yes \
  "$(mkdir -p "$TMP/inline" && LABEL_PALETTE='<lp>' SKILLS_DIR="$TMP/inline/skills" SKILLS_ENVSUBST='${LABEL_PALETTE}' bash .github/scripts/assemble-prompt.sh agentlib-review > "$TMP/inline/prompt.txt" 2>/dev/null \
    && grep -qF '<lp>' "$TMP/inline/prompt.txt" \
    && ! grep -qF '${LABEL_PALETTE}' "$TMP/inline/prompt.txt" \
    && [ "$(find "$TMP/inline/skills" -maxdepth 1 -type d -name 'mirrobot-*' 2>/dev/null | wc -l | tr -d ' ')" = 0 ] \
    && ! grep -qF '[SKILLS FOR THIS RUN]' "$TMP/inline/prompt.txt" && echo yes || echo no)"

mkdir -p "$TMP/inst/skills/mirrobot-stale" "$TMP/bare"
INST="$TMP/inst/skills"
LABEL_PALETTE='<lp>' SKILLS_DIR="$INST" SKILLS_REQUIRED_FILE="$TMP/inst/req.txt" \
  SKILLS_ENVSUBST='${LABEL_PALETTE}' SKILL_INSTALL_SKIP='discussions' SKILLS_INSTALL=1 \
  bash .github/scripts/assemble-prompt.sh thread-system > "$TMP/inst/prompt.txt" 2>/dev/null
LABEL_PALETTE='<lp>' SKILLS_DIR="$TMP/bare/skills" SKILLS_ENVSUBST='${LABEL_PALETTE}' \
  bash .github/scripts/assemble-prompt.sh thread-system >/dev/null 2>&1
check "skills: install sweeps stale, honors skip, namespaces and renders the body" yes \
  "$([ ! -d "$INST/mirrobot-stale" ] && [ ! -e "$INST/mirrobot-discussions" ] \
    && head -1 "$INST/mirrobot-labels/SKILL.md" | grep -qx -- '---' \
    && sed -n '2p' "$INST/mirrobot-labels/SKILL.md" | grep -qx 'name: mirrobot-labels' \
    && sed -n '3p' "$INST/mirrobot-labels/SKILL.md" | grep -qE '^description: ".*"$' \
    && grep -qF '<lp>' "$INST/mirrobot-labels/SKILL.md" \
    && ! grep -qE '\$\{[A-Za-z_]+\}' "$INST/mirrobot-labels/SKILL.md" \
    && [ "$(find "$TMP/bare/skills" -maxdepth 1 -type d -name 'mirrobot-*' 2>/dev/null | wc -l | tr -d ' ')" = 0 ] && echo yes || echo no)"

mkdir -p "$TMP/sb"
cp -r .github/prompts/parts .github/prompts/manifests "$TMP/sb/"
cp -r "$SKILLS_SRC" "$TMP/sb/skills"
cp .github/scripts/assemble-prompt.sh "$TMP/sb/"
printf 'skill:labels\n' > "$TMP/sb/manifests/zz-skill.manifest"
printf 'name: mirrobot-labels\n' > "$TMP/sb/skills/labels/meta.yml"
SKILLS_DIR="$TMP/sb/skills-out" SKILLS_INSTALL=1 bash "$TMP/sb/assemble-prompt.sh" zz-skill >/dev/null 2>"$TMP/sb/err"
check "skills: an invalid meta fails closed" "1" "$?"
check "skills: the failure names the skill" yes "$(grep -q "skill 'labels'" "$TMP/sb/err" && echo yes || echo no)"
printf 'name: mirrobot-labels\ndescription: test skill\n' > "$TMP/sb/skills/labels/meta.yml"
printf 'Unresolved ${NOPE} placeholder.\n' > "$TMP/sb/skills/labels/body.md"
SKILLS_DIR="$TMP/sb/skills-out" SKILLS_ENVSUBST='${LABEL_PALETTE}' LABEL_PALETTE=x SKILLS_INSTALL=1 \
  bash "$TMP/sb/assemble-prompt.sh" zz-skill >/dev/null 2>"$TMP/sb/err2"
check "skills: an unresolved placeholder fails closed" "1" "$?"
check "skills: the failure names the placeholder" yes "$(grep -q 'NOPE' "$TMP/sb/err2" && echo yes || echo no)"
SKILLS_DIR="$TMP/sb/skills-out" SKILLS_INSTALL=1 bash "$TMP/sb/assemble-prompt.sh" zz-skill >/dev/null 2>"$TMP/sb/err3"
check "skills: an install without a render list fails closed" "1" "$?"
check "skills: that failure names the lane requirement" yes "$(grep -q 'SKILLS_ENVSUBST' "$TMP/sb/err3" && echo yes || echo no)"
printf 'skill:nope\n' > "$TMP/sb/manifests/zz-skill.manifest"
SKILLS_DIR="$TMP/sb/skills-out" SKILLS_INSTALL=1 bash "$TMP/sb/assemble-prompt.sh" zz-skill >/dev/null 2>&1
check "skills: a missing skill fails closed" "1" "$?"
rm -rf "$TMP/sb"

# ---- 5. on-demand sets: manifest membership -----------------------------
# Which lane declares which skill/set is a structure question (a manifest
# line), not a prose question: pin the membership, never the wording.
check "skills: opinion+reactions are installed where conversation happens, hierarchy where issues are managed" yes \
  "$(grep -qx 'skill:opinion' .github/prompts/manifests/thread-system.manifest \
    && grep -qx 'skill:opinion' .github/prompts/manifests/bot-reply-guest.manifest \
    && grep -qx 'skill:reactions' .github/prompts/manifests/thread-system.manifest \
    && grep -qx 'skill:reactions' .github/prompts/manifests/bot-reply-guest.manifest \
    && grep -qx 'skill:hierarchy' .github/prompts/manifests/thread-system.manifest \
    && ! grep -qx 'skill:hierarchy' .github/prompts/manifests/bot-reply-guest.manifest && echo yes || echo no)"
check "merge: the endpoint set exists and only the home lane writes it" yes \
  "$([ -f .github/prompts/manifests/agentlib-merge.manifest ] \
    && [ -f .github/prompts/parts/agentlib-merge.md ] \
    && grep -q 'assemble-prompt.sh agentlib-merge' .github/workflows/thread-turn.yml \
    && ! grep -q 'agentlib-merge\|instructions/merge.md' .github/workflows/bot-reply-guest.yml && echo yes || echo no)"

# ---- 6. channel split: instructions in the system, content in the turn ----
# The stateless default output and the system+user split carry the same parts
# (order differs; separators are structural). System = instructions: the rule
# parts, the state-dependent wordings (working context, roster), the protocol
# and the backup pointer. User = this turn's content: facts, requester tags,
# scrub lines and the untrusted thread data.
PER_TURN='\$\{(PR_BODY|PR_TITLE|PR_AUTHOR|CHANGED_FILES|PREVIOUS_COMPLIANCE_REPORT|COMPLIANCE_HISTORY|EXCEPTION_REQUEST|TRIGGER_MESSAGE|THREAD_CONTEXT|PREVIOUS_BOT_REVIEWS|AGENT_REVIEW_HISTORY|PR_LABELS|EVENTS_SINCE_LAST_RUN|PR_NUMBER|PR_HEAD_SHA|BASE_BRANCH|REVIEW_TYPE|REQUESTER_TAG|SCRUB_LINES|THREAD_IDENTITY)\}'
for mode in compliance-first compliance-followup compliance-delta; do
  full=$(bash .github/scripts/assemble-prompt.sh "$mode")
  sys=$(bash .github/scripts/assemble-prompt.sh --system "$mode")
  usr=$(bash .github/scripts/assemble-prompt.sh --user "$mode")
  printf '%s\n' "$full" | grep -v '^---$' | grep -v '^[[:space:]]*$' | sort > "$TMP/$mode.full"
  printf '%s\n%s\n' "$sys" "$usr" | grep -v '^---$' | grep -v '^[[:space:]]*$' | sort > "$TMP/$mode.split"
  check "split: $mode system+user keeps every line" yes "$(cmp -s "$TMP/$mode.full" "$TMP/$mode.split" && echo yes || echo no)"
  bad=$(printf '%s' "$sys" | grep -oE "$PER_TURN" | sort -u | tr '\n' ' ')
  check "split: $mode system carries no per-turn content" "" "$bad"
  check "split: $mode system carries the state-dependent rules" yes \
    "$(printf '%s' "$sys" | grep -qF '${WORKING_CONTEXT}' && printf '%s' "$sys" | grep -qF '${TRUSTED_PEOPLE}' && printf '%s' "$sys" | grep -q 'Trusted People Roster' && printf '%s' "$sys" | grep -q 'WHO IS ASKING' && printf '%s' "$sys" | grep -q 'SCRUB REPORT' && echo yes || echo no)"
  check "split: $mode user carries the facts, the tag and the scrub lines" yes \
    "$(printf '%s' "$usr" | grep -q 'THREAD FACTS' && printf '%s' "$usr" | grep -qF '${PR_NUMBER}' && printf '%s' "$usr" | grep -qF '${REQUESTER_TAG}' && printf '%s' "$usr" | grep -qF '${SCRUB_LINES}' && echo yes || echo no)"
  check "split: $mode system carries the one protocol for the run type" yes \
    "$(printf '%s' "$sys" | grep -q 'Protocol' && printf '%s' "$sys" | grep -q 'Run type' && ! printf '%s' "$usr" | grep -q 'Protocol for' && echo yes || echo no)"
  if [ "$mode" = "compliance-delta" ]; then
    check "split: $mode user carries the delta and the audit inputs" yes \
      "$(printf '%s' "$usr" | grep -qF '$EVENTS_SINCE_LAST_RUN' && printf '%s' "$usr" | grep -qF '${PREVIOUS_COMPLIANCE_REPORT}' && printf '%s' "$usr" | grep -qF '${EXCEPTION_REQUEST}' && ! printf '%s' "$usr" | grep -qF '$THREAD_CONTEXT' && echo yes || echo no)"
  else
    check "split: $mode user carries the context data" yes "$(printf '%s' "$usr" | grep -qF '${PR_BODY}' && printf '%s' "$usr" | grep -qF '$THREAD_CONTEXT' && printf '%s' "$usr" | grep -qF '${COMPLIANCE_HISTORY}' && printf '%s' "$usr" | grep -qF '${EXCEPTION_REQUEST}' && echo yes || echo no)"
  fi
  check "split: $mode system carries the backup pointer, not the facts" yes \
    "$(printf '%s' "$sys" | grep -q 'CONTEXT BACKUP' && ! printf '%s' "$sys" | grep -q 'THREAD FACTS' && echo yes || echo no)"
done
check "split: the compliance system prompt is the same across modes" yes \
  "$( [ "$(bash .github/scripts/assemble-prompt.sh --system compliance-first)" = "$(bash .github/scripts/assemble-prompt.sh --system compliance-followup)" ] && [ "$(bash .github/scripts/assemble-prompt.sh --system compliance-first)" = "$(bash .github/scripts/assemble-prompt.sh --system compliance-delta)" ] && echo yes || echo no)"
full=$(bash .github/scripts/assemble-prompt.sh agentlib-review)
sys=$(bash .github/scripts/assemble-prompt.sh --system agentlib-review)
usr=$(bash .github/scripts/assemble-prompt.sh --user agentlib-review)
check "split: a manifest with no user parts is all system" yes "$([ "$full" = "$sys" ] && echo yes || echo no)"
check "split: that manifest has an empty user channel" "" "$usr"
full=$(bash .github/scripts/assemble-prompt.sh thread-system)
sys=$(bash .github/scripts/assemble-prompt.sh --system thread-system)
usr=$(bash .github/scripts/assemble-prompt.sh --user thread-system)
check "split: the thread system is all system" yes "$([ -z "$usr" ] && [ "$full" = "$sys" ] && echo yes || echo no)"
bad=$(printf '%s' "$sys" | grep -oE "$PER_TURN" | sort -u | tr '\n' ' ')
check "split: the thread system carries no per-turn content" "" "$bad"
check "split: the thread system carries the roster and the working context" yes \
  "$(printf '%s' "$sys" | grep -qF '${WORKING_CONTEXT}' && printf '%s' "$sys" | grep -qF '${TRUSTED_PEOPLE}' && echo yes || echo no)"
full=$(bash .github/scripts/assemble-prompt.sh thread-turn)
sys=$(bash .github/scripts/assemble-prompt.sh --system thread-turn)
usr=$(bash .github/scripts/assemble-prompt.sh --user thread-turn)
check "split: the thread turn manifest is a pure user message" yes "$([ -z "$sys" ] && [ "$full" = "$usr" ] && echo yes || echo no)"
check "split: the thread turn user carries the identity fact" yes "$(printf '%s' "$usr" | grep -qF '${THREAD_IDENTITY}' && echo yes || echo no)"

# prune superseded prompt-cache generations (keep only the current key)
ls -dt "$FIXROOT"/prompts-* 2>/dev/null | awk 'NR>1' | xargs -r rm -rf

echo "----"; echo "PASS=$PASS FAIL=$FAIL"
[ "$FAIL" -eq 0 ]

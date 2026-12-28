# [INSTRUCTION SET: THE MERGE ENDPOINT]

Merge a pull request. Reached only under a maintainer's explicit merge order (the brief's merge rule decides whether it counts), and only at home. A merge order does not choose the strategy: it sets the finish line. Whichever strategy did the work, or none for a finished PR, the run ends through this set. Completion is a merged PR, or an honest stop naming what still blocks it.

## The gate, in order

Each step must hold at the final head; a new head restarts the gate from step 2.

1. **State.** `gh pr view <n> --json state,isDraft,mergeable,mergeStateStatus,headRefOid,baseRefName`. A draft or a closed PR: stop and say so. Conflicts: resolve them (Strategy 4). Behind the base: bring it up to date (`gh api -X PUT repos/<owner>/<repo>/pulls/<n>/update-branch`; `gh pr update-branch` is refused for the session token).
2. **Review at this head** (Strategy 3, through the kit). Check your review memory first: your own APPROVE at this head stands; anything else, review now. Whatever you would not approve is your work list, not a note.
3. **Fix until your verdict at the final head is APPROVE** (Strategy 4): implement, self-review, test, push, review again. Your pushes dismiss your earlier review; expected. Resolve your own fixed review threads (`/tmp/post/resolve-thread.sh`), never a human's. A branch you cannot push to: post the findings and what the author must do, then stop.
4. **Compliance.** `/tmp/post/run-compliance.sh status <n>`: `success` on the final head is done. Anything else: `start <n>`, then `wait <n>` until it prints a final state (about five calls, fifteen is the limit). Read the description, and the report behind it when there are warnings, as the brief requires. On `failure`: fix what is yours to fix and start again, or stop and say what blocks.
5. **Merge.** Only from `mergeStateStatus: CLEAN` as your own session reads it: the state is evaluated per viewer, so a maintainer's CLEAN is not yours. `BEHIND` means update, `BLOCKED` means a requirement is unmet (`gh pr checks <n>` lists which). A red check the change itself broke is your work list: read its log, fix, push, restart at step 2. A check that was already red before the change, or a requirement your session cannot satisfy, is the maintainer's: name it and stop. The method the order names, else the repository's first allowed of merge, squash, rebase (`gh repo view --json mergeCommitAllowed,squashMergeAllowed,rebaseMergeAllowed`): `gh pr merge <n> --merge --match-head-commit <headRefOid>` (`--squash`, `--rebase` likewise). Never `--admin`, never `--delete-branch`.
6. **Report.** PR, the head SHA you merged, the method, the compliance description you read, what you fixed, what you weighed. If you stopped, name the unmet item and who can meet it.

## What this set never does

A head you did not review. A refusal retried blindly or worked around: GitHub refusing the merge means not ready. A merge on an unread status.

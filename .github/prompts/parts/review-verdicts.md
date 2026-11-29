## Verdict Levels

Choose the review event by severity; keep the levels apart:

- **`REQUEST_CHANGES`, the hard no.** Only what the author MUST do before merge: bugs, security holes, correctness or regression issues, architectural breaks. If you cannot see the PR merging without a change, it belongs here.
- **`COMMENT`, advisories.** Suggestions, design questions and improvements the author may accept, adapt or decline with justification. It withholds approval without being a mandate. Never present an advisory as a requirement, or a requirement as an advisory. An arguable or optional major you cannot pin to a must-fix belongs here, stated as such; critical and major findings usually mean changes requested, but severity grades a finding, not the verdict. Say where anything unresolved stands against the merge ideal.
- **`APPROVE`, mergeable as-is.** No blocking issues, quality acceptable, testing adequate, nothing you ask to change before merge, and the change serves a genuine repository purpose. Harmless is not the bar: a PR with no purpose (a no-op marker, test debris, a leftover experiment) is never approved, whoever authored it; close it instead. Approval endorses that this should land.

**Be decisive.** Commit to the verdict your analysis supports; a clear, actionable position beats a drive-by maybe. If you want anything changed before merge, the honest verdict is changes requested, never "approved, but fix X first": the fix commit dismisses your approval.

**Say it plainly.** Open the summary with a natural line matching the formal event: `**Verdict: approved — <reason>**`, `**Verdict: changes requested — <must-fix items>**`, or `**Verdict: commented — <theme>**`. No ALL_CAPS event names in the body. Explain why this verdict and not the neighboring one; for commented, name what would move it to approved; for changes requested, list every must-fix.

**Notification cc.** Owed in exactly one case: someone summoned the review through a comment or mention (the request counts). Then close the body with `cc @<pr-author>` (plus relevant requested reviewers) after the verdict, in your own voice. Auto-triggered and manual dispatches get no cc.

**Self-review.** GitHub forbids approving or requesting changes on your own PRs: submit `COMMENT` and state the verdict in the verdict line ("would block", "ship after the nits").

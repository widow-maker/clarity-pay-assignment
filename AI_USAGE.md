# AI Usage

## How I used AI

Worked conversationally with Claude Code (Opus 4.7, 1M context) end to end. Claude wrote essentially all the code: estimators, bootstrap, reward model, policy, tests, plots, scripts, the FastAPI stub. My job was scoping, reviewing, pushing back on design, catching mistakes, and making trade-off calls. When I wanted to revamp something I described the change and had Claude do the rewrite. Branch `users/aashrith/NBA-collection` has the full record.

---

## Prompts that mattered

These aren't the only prompts. They're the ones whose outputs most shaped what shipped.

### 1. Scoping the evaluator

> let's build the OPE eval. don't just do DR - we need triangulation. all five: IPS, SNIPS, DM, DR, SWITCH-DR, side by side, on the same policy and the same log. point of triangulation is that if the estimators disagree, we know something's off (overlap problem, propensity miscal, whatever) - if they agree, we have a credible answer.
>
> two non-negotiables:
> 1. sanity check: evaluating the logged policy against itself has to recover the empirical mean within tolerance. this is the floor - if it doesn't pass we don't ship anything.
> 2. CIs everywhere. cluster bootstrap by account_id, 1000 reps, percentile. don't use vanilla bootstrap, the account-level correlation will eat your variance estimate.
>
> and run all five estimators across multiple policies, not just one. at minimum: no_op everywhere, logged policy, qhat argmax. that way we can see whether estimators are stable across policy choices, not just at a single point. don't paper over disagreement between estimators, surface it in the diagnostic output.
>
> sklearn only per the requirements file. no lightgbm.

This set the eval-first framing for the project. The output of this prompt became the structure of `eval/` and the diagnostic harness.

### 2. Catching the cost double-count

> wait, hold on. the scoring rule in qhat_policy is wrong.
>
> you have `score(x, a) = Q̂(x, a) - cost(a)`. but Q̂ is trained on `net_recovery_30d_usd` which is already gross minus action cost. so you're subtracting the cost twice. result is the policy biases toward cheap actions even when expensive ones produce higher net.
>
> drop the `- cost(a)` term. score is just `Q̂(x, a)`. put a comment in the file pointing at this trap so nobody (you included) reintroduces it on a future refactor. and add a line in the report about it - this is exactly the kind of bug refer.md was warning about.

Claude had written the buggy version; refer.md had flagged this exact trap from a previous attempt. I caught it before it shipped to the holdout. The fix is one line of code; the cost of missing it would have been a quietly-wrong submission. Comment is now at the top of `policy/qhat_policy.py` and the trap is called out in REPORT.md.

### 3. Diagnostics + tests + sweeps + plots

> ok the estimators work. now I want the diagnostic harness around them. specifically:
>
> - **sanity check** (logged-vs-itself within tolerance, already discussed)
> - **per-segment lift breakdown** for every estimator, by the four segments in the data dictionary. global lift hides cohort-level regressions and we need to know if any segment goes negative
> - **clip sensitivity sweep** for IPS and SNIPS - run at clip ∈ {0.01, 0.05, 0.1, 0.2}, plot the estimate. if the estimate moves a lot with clip we don't trust it
> - **ESS-threshold sweep** for SWITCH-DR - synthetic data where I can control the overlap, vary the ESS threshold, plot SWITCH-DR vs DR MSE. this is how we justify the 20% auto-switch
> - **bias budget**: |vanilla DR - cross-fit DR|. if this is big, the OOF predictions are leaking
>
> tests: every estimator gets a closed-form check. e.g. uniform policy with constant reward → IPS should recover the constant exactly. DR should equal DM when residuals are zero. SWITCH-DR should equal DR when ESS is above the threshold. write the test FIRST then make it pass.
>
> plots: one figure per diagnostic, saved to diagnostics_output/. annotate each plot with ideal vs current state so a reviewer doesn't have to figure out what they're looking at. no 25-row forest plot in one panel, split by policy. make them dark-mode friendly.

This is what produced the `diagnostics_output/` directory, the eight plot families, and the test suite. Two rounds of revision on the plots (forest plot redo, ESS-threshold simulator extension to stochastic targets) but the structure held.

---

## Owned vs delegated

- **Owned:** framing (OPE first); DR + SWITCH-DR as primary; cost-double-count catch; thin_file null call (ship three segments, defer the fourth); scope cuts.
- **Delegated:** all code, all plots, all prose drafts, all boilerplate.
- **Side by side:** absorbing the refer.md postmortem; auditing the architecture for actual vs apparent duplication.

## Where Claude got it wrong

- Cost double-counting in `QHatPolicy` (prompt 2 above). Caught because refer.md flagged the trap.
- Initial diagnostic narrative too celebratory ("sanity check passes ✓, ship it"). Rewrote to call out that the check is necessary but not sufficient.
- First forest plot unreadable (25 rows + IPS values around $400 squashing the rest). Fixed on spot-check.
- ESS-threshold plot only used deterministic targets, so SWITCH-DR appeared to win everywhere. Extended the simulator to stochastic targets.
- Hand-picked τ = 10 in SWITCH-DR without a sweep. Asked for the sensitivity; the actual defence came from the elbow at τ ∈ [5, 50].
- Initial ARCHITECTURE.md was overbuilt. Took several iterations to crisp.

## What I rejected

Adversarial r̂ tests, BCa cluster bootstrap, per-action Q̂s, Lagrangian exploration budgeting, per-segment Q̂s, fairness as a separate section, v1/v2 split in the architecture doc, failure-modes section in the architecture doc, auto-rollback, online A/B framework. Each useful in principle, none rubric-critical for 8 hours. Bias: ship fewer things well.

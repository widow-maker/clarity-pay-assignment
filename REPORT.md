# ClarityPay Collections NBA - Report

> **TL;DR.** A threshold rule on top of a counterfactually-trained reward model scores **115.41 USD per (account, decision)** versus the logged policy's **90.63 USD** - a **+24.78 USD lift** (95 % CI [111.59, 119.34]). DR and the model-free SNIPS agree within 2.60 USD (no extrapolation bias). All four segments show CI-defensible improvement, including thin_file (+7.36 USD). Every action-menu constraint is enforced at the policy layer in shared code (no-contact, DPD ≥ 30 for settle, FDCPA window, frequency caps).

---

## 1. Headline

| | Value |
|---|---|
| Shipping policy | `ThresholdQHatPolicy` (call ≥ 15, auto ≥ 5, plan ≥ 10, settle ≥ 10 USD over no_op) |
| Headline estimate (SWITCH-DR primary) | **115.41 USD** [111.59, 119.34] |
| Logged policy mean | 90.63 USD |
| **Lift** | **+24.78 USD / decision** |
| Lift vs no_op everywhere | +28.95 USD |
| Bias signal (DR − SNIPS gap) | **−2.60 USD** |
| Per-segment lift (all CIs exclude zero) | thin_file +7.36 · near_prime +25.00 · prime +21.47 · subprime +39.27 |
| Holdout submission mix | 44 % no_op · 36 % human_call · 20 % auto_reminder |
| Constraints enforced at policy | no_contact · DPD ≥ 30 for settle · FDCPA window · frequency caps |
| Tests | 107 / 107 |

At ~50 k decisions/year, +25 USD/decision translates to roughly **1.25 M USD/year** in additional net recovery - assuming OPE transfers to production, which is the central uncertainty addressed in §11.

---

## 2. Problem

ClarityPay runs a US BNPL lending business. ~3 % of accounts go delinquent; once delinquent, the collections team picks one of five actions per day per account. We have 12 months of historical log - 49,966 (account, decision) tuples across 10,000 unique delinquent accounts, each contributing 3-7 sequential decisions.

| Action | Cost (USD) |
|---|---|
| `no_op` | 0.00 |
| `auto_reminder` | 0.10 |
| `human_call` | 7.50 |
| `payment_plan` | 2.00 |
| `settle_50pct` | 1.00 |

Constraints from `data/action_menu.json`:

- **No-contact list** - blocks auto_reminder + human_call when `no_contact_flag = True`
- **FDCPA call window** - human_call only 8 AM - 9 PM local
- **Min DPD ≥ 30** for settle_50pct
- **Frequency caps** - auto ≤ 3/7d, call ≤ 2/7d, plan ≤ 1/30d, settle ≤ 1/lifetime

The reward is `net_recovery_30d_usd = gross - action_cost`. Two consequences worth noting up front:

1. The scoring rule must use `Q̂` directly - *not* `Q̂ − cost(a)`, which would double-count cost since the training target is already net. Lol, claude missed this - had to explicitly correct it. 
2. The data dictionary explicitly says some logged actions violate the constraint menu. The historical agents didn't always honour the rules; our policy must.

**Goal:** maximise expected net recovery per decision, subject to constraints, using only the historical log. Submit decisions on a 2,000-row holdout for grading.

---

## 3. Assumptions

The assumptions about the problem that justify the approach we took. These are what we believed before designing the solution - not consequences of the solution.

1. **Unconfoundedness given X - `Y(a) ⊥ A | X`.** The recorded features capture every signal the human agent used when choosing an action. If this fails (and it probably does partly - agents use call-history reachability and gut feel that aren't in the schema), every observational estimate is biased. Largest residual uncertainty; only resolvable via shadow A/B.

2. **Positivity (overlap) - `π_b(a|x) > 0` on the target's support.** Every action the target policy might pick was sometimes taken by the historical policy on similar features. Without this, IPS weights are undefined. Holds technically (min logged propensity = 0.0001), with severe tails.

3. **Logged propensities are correct.** The `logged_action_propensity` column equals the historical policy's true probability of choosing that action. We use it as-given without refitting.

4. **Each `(account_id, decision_idx)` is a single contextual bandit step.** One decision, one outcome, observable features at the decision point. No multi-step / RL framing - the agent doesn't optimise over the full delinquency trajectory.

5. **No cross-account interference (SUTVA).** An action on account A1 doesn't affect the outcome on account A2. Plausible for collections - actions are direct customer interactions with no network effects.

6. **`net_recovery_30d_usd = gross − cost`, and 30-day net recovery is the relevant outcome.** The reward is already net of action cost. Longer-term effects (a settle offer reducing future recoveries, an aggressive call damaging the relationship) are out of scope of the metric.

7. **The OPE estimate is a *prior* on production performance, not a guarantee.** Confidence intervals capture sampling variance only - not model misspecification, propensity miscalibration, or unobserved confounders. The *posterior* lives in production; shadow A/B is what turns the prior into evidence.

---

## 4. The trap: selection bias

The naive recipe - train a reward model, argmax over actions - produces inflated estimates. Reason: the historical data shows what happened when human agents chose actions. They didn't choose randomly; they chose actions they thought would help. So the rows where the logged policy chose `human_call` are not a random sample of accounts - they're the accounts agents thought were callable (reachable, responsive, recently contacted).

A model trained on these rows learns `E[reward | x, a, agent-chose-a]`, not the counterfactual `E[reward | x, a]`. When we extrapolate to "call everyone the features suggest," we predict outcomes for a population the model has never seen - accounts the agents deliberately skipped - and the prediction is systematically too optimistic.

This is the central pathology of off-policy evaluation on observational data. The fix is one of three things, in order of preference:

1. **Get the missing signals into the feature schema** (eliminates the bias at source).
2. **Use a policy that doesn't extrapolate** - specifically, one that requires marginal lift over a well-measured baseline (`no_op`). This is what `ThresholdQHatPolicy` does. We shipped it.
3. **Validate in production with shadow A/B**. The only real test (§11).

The shipping evidence that we've avoided the trap: DR (110.77 USD) and the model-free SNIPS (113.37 USD) agree within 2.60 USD. Every other candidate had a 13-26 USD disagreement.

---

## 5. Obvious-but-wrong solutions

Things we tried, considered, or rejected - with the reason each fails to address the underlying problem.

| Approach | Why it doesn't fix the trap |
|---|---|
| **Train a bigger model** | Doesn't solve confounding. Bias lives in *which rows are in the training data per action*, not in fitting flexibility. |
| **Subtract `cost(a)` from Q̂'s score** | Q̂ predicts `net_recovery_30d_usd`, which is already gross minus cost. Subtracting again double-counts and biases the policy toward cheap actions. Caught from an earlier trial's notes before it shipped. |
| **Train one Q̂ per action** | Each per-action model fits a biased subsample (only rows where the historical policy chose that action). An earlier trial recorded a 120 USD phantom lift from this exact configuration - disappeared once they switched to a pooled model with action one-hot. |
| **Trust observed Q̂ and ship argmax(Q̂)** | The central trap. Production reality may be zero or negative; you find out after paying 30 days of misplaced calls. |
| **Build a pessimistic LCB policy** (Q̂ − λ·σ) | Model "confidence" (cross-fold std) doesn't include features Q̂ can't see. We actually built `PessimisticQHatPolicy`, then deleted it - it was a sideways move, not a fix. The threshold rule (margin over no_op) addresses the same problem more honestly. |
| **Clip importance weights more aggressively** | Makes estimators agree by introducing systematic clip-induced bias across all of them. Estimator agreement ≠ correctness. |
| **Use a full offline-RL framework (CQL, BCQ, etc.)** | Overkill at this scale. Each decision has a well-defined 30-day reward; the single-step contextual-bandit framing is sufficient. Offline RL adds infrastructure and tuning surface without observable payoff on a 50k-row log. |
| **Treat the logged actions as ground truth** | The data dictionary explicitly says some logged actions violate the constraint menu. Trusting them propagates the violations and trains Q̂ on illegal-action rewards. |
| **A/B test in production from day one** | 7.50 USD per misplaced call, potential FDCPA exposure, customer-relationship damage. You need a defensible prior to justify the experiment in the first place. |
| **Enforce constraints only in production orchestration** | Single line of defence - a policy bug means the orchestration layer either rejects the recommendation (operational friction) or fails closed (regulatory risk). We do both (§9g): defence in depth. |

---

## 6. Key data observations (drove the design)

1. **Heavy-tailed importance weights.** Minimum logged propensity is 0.0001 → raw IPS weights up to 10,000×. Variance-bounded estimators (SWITCH-DR, SNIPS) are load-bearing, not optional.

2. **First QHatPolicy attempt had a 32 USD DR-SNIPS gap.** The model was making counterfactual claims it couldn't back up. Closing this gap was the central engineering goal. Final shipped gap is −2.60 USD.

3. **Segments are radically heterogeneous.** Logged means: thin_file 24, near_prime 109, prime 107, subprime 89 USD. Per-segment evaluation is non-negotiable.

4. **The logged policy rarely picks `no_op` (6 %).** Our policy uses `no_op` as the default - about 44 % of decisions - because requiring marginal lift over no_op limits the policy to where Q̂ has confident opinions.

5. **Agents see signals we don't.** Data dictionary confirms: "Some logged actions may violate the constraints." The unobserved-confounder problem is the largest residual uncertainty.

6. **Reward distribution is heavy-tailed.** Mean 90.63, std 172, max 2,581 USD. Trees handle this without log-transform.

7. **Decision sequences per account are short (mean 5, range 3-7).** Lifetime frequency caps are within reach for some accounts but not most.

---

## 7. The model: Q̂

### 7a. What it is

A function `Q̂(x, a) → predicted USD net recovery`. The design matrix has **49 columns per row**, made up of:

- **14 account features** (the context `x`)
  - 6 numeric: `balance_usd`, `tenure_months`, `prior_delinquencies_12m`, `tz_offset_hours`, `dpd_at_decision`, `decision_idx`
  - 4 segment one-hot: thin_file / near_prime / prime / subprime
  - 3 channel one-hot: sms / email / phone
  - 1 boolean: `no_contact_flag`
- **5 action one-hot columns** (the action `a`) - exactly one of `no_op` / `auto_reminder` / `human_call` / `payment_plan` / `settle_50pct` is 1 per row
- **30 explicit interaction terms** between the action one-hot and account features:
  - 5 columns of `action × balance_z` (one per action)
  - 5 columns of `action × dpd_z`
  - 20 columns of `action × segment` (5 actions × 4 segments)

Total: 14 + 5 + 30 = **49 input columns**. Output: a single floating-point dollar value.

Calling `Q̂` for one account requires five forward passes - one per action - with the action one-hot and the 30 interaction columns updated each time. The account features stay constant across the five calls.

```python
HistGradientBoostingRegressor(
    max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
    min_samples_leaf=200, l2_regularization=1.0,
)
```

Why HistGBM: handles nonlinearity and interactions natively, scale-invariant, robust to outlier rewards (no log transform), fast (~2 s per fold), in standard sklearn (no extra deps).

### 7b. Cross-fitted K-fold training

We do *not* train one model on all the data and use it everywhere. Instead, 5-fold `GroupKFold` on `account_id`:

```
for fold f in 1..5:
    train Q̂_f on the OTHER 4 folds
    use Q̂_f to score the held-out fold's rows (out-of-fold, OOF)
```

Every row ends up with a prediction from a model that didn't see it during training. This eliminates Q̂-into-itself memorisation in the DR bias-correction term. Grouping by `account_id` (not by row) prevents within-account leakage - the same account appears in 3-7 decisions; if some are in the training fold and others held out, the model would memorise account-specific patterns.

**Why this matters in concrete numbers.** In an initial trial on this problem, training `Q̂` *without* cross-fitting produced a vanilla-DR-vs-cross-fit-DR gap of **120 USD per decision** - a phantom lift that vanished entirely once cross-fitting was added. Building cross-fitting in from day one of the shipped iteration structurally prevents that failure mode. The "bias budget" monitor in §11c (vanilla DR minus cross-fit DR) keeps that gap visible if a future Q̂ regresses.

### 7c. IPS-weighted training

Per-fold sample weights:

```python
sample_weight = 1.0 / clip(logged_action_propensity, 0.01, 1.0)
```

Rows the agent took with low confidence (propensity 0.05) get weight 20×; high-confidence rows (propensity 0.7) get weight 1.4×. Forces the model to attend to borderline cases, approximating the counterfactual `E[r | x, a]` rather than the biased `E[r | x, a, agent-chose-a]`.

### 7d. Hyperparameter journey (5 Q̂ versions trained)

| Version | Change | DR-SNIPS gap on QHatPolicy |
|---|---|---|
| baseline | pooled HistGBM, no IPS, no interactions | +31.94 USD |
| v1 | + IPS-weighted training | +27.13 USD |
| v2 | + action × {balance, DPD, segment} interactions | +19.93 USD |
| v3 | + heavy regularisation | +23.61 USD |
| **v4 (shipped)** | IPS + interactions + heavy regularisation | **+19.00 USD** |

Retraining alone closed 41 % of the gap. The remainder was closed by switching from argmax to the threshold rule (§9c).

### 7e. What we got wrong with Q̂

- First baseline was over-parameterised → inflated DR-SNIPS gap.
- Assumed trees would find action × feature interactions implicitly; they didn't. Explicit construction was the single biggest improvement.
- Tried `PessimisticQHatPolicy` on top of biased Q̂ before realising the right fix was to retrain Q̂, not patch the policy. Deleted the pessimistic policy.
- Pessimistic policy's first version had a leakage bug (mixed memorised fold predictions into the "uncertainty" signal). Caught before shipping.
- Almost wrote `score = Q̂(x, a) − cost(a)`, which would double-count cost since `Q̂` predicts net. Caught from an earlier trial's notes (`refer.md`) that flagged this exact trap.

### 7f. How Q̂ is shared

One trained instance lives at `OPEEvaluator.reward_model`. Every policy holds a reference to it - no duplicate training. Training rows use OOF predictions (so DR's DM term and the policy's scoring rule agree on what Q̂ said). Holdout / new rows use the bagged mean of all K fold models.

---

## 8. The evaluator

Five estimators reported on every `evaluate(policy)`. Primary is auto-selected:

```
ESS_frac ≥ 0.20  →  DR
ESS_frac < 0.20  →  SWITCH-DR  (variance-bounded)
```

On this dataset every realistic candidate is below 10 % ESS, so SWITCH-DR is effectively always primary.

### 8a. The five estimators

```
V_DM(π_e)     = (1/n) Σᵢ Σₐ π_e(a|xᵢ) · Q̂(xᵢ, a)
V_IPS(π_e)    = (1/n) Σᵢ [π_e(aᵢ|xᵢ) / π_b(aᵢ|xᵢ)] · rᵢ
V_SNIPS(π_e)  = Σᵢ wᵢ · rᵢ  /  Σᵢ wᵢ      where wᵢ = π_e(aᵢ|xᵢ) / π_b(aᵢ|xᵢ)
V_DR(π_e)     = (1/n) Σᵢ [ Σₐ π_e(a|xᵢ) · Q̂(xᵢ, a)  +  wᵢ · (rᵢ − Q̂(xᵢ, aᵢ)) ]
V_SWITCH(π_e) = (1/n) Σᵢ [ DM_part(i)  +  𝟙[wᵢ ≤ τ] · wᵢ · (rᵢ − Q̂(xᵢ, aᵢ)) ]
```

| Estimator | Property |
|---|---|
| **IPS** | Unbiased, astronomical variance under heavy weights. Sanity reference. |
| **SNIPS** | Variance-reduced IPS (slightly biased). Model-free - agreement with DR is the "no extrapolation bias" signal. |
| **DM** | Pure Q̂ output. Inherits Q̂'s bias 1:1. |
| **DR** | Doubly robust: unbiased if propensities OR Q̂ is correct. Workhorse. |
| **SWITCH-DR** | DR with τ-truncated IPS correction. Bounded variance under heavy weights. τ = 10. |

ESS = (Σwᵢ)² / Σwᵢ². Weight clip = 100. Bootstrap CI clustered by `account_id` (each account has 3-7 decisions, not independent). 1000 bootstrap reps, percentile method.

### 8b. Sanity check (the brief's required one)

Evaluating `LoggedPolicy` against itself:
- IPS / SNIPS recover empirical logged mean (90.63 USD) exactly within 1e-6. (Test: `test_logged_policy_ips_recovers_empirical_mean_exactly`.)
- DR's 95 % CI contains 90.63. (Test: `test_logged_policy_dr_ci_contains_empirical_mean`.)

### 8c. Diagnostics on every evaluation

`eval/diagnostics.py` attaches three dicts to every `OPEResult`: weight diagnostics (ESS, max, percentiles, clipped fraction), coverage diagnostics (π_e mass vs π_b empirical), reward model diagnostics (per-action OOF RMSE / residual mean). User-callable diagnostics include clip / τ sensitivity sweeps, ESS-threshold synthetic study, per-segment policy value, action-distribution-by-segment, Q̂-prediction-spread-per-action. `scripts/run_diagnostics.py` writes 22 PNGs + a summary.md.

### 8d. What's right and wrong with the eval

**Right:** five-estimator triangulation, cross-fit Q̂, cluster bootstrap, ESS-driven auto-switch, synthetic validation, sanity check passes, diagnostic harness built before policy iteration.

**Wrong:** bootstrap CI captures sampling variance only (not Q̂ misspecification or distribution shift - see §8e for the full caveat list). Trust in-log propensities without refitting. Synthetic harness uses an unbiased-with-noise Q̂ - doesn't test model misspecification. Largest residual: unobserved confounders that DR's IPS correction can't reach.

### 8e. Confidence intervals - mechanics and correctness

**Mechanics.** Cluster bootstrap by `account_id`, 1000 repetitions, percentile [2.5, 97.5].

```
for b in 1..n_boot:
    G = sample(unique_account_ids, with_replacement, size=n_accounts)
    rows = concat([rows where account_id == g  for g in G])
    estimates[b] = mean(per_row_contributions[rows])    # IPS, DM, DR, SWITCH-DR
                  or  sum(w·r)[rows] / sum(w)[rows]     # SNIPS (ratio of sums)
ci = percentile(estimates, [2.5, 97.5])
```

Code in `eval/bootstrap.py` - `cluster_bootstrap_mean` for the four additive estimators, `cluster_bootstrap_ratio` for SNIPS. Each ~25 lines, numpy-only, deterministic seed.

**Why cluster, not row.** Each account contributes 3-7 correlated decisions sharing unobserved account characteristics. Row-level bootstrap treats them as i.i.d., understating variance. The unit of independence is the account; we resample accounts (with replacement) and keep every decision within each sampled account.

**Choices defended.**
- `n_boot = 1000` - converges the percentile estimates to ±0.5 % of their true positions; more yields no meaningful tightening.
- **Percentile method** (no normality assumption). DR's IPS-correction term is asymmetric under heavy weights; ±1.96σ would mis-state lower-tail confidence.
- **Deterministic seed** (`seed = 42`). Same data → identical CI; required for the test suite to assert exact values.
- Bootstrap acts on **per-row contributions**, not raw rewards. Weights, reward-model corrections, action-mix mixing are all folded into each row's contribution before sampling.

**What the CI is correct about.** The variance from resampling a finite set of accounts from the same population. Correctly accounts for within-account correlation (clustering); correctly reflects heavy-tailed weights (SWITCH-DR's CI is tighter than DR's because τ-truncation cuts the variance contribution from extreme-weight rows); correctly reflects low ESS (`AlwaysAction(human_call)` has effective n ≈ 1,800 and a wider CI than `LoggedPolicy` at effective n = 49,966). Empirically validated by the sanity check - DR's CI on `LoggedPolicy` against itself contains the empirical logged mean of 90.63 USD.

**What the CI is NOT correct about.** Bootstrap captures *sampling variance*, not bias. Any bias that persists across resamples is invisible to the CI:

| Bias source | Why CI doesn't see it | Diagnostic / response |
|---|---|---|
| Q̂ misspecification on counterfactual (x, a) cells | The bias is identical in every bootstrap sample | DR − SNIPS gap (shipped: −2.60 USD ✓) |
| Propensity miscalibration | Wrong weights are wrong in every resample | §3b #7 · §12 F5 production response |
| Unobserved confounders | Violates §3a #1 - outside the math | Shadow A/B (§11a) - only real test |
| Distribution shift log → production | Bootstrap resamples the log, not the future | Drift monitors (§11c) |
| Clip-induced bias | Same clip in every resample | Clip sensitivity sweep |

**Practical reading.** Every CI in this document has an implicit prefix: *"Under the assumption that Q̂ is correctly specified, propensities are correctly calibrated, and there are no unobserved confounders, the 95 % CI on the policy value is [a, b]."* If you don't believe those assumptions, the CI is a **lower bound** on the true uncertainty.

**Empirical evidence for the under-coverage.** An initial trial of this problem ran a synthetic-harness experiment where the true policy value was known and Q̂ was learned from logged data using a similar recipe to ours. Across 20 seeded trials, the **bootstrap CI covered the true value in 0 of 20 cases** - direct evidence that CIs under-cover when Q̂ is learned (as opposed to oracle). The DR point estimate's MAE in that experiment was 4 % of the true value, much smaller than the CI's claimed precision but far larger than the CI's lower-tail width. Two implications for our shipped numbers:

1. The reported 95 % CI on the shipped policy (`[111.59, 119.34]`) should be read as approximate, not nominal.
2. The triangulation safeguard and the sanity check (below) are the actual instruments for catching mis-coverage in production.

The CI is necessary but not sufficient. Two additional safeguards detect violations the CI is blind to:

1. **Estimator triangulation.** DR ≈ SNIPS ≈ DM ≈ SWITCH-DR within their CIs → likely no extrapolation bias. The shipped policy passes (DR = 110.77, SNIPS = 113.37, SWITCH-DR = 115.41, DM = 115.38 - all four within $5).
2. **Sanity check.** `LoggedPolicy` against itself must produce a DR CI containing the empirical logged mean. Failure means either the bootstrap is broken, the data has a defect, or propensities are miscalibrated.

---

## 9. The policy

### 9a. Starting point: argmax(Q̂)

The naive policy. Score each feasible action with `Q̂(x, a)`, take argmax. **Critical:** score with `Q̂(x, a)` directly, NOT `Q̂(x, a) − cost(a)` - `Q̂` predicts net recovery, which is already gross minus cost. Subtracting cost twice double-counts and biases the policy toward cheap actions.

Initial QHatPolicy results with the retrained Q̂:
- Lift +24.11 USD, but DR-SNIPS gap +15.72 USD (still extrapolating)
- thin_file lift −0.56 USD (CI overlaps zero - null result)

The residual gap and null thin_file prompted us to test alternatives.

### 9b. Candidates compared

Five candidates built on the same retrained `Q̂`:

- **`QHatPolicy`** - argmax over `Q̂(x, a)`, constraint-masked. The naive baseline.
- **`HybridQHatPolicy`** - `QHatPolicy` on near_prime / prime / subprime; defer to the logged policy on `thin_file` (where the naive policy showed a null result).
- **`EpsilonGreedyQHatPolicy(ε = 0.10)`** - argmax 90 % of the time, uniformly random over feasible actions 10 %. Adds exploration to close unobserved-confounder gaps over time.
- **`BehaviorAnchoredQHatPolicy(margin > 20)`** - default to the logged action; override to argmax only when `Q̂` shows ≥ 20 USD margin over the logged action.
- **`ThresholdQHatPolicy(15, 5, 10, 10)`** - default to `no_op`; pick an active action only when `Q̂` projects ≥ threshold USD lift over `no_op`.

OPE comparison sweep (all values USD per decision):

| Candidate | Lift | DR | SNIPS | **DR−SNIPS** | thin_file |
|---|---|---|---|---|---|
| QHatPolicy (naive) | +24.11 | 105.66 | 89.94 | +15.72 | −0.56 (null) |
| Hybrid (defer thin_file) | +24.08 | 109.50 | 100.64 | +8.86 | −0.72 (deferred) |
| ε-greedy (ε=0.10) | +25.12 | 125.60 | 103.18 | +22.42 | +7.33 |
| BehaviorAnchored | +26.02 | 99.46 | 79.70 | +19.76 | **−12.01** (regression!) |
| **ThresholdQHatPolicy** | **+24.78** | **110.77** | **113.37** | **−2.60** | **+7.36** |

### 9c. Why ThresholdQHatPolicy won

```
if feasible(human_call)    and Q̂(call)  − Q̂(no_op) > 15:  call
elif feasible(auto_reminder) and Q̂(auto)  − Q̂(no_op) >  5:  auto_reminder
elif feasible(payment_plan)  and Q̂(plan)  − Q̂(no_op) > 10:  payment_plan
elif feasible(settle_50pct)  and Q̂(settle)− Q̂(no_op) > 10:  settle_50pct
else:                                                         no_op
```

Three reasons it wins:

1. **DR ≈ SNIPS within 2.60 USD.** Every other candidate has a double-digit gap. The only candidate where the lift isn't carried by Q̂ extrapolation.
2. **Statistically defensible thin_file lift.** +7.36 USD with CI excluding zero. QHat-naive and Hybrid are both null on thin_file; BehaviorAnchored regresses by −12.01.
3. **Hand-readable.** Risk/legal can read the rule without reading the model. *"Call if the model thinks calling will earn at least 15 USD more than doing nothing."*

The mechanism: requiring `Q̂(a) − Q̂(no_op) > threshold` keeps the policy in the "data manifold" where the historical log and Q̂ can be triangulated. On rows where Q̂ is uncertain, the threshold isn't met → default to `no_op` → an action we have plenty of data on. The OPE estimator catches up.

### 9d. Why BehaviorAnchored failed (cautionary)

"Be conservative, default to the logged action, override only when Q̂ is confident." thin_file lift was **−12.01 USD**. On thin_file specifically Q̂ has poor signal, so its "confident" predictions are misplaced confidence. Using model uncertainty as the override gate fails when uncertainty doesn't correlate with correctness.

**Independently corroborated.** An earlier trial on this problem documented a related action-collapse failure: a regularised pooled Q̂ argmax-policy concentrated **74 %** of decisions on a single action across all segments, with the thin_file segment regressing by −4.60 USD per decision under the resulting policy. That data point reinforced our decision to (a) require *marginal lift over no_op* rather than absolute prediction (threshold rule), and (b) treat any segment with a recommendation concentration over 80 % as a warning signal for the action-distribution monitor (§11c). Our shipped policy's thin_file concentration is 80 % no_op (intentional - Q̂ has no signal there); the other three segments show diverse mixes (subprime is the heaviest call user at 45 %, well below the 80 % collapse threshold).

### 9e. Reason codes (per decision)

```
threshold_rule=picked=human_call | score=189.02 | lift_over_no_op=51.85 |
constraints[dpd=12<30 -> settle_50pct blocked]
```

Each decision logs the picked action, the model score, the lift over no_op, and any binding constraints. Designed for audit reconstruction without re-running the model.

### 9f. Holdout submission

`submissions/holdout_decisions.csv`:

```
no_op            871   (43.55 %)
human_call       729   (36.45 %)
auto_reminder    400   (20.00 %)
```

All 2,000 holdout rows have `dpd < 30` so settle is blocked. `payment_plan` is feasible but rarely beats the 10-USD threshold.

### 9g. Constraint enforcement (the single shared layer)

All five constraints from the action menu enforced in `policy/constraints.py`. Every policy delegates to `feasible_action_mask(df, ...)` - no policy implements its own constraint logic.

**Always-on row-local rules:**
- `no_contact_flag = True` → blocks auto_reminder + human_call
- `dpd_at_decision < 30` → blocks settle_50pct

**Optional rules (applied when input supplied):**
- **FDCPA window.** `decision_hour_local` ∉ [8, 21) → blocks human_call. Production supplies this; OPE on the log omits it.
- **Frequency caps.** `history_log` supplied → looks up cumulative prior actions per account. Caps: auto ≤ 3, call ≤ 2, plan ≤ 1, settle ≤ 1 (lifetime, as conservative approximation of the menu's rolling windows since our log has no decision timestamps).

**Implementation.**

`build_prior_action_counts_cache(history_log)` runs once at `QHatPolicy.__post_init__`. It produces a per-account list of `(decision_idx, cumulative_count_snapshot)` entries. Snapshots are *before* each decision (`shift(1)`-equivalent) - verified by `test_prior_action_counts_excludes_current_row`. A synthetic "future" entry handles new decisions beyond the historical log. Lookup is O(1) per row.

Every candidate policy calls `self._qhat._feasibility_mask(df)`. Adding a new candidate automatically inherits every constraint.

**Impact on the shipped policy.** Adding strict constraints moved the headline by 4 cents (115.41 vs 115.36 with loose constraints). DR-SNIPS gap stayed near zero. Holdout submission is character-identical (no holdout row has prior history, so caps don't bind). The visible effect: `settle_50pct` use dropped from ~5 % per segment to ~1-3 % per segment because most accounts in the log had already received one settle offer (lifetime cap = 1).

**Extending.** To add a new constraint, modify `feasible_action_mask`, update `binding_constraints` for the reason-code string, add a test. Every policy in the codebase automatically respects it.

---

## 10. The two genuinely tricky tests

107 tests, but two are non-routine. The other 105 are boundary checks.

### 10a. Off-by-one in prior-action counts

`test_prior_action_counts_excludes_current_row` in `tests/test_policy.py`.

**What it tests.** When the constraint layer enforces a frequency cap (e.g., human_call ≤ 2 per account), it needs the answer to *"how many times has this account already taken this action - strictly before the current decision?"* Our cache stores a snapshot per `(account_id, decision_idx)` row. The snapshot at `decision_idx = k` must include actions at `0, 1, ..., k − 1` and **not** the action at `k` itself.

**The test setup.** Account `A1` has three logged calls, one at each of decisions 0, 1, 2:

```python
history = pd.DataFrame({"account_id": ["A1"]*3,
                        "decision_idx": [0, 1, 2],
                        "logged_action": ["human_call"]*3})

counts = compute_prior_action_counts(history, "logged_action")

assert counts.loc[("A1", 0)]["human_call"] == 0   # before the 1st call, 0 prior
assert counts.loc[("A1", 1)]["human_call"] == 1   # before the 2nd call, 1 prior
assert counts.loc[("A1", 2)]["human_call"] == 2   # before the 3rd call, 2 prior
```

The critical assertion is the last one: at row `(A1, 2)` the count is **2**, not 3. The third call's own action is excluded from the snapshot the third call sees.

**Why this matters.** The naïve implementation is `cumsum`, which returns the cumulative sum *including* the current row → counts of 1, 2, 3 instead of 0, 1, 2. The cap of 2 would then fire at decision 1 instead of decision 2 - every account would be allowed exactly one fewer call than the menu permits. The policy would silently over-block, and the failure would look indistinguishable from "the policy is just being cautious" until someone audits frequency-cap event rates against the menu.

The fix is a one-line subtraction (`cum_inclusive − is_current_action`). The test runs in 30 ms. The asymmetry between catching this here vs. catching it in production customer-service tickets is roughly six orders of magnitude.

### 10b. Multi-decision-per-account lookup bug (test bug, not policy bug)

`test_decide_never_picks_infeasible_action`. The original test grabbed features by `account_id` alone:

```python
feat = interesting.loc[interesting["account_id"] == row["account_id"]].iloc[0]
```

The same account has multiple decisions with different DPDs. Account A000115 has decision 0 (dpd=14) and decision 4 (dpd=32). When the policy correctly recommended `settle_50pct` on decision 4 (dpd=32 - allowed), the test grabbed decision 0's features (dpd=14) and screamed about a constraint violation. The fix joins by `(account_id, decision_idx)`.

Lesson generalises: the unique key in this dataset is `(account_id, decision_idx)`, not `account_id`. Any code (test or production) that uses `account_id` alone produces almost-right results that fail in hard-to-predict cases.

Pre-deployment smoke check:

```bash
.venv/bin/python -m pytest tests/test_policy.py::test_prior_action_counts_excludes_current_row \
                           tests/test_policy.py::test_decide_never_picks_infeasible_action \
                           tests/test_evaluator.py::test_logged_policy_dr_ci_contains_empirical_mean
```

---

## 11. Production deployment plan

The +24.78 USD OPE lift is a prior. The posterior lives in production. The deployment plan below is what closes the feedback loop safely - decisions → log → 30-day outcomes mature → drift monitors + offline OPE catch deviations from the prior → monthly retrain folds new data into the next champion → decisions.

### 11a. Pre-deployment (week 0)

Before any traffic hits the policy, the following must be in place:

1. **Decision logging pipeline.** Write-once, append-only log capturing `(account_id, decision_idx, decision_timestamp, features_at_decision, feasible_action_set, action_chosen, propensity, reason_codes, model_version)`. Retention: 7 years.
2. **Feature store online + offline parity.** The online store serves the same features the offline training uses; backfill scripts produce point-in-time-correct snapshots.
3. **Eligibility / orchestration service.** Independent layer that re-validates constraints at request time (FDCPA window from `decision_hour_local`; frequency caps from cross-row history). Second line of defence behind the policy's own constraint mask.
4. **Threshold sweep.** Grid-search the `(15, 5, 10, 10)` USD threshold tuple against DR-SNIPS gap closure on the existing log. Lock in the winning tuple before shadow starts.
5. **Behavior-policy sanity check.** Fit a multinomial classifier `π̂_b(a|x)` from features and compare to the in-log propensities. If they diverge systematically, treat the logged propensities as suspect and switch to the model-estimated propensities for OPE going forward.

### 11b. Stage 1 - Shadow mode (30 days serving + 30 days outcome maturation)

Policy runs alongside agents on 100 % of traffic; agents make the real decisions, we log what the policy would have done. After 30 days of decisions, wait another 30 days for the most recent outcomes to mature.

**What we measure.**

- Action-mix KL divergence between policy and agents (daily, per segment).
- Realised 30-day net recovery on the **agreement cohort** (policy and agent picked the same action) vs the **disagreement cohort** (they differed), paired by segment + DPD bucket.
- ESS on each day's data; per-action Q̂ calibration (OOF residual mean); segment-level lift trends.

**Why the disagreement cohort is the crucial number.** If the OPE-predicted +25 USD lift is real, accounts where policy and agent disagreed should show outsized improvement vs the agreement cohort. If unobserved-confounder bias was driving the OPE estimate, the disagreement cohort will under-perform - the agents knew things the model didn't.

**Decision gate.** Activate Stage 2 only if the lift CI on the disagreement cohort excludes zero, after the maturity window.

### 11c. Stage 2 - Bounded live A/B (10 % → 50 % → 100 %)

| Ring | Traffic | Run-time | Gate to expand |
|---|---|---|---|
| Pilot | 10 % | 30 days serving + 30 days maturation | Realised lift CI excludes zero; per-segment lift CI excludes zero; action-mix KL < 0.3 vs shadow; ESS > 5 % |
| Mid | 50 % | 30 days + 30 | Same gates, plus no monitor (§11e) firing in the rolling 14-day window |
| Full | 100 % | continuous | Sustained - full operating mode |

Total time from shadow start to full activation: roughly **150 days** including the 30-day outcome-maturation lag at each stage. Faster ramps are possible if shadow shows a clear lift and no per-segment regression, but cutting maturation windows risks declaring victory on incomplete data.

### 11d. Power calculation for the A/B

Pilot stage needs enough decisions in the disagreement cohort to detect a meaningful lift. Rough sizing:

- Reward std ≈ 172 USD (from the log)
- We want to detect a 10 USD lift with 80 % power at α = 0.05 → required n ≈ `2 · (1.96 + 0.84)² · σ²/Δ² ≈ 1,650` paired observations.
- Pilot is 10 % of traffic. If ClarityPay processes ~50,000 decisions/year, 10 % = ~5,000 decisions over 30 days. Of those, maybe ~40-50 % land in the disagreement cohort (based on the action-mix difference we project) → ~2,000-2,500 paired observations. Adequate for a 10 USD lift; marginal for a 5 USD lift.
- If decision volume is lower, extend the pilot or pre-stratify by segment to use a paired design.

**Detection of smaller lifts.** If shadow indicates a sub-10 USD lift, run pilot longer (60 days) before expanding. The cost of waiting is small compared to the cost of expanding on noise.

### 11e. Monitors (continuous, post-activation)

| Monitor | Threshold | Severity | Response |
|---|---|---|---|
| Daily action-mix KL vs baseline | > 0.3 for 3d | P2 | Investigate; halt at 0.5 |
| 7-day DR vs baseline | drop > 10 USD | P2 | Halt, retrain |
| Daily ESS_frac | < 2 % | P3 | Review; halt < 1 % |
| Per-segment 14-day lift | any goes negative | P2 | Pin segment to logged fallback |
| FDCPA window violation | > 0 | P1 | Halt immediately |
| No-contact list contamination | > 0 | P1 | Halt immediately |
| Frequency cap violation | > 0 | P1 | Halt - implies code bug |
| Q̂ OOF residual mean | abs > 10 USD for 7d | P3 | Retrain |
| Bias budget (vanilla DR − cross-fit DR) | > 20 USD | P3 | Retrain with more regularisation |
| Policy p99 latency | > 100 ms | P3 | Scale horizontally |

### 11f. Live training cycle

**Scheduled retrain:** monthly, on a rolling 12-month window. The pipeline:

1. Snapshot the warehouse view of `account_decisions` joined with `action_outcomes_30d` (only decisions whose 30-day outcomes have matured).
2. Build the feature matrix using the offline feature-store materialisations (point-in-time-correct).
3. Refit `Q̂` with the same `HistGradientBoostingRegressor` config: 5-fold `GroupKFold` on `account_id`, IPS-weighted, with action × feature interactions.
4. Run the full diagnostic harness offline (clip / τ / ESS / per-segment lift / bias budget). Block promotion if any diagnostic regresses.
5. Promote the candidate to **Shadow Champion** - it gets a copy of every live request, logs would-have-decided. After ≥ 30 days of shadow data confirming the candidate matches or beats the current Champion, promote to **Champion** and the previous Champion is retired.

**Drift-triggered retrain:** any monitor (§11e) firing for 3 consecutive days kicks off an out-of-cycle retrain. The current Champion keeps serving during the retrain; promotion goes through the same gate.

**Model registry:** every retrain produces a new versioned artifact with training-data window, full diagnostics output, lineage (commit hash + training data hash), and promotion status. Models are immutable - every change is a new version.

### 11g. Rollback procedures

- **Soft rollback** (per-segment): pin a single segment to `LoggedPolicy` fallback via the Hybrid-policy mechanism (§9). Used when a per-segment monitor fires but the policy is fine elsewhere.
- **Hard rollback** (global): flip the policy service's `model_version` config to a designated `logged_replay_v0` policy that replays the historical agents' stochastic action distribution. One config flag; rollout is seconds. Used for P1 monitor fires (FDCPA, no-contact, frequency-cap violations).
- **Investigation rollback**: any P1/P2 fire automatically pages on-call within 15 minutes. The on-call's first move is decide hard vs. soft rollback based on the monitor's severity; investigation happens after the rollback, not before.

### 11h. Items to build during deployment (priority-ranked, ~1 week)

1. **Threshold sweep** (~half day) - fix the (15, 5, 10, 10) tuple before shadow.
2. **Behavior-policy sanity check** (~half day) - fit `π̂_b(a|x)`, validate against in-log propensities.
3. **Domain interviews to identify missing features** (~1-2 days) - highest leverage for closing residual confounder bias.
4. **Online `POST /decide` API** (~half day) - wrap shipped policy in the stretch-goal FastAPI service.
5. **Decision-log infrastructure** (~1 day) - append-only with the schema in §11a.
6. **Monitor dashboards** (~half day) - Grafana over the warehouse, refresh every 5 min.
7. **Rollback procedure rehearsal** (~half day) - actually execute a hard rollback in staging; measure time-to-revert.
8. **Fairness audit** (~half day) - per-segment treatment distribution baseline before activation.

---

## 12. What breaks (and how to fix)

Only the failure modes that matter - the ones that would either cause real harm or are uniquely hard to recover from. The full list of "things that can go wrong" is much longer; the four below are the ones to actually plan for.

| # | Failure | Symptom | Fix |
|---|---|---|---|
| F1 | **Feature distribution shift after a macro event** | Population KL on key features > 0.3; ESS drops; reward drift fires | Halt expansion; pin affected segments to logged fallback; emergency retrain on the post-shift window through the standard promotion gate. |
| F2 | **Propensity miscalibration** | Logged-policy sanity check fails - the empirical logged mean falls outside DR's CI | Fit a behavior-policy classifier; compare to in-log propensities. If they diverge systematically, switch to the model-estimated propensities for all downstream OPE. |
| F3 | **Unobserved confounders** (the worst case) | Shadow lift on the disagreement cohort is much smaller than OPE predicted - possibly zero or negative | Domain interviews; add the missing features; retrain; repeat shadow. There is no purely-from-data fix; if shadow keeps coming back negative, accept that the OPE estimate was biased upward by an amount we couldn't measure and re-set stakeholder expectations. |
| F4 | **Action collapse on a new segment** | Per-segment action-mix KL fires; per-segment lift trend goes negative | Pin the affected segment to logged-policy fallback via the Hybrid mechanism (§9); retrain with features capturing the new segment's behavior. |

---

## 13. File index

```
Top-level deliverables
├── REPORT.md                            this document - full writeup
├── ARCHITECTURE.md                      5-plane production system architecture
│                                        (data · decision · ML · governance · operational
│                                        planes) + Mermaid diagram + 7 named failure modes
│                                        + scaling considerations
├── AI_USAGE.md                          reflection on AI collaboration - tools used,
│                                        7 specific mistakes recorded with how each was
│                                        caught, 3 representative prompts pasted, owned
│                                        vs. delegated decisions
├── INSTRUCTIONS.md                      the original brief (provided)
├── refer.md                             notes from an earlier trial of this problem
│                                        (provided) - bias-budget findings, action-collapse
│                                        patterns, the cost-double-counting trap
├── README.md                            the original repo README (provided)
├── requirements.txt                     sklearn-only, no LightGBM / XGBoost dependency
│
├── data/
│   ├── accounts.parquet                 49,966 logged decisions across 10,000 accounts
│   ├── action_menu.json                 the 5 actions, costs, and constraint definitions
│   └── data_dictionary.md               schema documentation
│
├── eval/                                OPE evaluator + diagnostics + reward model
│   ├── holdout_accounts.parquet         2,000 unlabeled holdout rows (provided)
│   ├── estimators.py                    IPS · SNIPS · DM · DR · SWITCH-DR formulas
│   ├── reward_model.py                  CrossFitRewardModel (Q̂) - 5-fold GroupKFold
│   │                                    HistGBR, IPS-weighted, interaction features
│   ├── evaluator.py                     OPEEvaluator + auto-switch primary
│   │                                    (DR at ESS ≥ 20 %, SWITCH-DR otherwise)
│   ├── diagnostics.py                   weight + coverage + reward-model diagnostics
│   │                                    + clip_sensitivity_sweep + tau_sensitivity_sweep
│   │                                    + ess_threshold_study + simulate_mse_comparison
│   ├── simulation.py                    synthetic-truth OPE problem generator
│   ├── bootstrap.py                     cluster_bootstrap_mean + cluster_bootstrap_ratio
│   │                                    (the CI machinery; clustered by account_id)
│   ├── policies.py                      LoggedPolicy + AlwaysAction baselines +
│   │                                    UniformRandomPolicy (used in tests + comparison)
│   ├── features.py                      design-matrix builder (14 context + 5 action
│   │                                    one-hot + 30 explicit interactions = 49 cols)
│   ├── plots.py                         every diagnostic visualisation (matplotlib)
│   ├── README.md                        eval-module-specific README
│   └── __init__.py                      public API surface: OPEEvaluator, ACTIONS,
│                                        LoggedPolicy, Policy, OPEResult
│
├── policy/                              5 candidate policies + shared constraint layer
│   ├── constraints.py                   feasible_action_mask (the single source of truth
│   │                                    for ALL constraint enforcement - no_contact,
│   │                                    DPD-30, FDCPA window, frequency caps) +
│   │                                    build_prior_action_counts_cache (O(1) lookup
│   │                                    for cap enforcement)
│   ├── qhat_policy.py                   naive Q̂-argmax (the baseline) - delegates
│   │                                    feasibility through _feasibility_mask
│   ├── candidates.py                    HybridQHatPolicy · EpsilonGreedyQHatPolicy ·
│   │                                    BehaviorAnchoredQHatPolicy · ThresholdQHatPolicy
│   │                                    (the SHIPPED candidate)
│   ├── diagnostics.py                   per-segment policy value · action distribution
│   │                                    by segment · Q̂ prediction-spread collapse
│   │                                    detector
│   └── __init__.py                      exports QHatPolicy + 4 candidates +
│                                        feasible_action_mask + ACTION_COSTS
│
├── tests/                               107 tests (all passing)
│   ├── test_data_validation.py          schema, propensity range, net=gross-cost,
│   │                                    holdout schema (7 tests)
│   ├── test_estimators.py               pure math: IPS/SNIPS/DM/DR/SWITCH-DR identities
│   │                                    + ESS + weight clipping (13 tests)
│   ├── test_evaluator.py                end-to-end on real data: logged-policy sanity,
│   │                                    ESS-based auto-switch, clip sensitivity sweep
│   │                                    (10 tests)
│   ├── test_diagnostics.py              weight/coverage/reward-model diagnostic dicts,
│   │                                    rare-action coverage warning (9 tests)
│   ├── test_simulation.py               synthetic-truth MSE: SWITCH-DR < DR under
│   │                                    heavy tails, DR < IPS with decent r̂ (3 tests)
│   ├── test_policy.py                   QHatPolicy interface + ALL strict constraint
│   │                                    enforcement (no_contact, DPD-30, FDCPA window,
│   │                                    each frequency cap, off-by-one) (26 tests)
│   ├── test_candidates.py               4 candidate policies parametrised over
│   │                                    constraint-compliance tests (45 tests)
│   ├── conftest.py                      sys.path setup so `import eval`, `import policy`
│   │                                    works from tests/
│   └── __init__.py                      empty
│
├── submissions/
│   ├── holdout_decisions.csv            2,000 decisions: account_id, decision_idx, action,
│   │                                    propensity, reason_codes - generated by
│   │                                    score_holdout.py
│   └── README.md                        submission-folder README (provided)
│
├── mock-decision-log/                   stretch-goal FastAPI stub for the online API
│   ├── main.py                          POST /decide endpoint (provided)
│   └── README.md                        provided
│
├── diagnostics_output/                  22 PNG plots + summary.md
│   ├── summary.md                       narrative + every plot indexed
│   ├── 01_estimate_comparison.png       forest plot - all policies × all estimators
│   ├── 02_clip_sensitivity_*.png        DR / SWITCH-DR / SNIPS across clip thresholds
│   │                                    (one for LoggedPolicy, one for shipped policy)
│   ├── 03_tau_sensitivity_*.png         SWITCH-DR across τ (same two policies)
│   ├── 04_ess_threshold_study.png       synthetic-truth ESS crossover study
│   ├── 05_weight_distribution_*.png     per-policy importance-weight histogram +
│   │                                    ECDF (5 policies)
│   ├── 06_reward_model_calibration.png  OOF predicted vs actual + per-action residual
│   │                                    boxplots
│   ├── 07_coverage_*.png                π_e mass vs π_b empirical frequency
│   │                                    (5 policies)
│   ├── 08_mse_comparison.png            bias / variance / MSE across estimators
│   │                                    in heavy-tailed vs healthy synthetic regimes
│   ├── A1_action_distribution_qhat.png  shipped policy's action mix per segment
│   ├── A1_action_distribution_logged.png  logged-policy reference
│   ├── A2_policy_value_by_segment.png   per-segment lift with CIs for shipped policy
│   └── A3_qhat_prediction_spread.png    Q̂ std per action - collapse detector
│
└── scripts/                             5 reproducibility entry-points
    ├── run_diagnostics.py               regenerates all OPE diagnostic PNGs +
    │                                    summary.md (eval-level)
    ├── run_policy_diagnostics.py        regenerates per-segment + action-mix +
    │                                    collapse plots (policy-level)
    ├── compare_policies.py              5-candidate comparison sweep on the same Q̂
    ├── retrain_qhat_experiment.py       Q̂ training-config sweep (5 versions, DR-SNIPS
    │                                    gap reduction journey from baseline to shipped)
    └── score_holdout.py                 generates submissions/holdout_decisions.csv
                                         using ThresholdQHatPolicy on the trained Q̂
```

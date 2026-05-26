# Off-Policy Evaluation (`eval/`)

> Ground truth for the OPE module - what it does, which estimator is the
> primary, how it's tested, and where the assumptions are buried.

## Public API

```python
from eval import OPEEvaluator, LoggedPolicy, ACTIONS

logged_df = pd.read_parquet("data/accounts.parquet")
ev = OPEEvaluator.fit(logged_df)        # cross-fits the reward model once
result = ev.evaluate(my_policy)         # OPEResult
print(result.primary)                   # the headline EstimateCI
print(result.summary())                 # all 5 estimators + diagnostics
```

Any object that implements `action_probs(df) -> np.ndarray of shape (n, 5)`
is a valid `Policy`. See `policies.py` for `LoggedPolicy`, `AlwaysAction`,
`UniformRandomPolicy`.

## Which estimator is "the eval"?

**DR (Doubly Robust) by default, SWITCH-DR when ESS is unhealthy.**

The picker:

| ESS fraction | Primary | Why |
|---|---|---|
| ≥ 20% | **DR** | Unbiased if either propensity or reward model is correct; variance is tolerable |
| < 20% | **SWITCH-DR** (τ = 10) | DR's variance dominates its bias correction; SWITCH-DR caps it |

The 20% threshold is configurable on `OPEResult.ess_auto_switch_threshold`.
`result.primary_estimator` and `result.primary_reason()` expose the choice.

## All five estimators (always computed)

| Estimator | Formula (per row) | Property |
|---|---|---|
| **IPS** | `w_i * r_i` | Unbiased, high variance |
| **SNIPS** | `Σ w_i r_i / Σ w_i` | Slightly biased, lower variance than IPS |
| **DM** | `Σ_a π_e(a\|x_i) r̂(x_i, a)` | Biased if reward model wrong, low variance |
| **DR** | `DM + w_i (r_i − r̂(x_i, a_i))` | Doubly robust |
| **SWITCH-DR** | `DM + 1[w_i ≤ τ] · w_i (r_i − r̂(x_i, a_i))` | Bias-variance trade |

Importance weight: `w_i = π_e(a_i\|x_i) / π_b(a_i\|x_i)`, clipped at 100 by
default (`weight_clip` parameter).

## Why these specific choices

### Cross-fitted reward model
The reward model `r̂(x, a)` is a `HistGradientBoostingRegressor` trained with
**5-fold GroupKFold on `account_id`**. Each row's `r̂` prediction comes from
a model that didn't see that account. Without cross-fitting, DR's bias
correction `w_i (r_i − r̂(x_i, a_i))` is biased toward zero because the
model has memorised `r_i` (Chernozhukov et al. 2018, "Double/debiased ML").

### Cluster bootstrap CIs
We resample at the `account_id` level - not at the row level - because the
3-7 decisions per account share unobserved characteristics. Row-level
resampling would understate variance and produce CIs that are too tight.
`n_boot=1000`, percentile method, default 95%.

### Weight clipping at 100
Min logged propensity is 0.0001 → raw IPS weights can hit 10,000×. Clipping
at 100 caps the variance contribution from any single row at a survivable
level. The `weight_clip_sensitivity(policy, clips=...)` helper lets you
sweep this number for the REPORT.

### Heavy-tailed weights → SWITCH-DR primary
On a synthetic problem where the true OPE value is known
(`eval/simulation.py`), under heavy-tailed weights (ESS ~ 3.6%):

| Estimator | bias | variance | MSE |
|---|---|---|---|
| IPS | -0.70 | 0.13 | 0.62 |
| SNIPS | +0.12 | 0.16 | 0.17 |
| DM | -0.00 | 0.02 | 0.02 |
| DR | +0.01 | 0.04 | **0.042** |
| **SWITCH-DR** | -0.00 | 0.02 | **0.019** (2.2× lower) |

DR's variance dominates; SWITCH-DR matches DM by dropping the noisy IPS
correction on extreme-weight rows. In the healthy regime (ESS ~ 73%) DR
and SWITCH-DR are within 5% of each other, so we keep DR as primary.

## Diagnostics on every `evaluate()` call

- `result.weight_diagnostics`: ESS / fraction, p50/p95/p99 weights,
  fraction clipped, fraction above 10× mean weight, fraction above
  `switch_tau`.
- `result.coverage_diagnostics`: expected action mass under π_e, logged
  action frequency, mass on actions that are rare in the log
  (overlap warning if > 5%).
- `result.reward_model_diagnostics`: per-action RMSE, MAE, residual mean
  (out-of-fold). The residual-mean check is critical - if it's far from
  0 for any action, DR's bias correction is built on a faulty foundation.

## Sanity check (the one INSTRUCTIONS.md asks for)

`ev.evaluate(LoggedPolicy(logged_df))` should recover the empirical logged
mean ($90.63). Checked in `tests/test_evaluator_sanity.py`:
- IPS / SNIPS recover it **exactly** (per-row weight = 1 when π_e = π_b on
  the logged action - trivially correct).
- DR's CI **contains** $90.63 (the residual is the reward model error).

## Known limitations

1. **Behavior policy is only observed on the chosen action.** We don't know
   `π_b(a|x)` for unchosen `a`. Full overlap diagnostics (e.g. "for each
   row, what is `π_b(argmax_a π_e(a|x)|x)`?") aren't computable without
   fitting a propensity model. We report indirect overlap via the importance
   weight distribution and per-action coverage in the log.
2. **Logged actions sometimes violate constraints.** Per
   `data_dictionary.md`: "Some logged actions may violate the constraints
   in `action_menu.json`". OPE doesn't filter these - it's evaluating
   "what would have happened under π_e", which is independent of whether
   π_b followed the rules. Constraint enforcement is a policy concern,
   not an evaluation concern.
3. **Stationarity assumption.** The reward function `r(x, a)` is assumed
   stable over the 12-month log window. If recovery dynamics shift (e.g.
   macro), the reward model and therefore DM/DR are biased. The
   production system needs drift monitoring to catch this - see
   ARCHITECTURE.md when written.
4. **Percentile bootstrap.** Good enough; BCa or bootstrap-t would handle
   skewed IPS distributions more cleanly but isn't necessary given DR is
   the headline estimator.

## File layout

Single responsibility per module - estimator math, training, diagnostics,
and orchestration are separated:

```
eval/
  __init__.py        public API: OPEEvaluator, OPEResult, Policy, LoggedPolicy, ACTIONS
  estimators.py      pure math: IPS, SNIPS, DM, DR, SWITCH-DR, importance_weights, EstimateCI
  reward_model.py    CrossFitRewardModel (5-fold GroupKFold HistGBR, training only)
  features.py        feature preprocessing (numeric + one-hot action/segment/channel)
  policies.py        Policy protocol + LoggedPolicy/AlwaysAction/UniformRandom baselines
  bootstrap.py       cluster_bootstrap_mean, cluster_bootstrap_ratio
  diagnostics.py     ALL diagnostics: ESS, weight + coverage + reward-model stats,
                     clip_sensitivity_sweep, simulate_mse_comparison
  simulation.py      SyntheticOPEProblem (the generator tool used by diagnostics)
  evaluator.py       OPEEvaluator + OPEResult - orchestration only, no math
  holdout_accounts.parquet
```

The split: **`estimators.py`** has the equations, **`diagnostics.py`** has
everything that describes how trustworthy an estimate is, **`evaluator.py`**
just wires them together. Reading any one file shouldn't require jumping
to two others.

## Tests

```bash
.venv/bin/python -m pytest tests/ -v
```

42 tests across 5 files - same structure as the source:

```
tests/
  test_data_validation.py    schema, propensity range, net = gross − cost
  test_estimators.py         pure math: IPS/SNIPS/DM/DR/SWITCH-DR identities, ESS, weight clipping
  test_evaluator.py          end-to-end on real data: logged-policy sanity, auto-switch, clip sweep
  test_diagnostics.py        weight/coverage/reward-model diagnostic dicts
  test_simulation.py         synthetic-truth MSE proofs (SWITCH-DR < DR under heavy tails)
```

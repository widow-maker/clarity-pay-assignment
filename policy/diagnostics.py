"""Policy-level diagnostics — separate from `eval.diagnostics` (which is OPE-level).

Three questions these answer:

  1. Does the policy *collapse* to a single action — overall, or per-segment?
     (action_distribution_by_segment)
  2. Does the headline lift hold *uniformly* across segments, or hide a
     subgroup regression?
     (policy_value_by_segment)
  3. Is Q̂ actually differentiating actions, or producing near-constant
     predictions per action? Refer.md's v2 absolute-error tuning fail.
     (qhat_prediction_spread_per_action)

These complement `eval.diagnostics` rather than replacing it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from eval.bootstrap import cluster_bootstrap_mean
from eval.estimators import (
    ACTIONS,
    dm_per_row,
    dr_per_row,
    importance_weights,
    switch_dr_per_row,
)

if TYPE_CHECKING:
    from eval.evaluator import OPEEvaluator
    from eval.policies import Policy
    from eval.reward_model import CrossFitRewardModel


SEGMENTS = ["thin_file", "near_prime", "prime", "subprime"]


# -----------------------------------------------------------------------------
# 1. Action distribution by segment
# -----------------------------------------------------------------------------


def action_distribution_by_segment(
    policy: "Policy",
    df: pd.DataFrame,
    use_deterministic: bool = True,
) -> pd.DataFrame:
    """Returns a DataFrame[segment x action] of action frequencies.

    For `use_deterministic=True` we take argmax. For False we use the policy's
    softmax probs and report the *expected* mass per action per segment.
    """
    if use_deterministic and hasattr(policy, "decide"):
        decisions = policy.decide(df, deterministic=True)
        joined = df[["account_id", "decision_idx", "segment"]].merge(
            decisions[["account_id", "decision_idx", "action"]],
            on=["account_id", "decision_idx"],
        )
        counts = (
            joined.groupby(["segment", "action"]).size().unstack(fill_value=0)
        )
    else:
        probs = policy.action_probs(df)
        rows = []
        for seg in df["segment"].unique():
            mask = (df["segment"] == seg).to_numpy()
            seg_probs = probs[mask].mean(axis=0)
            rows.append({"segment": seg, **dict(zip(ACTIONS, seg_probs))})
        counts = pd.DataFrame(rows).set_index("segment")
    counts = counts.reindex(SEGMENTS).reindex(columns=ACTIONS, fill_value=0)
    counts["total"] = counts.sum(axis=1)
    pct = counts[ACTIONS].div(counts["total"], axis=0) * 100
    pct.columns = [f"{a}_pct" for a in ACTIONS]
    return pd.concat([counts, pct], axis=1).reset_index()


# -----------------------------------------------------------------------------
# 2. Policy value by segment — per-cohort OPE
# -----------------------------------------------------------------------------


def policy_value_by_segment(
    evaluator: "OPEEvaluator",
    policy: "Policy",
    n_boot: int = 300,
) -> pd.DataFrame:
    """Per-segment DR / SWITCH-DR / DM estimates + cluster bootstrap CIs.

    Uses the same machinery as `OPEEvaluator.evaluate` but stratifies the
    per-row contributions by segment before averaging.
    """
    df = evaluator.logged_df
    n = len(df)
    rewards = df["net_recovery_30d_usd"].to_numpy(dtype=np.float64)
    pi_b_logged = df["logged_action_propensity"].to_numpy(dtype=np.float64)
    logged_action_idx = np.array([ACTIONS.index(a) for a in df["logged_action"]])
    pi_e = policy.action_probs(df)

    weights_raw = importance_weights(
        pi_e, logged_action_idx, pi_b_logged, clip=None
    )
    clip = evaluator.weight_clip
    weights = np.minimum(weights_raw, clip) if clip is not None else weights_raw

    r_hat_all = evaluator.reward_model.oof_predictions_all_actions
    dm_rows = dm_per_row(pi_e, r_hat_all)
    dr_rows = dr_per_row(weights, rewards, logged_action_idx, pi_e, r_hat_all)
    switch_rows = switch_dr_per_row(
        weights, rewards, logged_action_idx, pi_e, r_hat_all, evaluator.switch_tau
    )

    out = []
    for seg in SEGMENTS:
        mask = (df["segment"] == seg).to_numpy()
        if mask.sum() == 0:
            continue
        seg_groups = df["account_id"].to_numpy()[mask]
        ess_frac = (
            (weights[mask].sum() ** 2) / (weights[mask] ** 2).sum() / mask.sum()
        )

        dm_m, dm_lo, dm_hi = cluster_bootstrap_mean(
            dm_rows[mask], seg_groups, n_boot, evaluator.alpha, evaluator.seed
        )
        dr_m, dr_lo, dr_hi = cluster_bootstrap_mean(
            dr_rows[mask], seg_groups, n_boot, evaluator.alpha, evaluator.seed
        )
        sw_m, sw_lo, sw_hi = cluster_bootstrap_mean(
            switch_rows[mask], seg_groups, n_boot, evaluator.alpha, evaluator.seed
        )
        logged_mean_seg = float(rewards[mask].mean())

        # Primary picks the same rule as OPEEvaluator: SWITCH-DR if ESS < 0.20
        primary_name = "switch_dr" if ess_frac < 0.20 else "dr"
        primary_m, primary_lo, primary_hi = (
            (sw_m, sw_lo, sw_hi) if primary_name == "switch_dr" else (dr_m, dr_lo, dr_hi)
        )

        out.append(
            {
                "segment": seg,
                "n_rows": int(mask.sum()),
                "n_accounts": int(pd.unique(seg_groups).size),
                "ess_frac": ess_frac,
                "logged_mean": logged_mean_seg,
                "dm": dm_m,
                "dr": dr_m,
                "dr_lo": dr_lo,
                "dr_hi": dr_hi,
                "switch_dr": sw_m,
                "switch_dr_lo": sw_lo,
                "switch_dr_hi": sw_hi,
                "primary": primary_name,
                "primary_estimate": primary_m,
                "primary_lo": primary_lo,
                "primary_hi": primary_hi,
                "lift_vs_logged": primary_m - logged_mean_seg,
            }
        )
    return pd.DataFrame(out)


# -----------------------------------------------------------------------------
# 3. Q̂ prediction spread per action — collapse detector
# -----------------------------------------------------------------------------


def qhat_prediction_spread_per_action(
    reward_model: "CrossFitRewardModel",
    df: pd.DataFrame,
    collapse_threshold: float = 5.0,
) -> pd.DataFrame:
    """For each action, summary stats of Q̂(x, a) across the dataset.

    If any action has std < `collapse_threshold`, Q̂ has effectively learned
    a constant for it — the policy will never (or always) pick that action
    regardless of features. This is the refer.md absolute-error trap.
    """
    n = len(df)
    # Use OOF predictions if df matches the training set; else bagged.
    train_n = (
        len(reward_model.oof_predictions_all_actions)
        if reward_model.oof_predictions_all_actions is not None
        else 0
    )
    if n == train_n:
        preds = reward_model.oof_predictions_all_actions
    else:
        preds = reward_model.predict_all_actions(df)

    rows = []
    for a_idx, action in enumerate(ACTIONS):
        col = preds[:, a_idx]
        collapse = col.std() < collapse_threshold
        rows.append(
            {
                "action": action,
                "mean": float(col.mean()),
                "std": float(col.std()),
                "p05": float(np.percentile(col, 5)),
                "p50": float(np.percentile(col, 50)),
                "p95": float(np.percentile(col, 95)),
                "collapse_flag": bool(collapse),
            }
        )
    return pd.DataFrame(rows)

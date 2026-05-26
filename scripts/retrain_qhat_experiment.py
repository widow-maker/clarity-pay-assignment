"""Q̂ retraining experiment.

Compares variants of CrossFitRewardModel on the headline metrics that matter
for OPE quality:

    DR-SNIPS gap  — proxy for extrapolation bias (smaller = better)
    SWITCH-DR     — variance-bounded primary (less sensitive)
    DM            — pure model-based estimate
    OOF RMSE      — reward model fit quality
    Per-action residuals — calibration check

Variants tried, in priority order (refer.md v1→v2→v3 progression):

  baseline     — current production: pooled HistGBM, no interactions, no IPS weighting
  v1_ips       — + IPS-weighted training
  v2_inter     — + action × feature interactions
  v3_reg       — + heavier regularization (max_leaf=15, min_samples=200, l2=1.0)
  v4_combined  — IPS + interactions + regularization
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval import OPEEvaluator
from eval.diagnostics import reward_model_diagnostics
from policy import QHatPolicy


VARIANTS = [
    dict(name="baseline",     ips_weighted_reward_model=False, with_interactions=False,
         max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.0, max_iter=200),
    dict(name="v1_ips",       ips_weighted_reward_model=True,  with_interactions=False,
         max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.0, max_iter=200),
    dict(name="v2_inter",     ips_weighted_reward_model=True,  with_interactions=True,
         max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.0, max_iter=200),
    dict(name="v3_reg",       ips_weighted_reward_model=True,  with_interactions=False,
         max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0, max_iter=150),
    dict(name="v4_combined",  ips_weighted_reward_model=True,  with_interactions=True,
         max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0, max_iter=150),
]


def main() -> None:
    t0 = time.time()
    logged_df = pd.read_parquet(REPO / "data" / "accounts.parquet")
    print(f"[{time.time()-t0:5.1f}s] loaded data: {len(logged_df)} rows")
    logged_mean = float(logged_df["net_recovery_30d_usd"].mean())
    print(f"logged sample mean: ${logged_mean:.2f}")
    print()

    results = []
    for v in VARIANTS:
        cfg_name = v.pop("name")
        t_v = time.time()
        ev = OPEEvaluator.fit(logged_df, n_boot=300, **v)
        v["name"] = cfg_name
        fit_time = time.time() - t_v

        # Evaluate QHatPolicy
        qhat = QHatPolicy(reward_model=ev.reward_model, training_df=logged_df)
        res = ev.evaluate(qhat)

        # Reward-model fit quality
        rm_diag = reward_model_diagnostics(ev.reward_model, logged_df)
        overall_rmse = rm_diag["overall"]["rmse"]
        overall_resid_mean = rm_diag["overall"]["residual_mean"]

        # Per-action residual mean spread (max |residual_mean| across actions)
        from eval.estimators import ACTIONS
        per_action_resid_mean_abs = max(abs(rm_diag[a]["residual_mean"]) for a in ACTIONS)

        # Action distribution under QHatPolicy
        decisions = qhat.decide(logged_df.head(5000))
        mix = decisions["action"].value_counts(normalize=True)
        top_action = mix.index[0]
        top_pct = float(mix.iloc[0] * 100)

        dr = res.estimates["dr"]
        sw = res.estimates["switch_dr"]
        sn = res.estimates["snips"]
        dm = res.estimates["dm"]

        gap_dr_snips = dr.mean - sn.mean
        gap_dr_dm = dr.mean - dm.mean

        results.append({
            "variant": cfg_name,
            "dr": dr.mean,
            "dr_lo": dr.ci_low,
            "dr_hi": dr.ci_high,
            "switch_dr": sw.mean,
            "snips": sn.mean,
            "dm": dm.mean,
            "gap_dr_snips": gap_dr_snips,
            "rmse_oof": overall_rmse,
            "resid_mean_overall": overall_resid_mean,
            "max_per_action_resid_mean": per_action_resid_mean_abs,
            "ess_frac": res.weight_diagnostics["ess_frac"],
            "top_action_pct": top_pct,
            "top_action": top_action,
            "fit_seconds": fit_time,
        })
        print(f"[{time.time()-t0:5.1f}s] {cfg_name:12s} done ({fit_time:.1f}s)")
        v.pop("name")

    print()
    print("="*120)
    df = pd.DataFrame(results)
    cols = ["variant", "dr", "dr_lo", "dr_hi", "switch_dr", "snips", "dm",
            "gap_dr_snips", "rmse_oof", "resid_mean_overall",
            "max_per_action_resid_mean", "ess_frac", "top_action", "top_action_pct"]
    print(df[cols].to_string(index=False))
    print()
    print("RANKING by SNIPS-DR gap (smaller = more honest):")
    for _, row in df.sort_values("gap_dr_snips", key=lambda s: s.abs()).iterrows():
        print(f"  {row['variant']:12s}  gap=${row['gap_dr_snips']:+7.2f}   "
              f"DR=${row['dr']:.2f}  SNIPS=${row['snips']:.2f}  "
              f"OOF_RMSE=${row['rmse_oof']:.1f}")


if __name__ == "__main__":
    main()

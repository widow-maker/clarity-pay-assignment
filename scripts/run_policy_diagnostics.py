"""Run policy-level diagnostics on the shipped policy (ThresholdQHatPolicy).

Three checks:
    A1. Action distribution per segment vs logged policy
    A2. Per-segment OPE value (lift breakdown)
    A3. Per-action Q̂ prediction spread (collapse detector)

Outputs PNGs + appends to diagnostics_output/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval import OPEEvaluator
from eval.plots import (
    plot_action_distribution_by_segment,
    plot_policy_value_by_segment,
    plot_qhat_prediction_spread,
)
from policy import ThresholdQHatPolicy
from policy.diagnostics import (
    SEGMENTS,
    action_distribution_by_segment,
    policy_value_by_segment,
    qhat_prediction_spread_per_action,
)


OUT = REPO / "diagnostics_output"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    t0 = time.time()

    logged_df = pd.read_parquet(REPO / "data" / "accounts.parquet")
    print(f"[{time.time()-t0:5.1f}s] loaded data")
    ev = OPEEvaluator.fit(logged_df, n_boot=300)
    print(f"[{time.time()-t0:5.1f}s] fitted reward model + OPE evaluator")

    policy = ThresholdQHatPolicy(
        reward_model=ev.reward_model,
        training_df=logged_df,
        call_lift_threshold=15.0,
        auto_lift_threshold=5.0,
        plan_lift_threshold=10.0,
        settle_lift_threshold=10.0,
    )

    print(f"[{time.time()-t0:5.1f}s] A1 — action distribution by segment")
    dist_qhat = action_distribution_by_segment(policy, logged_df, use_deterministic=True)
    print(dist_qhat.to_string(index=False))
    plot_action_distribution_by_segment(
        dist_qhat, policy_name="ThresholdQHatPolicy (shipped)",
        out_path=OUT / "A1_action_distribution_qhat.png",
    )

    # Logged policy distribution for comparison
    logged_dist = (
        logged_df.groupby(["segment", "logged_action"]).size()
        .unstack(fill_value=0)
        .reindex(SEGMENTS).reindex(columns=dist_qhat.filter(like="_pct").columns.str.replace("_pct", ""), fill_value=0)
    )
    logged_dist["total"] = logged_dist.sum(axis=1)
    for a in logged_dist.columns:
        if a == "total":
            continue
        logged_dist[f"{a}_pct"] = logged_dist[a] / logged_dist["total"] * 100
    logged_dist = logged_dist.reset_index()
    plot_action_distribution_by_segment(
        logged_dist, policy_name="LoggedPolicy",
        out_path=OUT / "A1_action_distribution_logged.png",
    )

    print(f"[{time.time()-t0:5.1f}s] A2 — policy value by segment")
    seg_value = policy_value_by_segment(ev, policy, n_boot=300)
    print(seg_value[["segment", "n_rows", "ess_frac", "logged_mean", "primary", "primary_estimate", "primary_lo", "primary_hi", "lift_vs_logged"]].to_string(index=False))
    plot_policy_value_by_segment(
        seg_value, out_path=OUT / "A2_policy_value_by_segment.png",
        policy_name="ThresholdQHatPolicy (shipped)",
    )

    print(f"[{time.time()-t0:5.1f}s] A3 — Q̂ prediction spread per action")
    spread = qhat_prediction_spread_per_action(ev.reward_model, logged_df)
    print(spread.to_string(index=False))
    plot_qhat_prediction_spread(spread, out_path=OUT / "A3_qhat_prediction_spread.png")

    print(f"[{time.time()-t0:5.1f}s] done")


if __name__ == "__main__":
    main()

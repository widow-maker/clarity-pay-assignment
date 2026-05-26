"""Evaluate all candidate policies on the same retrained Q̂.

Reports for each policy:
    - DR / SWITCH-DR / SNIPS / DM with bootstrap CIs
    - DR-SNIPS gap (bias signal, smaller is better)
    - SWITCH-DR vs logged mean (the headline lift)
    - Per-segment lift breakdown
    - Action distribution on the log
    - ESS / max weight diagnostics

So you can pick the candidate to ship based on the trade you actually want.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval import LoggedPolicy, OPEEvaluator
from eval.policies import AlwaysAction
from policy import (
    BehaviorAnchoredQHatPolicy,
    EpsilonGreedyQHatPolicy,
    HybridQHatPolicy,
    QHatPolicy,
    ThresholdQHatPolicy,
)
from policy.diagnostics import policy_value_by_segment


def main() -> None:
    t0 = time.time()
    logged_df = pd.read_parquet(REPO / "data" / "accounts.parquet")
    print(f"[{time.time()-t0:5.1f}s] loaded data; logged mean = ${logged_df['net_recovery_30d_usd'].mean():.2f}")

    ev = OPEEvaluator.fit(logged_df, n_boot=300)
    print(f"[{time.time()-t0:5.1f}s] fitted Q̂ + OPEEvaluator")

    candidates = {
        "QHatPolicy_naive": QHatPolicy(
            reward_model=ev.reward_model, training_df=logged_df
        ),
        "Hybrid_defer_thin_file": HybridQHatPolicy(
            reward_model=ev.reward_model, training_df=logged_df,
            defer_segments=("thin_file",),
        ),
        "EpsilonGreedy_eps=0.10": EpsilonGreedyQHatPolicy(
            reward_model=ev.reward_model, training_df=logged_df, epsilon=0.10
        ),
        "BehaviorAnchored_margin=20": BehaviorAnchoredQHatPolicy(
            reward_model=ev.reward_model, training_df=logged_df,
            override_margin_usd=20.0,
        ),
        "ThresholdRule_15_5_10_10": ThresholdQHatPolicy(
            reward_model=ev.reward_model, training_df=logged_df,
            call_lift_threshold=15.0, auto_lift_threshold=5.0,
            plan_lift_threshold=10.0, settle_lift_threshold=10.0,
        ),
        # Baselines for context
        "LoggedPolicy_reference": LoggedPolicy(logged_df),
        "AlwaysAction(no_op)": AlwaysAction("no_op"),
        "AlwaysAction(auto_reminder)": AlwaysAction("auto_reminder"),
        "AlwaysAction(human_call)": AlwaysAction("human_call"),
    }

    rows = []
    for name, policy in candidates.items():
        t_p = time.time()
        res = ev.evaluate(policy)
        dr = res.estimates["dr"]
        sw = res.estimates["switch_dr"]
        sn = res.estimates["snips"]
        dm = res.estimates["dm"]
        gap = dr.mean - sn.mean

        # Holdout-style action mix on a sample of logged rows
        if hasattr(policy, "decide"):
            decisions = policy.decide(logged_df.head(5000))
            top_mix = decisions["action"].value_counts(normalize=True).head(3).to_dict()
            mix_str = "  ".join(f"{a}={p*100:.0f}%" for a, p in top_mix.items())
        else:
            mix_str = "—"

        rows.append({
            "candidate": name,
            "primary": res.primary_estimator,
            "primary_est": res.primary.mean,
            "primary_lo": res.primary.ci_low,
            "primary_hi": res.primary.ci_high,
            "DR": dr.mean,
            "DR_lo": dr.ci_low,
            "DR_hi": dr.ci_high,
            "SWITCH_DR": sw.mean,
            "SNIPS": sn.mean,
            "DM": dm.mean,
            "DR_SNIPS_gap": gap,
            "ESS_frac": res.weight_diagnostics["ess_frac"],
            "max_weight": res.weight_diagnostics["max_weight"],
            "mix_top3": mix_str,
        })
        print(f"[{time.time()-t0:5.1f}s] {name:35s}  primary={res.primary_estimator}  ess={res.weight_diagnostics['ess_frac']*100:.1f}%  ({time.time()-t_p:.1f}s)")

    df = pd.DataFrame(rows)
    logged_mean = float(logged_df["net_recovery_30d_usd"].mean())
    df["lift_vs_logged"] = df["primary_est"] - logged_mean

    print()
    print("="*150)
    print("HEADLINE — primary estimator (auto-selected) and lift vs logged sample mean")
    print("="*150)
    pretty = df[["candidate", "primary", "primary_est", "primary_lo", "primary_hi",
                 "lift_vs_logged", "DR", "SNIPS", "DR_SNIPS_gap", "ESS_frac"]].copy()
    pretty["primary_est"] = pretty["primary_est"].map(lambda v: f"${v:.2f}")
    pretty["primary_lo"] = pretty["primary_lo"].map(lambda v: f"${v:.2f}")
    pretty["primary_hi"] = pretty["primary_hi"].map(lambda v: f"${v:.2f}")
    pretty["lift_vs_logged"] = pretty["lift_vs_logged"].map(lambda v: f"{v:+.2f}")
    pretty["DR"] = pretty["DR"].map(lambda v: f"${v:.2f}")
    pretty["SNIPS"] = pretty["SNIPS"].map(lambda v: f"${v:.2f}")
    pretty["DR_SNIPS_gap"] = pretty["DR_SNIPS_gap"].map(lambda v: f"{v:+.2f}")
    pretty["ESS_frac"] = pretty["ESS_frac"].map(lambda v: f"{v*100:.1f}%")
    print(pretty.to_string(index=False))

    print()
    print("="*150)
    print("Action mix per candidate (top 3 actions)")
    print("="*150)
    for r in rows:
        print(f"  {r['candidate']:35s}  {r['mix_top3']}")

    print()
    print("="*150)
    print("Per-segment lift for Q̂-driven candidates (primary estimator)")
    print("="*150)
    for name in ("QHatPolicy_naive", "Hybrid_defer_thin_file",
                "EpsilonGreedy_eps=0.10", "BehaviorAnchored_margin=20",
                "ThresholdRule_15_5_10_10"):
        seg = policy_value_by_segment(ev, candidates[name], n_boot=200)
        print(f"\n--- {name} ---")
        print(seg[["segment", "n_rows", "ess_frac", "logged_mean",
                   "primary_estimate", "primary_lo", "primary_hi",
                   "lift_vs_logged"]].to_string(index=False))


if __name__ == "__main__":
    main()

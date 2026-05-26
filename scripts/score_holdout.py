"""Score the holdout with QHatPolicy and write submissions/holdout_decisions.csv.

Usage:
    .venv/bin/python scripts/score_holdout.py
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
from policy import ThresholdQHatPolicy


def main() -> None:
    t0 = time.time()

    logged_df = pd.read_parquet(REPO / "data" / "accounts.parquet")
    holdout_df = pd.read_parquet(REPO / "eval" / "holdout_accounts.parquet")
    print(f"[{time.time()-t0:5.1f}s] loaded {len(logged_df)} logged + {len(holdout_df)} holdout rows")

    ev = OPEEvaluator.fit(logged_df, n_boot=200)
    print(f"[{time.time()-t0:5.1f}s] fitted reward model")

    # Production candidate: threshold-rule policy on top of the retrained Q̂.
    # Picked because it's the only candidate where DR ≈ SNIPS (no
    # extrapolation-bias artifact), shows statistically defensible thin_file
    # lift, and is auditable as a hand-readable decision rule.
    policy = ThresholdQHatPolicy(
        reward_model=ev.reward_model,
        training_df=logged_df,
        call_lift_threshold=15.0,
        auto_lift_threshold=5.0,
        plan_lift_threshold=10.0,
        settle_lift_threshold=10.0,
    )
    decisions = policy.decide(holdout_df, deterministic=True)
    print(f"[{time.time()-t0:5.1f}s] scored {len(decisions)} holdout decisions")

    out = REPO / "submissions" / "holdout_decisions.csv"
    decisions.to_csv(out, index=False)
    print(f"[{time.time()-t0:5.1f}s] wrote {out}")

    print()
    print("=== Action distribution on holdout ===")
    print(decisions["action"].value_counts())
    print()
    print("=== Sample reason codes ===")
    print(decisions[["action", "propensity", "reason_codes"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()

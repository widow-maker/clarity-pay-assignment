"""Top-level OPE evaluator — orchestration only.

The actual math is in `estimators.py`; all diagnostics are in
`diagnostics.py`. This file wires them together.

Usage:
    ev = OPEEvaluator.fit(logged_df)         # fits the reward model once
    result = ev.evaluate(my_policy)          # returns OPEResult
    print(result.summary())
    print(result.primary)                    # the auto-selected estimator
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from eval.bootstrap import cluster_bootstrap_mean, cluster_bootstrap_ratio
from eval.diagnostics import (
    coverage_diagnostics,
    reward_model_diagnostics,
    weight_diagnostics,
)
from eval.estimators import (
    ACTIONS,
    EstimateCI,
    dm_per_row,
    dr_per_row,
    importance_weights,
    ips_per_row,
    switch_dr_per_row,
)
from eval.policies import Policy
from eval.reward_model import CrossFitRewardModel


ESS_AUTO_SWITCH_THRESHOLD = 0.20  # ESS fraction below which we prefer SWITCH-DR


@dataclass
class OPEResult:
    estimates: dict[str, EstimateCI]
    weight_diagnostics: dict
    coverage_diagnostics: dict
    reward_model_diagnostics: dict
    ess_auto_switch_threshold: float = ESS_AUTO_SWITCH_THRESHOLD

    @property
    def primary_estimator(self) -> str:
        """DR when weights are well-behaved, SWITCH-DR otherwise.

        Rationale: DR is unbiased if either propensity model or reward model
        is correct, but its variance blows up under heavy-tailed importance
        weights. SWITCH-DR trades a small DM-leaning bias for bounded
        variance. We pick based on ESS — the empirical signal that the
        weight distribution is healthy or not.
        """
        ess_frac = self.weight_diagnostics.get("ess_frac", 1.0)
        return "dr" if ess_frac >= self.ess_auto_switch_threshold else "switch_dr"

    @property
    def primary(self) -> EstimateCI:
        return self.estimates[self.primary_estimator]

    def primary_reason(self) -> str:
        ess_frac = self.weight_diagnostics.get("ess_frac", 1.0)
        if self.primary_estimator == "dr":
            return (
                f"DR (ess_frac={ess_frac*100:.1f}% >= "
                f"{self.ess_auto_switch_threshold*100:.0f}% — weight distribution healthy)"
            )
        return (
            f"SWITCH-DR (ess_frac={ess_frac*100:.1f}% < "
            f"{self.ess_auto_switch_threshold*100:.0f}% — heavy-tailed weights; "
            "DR variance unreliable)"
        )

    def summary(self) -> str:
        lines = ["=== OPE result ==="]
        for k in ("dr", "switch_dr", "snips", "ips", "dm"):
            if k in self.estimates:
                marker = "  <- PRIMARY" if k == self.primary_estimator else ""
                lines.append(f"{self.estimates[k]}{marker}")
        lines.append("")
        lines.append(f"primary: {self.primary_reason()}")
        wd = self.weight_diagnostics
        lines.append(
            f"weights: ess_frac={wd['ess_frac']*100:.1f}%  "
            f"max={wd['max_weight']:.1f}  p95={wd['p95_weight']:.2f}  "
            f"clipped_frac={wd['clipped_frac']*100:.2f}%  "
            f"clip={wd['weight_clip']}"
        )
        cov = self.coverage_diagnostics
        lines.append(f"expected action mass under pi_e (top 3): {cov['top_actions_pi_e']}")
        if cov.get("rare_logged_action_mass", 0) > 0.05:
            lines.append(
                f"WARNING: pi_e places {cov['rare_logged_action_mass']*100:.1f}% of mass on "
                "actions that appear rarely in the log — overlap may be weak."
            )
        return "\n".join(lines)


@dataclass
class OPEEvaluator:
    logged_df: pd.DataFrame
    reward_model: CrossFitRewardModel
    weight_clip: Optional[float] = 100.0
    switch_tau: float = 10.0
    n_boot: int = 1000
    alpha: float = 0.05
    seed: int = 42

    @classmethod
    def fit(
        cls,
        logged_df: pd.DataFrame,
        weight_clip: Optional[float] = 100.0,
        switch_tau: float = 10.0,
        n_boot: int = 1000,
        alpha: float = 0.05,
        seed: int = 42,
        n_splits: int = 5,
        # The reward-model defaults below were chosen empirically to minimise
        # the DR-SNIPS extrapolation gap on the ClarityPay log (see
        # scripts/retrain_qhat_experiment.py for the comparison). The
        # combination of IPS-weighted training, explicit action × feature
        # interactions, and heavier regularisation cut the gap by ~41% vs
        # plain pooled HistGBR. Override any of these for ablation studies.
        ips_weighted_reward_model: bool = True,
        with_interactions: bool = True,
        max_iter: int = 150,
        max_leaf_nodes: int = 15,
        min_samples_leaf: int = 200,
        l2_regularization: float = 1.0,
        learning_rate: float = 0.05,
    ) -> "OPEEvaluator":
        rm = CrossFitRewardModel(
            n_splits=n_splits,
            random_state=seed,
            ips_weighted=ips_weighted_reward_model,
            with_interactions=with_interactions,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            learning_rate=learning_rate,
        ).fit(logged_df)
        return cls(
            logged_df=logged_df.reset_index(drop=True),
            reward_model=rm,
            weight_clip=weight_clip,
            switch_tau=switch_tau,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed,
        )

    def logged_mean(self) -> float:
        return float(self.logged_df["net_recovery_30d_usd"].mean())

    def evaluate(self, policy: Policy) -> OPEResult:
        return self._evaluate_with_clip(policy, self.weight_clip)

    def _evaluate_with_clip(self, policy: Policy, clip: Optional[float]) -> OPEResult:
        df = self.logged_df
        n = len(df)
        groups = df["account_id"].to_numpy()
        rewards = df["net_recovery_30d_usd"].to_numpy(dtype=np.float64)
        pi_b_logged = df["logged_action_propensity"].to_numpy(dtype=np.float64)
        logged_action_idx = np.array([ACTIONS.index(a) for a in df["logged_action"]])

        pi_e_probs_all = policy.action_probs(df)
        if pi_e_probs_all.shape != (n, len(ACTIONS)):
            raise ValueError(
                f"policy.action_probs returned shape {pi_e_probs_all.shape}, "
                f"expected {(n, len(ACTIONS))}"
            )
        if not np.allclose(pi_e_probs_all.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("Policy action probabilities must sum to 1 per row.")
        if (pi_e_probs_all < -1e-9).any():
            raise ValueError("Policy action probabilities must be non-negative.")

        weights_raw = importance_weights(
            pi_e_probs_all, logged_action_idx, pi_b_logged, clip=None
        )
        weights = np.minimum(weights_raw, clip) if clip is not None else weights_raw

        r_hat_all = self.reward_model.oof_predictions_all_actions

        ips_rows = ips_per_row(weights, rewards)
        dm_rows = dm_per_row(pi_e_probs_all, r_hat_all)
        dr_rows = dr_per_row(weights, rewards, logged_action_idx, pi_e_probs_all, r_hat_all)
        switch_rows = switch_dr_per_row(
            weights, rewards, logged_action_idx, pi_e_probs_all, r_hat_all, self.switch_tau
        )

        ips_mean, ips_lo, ips_hi = cluster_bootstrap_mean(
            ips_rows, groups, self.n_boot, self.alpha, self.seed
        )
        dm_mean, dm_lo, dm_hi = cluster_bootstrap_mean(
            dm_rows, groups, self.n_boot, self.alpha, self.seed
        )
        dr_mean, dr_lo, dr_hi = cluster_bootstrap_mean(
            dr_rows, groups, self.n_boot, self.alpha, self.seed
        )
        switch_mean, switch_lo, switch_hi = cluster_bootstrap_mean(
            switch_rows, groups, self.n_boot, self.alpha, self.seed
        )
        snips_mean, snips_lo, snips_hi = cluster_bootstrap_ratio(
            weights * rewards, weights, groups, self.n_boot, self.alpha, self.seed
        )

        n_clusters = int(pd.unique(groups).size)
        estimates = {
            "ips": EstimateCI("ips", ips_mean, ips_lo, ips_hi, n, n_clusters),
            "snips": EstimateCI("snips", snips_mean, snips_lo, snips_hi, n, n_clusters),
            "dm": EstimateCI("dm", dm_mean, dm_lo, dm_hi, n, n_clusters),
            "dr": EstimateCI("dr", dr_mean, dr_lo, dr_hi, n, n_clusters),
            "switch_dr": EstimateCI("switch_dr", switch_mean, switch_lo, switch_hi, n, n_clusters),
        }
        return OPEResult(
            estimates=estimates,
            weight_diagnostics=weight_diagnostics(weights, weights_raw, clip, self.switch_tau),
            coverage_diagnostics=coverage_diagnostics(pi_e_probs_all, df["logged_action"]),
            reward_model_diagnostics=reward_model_diagnostics(self.reward_model, df),
        )

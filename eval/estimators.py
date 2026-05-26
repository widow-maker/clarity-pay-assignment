"""Off-policy estimators: IPS, SNIPS, Direct Method, Doubly Robust.

Each function returns per-row contributions when the estimator decomposes
additively (IPS, DM, DR). SNIPS does not — it's a ratio of sums — so it
returns a single scalar plus the components needed to bootstrap it.

Variables follow the OPE literature:
    pi_b(a|x)  — behavior (logging) policy
    pi_e(a|x)  — target policy being evaluated
    w_i = pi_e(a_i|x_i) / pi_b(a_i|x_i)
    r_i        — observed reward (net_recovery_30d_usd here)
    r_hat(x, a) — reward model prediction
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ACTIONS = ["no_op", "auto_reminder", "human_call", "payment_plan", "settle_50pct"]


def importance_weights(
    pi_e_probs_all: np.ndarray,
    logged_action_idx: np.ndarray,
    pi_b_logged: np.ndarray,
    clip: float | None = None,
) -> np.ndarray:
    """w_i = pi_e(a_i|x_i) / pi_b(a_i|x_i), optionally clipped from above."""
    n = len(logged_action_idx)
    pi_e_logged = pi_e_probs_all[np.arange(n), logged_action_idx]
    w = pi_e_logged / np.clip(pi_b_logged, 1e-6, None)
    if clip is not None:
        w = np.minimum(w, clip)
    return w


def ips_per_row(weights: np.ndarray, rewards: np.ndarray) -> np.ndarray:
    """V_IPS(pi_e) = mean(w_i * r_i)."""
    return weights * rewards


def snips(weights: np.ndarray, rewards: np.ndarray) -> float:
    """V_SNIPS(pi_e) = sum(w_i * r_i) / sum(w_i).

    Lower variance than IPS, slightly biased. Standard variance-reduction trick.
    """
    denom = weights.sum()
    if denom <= 0:
        return float("nan")
    return float((weights * rewards).sum() / denom)


def dm_per_row(pi_e_probs_all: np.ndarray, r_hat_all_actions: np.ndarray) -> np.ndarray:
    """V_DM(pi_e) = mean_i [ sum_a pi_e(a|x_i) * r_hat(x_i, a) ].

    Pure model-based estimator. Biased if r_hat is wrong, but low variance.
    """
    return (pi_e_probs_all * r_hat_all_actions).sum(axis=1)


def dr_per_row(
    weights: np.ndarray,
    rewards: np.ndarray,
    logged_action_idx: np.ndarray,
    pi_e_probs_all: np.ndarray,
    r_hat_all_actions: np.ndarray,
) -> np.ndarray:
    """Doubly Robust per-row score.

    V_DR = mean_i [ sum_a pi_e(a|x_i) * r_hat(x_i, a)
                    + w_i * ( r_i - r_hat(x_i, a_i) ) ]

    Unbiased if EITHER the propensity model OR the reward model is correct.
    """
    n = len(logged_action_idx)
    r_hat_logged = r_hat_all_actions[np.arange(n), logged_action_idx]
    dm = (pi_e_probs_all * r_hat_all_actions).sum(axis=1)
    correction = weights * (rewards - r_hat_logged)
    return dm + correction


def switch_dr_per_row(
    weights: np.ndarray,
    rewards: np.ndarray,
    logged_action_idx: np.ndarray,
    pi_e_probs_all: np.ndarray,
    r_hat_all_actions: np.ndarray,
    tau: float,
) -> np.ndarray:
    """SWITCH-DR (Wang, Agarwal, Dudik 2017).

    Use DR when w_i <= tau, else drop the IPS correction and fall back
    to pure DM for that row. Trades a small bias for big variance reduction
    when the weight distribution has a heavy right tail.

    V_SWITCH = mean_i [ DM_i + I(w_i <= tau) * w_i * (r_i - r_hat(x_i, a_i)) ]

    tau -> inf recovers DR exactly. tau -> 0 recovers DM exactly.
    """
    n = len(logged_action_idx)
    r_hat_logged = r_hat_all_actions[np.arange(n), logged_action_idx]
    dm = (pi_e_probs_all * r_hat_all_actions).sum(axis=1)
    keep = (weights <= tau).astype(weights.dtype)
    correction = keep * weights * (rewards - r_hat_logged)
    return dm + correction


@dataclass
class EstimateCI:
    """One estimator's point estimate + cluster-bootstrap confidence interval."""

    estimator: str
    mean: float
    ci_low: float
    ci_high: float
    n_rows: int
    n_clusters: int

    def __str__(self) -> str:
        return (
            f"{self.estimator:<10s} {self.mean:>10.4f}  "
            f"[{self.ci_low:>10.4f}, {self.ci_high:>10.4f}]  "
            f"n={self.n_rows} clusters={self.n_clusters}"
        )

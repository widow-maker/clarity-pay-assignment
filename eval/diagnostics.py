"""All OPE diagnostics in one place.

Everything that *describes* how trustworthy an OPE estimate is — but is not
itself an estimator — lives here:

    effective_sample_size           — weight-distribution health metric
    weight_diagnostics              — full weight stats for a single evaluation
    coverage_diagnostics            — pi_e mass vs logged-action frequency
    reward_model_diagnostics        — out-of-fold reward-model residual stats
    clip_sensitivity_sweep          — DR / SWITCH-DR / SNIPS across clip values
    simulate_mse_comparison         — synthetic-truth bias/variance/MSE table

The first four are called automatically by `OPEEvaluator.evaluate()` and
returned on `OPEResult`. The last two are user-facing tools meant to be
called explicitly from notebooks / the REPORT.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from eval.estimators import (
    ACTIONS,
    dm_per_row,
    dr_per_row,
    importance_weights,
    ips_per_row,
    snips,
    switch_dr_per_row,
)

if TYPE_CHECKING:
    from eval.evaluator import OPEEvaluator
    from eval.policies import Policy
    from eval.reward_model import CrossFitRewardModel
    from eval.simulation import SyntheticOPEProblem


# -----------------------------------------------------------------------------
# Weight + coverage diagnostics (computed inside every evaluate() call)
# -----------------------------------------------------------------------------


def effective_sample_size(weights: np.ndarray) -> float:
    """ESS = (Σ w)^2 / Σ(w^2). Diagnostic for IPS-style estimator variance."""
    s2 = float((weights**2).sum())
    if s2 <= 0:
        return 0.0
    return float((weights.sum() ** 2) / s2)


def weight_diagnostics(
    weights: np.ndarray,
    weights_raw: np.ndarray,
    clip: float | None,
    switch_tau: float,
) -> dict:
    """Summary of the importance-weight distribution for one (policy, log) pair.

    `weights` are after clipping; `weights_raw` are before — we report both
    so the analyst can see how often the clip is binding.
    """
    n = len(weights)
    ess = effective_sample_size(weights)
    return {
        "ess": ess,
        "ess_frac": ess / n,
        "max_weight": float(weights.max()),
        "max_weight_unclipped": float(weights_raw.max()),
        "mean_weight": float(weights.mean()),
        "p50_weight": float(np.percentile(weights, 50)),
        "p95_weight": float(np.percentile(weights, 95)),
        "p99_weight": float(np.percentile(weights, 99)),
        "clipped_frac": float((weights_raw > (clip or np.inf)).mean())
        if clip is not None
        else 0.0,
        "frac_above_10x_mean": float((weights > 10 * weights.mean()).mean()),
        "weight_clip": clip,
        "switch_tau": switch_tau,
        "frac_above_switch_tau": float((weights > switch_tau).mean()),
    }


def coverage_diagnostics(
    pi_e_probs_all: np.ndarray,
    logged_actions: pd.Series,
    rare_threshold: float = 0.05,
) -> dict:
    """Compare pi_e's expected action mass to pi_b's empirical action frequency.

    Without a fitted behavior policy we cannot compute true per-row overlap
    (we only observe pi_b on the logged action). The aggregate signals here
    catch the common failure mode: pi_e places significant mass on actions
    that almost never appear in the log.
    """
    expected_mass = pi_e_probs_all.mean(axis=0)  # shape (k,)
    logged_freq = (
        logged_actions.value_counts(normalize=True).reindex(ACTIONS, fill_value=0.0)
    )
    top3 = np.argsort(expected_mass)[::-1][:3]
    rare_mass = float(
        sum(expected_mass[i] for i, a in enumerate(ACTIONS) if logged_freq[a] < rare_threshold)
    )
    return {
        "expected_action_mass_pi_e": dict(zip(ACTIONS, expected_mass.tolist())),
        "logged_action_freq_pi_b": logged_freq.to_dict(),
        "top_actions_pi_e": [(ACTIONS[i], float(expected_mass[i])) for i in top3],
        "rare_logged_action_mass": rare_mass,
        "rare_threshold": rare_threshold,
    }


def reward_model_diagnostics(rm: "CrossFitRewardModel", df: pd.DataFrame) -> dict:
    """Out-of-fold reward-model quality, overall and per logged action.

    These numbers measure how well r_hat fits the OBSERVED reward on the
    logged action. They say nothing about counterfactual accuracy on
    unchosen actions — which is fundamentally unidentifiable from logs
    alone — but a model that fits the chosen action poorly cannot be
    trusted on the unchosen ones either.

    residual_mean per action should be ~0 (no systematic bias).
    rmse / mae set the floor on DR's expected error.
    """
    y_true = df["net_recovery_30d_usd"].to_numpy(dtype=np.float64)
    y_pred = rm.oof_predictions_for_logged_action(df).astype(np.float64)
    residuals = y_true - y_pred

    def _stats(mask: np.ndarray) -> dict:
        r = residuals[mask]
        if r.size == 0:
            return {"n": 0, "rmse": float("nan"), "mae": float("nan"), "residual_mean": float("nan")}
        return {
            "n": int(r.size),
            "rmse": float(np.sqrt(np.mean(r**2))),
            "mae": float(np.mean(np.abs(r))),
            "residual_mean": float(np.mean(r)),
        }

    out = {"overall": _stats(np.ones(len(df), dtype=bool))}
    for action in ACTIONS:
        out[action] = _stats((df["logged_action"] == action).to_numpy())
    return out


# -----------------------------------------------------------------------------
# User-facing diagnostic *runs* (not auto-computed; call explicitly)
# -----------------------------------------------------------------------------


def clip_sensitivity_sweep(
    evaluator: "OPEEvaluator",
    policy: "Policy",
    clips: tuple[float, ...] = (5.0, 10.0, 50.0, 100.0, 500.0, np.inf),
) -> pd.DataFrame:
    """Sweep DR / SWITCH-DR / SNIPS over clipping thresholds.

    A flat curve in DR across clips = the headline estimate is robust.
    A sharply-changing curve = DR is being driven by a few extreme weights
    and we should prefer SWITCH-DR or SNIPS.
    """
    rows = []
    for clip in clips:
        res = evaluator._evaluate_with_clip(policy, None if np.isinf(clip) else clip)
        wd = res.weight_diagnostics
        rows.append(
            {
                "clip": clip,
                "dr": res.estimates["dr"].mean,
                "dr_lo": res.estimates["dr"].ci_low,
                "dr_hi": res.estimates["dr"].ci_high,
                "switch_dr": res.estimates["switch_dr"].mean,
                "snips": res.estimates["snips"].mean,
                "ess_frac": wd["ess_frac"],
                "max_weight": wd["max_weight"],
                "clipped_frac": wd["clipped_frac"],
            }
        )
    return pd.DataFrame(rows)


def tau_sensitivity_sweep(
    evaluator: "OPEEvaluator",
    policy: "Policy",
    taus: tuple[float, ...] = (1.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, np.inf),
) -> pd.DataFrame:
    """Sweep SWITCH-DR over its tau threshold.

    The clip stays at the evaluator's configured weight_clip. Only switch_tau
    moves. A flat curve at small tau, then approaching DR as tau grows past
    the clip, is the expected pattern. The elbow tells us where SWITCH-DR's
    bias-variance tradeoff stabilizes.
    """
    from eval.estimators import (
        dr_per_row,
        importance_weights,
        switch_dr_per_row,
    )

    df = evaluator.logged_df
    n = len(df)
    groups = df["account_id"].to_numpy()
    rewards = df["net_recovery_30d_usd"].to_numpy(dtype=np.float64)
    pi_b_logged = df["logged_action_propensity"].to_numpy(dtype=np.float64)
    logged_action_idx = np.array(
        [ACTIONS.index(a) for a in df["logged_action"]]
    )
    pi_e_probs_all = policy.action_probs(df)
    r_hat_all = evaluator.reward_model.oof_predictions_all_actions

    weights_raw = importance_weights(
        pi_e_probs_all, logged_action_idx, pi_b_logged, clip=None
    )
    clip = evaluator.weight_clip
    weights = np.minimum(weights_raw, clip) if clip is not None else weights_raw

    # DR (does not depend on tau) — single reference value.
    from eval.bootstrap import cluster_bootstrap_mean

    dr_rows = dr_per_row(weights, rewards, logged_action_idx, pi_e_probs_all, r_hat_all)
    dr_mean, dr_lo, dr_hi = cluster_bootstrap_mean(
        dr_rows, groups, evaluator.n_boot, evaluator.alpha, evaluator.seed
    )

    rows = []
    for tau in taus:
        switch_rows = switch_dr_per_row(
            weights, rewards, logged_action_idx, pi_e_probs_all, r_hat_all, tau=tau
        )
        s_mean, s_lo, s_hi = cluster_bootstrap_mean(
            switch_rows, groups, evaluator.n_boot, evaluator.alpha, evaluator.seed
        )
        rows.append(
            {
                "tau": tau,
                "switch_dr": s_mean,
                "switch_dr_lo": s_lo,
                "switch_dr_hi": s_hi,
                "dr": dr_mean,
                "dr_lo": dr_lo,
                "dr_hi": dr_hi,
                "frac_dropped": float((weights > tau).mean()),
            }
        )
    return pd.DataFrame(rows)


def ess_threshold_study(
    n_trials: int = 60,
    n: int = 1500,
    reward_model_noise_std: float = 1.5,
    clip: float = 100.0,
    tau: float = 5.0,
    base_seed: int = 0,
) -> pd.DataFrame:
    """Synthetic study: at which ESS does SWITCH-DR overtake DR on MSE?

    Sweeps over a range of (behavior_concentration, target style, target_overlap)
    configs to span ESS from ~3% (deterministic + peaky pi_b) up to ~80%
    (stochastic target overlapping pi_b). This is the only way to observe
    both regimes — DR-wins (high ESS) and SWITCH-DR-wins (low ESS) — in one
    sweep. A study restricted to deterministic targets stays below ~15% ESS
    and never reveals the crossover.
    """
    # (behavior_concentration, target_deterministic, target_overlap, label)
    configs = [
        # Deterministic targets — low ESS regime
        (5.0, True,  0.0, "det / peaky pi_b"),
        (4.0, True,  0.0, "det / peaky pi_b"),
        (3.0, True,  0.0, "det / moderate pi_b"),
        (2.0, True,  0.0, "det / moderate pi_b"),
        (1.0, True,  0.0, "det / mild pi_b"),
        (0.5, True,  0.0, "det / mild pi_b"),
        # Stochastic targets, varying overlap with pi_b — middle to high ESS
        (1.5, False, 0.2, "soft / low-overlap"),
        (1.0, False, 0.4, "soft / mid-overlap"),
        (0.5, False, 0.4, "soft / mid-overlap"),
        (1.0, False, 0.6, "soft / hi-overlap"),
        (0.5, False, 0.6, "soft / hi-overlap"),
        (0.5, False, 0.8, "soft / near-identity"),
        (1.0, False, 0.8, "soft / near-identity"),
        (0.5, False, 0.9, "soft / near-identity"),
    ]
    rows = []
    for conc, det, overlap, label in configs:
        result = simulate_mse_comparison(
            n_trials=n_trials,
            n=n,
            behavior_concentration=conc,
            reward_model_noise_std=reward_model_noise_std,
            clip=clip,
            tau=tau,
            target_deterministic=det,
            target_overlap=overlap,
            base_seed=base_seed,
        )
        rows.append(
            {
                "label": label,
                "behavior_concentration": conc,
                "target_deterministic": det,
                "target_overlap": overlap,
                "ess_frac": result["mean_ess_frac"],
                "true_V": result["mean_true_V"],
                "dr_mse": result["per_estimator"]["dr"]["mse"],
                "switch_dr_mse": result["per_estimator"]["switch_dr"]["mse"],
                "dm_mse": result["per_estimator"]["dm"]["mse"],
                "ips_mse": result["per_estimator"]["ips"]["mse"],
                "snips_mse": result["per_estimator"]["snips"]["mse"],
                "dr_bias": result["per_estimator"]["dr"]["bias"],
                "switch_dr_bias": result["per_estimator"]["switch_dr"]["bias"],
            }
        )
    return pd.DataFrame(rows).sort_values("ess_frac").reset_index(drop=True)


def simulate_mse_comparison(
    n_trials: int = 100,
    n: int = 2000,
    behavior_concentration: float = 4.0,
    reward_model_noise_std: float = 1.5,
    clip: float = 100.0,
    tau: float = 5.0,
    base_seed: int = 0,
    target_deterministic: bool = True,
    target_concentration: float = 1.0,
    target_overlap: float = 0.0,
) -> dict:
    """Empirical bias / variance / MSE per estimator on a known-truth problem.

    The only way to *measure* OPE estimator quality is to set up a problem
    where the true value V(pi_e) is computable. This function runs many
    independent synthetic episodes and reports each estimator's bias,
    variance, RMSE, and MSE against the known truth.

    Use case for this repo: empirically justify the DR vs SWITCH-DR
    primary-estimator decision. Under heavy-tailed weights (high
    `behavior_concentration` + deterministic target) SWITCH-DR has lower
    MSE; under healthy weights they're comparable.
    """
    # Local import: avoid circular at module load.
    from eval.simulation import SyntheticOPEProblem

    estimates = {k: [] for k in ("ips", "snips", "dm", "dr", "switch_dr")}
    true_V_values: list[float] = []
    ess_fracs: list[float] = []

    for trial in range(n_trials):
        problem = SyntheticOPEProblem(
            n=n,
            behavior_concentration=behavior_concentration,
            reward_model_noise_std=reward_model_noise_std,
            seed=base_seed + trial,
            target_deterministic=target_deterministic,
            target_concentration=target_concentration,
            target_overlap=target_overlap,
        )
        data = problem.generate()
        true_V_values.append(data["true_V"])

        w_raw = importance_weights(
            data["pi_e_all"], data["a_logged"], data["pi_b_logged"], clip=None
        )
        w = np.minimum(w_raw, clip)
        ess_fracs.append(effective_sample_size(w) / n)

        estimates["ips"].append(float(ips_per_row(w, data["rewards"]).mean()))
        estimates["snips"].append(snips(w, data["rewards"]))
        estimates["dm"].append(float(dm_per_row(data["pi_e_all"], data["r_hat_all"]).mean()))
        estimates["dr"].append(
            float(
                dr_per_row(
                    w, data["rewards"], data["a_logged"], data["pi_e_all"], data["r_hat_all"]
                ).mean()
            )
        )
        estimates["switch_dr"].append(
            float(
                switch_dr_per_row(
                    w,
                    data["rewards"],
                    data["a_logged"],
                    data["pi_e_all"],
                    data["r_hat_all"],
                    tau=tau,
                ).mean()
            )
        )

    true_V_avg = float(np.mean(true_V_values))
    out = {
        "config": {
            "n_trials": n_trials,
            "n": n,
            "behavior_concentration": behavior_concentration,
            "reward_model_noise_std": reward_model_noise_std,
            "clip": clip,
            "tau": tau,
            "target_deterministic": target_deterministic,
            "target_concentration": target_concentration,
            "target_overlap": target_overlap,
        },
        "mean_true_V": true_V_avg,
        "mean_ess_frac": float(np.mean(ess_fracs)),
        "per_estimator": {},
    }
    for name, vals in estimates.items():
        arr = np.array(vals, dtype=np.float64)
        bias = float(arr.mean() - true_V_avg)
        var = float(arr.var(ddof=1))
        mse = float(((arr - true_V_avg) ** 2).mean())
        out["per_estimator"][name] = {
            "mean_estimate": float(arr.mean()),
            "bias": bias,
            "variance": var,
            "rmse": float(np.sqrt(mse)),
            "mse": mse,
        }
    return out

"""Visualizations for every OPE diagnostic.

Each function takes data + an output path and saves a PNG. The pattern is
**current state side-by-side with the ideal pattern** — for each plot we
show what we observe AND a panel describing what 'healthy' would look like.
That contrast is the point: it tells the analyst whether a result is in
the trustworthy regime or not.

Style: matplotlib, no seaborn. One figure per call. 150 DPI for paper-grade.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eval.estimators import ACTIONS


# -----------------------------------------------------------------------------
# Style
# -----------------------------------------------------------------------------

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "legend.frameon": False,
    }
)

COLORS = {
    "dr": "#1f77b4",         # blue
    "switch_dr": "#2ca02c",  # green
    "snips": "#ff7f0e",      # orange
    "ips": "#9467bd",        # purple
    "dm": "#8c564b",         # brown
    "ideal": "#888888",      # grey
    "current": "#d62728",    # red
    "logged": "#222222",
}


# -----------------------------------------------------------------------------
# 1. Clip-sensitivity sweep
# -----------------------------------------------------------------------------


def plot_clip_sensitivity(
    sweep: pd.DataFrame,
    policy_name: str,
    out_path: Path,
    current_clip: float = 100.0,
    true_value: float | None = None,
) -> None:
    """Top: estimator vs clip. Bottom: ESS + clipped fraction vs clip.

    `true_value` (if known, e.g. logged mean for the LoggedPolicy) draws a
    horizontal reference. The 'ideal' pattern is a flat DR curve."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    x = sweep["clip"].to_numpy()
    # Replace inf with a big finite value for plotting; mark axis log-scale.
    x_plot = np.where(np.isinf(x), 10_000, x)

    ax = axes[0]
    ax.fill_between(
        x_plot, sweep["dr_lo"], sweep["dr_hi"], color=COLORS["dr"], alpha=0.15, label="DR 95% CI"
    )
    ax.plot(x_plot, sweep["dr"], "o-", color=COLORS["dr"], label="DR", lw=2)
    ax.plot(x_plot, sweep["switch_dr"], "s-", color=COLORS["switch_dr"], label="SWITCH-DR")
    ax.plot(x_plot, sweep["snips"], "^-", color=COLORS["snips"], label="SNIPS")
    if true_value is not None:
        ax.axhline(true_value, ls="--", color=COLORS["logged"], lw=1, label=f"true V = {true_value:.2f}")
    ax.axvline(current_clip, ls=":", color=COLORS["current"], lw=1.5, label=f"current clip = {current_clip}")
    ax.set_xscale("log")
    ax.set_ylabel("estimate ($ net recovery / decision)")
    ax.set_title(f"Clip sensitivity — {policy_name}")
    ax.legend(loc="best", fontsize=8)

    ax = axes[1]
    ax.plot(x_plot, sweep["ess_frac"] * 100, "o-", color="#444", label="ESS fraction (%)")
    ax2 = ax.twinx()
    ax2.plot(x_plot, sweep["clipped_frac"] * 100, "s-", color=COLORS["current"], alpha=0.7, label="rows clipped (%)")
    ax2.set_ylabel("rows clipped (%)", color=COLORS["current"])
    ax.set_ylabel("ESS fraction (%)")
    ax.set_xlabel("clip threshold (max importance weight)")
    ax.set_xscale("log")
    ax.axvline(current_clip, ls=":", color=COLORS["current"], lw=1.5)
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Ideal: DR curve is FLAT across clips (robust to extreme weights).\n"
        "Failure: DR rises sharply as clip increases (single rows dominate).",
        fontsize=9,
        color="#444",
        y=1.02,
    )
    fig.savefig(out_path)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 2. tau-sensitivity sweep
# -----------------------------------------------------------------------------


def plot_tau_sensitivity(
    sweep: pd.DataFrame,
    policy_name: str,
    out_path: Path,
    current_tau: float = 10.0,
    current_clip: float = 100.0,
    true_value: float | None = None,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    x = sweep["tau"].to_numpy()
    x_plot = np.where(np.isinf(x), 10_000, x)

    ax = axes[0]
    ax.fill_between(
        x_plot,
        sweep["switch_dr_lo"],
        sweep["switch_dr_hi"],
        color=COLORS["switch_dr"],
        alpha=0.15,
        label="SWITCH-DR 95% CI",
    )
    ax.plot(x_plot, sweep["switch_dr"], "o-", color=COLORS["switch_dr"], label="SWITCH-DR", lw=2)
    # DR is constant across tau; draw as a reference horizontal band.
    dr_val = sweep["dr"].iloc[0]
    dr_lo = sweep["dr_lo"].iloc[0]
    dr_hi = sweep["dr_hi"].iloc[0]
    ax.axhline(dr_val, ls="-", color=COLORS["dr"], lw=2, alpha=0.6, label=f"DR (constant) = {dr_val:.2f}")
    ax.fill_between(x_plot, dr_lo, dr_hi, color=COLORS["dr"], alpha=0.08)
    if true_value is not None:
        ax.axhline(true_value, ls="--", color=COLORS["logged"], lw=1, label=f"true V = {true_value:.2f}")
    ax.axvline(current_tau, ls=":", color=COLORS["current"], lw=1.5, label=f"current τ = {current_tau}")
    ax.axvline(current_clip, ls="-.", color="#999", lw=1, label=f"weight clip = {current_clip}")
    ax.set_xscale("log")
    ax.set_ylabel("estimate ($ net recovery / decision)")
    ax.set_title(f"τ sensitivity — {policy_name}")
    ax.legend(loc="best", fontsize=8)

    ax = axes[1]
    ax.plot(x_plot, sweep["frac_dropped"] * 100, "o-", color=COLORS["current"], label="rows w/ correction dropped (%)")
    ax.axvline(current_tau, ls=":", color=COLORS["current"], lw=1.5)
    ax.set_xscale("log")
    ax.set_xlabel("τ (drop IPS correction when weight > τ)")
    ax.set_ylabel("fraction of rows dropped (%)")
    ax.legend(loc="best", fontsize=8)

    fig.suptitle(
        "Ideal: SWITCH-DR is FLAT for small τ then approaches DR. Elbow ≈ chosen τ.\n"
        "If SWITCH-DR keeps moving past the elbow, more rows are needed — tighten τ.",
        fontsize=9,
        color="#444",
        y=1.02,
    )
    fig.savefig(out_path)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 3. ESS-threshold study (synthetic)
# -----------------------------------------------------------------------------


def plot_ess_threshold_study(
    study: pd.DataFrame,
    out_path: Path,
    current_threshold: float = 0.20,
) -> None:
    """Sweep covers both deterministic (low ESS) and stochastic (high ESS) targets.

    Estimated crossover ESS = ESS at which a smoothed MSE ratio (DR/SWITCH-DR) = 1.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    sorted_df = study.sort_values("ess_frac").reset_index(drop=True)
    ess = sorted_df["ess_frac"].to_numpy() * 100
    dr_mse = sorted_df["dr_mse"].to_numpy()
    sw_mse = sorted_df["switch_dr_mse"].to_numpy()
    ratio = dr_mse / np.maximum(sw_mse, 1e-9)

    # --- Left panel: MSE vs ESS for both estimators ---
    ax = axes[0]
    ax.plot(ess, dr_mse, "o-", color=COLORS["dr"], label="DR MSE", lw=2)
    ax.plot(ess, sw_mse, "s-", color=COLORS["switch_dr"], label="SWITCH-DR MSE", lw=2)
    # Mark deterministic vs stochastic-target points distinctly
    det_mask = sorted_df["target_deterministic"].to_numpy()
    ax.scatter(
        ess[det_mask], dr_mse[det_mask], s=110, facecolors="none",
        edgecolors=COLORS["dr"], linewidth=1.5,
    )
    ax.scatter(
        ess[~det_mask], dr_mse[~det_mask], s=70, marker="D",
        facecolors=COLORS["dr"], edgecolors="none", alpha=0.6,
    )
    # Crossover detection: where does the ratio first transition above 1?
    crossover_ess = None
    above_one = ratio > 1.0
    if above_one.any() and (~above_one).any():
        # Smooth-out noise: find the lowest ESS where the ratio stays at or
        # below 1 from the left side of the curve.
        for i in range(len(ratio) - 1, 0, -1):
            if ratio[i - 1] <= 1.0 and ratio[i] > 1.0:
                crossover_ess = (ess[i - 1] + ess[i]) / 2
                break
        if crossover_ess is None:
            # Fall back: closest to 1.
            crossover_ess = ess[np.argmin(np.abs(ratio - 1.0))]
        ax.axvline(
            crossover_ess, ls="--", color="purple", lw=1.2,
            label=f"empirical crossover ≈ {crossover_ess:.0f}% ESS",
        )
    ax.axvline(current_threshold * 100, ls=":", color=COLORS["current"], lw=1.5,
               label=f"current threshold = {current_threshold*100:.0f}%")
    ax.set_yscale("log")
    ax.set_xlabel("ESS fraction (%)")
    ax.set_ylabel("MSE vs known truth (log scale)")
    ax.set_title("DR vs SWITCH-DR — MSE curve across ESS regimes")
    # Custom legend entries for the marker shapes
    from matplotlib.lines import Line2D
    custom = [
        Line2D([], [], marker="o", color=COLORS["dr"], lw=0, markerfacecolor="none",
               markeredgewidth=1.5, label="DR (deterministic target)"),
        Line2D([], [], marker="D", color=COLORS["dr"], lw=0, alpha=0.6,
               label="DR (stochastic target)"),
    ]
    h, l = ax.get_legend_handles_labels()
    ax.legend(handles=h + custom, fontsize=7, loc="best")

    # --- Right panel: ratio plot, colored by who wins, with shaded regions ---
    ax = axes[1]
    ax.fill_betweenx([0.01, 1.0], 0, 100, color=COLORS["switch_dr"], alpha=0.07)
    ax.fill_betweenx([1.0, max(ratio.max() * 1.2, 4.0)], 0, 100, color=COLORS["dr"], alpha=0.07)
    ax.plot(ess, ratio, "o-", color="purple", lw=2, markersize=7)
    for i, (e, r, lbl, det) in enumerate(zip(
            ess, ratio, sorted_df["label"], sorted_df["target_deterministic"])):
        if i % 2 == 0:
            ax.annotate(lbl, (e, r), fontsize=6, color="#555",
                        xytext=(3, 4), textcoords="offset points")
    ax.axhline(1.0, ls="--", color="grey", lw=1)
    ax.text(0.97, 0.10, "SWITCH-DR wins\n(MSE ratio < 1)",
            transform=ax.transAxes, ha="right", va="bottom",
            color=COLORS["switch_dr"], fontsize=9, fontweight="bold")
    ax.text(0.97, 0.92, "DR wins\n(MSE ratio > 1)",
            transform=ax.transAxes, ha="right", va="top",
            color=COLORS["dr"], fontsize=9, fontweight="bold")
    if crossover_ess is not None:
        ax.axvline(crossover_ess, ls="--", color="purple", lw=1.2,
                   label=f"crossover ≈ {crossover_ess:.0f}% ESS")
    ax.axvline(current_threshold * 100, ls=":", color=COLORS["current"], lw=1.5,
               label=f"current threshold = {current_threshold*100:.0f}%")
    ax.set_xlabel("ESS fraction (%)")
    ax.set_ylabel("MSE ratio (DR / SWITCH-DR)")
    ax.set_title("Where the auto-switch should fire")
    ax.set_yscale("log")
    ax.legend(loc="upper left", fontsize=8)

    if crossover_ess is None:
        note = ("No strict crossover in the sweep: SWITCH-DR meets or beats DR on MSE at every "
                "ESS sampled. Gap is largest at low ESS, narrows as ESS → 100%.")
    else:
        note = f"Empirical crossover at ESS ≈ {crossover_ess:.0f}%; threshold should sit at or above."
    fig.suptitle(
        f"Sweep spans ESS ~3% to ~98% via deterministic + stochastic targets. "
        f"Annotations show target-policy regime.\n{note}",
        fontsize=9, color="#444", y=1.03,
    )
    fig.savefig(out_path)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 4. Weight distribution for a single policy
# -----------------------------------------------------------------------------


def plot_weight_distribution(
    weights_raw: np.ndarray,
    weights_clipped: np.ndarray,
    policy_name: str,
    out_path: Path,
    clip: float | None = 100.0,
    tau: float = 10.0,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: histogram of raw weights (log-x).
    ax = axes[0]
    positive = weights_raw[weights_raw > 0]
    bins = np.logspace(np.log10(max(positive.min(), 1e-4)), np.log10(positive.max() + 1), 50)
    ax.hist(positive, bins=bins, color="#888", alpha=0.7, label="raw weights")
    ax.axvline(1.0, ls="-", color=COLORS["ideal"], lw=2, label="ideal (w = 1)")
    if clip is not None and np.isfinite(clip):
        ax.axvline(clip, ls=":", color=COLORS["current"], lw=1.5, label=f"clip = {clip}")
    ax.axvline(tau, ls="--", color=COLORS["switch_dr"], lw=1.5, label=f"τ = {tau}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("importance weight (log scale)")
    ax.set_ylabel("# rows (log scale)")
    ax.set_title(f"Weight distribution — {policy_name}")
    ax.legend(loc="best", fontsize=8)

    # Right: ECDF of (clipped) weights showing what fraction sits above the thresholds.
    ax = axes[1]
    sorted_w = np.sort(weights_clipped)
    ecdf = np.arange(1, len(sorted_w) + 1) / len(sorted_w)
    ax.plot(sorted_w, ecdf, color="#444", lw=2)
    if clip is not None and np.isfinite(clip):
        ax.axvline(clip, ls=":", color=COLORS["current"], lw=1.5, label=f"clip = {clip}")
    ax.axvline(tau, ls="--", color=COLORS["switch_dr"], lw=1.5, label=f"τ = {tau}")
    ax.axvline(1.0, ls="-", color=COLORS["ideal"], lw=2, label="w = 1")
    ax.set_xscale("log")
    ax.set_xlabel("clipped importance weight")
    ax.set_ylabel("ECDF")
    ax.set_title("ECDF — fraction of rows below threshold")
    ax.legend(loc="best", fontsize=8)
    ax.set_ylim(0, 1.02)

    fig.suptitle(
        f"Ideal: weights concentrated near 1 (left mass) with a thin right tail.\n"
        f"Heavy right tail = low ESS = SWITCH-DR territory.",
        fontsize=9,
        color="#444",
        y=1.02,
    )
    fig.savefig(out_path)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 5. Reward model calibration + per-action residuals
# -----------------------------------------------------------------------------


def plot_reward_model_calibration(
    df: pd.DataFrame,
    oof_predictions_for_logged_action: np.ndarray,
    out_path: Path,
    n_bins: int = 20,
) -> None:
    """Left: predicted vs actual (binned). Right: per-action residual boxplot."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    y_true = df["net_recovery_30d_usd"].to_numpy()
    y_pred = oof_predictions_for_logged_action

    # Left: binned calibration. Bin by predicted quantile, show mean true.
    ax = axes[0]
    quantiles = np.linspace(0, 1, n_bins + 1)
    bin_edges = np.quantile(y_pred, quantiles)
    bin_centers, mean_true, mean_pred = [], [], []
    for i in range(n_bins):
        mask = (y_pred >= bin_edges[i]) & (y_pred <= bin_edges[i + 1])
        if mask.sum() < 5:
            continue
        bin_centers.append(np.median(y_pred[mask]))
        mean_true.append(np.mean(y_true[mask]))
        mean_pred.append(np.mean(y_pred[mask]))
    ax.plot(mean_pred, mean_true, "o-", color=COLORS["current"], label="binned mean true")
    lims = [min(mean_pred + mean_true), max(mean_pred + mean_true)]
    ax.plot(lims, lims, "--", color=COLORS["ideal"], label="ideal: y = x")
    ax.set_xlabel("predicted r̂(x, a_logged) — OOF")
    ax.set_ylabel("actual r — binned mean")
    ax.set_title("Reward model calibration")
    ax.legend(loc="best", fontsize=8)

    # Right: residual boxplot by action.
    ax = axes[1]
    residuals_by_action = []
    labels = []
    for action in ACTIONS:
        mask = (df["logged_action"] == action).to_numpy()
        if mask.sum() == 0:
            continue
        residuals_by_action.append((y_true[mask] - y_pred[mask]))
        labels.append(f"{action}\n(n={int(mask.sum())})")
    bp = ax.boxplot(residuals_by_action, labels=labels, showfliers=False, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#d0d0d0")
    ax.axhline(0, ls="--", color=COLORS["ideal"], lw=2, label="ideal residual = 0")
    ax.set_ylabel("residual (actual - predicted, $)")
    ax.set_title("Per-action residuals (OOF)")
    ax.legend(loc="best", fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")

    fig.suptitle(
        "Ideal: calibration on the diagonal AND zero-centered residuals for every action.\n"
        "Diagonal drift = systematic bias; non-zero residual means = action-specific bias DR cannot fully correct.",
        fontsize=9,
        color="#444",
        y=1.02,
    )
    fig.savefig(out_path)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 6. Coverage / action mass: pi_e vs pi_b
# -----------------------------------------------------------------------------


def plot_coverage(
    coverage: dict,
    policy_name: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(ACTIONS))
    width = 0.4
    pi_e = [coverage["expected_action_mass_pi_e"][a] for a in ACTIONS]
    pi_b = [coverage["logged_action_freq_pi_b"][a] for a in ACTIONS]
    ax.bar(x - width / 2, pi_b, width, label="π_b (logged frequency)", color="#888")
    ax.bar(x + width / 2, pi_e, width, label="π_e (target mass)", color=COLORS["dr"])
    ax.set_xticks(x)
    ax.set_xticklabels(ACTIONS, rotation=15, ha="right")
    ax.set_ylabel("probability mass")
    ax.set_title(f"Action coverage — {policy_name}")
    rare_mass = coverage.get("rare_logged_action_mass", 0)
    threshold = coverage.get("rare_threshold", 0.05)
    if rare_mass > 0:
        ax.text(
            0.02, 0.95,
            f"π_e mass on actions with π_b freq < {threshold*100:.0f}%: "
            f"{rare_mass*100:.1f}% {'⚠' if rare_mass > 0.05 else ''}",
            transform=ax.transAxes, fontsize=9,
            color=COLORS["current"] if rare_mass > 0.05 else "#444",
        )
    ax.legend(loc="best", fontsize=9)
    fig.suptitle(
        "Ideal: π_e mass is similar in shape to π_b. Big π_e mass on actions π_b never chose = poor overlap.",
        fontsize=9,
        color="#444",
        y=1.02,
    )
    fig.savefig(out_path)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 7. MSE comparison across estimators (synthetic, two regimes)
# -----------------------------------------------------------------------------


def plot_mse_comparison(
    heavy: dict,
    healthy: dict,
    out_path: Path,
) -> None:
    """Side-by-side bar chart of bias, variance, MSE per estimator per regime."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

    estimators = ["ips", "snips", "dm", "dr", "switch_dr"]
    labels = ["IPS", "SNIPS", "DM", "DR", "SWITCH-DR"]
    for ax, regime, title in [
        (axes[0], heavy, f"Heavy-tailed (ESS {heavy['mean_ess_frac']*100:.1f}%)"),
        (axes[1], healthy, f"Healthy (ESS {healthy['mean_ess_frac']*100:.1f}%)"),
    ]:
        mses = [regime["per_estimator"][e]["mse"] for e in estimators]
        biases = [abs(regime["per_estimator"][e]["bias"]) for e in estimators]
        variances = [regime["per_estimator"][e]["variance"] for e in estimators]
        x = np.arange(len(estimators))
        width = 0.27
        ax.bar(x - width, biases, width, label="|bias|", color="#e377c2")
        ax.bar(x, variances, width, label="variance", color="#bcbd22")
        ax.bar(x + width, mses, width, label="MSE", color="#1f77b4")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_yscale("log")
        ax.set_ylabel("(log scale)")
        ax.set_title(title)
        ax.legend(loc="best", fontsize=9)
        # Annotate MSE values on top of bars
        for xi, m in zip(x, mses):
            ax.text(xi + width, m, f"{m:.3f}", ha="center", va="bottom", fontsize=7, rotation=0)

    fig.suptitle(
        "Synthetic-truth MSE comparison. Ideal: DR ≤ all others under healthy weights;\n"
        "SWITCH-DR ≤ DR under heavy-tailed weights (the regime our real policies live in).",
        fontsize=9,
        color="#444",
        y=1.04,
    )
    fig.savefig(out_path)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 8. Headline summary: estimate + CI per policy, all estimators
# -----------------------------------------------------------------------------


def plot_action_distribution_by_segment(
    counts: pd.DataFrame, policy_name: str, out_path: Path
) -> None:
    """Stacked bar: action percentage per segment."""
    fig, ax = plt.subplots(figsize=(10, 5))
    segments = counts["segment"].tolist()
    bottoms = np.zeros(len(segments))
    palette = ["#888", "#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd"]
    for action, color in zip(ACTIONS, palette):
        col = f"{action}_pct"
        pct = counts[col].to_numpy()
        ax.bar(segments, pct, bottom=bottoms, label=action, color=color, edgecolor="white")
        # Annotate non-trivial slices
        for i, p in enumerate(pct):
            if p > 5:
                ax.text(i, bottoms[i] + p / 2, f"{p:.0f}%", ha="center", va="center",
                        fontsize=9, color="white", fontweight="bold")
        bottoms += pct
    ax.set_ylabel("% of decisions")
    ax.set_ylim(0, 100)
    ax.set_title(f"Action distribution by segment — {policy_name}")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
    fig.suptitle(
        "Ideal: a healthy policy uses multiple actions appropriately per segment.\n"
        "Collapse to a single action in any segment (>80%) is a warning sign.",
        fontsize=9, color="#444", y=1.03,
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_policy_value_by_segment(
    df: pd.DataFrame, out_path: Path, policy_name: str = "QHatPolicy"
) -> None:
    """Per-segment primary estimate + CI; logged mean overlay."""
    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(df))
    primary = df["primary_estimate"].to_numpy()
    lo = df["primary_lo"].to_numpy()
    hi = df["primary_hi"].to_numpy()
    logged = df["logged_mean"].to_numpy()
    ax.errorbar(
        primary, y, xerr=[primary - lo, hi - primary], fmt="o",
        color=COLORS["switch_dr"], markersize=9, lw=2.5, capsize=5,
        label="policy estimate (primary) ± CI",
    )
    ax.scatter(
        logged, y, marker="D", color=COLORS["logged"], s=70, zorder=3,
        label="logged mean (in-segment)",
    )
    for yi, lift in enumerate(df["lift_vs_logged"]):
        color = COLORS["switch_dr"] if lift > 0 else COLORS["current"]
        ax.text(
            max(hi[yi], logged[yi]) + 2, yi,
            f"lift = {lift:+.2f}", color=color, va="center", fontsize=9, fontweight="bold",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{s}\n(n={int(n)}, ESS={e*100:.1f}%)"
         for s, n, e in zip(df["segment"], df["n_rows"], df["ess_frac"])],
        fontsize=9,
    )
    ax.invert_yaxis()
    ax.set_xlabel("$ net recovery per decision")
    ax.set_title(f"Per-segment value — {policy_name}")
    ax.legend(loc="lower right", fontsize=9)
    fig.suptitle(
        "Ideal: every segment shows positive lift. Negative lift in any segment "
        "= the headline aggregate hides a subgroup regression.",
        fontsize=9, color="#444", y=1.02,
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_qhat_prediction_spread(
    spread: pd.DataFrame, out_path: Path,
    collapse_threshold: float = 5.0,
) -> None:
    """Bar chart of per-action prediction std with collapse threshold reference."""
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [COLORS["current"] if c else COLORS["switch_dr"]
              for c in spread["collapse_flag"]]
    bars = ax.bar(spread["action"], spread["std"], color=colors, edgecolor="black")
    for bar, std_v in zip(bars, spread["std"]):
        ax.text(bar.get_x() + bar.get_width() / 2, std_v + 0.5,
                f"${std_v:.1f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(
        collapse_threshold, ls="--", color=COLORS["current"], lw=1.5,
        label=f"collapse threshold = ${collapse_threshold}",
    )
    ax.set_ylabel("std of Q̂(x, a) across rows ($)")
    ax.set_title("Q̂ prediction spread per action — collapse detector")
    ax.legend(loc="upper right", fontsize=9)
    fig.suptitle(
        "Ideal: every action has substantial Q̂ variation (std » threshold).\n"
        "An action with near-zero std means Q̂ predicts a constant for it — refer.md's `absolute_error` trap.",
        fontsize=9, color="#444", y=1.04,
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_estimate_comparison(
    policies_results: dict[str, "OPEResult"],   # noqa: F821
    logged_mean: float,
    out_path: Path,
) -> None:
    """One subplot per policy. Within each, all 5 estimators with CIs.

    Auto-selected primary is drawn larger + with a star marker. Logged mean
    is a vertical dashed reference. Each subplot's x-axis is scaled to the
    policy's own range so DR / SWITCH-DR detail isn't crushed by IPS outliers.
    """
    estimator_order = ["dr", "switch_dr", "snips", "dm", "ips"]
    n_pol = len(policies_results)
    fig, axes = plt.subplots(
        n_pol, 1, figsize=(11, 1.4 * n_pol + 1.2), sharex=False,
    )
    if n_pol == 1:
        axes = [axes]

    for ax, (pname, res) in zip(axes, policies_results.items()):
        for i, est_name in enumerate(estimator_order):
            est = res.estimates[est_name]
            primary = est_name == res.primary_estimator
            color = COLORS[est_name]
            xerr = [[est.mean - est.ci_low], [est.ci_high - est.mean]]
            ax.errorbar(
                est.mean,
                i,
                xerr=xerr,
                fmt="*" if primary else "o",
                color=color,
                markersize=18 if primary else 7,
                markeredgecolor="black" if primary else color,
                markeredgewidth=1.0 if primary else 0,
                lw=2.5 if primary else 1.5,
                capsize=4,
            )
        ax.set_yticks(list(range(len(estimator_order))))
        ax.set_yticklabels(
            [
                f"{e.upper()}{' ★' if e == res.primary_estimator else ''}"
                for e in estimator_order
            ],
            fontsize=9,
        )
        ax.axvline(logged_mean, ls="--", color=COLORS["logged"], lw=1)
        ax.invert_yaxis()
        ess = res.weight_diagnostics["ess_frac"] * 100
        ax.set_title(
            f"{pname}   |   primary = {res.primary_estimator.upper()}   |   ESS = {ess:.1f}%",
            fontsize=10, loc="left",
        )
        # Auto x-limits: clip to a sensible range around the non-IPS estimates
        non_ips_means = [
            res.estimates[e].mean for e in estimator_order if e != "ips"
        ]
        non_ips_lo = min(res.estimates[e].ci_low for e in estimator_order if e != "ips")
        non_ips_hi = max(res.estimates[e].ci_high for e in estimator_order if e != "ips")
        pad = max(20.0, (non_ips_hi - non_ips_lo) * 0.4)
        ax.set_xlim(non_ips_lo - pad, non_ips_hi + pad)
        ax.grid(True, axis="x", alpha=0.25)

    axes[-1].set_xlabel("$ net recovery per decision")
    fig.suptitle(
        f"Estimator forest plot — all policies × all estimators\n"
        f"★ = auto-selected primary. Dashed line = logged mean (${logged_mean:.2f}). "
        f"X-axis trimmed to non-IPS range — IPS markers may sit outside the visible window.",
        fontsize=10, y=1.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path)
    plt.close(fig)

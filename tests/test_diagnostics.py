"""Tests for `eval.diagnostics` — the consolidated diagnostics module.

Each diagnostic returns a dict; we verify the keys are present, the
numbers are well-typed, and that obvious invariants hold (counts sum,
residuals near zero, etc.). Heavy lifting (clip sweep, synthetic MSE)
is exercised in `test_evaluator.py` and `test_simulation.py` respectively.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval import ACTIONS, OPEEvaluator
from eval.diagnostics import (
    coverage_diagnostics,
    reward_model_diagnostics,
    weight_diagnostics,
)
from eval.policies import AlwaysAction, LoggedPolicy

DATA = Path(__file__).resolve().parents[1] / "data" / "accounts.parquet"


@pytest.fixture(scope="module")
def evaluator():
    df = pd.read_parquet(DATA)
    return OPEEvaluator.fit(df, n_boot=100)


# -----------------------------------------------------------------------------
# Reward model diagnostics
# -----------------------------------------------------------------------------


def test_reward_model_diagnostics_have_overall_and_per_action(evaluator):
    diag = reward_model_diagnostics(evaluator.reward_model, evaluator.logged_df)
    assert "overall" in diag
    for a in ACTIONS:
        assert a in diag, f"Missing per-action diagnostic for {a}"
        for key in ("n", "rmse", "mae", "residual_mean"):
            assert key in diag[a]


def test_reward_model_per_action_counts_sum_to_total(evaluator):
    diag = reward_model_diagnostics(evaluator.reward_model, evaluator.logged_df)
    per_action_n = sum(diag[a]["n"] for a in ACTIONS)
    assert per_action_n == diag["overall"]["n"]


def test_reward_model_overall_residual_mean_near_zero(evaluator):
    """5-fold cross-fitted residuals should average ~0 on 50k rows."""
    diag = reward_model_diagnostics(evaluator.reward_model, evaluator.logged_df)
    assert abs(diag["overall"]["residual_mean"]) < 5.0


def test_reward_model_overall_rmse_finite_and_positive(evaluator):
    diag = reward_model_diagnostics(evaluator.reward_model, evaluator.logged_df)
    rmse = diag["overall"]["rmse"]
    assert np.isfinite(rmse) and rmse > 0


# -----------------------------------------------------------------------------
# Weight diagnostics
# -----------------------------------------------------------------------------


def test_weight_diagnostics_shape_and_keys():
    w = np.array([1.0, 2.0, 0.5, 100.0, 0.01])
    w_raw = np.array([1.0, 2.0, 0.5, 500.0, 0.01])
    diag = weight_diagnostics(w, w_raw, clip=100.0, switch_tau=10.0)
    expected = {
        "ess",
        "ess_frac",
        "max_weight",
        "max_weight_unclipped",
        "mean_weight",
        "p50_weight",
        "p95_weight",
        "p99_weight",
        "clipped_frac",
        "frac_above_10x_mean",
        "weight_clip",
        "switch_tau",
        "frac_above_switch_tau",
    }
    assert set(diag.keys()) == expected


def test_weight_diagnostics_clipping_signal():
    w_raw = np.array([1.0, 1.0, 1.0, 500.0])
    w = np.minimum(w_raw, 100.0)
    diag = weight_diagnostics(w, w_raw, clip=100.0, switch_tau=10.0)
    assert diag["max_weight"] == 100.0
    assert diag["max_weight_unclipped"] == 500.0
    assert diag["clipped_frac"] == pytest.approx(0.25)  # 1 of 4 rows clipped


# -----------------------------------------------------------------------------
# Coverage diagnostics
# -----------------------------------------------------------------------------


def test_coverage_diagnostics_keys_match_actions(evaluator):
    pol = LoggedPolicy(evaluator.logged_df)
    pi_e = pol.action_probs(evaluator.logged_df)
    diag = coverage_diagnostics(pi_e, evaluator.logged_df["logged_action"])
    assert set(diag["expected_action_mass_pi_e"].keys()) == set(ACTIONS)
    assert set(diag["logged_action_freq_pi_b"].keys()) == set(ACTIONS)
    assert sum(diag["expected_action_mass_pi_e"].values()) == pytest.approx(1.0)
    assert sum(diag["logged_action_freq_pi_b"].values()) == pytest.approx(1.0)


def test_coverage_warns_on_rare_action_under_deterministic_policy(evaluator):
    # no_op is ~6% of the log — not rare under default threshold of 5% per
    # se, but settle_50pct is 7.6%. Use an explicit rare action threshold
    # of 10% so we can verify the rare_mass signal lights up.
    res = evaluator.evaluate(AlwaysAction("no_op"))
    # The result calls coverage_diagnostics with the default 5% threshold;
    # at 5%, no action is rare, so rare_logged_action_mass == 0 typically.
    # Re-run with a stricter threshold and confirm the field reacts.
    pol = AlwaysAction("settle_50pct")
    pi_e = pol.action_probs(evaluator.logged_df)
    strict = coverage_diagnostics(
        pi_e, evaluator.logged_df["logged_action"], rare_threshold=0.10
    )
    assert strict["rare_logged_action_mass"] == pytest.approx(1.0)
    assert strict["rare_threshold"] == 0.10


# -----------------------------------------------------------------------------
# OPEResult plumbs every diagnostic through
# -----------------------------------------------------------------------------


def test_evaluate_attaches_all_three_diagnostic_dicts(evaluator):
    res = evaluator.evaluate(LoggedPolicy(evaluator.logged_df))
    assert isinstance(res.weight_diagnostics, dict) and res.weight_diagnostics
    assert isinstance(res.coverage_diagnostics, dict) and res.coverage_diagnostics
    assert isinstance(res.reward_model_diagnostics, dict) and res.reward_model_diagnostics

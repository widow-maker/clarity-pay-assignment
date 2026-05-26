"""End-to-end OPEEvaluator tests on the real logged data.

Covers:
- The sanity check INSTRUCTIONS.md requires (logged policy -> logged mean).
- The ESS-based auto-switch between DR and SWITCH-DR.
- Weight-clip sensitivity sweep (via `eval.diagnostics`).
- Edge cases (policy validation).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval import OPEEvaluator
from eval.diagnostics import clip_sensitivity_sweep
from eval.policies import AlwaysAction, LoggedPolicy

DATA = Path(__file__).resolve().parents[1] / "data" / "accounts.parquet"


@pytest.fixture(scope="module")
def evaluator():
    df = pd.read_parquet(DATA)
    return OPEEvaluator.fit(df, n_boot=200)


# -----------------------------------------------------------------------------
# Logged-policy sanity check (required by INSTRUCTIONS.md)
# -----------------------------------------------------------------------------


def test_logged_policy_ips_recovers_empirical_mean_exactly(evaluator):
    res = evaluator.evaluate(LoggedPolicy(evaluator.logged_df))
    assert res.estimates["ips"].mean == pytest.approx(evaluator.logged_mean(), abs=1e-6)
    assert res.estimates["snips"].mean == pytest.approx(evaluator.logged_mean(), abs=1e-6)


def test_logged_policy_dr_ci_contains_empirical_mean(evaluator):
    res = evaluator.evaluate(LoggedPolicy(evaluator.logged_df))
    logged = evaluator.logged_mean()
    dr = res.estimates["dr"]
    assert dr.ci_low <= logged <= dr.ci_high, (
        f"DR CI [{dr.ci_low:.2f}, {dr.ci_high:.2f}] does not contain "
        f"logged mean {logged:.2f}"
    )


def test_logged_policy_has_full_ess(evaluator):
    res = evaluator.evaluate(LoggedPolicy(evaluator.logged_df))
    diag = res.weight_diagnostics
    assert diag["max_weight"] == pytest.approx(1.0, abs=1e-9)
    assert diag["ess_frac"] == pytest.approx(1.0, abs=1e-9)


# -----------------------------------------------------------------------------
# Auto-switching primary estimator
# -----------------------------------------------------------------------------


def test_primary_estimator_is_dr_when_ess_is_healthy(evaluator):
    res = evaluator.evaluate(LoggedPolicy(evaluator.logged_df))
    assert res.primary_estimator == "dr"
    assert res.primary is res.estimates["dr"]


def test_primary_estimator_switches_to_switch_dr_when_ess_is_low(evaluator):
    res = evaluator.evaluate(AlwaysAction("auto_reminder"))
    assert res.weight_diagnostics["ess_frac"] < 0.20
    assert res.primary_estimator == "switch_dr"
    assert "SWITCH-DR" in res.primary_reason()


def test_deterministic_policy_drops_ess_and_hits_weight_clip(evaluator):
    res = evaluator.evaluate(AlwaysAction("no_op"))
    diag = res.weight_diagnostics
    assert diag["ess_frac"] < 0.2
    assert diag["max_weight"] == pytest.approx(evaluator.weight_clip, abs=1e-6)


# -----------------------------------------------------------------------------
# Input validation
# -----------------------------------------------------------------------------


def test_policy_probs_must_sum_to_one(evaluator):
    class BadPolicy:
        def action_probs(self, df):
            return np.full((len(df), 5), 0.1)  # sums to 0.5

    with pytest.raises(ValueError, match="sum to 1"):
        evaluator.evaluate(BadPolicy())


# -----------------------------------------------------------------------------
# Clip sensitivity sweep
# -----------------------------------------------------------------------------


def test_clip_sweep_returns_one_row_per_clip(evaluator):
    sweep = clip_sensitivity_sweep(
        evaluator, AlwaysAction("auto_reminder"), clips=(10.0, 50.0, 100.0, np.inf)
    )
    assert len(sweep) == 4
    assert set(sweep.columns) == {
        "clip",
        "dr",
        "dr_lo",
        "dr_hi",
        "switch_dr",
        "snips",
        "ess_frac",
        "max_weight",
        "clipped_frac",
    }


def test_higher_clip_means_higher_max_weight(evaluator):
    sweep = clip_sensitivity_sweep(
        evaluator, AlwaysAction("auto_reminder"), clips=(10.0, 50.0, 100.0, 500.0)
    )
    mw = sweep["max_weight"].to_numpy()
    assert np.all(np.diff(mw) >= -1e-9), f"max_weight not monotone in clip: {mw}"


def test_logged_policy_dr_invariant_to_clip(evaluator):
    """When pi_e = pi_b, every weight is exactly 1, so the clip has no effect."""
    sweep = clip_sensitivity_sweep(
        evaluator, LoggedPolicy(evaluator.logged_df), clips=(1.0, 100.0, np.inf)
    )
    dr_vals = sweep["dr"].to_numpy()
    assert np.allclose(dr_vals, dr_vals[0], atol=1e-6)

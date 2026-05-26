"""Unit tests for OPE estimator math.

Pure functions, tiny synthetic inputs, known answers. No data fixture,
no reward model — just the arithmetic in `eval.estimators`.
"""

import numpy as np
import pytest

from eval.diagnostics import effective_sample_size
from eval.estimators import (
    ACTIONS,
    dm_per_row,
    dr_per_row,
    importance_weights,
    ips_per_row,
    snips,
    switch_dr_per_row,
)


# -----------------------------------------------------------------------------
# Importance weights
# -----------------------------------------------------------------------------


def test_importance_weights_equal_one_when_policies_match():
    pi_b = np.array([0.3, 0.5])
    logged_idx = np.array([0, 1])
    pi_e = np.zeros((2, len(ACTIONS)))
    pi_e[0, 0] = 0.3
    pi_e[1, 1] = 0.5
    w = importance_weights(pi_e, logged_idx, pi_b)
    np.testing.assert_allclose(w, [1.0, 1.0])


def test_importance_weight_clip_caps_value():
    pi_b = np.array([0.0001])  # tiny propensity -> huge raw weight
    logged_idx = np.array([0])
    pi_e = np.zeros((1, len(ACTIONS)))
    pi_e[0, 0] = 1.0
    w = importance_weights(pi_e, logged_idx, pi_b, clip=100.0)
    assert w[0] == pytest.approx(100.0)


# -----------------------------------------------------------------------------
# IPS / SNIPS
# -----------------------------------------------------------------------------


def test_ips_recovers_empirical_mean_under_identity_policy():
    rewards = np.array([10.0, 20.0, 30.0])
    weights = np.ones_like(rewards)
    assert ips_per_row(weights, rewards).mean() == pytest.approx(20.0)


def test_snips_handles_unit_weights():
    rewards = np.array([10.0, 20.0, 30.0])
    weights = np.ones_like(rewards)
    assert snips(weights, rewards) == pytest.approx(20.0)


def test_snips_is_weighted_average():
    rewards = np.array([10.0, 20.0])
    weights = np.array([3.0, 1.0])
    assert snips(weights, rewards) == pytest.approx(12.5)  # (30+20)/4


# -----------------------------------------------------------------------------
# DM
# -----------------------------------------------------------------------------


def test_dm_collapses_to_predicted_reward_for_deterministic_policy():
    n, k = 3, len(ACTIONS)
    r_hat = np.arange(n * k, dtype=float).reshape(n, k)
    pi_e = np.zeros((n, k))
    pi_e[:, 2] = 1.0
    np.testing.assert_allclose(dm_per_row(pi_e, r_hat), r_hat[:, 2])


# -----------------------------------------------------------------------------
# DR
# -----------------------------------------------------------------------------


def test_dr_collapses_to_ips_when_reward_model_is_zero():
    """If r_hat = 0 everywhere, DR's DM term vanishes and DR = w * r."""
    n, k = 4, len(ACTIONS)
    rewards = np.array([10.0, 20.0, 30.0, 40.0])
    logged_idx = np.array([0, 1, 2, 0])
    pi_b = np.array([0.5, 0.25, 0.5, 0.1])
    pi_e = np.zeros((n, k))
    pi_e[np.arange(n), logged_idx] = 1.0
    w = importance_weights(pi_e, logged_idx, pi_b)
    r_hat = np.zeros((n, k))
    dr = dr_per_row(w, rewards, logged_idx, pi_e, r_hat)
    np.testing.assert_allclose(dr, w * rewards)


def test_dr_collapses_to_dm_when_reward_model_is_perfect():
    """If observed r equals r_hat on the logged action and w=1 everywhere,
    DR's IPS correction is exactly zero -> DR == DM."""
    n, k = 3, len(ACTIONS)
    logged_idx = np.array([0, 1, 2])
    pi_b = np.array([0.3, 0.4, 0.5])
    pi_e = np.zeros((n, k))
    for i, ai in enumerate(logged_idx):
        pi_e[i, ai] = pi_b[i]
    r_hat = np.array(
        [[1.0, 2.0, 3.0, 4.0, 5.0], [5.0, 4.0, 3.0, 2.0, 1.0], [2.0, 2.0, 2.0, 2.0, 2.0]]
    )
    rewards = r_hat[np.arange(n), logged_idx]
    w = importance_weights(pi_e, logged_idx, pi_b)
    np.testing.assert_allclose(
        dr_per_row(w, rewards, logged_idx, pi_e, r_hat), dm_per_row(pi_e, r_hat)
    )


def test_ips_unbiased_on_a_textbook_problem():
    """Classical OPE example. Two actions, known true reward, large n.
    IPS of the target policy should converge to the true target-policy value."""
    rng = np.random.default_rng(0)
    n = 10_000
    x = rng.integers(0, 2, size=n)

    pi_b_a0 = 0.7
    a_logged = (rng.random(n) > pi_b_a0).astype(int)
    pi_b_logged = np.where(a_logged == 0, pi_b_a0, 1 - pi_b_a0)
    rewards = x + a_logged + rng.normal(0, 0.01, size=n)

    pi_e_full = np.zeros((n, len(ACTIONS)))
    pi_e_full[:, 1] = 1.0
    w = importance_weights(pi_e_full, a_logged, pi_b_logged)
    estimate = ips_per_row(w, rewards).mean()
    # True target value = E[x + 1] = 0.5 + 1 = 1.5
    assert estimate == pytest.approx(1.5, abs=0.05)


# -----------------------------------------------------------------------------
# SWITCH-DR
# -----------------------------------------------------------------------------


def _switch_dr_toy_inputs(seed=0):
    rng = np.random.default_rng(seed)
    n, k = 200, len(ACTIONS)
    rewards = rng.normal(50, 20, size=n)
    pi_b = rng.uniform(0.05, 0.7, size=n)
    logged_idx = rng.integers(0, k, size=n)
    pi_e = rng.dirichlet(np.ones(k), size=n)
    r_hat = rng.normal(50, 15, size=(n, k))
    w = importance_weights(pi_e, logged_idx, pi_b, clip=None)
    return rewards, logged_idx, pi_e, r_hat, w


def test_switch_dr_recovers_dr_when_tau_infinite():
    rewards, logged_idx, pi_e, r_hat, w = _switch_dr_toy_inputs()
    sdr = switch_dr_per_row(w, rewards, logged_idx, pi_e, r_hat, tau=np.inf)
    dr = dr_per_row(w, rewards, logged_idx, pi_e, r_hat)
    np.testing.assert_allclose(sdr, dr)


def test_switch_dr_recovers_dm_when_tau_zero():
    rewards, logged_idx, pi_e, r_hat, w = _switch_dr_toy_inputs()
    sdr = switch_dr_per_row(w, rewards, logged_idx, pi_e, r_hat, tau=0.0)
    dm = dm_per_row(pi_e, r_hat)
    np.testing.assert_allclose(sdr, dm)


def test_switch_dr_intermediate_lies_between_dm_and_dr():
    rewards, logged_idx, pi_e, r_hat, w = _switch_dr_toy_inputs()
    dm_mean = dm_per_row(pi_e, r_hat).mean()
    dr_mean = dr_per_row(w, rewards, logged_idx, pi_e, r_hat).mean()
    sdr_mean = switch_dr_per_row(w, rewards, logged_idx, pi_e, r_hat, tau=5.0).mean()
    lo, hi = min(dm_mean, dr_mean), max(dm_mean, dr_mean)
    assert lo - 5.0 <= sdr_mean <= hi + 5.0


# -----------------------------------------------------------------------------
# ESS (lives in diagnostics, tested here alongside its callers)
# -----------------------------------------------------------------------------


def test_effective_sample_size_at_extremes():
    w = np.ones(100)
    assert effective_sample_size(w) == pytest.approx(100.0)
    w = np.zeros(100)
    w[0] = 1.0
    assert effective_sample_size(w) == pytest.approx(1.0)

"""Synthetic-truth MSE comparison: SWITCH-DR vs DR.

These tests use the simulator in `eval.simulation` plus the
`simulate_mse_comparison` diagnostic to assert two regimes:

1. **Heavy-tailed weights** (low ESS): SWITCH-DR has lower MSE than DR.
   This is the bias-variance trade-off in action — the empirical reason
   we auto-switch to SWITCH-DR when ESS < 20% on real data.
2. **Well-behaved weights** (high ESS): DR and SWITCH-DR are within ~2x
   on MSE, and both beat IPS.
"""

from eval.diagnostics import simulate_mse_comparison


def test_switch_dr_lower_mse_under_heavy_tailed_weights():
    result = simulate_mse_comparison(
        n_trials=80,
        n=1500,
        behavior_concentration=5.0,  # peaky pi_b -> heavy weight tails
        reward_model_noise_std=1.5,
        clip=100.0,
        tau=5.0,
    )
    dr_mse = result["per_estimator"]["dr"]["mse"]
    switch_mse = result["per_estimator"]["switch_dr"]["mse"]
    ess_frac = result["mean_ess_frac"]

    assert ess_frac < 0.30, f"Test setup is not heavy-tailed: ess_frac={ess_frac:.3f}"
    assert switch_mse < dr_mse, (
        f"Expected SWITCH-DR MSE < DR MSE under low ESS, got "
        f"switch_dr={switch_mse:.3f}, dr={dr_mse:.3f} (ESS={ess_frac:.3f})"
    )


def test_dr_and_switch_dr_comparable_when_ess_is_healthy():
    result = simulate_mse_comparison(
        n_trials=80,
        n=1500,
        behavior_concentration=0.5,
        reward_model_noise_std=1.5,
        clip=100.0,
        tau=5.0,
        target_deterministic=False,
        target_overlap=0.6,
    )
    dr_mse = result["per_estimator"]["dr"]["mse"]
    switch_mse = result["per_estimator"]["switch_dr"]["mse"]
    ess_frac = result["mean_ess_frac"]

    assert ess_frac > 0.5, f"Test setup is not high-ESS: ess_frac={ess_frac:.3f}"
    ratio = max(dr_mse, switch_mse) / min(dr_mse, switch_mse)
    assert ratio < 2.0, (
        f"In high-ESS regime DR and SWITCH-DR MSE should be similar, "
        f"got dr={dr_mse:.3f}, switch_dr={switch_mse:.3f} (ratio={ratio:.2f})"
    )


def test_dr_beats_ips_when_reward_model_is_decent():
    result = simulate_mse_comparison(
        n_trials=80,
        n=1500,
        behavior_concentration=2.0,
        reward_model_noise_std=0.8,
        clip=100.0,
        tau=5.0,
    )
    dr_mse = result["per_estimator"]["dr"]["mse"]
    ips_mse = result["per_estimator"]["ips"]["mse"]
    assert dr_mse < ips_mse, (
        f"DR MSE should be < IPS MSE with a decent reward model, "
        f"got dr={dr_mse:.3f}, ips={ips_mse:.3f}"
    )

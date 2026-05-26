"""Tests for the 4 candidate policies built on the retrained Q̂.

Brief requirement (INSTRUCTIONS.md §5): "data validation, evaluator math
sanity, one edge case." Those are covered in test_data_validation.py,
test_estimators.py, and the existing test_evaluator.py / test_policy.py.

This file adds:

  * Conformance checks for every candidate (shape, sum-to-one, mask
    compliance, decide() schema).
  * Behavioural checks specific to each candidate (defer logic, ε mass,
    margin override threshold, threshold rule logic).
  * Three edge cases (single-row df, all-no_contact df, all-dpd<30 df)
    that exercise constraint masking under degenerate inputs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval import OPEEvaluator
from eval.estimators import ACTIONS
from policy import (
    BehaviorAnchoredQHatPolicy,
    EpsilonGreedyQHatPolicy,
    HybridQHatPolicy,
    QHatPolicy,
    ThresholdQHatPolicy,
)

DATA = Path(__file__).resolve().parents[1] / "data" / "accounts.parquet"


@pytest.fixture(scope="module")
def evaluator():
    df = pd.read_parquet(DATA)
    return OPEEvaluator.fit(df, n_boot=100)


@pytest.fixture(scope="module")
def candidates(evaluator):
    rm, df = evaluator.reward_model, evaluator.logged_df
    return {
        "hybrid": HybridQHatPolicy(reward_model=rm, training_df=df),
        "eps_greedy": EpsilonGreedyQHatPolicy(reward_model=rm, training_df=df, epsilon=0.10),
        "behavior_anchored": BehaviorAnchoredQHatPolicy(reward_model=rm, training_df=df),
        "threshold": ThresholdQHatPolicy(reward_model=rm, training_df=df),
    }


# -----------------------------------------------------------------------------
# Conformance: every candidate is a valid Policy
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["hybrid", "eps_greedy", "behavior_anchored", "threshold"])
def test_candidate_action_probs_shape(candidates, evaluator, name):
    sample = evaluator.logged_df.head(50)
    probs = candidates[name].action_probs(sample)
    assert probs.shape == (50, len(ACTIONS))


@pytest.mark.parametrize("name", ["hybrid", "eps_greedy", "behavior_anchored", "threshold"])
def test_candidate_action_probs_sum_to_one(candidates, evaluator, name):
    sample = evaluator.logged_df.head(50)
    probs = candidates[name].action_probs(sample)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


@pytest.mark.parametrize("name", ["hybrid", "eps_greedy", "behavior_anchored", "threshold"])
def test_candidate_action_probs_non_negative(candidates, evaluator, name):
    sample = evaluator.logged_df.head(50)
    probs = candidates[name].action_probs(sample)
    assert (probs >= 0).all()


@pytest.mark.parametrize("name", ["hybrid", "eps_greedy", "behavior_anchored", "threshold"])
def test_candidate_decide_returns_required_columns(candidates, evaluator, name):
    sample = evaluator.logged_df.head(20)
    out = candidates[name].decide(sample)
    required = {"account_id", "decision_idx", "action", "propensity", "reason_codes"}
    assert required.issubset(set(out.columns))
    assert len(out) == 20


@pytest.mark.parametrize("name", ["hybrid", "eps_greedy", "behavior_anchored", "threshold"])
def test_candidate_decide_actions_always_in_menu(candidates, evaluator, name):
    sample = evaluator.logged_df.head(100)
    out = candidates[name].decide(sample)
    unknown = set(out["action"]) - set(ACTIONS)
    assert not unknown


# -----------------------------------------------------------------------------
# Constraint compliance under degenerate inputs (EDGE CASES)
# -----------------------------------------------------------------------------


def _build_synthetic_rows(no_contact_flag=False, dpd=30, n=5):
    """A few synthetic rows with all the columns the policy expects."""
    return pd.DataFrame(
        {
            "account_id": [f"SYN{i:03d}" for i in range(n)],
            "segment": ["prime"] * n,
            "balance_usd": [500.0] * n,
            "tenure_months": [12] * n,
            "prior_delinquencies_12m": [0] * n,
            "channel_preference": ["email"] * n,
            "tz_offset_hours": [-5] * n,
            "no_contact_flag": [no_contact_flag] * n,
            "decision_idx": [0] * n,
            "dpd_at_decision": [dpd] * n,
        }
    )


@pytest.mark.parametrize("name", ["hybrid", "eps_greedy", "behavior_anchored", "threshold"])
def test_candidate_respects_no_contact_flag(candidates, name):
    """EDGE: every row has no_contact_flag = True. No contact actions allowed."""
    df = _build_synthetic_rows(no_contact_flag=True, dpd=45)
    probs = candidates[name].action_probs(df)
    auto_idx = ACTIONS.index("auto_reminder")
    call_idx = ACTIONS.index("human_call")
    assert (probs[:, auto_idx] == 0).all(), f"{name} put mass on auto_reminder despite no_contact"
    assert (probs[:, call_idx] == 0).all(), f"{name} put mass on human_call despite no_contact"


@pytest.mark.parametrize("name", ["hybrid", "eps_greedy", "behavior_anchored", "threshold"])
def test_candidate_respects_min_dpd_for_settle(candidates, name):
    """EDGE: every row has dpd < 30. settle_50pct not allowed."""
    df = _build_synthetic_rows(no_contact_flag=False, dpd=15)
    probs = candidates[name].action_probs(df)
    settle_idx = ACTIONS.index("settle_50pct")
    assert (probs[:, settle_idx] == 0).all(), f"{name} put mass on settle_50pct despite dpd<30"


@pytest.mark.parametrize("name", ["hybrid", "eps_greedy", "behavior_anchored", "threshold"])
def test_candidate_works_on_single_row(candidates, evaluator, name):
    """EDGE: a 1-row df. No reshape crashes, returns a (1, 5) matrix."""
    one_row = evaluator.logged_df.iloc[[0]].reset_index(drop=True)
    probs = candidates[name].action_probs(one_row)
    assert probs.shape == (1, len(ACTIONS))
    assert probs.sum() == pytest.approx(1.0, abs=1e-5)


# -----------------------------------------------------------------------------
# HybridQHatPolicy — defers thin_file to LoggedPolicy
# -----------------------------------------------------------------------------


def test_hybrid_defers_thin_file_to_logged(candidates, evaluator):
    """thin_file rows should get the logged-action propensity placed on the
    logged action (LoggedPolicy behaviour), while non-thin_file rows should
    get Q̂-argmax mass."""
    df = evaluator.logged_df
    thin = df[df["segment"] == "thin_file"].head(10).reset_index(drop=True)
    probs = candidates["hybrid"].action_probs(thin)
    # LoggedPolicy puts the propensity on the logged action; the remainder
    # is spread uniformly. Check: the action with the largest probability
    # mass is the logged action OR (1-p)/(k-1) on each other action when
    # logged_action_propensity is less than 1/k.
    for i, (logged_action, p_b) in enumerate(zip(thin["logged_action"], thin["logged_action_propensity"])):
        logged_idx = ACTIONS.index(logged_action)
        if p_b > (1 - p_b) / (len(ACTIONS) - 1):
            assert probs[i].argmax() == logged_idx, (
                f"Hybrid did not put majority mass on logged action for thin_file row {i}"
            )


def test_hybrid_uses_qhat_for_non_thin_file(candidates, evaluator):
    """For a non-deferred segment, hybrid action_probs should match the
    plain QHatPolicy action_probs exactly."""
    df = evaluator.logged_df
    non_thin = df[df["segment"] != "thin_file"].head(10).reset_index(drop=True)
    hybrid_probs = candidates["hybrid"].action_probs(non_thin)
    qhat = QHatPolicy(
        reward_model=evaluator.reward_model, training_df=evaluator.logged_df
    )
    qhat_probs = qhat.action_probs(non_thin)
    np.testing.assert_allclose(hybrid_probs, qhat_probs)


# -----------------------------------------------------------------------------
# EpsilonGreedyQHatPolicy — every feasible action gets at least ε/k mass
# -----------------------------------------------------------------------------


def test_eps_greedy_assigns_minimum_mass_to_every_feasible_action(candidates, evaluator):
    """ε=0.10 → every feasible action receives at least 0.10/k_feasible mass.

    Uses the policy's own feasibility mask (which now includes frequency
    caps based on the training history) — not the bare row-local mask —
    so the test stays consistent with what the policy actually treats as
    feasible.
    """
    sample = evaluator.logged_df.head(50)
    pol = candidates["eps_greedy"]
    probs = pol.action_probs(sample)
    mask = pol._qhat._feasibility_mask(sample)
    for i in range(len(sample)):
        n_feasible = int(mask[i].sum())
        if n_feasible == 0:
            continue  # all actions blocked — skip; this shouldn't normally happen
        min_mass_expected = pol.epsilon / n_feasible
        feasible_indices = np.where(mask[i])[0]
        feasible_probs = probs[i, feasible_indices]
        assert (feasible_probs >= min_mass_expected * 0.95).all(), (
            f"Row {i}: ε-greedy gave a feasible action less than ε/k_feasible mass. "
            f"Got {feasible_probs}, expected ≥ {min_mass_expected}"
        )


def test_eps_greedy_with_epsilon_zero_matches_qhat(evaluator):
    """ε=0 → behaves exactly like QHatPolicy (deterministic argmax)."""
    pol_eps0 = EpsilonGreedyQHatPolicy(
        reward_model=evaluator.reward_model,
        training_df=evaluator.logged_df,
        epsilon=0.0,
    )
    qhat = QHatPolicy(
        reward_model=evaluator.reward_model, training_df=evaluator.logged_df
    )
    sample = evaluator.logged_df.head(30)
    eps_argmax = pol_eps0.action_probs(sample).argmax(axis=1)
    qhat_argmax = qhat.action_probs(sample).argmax(axis=1)
    np.testing.assert_array_equal(eps_argmax, qhat_argmax)


# -----------------------------------------------------------------------------
# BehaviorAnchoredQHatPolicy — overrides only when Q̂ margin exceeds threshold
# -----------------------------------------------------------------------------


def test_behavior_anchored_defaults_to_logged_when_margin_is_small(evaluator):
    """With override_margin_usd=10^9, Q̂'s margin can never exceed the
    threshold, so the policy MUST pick the logged action on every row
    where the logged action is still feasible.

    Uses the policy's own feasibility mask (frequency caps included) so
    that rows where the logged action has been capped out are correctly
    excluded from the assertion.
    """
    pol = BehaviorAnchoredQHatPolicy(
        reward_model=evaluator.reward_model,
        training_df=evaluator.logged_df,
        override_margin_usd=1e9,
    )
    sample = evaluator.logged_df.head(30)
    probs = pol.action_probs(sample)
    argmax = probs.argmax(axis=1)
    logged_idx = np.array([ACTIONS.index(a) for a in sample["logged_action"]])
    feas = pol._qhat._feasibility_mask(sample)
    for i in range(len(sample)):
        if feas[i, logged_idx[i]]:
            assert argmax[i] == logged_idx[i], (
                f"Row {i}: BehaviorAnchored with huge margin didn't pick logged action"
            )


def test_behavior_anchored_overrides_when_margin_is_tiny(evaluator):
    """With override_margin_usd=0, ANY positive Q̂ improvement triggers an
    override — so the policy should match QHat-argmax on all rows."""
    pol = BehaviorAnchoredQHatPolicy(
        reward_model=evaluator.reward_model,
        training_df=evaluator.logged_df,
        override_margin_usd=0.0,
    )
    qhat = QHatPolicy(
        reward_model=evaluator.reward_model, training_df=evaluator.logged_df
    )
    sample = evaluator.logged_df.head(30)
    pol_argmax = pol.action_probs(sample).argmax(axis=1)
    qhat_argmax = qhat.action_probs(sample).argmax(axis=1)
    # They can disagree when Q̂'s argmax equals the logged action (margin = 0
    # which doesn't exceed the threshold) — we tolerate disagreement only
    # in that case.
    logged_idx = np.array([ACTIONS.index(a) for a in sample["logged_action"]])
    for i in range(len(sample)):
        if qhat_argmax[i] != logged_idx[i]:
            assert pol_argmax[i] == qhat_argmax[i], (
                f"Row {i}: BehaviorAnchored with 0 margin didn't override to QHat's pick"
            )


# -----------------------------------------------------------------------------
# ThresholdQHatPolicy — picks no_op below threshold, action above
# -----------------------------------------------------------------------------


def test_threshold_picks_no_op_when_no_action_exceeds_threshold(evaluator):
    """With huge thresholds, no action can ever exceed → policy always no_op."""
    pol = ThresholdQHatPolicy(
        reward_model=evaluator.reward_model,
        training_df=evaluator.logged_df,
        call_lift_threshold=1e9,
        auto_lift_threshold=1e9,
        plan_lift_threshold=1e9,
        settle_lift_threshold=1e9,
    )
    sample = evaluator.logged_df.head(30)
    decisions = pol.decide(sample)
    assert (decisions["action"] == "no_op").all()


def test_threshold_picks_call_when_lift_exceeds_threshold(evaluator):
    """With threshold=0 on call, picks human_call whenever Q̂(call) > Q̂(no_op)
    AND human_call is feasible."""
    pol = ThresholdQHatPolicy(
        reward_model=evaluator.reward_model,
        training_df=evaluator.logged_df,
        call_lift_threshold=0.0,
        auto_lift_threshold=1e9,
        plan_lift_threshold=1e9,
        settle_lift_threshold=1e9,
    )
    sample = evaluator.logged_df.head(50)
    qhat = QHatPolicy(reward_model=evaluator.reward_model, training_df=evaluator.logged_df)
    scores = qhat._score_actions(sample)
    no_op_idx = ACTIONS.index("no_op")
    call_idx = ACTIONS.index("human_call")
    from policy import feasible_action_mask
    mask = feasible_action_mask(sample)
    decisions = pol.decide(sample)
    for i in range(len(sample)):
        if mask[i, call_idx] and scores[i, call_idx] > scores[i, no_op_idx]:
            assert decisions.iloc[i]["action"] == "human_call", (
                f"Row {i}: threshold rule should have picked call"
            )


def test_threshold_reason_codes_carry_lift_over_no_op(evaluator):
    """Every reason code should include the lift_over_no_op term."""
    pol = ThresholdQHatPolicy(
        reward_model=evaluator.reward_model, training_df=evaluator.logged_df
    )
    sample = evaluator.logged_df.head(10)
    decisions = pol.decide(sample)
    for r in decisions["reason_codes"]:
        assert "lift_over_no_op=" in r


# -----------------------------------------------------------------------------
# All candidates round-trip through OPEEvaluator
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["hybrid", "eps_greedy", "behavior_anchored", "threshold"])
def test_candidate_is_valid_for_ope_evaluator(candidates, evaluator, name):
    """Every candidate must be evaluable by the OPE evaluator — that's the
    contract for being shippable."""
    res = evaluator.evaluate(candidates[name])
    assert {"ips", "snips", "dm", "dr", "switch_dr"} <= set(res.estimates.keys())
    # Primary should exist and be one of the 5 estimators.
    assert res.primary_estimator in res.estimates

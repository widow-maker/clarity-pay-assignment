"""Tests for the QHat policy + constraint enforcement."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval import OPEEvaluator
from eval.estimators import ACTIONS
from policy import ACTION_COSTS, QHatPolicy, feasible_action_mask
from policy.constraints import binding_constraints

DATA = Path(__file__).resolve().parents[1] / "data" / "accounts.parquet"
HOLDOUT = Path(__file__).resolve().parents[1] / "eval" / "holdout_accounts.parquet"


@pytest.fixture(scope="module")
def evaluator():
    df = pd.read_parquet(DATA)
    return OPEEvaluator.fit(df, n_boot=100)


@pytest.fixture(scope="module")
def qhat_policy(evaluator):
    return QHatPolicy(
        reward_model=evaluator.reward_model, training_df=evaluator.logged_df
    )


# -----------------------------------------------------------------------------
# Action menu
# -----------------------------------------------------------------------------


def test_action_costs_match_menu():
    assert ACTION_COSTS["no_op"] == 0.0
    assert ACTION_COSTS["auto_reminder"] == 0.10
    assert ACTION_COSTS["human_call"] == 7.50
    assert ACTION_COSTS["payment_plan"] == 2.00
    assert ACTION_COSTS["settle_50pct"] == 1.00


# -----------------------------------------------------------------------------
# Feasibility mask
# -----------------------------------------------------------------------------


def test_feasibility_blocks_contact_actions_on_no_contact_flag():
    df = pd.DataFrame(
        {
            "no_contact_flag": [True, False, True],
            "dpd_at_decision": [30, 30, 30],
        }
    )
    mask = feasible_action_mask(df)
    auto_idx = ACTIONS.index("auto_reminder")
    call_idx = ACTIONS.index("human_call")
    assert mask[0, auto_idx] == False  # noqa: E712
    assert mask[0, call_idx] == False
    assert mask[1, auto_idx] == True
    assert mask[1, call_idx] == True
    assert mask[2, auto_idx] == False
    # no_op should remain allowed always
    assert mask[:, ACTIONS.index("no_op")].all()


def test_feasibility_blocks_settle_when_dpd_under_30():
    df = pd.DataFrame(
        {
            "no_contact_flag": [False, False, False],
            "dpd_at_decision": [29, 30, 60],
        }
    )
    mask = feasible_action_mask(df)
    settle_idx = ACTIONS.index("settle_50pct")
    assert mask[0, settle_idx] == False  # dpd 29 < 30 -> blocked
    assert mask[1, settle_idx] == True   # dpd 30 -> exactly on the boundary
    assert mask[2, settle_idx] == True


def test_binding_constraints_emits_human_readable_strings():
    row = pd.Series({"no_contact_flag": True, "dpd_at_decision": 5})
    msgs = binding_constraints(row)
    assert any("no_contact_flag" in m for m in msgs)
    assert any("settle_50pct" in m for m in msgs)


# -----------------------------------------------------------------------------
# Strict-policy enforcement: FDCPA + frequency caps
# -----------------------------------------------------------------------------


def test_fdcpa_call_window_blocks_human_call_outside_business_hours():
    """When decision_hour_local is outside [8, 21), human_call is blocked."""
    from policy.constraints import feasible_action_mask

    df = pd.DataFrame(
        {
            "account_id": ["A1", "A2"],
            "segment": ["prime", "prime"],
            "balance_usd": [500.0, 500.0],
            "tenure_months": [12, 12],
            "prior_delinquencies_12m": [0, 0],
            "channel_preference": ["email", "email"],
            "tz_offset_hours": [-5, -5],
            "no_contact_flag": [False, False],
            "decision_idx": [0, 0],
            "dpd_at_decision": [45, 45],
        }
    )
    call_idx = ACTIONS.index("human_call")

    # 3 AM — outside window → call blocked
    mask = feasible_action_mask(df, decision_hour_local=3)
    assert not mask[:, call_idx].any()

    # 22 (10 PM) — outside window (end_hour=21) → call blocked
    mask = feasible_action_mask(df, decision_hour_local=22)
    assert not mask[:, call_idx].any()

    # 10 AM — inside window → call allowed
    mask = feasible_action_mask(df, decision_hour_local=10)
    assert mask[:, call_idx].all()

    # 20 (8 PM) — inside window (end_hour=21 is exclusive at 21) → call allowed
    mask = feasible_action_mask(df, decision_hour_local=20)
    assert mask[:, call_idx].all()


def test_frequency_cap_blocks_action_after_max_prior_occurrences():
    """A history with N occurrences of an action triggers the cap on the
    next decision for the same account."""
    from policy.constraints import (
        FREQUENCY_CAPS,
        compute_prior_action_counts,
        feasible_action_mask,
    )

    # Build a synthetic history with 3 auto_reminders on account A1
    history = pd.DataFrame(
        {
            "account_id": ["A1"] * 4,
            "decision_idx": [0, 1, 2, 3],
            "logged_action": ["auto_reminder", "auto_reminder", "auto_reminder", "no_op"],
        }
    )
    df = pd.DataFrame(
        {
            "account_id": ["A1"],
            "segment": ["prime"],
            "balance_usd": [500.0],
            "tenure_months": [12],
            "prior_delinquencies_12m": [0],
            "channel_preference": ["email"],
            "tz_offset_hours": [-5],
            "no_contact_flag": [False],
            "decision_idx": [4],
            "dpd_at_decision": [45],
        }
    )
    mask = feasible_action_mask(df, history_log=history)
    auto_idx = ACTIONS.index("auto_reminder")
    # 3 prior auto_reminders, cap = 3 → blocked
    assert FREQUENCY_CAPS["auto_reminder"] == 3
    assert not mask[0, auto_idx], "auto_reminder should be blocked after 3 prior"


def test_frequency_cap_settle_50pct_lifetime():
    """settle_50pct has cap = 1 → any prior settle blocks future settle."""
    from policy.constraints import feasible_action_mask

    history = pd.DataFrame(
        {
            "account_id": ["A1"] * 2,
            "decision_idx": [0, 1],
            "logged_action": ["settle_50pct", "no_op"],
        }
    )
    df = pd.DataFrame(
        {
            "account_id": ["A1"],
            "segment": ["prime"],
            "balance_usd": [500.0],
            "tenure_months": [12],
            "prior_delinquencies_12m": [0],
            "channel_preference": ["email"],
            "tz_offset_hours": [-5],
            "no_contact_flag": [False],
            "decision_idx": [2],
            "dpd_at_decision": [60],
        }
    )
    mask = feasible_action_mask(df, history_log=history)
    settle_idx = ACTIONS.index("settle_50pct")
    assert not mask[0, settle_idx]


def test_frequency_caps_do_not_fire_on_unrelated_account():
    """Cap should bind on account A1, not on A2 with no history."""
    from policy.constraints import feasible_action_mask

    history = pd.DataFrame(
        {
            "account_id": ["A1"] * 3,
            "decision_idx": [0, 1, 2],
            "logged_action": ["human_call", "human_call", "no_op"],
        }
    )
    df = pd.DataFrame(
        {
            "account_id": ["A1", "A2"],
            "segment": ["prime", "prime"],
            "balance_usd": [500.0, 500.0],
            "tenure_months": [12, 12],
            "prior_delinquencies_12m": [0, 0],
            "channel_preference": ["email", "email"],
            "tz_offset_hours": [-5, -5],
            "no_contact_flag": [False, False],
            "decision_idx": [3, 0],
            "dpd_at_decision": [45, 45],
        }
    )
    mask = feasible_action_mask(df, history_log=history)
    call_idx = ACTIONS.index("human_call")
    # A1 has 2 prior calls, cap = 2 → blocked
    assert not mask[0, call_idx]
    # A2 has no history → call allowed
    assert mask[1, call_idx]


def test_prior_action_counts_excludes_current_row():
    """For a row at decision_idx=k, the prior count should NOT include
    the row's own action."""
    from policy.constraints import compute_prior_action_counts

    history = pd.DataFrame(
        {
            "account_id": ["A1"] * 3,
            "decision_idx": [0, 1, 2],
            "logged_action": ["human_call", "human_call", "human_call"],
        }
    )
    counts = compute_prior_action_counts(history, action_col="logged_action")
    assert counts.loc[("A1", 0)]["human_call"] == 0  # first decision, no prior
    assert counts.loc[("A1", 1)]["human_call"] == 1  # one prior
    assert counts.loc[("A1", 2)]["human_call"] == 2  # two prior


def test_holdout_rows_unaffected_by_frequency_caps():
    """Holdout rows have decision_idx = 0 and don't appear in history_log
    → caps shouldn't fire, every action stays at its row-local feasibility."""
    from policy.constraints import feasible_action_mask

    history = pd.DataFrame(
        {
            "account_id": ["A1"] * 5,
            "decision_idx": list(range(5)),
            "logged_action": ["human_call"] * 5,  # would cap human_call for A1
        }
    )
    # Holdout-like row with a brand-new account_id
    df = pd.DataFrame(
        {
            "account_id": ["NEW_HOLDOUT_001"],
            "segment": ["prime"],
            "balance_usd": [500.0],
            "tenure_months": [12],
            "prior_delinquencies_12m": [0],
            "channel_preference": ["email"],
            "tz_offset_hours": [-5],
            "no_contact_flag": [False],
            "decision_idx": [0],
            "dpd_at_decision": [45],
        }
    )
    mask = feasible_action_mask(df, history_log=history)
    # Every non-row-local-blocked action should be allowed for new account
    assert mask[0, ACTIONS.index("human_call")]
    assert mask[0, ACTIONS.index("auto_reminder")]
    assert mask[0, ACTIONS.index("payment_plan")]
    assert mask[0, ACTIONS.index("settle_50pct")]


# -----------------------------------------------------------------------------
# QHatPolicy — interface conformance
# -----------------------------------------------------------------------------


def test_qhat_action_probs_shape(qhat_policy, evaluator):
    sample = evaluator.logged_df.head(50)
    probs = qhat_policy.action_probs(sample)
    assert probs.shape == (50, len(ACTIONS))


def test_qhat_action_probs_sum_to_one(qhat_policy, evaluator):
    sample = evaluator.logged_df.head(50)
    probs = qhat_policy.action_probs(sample)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_qhat_action_probs_zero_on_infeasible(qhat_policy, evaluator):
    # Find a row with no_contact_flag = True
    df = evaluator.logged_df
    no_contact_idx = df.index[df["no_contact_flag"]][:5]
    if len(no_contact_idx) == 0:
        pytest.skip("No no_contact rows in this sample")
    probs = qhat_policy.action_probs(df.loc[no_contact_idx])
    auto_idx = ACTIONS.index("auto_reminder")
    call_idx = ACTIONS.index("human_call")
    assert (probs[:, auto_idx] == 0).all()
    assert (probs[:, call_idx] == 0).all()


# -----------------------------------------------------------------------------
# decide()
# -----------------------------------------------------------------------------


def test_decide_returns_required_columns(qhat_policy, evaluator):
    sample = evaluator.logged_df.head(20)
    decisions = qhat_policy.decide(sample)
    required = {"account_id", "decision_idx", "action", "propensity", "reason_codes"}
    assert required.issubset(set(decisions.columns))
    assert len(decisions) == len(sample)


def test_decide_action_is_always_in_menu(qhat_policy, evaluator):
    sample = evaluator.logged_df.head(100)
    decisions = qhat_policy.decide(sample)
    unknown = set(decisions["action"]) - set(ACTIONS)
    assert not unknown


def test_decide_never_picks_infeasible_action(qhat_policy, evaluator):
    df = evaluator.logged_df
    # Take a mix: some with no_contact, some with dpd<30
    interesting = pd.concat(
        [
            df[df["no_contact_flag"]].head(20),
            df[df["dpd_at_decision"] < 30].head(20),
        ]
    ).reset_index(drop=True)
    decisions = qhat_policy.decide(interesting)
    # Join by (account_id, decision_idx) — same account has multiple decisions
    # with different DPDs, so account_id alone is not a unique key.
    joined = interesting.merge(
        decisions[["account_id", "decision_idx", "action"]],
        on=["account_id", "decision_idx"],
    )
    for _, row in joined.iterrows():
        if row["no_contact_flag"]:
            assert row["action"] not in ("auto_reminder", "human_call"), (
                f"no_contact violation: account={row['account_id']} "
                f"decision_idx={row['decision_idx']} action={row['action']}"
            )
        if row["dpd_at_decision"] < 30:
            assert row["action"] != "settle_50pct", (
                f"settle on dpd<30 violation: account={row['account_id']} "
                f"decision_idx={row['decision_idx']} dpd={row['dpd_at_decision']}"
            )


def test_decide_reason_codes_include_picked_and_score(qhat_policy, evaluator):
    sample = evaluator.logged_df.head(10)
    decisions = qhat_policy.decide(sample)
    for code in decisions["reason_codes"]:
        assert "picked=" in code
        assert "score=" in code


# -----------------------------------------------------------------------------
# OOF vs bagged routing
# -----------------------------------------------------------------------------


def test_holdout_rows_use_bagged_predictions(qhat_policy, evaluator):
    holdout = pd.read_parquet(HOLDOUT).head(20)
    # If any holdout row's (account_id, decision_idx) matched a training key
    # we'd have a contamination problem. They should all miss the train index.
    train_keys = set(qhat_policy._train_idx.keys())
    holdout_keys = set(zip(holdout["account_id"], holdout["decision_idx"]))
    assert not (train_keys & holdout_keys), (
        "Holdout (account, decision) overlaps the training set — that would "
        "contaminate the policy's scoring."
    )
    # The decision call should succeed without error.
    decisions = qhat_policy.decide(holdout)
    assert len(decisions) == 20


def test_logged_rows_use_oof_predictions(qhat_policy, evaluator):
    """For logged rows, the policy's scores should match the OOF matrix."""
    df = evaluator.logged_df.head(10)
    scores = qhat_policy._score_actions(df)
    oof = evaluator.reward_model.oof_predictions_all_actions[:10]
    np.testing.assert_allclose(scores, oof)


# -----------------------------------------------------------------------------
# Integration with OPE evaluator
# -----------------------------------------------------------------------------


def test_qhat_policy_is_valid_for_ope_evaluator(qhat_policy, evaluator):
    res = evaluator.evaluate(qhat_policy)
    # Just need it to run without raising and to return all 5 estimators.
    assert {"ips", "snips", "dm", "dr", "switch_dr"} <= set(res.estimates.keys())
    # Primary estimator should be SWITCH-DR because Q̂-argmax is deterministic-ish
    # and crashes ESS.
    assert res.weight_diagnostics["ess_frac"] < 0.20
    assert res.primary_estimator == "switch_dr"

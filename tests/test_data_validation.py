"""Data validation: the parquet files match the documented schema.

If these fail, every downstream component is suspect — fix the data first.
"""

from pathlib import Path

import pandas as pd
import pytest

from eval.estimators import ACTIONS

DATA = Path(__file__).resolve().parents[1] / "data" / "accounts.parquet"
HOLDOUT = Path(__file__).resolve().parents[1] / "eval" / "holdout_accounts.parquet"

REQUIRED_LOGGED_COLS = {
    "account_id",
    "segment",
    "balance_usd",
    "tenure_months",
    "prior_delinquencies_12m",
    "channel_preference",
    "tz_offset_hours",
    "no_contact_flag",
    "decision_idx",
    "dpd_at_decision",
    "logged_action",
    "logged_action_propensity",
    "gross_recovery_30d_usd",
    "action_cost_usd",
    "net_recovery_30d_usd",
}


@pytest.fixture(scope="module")
def logged():
    return pd.read_parquet(DATA)


@pytest.fixture(scope="module")
def holdout():
    return pd.read_parquet(HOLDOUT)


def test_logged_required_columns_present(logged):
    missing = REQUIRED_LOGGED_COLS - set(logged.columns)
    assert not missing, f"Missing columns in accounts.parquet: {missing}"


def test_logged_actions_are_in_menu(logged):
    unknown = set(logged["logged_action"].unique()) - set(ACTIONS)
    assert not unknown, f"Unknown actions in log: {unknown}"


def test_propensity_in_valid_range(logged):
    p = logged["logged_action_propensity"]
    assert (p > 0).all(), "Propensity must be strictly positive for IPS"
    assert (p <= 1).all(), "Propensity must be a probability"


def test_no_nulls_in_critical_fields(logged):
    critical = list(REQUIRED_LOGGED_COLS)
    assert not logged[critical].isna().any().any(), "NaNs in critical columns"


def test_net_recovery_matches_gross_minus_cost(logged):
    # Per data_dictionary.md: net = gross - cost. Allow tiny float slop.
    diff = (
        logged["net_recovery_30d_usd"]
        - (logged["gross_recovery_30d_usd"] - logged["action_cost_usd"])
    ).abs()
    assert diff.max() < 1e-6, f"net != gross - cost (max diff {diff.max()})"


def test_holdout_has_no_logged_columns(holdout):
    assert "logged_action" not in holdout.columns
    assert "logged_action_propensity" not in holdout.columns
    assert "net_recovery_30d_usd" not in holdout.columns


def test_holdout_features_match_logged(holdout, logged):
    feature_cols = {
        "account_id",
        "segment",
        "balance_usd",
        "tenure_months",
        "prior_delinquencies_12m",
        "channel_preference",
        "tz_offset_hours",
        "no_contact_flag",
        "decision_idx",
        "dpd_at_decision",
    }
    missing = feature_cols - set(holdout.columns)
    assert not missing, f"Holdout missing feature columns: {missing}"

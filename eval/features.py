"""Feature preprocessing for the reward model.

Builds a single design matrix (numpy float array) from the logged dataframe
plus an action column. Keeps things explicit — no sklearn ColumnTransformer
machinery — because the schema is small and stable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eval.estimators import ACTIONS

NUMERIC_COLS = [
    "balance_usd",
    "tenure_months",
    "prior_delinquencies_12m",
    "tz_offset_hours",
    "dpd_at_decision",
    "decision_idx",
]
SEGMENTS = ["thin_file", "prime", "near_prime", "subprime"]
CHANNELS = ["sms", "email", "phone"]


def _one_hot(values: pd.Series, categories: list[str]) -> np.ndarray:
    out = np.zeros((len(values), len(categories)), dtype=np.float32)
    idx = {c: i for i, c in enumerate(categories)}
    col = np.array([idx[v] for v in values], dtype=np.int64)
    out[np.arange(len(values)), col] = 1.0
    return out


def build_context_matrix(df: pd.DataFrame) -> np.ndarray:
    """Context features only — no action. Shape (n, d_ctx)."""
    numeric = df[NUMERIC_COLS].to_numpy(dtype=np.float32)
    seg = _one_hot(df["segment"], SEGMENTS)
    chan = _one_hot(df["channel_preference"], CHANNELS)
    no_contact = df["no_contact_flag"].to_numpy(dtype=np.float32).reshape(-1, 1)
    return np.hstack([numeric, seg, chan, no_contact])


def build_design_matrix(
    df: pd.DataFrame,
    action: pd.Series | np.ndarray,
    with_interactions: bool = False,
) -> np.ndarray:
    """Context + action one-hot, optionally extended with action × feature interactions.

    Without interactions: shape (n, d_ctx + 5).
    With interactions: appends action_a × {balance, dpd, segment_s} cross terms.
    The interactions force the tree to differentiate (action, feature) cells
    that it might not split into implicitly given ~625 rows per (action, segment).
    """
    ctx = build_context_matrix(df)
    if isinstance(action, np.ndarray):
        action = pd.Series(action)
    act_oh = _one_hot(action, ACTIONS)
    blocks = [ctx, act_oh]
    if with_interactions:
        blocks.append(_action_interactions(df, act_oh))
    return np.hstack(blocks)


def _action_interactions(df: pd.DataFrame, act_oh: np.ndarray) -> np.ndarray:
    """Build action × {balance, dpd, segment} interaction columns.

    For each action a:
        action_a × balance     = act_oh[:, a] * (balance - mean) / std
        action_a × dpd         = act_oh[:, a] * (dpd - mean) / std
        action_a × segment_s   = act_oh[:, a] * 1[segment == s]   for each segment

    Standardising balance and dpd keeps the values on the same scale as the
    one-hot columns so the tree's split thresholds aren't dominated by one
    column's natural range.
    """
    balance = df["balance_usd"].to_numpy(dtype=np.float32)
    dpd = df["dpd_at_decision"].to_numpy(dtype=np.float32)

    balance_z = (balance - 470.0) / 290.0
    dpd_z = (dpd - 26.0) / 14.0

    seg_oh = _one_hot(df["segment"], SEGMENTS)

    n = len(df)
    blocks = []
    for a_idx in range(len(ACTIONS)):
        ai = act_oh[:, a_idx]
        blocks.append((ai * balance_z).reshape(n, 1))
        blocks.append((ai * dpd_z).reshape(n, 1))
        for s_idx in range(len(SEGMENTS)):
            blocks.append((ai * seg_oh[:, s_idx]).reshape(n, 1))
    return np.hstack(blocks).astype(np.float32)


def feature_names(with_interactions: bool = False) -> list[str]:
    names = (
        list(NUMERIC_COLS)
        + [f"segment={s}" for s in SEGMENTS]
        + [f"channel={c}" for c in CHANNELS]
        + ["no_contact_flag"]
        + [f"action={a}" for a in ACTIONS]
    )
    if with_interactions:
        for a in ACTIONS:
            names.append(f"action={a}*balance_z")
            names.append(f"action={a}*dpd_z")
            for s in SEGMENTS:
                names.append(f"action={a}*segment={s}")
    return names

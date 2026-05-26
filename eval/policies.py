"""Policy interface and reference policies used by the OPE sanity tests.

A Policy maps a batch of contexts (features) to a distribution over actions.
Real candidate policies live in `policy/`; the ones here are baselines.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

from eval.estimators import ACTIONS


class Policy(Protocol):
    def action_probs(self, df: pd.DataFrame) -> np.ndarray:
        """Return (n, len(ACTIONS)) array; each row sums to 1."""
        ...


class LoggedPolicy:
    """Stand-in for pi_b: place the logged propensity on the logged action,
    distribute the remainder uniformly across the other actions.

    This is enough for the IPS sanity check (V_IPS recovers the empirical
    mean because per-row weight = 1). For DM/DR it's an approximation — we
    don't observe the full behavior-policy distribution over unchosen actions.
    """

    def __init__(self, logged_df: pd.DataFrame):
        self._df = logged_df.reset_index(drop=True)
        self._key_to_row = {
            (a, d): i
            for i, (a, d) in enumerate(zip(self._df["account_id"], self._df["decision_idx"]))
        }

    def action_probs(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        out = np.full((n, len(ACTIONS)), np.nan, dtype=np.float64)
        for i, (aid, didx) in enumerate(zip(df["account_id"], df["decision_idx"])):
            row_idx = self._key_to_row[(aid, didx)]
            logged_action = self._df["logged_action"].iloc[row_idx]
            p = float(self._df["logged_action_propensity"].iloc[row_idx])
            a_idx = ACTIONS.index(logged_action)
            remainder = (1.0 - p) / (len(ACTIONS) - 1)
            out[i, :] = remainder
            out[i, a_idx] = p
        return out


class AlwaysAction:
    """Deterministic baseline — useful for testing and as a sanity floor."""

    def __init__(self, action: str):
        if action not in ACTIONS:
            raise ValueError(f"Unknown action {action}")
        self.action = action
        self._a_idx = ACTIONS.index(action)

    def action_probs(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        out = np.zeros((n, len(ACTIONS)), dtype=np.float64)
        out[:, self._a_idx] = 1.0
        return out


class UniformRandomPolicy:
    def action_probs(self, df: pd.DataFrame) -> np.ndarray:
        return np.full((len(df), len(ACTIONS)), 1.0 / len(ACTIONS), dtype=np.float64)

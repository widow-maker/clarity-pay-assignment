"""Action feasibility + cost lookup, driven by `data/action_menu.json`.

We enforce **every constraint listed in the action menu** at the policy
layer, in increasing order of information requirements:

  Always enforced (row-local, no extra inputs needed)
    no_contact_flag = True   -> blocks auto_reminder, human_call
    dpd_at_decision < 30     -> blocks settle_50pct

  Enforced when `decision_hour_local` is supplied
    FDCPA call window (8 ≤ hour < 21 in local time) -> blocks human_call
    when outside the window. In production the orchestration layer supplies
    this at request time; for OPE on logged rows we cannot enforce it
    (no decision timestamp in the feature schema), so the historical
    policy is presumed to have observed it live.

  Enforced when `history_log` is supplied (a DataFrame of prior decisions)
    auto_reminder ≤ 3 prior   -> block (menu says "3 per 7 days")
    human_call    ≤ 2 prior   -> block (menu says "2 per 7 days")
    payment_plan  ≤ 1 prior   -> block (menu says "1 per 30 days")
    settle_50pct  ≤ 1 prior   -> block (menu says "1 per lifetime")

  Caveat on the frequency-cap windows: the logged data has no decision
  timestamps, only `decision_idx` (~ one decision every 6-8 weeks for this
  log). So we interpret "3 per 7 days" conservatively as "≤ 3 lifetime
  occurrences on this account" — strictly more restrictive than the real
  rule. In production with timestamps, the eligibility service applies
  the actual time windows. For the holdout submission (every row has
  decision_idx = 0), no row has any prior decisions and these caps are
  vacuously satisfied.

All five candidate policies in `policy/` pass their `training_df` as the
default `history_log` so that OPE evaluations on the log respect the
frequency caps. Override with `history_log=None` to disable the caps.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval.estimators import ACTIONS

ACTION_MENU_PATH = Path(__file__).resolve().parents[1] / "data" / "action_menu.json"

# Frequency caps from the action menu. Interpreted as "≤ N occurrences on
# this account, looking back through history_log" — see module docstring
# for the lifetime-vs-rolling-window caveat.
FREQUENCY_CAPS: dict[str, int] = {
    "auto_reminder": 3,
    "human_call": 2,
    "payment_plan": 1,
    "settle_50pct": 1,
}

# FDCPA call window — only applied to human_call when decision_hour_local
# is supplied.
FDCPA_START_HOUR = 8
FDCPA_END_HOUR = 21


def load_action_menu() -> dict:
    with open(ACTION_MENU_PATH) as f:
        return json.load(f)


_MENU = load_action_menu()
ACTION_COSTS: dict[str, float] = {a["name"]: a["cost_usd"] for a in _MENU["actions"]}


def compute_prior_action_counts(
    history_log: pd.DataFrame,
    action_col: str = "logged_action",
) -> pd.DataFrame:
    """For each (account_id, decision_idx) in history_log, count prior
    occurrences of each action on that account (excluding the row itself).

    Returns a DataFrame indexed by (account_id, decision_idx) with one
    column per action.
    """
    df = history_log[["account_id", "decision_idx", action_col]].copy()
    df = df.sort_values(["account_id", "decision_idx"]).reset_index(drop=True)

    out = pd.DataFrame(index=range(len(df)))
    for action in ACTIONS:
        is_act = (df[action_col] == action).astype(int)
        cum_inclusive = is_act.groupby(df["account_id"]).cumsum()
        # Subtract current to get count *before* this row.
        out[action] = (cum_inclusive - is_act).values

    out["account_id"] = df["account_id"].values
    out["decision_idx"] = df["decision_idx"].values
    return out.set_index(["account_id", "decision_idx"])


def feasible_action_mask(
    df: pd.DataFrame,
    history_log: pd.DataFrame | None = None,
    history_action_col: str = "logged_action",
    decision_hour_local: int | None = None,
    prior_counts_cache: dict | None = None,
) -> np.ndarray:
    """Boolean mask of allowed actions, shape (n_rows, len(ACTIONS)).

    Always enforced
    ---------------
    no_contact_flag = True   -> auto_reminder, human_call blocked
    dpd_at_decision < 30     -> settle_50pct blocked

    Optionally enforced
    -------------------
    decision_hour_local: int | None
        If supplied, blocks human_call when the hour is outside
        [FDCPA_START_HOUR, FDCPA_END_HOUR). If None, no FDCPA check.

    history_log: pd.DataFrame | None
        Prior decisions to use for frequency-cap enforcement. Must contain
        `account_id`, `decision_idx`, and `history_action_col` columns. If
        None (and no `prior_counts_cache` given), no frequency caps applied.

    prior_counts_cache: dict | None
        Output of `build_prior_action_counts_cache(history_log)`. Pass this
        if you're calling feasible_action_mask many times on the same
        history to avoid rebuilding the per-account groupby each call.
    """
    n = len(df)
    k = len(ACTIONS)
    mask = np.ones((n, k), dtype=bool)

    # --- Always-on row-local rules ---
    no_contact = df["no_contact_flag"].to_numpy()
    dpd = df["dpd_at_decision"].to_numpy()
    mask[no_contact, ACTIONS.index("auto_reminder")] = False
    mask[no_contact, ACTIONS.index("human_call")] = False
    mask[dpd < 30, ACTIONS.index("settle_50pct")] = False

    # --- FDCPA call window ---
    if decision_hour_local is not None:
        if not (FDCPA_START_HOUR <= int(decision_hour_local) < FDCPA_END_HOUR):
            mask[:, ACTIONS.index("human_call")] = False

    # --- Frequency caps from history ---
    if prior_counts_cache is None and history_log is not None:
        prior_counts_cache = build_prior_action_counts_cache(
            history_log, action_col=history_action_col
        )
    if prior_counts_cache is not None:
        for i, (aid, didx) in enumerate(zip(df["account_id"], df["decision_idx"])):
            counts = _prior_counts_for(prior_counts_cache, aid, int(didx))
            if counts is None:
                continue  # account has no history — no caps fire
            for action, cap in FREQUENCY_CAPS.items():
                if counts.get(action, 0) >= cap:
                    mask[i, ACTIONS.index(action)] = False

    return mask


def build_prior_action_counts_cache(
    history_log: pd.DataFrame,
    action_col: str = "logged_action",
) -> dict:
    """Build a per-account cache of action occurrences over a sorted history.

    Output: dict mapping `account_id -> list of (decision_idx, cumulative
    Counter dict)`. For any (account_id, target_decision_idx), the prior
    count is the cumulative Counter from the largest entry whose
    `decision_idx < target_decision_idx` (or zero counts if no such entry).

    Built once, used for every `feasible_action_mask` call against the same
    history.
    """
    cache: dict = {}
    for aid, group in history_log.groupby("account_id", sort=False):
        sorted_group = group.sort_values("decision_idx")
        cumulative: dict[str, int] = {a: 0 for a in ACTIONS}
        entries: list[tuple[int, dict[str, int]]] = []
        for didx, action in zip(sorted_group["decision_idx"], sorted_group[action_col]):
            # Snapshot BEFORE this decision is what should be visible to it.
            entries.append((int(didx), dict(cumulative)))
            if action in cumulative:
                cumulative[action] += 1
        # Final snapshot — represents history AFTER the last logged decision.
        # Used when the policy is asked about a NEW decision_idx beyond the log.
        entries.append((int(sorted_group["decision_idx"].max()) + 1, dict(cumulative)))
        cache[aid] = entries
    return cache


def _prior_counts_for(
    cache: dict, account_id: str, target_decision_idx: int
) -> dict | None:
    """Look up the snapshot of prior action counts for one (account, decision)."""
    entries = cache.get(account_id)
    if entries is None:
        return None
    # Find the snapshot whose decision_idx exactly matches; failing that,
    # use the latest entry whose decision_idx < target.
    best: dict | None = None
    for didx, snapshot in entries:
        if didx == target_decision_idx:
            return snapshot
        if didx < target_decision_idx:
            best = snapshot
        else:
            break
    return best


# Keep compute_prior_action_counts as an alias for backwards compatibility with
# any external callers (e.g. earlier tests).
def compute_prior_action_counts(
    history_log: pd.DataFrame, action_col: str = "logged_action"
) -> pd.DataFrame:
    """Return a (account_id, decision_idx)-indexed DataFrame of prior counts.

    Legacy helper — present so existing test imports keep working. The
    `feasible_action_mask` path uses `build_prior_action_counts_cache`
    internally because it handles new (off-history) decisions correctly.
    """
    rows = []
    cache = build_prior_action_counts_cache(history_log, action_col=action_col)
    for aid, entries in cache.items():
        for didx, snapshot in entries[:-1]:  # skip the synthetic "future" entry
            rows.append({"account_id": aid, "decision_idx": didx, **snapshot})
    return pd.DataFrame(rows).set_index(["account_id", "decision_idx"])


def binding_constraints(
    row: pd.Series,
    prior_counts: pd.Series | None = None,
    decision_hour_local: int | None = None,
) -> list[str]:
    """Human-readable explanation of which constraints fire on a single row.

    Used in reason codes for interpretability. `prior_counts` is the row of
    `compute_prior_action_counts` corresponding to this (account, decision)
    if available.
    """
    out: list[str] = []
    if bool(row["no_contact_flag"]):
        out.append("no_contact_flag=True -> contact actions blocked")
    if int(row["dpd_at_decision"]) < 30:
        out.append(f"dpd={int(row['dpd_at_decision'])}<30 -> settle_50pct blocked")
    if decision_hour_local is not None and not (
        FDCPA_START_HOUR <= int(decision_hour_local) < FDCPA_END_HOUR
    ):
        out.append(
            f"hour={int(decision_hour_local)} outside FDCPA "
            f"[{FDCPA_START_HOUR}, {FDCPA_END_HOUR}) -> human_call blocked"
        )
    if prior_counts is not None:
        for action, cap in FREQUENCY_CAPS.items():
            if int(prior_counts[action]) >= cap:
                out.append(
                    f"{action} prior count {int(prior_counts[action])} ≥ cap {cap} -> blocked"
                )
    return out

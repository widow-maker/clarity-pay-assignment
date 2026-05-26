"""Candidate Q̂-derived policies, beyond plain `QHatPolicy`.

Four operationally-distinct ways of using Q̂ for decisions:

    HybridQHatPolicy              segment-aware: Q̂-argmax on safe segments, defer otherwise
    EpsilonGreedyQHatPolicy       Q̂-argmax + exploration on a fraction of rows
    BehaviorAnchoredQHatPolicy    only override the logged action when Q̂ is confident
    ThresholdQHatPolicy           rule-based decisions extracted from Q̂

All conform to the same `Policy` protocol the `OPEEvaluator` accepts —
`action_probs(df) -> ndarray (n, len(ACTIONS))`. All respect the
row-local constraint mask. All emit reason codes on `decide()`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from eval.estimators import ACTIONS
from eval.policies import LoggedPolicy
from policy.constraints import binding_constraints, feasible_action_mask
from policy.qhat_policy import QHatPolicy


# -----------------------------------------------------------------------------
# Helpers shared across candidates
# -----------------------------------------------------------------------------


def _decision_dataframe(df, chosen_idx, probs, reason_codes) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "account_id": df["account_id"].values,
            "decision_idx": df["decision_idx"].values,
            "action": [ACTIONS[i] for i in chosen_idx],
            "propensity": probs[np.arange(len(df)), chosen_idx],
            "reason_codes": reason_codes,
        }
    )


# -----------------------------------------------------------------------------
# 1. Hybrid — segment-aware
# -----------------------------------------------------------------------------


@dataclass
class HybridQHatPolicy:
    """For rows in `defer_segments`, defer to the logged policy. Otherwise
    use plain Q̂-argmax.

    Operationally addresses the diagnostic finding that the policy can't
    show measurable lift on the deferred segment. The default carve-out
    is `thin_file` (15 % of population, near-zero measured lift).
    """

    reward_model: any
    training_df: pd.DataFrame
    defer_segments: tuple[str, ...] = ("thin_file",)
    softmax_temperature: float = 5.0

    _qhat: QHatPolicy = field(init=False)
    _logged: LoggedPolicy = field(init=False)

    def __post_init__(self):
        self.training_df = self.training_df.reset_index(drop=True)
        self._qhat = QHatPolicy(
            reward_model=self.reward_model,
            training_df=self.training_df,
            softmax_temperature=self.softmax_temperature,
        )
        self._logged = LoggedPolicy(self.training_df)

    def action_probs(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        defer_mask = df["segment"].isin(self.defer_segments).to_numpy()
        out = np.zeros((n, len(ACTIONS)), dtype=np.float64)
        if (~defer_mask).any():
            out[~defer_mask] = self._qhat.action_probs(df.iloc[~defer_mask])
        if defer_mask.any():
            out[defer_mask] = self._logged.action_probs(df.iloc[defer_mask])
        return out

    def decide(self, df: pd.DataFrame, deterministic: bool = True) -> pd.DataFrame:
        n = len(df)
        defer_mask = df["segment"].isin(self.defer_segments).to_numpy()

        chosen_idx = np.zeros(n, dtype=np.int64)
        reasons: list[str] = [""] * n

        if (~defer_mask).any():
            q_decisions = self._qhat.decide(df.iloc[~defer_mask], deterministic=deterministic)
            non_defer_idx = np.where(~defer_mask)[0]
            for i, (_, r) in zip(non_defer_idx, q_decisions.iterrows()):
                chosen_idx[i] = ACTIONS.index(r["action"])
                reasons[i] = f"hybrid=qhat | {r['reason_codes']}"

        if defer_mask.any():
            defer_idx = np.where(defer_mask)[0]
            sub_df = df.iloc[defer_idx]
            for j, i in enumerate(defer_idx):
                row = sub_df.iloc[j]
                logged_action = self.training_df.loc[
                    (self.training_df["account_id"] == row["account_id"])
                    & (self.training_df["decision_idx"] == row["decision_idx"]),
                    "logged_action",
                ]
                if len(logged_action) == 0:
                    # New row (e.g. holdout) — no historical action. Default to no_op.
                    action = "no_op"
                    reasons[i] = (
                        f"hybrid=defer_segment={row['segment']} | "
                        "logged action unknown (holdout row); defaulting to no_op"
                    )
                else:
                    action = logged_action.iloc[0]
                    reasons[i] = (
                        f"hybrid=defer_segment={row['segment']} | "
                        f"replaying logged_action={action}"
                    )
                chosen_idx[i] = ACTIONS.index(action)

        probs = self.action_probs(df)
        return _decision_dataframe(df, chosen_idx, probs, reasons)


# -----------------------------------------------------------------------------
# 2. ε-greedy
# -----------------------------------------------------------------------------


@dataclass
class EpsilonGreedyQHatPolicy:
    """With probability ε, sample uniformly over feasible actions; otherwise
    Q̂-argmax. Standard contextual-bandit exploration. Useful in production
    to close unobserved-confounder gaps by generating fresh counterfactual
    data on rarely-chosen actions over time.
    """

    reward_model: any
    training_df: pd.DataFrame
    epsilon: float = 0.10
    softmax_temperature: float = 5.0

    _qhat: QHatPolicy = field(init=False)

    def __post_init__(self):
        self._qhat = QHatPolicy(
            reward_model=self.reward_model,
            training_df=self.training_df,
            softmax_temperature=self.softmax_temperature,
        )

    def action_probs(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        k = len(ACTIONS)
        mask = self._qhat._feasibility_mask(df)

        # Argmax of Q̂ over feasible actions (deterministic)
        q_scores = self._qhat._score_actions(df)
        q_masked = np.where(mask, q_scores, -np.inf)
        argmax_idx = np.argmax(q_masked, axis=1)

        # Uniform over feasible actions for exploration
        n_feasible = mask.sum(axis=1, keepdims=True).clip(min=1)
        explore = np.where(mask, self.epsilon / n_feasible, 0.0)

        # Greedy mass on argmax
        out = explore.copy()
        out[np.arange(n), argmax_idx] += (1.0 - self.epsilon)

        # Renormalise (in case argmax slot was also assigned ε / n_feasible)
        out = out / out.sum(axis=1, keepdims=True)
        return out

    def decide(self, df: pd.DataFrame, deterministic: bool = True) -> pd.DataFrame:
        probs = self.action_probs(df)
        if deterministic:
            chosen_idx = np.argmax(probs, axis=1)
        else:
            rng = np.random.default_rng(42)
            chosen_idx = np.array([rng.choice(len(ACTIONS), p=probs[i]) for i in range(len(df))])
        mask = self._qhat._feasibility_mask(df)
        reasons = []
        for i, ai in enumerate(chosen_idx):
            row = df.iloc[i]
            cons = binding_constraints(row)
            cons_str = (" | constraints[" + " | ".join(cons) + "]") if cons else ""
            reasons.append(
                f"epsilon_greedy=picked={ACTIONS[ai]} | epsilon={self.epsilon} | "
                f"feasible={int(mask[i].sum())}{cons_str}"
            )
        return _decision_dataframe(df, chosen_idx, probs, reasons)


# -----------------------------------------------------------------------------
# 3. Behavior-anchored — only override logged when Q̂ shows large margin
# -----------------------------------------------------------------------------


@dataclass
class BehaviorAnchoredQHatPolicy:
    """Defaults to the logged action. Overrides only when Q̂'s top action
    beats the logged action's Q̂ score by `override_margin_usd`.

    Operationally the most conservative — limits Q̂'s damage potential
    in production. For holdout rows (no logged action), falls back to
    plain Q̂-argmax.
    """

    reward_model: any
    training_df: pd.DataFrame
    override_margin_usd: float = 20.0
    softmax_temperature: float = 5.0

    _qhat: QHatPolicy = field(init=False)

    def __post_init__(self):
        self.training_df = self.training_df.reset_index(drop=True)
        self._qhat = QHatPolicy(
            reward_model=self.reward_model,
            training_df=self.training_df,
            softmax_temperature=self.softmax_temperature,
        )
        self._train_idx = self._qhat._train_idx

    def action_probs(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        scores = self._qhat._score_actions(df)
        mask = self._qhat._feasibility_mask(df)
        scores_masked = np.where(mask, scores, -np.inf)
        argmax_idx = np.argmax(scores_masked, axis=1)

        out = np.zeros((n, len(ACTIONS)), dtype=np.float64)
        for i in range(n):
            aid = df["account_id"].iloc[i]
            didx = df["decision_idx"].iloc[i]
            key = (aid, didx)
            if key in self._train_idx:
                logged = self.training_df["logged_action"].iloc[self._train_idx[key]]
                logged_action_idx = ACTIONS.index(logged)
                qhat_top = scores[i, argmax_idx[i]]
                qhat_logged = scores[i, logged_action_idx]
                if (qhat_top - qhat_logged) > self.override_margin_usd and mask[i, argmax_idx[i]]:
                    out[i, argmax_idx[i]] = 1.0
                elif mask[i, logged_action_idx]:
                    out[i, logged_action_idx] = 1.0
                else:
                    out[i, argmax_idx[i]] = 1.0
            else:
                # No anchor → plain Q̂-argmax.
                out[i, argmax_idx[i]] = 1.0

        # Tiny ε spread so OPE doesn't see zero propensities on alternatives.
        eps = 1e-3
        out = (1 - eps) * out + (eps / mask.sum(axis=1, keepdims=True).clip(min=1)) * mask
        out = out / out.sum(axis=1, keepdims=True)
        return out

    def decide(self, df: pd.DataFrame, deterministic: bool = True) -> pd.DataFrame:
        probs = self.action_probs(df)
        chosen_idx = np.argmax(probs, axis=1)
        scores = self._qhat._score_actions(df)
        reasons = []
        for i, ai in enumerate(chosen_idx):
            aid = df["account_id"].iloc[i]
            didx = df["decision_idx"].iloc[i]
            key = (aid, didx)
            if key in self._train_idx:
                logged = self.training_df["logged_action"].iloc[self._train_idx[key]]
                margin = scores[i, ai] - scores[i, ACTIONS.index(logged)]
                reasons.append(
                    f"behavior_anchored=picked={ACTIONS[ai]} | logged={logged} | "
                    f"margin_over_logged={margin:.2f} | override_threshold={self.override_margin_usd}"
                )
            else:
                reasons.append(
                    f"behavior_anchored=picked={ACTIONS[ai]} | "
                    "no logged anchor (holdout row); using Q̂-argmax"
                )
        return _decision_dataframe(df, chosen_idx, probs, reasons)


# -----------------------------------------------------------------------------
# 4. Threshold rule — auditable
# -----------------------------------------------------------------------------


@dataclass
class ThresholdQHatPolicy:
    """Auditable rule-based decisions derived from Q̂:

        if feasible(human_call) and (Q̂(call) - Q̂(no_op)) > call_lift_threshold:
            call
        elif feasible(auto_reminder) and (Q̂(auto) - Q̂(no_op)) > auto_lift_threshold:
            auto_reminder
        elif feasible(payment_plan) and Q̂(plan) - Q̂(no_op) > plan_lift_threshold:
            payment_plan
        elif feasible(settle_50pct) and Q̂(settle) - Q̂(no_op) > settle_lift_threshold:
            settle_50pct
        else:
            no_op

    Loses some lift (no Q̂-argmax magic), gains audit clarity — risk/legal
    can read the policy without reading the model.
    """

    reward_model: any
    training_df: pd.DataFrame
    call_lift_threshold: float = 15.0
    auto_lift_threshold: float = 5.0
    plan_lift_threshold: float = 10.0
    settle_lift_threshold: float = 10.0
    softmax_temperature: float = 5.0  # only used for OPE-compat propensity

    _qhat: QHatPolicy = field(init=False)

    def __post_init__(self):
        self._qhat = QHatPolicy(
            reward_model=self.reward_model,
            training_df=self.training_df,
            softmax_temperature=self.softmax_temperature,
        )

    def _pick_action_idx(self, scores_row, mask_row):
        no_op_score = scores_row[ACTIONS.index("no_op")]
        candidates = [
            ("human_call", self.call_lift_threshold),
            ("auto_reminder", self.auto_lift_threshold),
            ("payment_plan", self.plan_lift_threshold),
            ("settle_50pct", self.settle_lift_threshold),
        ]
        for action_name, thresh in candidates:
            idx = ACTIONS.index(action_name)
            if mask_row[idx] and (scores_row[idx] - no_op_score) > thresh:
                return idx
        return ACTIONS.index("no_op")

    def action_probs(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        scores = self._qhat._score_actions(df)
        mask = self._qhat._feasibility_mask(df)

        out = np.zeros((n, len(ACTIONS)), dtype=np.float64)
        for i in range(n):
            chosen = self._pick_action_idx(scores[i], mask[i])
            out[i, chosen] = 1.0

        eps = 1e-3
        out = (1 - eps) * out + (eps / mask.sum(axis=1, keepdims=True).clip(min=1)) * mask
        out = out / out.sum(axis=1, keepdims=True)
        return out

    def decide(self, df: pd.DataFrame, deterministic: bool = True) -> pd.DataFrame:
        scores = self._qhat._score_actions(df)
        mask = self._qhat._feasibility_mask(df)
        n = len(df)
        chosen_idx = np.zeros(n, dtype=np.int64)
        reasons = []
        for i in range(n):
            chosen_idx[i] = self._pick_action_idx(scores[i], mask[i])
            no_op_score = scores[i, ACTIONS.index("no_op")]
            chosen_score = scores[i, chosen_idx[i]]
            cons = binding_constraints(df.iloc[i])
            cons_str = (" | constraints[" + " | ".join(cons) + "]") if cons else ""
            reasons.append(
                f"threshold_rule=picked={ACTIONS[chosen_idx[i]]} | "
                f"score={chosen_score:.2f} | "
                f"lift_over_no_op={chosen_score - no_op_score:.2f}{cons_str}"
            )
        probs = self.action_probs(df)
        return _decision_dataframe(df, chosen_idx, probs, reasons)

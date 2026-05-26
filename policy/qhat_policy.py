"""Q̂-argmax policy with constraint masking, softmax propensity, and reason codes.

This is the candidate Next-Best-Action policy.

Scoring rule:
    score(x, a) = r̂(x, a)              # the cross-fitted reward model.
    Note: we do NOT subtract cost(a) because `net_recovery_30d_usd` is
    already net of action cost — subtracting again double-counts. This is
    a flagged trap from refer.md.

Action selection:
    For each row, mask infeasible actions, then take the argmax score for
    the deterministic decision, or softmax(score / τ) for the stochastic
    propensity needed by OPE.

Two scoring modes, automatic:
    - Rows whose (account_id, decision_idx) appear in the reward model's
      training set are scored with OUT-OF-FOLD predictions (the same
      predictions DR uses). This eliminates Q̂-into-itself contamination
      when the policy is evaluated via OPE on the training log.
    - Rows not in the training set (i.e. the holdout) are scored with the
      bagged average of all K fold models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from eval.estimators import ACTIONS
from eval.reward_model import CrossFitRewardModel
from policy.constraints import (
    binding_constraints,
    build_prior_action_counts_cache,
    feasible_action_mask,
)


@dataclass
class QHatPolicy:
    """Conforms to the eval.Policy protocol (`action_probs(df) -> ndarray`)."""

    reward_model: CrossFitRewardModel
    training_df: pd.DataFrame
    softmax_temperature: float = 5.0
    enforce_frequency_caps: bool = True
    _train_idx: dict = field(default_factory=dict, repr=False, init=False)
    _prior_counts: dict | None = field(default=None, repr=False, init=False)

    def __post_init__(self):
        self.training_df = self.training_df.reset_index(drop=True)
        self._train_idx = {
            (a, d): i
            for i, (a, d) in enumerate(
                zip(self.training_df["account_id"], self.training_df["decision_idx"])
            )
        }
        if self.enforce_frequency_caps:
            self._prior_counts = build_prior_action_counts_cache(
                self.training_df, action_col="logged_action"
            )

    def _feasibility_mask(self, df: pd.DataFrame) -> np.ndarray:
        return feasible_action_mask(
            df,
            prior_counts_cache=self._prior_counts,
        )

    # -------------------------------------------------------------------------
    # Internal: score every action for every row, OOF-or-bagged as appropriate.
    # -------------------------------------------------------------------------

    def _score_actions(self, df: pd.DataFrame) -> np.ndarray:
        """Returns (n, len(ACTIONS)) — predicted net recovery per action."""
        n = len(df)
        k = len(ACTIONS)
        scores = np.zeros((n, k), dtype=np.float64)

        in_train = np.zeros(n, dtype=bool)
        train_idx_arr = np.zeros(n, dtype=np.int64)
        for i, (aid, didx) in enumerate(zip(df["account_id"], df["decision_idx"])):
            key = (aid, didx)
            if key in self._train_idx:
                in_train[i] = True
                train_idx_arr[i] = self._train_idx[key]

        if in_train.any():
            oof = self.reward_model.oof_predictions_all_actions
            scores[in_train] = oof[train_idx_arr[in_train]]

        if (~in_train).any():
            new_df = df.iloc[~in_train].reset_index(drop=True)
            scores[~in_train] = self.reward_model.predict_all_actions(new_df)

        return scores

    # -------------------------------------------------------------------------
    # Public: stochastic action distribution (for OPE) and deterministic decide
    # -------------------------------------------------------------------------

    def action_probs(self, df: pd.DataFrame) -> np.ndarray:
        """Softmax over feasible actions, scaled by Q̂(x, a) / τ.

        Infeasible actions are masked to zero probability.
        """
        scores = self._score_actions(df)
        mask = self._feasibility_mask(df)

        scores_masked = np.where(mask, scores, -np.inf)
        # Numerically stable softmax.
        s = scores_masked / self.softmax_temperature
        s -= np.nanmax(s, axis=1, keepdims=True)
        exp = np.where(np.isinf(s), 0.0, np.exp(s))
        z = exp.sum(axis=1, keepdims=True)
        z = np.where(z == 0, 1.0, z)  # avoid div-by-0 if every action is infeasible
        return exp / z

    def decide(
        self,
        df: pd.DataFrame,
        deterministic: bool = True,
        seed: Optional[int] = 42,
    ) -> pd.DataFrame:
        """Pick one action per row + emit reason codes.

        Returns a DataFrame with columns:
            account_id, decision_idx, action, propensity, reason_codes

        `propensity` is the policy's probability of having chosen that
        action under its softmax. For deterministic mode this is the
        softmax probability of the argmax (not 1.0) — that matters for
        downstream OPE if anyone re-evaluates the submission.
        """
        scores = self._score_actions(df)
        mask = self._feasibility_mask(df)
        probs = self.action_probs(df)

        scores_masked = np.where(mask, scores, -np.inf)
        if deterministic:
            chosen_idx = np.argmax(scores_masked, axis=1)
        else:
            rng = np.random.default_rng(seed)
            chosen_idx = np.array(
                [rng.choice(len(ACTIONS), p=probs[i]) for i in range(len(df))]
            )

        chosen_actions = [ACTIONS[i] for i in chosen_idx]
        chosen_propensities = probs[np.arange(len(df)), chosen_idx]

        reason_codes = self._build_reason_codes(
            df=df.reset_index(drop=True),
            scores=scores,
            mask=mask,
            chosen_idx=chosen_idx,
        )

        return pd.DataFrame(
            {
                "account_id": df["account_id"].values,
                "decision_idx": df["decision_idx"].values,
                "action": chosen_actions,
                "propensity": chosen_propensities,
                "reason_codes": reason_codes,
            }
        )

    # -------------------------------------------------------------------------
    # Reason codes
    # -------------------------------------------------------------------------

    @staticmethod
    def _build_reason_codes(
        df: pd.DataFrame, scores: np.ndarray, mask: np.ndarray, chosen_idx: np.ndarray
    ) -> list[str]:
        out: list[str] = []
        for i, ai in enumerate(chosen_idx):
            row_scores = scores[i]
            row_mask = mask[i]
            codes = [f"picked={ACTIONS[ai]}", f"score={row_scores[ai]:.2f}"]

            blocked = [ACTIONS[j] for j in range(len(ACTIONS)) if not row_mask[j]]
            if blocked:
                codes.append("blocked=" + ",".join(blocked))

            constraint_explanations = binding_constraints(df.iloc[i])
            if constraint_explanations:
                codes.append("constraints[" + " | ".join(constraint_explanations) + "]")

            order = np.argsort(-np.where(row_mask, row_scores, -np.inf))
            if len(order) > 1 and row_mask[order[1]]:
                runner = ACTIONS[order[1]]
                margin = row_scores[ai] - row_scores[order[1]]
                codes.append(f"runner_up={runner};margin={margin:.2f}")

            out.append(" | ".join(codes))
        return out

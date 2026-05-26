"""Cross-fitted reward model for the Direct Method / Doubly Robust estimator.

Why cross-fit: in DR, the reward model r_hat(x, a) is used to score the same
rows it was trained on. If the model overfits, the IPS correction term doesn't
fully cancel the bias. K-fold cross-fitting (out-of-fold predictions) breaks
this dependence — every prediction comes from a model that didn't see the row.

We fold by account_id (GroupKFold), not by row, because the same account
appears in 3-7 rows and treating them as independent leaks information.

Refs: Chernozhukov et al. (2018), "Double/debiased machine learning".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from eval.estimators import ACTIONS
from eval.features import build_design_matrix


@dataclass
class CrossFitRewardModel:
    n_splits: int = 5
    random_state: int = 42
    max_iter: int = 200
    learning_rate: float = 0.05
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 20
    l2_regularization: float = 0.0
    # When True, train each fold with sample_weight = 1 / clip(propensity).
    # This makes the reward model learn E[r | x, a] (the counterfactual
    # quantity DR's correction needs) instead of the biased conditional
    # E[r | x, a, logged-policy-chose-a]. Standard fix for selection bias
    # in observational data — requires `logged_action_propensity` in df
    # and trusts those propensities as correctly calibrated.
    ips_weighted: bool = False
    propensity_floor: float = 0.01
    # When True, the design matrix includes action × {balance, dpd, segment}
    # interaction columns. Helps the tree differentiate (action, feature)
    # cells that thin per-cell data prevents it from finding implicitly.
    with_interactions: bool = False
    fold_models: list[HistGradientBoostingRegressor] = field(default_factory=list)
    fold_assignment: np.ndarray | None = None
    # Out-of-fold predictions on the training set, shape (n_train, len(ACTIONS))
    oof_predictions_all_actions: np.ndarray | None = None

    def fit(self, df: pd.DataFrame) -> "CrossFitRewardModel":
        """Train K models on logged data; cache out-of-fold predictions.

        df must contain feature columns, `account_id`, `logged_action`,
        `net_recovery_30d_usd`. If `ips_weighted` is True, also requires
        `logged_action_propensity`.
        """
        y = df["net_recovery_30d_usd"].to_numpy(dtype=np.float32)
        groups = df["account_id"].to_numpy()
        n = len(df)

        if self.ips_weighted:
            p = df["logged_action_propensity"].to_numpy(dtype=np.float64)
            ips_weights = (1.0 / np.clip(p, self.propensity_floor, 1.0)).astype(np.float32)
        else:
            ips_weights = None

        gkf = GroupKFold(n_splits=self.n_splits)
        fold_assignment = np.full(n, -1, dtype=np.int64)
        oof = np.zeros((n, len(ACTIONS)), dtype=np.float32)

        for fold, (train_idx, test_idx) in enumerate(gkf.split(df, y, groups=groups)):
            fold_assignment[test_idx] = fold
            X_train = build_design_matrix(
                df.iloc[train_idx],
                df["logged_action"].iloc[train_idx],
                with_interactions=self.with_interactions,
            )
            y_train = y[train_idx]

            model = HistGradientBoostingRegressor(
                max_iter=self.max_iter,
                learning_rate=self.learning_rate,
                max_leaf_nodes=self.max_leaf_nodes,
                min_samples_leaf=self.min_samples_leaf,
                l2_regularization=self.l2_regularization,
                random_state=self.random_state + fold,
            )
            if ips_weights is not None:
                model.fit(X_train, y_train, sample_weight=ips_weights[train_idx])
            else:
                model.fit(X_train, y_train)
            self.fold_models.append(model)

            # Score the held-out fold under every counterfactual action.
            held = df.iloc[test_idx]
            for a_idx, action in enumerate(ACTIONS):
                X_cf = build_design_matrix(
                    held, np.full(len(held), action), with_interactions=self.with_interactions
                )
                oof[test_idx, a_idx] = model.predict(X_cf)

        self.fold_assignment = fold_assignment
        self.oof_predictions_all_actions = oof
        return self

    def predict_all_actions(self, df: pd.DataFrame) -> np.ndarray:
        """Predict reward for every action on new (non-training) data.

        Averages all K fold models — a simple bagged predictor.
        Returns shape (n, len(ACTIONS)).
        """
        if not self.fold_models:
            raise RuntimeError("CrossFitRewardModel.fit must be called first.")
        n = len(df)
        out = np.zeros((n, len(ACTIONS)), dtype=np.float32)
        for a_idx, action in enumerate(ACTIONS):
            X = build_design_matrix(
                df, np.full(n, action), with_interactions=self.with_interactions
            )
            preds = np.mean([m.predict(X) for m in self.fold_models], axis=0)
            out[:, a_idx] = preds.astype(np.float32)
        return out

    def oof_predictions_for_logged_action(self, df: pd.DataFrame) -> np.ndarray:
        """r_hat(x_i, a_i_logged) using each row's out-of-fold model."""
        if self.oof_predictions_all_actions is None:
            raise RuntimeError("fit() must be called first.")
        action_idx = np.array([ACTIONS.index(a) for a in df["logged_action"]])
        return self.oof_predictions_all_actions[np.arange(len(df)), action_idx]

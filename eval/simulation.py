"""Synthetic OPE problem generator.

The *tool* used by `diagnostics.simulate_mse_comparison` to validate the
SWITCH-DR vs DR bias-variance trade-off claim. Kept in its own module so
the generator can be reused — for instance, to plot a learning curve, or
to stress-test new estimators added later.

A `SyntheticOPEProblem` is fully specified by its constructor arguments:

- Contexts: 2-d Gaussian.
- True reward: r*(x, a) = beta . x + gamma_a + Gaussian noise.
- Behavior policy: softmax over a random linear score in x;
  `behavior_concentration` scales the logits (higher = more peaked
  pi_b = smaller min propensity = heavier importance-weight tails).
- Target policy:
    * `target_deterministic=True` (default): argmax of a *different*
      random score function. Guarantees pi_e disagrees with pi_b on
      many rows, which is the maximally off-policy setting.
    * `target_deterministic=False`: softmax with `target_concentration`,
      blended with pi_b using `target_overlap` (0 = independent target,
      1 = pi_e == pi_b).
- Reward model: true mean + Gaussian noise of `reward_model_noise_std`.

`true_V` (the value to compute MSE against) is computed analytically:
the policy's expected reward under the *true* reward function.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from eval.estimators import ACTIONS


def _softmax(x: np.ndarray, axis: int) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


@dataclass
class SyntheticOPEProblem:
    n: int
    behavior_concentration: float
    reward_model_noise_std: float
    seed: int
    target_deterministic: bool = True
    target_concentration: float = 1.0
    target_overlap: float = 0.0

    def generate(self):
        rng = np.random.default_rng(self.seed)
        k = len(ACTIONS)
        d = 2

        x = rng.normal(0, 1, size=(self.n, d))

        beta = np.array([1.0, 0.5])
        gamma_true = np.array([0.0, 1.0, 2.0, 1.5, 0.5])
        true_mean = (x @ beta).reshape(-1, 1) + gamma_true.reshape(1, k)

        W_b = rng.normal(0, 1.0, size=(d, k))
        scores_b = self.behavior_concentration * (x @ W_b)
        pi_b_all = _softmax(scores_b, axis=1)

        cumprob = pi_b_all.cumsum(axis=1)
        u = rng.random(self.n)
        a_logged = (u[:, None] > cumprob[:, :-1]).sum(axis=1)
        pi_b_logged = pi_b_all[np.arange(self.n), a_logged]

        rewards = true_mean[np.arange(self.n), a_logged] + rng.normal(0, 1.0, size=self.n)

        if self.target_deterministic:
            W_e = rng.normal(0, 1.0, size=(d, k))
            pi_e_score = x @ W_e + gamma_true.reshape(1, k)
            a_target = pi_e_score.argmax(axis=1)
            pi_e_all = np.zeros((self.n, k))
            pi_e_all[np.arange(self.n), a_target] = 1.0
        else:
            W_e = rng.normal(0, 1.0, size=(d, k))
            scores_e = self.target_concentration * (x @ W_e)
            pi_e_indep = _softmax(scores_e, axis=1)
            pi_e_all = (
                self.target_overlap * pi_b_all
                + (1.0 - self.target_overlap) * pi_e_indep
            )

        r_hat_all = true_mean + rng.normal(0, self.reward_model_noise_std, size=true_mean.shape)
        true_V = float((pi_e_all * true_mean).sum(axis=1).mean())

        return {
            "x": x,
            "a_logged": a_logged,
            "pi_b_logged": pi_b_logged,
            "rewards": rewards,
            "pi_e_all": pi_e_all,
            "r_hat_all": r_hat_all,
            "true_V": true_V,
        }

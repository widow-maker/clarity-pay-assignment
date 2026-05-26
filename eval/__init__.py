"""Off-policy evaluation for the ClarityPay collections NBA policy.

Public surface:

    OPEEvaluator           — fit once on the log; call evaluate(policy)
    OPEResult              — dataclass returned by evaluate()
    Policy                 — Protocol any candidate policy must satisfy
    LoggedPolicy           — pi_b stand-in (for the required sanity check)
    ACTIONS                — the 5 action names, in canonical order

Diagnostics live in `eval.diagnostics`:

    clip_sensitivity_sweep      — sweep DR across weight-clip thresholds
    simulate_mse_comparison     — synthetic-truth bias/variance/MSE table
"""

from eval.estimators import ACTIONS
from eval.evaluator import OPEEvaluator, OPEResult
from eval.policies import LoggedPolicy, Policy

__all__ = ["ACTIONS", "OPEEvaluator", "OPEResult", "Policy", "LoggedPolicy"]

"""Candidate Next-Best-Action policy for the ClarityPay collections log.

Public API:
    QHatPolicy            — the headline candidate; argmax over Q̂(x, a)
    feasible_action_mask  — row-level feasibility (no_contact, dpd<30)
    ACTION_COSTS          — cost in USD per action, loaded from action_menu.json
"""

from policy.candidates import (
    BehaviorAnchoredQHatPolicy,
    EpsilonGreedyQHatPolicy,
    HybridQHatPolicy,
    ThresholdQHatPolicy,
)
from policy.constraints import ACTION_COSTS, feasible_action_mask
from policy.qhat_policy import QHatPolicy

__all__ = [
    "QHatPolicy",
    "HybridQHatPolicy",
    "EpsilonGreedyQHatPolicy",
    "BehaviorAnchoredQHatPolicy",
    "ThresholdQHatPolicy",
    "feasible_action_mask",
    "ACTION_COSTS",
]

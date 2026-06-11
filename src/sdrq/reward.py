"""Reward design sketch for M2 reward-guided post-training (NOT finalized).

This module is a working hypothesis, kept in code form so the design can be
read and discussed. The final reward form, the component weights, and whether
the accuracy gate survives ablation are all open questions for the M2 stage;
the planned training environment is verl with a GRPO-style trainer.

Sketch under consideration:

    R = R_acc
      + I_acc * (beta * R_ground + gamma * R_phys + delta * R_causal)
      - lambda * R_hallucination
      - mu * R_overlong

The indicator gate ``I_acc`` would only release grounding and physical/causal
reasoning rewards when the core damage judgment is correct, so the policy
cannot earn reasoning reward for fluently explaining a wrong diagnosis.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardComponents:
    """Per-sample reward inputs, each expected in [0, 1]."""

    accuracy: float
    grounding: float
    physical_reasoning: float
    causal_reasoning: float
    hallucination: float
    overlong: float


@dataclass(frozen=True)
class RewardWeights:
    """Placeholder weights for the sketch; values are NOT tuned or final."""

    beta_grounding: float = 0.4
    gamma_physical: float = 0.3
    delta_causal: float = 0.3
    lambda_hallucination: float = 0.5
    mu_overlong: float = 0.1


def grounded_physical_reward(
    components: RewardComponents,
    weights: RewardWeights = RewardWeights(),
) -> float:
    """Compute the sketched gated reward for one sampled report (draft)."""

    is_accurate = 1.0 if components.accuracy > 0.0 else 0.0
    positive_reasoning = is_accurate * (
        weights.beta_grounding * components.grounding
        + weights.gamma_physical * components.physical_reasoning
        + weights.delta_causal * components.causal_reasoning
    )
    penalties = (
        weights.lambda_hallucination * components.hallucination
        + weights.mu_overlong * components.overlong
    )
    return components.accuracy + positive_reasoning - penalties

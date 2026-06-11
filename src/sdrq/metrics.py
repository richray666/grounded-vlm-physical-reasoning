"""SDRQ metric computation.

SDRQ decomposes a generated diagnostic report into verifiable dimensions
instead of relying on surface text overlap:

- D1 detection accuracy (damage presence and type);
- D2 slot completeness (recall over required attributes);
- D3 slot correctness (precision over mentioned attributes);
- D4 faithfulness (1 - hallucination rate);
- D5 physical/causal reasoning quality (rubric score 0/1/2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class SlotScores:
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class SDRQScores:
    detection_score: float
    slot_precision: float
    slot_recall: float
    slot_f1: float
    faithfulness_score: float
    reasoning_score: float
    total: float


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def slot_prf(gold_slots: Iterable[str], predicted_slots: Iterable[str]) -> SlotScores:
    """Compute slot-level precision, recall, and F1.

    Slots should already be normalized (see :func:`sdrq.slots.parse_slots`).
    """

    gold = set(gold_slots)
    pred = set(predicted_slots)
    correct = len(gold & pred)

    precision = _safe_div(correct, len(pred))
    recall = _safe_div(correct, len(gold))
    f1 = _safe_div(2 * precision * recall, precision + recall)

    return SlotScores(precision=precision, recall=recall, f1=f1)


def hallucination_rate(num_unsupported_claims: int, num_claims: int) -> float:
    """Fraction of claims judged unsupported by the image."""

    if num_unsupported_claims < 0 or num_claims < 0:
        raise ValueError("claim counts must be non-negative")
    if num_unsupported_claims > num_claims:
        raise ValueError("unsupported claims cannot exceed total claims")
    return _safe_div(num_unsupported_claims, num_claims)


def compute_sdrq(
    *,
    detection_score: float,
    slot_scores: SlotScores,
    hallucination: float,
    reasoning_score_0_to_2: float,
) -> SDRQScores:
    """Aggregate the five SDRQ dimensions into a summary.

    The equal-weight total is a compact secondary summary; reports should
    still show each component separately, because different model stages
    (M0/M1/M2) are expected to improve different dimensions.
    """

    detection = _clamp01(detection_score)
    faithfulness = 1.0 - _clamp01(hallucination)
    reasoning = max(0.0, min(2.0, reasoning_score_0_to_2)) / 2.0
    components = [
        detection,
        slot_scores.recall,
        slot_scores.precision,
        faithfulness,
        reasoning,
    ]

    return SDRQScores(
        detection_score=detection,
        slot_precision=slot_scores.precision,
        slot_recall=slot_scores.recall,
        slot_f1=slot_scores.f1,
        faithfulness_score=faithfulness,
        reasoning_score=reasoning,
        total=sum(components) / len(components),
    )

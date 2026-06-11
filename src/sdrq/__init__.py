"""SDRQ: Structural Damage Report Quality (design draft).

Draft scoring helpers and a reward sketch for grounded physical reasoning
with multimodal LLMs. The protocol is under iteration and the reward form is
not finalized. Framework-free by design: standard library only.
"""

from .metrics import SDRQScores, SlotScores, compute_sdrq, hallucination_rate, slot_prf
from .reward import RewardComponents, RewardWeights, grounded_physical_reward
from .slots import SLOT_KEYS, normalize_slot, parse_slots

__all__ = [
    "SDRQScores",
    "SlotScores",
    "compute_sdrq",
    "hallucination_rate",
    "slot_prf",
    "RewardComponents",
    "RewardWeights",
    "grounded_physical_reward",
    "SLOT_KEYS",
    "normalize_slot",
    "parse_slots",
]

__version__ = "0.1.0"

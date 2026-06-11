"""Slot schema and normalization for structural damage reports.

A report is decomposed into ``key:value`` slots before scoring, e.g.
``damage_type:crack`` or ``severity:moderate``. Normalization keeps the
comparison in :func:`sdrq.metrics.slot_prf` insensitive to case, surrounding
whitespace, and value synonyms.
"""

from __future__ import annotations

from typing import Iterable

SLOT_KEYS: tuple[str, ...] = (
    "damage_present",
    "damage_type",
    "component_material",
    "location",
    "geometry",
    "extent",
    "severity",
    "cause_risk",
)

# Common surface-form synonyms collapsed to a canonical value. Extend as the
# gold annotation vocabulary grows.
_VALUE_ALIASES: dict[str, str] = {
    "cracks": "crack",
    "cracking": "crack",
    "fissure": "crack",
    "spall": "spalling",
    "rebar exposure": "exposed_rebar",
    "exposed rebar": "exposed_rebar",
    "corroded": "corrosion",
    "rust": "corrosion",
    "yes": "true",
    "no": "false",
    "none": "false",
    "medium": "moderate",
}


def normalize_slot(slot: str) -> str:
    """Normalize a single ``key:value`` slot string.

    Raises ``ValueError`` for slots without a ``key:value`` structure or with
    a key outside :data:`SLOT_KEYS`, so annotation errors fail loudly instead
    of silently deflating scores.
    """

    key, sep, value = slot.partition(":")
    if not sep or not value.strip():
        raise ValueError(f"slot must be 'key:value', got {slot!r}")

    key = key.strip().lower().replace(" ", "_")
    if key not in SLOT_KEYS:
        raise ValueError(f"unknown slot key {key!r}; expected one of {SLOT_KEYS}")

    value = value.strip().lower()
    value = _VALUE_ALIASES.get(value, value).replace(" ", "_")
    return f"{key}:{value}"


def parse_slots(slots: Iterable[str]) -> set[str]:
    """Normalize an iterable of slot strings into a comparable set."""

    return {normalize_slot(slot) for slot in slots}

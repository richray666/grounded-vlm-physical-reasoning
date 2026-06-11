import pytest

from sdrq import normalize_slot, parse_slots


def test_normalize_case_and_whitespace():
    assert normalize_slot("  Damage_Type : Crack ") == "damage_type:crack"


def test_normalize_value_aliases():
    assert normalize_slot("damage_type:cracks") == "damage_type:crack"
    assert normalize_slot("damage_type:exposed rebar") == "damage_type:exposed_rebar"
    assert normalize_slot("damage_present:yes") == "damage_present:true"
    assert normalize_slot("severity:medium") == "severity:moderate"


def test_unknown_key_raises():
    with pytest.raises(ValueError):
        normalize_slot("color:red")


def test_malformed_slot_raises():
    with pytest.raises(ValueError):
        normalize_slot("damage_type")
    with pytest.raises(ValueError):
        normalize_slot("damage_type:")


def test_parse_slots_deduplicates():
    slots = parse_slots(["damage_type:crack", "Damage_Type:Cracks"])
    assert slots == {"damage_type:crack"}

import pytest

from sdrq import compute_sdrq, hallucination_rate, slot_prf


def test_slot_prf_perfect_match():
    slots = {"damage_type:crack", "severity:moderate"}
    scores = slot_prf(slots, slots)
    assert scores.precision == 1.0
    assert scores.recall == 1.0
    assert scores.f1 == 1.0


def test_slot_prf_partial_overlap():
    gold = {"damage_present:true", "damage_type:crack", "severity:moderate"}
    pred = {"damage_present:true", "damage_type:crack", "location:center"}
    scores = slot_prf(gold, pred)
    assert scores.precision == pytest.approx(2 / 3)
    assert scores.recall == pytest.approx(2 / 3)
    assert scores.f1 == pytest.approx(2 / 3)


def test_slot_prf_empty_prediction():
    scores = slot_prf({"damage_type:crack"}, set())
    assert scores.precision == 0.0
    assert scores.recall == 0.0
    assert scores.f1 == 0.0


def test_hallucination_rate():
    assert hallucination_rate(1, 4) == 0.25
    assert hallucination_rate(0, 0) == 0.0


def test_hallucination_rate_rejects_invalid_counts():
    with pytest.raises(ValueError):
        hallucination_rate(5, 4)
    with pytest.raises(ValueError):
        hallucination_rate(-1, 4)


def test_compute_sdrq_components_and_total():
    gold = {"damage_present:true", "damage_type:crack", "severity:moderate"}
    pred = {"damage_present:true", "damage_type:crack", "location:center"}
    scores = compute_sdrq(
        detection_score=1.0,
        slot_scores=slot_prf(gold, pred),
        hallucination=0.25,
        reasoning_score_0_to_2=1.0,
    )
    assert scores.faithfulness_score == 0.75
    assert scores.reasoning_score == 0.5
    expected_total = (1.0 + 2 / 3 + 2 / 3 + 0.75 + 0.5) / 5
    assert scores.total == pytest.approx(expected_total)


def test_compute_sdrq_clamps_out_of_range_inputs():
    gold = {"damage_type:crack"}
    scores = compute_sdrq(
        detection_score=1.5,
        slot_scores=slot_prf(gold, gold),
        hallucination=2.0,
        reasoning_score_0_to_2=5.0,
    )
    assert scores.detection_score == 1.0
    assert scores.faithfulness_score == 0.0
    assert scores.reasoning_score == 1.0

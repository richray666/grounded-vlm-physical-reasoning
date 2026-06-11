#!/usr/bin/env python
"""Demo of the draft SDRQ scoring over annotated report records.

Input: a JSON list of evaluation records (see
``examples/example_eval_records.json``)::

    {
      "id": "sample_0001",
      "detection_score": 1.0,
      "gold_slots": ["damage_type:crack", ...],
      "pred_slots": ["damage_type:crack", ...],
      "num_claims": 4,
      "num_unsupported_claims": 1,
      "reasoning_score_0_to_2": 1
    }

Output: per-sample SDRQ dimensions and a corpus-level mean, printed as a
plain-text table.

Usage::

    python scripts/run_sdrq_eval.py examples/example_eval_records.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sdrq import compute_sdrq, hallucination_rate, parse_slots, slot_prf  # noqa: E402

COLUMNS = ("D1 detect", "D2 recall", "D3 precis", "D4 faith", "D5 reason", "total")


def evaluate_record(record: dict):
    slots = slot_prf(parse_slots(record["gold_slots"]), parse_slots(record["pred_slots"]))
    hallucination = hallucination_rate(
        record["num_unsupported_claims"], record["num_claims"]
    )
    return compute_sdrq(
        detection_score=record["detection_score"],
        slot_scores=slots,
        hallucination=hallucination,
        reasoning_score_0_to_2=record["reasoning_score_0_to_2"],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("records", type=Path, help="JSON file of evaluation records")
    args = parser.parse_args(argv)

    records = json.loads(args.records.read_text(encoding="utf-8"))
    if not records:
        print("no records to evaluate", file=sys.stderr)
        return 1

    scores = [(record.get("id", f"#{i}"), evaluate_record(record)) for i, record in enumerate(records)]

    id_width = max(len("sample"), *(len(sample_id) for sample_id, _ in scores))
    header = f"{'sample':<{id_width}}  " + "  ".join(f"{c:>9}" for c in COLUMNS)
    print(header)
    print("-" * len(header))

    rows = []
    for sample_id, s in scores:
        values = (
            s.detection_score,
            s.slot_recall,
            s.slot_precision,
            s.faithfulness_score,
            s.reasoning_score,
            s.total,
        )
        rows.append(values)
        print(f"{sample_id:<{id_width}}  " + "  ".join(f"{v:>9.3f}" for v in values))

    print("-" * len(header))
    means = [sum(col) / len(col) for col in zip(*rows)]
    print(f"{'mean':<{id_width}}  " + "  ".join(f"{v:>9.3f}" for v in means))
    return 0


if __name__ == "__main__":
    sys.exit(main())

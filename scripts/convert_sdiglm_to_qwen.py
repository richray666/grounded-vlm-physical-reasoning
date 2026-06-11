#!/usr/bin/env python
"""Convert SDIGLM/VisualGLM-style fine-tuning data to Qwen messages format.

Input: JSON or JSONL records in the VisualGLM fine-tuning schema::

    {"img": "images/0001.jpg", "prompt": "...", "label": "..."}

Output: a JSON list in the Qwen multimodal instruction schema (one image per
record by default; ``--prior-dir`` adds a segmentation-prior image as a second
visual channel for visual-CoT experiments)::

    {
      "id": "sample_0001",
      "images": ["images/0001.jpg"],
      "messages": [
        {"role": "user", "content": "<image> ..."},
        {"role": "assistant", "content": "..."}
      ]
    }

The converter is strict: records missing required fields are reported and the
conversion fails, so silent sample loss cannot happen.

Usage::

    python scripts/convert_sdiglm_to_qwen.py --input data/train.jsonl --output data/train_qwen.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REQUIRED_FIELDS = ("img", "prompt", "label")


def load_records(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list or JSONL file")
    return data


def convert_record(record: dict, index: int, prior_dir: Path | None) -> dict:
    missing = [field for field in REQUIRED_FIELDS if not record.get(field)]
    if missing:
        raise ValueError(f"record {index}: missing fields {missing}")

    images = [record["img"]]
    image_tokens = "<image>"
    if prior_dir is not None:
        prior_path = prior_dir / Path(record["img"]).name
        images.append(str(prior_path))
        image_tokens = "<image><image>"

    return {
        "id": record.get("id", f"sample_{index:06d}"),
        "images": images,
        "messages": [
            {"role": "user", "content": f"{image_tokens} {record['prompt']}".strip()},
            {"role": "assistant", "content": record["label"]},
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True, help="SDIGLM JSON/JSONL file")
    parser.add_argument("--output", type=Path, required=True, help="output Qwen-format JSON file")
    parser.add_argument(
        "--prior-dir",
        type=Path,
        default=None,
        help="directory of segmentation-prior images (same filenames); "
        "adds a second image per record for visual-CoT",
    )
    args = parser.parse_args(argv)

    records = load_records(args.input)
    converted = [convert_record(record, i, args.prior_dir) for i, record in enumerate(records)]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(converted, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"converted {len(converted)} / {len(records)} records -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

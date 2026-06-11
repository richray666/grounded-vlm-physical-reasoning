import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "convert_sdiglm_to_qwen.py"


def run_convert(tmp_path: Path, records, extra_args=()):
    src = tmp_path / "input.jsonl"
    dst = tmp_path / "output.json"
    src.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8"
    )
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--input", str(src), "--output", str(dst), *extra_args],
        capture_output=True,
        text=True,
    )
    return result, dst


def test_convert_basic_record(tmp_path):
    records = [{"img": "images/0001.jpg", "prompt": "Describe the damage.", "label": "A crack."}]
    result, dst = run_convert(tmp_path, records)
    assert result.returncode == 0, result.stderr

    converted = json.loads(dst.read_text(encoding="utf-8"))
    assert len(converted) == 1
    record = converted[0]
    assert record["images"] == ["images/0001.jpg"]
    assert record["messages"][0]["content"] == "<image> Describe the damage."
    assert record["messages"][1] == {"role": "assistant", "content": "A crack."}


def test_convert_with_prior_dir_adds_second_image(tmp_path):
    records = [{"img": "images/0001.jpg", "prompt": "p", "label": "l"}]
    result, dst = run_convert(tmp_path, records, extra_args=["--prior-dir", "priors"])
    assert result.returncode == 0, result.stderr

    record = json.loads(dst.read_text(encoding="utf-8"))[0]
    assert len(record["images"]) == 2
    assert record["messages"][0]["content"].startswith("<image><image>")


def test_convert_fails_loudly_on_missing_field(tmp_path):
    records = [{"img": "images/0001.jpg", "prompt": "p"}]  # no label
    result, _ = run_convert(tmp_path, records)
    assert result.returncode != 0
    assert "missing fields" in result.stderr

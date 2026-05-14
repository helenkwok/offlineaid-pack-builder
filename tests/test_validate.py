"""Tests for validate.py verbatim-grounding (PH07-04 / D-12)."""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.append(str(Path(__file__).parent.parent))

from validate import verbatim_grounded, validate_jsonl, load_corpus  # noqa: E402


@pytest.fixture
def temp_workdir(tmp_path):
    d = tmp_path / "work"
    d.mkdir()
    old_cwd = os.getcwd()
    os.chdir(str(d))
    yield d
    os.chdir(old_cwd)


def test_grounded_paraphrase_passes():
    corpus = (
        "If you receive a suspicious phone call, do not give personal "
        "or financial information to the caller. Hang up and verify the "
        "number on the official website."
    )
    output = "Do not give personal or financial information to a suspicious caller."
    assert verbatim_grounded(output, corpus, threshold=0.5) is True


def test_fabricated_output_fails():
    corpus = (
        "If you receive a suspicious phone call, do not give personal "
        "information. Hang up and verify the number."
    )
    output = "Aliens contacted me and demanded my passport for galactic clearance."
    assert verbatim_grounded(output, corpus, threshold=0.5) is False


def test_validate_jsonl_passes_english_only(temp_workdir):
    corpus_dir = temp_workdir / "extracted"
    corpus_dir.mkdir()
    (corpus_dir / "scams.md").write_text(
        "If you receive a suspicious call, do not give personal information.",
        encoding="utf-8",
    )
    jsonl = temp_workdir / "train_en.jsonl"
    records = [
        {"instruction": "Q", "input": "", "output": "Do not give personal information to a suspicious call.", "language": "en"},
        {"instruction": "Q", "input": "", "output": "中文输出", "language": "zh"},  # skipped (not en)
    ]
    jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
    result = validate_jsonl(jsonl, corpus_dir, threshold=0.4)
    assert result["passed"] == 1
    assert result["failed"] == 0
    assert result["total_en"] == 1  # zh record skipped


def test_validate_jsonl_flags_fabricated(temp_workdir):
    corpus_dir = temp_workdir / "extracted"
    corpus_dir.mkdir()
    (corpus_dir / "scams.md").write_text(
        "Standard scam advice: do not give personal information.",
        encoding="utf-8",
    )
    jsonl = temp_workdir / "train_en.jsonl"
    records = [
        {"instruction": "Q", "input": "", "output": "Aliens stole my wallet during the eclipse.", "language": "en"},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    result = validate_jsonl(jsonl, corpus_dir, threshold=0.5)
    assert result["passed"] == 0
    assert result["failed"] == 1
    assert result["fail_records"] == [0]

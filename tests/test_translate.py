import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.append(str(Path(__file__).parent.parent))


@pytest.fixture
def temp_workdir(tmp_path):
    d = tmp_path / "work"
    d.mkdir()
    old_cwd = os.getcwd()
    os.chdir(str(d))
    yield d
    os.chdir(old_cwd)


def _mock_openai_response(text: str):
    m = MagicMock()
    m.choices = [MagicMock()]
    m.choices[0].message.content = text
    return m


def test_translate_record_preserves_en_instruction_and_input(temp_workdir):
    """D-09 / Pitfall 5: only `output` is translated; instruction+input stay English."""
    from translate import translate_record  # noqa: WPS433
    sample = {
        "instruction": "What should I do if I receive a suspicious call?",
        "input": "The caller claims to be from the ATO.",
        "output": "Do not give personal or financial information over the phone.",
        "language": "en",
    }
    with patch("translate.client") as mock_client:
        mock_client.chat.completions.create.return_value = _mock_openai_response("不要在电话中提供个人或财务信息。")
        result = translate_record(sample, "zh")
    assert result["instruction"] == sample["instruction"]
    assert result["input"] == sample["input"]
    assert result["language"] == "zh"
    assert result["output"] == "不要在电话中提供个人或财务信息。"
    for key in ("instruction", "input", "output", "language"):
        assert key in result


def test_translate_record_calls_gemma4_26b(temp_workdir):
    """D-11: translation MUST call gemma4:26b (not strict, not ocr, not compiler)."""
    from translate import translate_record  # noqa: WPS433
    sample = {"instruction": "Q", "input": "", "output": "A", "language": "en"}
    with patch("translate.client") as mock_client:
        mock_client.chat.completions.create.return_value = _mock_openai_response("ا")
        translate_record(sample, "ar")
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "gemma4:26b"


def test_translate_file_emits_jsonl_with_language_field(temp_workdir):
    """PH07-02 / PH07-05: per-language JSONL has correct language tag on every record."""
    from translate import translate_file  # noqa: WPS433
    en_path = temp_workdir / "train_en.jsonl"
    zh_path = temp_workdir / "train_zh.jsonl"
    records = [
        {"instruction": "Q1", "input": "", "output": "A1", "language": "en"},
        {"instruction": "Q2", "input": "ctx", "output": "A2", "language": "en"},
    ]
    en_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records),
        encoding="utf-8",
    )
    with patch("translate.client") as mock_client:
        mock_client.chat.completions.create.return_value = _mock_openai_response("中文译文")
        translate_file(en_path, "zh", zh_path)
    out_records = [json.loads(line) for line in zh_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(out_records) == 2
    for r in out_records:
        assert r["language"] == "zh"
        assert r["output"] == "中文译文"


def test_merge_jsonl_combines_languages(temp_workdir):
    """PH07-03: merged multilingual JSONL contains records from every input language."""
    from translate import merge_jsonl  # noqa: WPS433
    en = temp_workdir / "train_en.jsonl"
    zh = temp_workdir / "train_zh.jsonl"
    ar = temp_workdir / "train_ar.jsonl"
    out = temp_workdir / "train_multilingual.jsonl"
    en.write_text(json.dumps({"instruction": "Q", "input": "", "output": "A", "language": "en"}, ensure_ascii=False), encoding="utf-8")
    zh.write_text(json.dumps({"instruction": "Q", "input": "", "output": "中", "language": "zh"}, ensure_ascii=False), encoding="utf-8")
    ar.write_text(json.dumps({"instruction": "Q", "input": "", "output": "ع", "language": "ar"}, ensure_ascii=False), encoding="utf-8")
    merge_jsonl([en, zh, ar], out)
    merged = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(merged) == 3
    assert {r["language"] for r in merged} == {"en", "zh", "ar"}


def test_jsonl_uses_ensure_ascii_false(temp_workdir):
    """Pitfall 6: CJK / Arabic codepoints survive round-trip; no \\uXXXX escapes in file."""
    from translate import translate_file  # noqa: WPS433
    en_path = temp_workdir / "train_en.jsonl"
    ar_path = temp_workdir / "train_ar.jsonl"
    en_path.write_text(
        json.dumps({"instruction": "Q", "input": "", "output": "A", "language": "en"}, ensure_ascii=False),
        encoding="utf-8",
    )
    with patch("translate.client") as mock_client:
        mock_client.chat.completions.create.return_value = _mock_openai_response("لا تقدم معلومات شخصية")
        translate_file(en_path, "ar", ar_path)
    raw = ar_path.read_text(encoding="utf-8")
    # ASCII-escaped Arabic would look like لا; verify raw codepoints are written.
    assert "\\u0644" not in raw
    assert "لا تقدم" in raw

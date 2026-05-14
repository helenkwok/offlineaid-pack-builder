import os
import pytest
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock
import sys

# Add the directory containing extract.py to sys.path
sys.path.append(str(Path(__file__).parent.parent))
from extract import main

@pytest.fixture
def temp_dir(tmp_path):
    d = tmp_path / "test_io"
    d.mkdir()
    return d

def test_extract_text_file_to_markdown(temp_dir):
    input_file = temp_dir / "test.txt"
    input_file.write_text("Scam warning", encoding="utf-8")
    
    output_dir = temp_dir / "output"
    
    with patch("sys.argv", ["extract.py", str(input_file), "--output-dir", str(output_dir)]):
        main()
    
    output_file = output_dir / "test.md"
    assert output_file.exists()
    assert output_file.read_text(encoding="utf-8") == "Scam warning\n"

def test_extract_directory(temp_dir):
    input_dir = temp_dir / "inputs"
    input_dir.mkdir()
    (input_dir / "file1.md").write_text("# Heading 1", encoding="utf-8")
    (input_dir / "file2.txt").write_text("Plain text", encoding="utf-8")
    
    output_dir = temp_dir / "output"
    
    with patch("sys.argv", ["extract.py", str(input_dir), "--output-dir", str(output_dir)]):
        main()
    
    assert (output_dir / "file1.md").exists()
    assert (output_dir / "file2.md").exists()
    assert (output_dir / "file1.md").read_text(encoding="utf-8") == "# Heading 1\n"
    assert (output_dir / "file2.md").read_text(encoding="utf-8") == "Plain text\n"

def test_extract_pdf_missing_extras(temp_dir, capsys):
    input_file = temp_dir / "test.pdf"
    input_file.write_text("%PDF-1.4 mock", encoding="utf-8")
    
    output_dir = temp_dir / "output"
    
    # Force ImportError by mocking fitz as None in sys.modules
    # We need to ensure extract.py re-imports it or hasn't imported it yet.
    # Since it's inside extract_pdf, it will try to import when called.
    with patch.dict("sys.modules", {"fitz": None}):
        with patch("sys.argv", ["extract.py", str(input_file), "--output-dir", str(output_dir)]):
            with pytest.raises(SystemExit) as cm:
                main()
            assert cm.value.code == 1
            captured = capsys.readouterr()
            assert "Install OCR extras" in captured.out

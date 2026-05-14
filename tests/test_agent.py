import pytest
import os
import sqlite3
import zipfile
import re
import inspect
from pathlib import Path
from unittest.mock import patch, MagicMock
from pydantic_ai.models.test import TestModel
from agent import (
    compiler_agent,
    run_pipeline,
    extract_chunks,
    translate_chunk,
    propose_geo_points,
    _validate_path,
    ChunkResult,
    TranslatedChunk,
    ProvenanceDict,
    GeoPoint,
    ValidationResult
)

@pytest.fixture
def temp_workdir(tmp_path):
    d = tmp_path / "work"
    d.mkdir()
    # Change to temp_workdir so path validation (relative to CWD) works easily
    old_cwd = os.getcwd()
    os.chdir(str(d))
    yield d
    os.chdir(old_cwd)

def test_run_pipeline_deterministic(temp_workdir):
    input_md = temp_workdir / "input.md"
    input_md.write_text("## AU Scam Preparedness\nReport scams to scamwatch.gov.au.\n\nReport office: -33.8, 151.2")
    output_zip = temp_workdir / "au-scams.oapack.zip"
    
    result = run_pipeline(
        input_path=str(input_md),
        output_path=str(output_zip),
        deterministic=True
    )
    
    assert result["status"] == "success"
    assert os.path.exists(output_zip)
    
    # Verify archive content
    with zipfile.ZipFile(output_zip, 'r') as zf:
        names = zf.namelist()
        db_name = [n for n in names if n.endswith(".db")][0]
        zf.extract(db_name, path=str(temp_workdir))
        db_path = temp_workdir / db_name
        
    conn = sqlite3.connect(str(db_path))
    # Verify chunks
    count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    assert count > 0
    # Verify geo points extracted via propose_geo_points in deterministic mode
    geo_count = conn.execute("SELECT COUNT(*) FROM geo_points").fetchone()[0]
    assert geo_count > 0
    conn.close()

def test_compiler_tool_contract():
    tool_functions = [
        extract_chunks,
        translate_chunk,
        __import__("agent").derive_provenance,
        propose_geo_points,
        __import__("agent").validate_pack,
    ]
    source = Path(__import__("agent").__file__).read_text(encoding="utf-8")

    assert source.count("@compiler_agent.tool_plain") == 5
    for fn in tool_functions:
        assert "pack_path" in inspect.signature(fn).parameters

def test_extract_chunks_logic(temp_workdir):
    from packager import init_pack
    pack_path = "chunks.db"
    init_pack(pack_path, name="chunks-pack")
    text = "## Section 1\nContent 1\n## Section 2\nContent 2"
    result = extract_chunks(text, pack_path, "test.md", "en")
    assert result["row_count"] == 2

    conn = sqlite3.connect(pack_path)
    rows = conn.execute("SELECT text, section FROM chunks ORDER BY id").fetchall()
    conn.close()
    assert rows == [("Content 1 Section 1", "Section 1"), ("Content 2 Section 2", "Section 2")]

def test_translate_chunk_uses_pack_scoped_contract(temp_workdir):
    from packager import init_pack
    pack_path = "translate.db"
    init_pack(pack_path, name="translate-pack")

    res = translate_chunk({"text": "Scam warning", "language": "en"}, "en-AU", pack_path)

    assert res["text"] == "Scam warning"
    assert res["language"] == "en-AU"
    assert res["original_text"] == "Scam warning"

def test_translate_chunk_calls_ollama(temp_workdir):
    from packager import init_pack
    init_pack("call_ollama.db", name="call-ollama")
    mock_resp = MagicMock()
    mock_resp.choices[0].message.content = "诈骗警告"
    with patch("agent._TRANSLATE_CLIENT") as mock_client:
        mock_client.chat.completions.create.return_value = mock_resp
        translate_chunk(
            {"text": "Scam warning", "language": "en", "source_file": "test.md", "section": "Intro"},
            "zh",
            "call_ollama.db",
        )
        mock_client.chat.completions.create.assert_called_once()
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "gemma4:26b"


def test_translate_chunk_writes_zh_layer(temp_workdir):
    from packager import init_pack
    init_pack("zh_layer.db", name="zh-layer")
    mock_resp = MagicMock()
    mock_resp.choices[0].message.content = "诈骗警告"
    with patch("agent._TRANSLATE_CLIENT") as mock_client:
        mock_client.chat.completions.create.return_value = mock_resp
        translate_chunk(
            {"text": "Scam warning", "language": "en", "source_file": "test.md", "section": "Intro"},
            "zh",
            "zh_layer.db",
        )
    conn = sqlite3.connect("zh_layer.db")
    zh_count = conn.execute("SELECT COUNT(*) FROM chunks WHERE source LIKE '%.zh'").fetchone()[0]
    conn.close()
    assert zh_count > 0


def test_translate_chunk_writes_ar_layer(temp_workdir):
    from packager import init_pack
    init_pack("ar_layer.db", name="ar-layer")
    mock_resp = MagicMock()
    mock_resp.choices[0].message.content = "تحذير احتيال"
    with patch("agent._TRANSLATE_CLIENT") as mock_client:
        mock_client.chat.completions.create.return_value = mock_resp
        translate_chunk(
            {"text": "Scam warning", "language": "en", "source_file": "test.md", "section": "Intro"},
            "ar",
            "ar_layer.db",
        )
    conn = sqlite3.connect("ar_layer.db")
    ar_count = conn.execute("SELECT COUNT(*) FROM chunks WHERE source LIKE '%.ar'").fetchone()[0]
    conn.close()
    assert ar_count > 0


def test_translate_chunk_no_layer_collision(temp_workdir):
    from packager import init_pack
    init_pack("collision.db", name="collision")
    # Pre-populate an EN layer via extract_chunks
    extract_chunks("## Intro\nScam warning text.\n", "collision.db", "test.md", "en")
    en_count_before = sqlite3.connect("collision.db").execute(
        "SELECT COUNT(*) FROM chunks WHERE source = 'test.md'"
    ).fetchone()[0]
    assert en_count_before > 0

    chunk = {"text": "Scam warning", "language": "en", "source_file": "test.md", "section": "Intro"}
    with patch("agent._TRANSLATE_CLIENT") as mock_client:
        mock_client.chat.completions.create.return_value.choices[0].message.content = "诈骗警告"
        translate_chunk(chunk, "zh", "collision.db")
        mock_client.chat.completions.create.return_value.choices[0].message.content = "تحذير احتيال"
        translate_chunk(chunk, "ar", "collision.db")

    conn = sqlite3.connect("collision.db")
    en_count_after = conn.execute("SELECT COUNT(*) FROM chunks WHERE source = 'test.md'").fetchone()[0]
    layer_names = [r[0] for r in conn.execute("SELECT name FROM layers").fetchall()]
    conn.close()
    assert en_count_after == en_count_before, "EN layer must NOT be deleted by translate_chunk"
    assert any(n.endswith(".zh") for n in layer_names), f"ZH layer missing: {layer_names}"
    assert any(n.endswith(".ar") for n in layer_names), f"AR layer missing: {layer_names}"


def test_fts_includes_translated_chunks(temp_workdir):
    from packager import init_pack, build_index
    init_pack("fts.db", name="fts")
    chunk = {"text": "Scam warning", "language": "en", "source_file": "test.md", "section": "Intro"}
    with patch("agent._TRANSLATE_CLIENT") as mock_client:
        mock_client.chat.completions.create.return_value.choices[0].message.content = "诈骗警告"
        translate_chunk(chunk, "zh", "fts.db")
    build_index("fts.db")
    conn = sqlite3.connect("fts.db")
    results = conn.execute(
        "SELECT c.text FROM fts_chunks f JOIN chunks c ON f.rowid = c.id WHERE fts_chunks MATCH ?",
        ("诈骗*",),
    ).fetchall()
    conn.close()
    assert len(results) > 0, "FTS5 must index translated chunks"


def test_path_validation():
    # Relative path should pass (we are in temp_workdir)
    assert _validate_path("test.db") == str(Path("test.db").resolve())
    # Outside path should fail
    with pytest.raises(ValueError, match="Path traversal detected"):
        _validate_path("/etc/passwd")

def test_path_validation_rejects_sibling_prefix(temp_workdir):
    sibling = temp_workdir.parent / f"{temp_workdir.name}_evil"
    sibling.mkdir()
    outside = sibling / "secret.txt"
    outside.write_text("secret", encoding="utf-8")

    with pytest.raises(ValueError, match="Path traversal detected"):
        _validate_path(str(outside))

def test_path_validation_rejects_symlink_escape(temp_workdir):
    outside = temp_workdir.parent / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    link = temp_workdir / "linked-secret.txt"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are not available on this filesystem")

    with pytest.raises(ValueError, match="Path traversal detected"):
        _validate_path(str(link))

def test_propose_geo_points_regex(temp_workdir):
    from packager import init_pack
    pack_path = "geo.db"
    init_pack(pack_path, name="geo-pack")
    
    text = "Find us at Hospital: -33.8, 151.2 and also Park: lat: -37.8, lon: 144.9"
    points = propose_geo_points(text, "AU", pack_path)
    
    assert len(points) == 2
    assert points[0]["name"] == "Hospital"
    assert points[0]["lat"] == -33.8
    assert points[1]["name"] == "Park"
    assert points[1]["lat"] == -37.8

def test_validate_pack_rejects_corrupt_archive(temp_workdir):
    from agent import validate_pack
    corrupt_zip = "corrupt.oapack.zip"
    with open(corrupt_zip, "w") as f:
        f.write("not a zip")
    
    res = validate_pack(corrupt_zip)
    assert res["valid"] is False
    assert "error" in res

def test_agent_override_with_test_model():
    with compiler_agent.override(model=TestModel()):
        assert True

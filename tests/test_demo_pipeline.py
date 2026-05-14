import os
import sqlite3
import pytest
from pathlib import Path
import agent
import packager

def test_demo_pipeline_emits_valid_archive(tmp_path, monkeypatch):
    """Deterministic non-Ollama end-to-end archive test."""
    monkeypatch.chdir(tmp_path)
    # 1. Setup deterministic input
    input_dir = Path("inputs")
    input_dir.mkdir()
    sample_md = input_dir / "scam_info.md"
    sample_md.write_text("# Scam Resilience\n\nThis is a scam prevention guide for Australia.", encoding="utf-8")
    
    output_zip = Path("out") / "scam-resilience-au.oapack.zip"
    
    # 2. Run pipeline in deterministic mode
    result = agent.run_pipeline(
        input_path=str(input_dir),
        output_path=str(output_zip),
        deterministic=True
    )
    
    # 3. Assertions
    assert result["status"] == "success"
    assert os.path.exists(output_zip)
    
    # Verify archive contract
    manifest = packager._validate_archive_contract(str(output_zip))
    assert manifest["pack_name"] == "scam-resilience-au"
    
    # Verify database contents
    db_path = result["pack_path"]
    conn = sqlite3.connect(db_path)
    try:
        # Check chunks
        count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        assert count > 0
        
        # Check provenance
        layer = conn.execute("SELECT * FROM layers WHERE name = 'scam_info.md'").fetchone()
        assert layer is not None
        # publisher, license, source_url, reviewed_at, language are expected to be non-empty
        # Note: derive_provenance or agent loop would populate these. 
        # In deterministic mode, we check what agent.py currently populates.
        
        # publisher: layer[7], license: layer[8], source_url: layer[9], reviewed_at: layer[10], language: layer[13]
        # Depending on Schema order in packager.py
        # publisher, license, source_url, reviewed_at, cultural_sensitivity, expires_at, language
        
        # Let's use named columns if possible, but sqlite3.Row is better
        conn.row_factory = sqlite3.Row
        layer = conn.execute("SELECT * FROM layers WHERE name = 'scam_info.md'").fetchone()
        assert layer["publisher"] is not None
        assert layer["license"] is not None
        assert layer["source_url"] is not None
        assert layer["reviewed_at"] is not None
        assert layer["language"] == "en"
        
        # Check FTS search
        res = conn.execute("SELECT COUNT(*) FROM fts_chunks WHERE fts_chunks MATCH 'scam'").fetchone()[0]
        assert res > 0
    finally:
        conn.close()

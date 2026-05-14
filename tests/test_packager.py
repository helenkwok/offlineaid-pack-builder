"""Tests for the offline pack builder (packager.py).

Covers: init, add-layer, add-geo, build-index, vectorise, info, query,
geo-query, build (manifest), and the pack spec contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import struct
import sys
import zipfile
from pathlib import Path

import pytest

# Add the repo root to the path so we can import the packager
PACKAGER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGER_DIR))

import packager


# ── Fixtures ─────────────────────────────────────────────────────────


@pytest.fixture
def tmp_pack(tmp_path):
    """Return a path for a temporary pack .db file."""
    return str(tmp_path / "test.db")


@pytest.fixture
def initialized_pack(tmp_pack):
    """Return an initialized empty pack."""
    args = argparse.Namespace(
        output=tmp_pack, name="test-pack", version="1.0.0",
        country="HK", scenario="unit tests", force=False,
    )
    packager.cmd_init(args)
    return tmp_pack


@pytest.fixture
def sample_json(tmp_path):
    """Write a sample JSON data file and return its path."""
    data = [
        {"name": "Queen Mary Hospital", "lat": 22.270, "lon": 114.131,
         "services": "A&E, surgery", "phone": "22554111"},
        {"name": "Princess Margaret Hospital", "lat": 22.340, "lon": 114.136,
         "services": "A&E, paediatrics", "phone": "29903111"},
        {"name": "Tuen Mun Hospital", "lat": 22.407, "lon": 113.977,
         "services": "A&E, oncology", "phone": "24685111"},
    ]
    path = tmp_path / "hospitals.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


@pytest.fixture
def sample_csv(tmp_path):
    """Write a sample CSV data file and return its path."""
    csv_text = "name,lat,lon,category\nShelter A,22.3,114.2,shelter\nShelter B,22.4,114.1,shelter\n"
    path = tmp_path / "shelters.csv"
    path.write_text(csv_text, encoding="utf-8")
    return str(path)


@pytest.fixture
def pack_with_data(initialized_pack, sample_json):
    """Return a pack with one layer of hospital data."""
    args = argparse.Namespace(
        pack=initialized_pack, name="hospitals", tier="static_reference",
        file=sample_json, format="json", description="Test hospitals",
        section="", from_stdin=False,
    )
    packager.cmd_add_layer(args)
    return initialized_pack


# ── Schema contract tests ────────────────────────────────────────────


class TestPackSpec:
    """Verify the .db contract: required and optional tables."""

    def test_required_tables_exist(self, initialized_pack):
        conn = sqlite3.connect(initialized_pack)
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table','view')"
        ).fetchall()}
        conn.close()
        assert "pack_metadata" in tables
        assert "chunks" in tables
        # fts_chunks is a virtual table
        vt = {r[0] for r in sqlite3.connect(initialized_pack).execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND sql LIKE '%virtual%'"
        ).fetchall()}
        # FTS5 virtual tables show up differently — just query it
        conn = sqlite3.connect(initialized_pack)
        conn.execute("SELECT * FROM fts_chunks LIMIT 0")  # should not raise
        conn.close()

    def test_optional_tables_exist(self, initialized_pack):
        conn = sqlite3.connect(initialized_pack)
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        conn.close()
        assert "chunk_vectors" in tables
        assert "geo_points" in tables
        assert "layers" in tables

    def test_chunk_vectors_no_model_column(self, initialized_pack):
        """chunk_vectors must NOT have model or dimensions columns."""
        conn = sqlite3.connect(initialized_pack)
        cols = [r[1] for r in conn.execute("PRAGMA table_info(chunk_vectors)").fetchall()]
        conn.close()
        assert "chunk_id" in cols
        assert "vector" in cols
        assert "model" not in cols
        assert "dimensions" not in cols

    def test_metadata_keys_after_init(self, initialized_pack):
        conn = sqlite3.connect(initialized_pack)
        meta = dict(conn.execute("SELECT key, value FROM pack_metadata").fetchall())
        conn.close()
        assert meta["name"] == "test-pack"
        assert meta["country"] == "HK"
        assert meta["builder_version"] == packager.BUILDER_VERSION
        # No vector keys until vectorise is run
        assert "has_vectors" not in meta


# ── Init tests ───────────────────────────────────────────────────────


class TestInit:

    def test_creates_db_file(self, tmp_pack):
        args = argparse.Namespace(
            output=tmp_pack, name="my-pack", version="2.0.0",
            country="AU", scenario="bushfire", force=False,
        )
        packager.cmd_init(args)
        assert os.path.exists(tmp_pack)

    def test_refuses_overwrite_without_force(self, initialized_pack):
        args = argparse.Namespace(
            output=initialized_pack, name="dup", version="1.0.0",
            country="", scenario="", force=False,
        )
        with pytest.raises(SystemExit):
            packager.cmd_init(args)

    def test_force_overwrite(self, initialized_pack):
        args = argparse.Namespace(
            output=initialized_pack, name="fresh", version="1.0.0",
            country="", scenario="", force=True,
        )
        packager.cmd_init(args)
        conn = sqlite3.connect(initialized_pack)
        meta = dict(conn.execute("SELECT key, value FROM pack_metadata").fetchall())
        conn.close()
        assert meta["name"] == "fresh"


# ── Add-layer tests ──────────────────────────────────────────────────


class TestAddLayer:

    def test_add_json_layer(self, initialized_pack, sample_json):
        args = argparse.Namespace(
            pack=initialized_pack, name="hospitals", tier="static_reference",
            file=sample_json, format="json", description="Hospitals",
            section="", from_stdin=False,
        )
        packager.cmd_add_layer(args)
        conn = sqlite3.connect(initialized_pack)
        count = conn.execute("SELECT COUNT(*) FROM chunks WHERE source='hospitals'").fetchone()[0]
        layer = conn.execute("SELECT row_count FROM layers WHERE name='hospitals'").fetchone()
        conn.close()
        assert count == 3
        assert layer[0] == 3

    def test_add_csv_layer(self, initialized_pack, sample_csv):
        args = argparse.Namespace(
            pack=initialized_pack, name="shelters", tier="static_reference",
            file=sample_csv, format="csv", description="Shelters",
            section="", from_stdin=False,
        )
        packager.cmd_add_layer(args)
        conn = sqlite3.connect(initialized_pack)
        count = conn.execute("SELECT COUNT(*) FROM chunks WHERE source='shelters'").fetchone()[0]
        conn.close()
        assert count == 2

    def test_chunks_have_tokens(self, pack_with_data):
        conn = sqlite3.connect(pack_with_data)
        tokens = conn.execute("SELECT tokens FROM chunks").fetchall()
        conn.close()
        assert all(t[0] > 0 for t in tokens)

    def test_chunks_store_json_data(self, pack_with_data):
        conn = sqlite3.connect(pack_with_data)
        row = conn.execute("SELECT data FROM chunks LIMIT 1").fetchone()
        conn.close()
        data = json.loads(row[0])
        assert "name" in data
        assert "lat" in data

    def test_add_layer_with_provenance(self, initialized_pack, sample_json):
        args = argparse.Namespace(
            pack=initialized_pack, name="hospitals", tier="static_reference",
            file=sample_json, format="json", description="Hospitals",
            section="", from_stdin=False,
            publisher="ACCC", license="CC-BY-4.0-AU",
            source_url="https://www.scamwatch.gov.au/example",
            reviewed_at="2026-04-28T00:00:00Z",
            cultural_sensitivity="none",
            expires_at="2027-04-28T00:00:00Z",
            language="en-AU",
        )
        packager.cmd_add_layer(args)
        conn = sqlite3.connect(initialized_pack)
        row = conn.execute(
            """SELECT publisher, license, source_url, reviewed_at,
                      cultural_sensitivity, expires_at, language
                 FROM layers WHERE name='hospitals'"""
        ).fetchone()
        conn.close()
        assert row == (
            "ACCC", "CC-BY-4.0-AU",
            "https://www.scamwatch.gov.au/example",
            "2026-04-28T00:00:00Z", "none",
            "2027-04-28T00:00:00Z", "en-AU",
        )

    def test_add_layer_without_provenance_stores_null(self, initialized_pack, sample_json):
        args = argparse.Namespace(
            pack=initialized_pack, name="shelters", tier="static_reference",
            file=sample_json, format="json", description="Shelters",
            section="", from_stdin=False,
        )
        packager.cmd_add_layer(args)
        conn = sqlite3.connect(initialized_pack)
        row = conn.execute(
            """SELECT publisher, license, source_url, reviewed_at,
                      cultural_sensitivity, expires_at, language
                 FROM layers WHERE name='shelters'"""
        ).fetchone()
        conn.close()
        assert row == (None, None, None, None, None, None, None)

    def test_rerun_add_layer_is_idempotent(self, initialized_pack, sample_json):
        args = argparse.Namespace(
            pack=initialized_pack, name="hospitals", tier="static_reference",
            file=sample_json, format="json", description="Hospitals",
            section="", from_stdin=False,
        )
        packager.cmd_add_layer(args)
        packager.cmd_add_layer(args)  # second run must not duplicate chunks
        conn = sqlite3.connect(initialized_pack)
        count = conn.execute("SELECT COUNT(*) FROM chunks WHERE source='hospitals'").fetchone()[0]
        conn.close()
        assert count == 3  # exactly 3, not 6

    def test_invalid_tier_rejected(self, initialized_pack, sample_json):
        args = argparse.Namespace(
            pack=initialized_pack, name="bad", tier="invalid_tier",
            file=sample_json, format="json", description="",
            section="", from_stdin=False,
        )
        with pytest.raises(SystemExit):
            packager.cmd_add_layer(args)


# ── Add-geo tests ────────────────────────────────────────────────────


class TestAddGeo:

    def test_extracts_geo_points(self, pack_with_data):
        args = argparse.Namespace(
            pack=pack_with_data, layer="hospitals",
            lat_field="lat", lon_field="lon", name_field="name",
            name_local_field=None, category="hospital",
        )
        packager.cmd_add_geo(args)
        conn = sqlite3.connect(pack_with_data)
        count = conn.execute("SELECT COUNT(*) FROM geo_points").fetchone()[0]
        conn.close()
        assert count == 3

    def test_geo_points_have_chunk_ids(self, pack_with_data):
        args = argparse.Namespace(
            pack=pack_with_data, layer="hospitals",
            lat_field="lat", lon_field="lon", name_field="name",
            name_local_field=None, category="hospital",
        )
        packager.cmd_add_geo(args)
        conn = sqlite3.connect(pack_with_data)
        nulls = conn.execute("SELECT COUNT(*) FROM geo_points WHERE chunk_id IS NULL").fetchone()[0]
        conn.close()
        assert nulls == 0

    def test_missing_layer_fails(self, pack_with_data):
        args = argparse.Namespace(
            pack=pack_with_data, layer="nonexistent",
            lat_field="lat", lon_field="lon", name_field="name",
            name_local_field=None, category="x",
        )
        with pytest.raises(SystemExit):
            packager.cmd_add_geo(args)


# ── Build-index (FTS5) tests ────────────────────────────────────────


class TestBuildIndex:

    def test_fts_index_searchable(self, pack_with_data):
        packager.cmd_build_index(argparse.Namespace(pack=pack_with_data))
        conn = sqlite3.connect(pack_with_data)
        rows = conn.execute(
            "SELECT COUNT(*) FROM fts_chunks WHERE fts_chunks MATCH 'hospital'"
        ).fetchone()[0]
        conn.close()
        assert rows >= 1

    def test_fts_finds_specific_term(self, pack_with_data):
        packager.cmd_build_index(argparse.Namespace(pack=pack_with_data))
        conn = sqlite3.connect(pack_with_data)
        rows = conn.execute(
            "SELECT COUNT(*) FROM fts_chunks WHERE fts_chunks MATCH 'oncology'"
        ).fetchone()[0]
        conn.close()
        assert rows == 1

    def test_content_sync(self, pack_with_data):
        """fts_chunks is content-synced to chunks — no data duplication."""
        packager.cmd_build_index(argparse.Namespace(pack=pack_with_data))
        conn = sqlite3.connect(pack_with_data)
        # Content-synced FTS tables read from the content table
        row = conn.execute(
            "SELECT c.text FROM fts_chunks f JOIN chunks c ON c.id = f.rowid "
            "WHERE fts_chunks MATCH 'surgery' LIMIT 1"
        ).fetchone()
        conn.close()
        assert row is not None
        assert "surgery" in row[0].lower()


# ── Vectorise tests ──────────────────────────────────────────────────


class TestVectorise:

    def test_lsa_creates_vectors(self, pack_with_data):
        packager.cmd_build_index(argparse.Namespace(pack=pack_with_data))
        args = argparse.Namespace(
            pack=pack_with_data, method="lsa", dimensions=8,
            file=None, method_name=None,
        )
        packager.cmd_vectorise(args)
        conn = sqlite3.connect(pack_with_data)
        count = conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0]
        meta = dict(conn.execute("SELECT key, value FROM pack_metadata").fetchall())
        conn.close()
        assert count == 3
        assert meta["has_vectors"] == "true"
        assert "tfidf-svd" in meta["vector_method"]
        assert int(meta["vector_dimensions"]) > 0

    def test_vectors_are_float32_blobs(self, pack_with_data):
        packager.cmd_build_index(argparse.Namespace(pack=pack_with_data))
        packager.cmd_vectorise(argparse.Namespace(
            pack=pack_with_data, method="lsa", dimensions=8,
            file=None, method_name=None,
        ))
        conn = sqlite3.connect(pack_with_data)
        blob = conn.execute("SELECT vector FROM chunk_vectors LIMIT 1").fetchone()[0]
        conn.close()
        n = len(blob) // 4
        vec = list(struct.unpack(f"<{n}f", blob))
        assert len(vec) > 0
        assert all(isinstance(v, float) for v in vec)

    def test_file_import(self, pack_with_data, tmp_path):
        # Create pre-computed vectors JSON
        conn = sqlite3.connect(pack_with_data)
        chunk_ids = [r[0] for r in conn.execute("SELECT id FROM chunks").fetchall()]
        conn.close()

        vectors = [{"chunk_id": cid, "vector": [0.1 * i, 0.2 * i, 0.3 * i]}
                    for i, cid in enumerate(chunk_ids)]
        vec_file = tmp_path / "vectors.json"
        vec_file.write_text(json.dumps(vectors))

        args = argparse.Namespace(
            pack=pack_with_data, method="file", dimensions=3,
            file=str(vec_file), method_name="custom-lsa",
        )
        packager.cmd_vectorise(args)
        conn = sqlite3.connect(pack_with_data)
        count = conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0]
        meta = dict(conn.execute("SELECT key, value FROM pack_metadata").fetchall())
        conn.close()
        assert count == len(chunk_ids)
        assert meta["vector_method"] == "custom-lsa"
        assert meta["vector_dimensions"] == "3"

    def test_no_model_in_metadata(self, pack_with_data):
        """Verify no neural model reference anywhere in metadata."""
        packager.cmd_build_index(argparse.Namespace(pack=pack_with_data))
        packager.cmd_vectorise(argparse.Namespace(
            pack=pack_with_data, method="lsa", dimensions=8,
            file=None, method_name=None,
        ))
        conn = sqlite3.connect(pack_with_data)
        meta = dict(conn.execute("SELECT key, value FROM pack_metadata").fetchall())
        conn.close()
        assert "embedding_model" not in meta
        assert "has_embeddings" not in meta


# ── Query tests ──────────────────────────────────────────────────────


class TestQuery:

    def test_fts_query_returns_results(self, pack_with_data, capsys):
        packager.cmd_build_index(argparse.Namespace(pack=pack_with_data))
        capsys.readouterr()  # clear build-index output
        args = argparse.Namespace(
            pack=pack_with_data, search="hospital", layer=None,
            limit=10, vector=False, query_vector_file=None,
        )
        packager.cmd_query(args)
        output = capsys.readouterr().out
        results = json.loads(output)
        assert len(results) >= 1
        assert all("chunk_id" in r for r in results)

    def test_fts_query_special_chars_do_not_crash(self, pack_with_data, capsys):
        packager.cmd_build_index(argparse.Namespace(pack=pack_with_data))
        capsys.readouterr()
        # SMS phishing content: colon, quotes, parens — all FTS5 syntax chars
        args = argparse.Namespace(
            pack=pack_with_data,
            search='SMS: "click here" (urgent) NOT spam',
            layer=None, limit=10, vector=False, query_vector_file=None,
        )
        packager.cmd_query(args)  # must not raise sqlite3.OperationalError
        output = capsys.readouterr().out
        assert output  # either results or "No results found."

    def test_fts_query_filter_by_layer(self, pack_with_data, capsys):
        packager.cmd_build_index(argparse.Namespace(pack=pack_with_data))
        capsys.readouterr()  # clear build-index output
        args = argparse.Namespace(
            pack=pack_with_data, search="hospital", layer="hospitals",
            limit=10, vector=False, query_vector_file=None,
        )
        packager.cmd_query(args)
        output = capsys.readouterr().out
        results = json.loads(output)
        assert all(r["layer"] == "hospitals" for r in results)

    def test_no_results(self, pack_with_data, capsys):
        packager.cmd_build_index(argparse.Namespace(pack=pack_with_data))
        capsys.readouterr()  # clear
        args = argparse.Namespace(
            pack=pack_with_data, search="zzzznonexistent", layer=None,
            limit=10, vector=False, query_vector_file=None,
        )
        packager.cmd_query(args)
        output = capsys.readouterr().out
        assert "No results" in output


# ── Geo-query tests ──────────────────────────────────────────────────


class TestGeoQuery:

    def test_bbox_query(self, pack_with_data, capsys):
        packager.cmd_add_geo(argparse.Namespace(
            pack=pack_with_data, layer="hospitals",
            lat_field="lat", lon_field="lon", name_field="name",
            name_local_field=None, category="hospital",
        ))
        capsys.readouterr()  # clear add-geo output
        args = argparse.Namespace(
            pack=pack_with_data,
            south=22.0, north=23.0, west=113.0, east=115.0,
            layer=None, category=None, limit=50,
        )
        packager.cmd_geo_query(args)
        output = capsys.readouterr().out
        results = json.loads(output)
        assert len(results) == 3

    def test_bbox_filter_by_category(self, pack_with_data, capsys):
        packager.cmd_add_geo(argparse.Namespace(
            pack=pack_with_data, layer="hospitals",
            lat_field="lat", lon_field="lon", name_field="name",
            name_local_field=None, category="hospital",
        ))
        capsys.readouterr()  # clear add-geo output
        args = argparse.Namespace(
            pack=pack_with_data,
            south=22.0, north=23.0, west=113.0, east=115.0,
            layer=None, category="nonexistent", limit=50,
        )
        packager.cmd_geo_query(args)
        output = capsys.readouterr().out
        results = json.loads(output)
        assert len(results) == 0


# ── Build (manifest) tests ──────────────────────────────────────────


class TestBuild:

    def test_build_from_manifest(self, tmp_path, sample_json):
        manifest = {
            "name": "manifest-pack",
            "version": "1.0.0",
            "country": "HK",
            "scenario": "test build",
            "layers": [
                {
                    "name": "hospitals",
                    "tier": "static_reference",
                    "source": {"type": "file", "path": sample_json, "format": "json"},
                    "description": "Test hospitals",
                    "geo_fields": "lat,lon,name",
                },
                {
                    "name": "phrases",
                    "tier": "static_reference",
                    "source": {
                        "type": "inline",
                        "data": [
                            {"phrase_en": "Help", "phrase_local": "救命"},
                            {"phrase_en": "Hospital", "phrase_local": "醫院"},
                        ],
                    },
                    "description": "Emergency phrases",
                },
            ],
        }
        manifest_path = tmp_path / "manifest.json"
        manifest_path.write_text(json.dumps(manifest))
        output = str(tmp_path / "output.db")

        args = argparse.Namespace(
            manifest=str(manifest_path), output=output, force=False,
        )
        packager.cmd_build(args)

        conn = sqlite3.connect(output)
        chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        layers = conn.execute("SELECT COUNT(*) FROM layers").fetchone()[0]
        geo = conn.execute("SELECT COUNT(*) FROM geo_points").fetchone()[0]
        meta = dict(conn.execute("SELECT key, value FROM pack_metadata").fetchall())
        conn.close()

        assert chunks == 5  # 3 hospitals + 2 phrases
        assert layers == 2
        assert geo == 3
        assert meta["name"] == "manifest-pack"

    def test_build_threads_manifest_provenance_into_layers(self, tmp_path, sample_json):
        manifest = {
            "name": "provenance-pack",
            "version": "1.0.0",
            "country": "AU",
            "scenario": "scam resilience",
            "layers": [
                {
                    "name": "hospitals",
                    "tier": "static_reference",
                    "source": {"type": "file", "path": sample_json, "format": "json"},
                    "description": "Test hospitals",
                    "publisher": "ACCC",
                    "license": "CC-BY-4.0-AU",
                    "source_url": "https://www.scamwatch.gov.au/example",
                    "reviewed_at": "2026-04-28T00:00:00Z",
                    "cultural_sensitivity": "none",
                    "expires_at": "2027-04-28T00:00:00Z",
                    "language": "en-AU",
                },
            ],
        }
        manifest_path = tmp_path / "manifest.json"
        manifest_path.write_text(json.dumps(manifest))
        output = str(tmp_path / "output.db")
        packager.cmd_build(argparse.Namespace(
            manifest=str(manifest_path), output=output, force=False,
        ))
        conn = sqlite3.connect(output)
        row = conn.execute(
            """SELECT publisher, license, source_url, reviewed_at,
                      cultural_sensitivity, expires_at, language
                 FROM layers WHERE name='hospitals'"""
        ).fetchone()
        conn.close()
        assert row == (
            "ACCC", "CC-BY-4.0-AU",
            "https://www.scamwatch.gov.au/example",
            "2026-04-28T00:00:00Z", "none",
            "2027-04-28T00:00:00Z", "en-AU",
        )

    def test_build_with_archive_flag_creates_transport_archive(self, tmp_path, sample_json):
        manifest = {
            "name": "archived-pack",
            "version": "2.1.0",
            "country": "HK",
            "layers": [
                {
                    "name": "hospitals",
                    "tier": "static_reference",
                    "source": {"type": "file", "path": sample_json, "format": "json"},
                }
            ],
        }
        manifest_path = tmp_path / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        output = str(tmp_path / "archived-pack.db")

        packager.cmd_build(
            argparse.Namespace(
                manifest=str(manifest_path),
                output=output,
                archive=True,
                force=False,
            )
        )

        archive_path = tmp_path / "archived-pack.oapack.zip"
        assert os.path.exists(output)
        assert archive_path.exists()
        manifest_data = packager._validate_archive_contract(str(archive_path))
        assert manifest_data["pack_name"] == "archived-pack"
        assert manifest_data["db_filename"] == "archived-pack.db"

    def test_build_rejects_malformed_geo_fields_string(self, tmp_path, sample_json):
        manifest = {
            "name": "bad-geo-fields-pack",
            "layers": [
                {
                    "name": "hospitals",
                    "tier": "static_reference",
                    "source": {"type": "file", "path": sample_json, "format": "json"},
                    "geo_fields": "lat",
                }
            ],
        }
        manifest_path = tmp_path / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(ValueError, match="geo_fields string must include"):
            packager.cmd_build(
                argparse.Namespace(
                    manifest=str(manifest_path),
                    output=str(tmp_path / "bad.db"),
                    force=False,
                    archive=False,
                )
            )

    def test_build_restores_stdin_when_inline_layer_fails(self, tmp_path):
        manifest = {
            "name": "bad-inline-pack",
            "layers": [
                {
                    "name": "bad",
                    "tier": "invalid_tier",
                    "source": {"type": "inline", "data": [{"text": "hello"}]},
                }
            ],
        }
        manifest_path = tmp_path / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        old_stdin = sys.stdin

        with pytest.raises(SystemExit):
            packager.cmd_build(
                argparse.Namespace(
                    manifest=str(manifest_path),
                    output=str(tmp_path / "bad.db"),
                    force=False,
                    archive=False,
                )
            )

        assert sys.stdin is old_stdin


class TestArchive:

    def test_archive_contains_db_manifest_and_checksum(self, pack_with_data, tmp_path):
        archive_path = tmp_path / "test-pack.oapack.zip"

        packager.cmd_archive(
            argparse.Namespace(pack=pack_with_data, output=str(archive_path), force=False)
        )

        with zipfile.ZipFile(archive_path, "r") as zf:
            names = sorted(info.filename for info in zf.infolist() if not info.is_dir())
            assert names == [
                "manifest.json",
                "test.db",
                "test.db.sha256",
            ]

            manifest = json.loads(zf.read("manifest.json"))
            assert manifest["format_version"] == packager.ARCHIVE_FORMAT_VERSION
            assert manifest["artifact_type"] == packager.ARCHIVE_ARTIFACT_TYPE
            assert manifest["pack_name"] == "test-pack"
            assert manifest["pack_version"] == "1.0.0"
            assert manifest["db_filename"] == "test.db"
            assert manifest["builder_version"] == packager.BUILDER_VERSION
            assert manifest["created_at"]

    def test_archive_manifest_and_checksum_match_db_digest(self, pack_with_data, tmp_path):
        archive_path = tmp_path / "checksum.oapack.zip"
        packager.cmd_archive(
            argparse.Namespace(pack=pack_with_data, output=str(archive_path), force=False)
        )

        with zipfile.ZipFile(archive_path, "r") as zf:
            db_bytes = zf.read("test.db")
            manifest = json.loads(zf.read("manifest.json"))
            checksum_text = zf.read("test.db.sha256").decode("utf-8")

        expected_sha = hashlib.sha256(db_bytes).hexdigest()
        assert manifest["db_sha256"] == expected_sha
        assert packager._parse_checksum_contents(checksum_text, "test.db") == expected_sha

    def test_archive_validation_accepts_missing_checksum_sidecar(self, pack_with_data, tmp_path):
        archive_path = tmp_path / "no-checksum.oapack.zip"
        manifest = packager._build_archive_manifest(pack_with_data, created_at="2026-01-01T00:00:00+00:00")

        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(pack_with_data, arcname="test.db")
            zf.writestr("manifest.json", json.dumps(manifest))

        validated = packager._validate_archive_contract(str(archive_path))
        assert validated["db_sha256"] == manifest["db_sha256"]

    def test_archive_validation_rejects_multiple_dbs(self, pack_with_data, tmp_path):
        archive_path = tmp_path / "bad-multi-db.oapack.zip"
        manifest = packager._build_archive_manifest(pack_with_data)

        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(pack_with_data, arcname="test.db")
            zf.write(pack_with_data, arcname="extra.db")
            zf.writestr("manifest.json", json.dumps(manifest))

        with pytest.raises(ValueError, match="exactly one SQLite .db file"):
            packager._validate_archive_contract(str(archive_path))

    def test_archive_validation_rejects_bad_checksum(self, pack_with_data, tmp_path):
        archive_path = tmp_path / "bad-checksum.oapack.zip"
        manifest = packager._build_archive_manifest(pack_with_data)

        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(pack_with_data, arcname="test.db")
            zf.writestr("manifest.json", json.dumps(manifest))
            zf.writestr("test.db.sha256", "0" * 64 + "  test.db\n")

        with pytest.raises(ValueError, match="Checksum file does not match the manifest digest"):
            packager._validate_archive_contract(str(archive_path))

    def test_archive_validation_rejects_manifest_db_mismatch(self, pack_with_data, tmp_path):
        archive_path = tmp_path / "bad-manifest.oapack.zip"
        manifest = packager._build_archive_manifest(pack_with_data)
        manifest["db_filename"] = "other.db"

        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(pack_with_data, arcname="test.db")
            zf.writestr("manifest.json", json.dumps(manifest))

        with pytest.raises(ValueError, match="db_filename does not match"):
            packager._validate_archive_contract(str(archive_path))

    def test_archive_validation_rejects_path_traversal_entry(self, pack_with_data, tmp_path):
        # §26.4.1 — a malicious archive with a ../escape.db entry must be rejected
        archive_path = tmp_path / "traversal.oapack.zip"
        manifest = packager._build_archive_manifest(pack_with_data)

        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("../escape.db", b"evil")
            zf.writestr("manifest.json", json.dumps(manifest))

        with pytest.raises(ValueError, match="top-level files"):
            packager._validate_archive_contract(str(archive_path))

    def test_archive_validation_rejects_subdirectory_entry(self, pack_with_data, tmp_path):
        # §26.4.1 — entries nested in subdirectories must be rejected
        archive_path = tmp_path / "subdir.oapack.zip"
        manifest = packager._build_archive_manifest(pack_with_data)

        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("subdir/test.db", b"evil")
            zf.writestr("manifest.json", json.dumps(manifest))

        with pytest.raises(ValueError, match="top-level files"):
            packager._validate_archive_contract(str(archive_path))


# ── Verify subcommand tests ──────────────────────────────────────────


class TestVerify:

    def test_verify_valid_archive_exits_zero(self, pack_with_data, tmp_path, capsys):
        archive = str(tmp_path / "pack.oapack.zip")
        packager.cmd_archive(argparse.Namespace(pack=pack_with_data, output=archive, force=False))
        capsys.readouterr()
        packager.cmd_verify(argparse.Namespace(archive=archive))
        out = capsys.readouterr().out
        assert out.startswith("OK")
        assert "sha256" in out

    def test_verify_missing_file_exits_nonzero(self, tmp_path):
        with pytest.raises(SystemExit) as exc_info:
            packager.cmd_verify(argparse.Namespace(archive=str(tmp_path / "missing.oapack.zip")))
        assert exc_info.value.code == 1

    def test_verify_corrupt_archive_exits_nonzero(self, tmp_path, capsys):
        bad = tmp_path / "corrupt.oapack.zip"
        bad.write_bytes(b"not a zip")
        with pytest.raises(SystemExit) as exc_info:
            packager.cmd_verify(argparse.Namespace(archive=str(bad)))
        assert exc_info.value.code == 1
        assert "FAIL" in capsys.readouterr().err


# ── Utility function tests ──────────────────────────────────────────


class TestUtilities:

    def test_flatten_to_text(self):
        obj = {"name": "Test", "lat": 22.3, "nested": {"a": 1}, "_hidden": "skip"}
        text = packager._flatten_to_text(obj)
        assert "Test" in text
        assert "22.3" in text
        assert "_hidden" not in text

    def test_estimate_tokens_english(self):
        text = "The quick brown fox jumps over the lazy dog"
        tokens = packager._estimate_tokens(text)
        assert 5 <= tokens <= 15

    def test_estimate_tokens_cjk(self):
        text = "最近嘅醫院喺邊"
        tokens = packager._estimate_tokens(text)
        assert tokens >= 3

    def test_vector_blob_roundtrip(self):
        original = [0.1, 0.2, 0.3, -0.5, 1.0]
        blob = packager._vector_to_blob(original)
        restored = packager._blob_to_vector(blob)
        for a, b in zip(original, restored):
            assert abs(a - b) < 1e-6

    def test_cosine_similarity(self):
        a = [1.0, 0.0, 0.0]
        b = [1.0, 0.0, 0.0]
        assert abs(packager._cosine_similarity(a, b) - 1.0) < 1e-6

        c = [0.0, 1.0, 0.0]
        assert abs(packager._cosine_similarity(a, c)) < 1e-6


# ── TF-IDF vector generation tests ─────────────────────────────────


class TestTfidfVectors:

    def test_produces_correct_count(self):
        texts = ["hospital emergency room", "school bus route", "fire station response"]
        vecs = packager._tfidf_vectors(texts, 8)
        assert len(vecs) == 3

    def test_vectors_are_normalised(self):
        import math
        texts = ["hospital emergency room surgery", "school bus route transport",
                 "fire station emergency response team"]
        vecs = packager._tfidf_vectors(texts, 4)
        for vec in vecs:
            norm = math.sqrt(sum(x * x for x in vec))
            assert abs(norm - 1.0) < 0.01 or norm == 0.0

    def test_similar_texts_closer(self):
        texts = [
            "hospital emergency medical care",
            "hospital emergency room doctor",
            "football match stadium crowd",
        ]
        vecs = packager._tfidf_vectors(texts, 8)
        sim_01 = packager._cosine_similarity(vecs[0], vecs[1])
        sim_02 = packager._cosine_similarity(vecs[0], vecs[2])
        # Hospital texts should be more similar to each other
        assert sim_01 > sim_02

# ── Direct API tests ────────────────────────────────────────────────

class TestDirectAPI:
    """Verify refactored typed API functions (Task 01.1)."""

    def test_init_pack_api(self, tmp_path):
        db_path = str(tmp_path / "api_init.db")
        packager.init_pack(
            output=db_path,
            name="api-pack",
            version="1.2.3",
            country="HK",
            scenario="api test"
        )
        assert os.path.exists(db_path)
        meta = packager._pack_metadata(db_path)
        assert meta["name"] == "api-pack"
        assert meta["version"] == "1.2.3"
        assert meta["country"] == "HK"
        assert meta["scenario"] == "api test"

    def test_add_layer_api_with_provenance(self, tmp_path):
        db_path = str(tmp_path / "api_layer.db")
        packager.init_pack(output=db_path, name="api-layer-pack")
        
        rows = [
            {"id": 1, "name": "Point A", "val": "foo"},
            {"id": 2, "name": "Point B", "val": "bar"}
        ]
        provenance = {
            "publisher": "Test Publisher",
            "license": "MIT",
            "source_url": "http://example.com",
            "reviewed_at": "2026-04-29T00:00:00Z",
            "language": "en"
        }
        
        res = packager.add_layer(
            pack_path=db_path,
            name="test_layer",
            tier="static_reference",
            rows=rows,
            description="API test layer",
            provenance=provenance
        )
        
        assert res["row_count"] == 2
        
        conn = sqlite3.connect(db_path)
        # Verify layer metadata
        layer = conn.execute("SELECT * FROM layers WHERE name='test_layer'").fetchone()
        # Schema order: name, tier, description, row_count, source_type, source_info, added_at,
        # publisher, license, source_url, reviewed_at, cultural_sensitivity, expires_at, language
        assert layer[0] == "test_layer"
        assert layer[1] == "static_reference"
        assert layer[2] == "API test layer"
        assert layer[3] == 2
        assert layer[7] == "Test Publisher"
        assert layer[8] == "MIT"
        assert layer[9] == "http://example.com"
        assert layer[10] == "2026-04-29T00:00:00Z"
        assert layer[13] == "en"
        
        # Verify chunks
        chunks = conn.execute("SELECT COUNT(*) FROM chunks WHERE source='test_layer'").fetchone()[0]
        assert chunks == 2
        conn.close()

    def test_build_index_and_add_geo_points_api(self, tmp_path):
        db_path = str(tmp_path / "api_geo.db")
        packager.init_pack(output=db_path, name="api-geo-pack")
        packager.add_layer(
            pack_path=db_path,
            name="sites",
            tier="static_reference",
            rows=[
                {"name": "Shelter A", "lat": 22.3, "lon": 114.2, "services": "water"},
                {"name": "Shelter B", "lat": 22.4, "lon": 114.1, "services": "first aid"},
            ],
        )

        index_result = packager.build_index(db_path)
        assert index_result["chunks_indexed"] == 2

        conn = sqlite3.connect(db_path)
        chunk_rows = conn.execute(
            "SELECT id, data FROM chunks WHERE source='sites' ORDER BY id"
        ).fetchall()
        conn.close()
        points = []
        for chunk_id, data_json in chunk_rows:
            row = json.loads(data_json)
            points.append(
                {
                    "name": row["name"],
                    "category": "shelter",
                    "lat": row["lat"],
                    "lon": row["lon"],
                    "metadata": {"services": row["services"]},
                    "chunk_id": chunk_id,
                }
            )

        geo_result = packager.add_geo_points(db_path, "sites", points)
        assert geo_result["point_count"] == 2

        conn = sqlite3.connect(db_path)
        fts_count = conn.execute(
            "SELECT COUNT(*) FROM fts_chunks WHERE fts_chunks MATCH 'Shelter'"
        ).fetchone()[0]
        geo_count = conn.execute(
            "SELECT COUNT(*) FROM geo_points WHERE layer='sites' AND category='shelter'"
        ).fetchone()[0]
        null_chunks = conn.execute(
            "SELECT COUNT(*) FROM geo_points WHERE chunk_id IS NULL"
        ).fetchone()[0]
        conn.close()
        assert fts_count == 2
        assert geo_count == 2
        assert null_chunks == 0

    def test_archive_and_verify_api(self, tmp_path):
        db_path = str(tmp_path / "api_archive.db")
        packager.init_pack(output=db_path, name="api-archive-pack")
        
        archive_path = packager.archive_pack(pack_path=db_path)
        assert archive_path.endswith(".oapack.zip")
        assert os.path.exists(archive_path)
        
        manifest = packager.verify_pack_archive(archive_path)
        assert manifest["pack_name"] == "api-archive-pack"
        assert manifest["db_filename"] == "api_archive.db"

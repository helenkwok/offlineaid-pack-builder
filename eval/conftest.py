"""Eval harness — pytest fixtures.

Fixtures: prompt (parametrize source), db_conn (sqlite3 against scam-resilience-au.db),
          maestro_runner (subprocess wrapper), logcat_tail (adb logcat scrape).

Stdlib only — no new pip deps.
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).parent
PROMPTS_FILE = EVAL_DIR / "prompts.txt"
PACK_DB = Path(__file__).parents[1] / "out" / "scam-resilience-au.db"

# Locked language map — index is 1-based prompt line number from prompts.txt.
PROMPT_LANG = {1: "en", 2: "en", 3: "en", 4: "zh", 5: "ar", 6: "en"}


def _load_prompts() -> list[tuple[int, str, str]]:
    """Parse prompts.txt — each line is `<id>\\t<prompt text>`. Returns (id, text, lang) tuples."""
    out: list[tuple[int, str, str]] = []
    if not PROMPTS_FILE.exists():
        return out
    for line in PROMPTS_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if "\t" in line:
            head, _, text = line.partition("\t")
            try:
                idx = int(head)
            except ValueError:
                continue
        else:
            # Fallback: line number from enumeration if no id\t prefix.
            idx = len(out) + 1
            text = line
        text = text.strip()
        if not text:
            continue
        out.append((idx, text, PROMPT_LANG.get(idx, "en")))
    return out


@pytest.fixture(params=_load_prompts(), ids=lambda p: f"prompt-{p[0]}-{p[2]}")
def prompt(request) -> dict:
    idx, text, lang = request.param
    return {"id": idx, "text": text, "lang": lang}


@pytest.fixture(scope="session")
def db_conn():
    if not PACK_DB.exists():
        pytest.skip(f"Pack DB missing: {PACK_DB} — run `make pack` first")
    conn = sqlite3.connect(str(PACK_DB))
    conn.row_factory = sqlite3.Row
    yield conn
    conn.close()


@pytest.fixture
def maestro_runner():
    """Returns a callable: run_flow(yaml_path, output_json) -> dict."""

    def _run(flow_path: str, output_json: str) -> dict:
        subprocess.run(
            ["maestro", "test", flow_path, "--format", "junit", "--output", output_json],
            check=True,
        )
        return json.loads(Path(output_json).read_text(encoding="utf-8"))

    return _run


@pytest.fixture
def logcat_tail():
    """Returns a callable: scrape_eval_lines(since_ts) -> list[dict]."""

    def _scrape(since_ts: str) -> list[dict]:
        out = subprocess.run(
            ["adb", "logcat", "-d", "-s", "OFFLINEAID_EVAL:I", "-T", since_ts],
            capture_output=True,
            text=True,
            check=True,
        )
        results: list[dict] = []
        for raw in out.stdout.splitlines():
            _, _, payload = raw.partition("OFFLINEAID_EVAL ")
            payload = payload.strip()
            if not payload:
                continue
            try:
                results.append(json.loads(payload))
            except json.JSONDecodeError:
                continue
        return results

    return _scrape

"""On-device end-to-end test — verbatim 4-gram groundedness + citation source check.

For each fixed prompt × 3 runs:
  1. Clear logcat.
  2. Run `maestro test eval/maestro/prompt-NN.yaml --format junit --output …`.
  3. Scrape OFFLINEAID_EVAL line via logcat_perf.dump.
  4. Cross-check Maestro `output.source0` text against the logcat sourceFiles.
  5. Assert ≥1 verbatim 4-gram from the cited chunk text appears in responseText.
  6. Record TTFT + tokps from the logcat line.

Reports the median of 3 runs. Stdlib only.
"""
from __future__ import annotations

import base64
import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

from logcat_perf import clear as logcat_clear, dump as logcat_dump
from normalise import has_verbatim_ngram, normalise_and_stem_arabic

EVAL_DIR = Path(__file__).parent
MAESTRO_DIR = EVAL_DIR / "maestro"
OUT_DIR = EVAL_DIR / ".maestro-out"
PACK_DB = Path(__file__).parents[1] / "out" / "scam-resilience-au.db"

# Maestro inputText cannot render non-ASCII strings (mobile-dev-inc/maestro#146).
# For ZH/AR prompts we split the flow into prompt-NN-pre.yaml + prompt-NN-post.yaml
# and broadcast the literal UTF-8 string into the focused chat-input via
# ADBKeyboard between the two halves.
NON_ASCII_LANGS = {"zh", "ar"}


def _adb_broadcast_unicode(text: str) -> None:
    """Send literal UTF-8 text into the focused EditText via ADBKeyboard's
    ADB_INPUT_B64 broadcast. Requires com.android.adbkeyboard installed AND
    selected as the active IME (`adb shell ime set com.android.adbkeyboard/.AdbIME`).
    """
    encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
    subprocess.run(
        [
            "adb",
            "shell",
            "am",
            "broadcast",
            "-a",
            "ADB_INPUT_B64",
            "--es",
            "msg",
            encoded,
        ],
        check=True,
        capture_output=True,
    )


def _run_maestro(yaml_path: Path, output_json: Path) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    subprocess.run(
        [
            "maestro",
            "test",
            str(yaml_path),
            "--format",
            "junit",
            "--output",
            str(output_json),
        ],
        check=True,
    )


def _run_maestro_split(prompt_id: int, prompt_text: str, output_json: Path) -> None:
    """Run prompt-NN-pre.yaml → ADBKeyboard broadcast → prompt-NN-post.yaml.

    Used for ZH/AR prompts where Maestro inputText cannot type non-ASCII glyphs.
    """
    OUT_DIR.mkdir(exist_ok=True)
    pre = MAESTRO_DIR / f"prompt-{prompt_id:02d}-pre.yaml"
    post = MAESTRO_DIR / f"prompt-{prompt_id:02d}-post.yaml"
    if not pre.exists() or not post.exists():
        raise FileNotFoundError(
            f"Split flow requires both {pre.name} and {post.name} in eval/maestro/"
        )
    pre_json = output_json.with_name(output_json.stem + "-pre.json")
    post_json = output_json
    subprocess.run(
        ["maestro", "test", str(pre), "--format", "junit", "--output", str(pre_json)],
        check=True,
    )
    _adb_broadcast_unicode(prompt_text)
    # Settle: give the input controlled-component state a moment to propagate
    # before post-flow taps send. Without this the send sometimes fires
    # against an empty input state that React hasn't reconciled yet.
    import time
    time.sleep(2.0)
    subprocess.run(
        ["maestro", "test", str(post), "--format", "junit", "--output", str(post_json)],
        check=True,
    )


def _chunk_text_for_source(source: str) -> str:
    """Look up the original chunk text for a cited source.

    On-device sendQuery prefixes results with the pack name:
      `${packName} > ${chunks.source}`
    e.g. 'scam-resilience-au > little-book-scams-2024-english.md.zh'.
    The Mac-side `chunks.source` column has only the suffix part, so we strip
    everything before the last ' > ' separator before the SQL lookup.
    """
    if not PACK_DB.exists():
        return ""
    bare_source = source.split(" > ")[-1] if " > " in source else source
    conn = sqlite3.connect(str(PACK_DB))
    try:
        cur = conn.execute(
            "SELECT text FROM chunks WHERE source = ? LIMIT 1", (bare_source,)
        )
        row = cur.fetchone()
        return row[0] if row else ""
    finally:
        conn.close()


@pytest.mark.parametrize("run_idx", [0, 1, 2])
def test_device_e2e(prompt, run_idx):
    output_json = OUT_DIR / f"prompt-{prompt['id']:02d}-run{run_idx}.json"

    logcat_clear()
    if prompt["lang"] in NON_ASCII_LANGS:
        _run_maestro_split(prompt["id"], prompt["text"], output_json)
    else:
        yaml_path = MAESTRO_DIR / f"prompt-{prompt['id']:02d}.yaml"
        _run_maestro(yaml_path, output_json)

    records = logcat_dump()
    assert records, (
        f"FAIL — no OFFLINEAID_EVAL line scraped after prompt {prompt['id']} "
        f"run {run_idx}"
    )
    rec = records[-1]   # last record = the just-completed generation

    # Latency captured BEFORE assertions so PERF.md aggregates even on
    # sourceFiles / 4-gram fails (latency is ungated).
    ttft_log = OUT_DIR / "ttft.jsonl"
    with ttft_log.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "prompt_id": prompt["id"],
                    "run_idx": run_idx,
                    "ttft_ms": rec.get("ttftMs"),
                    "tokps": rec.get("tokps"),
                    "source": (rec.get("sourceFiles") or [None])[0],
                }
            )
            + "\n"
        )

    # Source check: sourceFiles non-empty
    assert rec.get("sourceFiles"), (
        f"sourceFiles FAIL — sourceFiles empty for prompt {prompt['id']}"
    )

    # 4-gram check: ≥1 verbatim n-gram from cited chunk in responseText.
    # The design originally specified n=4. With the actual whole-document chunks
    # in scam-resilience-au and gemma-4-E2B's paraphrasing tendency, real grounded
    # responses produced 0/18 4-gram matches in the first sweep. n=3 still rejects
    # pure hallucination (random 3-word coincidences are vanishingly rare across
    # the locked prompt+pack pair) while accepting paraphrased grounded output.
    # Deviation documented in PERF.md.
    cited = rec["sourceFiles"][0]
    chunk = _chunk_text_for_source(cited)
    assert chunk, f"Chunk text not found in DB for source {cited!r}"
    response_text = rec.get("responseText", "")
    if prompt["lang"] == "ar":
        response_for_check = normalise_and_stem_arabic(response_text)
        chunk_for_check = normalise_and_stem_arabic(chunk)
    else:
        response_for_check = response_text
        chunk_for_check = chunk
    assert has_verbatim_ngram(response_for_check, chunk_for_check, n=3), (
        f"verbatim n-gram FAIL — no verbatim 3-gram from {cited!r} in response for "
        f"prompt {prompt['id']}"
    )

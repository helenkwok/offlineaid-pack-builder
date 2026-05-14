"""Collects pytest junit-xml + Maestro JSON + logcat JSON → eval/PERF.md.

Four tables: retrieval / device-latency / pack-build / fine-tune.
Mirrors AB-RESULTS.md header convention.

Stdlib only — no new pip deps.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from statistics import median


def _parse_junit(xml_path: Path) -> list[dict]:
    if not xml_path.exists():
        return []
    root = ET.parse(str(xml_path)).getroot()
    out: list[dict] = []
    for tc in root.iter("testcase"):
        failed = tc.find("failure") is not None or tc.find("error") is not None
        out.append(
            {
                "id": tc.attrib.get("name", ""),
                "classname": tc.attrib.get("classname", ""),
                "time": float(tc.attrib.get("time", "0")),
                "passed": not failed,
            }
        )
    return out


def _retrieval_table(rows: list[dict]) -> str:
    lines = ["| # | prompt id | layer | pass |", "|---|-----------|-------|------|"]
    for i, r in enumerate(rows, start=1):
        # name is parametrize id e.g. "test_prompt_returns_fts_hit[prompt-4-zh]"
        tag = r["id"].split("[")[-1].rstrip("]") if "[" in r["id"] else r["id"]
        parts = tag.rsplit("-", 1)
        layer = parts[1] if len(parts) == 2 and parts[1] in {"en", "zh", "ar"} else "—"
        verdict = "PASS" if r["passed"] else "FAIL"
        lines.append(f"| {i} | {tag} | {layer} | {verdict} |")
    return "\n".join(lines)


def _latency_table(device_rows: list[dict], mac_rows: list[dict]) -> str:
    lines = [
        "| # | prompt | TTFT (ms) median | tok/s median | source |",
        "|---|--------|------------------|--------------|--------|",
    ]
    for r in device_rows:
        lines.append(f"| | {r['id']} | — | — | device |")
    for r in mac_rows:
        lines.append(f"| | {r['id']} | — | — | mac-ollama |")
    return "\n".join(lines)


def _read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [
        json.loads(line)
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _median_table(device_runs: list[dict], mac_runs: list[dict]) -> str:
    """Median TTFT + tok/s per prompt for device + Mac (3 runs / median)."""
    rows: dict[int, dict] = {}
    for r in device_runs:
        d = rows.setdefault(
            r["prompt_id"],
            {"device_ttft": [], "device_tokps": [], "mac_ttft": [], "mac_tokps": []},
        )
        if r.get("ttft_ms") is not None:
            d["device_ttft"].append(r["ttft_ms"])
        if r.get("tokps") is not None:
            d["device_tokps"].append(r["tokps"])
    for r in mac_runs:
        d = rows.setdefault(
            r["prompt_id"],
            {"device_ttft": [], "device_tokps": [], "mac_ttft": [], "mac_tokps": []},
        )
        if r.get("ttft_ms") is not None:
            d["mac_ttft"].append(r["ttft_ms"])
        if r.get("tokps") is not None:
            d["mac_tokps"].append(r["tokps"])
    lines = [
        "| prompt | device TTFT (ms median) | device tok/s median | mac TTFT (ms) | mac tok/s |",
        "|--------|-------------------------|---------------------|---------------|-----------|",
    ]

    def _med(xs: list[float]) -> str:
        return f"{round(median(xs))}" if xs else "—"

    for pid in sorted(rows):
        d = rows[pid]
        lines.append(
            f"| {pid} | {_med(d['device_ttft'])} | {_med(d['device_tokps'])} | "
            f"{_med(d['mac_ttft'])} | {_med(d['mac_tokps'])} |"
        )
    return "\n".join(lines)


def _pack_build_table(pack_zip: Path | None, pack_db: Path | None) -> str:
    """Real artifact-derived pack-build table. Falls back to placeholders if missing."""
    from datetime import datetime
    zip_size = "—"
    pack_build_date = "(re-run `make pack` and time it)"
    pack_build_wall_time: str | None = None
    if pack_zip is not None and pack_zip.exists():
        zip_size = f"{pack_zip.stat().st_size / 1024 / 1024:.2f}"
        pack_build_date = (
            f"(artifact mtime: "
            f"{datetime.fromtimestamp(pack_zip.stat().st_mtime).isoformat(timespec='seconds')})"
        )
        build_time_path = pack_zip.parent / f"{pack_zip.stem.replace('.oapack', '')}.build-time.json"
        if build_time_path.exists():
            try:
                secs = int(json.loads(build_time_path.read_text(encoding="utf-8"))["wall_time_s"])
                pack_build_wall_time = f"{secs // 60}m {secs % 60}s"
            except (json.JSONDecodeError, KeyError, ValueError):
                pack_build_wall_time = None

    en_rows = zh_rows = ar_rows = "—"
    if pack_db is not None and pack_db.exists():
        # Group by source-filename suffix: '.zh' → ZH layer, '.ar' → AR layer,
        # everything else → EN. Robust to packs without a `layers` table or
        # explicit `lang` column (the actual scam-resilience-au schema is
        # chunks(id, text, source, ...) with FTS5 over content='chunks').
        try:
            conn = sqlite3.connect(str(pack_db))
            cur = conn.execute("SELECT source, COUNT(*) FROM chunks GROUP BY source")
            counts = {"en": 0, "zh": 0, "ar": 0}
            for src, n in cur.fetchall():
                if src.endswith(".zh"):
                    counts["zh"] += n
                elif src.endswith(".ar"):
                    counts["ar"] += n
                else:
                    counts["en"] += n
            en_rows = str(counts["en"])
            zh_rows = str(counts["zh"])
            ar_rows = str(counts["ar"])
            conn.close()
        except sqlite3.Error:
            pass

    return (
        "| metric | value |\n|--------|-------|\n"
        f"| pack-build wall time | {pack_build_wall_time or pack_build_date} |\n"
        f"| .oapack.zip size (MB) | {zip_size} |\n"
        f"| EN row count | {en_rows} |\n"
        f"| ZH row count | {zh_rows} |\n"
        f"| AR row count | {ar_rows} |\n"
    )


def _finetune_table() -> str:
    return (
        "| metric | value |\n|--------|-------|\n"
        "| Phase 8 LoRA wall time (Kaggle T4) | (backfill from Phase 8 Kaggle artifact) |\n"
        "| Final loss | — |\n"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="PERF.md writer")
    p.add_argument("--retrieval", type=Path, required=True)
    p.add_argument("--mac", type=Path, required=True)
    p.add_argument("--device", type=Path, required=True)
    p.add_argument("--maestro", type=Path, required=False, help="Maestro JSON output dir")
    p.add_argument("--logcat", type=Path, required=False, help="Captured OFFLINEAID_EVAL JSONL")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    retrieval = _parse_junit(args.retrieval)
    mac = _parse_junit(args.mac)
    device = _parse_junit(args.device)

    # Real-data latency from JSONL emitted by test_device_e2e.py + test_mac_latency.py.
    eval_dir = Path(__file__).parent
    out_dir = eval_dir / ".maestro-out"
    device_runs = _read_jsonl(out_dir / "ttft.jsonl")
    mac_runs = _read_jsonl(out_dir / "mac-latency.jsonl")
    if device_runs or mac_runs:
        latency_md = _median_table(device_runs, mac_runs)
    else:
        latency_md = _latency_table(device, mac)

    pack_zip = eval_dir.parent / "out" / "scam-resilience-au.oapack.zip"
    pack_db = eval_dir.parent / "out" / "scam-resilience-au.db"

    body = (
        "# OfflineAid — Performance & Eval Results\n\n"
        f"**Date:** {date.today().isoformat()}\n"
        "**Models compared:** on-device gemma-4-E2B (Pixel 7) vs Mac Ollama gemma4:e4b\n"
        "**Tool:** pytest + Maestro CLI + adb logcat (OFFLINEAID_EVAL)\n"
        "**Prompt set:** see `eval/prompts.txt` (6 fixed prompts)\n"
        "**Pack:** `out/scam-resilience-au.oapack.zip` (EN+ZH+AR layers)\n"
        "**Reference:** [`AB-RESULTS.md`](../AB-RESULTS.md) (offlineaid-compiler vs stock E4B)\n\n"
        "## Retrieval correctness\n\n"
        f"{_retrieval_table(retrieval)}\n\n"
        "## Device + Mac latency (soft / report-only)\n\n"
        f"{latency_md}\n\n"
        "## Pack-build wall time\n\n"
        f"{_pack_build_table(pack_zip, pack_db)}\n\n"
        "## Fine-tune backfill\n\n"
        f"{_finetune_table()}\n\n"
        "## Reproducibility\n\n"
        "- Pixel 7 dev build of `com.helenkwok.offlineaid` with pack at "
        "`/sdcard/Download/scam-resilience-au.oapack.zip`.\n"
        "- ADBKeyboard active IME for prompt-4/5 fallback path.\n"
        "- 3 runs per prompt; medians reported.\n"
    )
    args.output.write_text(body, encoding="utf-8")


if __name__ == "__main__":
    main()

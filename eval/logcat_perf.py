"""Start/stop adb logcat around a Maestro flow run. Returns parsed OFFLINEAID_EVAL records.

Stdlib only. Subprocess uses list form (no shell=True) — see threat T-ADB-SHELL-INJ.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path


def clear() -> None:
    subprocess.run(["adb", "logcat", "-c"], check=True)


def dump(since_ts: str | None = None) -> list[dict]:
    # NOTE: useLLM.ts emits via console.log — in release builds React Native
    # routes that to logcat under the `ReactNativeJS` tag (not a custom
    # OFFLINEAID_EVAL tag). We filter ReactNativeJS lines and then partition
    # on the in-payload prefix `OFFLINEAID_EVAL ` to isolate eval records.
    cmd = ["adb", "logcat", "-d", "-s", "ReactNativeJS:I"]
    if since_ts:
        cmd += ["-T", since_ts]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    records: list[dict] = []
    for line in out.stdout.splitlines():
        if "OFFLINEAID_EVAL " not in line:
            continue
        _, _, payload = line.partition("OFFLINEAID_EVAL ")
        payload = payload.strip()
        if not payload:
            continue
        try:
            records.append(json.loads(payload))
        except json.JSONDecodeError:
            continue
    return records


def write_jsonl(records: list[dict], dest: Path) -> None:
    dest.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records),
        encoding="utf-8",
    )


if __name__ == "__main__":
    # Smoke: dump last 60s of OFFLINEAID_EVAL lines.
    ts = time.strftime("%m-%d %H:%M:%S.000", time.localtime(time.time() - 60))
    for r in dump(since_ts=ts):
        sys.stdout.write(json.dumps(r, ensure_ascii=False) + "\n")

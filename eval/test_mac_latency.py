"""Mac-side reference TTFT + tok/s via `ollama run gemma4:e4b`.

Soft / report-only — never assert on threshold. Stdlib only.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

OUT = Path(__file__).parent / ".maestro-out" / "mac-latency.jsonl"


def test_mac_latency(prompt):
    """Mac reference TTFT + tok/s. Parses `ollama run --verbose` summary block,
    which prints ground-truth eval_count / eval_duration after generation:

        eval count:           300 token(s)
        eval duration:        2.9s
        eval rate:            103.45 tokens/s

    Reading raw stdout chars under-counts when ollama buffers (first_byte ≈
    last_byte → fake-huge tok/s); the --verbose summary is authoritative.
    """
    OUT.parent.mkdir(exist_ok=True)
    cmd = ["ollama", "run", "gemma4:e4b", prompt["text"], "--verbose"]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    t1 = time.monotonic()
    full_text = (proc.stdout or "") + "\n" + (proc.stderr or "")

    # Pull eval rate + prompt-eval duration (≈ TTFT) from --verbose summary.
    import re
    eval_rate_match = re.search(r"eval rate:\s+([0-9.]+)\s+tokens/s", full_text)
    prompt_dur_match = re.search(r"prompt eval duration:\s+([0-9.]+)([mµ]?s)", full_text)

    if eval_rate_match:
        tokps = round(float(eval_rate_match.group(1)), 1)
    else:
        tokps = None  # ollama unavailable / older version

    if prompt_dur_match:
        val, unit = float(prompt_dur_match.group(1)), prompt_dur_match.group(2)
        ttft_ms = val * (1.0 if unit == "ms" else 1000.0 if unit == "s" else 0.001)
    else:
        ttft_ms = round((t1 - t0) * 1000, 1)  # full wall time as fallback

    with OUT.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "prompt_id": prompt["id"],
                    "ttft_ms": ttft_ms,
                    "tokps": tokps,
                }
            )
            + "\n"
        )

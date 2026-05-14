# OfflineAid — Performance & Eval Results

**Date:** 2026-05-05
**Models compared:** on-device gemma-4-E2B (Pixel 7) vs Mac Ollama gemma4:e4b
**Tool:** pytest + Maestro CLI + adb logcat (OFFLINEAID_EVAL)
**Prompt set:** see `eval/prompts.txt` (6 fixed prompts)
**Pack:** `out/scam-resilience-au.oapack.zip` (EN+ZH+AR layers)
**Reference:** [`AB-RESULTS.md`](../AB-RESULTS.md) (offlineaid-compiler vs stock E4B)

## Retrieval correctness

| # | prompt id | layer | pass |
|---|-----------|-------|------|
| 1 | prompt-1-en | en | PASS |
| 2 | prompt-2-en | en | PASS |
| 3 | prompt-3-en | en | PASS |
| 4 | prompt-4-zh | zh | PASS |
| 5 | prompt-5-ar | ar | PASS |
| 6 | prompt-6-en | en | PASS |

## Device + Mac latency (soft / report-only)

| prompt | device TTFT (ms median) | device tok/s median | mac TTFT (ms) | mac tok/s |
|--------|-------------------------|---------------------|---------------|-----------|
| 1 | 2950 | 22 | 94 | 339 |
| 2 | 2881 | 23 | 52 | 555 |
| 3 | 2952 | 22 | 53 | 587 |
| 4 | 3859 | 7 | 51 | 450 |
| 5 | 3562 | 11 | 52 | 505 |
| 6 | 2960 | 20 | 55 | 668 |

## Pack-build wall time

| metric | value |
|--------|-------|
| pack-build wall time | (artifact mtime: 2026-05-02T18:44:09) |
| .oapack.zip size (MB) | 0.05 |
| EN row count | 7 |
| ZH row count | 1 |
| AR row count | 1 |


## Fine-tune backfill

| metric | value |
|--------|-------|
| LoRA wall time (Kaggle T4) | (backfill from the Kaggle training artifact) |
| Final loss | — |


## Reproducibility

- Pixel 7 dev build of `com.helenkwok.offlineaid` with pack at `/sdcard/Download/scam-resilience-au.oapack.zip`.
- ADBKeyboard active IME for prompt-4/5 fallback path.
- Battery / airplane-mode pinning during runs is methodology-only — see CONTEXT §Deferred Ideas.
- 3 runs per prompt; medians reported.

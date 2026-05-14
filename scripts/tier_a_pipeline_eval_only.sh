#!/usr/bin/env bash
# Tier A eval re-run only (skip merge/quantize/ollama-create — model already exists)
set -euo pipefail

# Run from repo root regardless of where this is invoked
cd "$(dirname "$0")/.."

STOCK_MODEL="${STOCK_MODEL:-gemma4-stock}"
FT_MODEL="${FT_MODEL:-offlineaid-e4b-v2}"

echo "=== Tier A eval — 4 conditions (with explicit Answer-in-language directive) ==="
for model in "$STOCK_MODEL" "$FT_MODEL"; do
  for rag in on off; do
    echo
    echo "--- $model | rag=$rag ---"
    uv run scripts/tier_a_holdout_eval.py --model "$model" --rag "$rag"
  done
done

echo
echo "=== Done. Reports: ==="
ls -la build/eval/tier_a_*.md | tail -4

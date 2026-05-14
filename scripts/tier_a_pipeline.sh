#!/usr/bin/env bash
# Tier A pipeline — Q4_K_M quantize → Ollama create → 4-condition eval
# Prereq: gemma-4-E4B-offlineaid-fp16.gguf already exists (run convert_hf_to_gguf.py first).
#
# Configurable via env vars (defaults assume Unsloth's llama.cpp checkout):
#   LLAMA_CPP_HOME   path to llama.cpp checkout (default: $HOME/.unsloth/llama.cpp)
#   MODELS_DIR       where .gguf files live    (default: $LLAMA_CPP_HOME/models)
#   QUANTIZE         llama-quantize binary     (default: $LLAMA_CPP_HOME/build/bin/llama-quantize)
#   MODELFILE        Ollama Modelfile path     (default: ../models/Modelfile.offlineaid-e4b-v2)
set -euo pipefail

LLAMA_CPP_HOME="${LLAMA_CPP_HOME:-$HOME/.unsloth/llama.cpp}"
MODELS_DIR="${MODELS_DIR:-$LLAMA_CPP_HOME/models}"
FP16="$MODELS_DIR/gemma-4-E4B-offlineaid-fp16.gguf"
Q4="$MODELS_DIR/gemma-4-E4B-offlineaid-Q4_K_M.gguf"
QUANTIZE="${QUANTIZE:-$LLAMA_CPP_HOME/build/bin/llama-quantize}"
MODELFILE="${MODELFILE:-../models/Modelfile.offlineaid-e4b-v2}"

# Ollama models to compare
STOCK_MODEL="${STOCK_MODEL:-gemma4-stock}"
FT_MODEL="${FT_MODEL:-offlineaid-e4b-v2}"

# Run from repo root regardless of where this is invoked
cd "$(dirname "$0")/.."

if [ ! -f "$FP16" ]; then
  echo "ERR: fp16 GGUF not found at $FP16 — run convert_hf_to_gguf.py first" >&2
  exit 1
fi

echo "=== [1/3] Quantizing fp16 -> Q4_K_M ==="
"$QUANTIZE" "$FP16" "$Q4" Q4_K_M

echo
echo "=== [2/3] Creating Ollama model: $FT_MODEL ==="
ollama create "$FT_MODEL" -f "$MODELFILE"

echo
echo "=== [3/3] Running Tier A eval — 4 conditions ==="
for model in "$STOCK_MODEL" "$FT_MODEL"; do
  for rag in on off; do
    echo
    echo "--- $model | rag=$rag ---"
    uv run scripts/tier_a_holdout_eval.py --model "$model" --rag "$rag"
  done
done

echo
echo "=== Done. Comparison summary: ==="
ls -la build/eval/tier_a_*.md | tail -4

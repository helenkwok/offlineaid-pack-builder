#!/usr/bin/env bash
# E2B publish pipeline: merge LoRA -> fp16 GGUF -> Q4_K_M GGUF -> HF upload (both repos)
# Mirrors the E4B path but for the smaller E2B variant.
#
# Configurable via env vars (defaults assume Unsloth's llama.cpp checkout):
#   LLAMA_CPP_HOME   path to llama.cpp checkout (default: $HOME/.unsloth/llama.cpp)
#   MODELS_DIR       where .gguf files live    (default: $LLAMA_CPP_HOME/models)
#   QUANTIZE         llama-quantize binary     (default: $LLAMA_CPP_HOME/build/bin/llama-quantize)
set -euo pipefail

# Run from repo root regardless of where this is invoked
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

LLAMA_CPP_HOME="${LLAMA_CPP_HOME:-$HOME/.unsloth/llama.cpp}"
MODELS_DIR="${MODELS_DIR:-$LLAMA_CPP_HOME/models}"
MERGED="$MODELS_DIR/gemma-4-E2B-offlineaid-merged"
FP16="$MODELS_DIR/gemma-4-E2B-offlineaid-fp16.gguf"
Q4="$MODELS_DIR/gemma-4-E2B-offlineaid-Q4_K_M.gguf"
QUANTIZE="${QUANTIZE:-$LLAMA_CPP_HOME/build/bin/llama-quantize}"

echo "=== [1/5] peft merge: unsloth/gemma-4-E2B-it + helenk/gemma-4-E2B-lora ==="
uv run scripts/merge_e2b_lora.py

echo
echo "=== [2/5] Convert merged HF -> fp16 GGUF ==="
cd "$LLAMA_CPP_HOME"
python3 convert_hf_to_gguf.py "$MERGED" --outfile "$FP16" --outtype f16
cd "$REPO_ROOT"

echo
echo "=== [3/5] Quantize fp16 -> Q4_K_M ==="
"$QUANTIZE" "$FP16" "$Q4" Q4_K_M

echo
echo "=== [4/5] Upload merged fp16 safetensors -> helenk/gemma-4-E2B-finetune ==="
hf upload helenk/gemma-4-E2B-finetune "$MERGED" \
  --commit-message "Upload E2B merged fp16 fine-tune (2026-05-09 retrain) — base unsloth/gemma-4-E2B-it + helenk/gemma-4-E2B-lora, peft merge_and_unload, fp16 safetensors. Sibling of helenk/gemma-4-E4B-finetune; smaller variant for lower-memory targets."

echo
echo "=== [5/5] Upload Q4_K_M GGUF -> helenk/gemma-4-E2B-finetune-GGUF ==="
hf upload helenk/gemma-4-E2B-finetune-GGUF "$Q4" gemma-4-E2B-offlineaid-Q4_K_M.gguf \
  --commit-message "Upload E2B Q4_K_M GGUF (2026-05-09 retrain) — llama.cpp convert_hf_to_gguf.py + llama-quantize Q4_K_M. Sibling of helenk/gemma-4-E4B-finetune-GGUF; lower-memory variant. Loads in Ollama via Modelfile (FROM gemma-4-E2B-offlineaid-Q4_K_M.gguf, RENDERER gemma4)."

echo
echo "=== Done. Repos: ==="
echo "  https://huggingface.co/helenk/gemma-4-E2B-finetune"
echo "  https://huggingface.co/helenk/gemma-4-E2B-finetune-GGUF"

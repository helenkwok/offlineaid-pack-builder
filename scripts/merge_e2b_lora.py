# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.4",
#   "transformers>=4.45",
#   "peft>=0.13",
#   "accelerate>=1.0",
#   "safetensors>=0.4",
#   "huggingface_hub>=0.25",
# ]
# ///

"""Mac peft merge: unsloth/gemma-4-E2B-it + helenk/gemma-4-E2B-lora -> fp16 safetensors.

Mirrors the E4B merged-dir layout. Output location is configurable via
LLAMA_CPP_HOME (default: $HOME/.unsloth/llama.cpp) so the merged dir lives
next to your llama.cpp checkout's models/ folder.

Run:
    uv run scripts/merge_e2b_lora.py
"""

import os
from pathlib import Path

import torch
import torch.nn as nn
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = os.environ.get("BASE_MODEL", "unsloth/gemma-4-E2B-it")
ADAPTER = os.environ.get("LORA_ADAPTER", "helenk/gemma-4-E2B-lora")
_LLAMA_CPP_HOME = Path(os.environ.get("LLAMA_CPP_HOME", str(Path.home() / ".unsloth" / "llama.cpp")))
OUT = Path(os.environ.get("OUT_DIR", str(_LLAMA_CPP_HOME / "models" / "gemma-4-E2B-offlineaid-merged")))


def unwrap_clippable_linear(module: nn.Module) -> int:
    """Replace every `Gemma4ClippableLinear` wrapper with its inner `nn.Linear`.

    Unsloth wraps Linear layers for runtime activation clipping. peft and
    ai-edge-torch only understand raw `nn.Linear`, so we strip the wrapper
    in-place before adapter injection.
    """
    swapped = 0
    for name, child in list(module.named_children()):
        if type(child).__name__ == "Gemma4ClippableLinear" and hasattr(child, "linear"):
            setattr(module, name, child.linear)
            swapped += 1
        else:
            swapped += unwrap_clippable_linear(child)
    return swapped


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Loading base safetensors: {BASE}")
    base = AutoModelForCausalLM.from_pretrained(
        BASE,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )

    print("[2/5] Unwrapping Gemma4ClippableLinear -> nn.Linear")
    n = unwrap_clippable_linear(base)
    print(f"      Swapped {n} Clippable wrappers")

    print(f"[3/5] Attaching LoRA adapter: {ADAPTER}")
    peft_model = PeftModel.from_pretrained(base, ADAPTER)

    print("[4/5] Merging adapter weights into base...")
    merged = peft_model.merge_and_unload()

    print(f"[5/5] Saving sharded fp16 safetensors -> {OUT}")
    merged.save_pretrained(OUT, safe_serialization=True, max_shard_size="5GB")

    tok = AutoTokenizer.from_pretrained(ADAPTER)
    tok.save_pretrained(OUT)

    print(f"Done. Listing outputs in {OUT}:")
    for p in sorted(OUT.iterdir()):
        size = p.stat().st_size
        print(f"  {p.name:40s} {size / 1_000_000:>10.2f} MB")


if __name__ == "__main__":
    main()

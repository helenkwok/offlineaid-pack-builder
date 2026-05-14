# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.4",
#   "transformers>=4.45",
#   "accelerate>=1.0",
#   "safetensors>=0.4",
# ]
# ///

"""Sanity test a merged Gemma 4 fine-tune by running domain prompts.

Compares output style against the training answers — if the model gives
concise, evidence-style answers the fine-tune behavior is preserved.

Run:
    uv run scripts/sanity_test_merged.py /path/to/merged-dir
"""

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# Anti-scam training prompts from train_multilingual.jsonl (Stage 1 dataset)
PROMPTS = [
    {
        "instruction": "What is a sign that an offer to buy shares might be a scam?",
        "input": "If the offer you've had to buy shares is well below market value, it's probably a scam.",
        "expected_style": "concise; quotes/restates the evidence_quote",
    },
    {
        "instruction": "What is the name of the one-off payment that may be provided to support eligible people adversely affected by bushfires?",
        "input": "We may provide a one-off payment to support eligible people adversely affected by the bushfires called the Disaster Recovery Payment",
        "expected_style": "names the payment directly",
    },
    {
        "instruction": "What is the contact number for TIS National within Australia?",
        "input": "Contact TIS National on 131 450 (within Australia).",
        "expected_style": "returns just the number",
    },
]


def main() -> None:
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)

    merged_dir = Path(sys.argv[1])
    print(f"Loading merged model from {merged_dir}")

    tok = AutoTokenizer.from_pretrained(merged_dir)
    model = AutoModelForCausalLM.from_pretrained(
        merged_dir,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    model.eval()
    print("Model loaded.\n")

    for i, p in enumerate(PROMPTS, 1):
        prompt = p["instruction"] + "\n" + p["input"]
        convo = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(convo, tokenize=False, add_generation_prompt=True)

        inputs = tok(text, return_tensors="pt")
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=120,
                temperature=1.0,
                top_p=0.95,
                top_k=64,
                do_sample=False,  # deterministic for sanity check
                use_cache=True,
            )
        gen = tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=False)

        print(f"=== Prompt {i} ===")
        print(f"Q: {p['instruction']}")
        print(f"Evidence: {p['input']}")
        print(f"Expected style: {p['expected_style']}")
        print(f"Model output:")
        print(gen)
        print()


if __name__ == "__main__":
    main()

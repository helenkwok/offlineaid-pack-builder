# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "datasets>=3.0",
#   "openai>=1.50",
#   "scikit-learn>=1.5",
#   "tqdm>=4.66",
# ]
# ///

"""Tier B eval — multilingual SMS spam classification via Ollama.

Source: dbarbedillo/SMS_Spam_Multilingual_Collection_Dataset
  Wide schema: text (EN), text_zh, text_ar, ..., labels in {ham, spam}

For each language in --languages, samples N ham + N spam stratified by class
(deterministic, seed=3407), classifies each via Ollama-served chat-completion
endpoint, and reports accuracy + macro F1 per language.

Run:
    uv run scripts/tier_b_sms_eval.py --model gemma4-stock --samples 50
    uv run scripts/tier_b_sms_eval.py --model offlineaid-compiler --samples 50

Compare both runs side-by-side after.

Per-row results land in build/eval/tier_b_sms_<model>.jsonl.
A markdown summary lands in build/eval/tier_b_sms_<model>.md.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

from datasets import load_dataset
from openai import OpenAI
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tqdm import tqdm

DATASET_NAME = "dbarbedillo/SMS_Spam_Multilingual_Collection_Dataset"

# Map two-letter code to (column name, display name)
LANG_COLUMNS: dict[str, tuple[str, str]] = {
    "en": ("text", "English"),
    "zh": ("text_zh", "Chinese (Simplified)"),
    "ar": ("text_ar", "Arabic"),
}

LABELS = ("ham", "spam")

PROMPT_TEMPLATE = (
    "Classify the following SMS as either 'spam' (unsolicited promotional, "
    "scam, phishing, or fraudulent) or 'ham' (legitimate, normal personal or "
    "transactional message). Reply with EXACTLY one word: 'spam' or 'ham'.\n\n"
    "SMS:\n{text}"
)


def parse_label(raw: str) -> str:
    """Normalize raw model output to 'ham' or 'spam' or '<unknown>'."""
    if not raw:
        return "<unknown>"
    s = raw.strip().lower()
    # Take the first whitespace-delimited token
    first = s.split()[0] if s.split() else ""
    # Strip trailing punctuation/quotes
    first = first.strip(".,!?:;'\"`*_<>")
    if "spam" in first:
        return "spam"
    if "ham" in first or "legit" in first:
        return "ham"
    # Fallback scan in full text
    if "spam" in s:
        return "spam"
    if "ham" in s:
        return "ham"
    return "<unknown>"


def sample_for_language(rows: list[dict], col: str, n_per_class: int, rng: random.Random) -> list[dict]:
    """Stratified sample of n_per_class per (ham, spam) using rows that have the column populated."""
    by_label: dict[str, list[dict]] = {"ham": [], "spam": []}
    for row in rows:
        text = row.get(col)
        if not text or not isinstance(text, str) or not text.strip():
            continue
        label = row.get("labels")
        if label not in by_label:
            continue
        by_label[label].append({**row, "_text": text, "_label": label})
    out: list[dict] = []
    for label in LABELS:
        group = by_label[label][:]
        rng.shuffle(group)
        if len(group) < n_per_class:
            print(
                f"warn: only {len(group)} '{label}' rows available for column '{col}' (requested {n_per_class})",
                file=sys.stderr,
            )
        out.extend(group[:n_per_class])
    rng.shuffle(out)
    return out


def classify_one(client: OpenAI, model: str, text: str, max_tokens: int) -> tuple[str, str]:
    """Call Ollama-compatible chat-completion and return (raw_text, parsed_label)."""
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are an SMS spam classifier."},
            {"role": "user", "content": PROMPT_TEMPLATE.format(text=text)},
        ],
        temperature=0.0,
        max_tokens=max_tokens,
    )
    raw = (resp.choices[0].message.content or "").strip()
    return raw, parse_label(raw)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Ollama model name (e.g. gemma4-stock, offlineaid-compiler)")
    ap.add_argument("--samples", type=int, default=50, help="rows per (language, class). Total = samples * 2 * len(languages).")
    ap.add_argument("--languages", default="en,zh,ar", help="comma-separated language codes (subset of en,zh,ar)")
    ap.add_argument("--ollama-url", default="http://localhost:11434/v1")
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--max-tokens", type=int, default=10)
    ap.add_argument("--output-dir", default="build/eval")
    args = ap.parse_args()

    requested = [c.strip() for c in args.languages.split(",") if c.strip()]
    for code in requested:
        if code not in LANG_COLUMNS:
            sys.exit(f"unknown language code: {code} (supported: {','.join(LANG_COLUMNS)})")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = args.model.replace("/", "_").replace(":", "_")
    jsonl_path = out_dir / f"tier_b_sms_{safe_model}.jsonl"
    md_path = out_dir / f"tier_b_sms_{safe_model}.md"

    print(f"Loading dataset {DATASET_NAME} ...", file=sys.stderr)
    ds = load_dataset(DATASET_NAME, split="train")
    rows = list(ds)
    print(f"  loaded {len(rows)} total rows", file=sys.stderr)

    rng = random.Random(args.seed)
    client = OpenAI(base_url=args.ollama_url, api_key="ollama")

    samples_by_lang: dict[str, list[dict]] = {}
    for code in requested:
        col, _ = LANG_COLUMNS[code]
        samples_by_lang[code] = sample_for_language(rows, col, args.samples, rng)
        print(f"  {code}: {len(samples_by_lang[code])} samples (column='{col}')", file=sys.stderr)

    summary: dict[str, dict[str, Any]] = {}
    with jsonl_path.open("w") as fout:
        for code in requested:
            samples = samples_by_lang[code]
            y_true: list[str] = []
            y_pred: list[str] = []
            unknown_count = 0
            for row in tqdm(samples, desc=f"{args.model} | {code}", file=sys.stderr):
                text = row["_text"]
                gold = row["_label"]
                try:
                    raw, pred = classify_one(client, args.model, text, args.max_tokens)
                except Exception as e:
                    raw, pred = f"<error: {e!s}>", "<unknown>"
                if pred == "<unknown>":
                    unknown_count += 1
                    pred_for_metrics = "ham"
                else:
                    pred_for_metrics = pred
                y_true.append(gold)
                y_pred.append(pred_for_metrics)
                fout.write(
                    json.dumps(
                        {
                            "model": args.model,
                            "language": code,
                            "gold": gold,
                            "pred": pred,
                            "pred_for_metrics": pred_for_metrics,
                            "raw": raw,
                            "text": text[:300],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            acc = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, labels=list(LABELS), average="macro", zero_division=0)
            summary[code] = {
                "n": len(y_true),
                "accuracy": acc,
                "macro_f1": f1,
                "unknown": unknown_count,
                "report": classification_report(y_true, y_pred, labels=list(LABELS), zero_division=0, output_dict=True),
            }

    lines: list[str] = []
    lines.append(f"# Tier B SMS eval — `{args.model}`")
    lines.append("")
    lines.append(f"- Dataset: `{DATASET_NAME}`")
    lines.append(f"- Samples per language per class: {args.samples}")
    lines.append(f"- Seed: {args.seed}")
    lines.append(f"- Endpoint: {args.ollama_url}")
    lines.append("")
    lines.append("| Language | N | Accuracy | Macro F1 | Unknown |")
    lines.append("|---|---|---|---|---|")
    for code in requested:
        s = summary[code]
        _, name = LANG_COLUMNS[code]
        lines.append(
            f"| {name} ({code}) | {s['n']} | {s['accuracy']:.3f} | {s['macro_f1']:.3f} | {s['unknown']} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines) + "\n")

    for line in lines:
        print(line)
    print(f"\nPer-row results: {jsonl_path}", file=sys.stderr)
    print(f"Markdown summary: {md_path}", file=sys.stderr)


if __name__ == "__main__":
    main()

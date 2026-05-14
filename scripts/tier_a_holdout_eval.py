# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "openai>=1.50",
#   "rouge-score>=0.1.2",
#   "tqdm>=4.66",
# ]
# ///

"""Tier A eval — OfflineAid held-out split via Ollama, RAG ablation.

Source: build/dataset/held_out_split.jsonl
  Schema: {instruction, input (= evidence_quote), output, language}
  111 rows, 90/10 stratified hold-out from the 1113-row corpus, seed=3407.
  EN/ZH/AR balanced.

Each row is evaluated under one (model, rag) condition. Metrics:
  - rouge_l_f1   : ROUGE-L F1 of pred vs gold output
  - exact_match  : pred == gold after lowercase + whitespace normalize
  - format_ok    : pred is non-empty AND in the expected language script
                   (ZH -> any CJK char; AR -> any Arabic-script char; EN -> ASCII letters)

Run all 4 conditions:
    uv run scripts/tier_a_holdout_eval.py --model gemma4-stock          --rag on
    uv run scripts/tier_a_holdout_eval.py --model gemma4-stock          --rag off
    uv run scripts/tier_a_holdout_eval.py --model offlineaid-e4b-v2     --rag on
    uv run scripts/tier_a_holdout_eval.py --model offlineaid-e4b-v2     --rag off

Per-row results land in build/eval/tier_a_<model>_rag-<on|off>.jsonl.
A markdown summary lands in build/eval/tier_a_<model>_rag-<on|off>.md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from openai import OpenAI
from rouge_score import rouge_scorer
from tqdm import tqdm

DEFAULT_HOLDOUT = "build/dataset/held_out_split.jsonl"

# Language map for the explicit "Answer in {language}" directive.
# Training data has English questions + English evidence -> ZH/AR gold answers,
# with NO language directive in the instruction. Without an explicit directive
# at eval time, both stock and fine-tune default to English (greedy decoding's
# strongest prior). Adding the directive matches Demo 3 of the training notebook.
LANG_NAME = {
    "en": "English",
    "zh": "Simplified Chinese",
    "ar": "Arabic",
}

# RAG-on prompt: instruction + retrieved evidence + explicit target language.
PROMPT_RAG_ON = (
    "You are an offline assistant for Australian consumer-safety scenarios "
    "(anti-scam, disaster, travel). Answer the user's question using ONLY the "
    "evidence provided below. If the evidence does not answer the question, "
    "say so concisely. Answer in {answer_language}.\n\n"
    "EVIDENCE:\n{evidence}\n\n"
    "QUESTION:\n{instruction}"
)

# RAG-off prompt: instruction + explicit target language. Tests pure model knowledge.
PROMPT_RAG_OFF = (
    "You are an offline assistant for Australian consumer-safety scenarios "
    "(anti-scam, disaster, travel). Answer the user's question concisely. "
    "Answer in {answer_language}.\n\n"
    "QUESTION:\n{instruction}"
)

# Language-script regex sentinels for format_ok check
CJK_RE = re.compile(r"[㐀-鿿]")        # CJK Unified Ideographs (covers Simplified Chinese)
ARABIC_RE = re.compile(r"[؀-ۿ]")     # Arabic + Arabic supplement
ASCII_LETTER_RE = re.compile(r"[A-Za-z]")


def normalize(s: str) -> str:
    """Lowercase + whitespace-collapse for exact-match comparison."""
    return re.sub(r"\s+", " ", s.strip().lower())


def format_ok(pred: str, language: str) -> bool:
    """Pred is non-empty AND has at least one character in the expected language script."""
    if not pred or not pred.strip():
        return False
    if language == "zh":
        return bool(CJK_RE.search(pred))
    if language == "ar":
        return bool(ARABIC_RE.search(pred))
    # en (or unknown) — must have ASCII letters
    return bool(ASCII_LETTER_RE.search(pred))


def load_holdout(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def generate_one(
    client: OpenAI, model: str, instruction: str, evidence: str, rag: bool, language: str, max_tokens: int
) -> str:
    """One Ollama generation call. Returns raw model output."""
    answer_language = LANG_NAME.get(language, "English")
    prompt = (
        PROMPT_RAG_ON.format(evidence=evidence, instruction=instruction, answer_language=answer_language)
        if rag
        else PROMPT_RAG_OFF.format(instruction=instruction, answer_language=answer_language)
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Ollama model name (gemma4-stock, offlineaid-e4b-v2, ...)")
    ap.add_argument("--rag", required=True, choices=["on", "off"], help="Include retrieved evidence in prompt or not")
    ap.add_argument("--holdout", default=DEFAULT_HOLDOUT, help=f"Held-out JSONL path (default: {DEFAULT_HOLDOUT})")
    ap.add_argument("--ollama-url", default="http://localhost:11434/v1")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="Truncate to first N rows for smoke test (0 = all)")
    ap.add_argument("--output-dir", default="build/eval")
    args = ap.parse_args()

    holdout_path = Path(args.holdout)
    if not holdout_path.exists():
        sys.exit(f"held-out file not found: {holdout_path}")

    rows = load_holdout(holdout_path)
    if args.limit > 0:
        rows = rows[: args.limit]
    print(f"Loaded {len(rows)} held-out rows from {holdout_path}", file=sys.stderr)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = args.model.replace("/", "_").replace(":", "_")
    tag = f"tier_a_{safe_model}_rag-{args.rag}"
    jsonl_path = out_dir / f"{tag}.jsonl"
    md_path = out_dir / f"{tag}.md"

    client = OpenAI(base_url=args.ollama_url, api_key="ollama")
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    rag_bool = args.rag == "on"
    per_lang: dict[str, list[dict]] = {}

    with jsonl_path.open("w") as fout:
        for row in tqdm(rows, desc=f"{args.model} | rag={args.rag}", file=sys.stderr):
            instruction = row.get("instruction", "")
            evidence = row.get("input", "")
            gold = row.get("output", "")
            language = row.get("language", "en")
            try:
                pred = generate_one(client, args.model, instruction, evidence, rag_bool, language, args.max_tokens)
                err = None
            except Exception as e:
                pred, err = "", f"<error: {e!s}>"
            scores = scorer.score(gold, pred)
            rouge_l_f1 = float(scores["rougeL"].fmeasure)
            exact = normalize(pred) == normalize(gold)
            fmt = format_ok(pred, language)
            record = {
                "model": args.model,
                "rag": args.rag,
                "language": language,
                "instruction": instruction[:300],
                "gold": gold,
                "pred": pred,
                "rouge_l_f1": rouge_l_f1,
                "exact_match": exact,
                "format_ok": fmt,
                "err": err,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            per_lang.setdefault(language, []).append(record)

    summary: dict[str, dict[str, Any]] = {}
    for lang, recs in per_lang.items():
        n = len(recs)
        if n == 0:
            continue
        summary[lang] = {
            "n": n,
            "rouge_l_f1": sum(r["rouge_l_f1"] for r in recs) / n,
            "exact_match": sum(1 for r in recs if r["exact_match"]) / n,
            "format_ok": sum(1 for r in recs if r["format_ok"]) / n,
        }
    overall_n = sum(s["n"] for s in summary.values())
    overall = {
        "n": overall_n,
        "rouge_l_f1": sum(s["rouge_l_f1"] * s["n"] for s in summary.values()) / overall_n if overall_n else 0.0,
        "exact_match": sum(s["exact_match"] * s["n"] for s in summary.values()) / overall_n if overall_n else 0.0,
        "format_ok": sum(s["format_ok"] * s["n"] for s in summary.values()) / overall_n if overall_n else 0.0,
    }

    lines: list[str] = []
    lines.append(f"# Tier A held-out eval — `{args.model}` (RAG {args.rag})")
    lines.append("")
    lines.append(f"- Held-out: `{holdout_path}` ({overall_n} rows)")
    lines.append(f"- Endpoint: {args.ollama_url}")
    lines.append(f"- Max tokens: {args.max_tokens}")
    lines.append("")
    lines.append("| Language | N | ROUGE-L F1 | Exact Match | Format OK |")
    lines.append("|---|---|---|---|---|")
    for lang in sorted(summary):
        s = summary[lang]
        lines.append(f"| {lang} | {s['n']} | {s['rouge_l_f1']:.3f} | {s['exact_match']:.3%} | {s['format_ok']:.3%} |")
    lines.append(f"| **overall** | **{overall['n']}** | **{overall['rouge_l_f1']:.3f}** | **{overall['exact_match']:.3%}** | **{overall['format_ok']:.3%}** |")
    lines.append("")
    md_path.write_text("\n".join(lines) + "\n")

    for line in lines:
        print(line)
    print(f"\nPer-row: {jsonl_path}", file=sys.stderr)
    print(f"Summary: {md_path}", file=sys.stderr)


if __name__ == "__main__":
    main()

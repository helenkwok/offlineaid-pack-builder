"""Stratified train/held-out split of the OfflineAid 1,113-row corpus.

Reads `build/dataset/train_multilingual.jsonl`, splits 90/10 stratified by
`language`, writes `train_split.jsonl` + `held_out_split.jsonl` next to the
source plus a small metadata json with per-language counts.

Deterministic: uses seed 3407 to match the Kaggle SFT seed.

Run from the repo root or pack-builder dir:
    python scripts/split_holdout.py
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 3407
HELDOUT_FRAC = 0.10

PACK_BUILDER = Path(__file__).resolve().parent.parent
SRC = PACK_BUILDER / "build" / "dataset" / "train_multilingual.jsonl"
OUT_DIR = PACK_BUILDER / "build" / "dataset"
TRAIN_OUT = OUT_DIR / "train_split.jsonl"
HELDOUT_OUT = OUT_DIR / "held_out_split.jsonl"
META_OUT = OUT_DIR / "held_out_split_meta.json"


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"Source not found: {SRC}")

    rows: list[dict] = []
    with SRC.open() as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"Bad JSON at line {i}: {e}") from e

    print(f"Loaded {len(rows)} rows from {SRC.relative_to(PACK_BUILDER)}")

    by_lang: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        lang = row.get("language") or "unknown"
        by_lang[lang].append(row)

    print("Per-language counts:")
    for lang, group in sorted(by_lang.items()):
        print(f"  {lang:8s} {len(group):4d}")

    rng = random.Random(SEED)
    train_rows: list[dict] = []
    heldout_rows: list[dict] = []
    heldout_per_lang: dict[str, int] = {}

    for lang in sorted(by_lang.keys()):
        group = by_lang[lang][:]
        rng.shuffle(group)
        n_heldout = max(1, round(len(group) * HELDOUT_FRAC))
        heldout = group[:n_heldout]
        train = group[n_heldout:]
        heldout_rows.extend(heldout)
        train_rows.extend(train)
        heldout_per_lang[lang] = n_heldout

    rng.shuffle(train_rows)
    rng.shuffle(heldout_rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with TRAIN_OUT.open("w") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with HELDOUT_OUT.open("w") as f:
        for row in heldout_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "source": str(SRC.relative_to(PACK_BUILDER)),
        "seed": SEED,
        "heldout_fraction": HELDOUT_FRAC,
        "total_rows": len(rows),
        "train_rows": len(train_rows),
        "heldout_rows": len(heldout_rows),
        "per_language_total": dict(sorted(Counter(r.get("language", "unknown") for r in rows).items())),
        "per_language_heldout": dict(sorted(heldout_per_lang.items())),
        "train_output": str(TRAIN_OUT.relative_to(PACK_BUILDER)),
        "heldout_output": str(HELDOUT_OUT.relative_to(PACK_BUILDER)),
    }
    META_OUT.write_text(json.dumps(meta, indent=2) + "\n")

    print(f"\nWrote {TRAIN_OUT.relative_to(PACK_BUILDER)}: {len(train_rows)} rows")
    print(f"Wrote {HELDOUT_OUT.relative_to(PACK_BUILDER)}: {len(heldout_rows)} rows")
    print(f"Wrote {META_OUT.relative_to(PACK_BUILDER)} (per-language counts)")


if __name__ == "__main__":
    main()

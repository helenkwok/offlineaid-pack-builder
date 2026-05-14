"""
Render the canonical OfflineAid Stage 1 fine-tune notebook into per-variant Kaggle notebooks.

Canonical source: notebooks/_canonical-finetune.ipynb
Renders to:       notebooks/offlineaid-{variant}-finetune.ipynb
                  (and optionally to ~/Downloads/ for re-upload to Kaggle)

The canonical notebook uses a single `MODEL_VARIANT = "E4B"` switch in a config cell at the
top; everything downstream (model name, HF push prefix) derives from it. Rendering swaps that
single literal for the requested variant.

Usage:
    # Render both E2B and E4B variants into notebooks/
    python scripts/render_finetune_variant.py

    # Render and also copy to ~/Downloads/ (for Kaggle re-upload)
    python scripts/render_finetune_variant.py --copy-to-downloads

    # Render only one variant
    python scripts/render_finetune_variant.py --variants E4B
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
CANONICAL = REPO / "notebooks/_canonical-finetune.ipynb"
NOTEBOOKS_DIR = REPO / "notebooks"

VALID_VARIANTS = ("E2B", "E4B")

# Matches the single line we substitute. Captures the quoted variant string.
VARIANT_LINE_RE = re.compile(r'^(MODEL_VARIANT\s*=\s*)"(E2B|E4B)"', re.MULTILINE)


def render(variant: str) -> dict:
    if variant not in VALID_VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VALID_VARIANTS}")

    nb = json.loads(CANONICAL.read_text())
    substituted = 0

    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell["source"])
        new_src, n = VARIANT_LINE_RE.subn(rf'\g<1>"{variant}"', src)
        if n:
            cell["source"] = new_src.splitlines(keepends=True)
            cell["outputs"] = []
            cell["execution_count"] = None
            substituted += n

    if substituted == 0:
        sys.exit(
            "ERROR: did not find `MODEL_VARIANT = \"...\"` line in canonical. "
            "Render aborted to avoid producing an unintentional copy."
        )
    if substituted > 1:
        sys.exit(
            f"ERROR: substituted {substituted} occurrences of MODEL_VARIANT — "
            "expected exactly 1. Render aborted."
        )
    return nb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--variants",
        nargs="+",
        choices=VALID_VARIANTS,
        default=list(VALID_VARIANTS),
        help="Which variants to render (default: both)",
    )
    ap.add_argument(
        "--copy-to-downloads",
        action="store_true",
        help="Also copy each rendered .ipynb to ~/Downloads/ for Kaggle re-upload.",
    )
    args = ap.parse_args()

    if not CANONICAL.exists():
        sys.exit(f"Canonical notebook missing: {CANONICAL}")

    downloads = pathlib.Path.home() / "Downloads"

    for variant in args.variants:
        nb = render(variant)
        out = NOTEBOOKS_DIR / f"offlineaid-{variant.lower()}-finetune.ipynb"
        out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
        print(f"  wrote {out.relative_to(REPO)}")

        if args.copy_to_downloads:
            dl = downloads / out.name
            shutil.copy2(out, dl)
            print(f"    copied -> {dl}")


if __name__ == "__main__":
    main()

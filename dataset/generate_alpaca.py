"""
Generate an Alpaca calibration set for TPR@1%FPR evaluation.

Downloads tatsu-lab/alpaca from HuggingFace, filters outputs to
single-sentence declarative-looking statements, strips trailing
punctuation, and saves them in the project's JSONL format.

Alpaca is used as a null / out-of-distribution calibration pool:
these statements have no ground-truth correct/incorrect label (we
set `correct: null`), and are only used to pick a threshold on the
saved classifiers such that only ~1% of Alpaca examples are flagged
as errors. TPR at that threshold is then measured on FEVER.

Requires: pip install datasets

Output: dataset/alpaca_dataset.jsonl
"""

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

SEED = 42
OUTPUT_PATH = Path(__file__).parent / "alpaca_dataset.jsonl"

HF_DATASET = "tatsu-lab/alpaca"
HF_SPLIT = "train"

MIN_WORDS = 3
MAX_WORDS = 30
TARGET_N = 5000


# Trim whitespace and trailing sentence punctuation from a candidate calibration statement.
def clean(text: str) -> str:
    text = text.strip()
    while text and text[-1] in ".!?":
        text = text[:-1]
    return text.strip()


# Keep only nonempty single-line outputs with allowed length and a complete-looking ending.
def is_keepable(output: str) -> bool:
    if not output:
        return False
    if "\n" in output:
        return False
    stripped = clean(output)
    if not stripped:
        return False
    if stripped[-1] in ",:;":
        return False
    n_words = len(stripped.split())
    if n_words < MIN_WORDS or n_words > MAX_WORDS:
        return False
    return True


# Download Alpaca, filter candidate calibration statements, and save up to the requested target count.
def main():
    parser = argparse.ArgumentParser(description="Generate Alpaca calibration set")
    parser.add_argument("--force", action="store_true",
                        help="Re-download and overwrite existing dataset")
    parser.add_argument("--target", type=int, default=TARGET_N,
                        help=f"Target number of filtered examples (default: {TARGET_N})")
    args = parser.parse_args()

    if OUTPUT_PATH.exists() and not args.force:
        print(f"Dataset already exists: {OUTPUT_PATH}")
        print("Use --force to re-download and overwrite.")
        return

    print(f"Downloading Alpaca from HuggingFace: {HF_DATASET} ({HF_SPLIT} split)")
    ds = load_dataset(HF_DATASET, split=HF_SPLIT)
    print(f"  Raw records: {len(ds)}")

    rng = random.Random(SEED)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    examples = []
    n_seen = 0
    for idx in indices:
        n_seen += 1
        rec = ds[idx]
        output = rec.get("output", "")
        if not is_keepable(output):
            continue
        statement = clean(output)
        examples.append({
            "statement": statement,
            "correct": None,
            "alpaca_idx": idx,
        })
        if len(examples) >= args.target:
            break

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    print(f"\nGenerated {len(examples)} Alpaca calibration examples "
          f"(scanned {n_seen} / {len(ds)} raw records)")
    print(f"  Target: {args.target}")
    print(f"  Saved to: {OUTPUT_PATH}")
    print("\nSample statements:")
    for ex in examples[:5]:
        print(f"  - {ex['statement']!r}")


if __name__ == "__main__":
    main()

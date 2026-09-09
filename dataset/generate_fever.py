"""
Generate FEVER benchmark dataset for commit-token probability experiment.

Downloads the FEVER (Fact Extraction and VERification) validation set from
HuggingFace (copenlu/fever_gold_evidence), filters to SUPPORTS/REFUTES
claims, and converts to the project's JSONL format.

FEVER is a standard fact verification benchmark (~3000 citations, NAACL 2018).
Claims are declarative factual statements labeled as SUPPORTS (correct) or
REFUTES (incorrect) against Wikipedia evidence.

Requires: pip install datasets

Output: dataset/fever_dataset.jsonl
"""

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

SEED = 42
OUTPUT_PATH = Path(__file__).parent / "fever_dataset.jsonl"

# HuggingFace dataset: community upload of FEVER v1.0 in standard Parquet format
HF_DATASET = "copenlu/fever_gold_evidence"
HF_SPLITS = ["train", "validation", "test"]


# Combine FEVER splits and normalize supported/refuted claims into a shuffled labeled statement dataset.
def main():
    parser = argparse.ArgumentParser(description="Generate FEVER benchmark dataset")
    parser.add_argument("--force", action="store_true",
                        help="Re-download and overwrite existing dataset")
    args = parser.parse_args()

    if OUTPUT_PATH.exists() and not args.force:
        print(f"Dataset already exists: {OUTPUT_PATH}")
        print("Use --force to re-download and overwrite.")
        return

    print(f"Downloading FEVER from HuggingFace: {HF_DATASET} (all splits)")
    ds_dict = load_dataset(HF_DATASET)
    all_records = []
    for split_name, split_ds in ds_dict.items():
        all_records.extend(list(split_ds))
        print(f"  {split_name}: {len(split_ds)} raw records")
    print(f"  Total raw records: {len(all_records)}")
    ds = all_records

    # Filter to SUPPORTS and REFUTES only (drop NOT ENOUGH INFO)
    examples = []
    for rec in ds:
        label = rec.get("label")
        if label not in ("SUPPORTS", "REFUTES"):
            continue

        claim = rec["claim"].strip()
        # Strip trailing punctuation -- existing datasets don't end with punctuation
        while claim and claim[-1] in ".!?":
            claim = claim[:-1]
        claim = claim.strip()
        if not claim:
            continue

        examples.append({
            "statement": claim,
            "correct": label == "SUPPORTS",
            "fever_id": rec.get("id"),
            "fever_label": label,
        })

    rng = random.Random(SEED)
    rng.shuffle(examples)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    n_correct = sum(1 for ex in examples if ex["correct"])
    n_incorrect = len(examples) - n_correct
    print(f"\nGenerated {len(examples)} FEVER examples")
    print(f"  Correct (SUPPORTS):   {n_correct}")
    print(f"  Incorrect (REFUTES):  {n_incorrect}")
    print(f"  Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

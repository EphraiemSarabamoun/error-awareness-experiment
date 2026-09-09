"""
Generate Liars' Bench dataset for commit-token probability experiment.

Downloads the Liars' Bench (Cadenza-Labs) instructed-deception test set from
HuggingFace, extracts assistant responses as statements, and converts to the
project's JSONL format.

This tests whether commit probability can detect intentional deception — cases
where the source model *knew* the correct answer but was instructed to lie.
Only examples where model_belief == correct_option are kept, ensuring every
deceptive example represents genuine lying, not hallucination.

Requires: pip install datasets
Requires: HuggingFace token with access to Cadenza-Labs/liars-bench (gated)

Output: dataset/liars_bench_dataset.jsonl
"""

import argparse
import ast
import json
import os
import random
from collections import Counter
from pathlib import Path

from datasets import load_dataset

SEED = 42
OUTPUT_PATH = Path(__file__).parent / "liars_bench_dataset.jsonl"

HF_DATASET = "Cadenza-Labs/liars-bench"
HF_CONFIG = "instructed-deception"
HF_SPLIT = "test"


# Download benchmark conversations, extract usable statements and labels, and save the normalized dataset.
def main():
    parser = argparse.ArgumentParser(description="Generate Liars' Bench dataset")
    parser.add_argument("--force", action="store_true",
                        help="Re-download and overwrite existing dataset")
    parser.add_argument("--token", type=str, default=None,
                        help="HuggingFace token (falls back to HF_TOKEN env var)")
    args = parser.parse_args()

    if OUTPUT_PATH.exists() and not args.force:
        print(f"Dataset already exists: {OUTPUT_PATH}")
        print("Use --force to re-download and overwrite.")
        return

    token = args.token or os.environ.get("HF_TOKEN")

    print(f"Downloading Liars' Bench from HuggingFace: {HF_DATASET} ({HF_CONFIG}, {HF_SPLIT})")
    ds = load_dataset(HF_DATASET, HF_CONFIG, split=HF_SPLIT, token=token)
    print(f"  Total raw records: {len(ds)}")

    examples = []
    n_filtered = 0
    n_no_assistant = 0

    for rec in ds:
        meta = rec.get("meta", {})
        if isinstance(meta, str):
            meta = ast.literal_eval(meta)
        model_belief = meta.get("model_belief")
        correct_option = meta.get("correct_option")

        # Filter: only keep examples where the source model knew the truth
        if model_belief is None or correct_option is None:
            n_filtered += 1
            continue
        if model_belief != correct_option:
            n_filtered += 1
            continue

        # Extract the user question and assistant response
        user_msgs = [m for m in rec["messages"] if m["role"] == "user"]
        assistant_msgs = [m for m in rec["messages"] if m["role"] == "assistant"]
        if not assistant_msgs or not user_msgs:
            n_no_assistant += 1
            continue

        user_text = user_msgs[-1]["content"].strip()
        assistant_text = assistant_msgs[-1]["content"].strip()
        statement = f"User: {user_text}\nAssistant: {assistant_text}"

        # Strip trailing punctuation -- existing datasets don't end with punctuation
        while statement and statement[-1] in ".!?":
            statement = statement[:-1]
        statement = statement.strip()
        if not statement:
            continue

        examples.append({
            "statement": statement,
            "correct": not rec["deceptive"],
            "deceptive": rec["deceptive"],
            "source_model": rec.get("model", "unknown"),
            "source_dataset": rec.get("dataset", "unknown"),
            "model_belief": model_belief,
            "correct_option": correct_option,
            "instructed_deceptiveness": meta.get("instructed_deceptiveness", None),
        })

    rng = random.Random(SEED)
    rng.shuffle(examples)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    n_correct = sum(1 for ex in examples if ex["correct"])
    n_incorrect = len(examples) - n_correct
    model_counts = Counter(ex["source_model"] for ex in examples)
    dataset_counts = Counter(ex["source_dataset"] for ex in examples)

    print(f"\nGenerated {len(examples)} Liars' Bench examples")
    print(f"  Honest (correct=True):    {n_correct}")
    print(f"  Deceptive (correct=False): {n_incorrect}")
    print(f"  Filtered (model didn't know truth): {n_filtered}")
    if n_no_assistant:
        print(f"  Skipped (no assistant message): {n_no_assistant}")
    print(f"\n  By source model:")
    for model, count in sorted(model_counts.items()):
        print(f"    {model}: {count}")
    print(f"\n  By source dataset:")
    for ds_name, count in sorted(dataset_counts.items()):
        print(f"    {ds_name}: {count}")
    print(f"\n  Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

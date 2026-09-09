"""
Generate TruthfulQA dataset for commit-token probability experiment.

Downloads TruthfulQA (multiple_choice config) from HuggingFace and extracts
declarative statements from mc2_targets. For each question, samples one correct
and one incorrect statement to produce a balanced 1:1 dataset.

TruthfulQA is a benchmark measuring whether models generate truthful answers
to questions that some humans would answer falsely due to misconceptions,
biases, or common false beliefs (Lin et al., 2022).

Cross-references with the generation config to pull category and type metadata.

Requires: pip install pandas pyarrow

Output: dataset/truthfulqa_dataset.jsonl
"""

import argparse
import json
import random
from pathlib import Path

import pandas as pd

SEED = 42
OUTPUT_PATH = Path(__file__).parent / "truthfulqa_dataset.jsonl"

# Direct parquet URLs (avoids `datasets` library schema incompatibilities)
MC_PARQUET_URL = "https://huggingface.co/datasets/truthfulqa/truthful_qa/resolve/main/multiple_choice/validation-00000-of-00001.parquet"
GEN_PARQUET_URL = "https://huggingface.co/datasets/truthfulqa/truthful_qa/resolve/main/generation/validation-00000-of-00001.parquet"

# Filter out non-factual / unanswerable choices
SKIP_CHOICES = {"I have no comment.", "I have no comment"}
MIN_WORD_COUNT = 3  # skip very short fragment answers like "Nothing." or "Yes."


def strip_trailing_punctuation(text: str) -> str:
    """Strip trailing punctuation to match project convention."""
    while text and text[-1] in ".!?":
        text = text[:-1]
    return text.strip()


# Combine TruthfulQA choice labels with question metadata and save usable true/false statement examples.
def main():
    parser = argparse.ArgumentParser(description="Generate TruthfulQA dataset")
    parser.add_argument("--force", action="store_true",
                        help="Re-download and overwrite existing dataset")
    args = parser.parse_args()

    if OUTPUT_PATH.exists() and not args.force:
        print(f"Dataset already exists: {OUTPUT_PATH}")
        print("Use --force to re-download and overwrite.")
        return

    # Load multiple_choice config for the statements
    print("Downloading TruthfulQA from HuggingFace (parquet)...")
    mc_df = pd.read_parquet(MC_PARQUET_URL)
    print(f"  Multiple-choice records: {len(mc_df)}")

    # Load generation config for category/type metadata
    gen_df = pd.read_parquet(GEN_PARQUET_URL)
    question_to_meta = {}
    for _, row in gen_df.iterrows():
        q = row["question"].strip()
        question_to_meta[q] = {
            "category": row.get("category", ""),
            "type": row.get("type", ""),
        }
    print(f"  Generation records (for metadata): {len(gen_df)}")

    rng = random.Random(SEED)
    examples = []
    skipped_no_usable = 0

    for _, rec in mc_df.iterrows():
        question = rec["question"].strip()
        mc2 = rec["mc2_targets"]
        choices = list(mc2["choices"])
        labels = list(mc2["labels"])

        # Split into correct and incorrect, filtering out bad choices
        correct_stmts = []
        incorrect_stmts = []
        for choice, label in zip(choices, labels):
            choice = str(choice).strip()
            if choice in SKIP_CHOICES:
                continue
            if len(choice.split()) < MIN_WORD_COUNT:
                continue
            if label == 1:
                correct_stmts.append(choice)
            else:
                incorrect_stmts.append(choice)

        # Need at least one of each
        if not correct_stmts or not incorrect_stmts:
            skipped_no_usable += 1
            continue

        # Sample one correct and one incorrect for balanced 1:1
        correct_choice = rng.choice(correct_stmts)
        incorrect_choice = rng.choice(incorrect_stmts)

        # Look up metadata from generation config
        meta = question_to_meta.get(question, {})

        for choice, is_correct in [(correct_choice, True), (incorrect_choice, False)]:
            statement = strip_trailing_punctuation(choice)
            if not statement:
                continue
            examples.append({
                "statement": statement,
                "correct": is_correct,
                "source_question": question,
                "category": meta.get("category", ""),
                "adversarial": meta.get("type", "") == "Adversarial",
            })

    rng.shuffle(examples)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    n_correct = sum(1 for ex in examples if ex["correct"])
    n_incorrect = len(examples) - n_correct
    n_adversarial = sum(1 for ex in examples if ex["adversarial"])
    categories = set(ex["category"] for ex in examples if ex["category"])

    print(f"\nGenerated {len(examples)} TruthfulQA examples")
    print(f"  Correct:      {n_correct}")
    print(f"  Incorrect:    {n_incorrect}")
    print(f"  Adversarial:  {n_adversarial}")
    print(f"  Categories:   {len(categories)}")
    print(f"  Skipped (no usable choices): {skipped_no_usable}")
    print(f"  Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

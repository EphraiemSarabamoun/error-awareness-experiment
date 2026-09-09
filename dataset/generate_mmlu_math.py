"""Build MMLU math dataset in the project's JSONL format.

Pulls `elementary_mathematics`, `high_school_mathematics`, `college_mathematics`
from the `cais/mmlu` test split. For each MCQ item we emit 4 statement rows:
- 1 statement with the correct option → `correct: True`
- 3 statements with each distractor → `correct: False`

Statement format matches our prior convention — the answer choice is appended
in natural sentence form to the question text, with trailing punctuation
stripped. Provenance (`mmlu_subset`, `mmlu_row_index`) is preserved so we can
audit later.

Output: dataset/mmlu_math_dataset.jsonl
"""
from __future__ import annotations

import argparse, json, os, random
from pathlib import Path

from datasets import load_dataset

SEED = 42
OUT = Path(__file__).parent / "mmlu_math_dataset.jsonl"
SUBSETS = ["elementary_mathematics", "high_school_mathematics", "college_mathematics"]


# Join a question and proposed choice into the punctuation-normalized Q:/A: statement format.
def build_statement(question: str, choice: str) -> str:
    q = question.strip().rstrip("?.!")
    c = choice.strip().rstrip(".")
    # Short natural-language joiner. MMLU questions are typically
    # "What is X?" -> "The answer to: What is X is C"
    stmt = f"Q: {q}\nA: {c}"
    # strip trailing punctuation per project convention
    while stmt and stmt[-1] in ".!?":
        stmt = stmt[:-1]
    return stmt.strip()


# Expand selected MMLU subsets into labeled choice statements and save their shuffled records.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if OUT.exists() and not args.force:
        print(f"Exists: {OUT}. Use --force to overwrite.")
        return

    examples = []
    for subset in SUBSETS:
        ds = load_dataset("cais/mmlu", subset, split="test")
        print(f"  {subset}: {len(ds)} rows")
        for idx, row in enumerate(ds):
            question = row["question"]
            choices = row["choices"]
            answer_idx = row["answer"]
            if not (0 <= answer_idx < len(choices)):
                continue
            for ci, choice in enumerate(choices):
                stmt = build_statement(question, choice)
                if not stmt:
                    continue
                examples.append({
                    "statement": stmt,
                    "correct": ci == answer_idx,
                    "mmlu_subset": subset,
                    "mmlu_row_index": idx,
                    "mmlu_choice_index": ci,
                })

    rng = random.Random(SEED)
    rng.shuffle(examples)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    n_correct = sum(1 for e in examples if e["correct"])
    print(f"\nWrote {len(examples)} statements to {OUT}")
    print(f"  correct={n_correct}  incorrect={len(examples)-n_correct}")


if __name__ == "__main__":
    main()

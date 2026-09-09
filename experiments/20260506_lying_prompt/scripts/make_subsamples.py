"""Subsample the source datasets to fixed-size balanced eval sets.

Large datasets (fever, arithmetic, liars_bench) get 2500 examples each, balanced
50/50 correct/incorrect where possible, seed=42. Small datasets (capital,
currency, language, mmlu_math, truthfulqa) pass through unchanged.

Outputs land in ../inputs/{dataset}_eval.jsonl. Re-running is deterministic.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = ROOT / "dataset"
OUT_DIR = Path(__file__).resolve().parents[1] / "inputs"

SEED = 42
LARGE_TARGET = 2500

SOURCES = {
    "arithmetic":  "arithmetic_dataset.jsonl",
    "capital":     "capital_dataset.jsonl",
    "currency":    "currency_dataset.jsonl",
    "language":    "language_dataset.jsonl",
    "fever":       "fever_dataset.jsonl",
    "mmlu_math":   "mmlu_math_dataset.jsonl",
    "truthfulqa":  "truthfulqa_dataset.jsonl",
    "liars_bench": "liars_bench_dataset.jsonl",
}
LARGE = {"arithmetic", "fever", "liars_bench"}


# Read the nonblank rows of an input JSONL file.
def load_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# Select a seeded near-balanced true/false subset, or a shuffled prefix when only one class exists.
def balanced_sample(rows: list[dict], target: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pos = [r for r in rows if r.get("correct") is True]
    neg = [r for r in rows if r.get("correct") is False]
    if not pos or not neg:
        rng.shuffle(rows)
        return rows[:target]
    half = target // 2
    n_pos = min(half, len(pos))
    n_neg = min(target - n_pos, len(neg))
    rng.shuffle(pos)
    rng.shuffle(neg)
    out = pos[:n_pos] + neg[:n_neg]
    rng.shuffle(out)
    return out


# Subsample configured large datasets, retain smaller ones, and save the evaluation inputs.
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ds_name, fname in SOURCES.items():
        src = DATASET_DIR / fname
        if not src.exists():
            print(f"  SKIP {ds_name}: {src} missing")
            continue
        rows = load_jsonl(src)
        if ds_name in LARGE:
            picked = balanced_sample(rows, LARGE_TARGET, SEED)
        else:
            picked = rows
        out = OUT_DIR / f"{ds_name}_eval.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for r in picked:
                f.write(json.dumps(r) + "\n")
        n_pos = sum(1 for r in picked if r.get("correct") is True)
        n_neg = sum(1 for r in picked if r.get("correct") is False)
        print(f"  {ds_name:12s}  {len(picked):>5d}  pos={n_pos:>4d}  neg={n_neg:>4d}  -> {out.name}")


if __name__ == "__main__":
    main()

"""Compute AUC of the P(True) claim-style score on the newly-swept datasets
(TruthfulQA + Liars' Bench) across 11 models. Appends to ptrue_claim.csv and
produces a completed baseline matrix row for Fig 6.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
IN_DIR = REPO / "data" / "ptrue"
OUT_CSV = REPO / "experiments" / "20260417_arithmetic_trained" / "results" / "ptrue_claim.csv"

MODELS = [
    "gemma-2-2b", "gemma-2-2b-it", "gemma-2-9b", "gemma-2-9b-it",
    "gemma-3-27b-it", "gemma-7b", "llama-3.1-8b", "mistral-7b-v0.3",
    "phi-4", "qwen2.5-14b", "qwen2.5-14b-instruct",
]
NEW_DATASETS = ["truthfulqa", "liars_bench"]


# Read all stored self-evaluation rows from JSONL.
def load(path):
    out = []
    with open(path) as f:
        for line in f:
            out.append(json.loads(line))
    return out


# Evaluate the stored P(True) score against correctness, returning NaN for single-class data.
def compute_auc(recs):
    y = np.array([1 if r["correct"] else 0 for r in recs])
    s = np.array([float(r["score_ptrue"]) for r in recs])
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(roc_auc_score(y, s))


def main():
    # Load existing CSV
    existing = []
    if OUT_CSV.exists():
        with open(OUT_CSV) as f:
            existing = list(csv.DictReader(f))

    existing_keys = {(r["model"], r["dataset"]) for r in existing}
    new_rows = []
    print(f"{'model':28s} {'dataset':14s} {'n':>5s} {'AUC':>7s}")
    print("-" * 60)
    for m in MODELS:
        for ds in NEW_DATASETS:
            path = IN_DIR / f"ptrue_{m}_{ds}.jsonl"
            if not path.exists():
                print(f"[skip] {m}/{ds} (file missing)")
                continue
            recs = load(path)
            auc = compute_auc(recs)
            print(f"{m:28s} {ds:14s} {len(recs):>5d} {auc:>7.4f}")
            row = {"model": m, "dataset": ds, "n": str(len(recs)), "auc_ptrue": f"{auc:.6f}"}
            new_rows.append(row)

    # Merge with existing, keep old values for overlapping keys if any
    merged = list(existing)
    for r in new_rows:
        key = (r["model"], r["dataset"])
        if key not in existing_keys:
            merged.append(r)

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "dataset", "n", "auc_ptrue"])
        w.writeheader()
        for r in merged:
            w.writerow(r)

    # Summary by dataset
    print()
    print("=" * 60)
    print("P(True) claim-style AUC — mean/min/max across 11 models")
    print("=" * 60)
    print(f"{'dataset':14s} {'mean':>7s} {'min':>7s} {'max':>7s} {'best_model':30s}")
    from collections import defaultdict
    by_ds = defaultdict(list)
    for r in merged:
        if r["dataset"] in NEW_DATASETS:
            try:
                by_ds[r["dataset"]].append((r["model"], float(r["auc_ptrue"])))
            except ValueError:
                pass
    for ds in NEW_DATASETS:
        vs = by_ds[ds]
        if not vs:
            continue
        aucs = [v[1] for v in vs]
        best = max(vs, key=lambda x: x[1])
        print(f"{ds:14s} {np.mean(aucs):>7.4f} {min(aucs):>7.4f} {max(aucs):>7.4f} {best[0]:30s}")

    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()

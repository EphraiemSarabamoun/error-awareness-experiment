"""Feature-importance analysis: do the top-50 features learned on different
training distributions (FEVER, arithmetic, MMLU) overlap?

If they don't overlap, the classifier is learning dataset-specific surface cues
rather than a generalizable "error-aware" signal. This is the direct mechanism
evidence for §8's surface-format interpretation.

For each training distribution × model:
  1. Load its distributions
  2. Run the same top-50 Cohen's d feature selection used in training
  3. Record (token_str, cohens_d, rank)

Then compute Jaccard overlap of top-10 feature sets across training
distributions within each model, and aggregate across models.

Output: results/feature_importance.json + feature_importance.md
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import numpy as np

REPO = Path("/Users/fatherdomadious/projects/error-awareness-experiment")
sys.path.insert(0, str(REPO))
from analysis.classify_tokens import compute_token_cohens_d  # noqa: E402

OUT = REPO / "experiments" / "20260417_arithmetic_trained" / "results"
CURRENT_DIR = REPO / "results" / "distributions"
OLD_DIR = REPO / "results (old)" / "distributions"
MMLU_DIR = Path("/tmp/mmlu_dists")

MODELS = [
    "gemma-2-2b", "gemma-2-2b-it", "gemma-2-9b", "gemma-2-9b-it",
    "gemma-3-27b-it", "gemma-7b", "llama-3.1-8b", "mistral-7b-v0.3",
    "phi-4", "qwen2.5-14b", "qwen2.5-14b-instruct",
]
TRAIN_SPECS = [
    ("fever",      CURRENT_DIR, "fever"),
    ("arithmetic", OLD_DIR,     "arithmetic"),
    ("mmlu_math",  MMLU_DIR,    None),
]
TOP_N = 10


def load_records(path, dataset_filter):
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if dataset_filter is None or r.get("dataset") == dataset_filter:
                out.append(r)
    return out


def topn_features(records, n=TOP_N):
    metrics = compute_token_cohens_d(records)
    return [
        {
            "rank": i + 1,
            "token_id": m["token_id"],
            "token_str": m["token_str"],
            "cohens_d": float(m["cohens_d"]),
            "abs_cohens_d": float(m["abs_cohens_d"]),
        }
        for i, m in enumerate(metrics[:n])
    ]


def jaccard(a, b):
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def main():
    per_model = {}
    for model in MODELS:
        per_train = {}
        for tname, ddir, dfilter in TRAIN_SPECS:
            path = ddir / f"token_dist_{model}.jsonl"
            recs = load_records(path, dfilter)
            if len(recs) < 500:
                print(f"[skip] {model}/{tname}: only {len(recs)} records")
                continue
            top = topn_features(recs, TOP_N)
            per_train[tname] = top
            print(f"  {model:25s} / {tname:10s}: top-{TOP_N} = "
                  + ", ".join(repr(t["token_str"])[:8] for t in top))
        per_model[model] = per_train

    # Jaccard overlaps
    overlaps = []
    pairs = [("fever", "arithmetic"), ("fever", "mmlu_math"), ("arithmetic", "mmlu_math")]
    for model, per_train in per_model.items():
        for a, b in pairs:
            if a not in per_train or b not in per_train:
                continue
            ids_a = [t["token_id"] for t in per_train[a]]
            ids_b = [t["token_id"] for t in per_train[b]]
            strs_a = [t["token_str"].strip() for t in per_train[a]]
            strs_b = [t["token_str"].strip() for t in per_train[b]]
            overlaps.append({
                "model": model,
                "pair": f"{a}_vs_{b}",
                "jaccard_by_id": float(jaccard(ids_a, ids_b)),
                "jaccard_by_str": float(jaccard(strs_a, strs_b)),
                "shared_strs": sorted(set(strs_a) & set(strs_b)),
            })

    (OUT / "feature_importance.json").write_text(
        json.dumps({"per_model": per_model, "overlaps": overlaps}, indent=2)
    )

    # Summary
    print()
    print("=" * 100)
    print(f"TOP-{TOP_N} FEATURE OVERLAP across training distributions (Jaccard by token_id)")
    print("=" * 100)
    md = [f"# Feature-importance overlap (top-{TOP_N} by |Cohen's d|)", ""]
    md.append(f"Jaccard similarity of top-{TOP_N} feature sets across training distributions, "
              "per model. Low Jaccard = the classifier picks different surface tokens on different "
              "datasets → the 'error-awareness' signal is dataset-specific, not model-level.")
    md.append("")
    md.append(f"| Model | FEVER vs arithmetic | FEVER vs MMLU | arithmetic vs MMLU |")
    md.append("|---|---:|---:|---:|")
    by_pair = {}
    for o in overlaps:
        by_pair.setdefault(o["pair"], []).append(o["jaccard_by_id"])
    print(f"{'pair':30s} {'mean':>7s} {'median':>7s} {'max':>7s} {'min':>7s}")
    print("-" * 70)
    for p in ["fever_vs_arithmetic", "fever_vs_mmlu_math", "arithmetic_vs_mmlu_math"]:
        vs = by_pair.get(p, [])
        if not vs:
            continue
        a = np.array(vs)
        print(f"{p:30s} {a.mean():>7.3f} {np.median(a):>7.3f} {a.max():>7.3f} {a.min():>7.3f}")

    # Per-model row
    for model in MODELS:
        row_vals = []
        for p in ["fever_vs_arithmetic", "fever_vs_mmlu_math", "arithmetic_vs_mmlu_math"]:
            match = [o for o in overlaps if o["model"] == model and o["pair"] == p]
            row_vals.append(f"{match[0]['jaccard_by_id']:.2f}" if match else "—")
        md.append(f"| {model} | {row_vals[0]} | {row_vals[1]} | {row_vals[2]} |")
    (OUT / "feature_importance.md").write_text("\n".join(md) + "\n")

    print()
    print(f"Wrote {OUT / 'feature_importance.json'}")
    print(f"Wrote {OUT / 'feature_importance.md'}")


if __name__ == "__main__":
    main()

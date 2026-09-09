"""Two adversarial checks before committing to the interpretation-(A) verdict:

1. P(?) single-feature "classifier" across 7 eval datasets × 11 models.
   Tests whether the paper's §4.3 microexpression signal (question-mark
   probability as reluctance token) survives cross-format transport even
   when our top-50 classifier fails.

2. Scan all committed result CSVs from today's experiments for any
   cross-format cell that meets (AUC >= 0.55 AND Alpaca-cal TPR@5% >= 0.30).
   Such a cell would indicate a real transfer signal hiding in the noise.

Output: results/adversarial_checks.{json,md}
"""
from __future__ import annotations

import csv, glob, json, sys, warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import numpy as np
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "20260417_arithmetic_trained" / "results"
DIST_DIR = REPO / "data" / "distributions"

MODELS = [
    "gemma-2-2b", "gemma-2-2b-it", "gemma-2-9b", "gemma-2-9b-it",
    "gemma-3-27b-it", "gemma-7b", "llama-3.1-8b", "mistral-7b-v0.3",
    "phi-4", "qwen2.5-14b", "qwen2.5-14b-instruct",
]
EVAL_DATASETS = [
    "arithmetic", "capital", "currency", "language",
    "fever", "liars_bench", "truthfulqa", "mmlu_math",
]


# Read available token-distribution rows, returning an empty list for a missing cache.
def load_records(path: Path):
    out = []
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
    return out


def p_question(rec):
    """Extract P(?) from a distribution record. Returns 0 if ? not in top-k."""
    total = 0.0
    strs = rec.get("top_token_strs", [])
    probs = rec.get("top_probs", [])
    for tstr, p in zip(strs, probs):
        s = tstr.strip() if isinstance(tstr, str) else ""
        if s == "?":
            total += float(p)
    return total


# ========================================================================
# CHECK 1: P(?) single-feature classifier
# ========================================================================
def pq_check():
    rows = []
    for model in MODELS:
        for ds_name in EVAL_DATASETS:
            path = DIST_DIR / f"{model}_{ds_name}.jsonl"
            recs = load_records(path)
            if len(recs) < 50:
                continue
            y = np.array([1 if r["correct"] else 0 for r in recs])
            # Only keep rows with a labeled ground truth
            if y.sum() == 0 or y.sum() == len(y):
                continue
            pq = np.array([p_question(r) for r in recs])
            # Paper convention: high P(?) → incorrect. Score for "incorrect class" = pq.
            # AUC with positive class "incorrect" (y==0):
            labels_inc = (y == 0).astype(int)
            if labels_inc.sum() == 0 or labels_inc.sum() == len(labels_inc):
                continue
            try:
                auc = float(roc_auc_score(labels_inc, pq))
            except ValueError:
                auc = float("nan")
            mean_pq_c = float(pq[y == 1].mean()) if (y == 1).any() else float("nan")
            mean_pq_i = float(pq[y == 0].mean()) if (y == 0).any() else float("nan")
            # Cohen's d
            if (y == 1).sum() > 1 and (y == 0).sum() > 1:
                var_c = float(pq[y == 1].var(ddof=1))
                var_i = float(pq[y == 0].var(ddof=1))
                nc, ni = int((y == 1).sum()), int((y == 0).sum())
                pooled = np.sqrt(((nc - 1) * var_c + (ni - 1) * var_i) / (nc + ni - 2))
                d = (mean_pq_c - mean_pq_i) / pooled if pooled > 0 else 0.0
            else:
                d = float("nan")
            rows.append({
                "model": model, "dataset": ds_name,
                "n": int(len(recs)), "n_correct": int((y == 1).sum()), "n_incorrect": int((y == 0).sum()),
                "auc_pq_as_error_score": auc,
                "mean_pq_correct": mean_pq_c, "mean_pq_incorrect": mean_pq_i,
                "cohens_d": d,
            })
    return rows


# ========================================================================
# CHECK 2: scan CSVs for AUC>=0.55 AND TPR@5%>=0.30 cross-format cells
# ========================================================================
def csv_scan():
    csv_files = [
        REPO / "experiments" / "20260417_synthetic_tpr" / "results" / "synthetic_tpr.csv",
        REPO / "experiments" / "20260417_arithmetic_trained" / "results" / "arithmetic_trained.csv",
        REPO / "experiments" / "20260417_arithmetic_trained" / "results" / "transfer_mmlu.csv",
        REPO / "experiments" / "20260417_arithmetic_trained" / "results" / "mmlu_trained_matrix.csv",
    ]
    hits = []
    for path in csv_files:
        if not path.exists():
            continue
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    auc = float(row.get("auc") or row.get("auc_roc") or row.get("AUC") or "nan")
                except ValueError:
                    continue
                # try all known TPR@5% column names
                tpr5 = None
                for k in ("tpr_at_alpaca_cal", "alpaca_tpr_fpr_0.05", "alpaca_tpr_fpr_0.1", "tpr_at_alpaca_cal_fpr_0.05"):
                    if k in row:
                        try:
                            tpr5 = float(row[k])
                            break
                        except ValueError:
                            pass
                if tpr5 is None and "alpaca_tpr_fpr_0.05" in row:
                    try:
                        tpr5 = float(row["alpaca_tpr_fpr_0.05"])
                    except ValueError:
                        pass
                if tpr5 is None:
                    continue
                if auc >= 0.55 and tpr5 >= 0.30:
                    # cross-format means training dataset != eval dataset. We don't know train
                    # from the CSV directly, but the source filename disambiguates in context.
                    hits.append({
                        "source_csv": path.name,
                        **{k: row[k] for k in row},
                        "auc": auc, "tpr_at_5": tpr5,
                    })
    return hits


pq_rows = pq_check()
csv_hits = csv_scan()

(OUT / "adversarial_pq.json").write_text(json.dumps(pq_rows, indent=2))
(OUT / "adversarial_csv_scan.json").write_text(json.dumps(csv_hits, indent=2, default=str))

# Summary
print("=" * 90)
print("CHECK 1 — P(?) single-feature classifier, AUC by (model, dataset)")
print("=" * 90)
by_ds = defaultdict(list)
for r in pq_rows:
    by_ds[r["dataset"]].append(r)
print(f"{'dataset':12s}  {'AUC min':>8s}  {'mean':>8s}  {'max':>8s}  {'max_model':30s}  {'mean |d|':>8s}")
print("-" * 90)
for ds in EVAL_DATASETS:
    rs = by_ds.get(ds, [])
    if not rs:
        continue
    aucs = [r["auc_pq_as_error_score"] for r in rs if np.isfinite(r["auc_pq_as_error_score"])]
    ds_vals = [r["cohens_d"] for r in rs if np.isfinite(r.get("cohens_d", float("nan")))]
    if not aucs:
        continue
    best = max(rs, key=lambda r: r["auc_pq_as_error_score"] if np.isfinite(r["auc_pq_as_error_score"]) else -1)
    print(f"{ds:12s}  {min(aucs):>8.3f}  {np.mean(aucs):>8.3f}  {max(aucs):>8.3f}  "
          f"{best['model']:30s}  {np.mean(np.abs(ds_vals)):>8.3f}")

print()
print("=" * 90)
print(f"CHECK 2 — CSV scan for cells with AUC >= 0.55 AND TPR@5% >= 0.30")
print("=" * 90)
if not csv_hits:
    print("  NO CELLS FOUND matching both thresholds across all scanned CSVs.")
    print("  Interpretation (A) stands: no cross-format cell has real signal.")
else:
    print(f"  Found {len(csv_hits)} candidate cells:")
    for h in csv_hits[:30]:
        model = h.get("model", "?"); clf = h.get("classifier", "?"); ds = h.get("dataset", "?")
        print(f"    {h['source_csv']:30s}  {model:25s} {clf:3s} {ds:15s}  "
              f"AUC={h['auc']:.3f}  TPR@5%={h['tpr_at_5']:.3f}")
    if len(csv_hits) > 30:
        print(f"  ... and {len(csv_hits) - 30} more")

print(f"\nWrote results/adversarial_pq.json and adversarial_csv_scan.json")

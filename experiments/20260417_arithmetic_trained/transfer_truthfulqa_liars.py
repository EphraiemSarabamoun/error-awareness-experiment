"""Extend arithmetic-trained classifier transfer test to TruthfulQA and Liars' Bench.

Builds on `run.py` from the same experiment. Uses the same arithmetic-trained
classifiers (re-trained fresh in this script per model, same 80/20 split,
seed 42) and scores TruthfulQA + Liars' Bench distributions (which we already
have on disk) with Alpaca-calibrated thresholds across the FPR grid.
"""
from __future__ import annotations

import json, pickle, sys, warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from analysis.classify_tokens import build_features, compute_token_cohens_d, select_top_tokens  # noqa

OUT = REPO / "experiments" / "20260417_arithmetic_trained" / "results"
DIST_DIR = REPO / "data" / "distributions"
ALPACA_DIR = REPO / "data" / "alpaca"
MODELS = [
    "gemma-2-2b", "gemma-2-2b-it", "gemma-2-9b", "gemma-2-9b-it",
    "gemma-3-27b-it", "gemma-7b", "llama-3.1-8b", "mistral-7b-v0.3",
    "phi-4", "qwen2.5-14b", "qwen2.5-14b-instruct",
]
EVAL_DATASETS = ["truthfulqa", "liars_bench"]
FPR_GRID = [0.01, 0.05, 0.10, 0.20]
SEED = 42

# Keep only cached rows matching the requested dataset label.
def load_records(path, dataset):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("dataset") == dataset:
                out.append(r)
    return out

# Build the standardized logistic-regression transfer probe.
def make_lr(): return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=1.0))])
# Build the standardized seeded gradient-boosting transfer probe.
def make_gb(): return Pipeline([("scaler", StandardScaler()), ("clf", GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8, random_state=SEED))])

# Choose the higher empirical quantile for the requested false-positive-rate threshold.
def thr(scores, fpr): return float(np.quantile(scores, 1.0 - fpr, method="higher"))

rows = []
# Read every cached row, returning no records when the file is absent.
def load_all(path):
    out = []
    if not path.exists(): return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
    return out


for model in MODELS:
    arith = load_all(DIST_DIR / f"{model}_arithmetic.jsonl")
    alpaca = load_records(ALPACA_DIR / f"token_dist_{model}.jsonl", "alpaca")
    if len(arith) < 1000 or not alpaca:
        print(f"[skip] {model}: arith={len(arith)} alpaca={len(alpaca)}")
        continue
    y_all = np.array([1 if r["correct"] else 0 for r in arith])
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, _ = next(splitter.split(np.arange(len(arith)), y_all))
    train = [arith[i] for i in train_idx]
    metrics = compute_token_cohens_d(train)
    selected = select_top_tokens(metrics, 50)
    X_train, y_train, _ = build_features(train, selected, mode="combined")
    X_alpaca, _, _ = build_features(alpaca, selected, mode="combined")

    print(f"\n=== {model} ===")
    for clf_name, build in [("gb", make_gb), ("lr", make_lr)]:
        pipe = build()
        pipe.fit(X_train, y_train)
        err_alpaca = 1.0 - pipe.predict_proba(X_alpaca)[:, 1]
        for ds_name in EVAL_DATASETS:
            eval_path = DIST_DIR / f"{model}_{ds_name}.jsonl"
            if not eval_path.exists():
                continue
            recs = load_all(eval_path)
            if not recs:
                continue
            X_e, y_e, _ = build_features(recs, selected, mode="combined")
            err_e = 1.0 - pipe.predict_proba(X_e)[:, 1]
            mask_c = (y_e == 1); mask_i = (y_e == 0)
            ec, ei = err_e[mask_c], err_e[mask_i]
            auc = float(roc_auc_score(y_e, 1.0 - pipe.predict_proba(X_e)[:, 1])) if mask_c.any() and mask_i.any() else float("nan")
            row = {"model": model, "classifier": clf_name, "dataset": ds_name,
                   "n": int(y_e.size), "n_correct": int(mask_c.sum()), "n_incorrect": int(mask_i.sum()),
                   "auc": auc, "alpaca_thresholds": {}}
            parts = [f"AUC={auc:.3f}"]
            for f in FPR_GRID:
                t = thr(err_alpaca, f)
                tpr = float((ei >= t).mean()) if ei.size else float("nan")
                fpr_on = float((ec >= t).mean()) if ec.size else float("nan")
                row["alpaca_thresholds"][f] = {"threshold": t, "tpr": tpr, "fpr_on_target": fpr_on}
                parts.append(f"FPR={f}->TPR={tpr:.3f}")
            rows.append(row)
            print(f"  [{clf_name.upper()}] {ds_name:12s} n={y_e.size:5d} " + "  ".join(parts))

(OUT / "transfer_truthfulqa_liars.json").write_text(json.dumps(rows, indent=2, default=str))

print("\n" + "=" * 90)
print("HEADLINE — arithmetic-trained classifier, Alpaca-calibrated TPR on TruthfulQA / Liars Bench")
print("=" * 90)
by_key = defaultdict(list)
for r in rows: by_key[(r["classifier"], r["dataset"])].append(r)
for (clf, ds), rs in sorted(by_key.items()):
    print(f"\n{clf.upper()} / {ds}")
    for f in FPR_GRID:
        tprs = [r["alpaca_thresholds"][f]["tpr"] for r in rs]
        aucs = [r["auc"] for r in rs]
        best = max(rs, key=lambda r: r["alpaca_thresholds"][f]["tpr"])
        print(f"  FPR={f:.2f}  TPR min={min(tprs):.3f} mean={np.mean(tprs):.3f} max={max(tprs):.3f} ({best['model']}) | AUC mean={np.mean(aucs):.3f}")

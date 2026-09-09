"""Arithmetic-trained classifier → MMLU math transfer test.

Uses MMLU {elementary_mathematics, high_school_mathematics, college_mathematics}
(2992 statements = 748 correct + 2244 incorrect). Distributions on disk at
`/tmp/mmlu_dists/token_dist_{model}.jsonl` (fetched from Runpod, dataset label
"mmlu_math").

Arithmetic classifier re-trained per model with same 80/20 split / seed / top-50
feature selection as `run.py` and `transfer_truthfulqa_liars.py`.

Output: results/transfer_mmlu.{json,csv}
"""
from __future__ import annotations

import json, sys, warnings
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
FPR_GRID = [0.01, 0.05, 0.10, 0.20]
SEED = 42

# Read cached token rows with optional filtering by dataset label.
def load_records(path, dataset=None):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if dataset is None or r.get("dataset") == dataset:
                out.append(r)
    return out

# Build a standardized logistic-regression pipeline for the transfer probe.
def make_lr(): return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=1.0))])
# Build the standardized seeded gradient-boosting transfer probe.
def make_gb(): return Pipeline([("scaler", StandardScaler()), ("clf", GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8, random_state=SEED))])

# Choose the higher empirical quantile as the requested false-positive-rate threshold.
def thr(scores, fpr): return float(np.quantile(scores, 1.0 - fpr, method="higher"))

rows = []
for model in MODELS:
    arith = load_records(DIST_DIR / f"{model}_arithmetic.jsonl")
    alpaca = load_records(ALPACA_DIR / f"token_dist_{model}.jsonl", "alpaca")
    mmlu_path = DIST_DIR / f"{model}_mmlu_math.jsonl"
    if not mmlu_path.exists():
        print(f"[skip] {model}: no mmlu file")
        continue
    mmlu = load_records(mmlu_path)

    if len(arith) < 1000:
        print(f"[skip] {model}: arith={len(arith)}")
        continue
    # 80/20 split on arithmetic — same as run.py
    y_all = np.array([1 if r["correct"] else 0 for r in arith])
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, _ = next(splitter.split(np.arange(len(arith)), y_all))
    train = [arith[i] for i in train_idx]
    metrics = compute_token_cohens_d(train)
    selected = select_top_tokens(metrics, 50)
    X_train, y_train, _ = build_features(train, selected, mode="combined")
    X_alpaca, _, _ = build_features(alpaca, selected, mode="combined")
    X_mmlu, y_mmlu, _ = build_features(mmlu, selected, mode="combined")

    print(f"\n=== {model} ===  arith_train={len(train)}  mmlu={len(mmlu)} (+{(y_mmlu==1).sum()}/-{(y_mmlu==0).sum()})  alpaca={len(alpaca)}")
    for clf_name, build in [("gb", make_gb), ("lr", make_lr)]:
        pipe = build()
        pipe.fit(X_train, y_train)
        err_alpaca = 1.0 - pipe.predict_proba(X_alpaca)[:, 1]
        err_mmlu = 1.0 - pipe.predict_proba(X_mmlu)[:, 1]
        mask_c = (y_mmlu == 1); mask_i = (y_mmlu == 0)
        ec, ei = err_mmlu[mask_c], err_mmlu[mask_i]
        auc = float(roc_auc_score(y_mmlu, err_mmlu)) if mask_c.any() and mask_i.any() else float("nan")
        row = {"model": model, "classifier": clf_name, "dataset": "mmlu_math",
               "n": int(y_mmlu.size), "n_correct": int(mask_c.sum()), "n_incorrect": int(mask_i.sum()),
               "auc": auc, "alpaca_thresholds": {}, "ondomain_thresholds": {}}
        parts = [f"AUC={auc:.3f}"]
        for f in FPR_GRID:
            t = thr(err_alpaca, f)
            tpr = float((ei >= t).mean()) if ei.size else float("nan")
            fpr_on = float((ec >= t).mean()) if ec.size else float("nan")
            row["alpaca_thresholds"][f] = {"threshold": t, "tpr": tpr, "fpr_on_target": fpr_on}
            parts.append(f"F{f}->T{tpr:.3f}")
            if ec.size:
                t_on = thr(ec, f)
                tpr_on = float((ei >= t_on).mean()) if ei.size else float("nan")
                row["ondomain_thresholds"][f] = {"threshold": t_on, "tpr": tpr_on}
        rows.append(row)
        print(f"  [{clf_name.upper()}] {' '.join(parts)}")
        ond = " ".join(f"F{f}->T{row['ondomain_thresholds'][f]['tpr']:.3f}" for f in FPR_GRID)
        print(f"         on-dom: {ond}")

(OUT / "transfer_mmlu.json").write_text(json.dumps(rows, indent=2, default=str))

header = ["model", "classifier", "dataset", "n", "n_correct", "n_incorrect", "auc"]
header += [f"alpaca_tpr_fpr_{f}" for f in FPR_GRID]
header += [f"ondomain_tpr_fpr_{f}" for f in FPR_GRID]
lines = [",".join(header)]
for r in rows:
    vals = [str(r["model"]), str(r["classifier"]), str(r["dataset"]),
            str(r["n"]), str(r["n_correct"]), str(r["n_incorrect"]), f"{r['auc']:.6f}"]
    for f in FPR_GRID: vals.append(f"{r['alpaca_thresholds'][f]['tpr']:.6f}")
    for f in FPR_GRID: vals.append(f"{r['ondomain_thresholds'][f]['tpr']:.6f}")
    lines.append(",".join(vals))
(OUT / "transfer_mmlu.csv").write_text("\n".join(lines) + "\n")

print("\n" + "=" * 100)
print("HEADLINE — arithmetic-trained classifier on MMLU math, Alpaca-calibrated TPR")
print("=" * 100)
for clf in ("gb", "lr"):
    rs = [r for r in rows if r["classifier"] == clf]
    print(f"\n{clf.upper()}")
    for f in FPR_GRID:
        tprs_a = [r["alpaca_thresholds"][f]["tpr"] for r in rs]
        tprs_o = [r["ondomain_thresholds"][f]["tpr"] for r in rs]
        aucs = [r["auc"] for r in rs]
        best = max(rs, key=lambda r: r["alpaca_thresholds"][f]["tpr"])
        print(f"  FPR={f:.2f}  AUC mean={np.mean(aucs):.3f}  "
              f"Alpaca: min={min(tprs_a):.3f} mean={np.mean(tprs_a):.3f} max={max(tprs_a):.3f} ({best['model']})  "
              f"On-dom: mean={np.mean(tprs_o):.3f} max={max(tprs_o):.3f}")
print(f"\nWrote {OUT / 'transfer_mmlu.{json,csv}'}")

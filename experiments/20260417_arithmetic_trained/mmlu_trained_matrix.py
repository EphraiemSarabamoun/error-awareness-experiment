"""MMLU-trained classifier: in-domain + cross-transport to arithmetic/capital/
currency/language. Symmetric to the arithmetic-trained sweep so we have the
full 2-way matrix (arithmetic-trained was already done in transfer_mmlu.py
and run.py's cross-transport section).

For each model:
  1. 80/20 stratified split on MMLU math (2992 rows total).
  2. Select top-50 tokens by |Cohen's d| on the 80% train split.
  3. Train LR + GB with matched hyperparameters.
  4. Evaluate on (a) held-out MMLU test, (b) arithmetic, (c) capital,
     (d) currency, (e) language. Alpaca-calibrated across FPR grid + on-domain.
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
TRANSFER_DATASETS = ["arithmetic", "capital", "currency", "language"]
FPR_GRID = [0.01, 0.05, 0.10, 0.20]
SEED = 42


# Load JSONL rows, optionally retaining only a particular dataset label.
def load_records(path, dataset=None):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if dataset is None or r.get("dataset") == dataset:
                out.append(r)
    return out


# Construct a scaled logistic-regression correctness classifier.
def make_lr(): return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=1.0))])
# Construct the seeded scaled gradient-boosting correctness classifier.
def make_gb(): return Pipeline([("scaler", StandardScaler()), ("clf", GradientBoostingClassifier(
    n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8, random_state=SEED))])


# Choose the higher empirical quantile used as the target false-positive-rate threshold.
def thr(scores, fpr): return float(np.quantile(scores, 1.0 - fpr, method="higher"))


# Compare error detection using Alpaca-calibrated and target-correct-example thresholds.
def eval_block(err_c, err_i, err_alpaca, fprs):
    out = {"alpaca": {}, "ondomain": {}}
    for f in fprs:
        ta = thr(err_alpaca, f)
        out["alpaca"][f] = {"threshold": ta,
                            "tpr": float((err_i >= ta).mean()) if err_i.size else float("nan"),
                            "fpr_on_target": float((err_c >= ta).mean()) if err_c.size else float("nan")}
        if err_c.size:
            td = thr(err_c, f)
            out["ondomain"][f] = {"threshold": td,
                                  "tpr": float((err_i >= td).mean()) if err_i.size else float("nan")}
        else:
            out["ondomain"][f] = {"threshold": float("nan"), "tpr": float("nan")}
    return out


rows = []
for model in MODELS:
    mmlu_path = DIST_DIR / f"{model}_mmlu_math.jsonl"
    alpaca_path = ALPACA_DIR / f"token_dist_{model}.jsonl"
    if not mmlu_path.exists():
        print(f"[skip] {model}: no mmlu distributions")
        continue
    mmlu = load_records(mmlu_path)
    alpaca = load_records(alpaca_path, "alpaca")

    if len(mmlu) < 500:
        print(f"[skip] {model}: mmlu={len(mmlu)}")
        continue
    y_all = np.array([1 if r["correct"] else 0 for r in mmlu])
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(splitter.split(np.arange(len(mmlu)), y_all))
    train = [mmlu[i] for i in train_idx]
    test = [mmlu[i] for i in test_idx]

    metrics = compute_token_cohens_d(train)
    selected = select_top_tokens(metrics, 50)
    X_train, y_train, _ = build_features(train, selected, mode="combined")
    X_test, y_test, _ = build_features(test, selected, mode="combined")
    X_alpaca, _, _ = build_features(alpaca, selected, mode="combined")

    print(f"\n=== {model} ===  mmlu_train={len(train)} mmlu_test={len(test)} alpaca={len(alpaca)}")
    for clf_name, build in [("gb", make_gb), ("lr", make_lr)]:
        pipe = build()
        pipe.fit(X_train, y_train)

        # In-domain MMLU held-out
        proba_t = pipe.predict_proba(X_test)[:, 1]
        err_t = 1.0 - proba_t
        m_c = (y_test == 1); m_i = (y_test == 0)
        auc_t = float(roc_auc_score(y_test, err_t)) if m_c.any() and m_i.any() else float("nan")
        err_alpaca = 1.0 - pipe.predict_proba(X_alpaca)[:, 1]
        tblk = eval_block(err_t[m_c], err_t[m_i], err_alpaca, FPR_GRID)
        rows.append({
            "model": model, "classifier": clf_name, "dataset": "mmlu_math",
            "n": int(y_test.size), "n_correct": int(m_c.sum()), "n_incorrect": int(m_i.sum()),
            "auc": auc_t, "alpaca_thresholds": tblk["alpaca"], "ondomain_thresholds": tblk["ondomain"],
        })
        print(f"  [{clf_name.upper()}] mmlu_math  n={len(test):5d}  AUC={auc_t:.3f}  "
              f"Alpaca F1%={tblk['alpaca'][0.01]['tpr']:.3f} F5%={tblk['alpaca'][0.05]['tpr']:.3f} "
              f"F10%={tblk['alpaca'][0.10]['tpr']:.3f}")

        # Cross-transport to arithmetic / capital / currency / language
        for ds in TRANSFER_DATASETS:
            trans = load_records(DIST_DIR / f"{model}_{ds}.jsonl")
            if not trans:
                continue
            X_tr, y_tr, _ = build_features(trans, selected, mode="combined")
            err_tr = 1.0 - pipe.predict_proba(X_tr)[:, 1]
            mc = (y_tr == 1); mi = (y_tr == 0)
            auc_tr = float(roc_auc_score(y_tr, err_tr)) if mc.any() and mi.any() else float("nan")
            tblk = eval_block(err_tr[mc], err_tr[mi], err_alpaca, FPR_GRID)
            rows.append({
                "model": model, "classifier": clf_name, "dataset": ds,
                "n": int(y_tr.size), "n_correct": int(mc.sum()), "n_incorrect": int(mi.sum()),
                "auc": auc_tr, "alpaca_thresholds": tblk["alpaca"], "ondomain_thresholds": tblk["ondomain"],
                "note": "train=mmlu_math; eval on synthetic dataset",
            })
            print(f"  [{clf_name.upper()}] cross {ds:10s} n={len(trans):5d} AUC={auc_tr:.3f}  "
                  f"Alpaca F5%={tblk['alpaca'][0.05]['tpr']:.3f} F10%={tblk['alpaca'][0.10]['tpr']:.3f}")

(OUT / "mmlu_trained_matrix.json").write_text(json.dumps(rows, indent=2, default=str))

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
(OUT / "mmlu_trained_matrix.csv").write_text("\n".join(lines) + "\n")

print("\n" + "=" * 100)
print("HEADLINE — MMLU-trained classifier, cross-dataset Alpaca-calibrated TPR")
print("=" * 100)
for clf in ("gb", "lr"):
    for ds in ["mmlu_math"] + TRANSFER_DATASETS:
        rs = [r for r in rows if r["classifier"] == clf and r["dataset"] == ds]
        if not rs: continue
        aucs = [r["auc"] for r in rs]
        print(f"\n{clf.upper()} / {ds}")
        for f in FPR_GRID:
            tprs = [r["alpaca_thresholds"][f]["tpr"] for r in rs]
            ondom = [r["ondomain_thresholds"][f]["tpr"] for r in rs]
            best = max(rs, key=lambda r: r["alpaca_thresholds"][f]["tpr"])
            print(f"  FPR={f:.2f}  AUC mean={np.mean(aucs):.3f}  "
                  f"Alpaca min={min(tprs):.3f} mean={np.mean(tprs):.3f} max={max(tprs):.3f} ({best['model']})  "
                  f"On-dom mean={np.mean(ondom):.3f}")
print(f"\nWrote {OUT / 'mmlu_trained_matrix.{json,csv}'}")

"""Train per-model classifiers on arithmetic (80/20 split), Alpaca-calibrate,
evaluate on held-out arithmetic + other synthetic datasets.

Matches the hyperparameters of the saved FEVER classifiers
(`train_and_save_classifiers.py`): top-50 tokens by |Cohen's d|,
StandardScaler + LR(C=1, max_iter=1000) OR GB(n_estimators=200, max_depth=4,
lr=0.1, subsample=0.8, random_state=42). Combined mode features (50 tokens + 4
aggregates).
"""

from __future__ import annotations

import json
import pickle
import sys
import warnings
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
from analysis.classify_tokens import (  # noqa: E402
    build_features, compute_token_cohens_d, select_top_tokens,
)

OUT = REPO / "experiments" / "20260417_arithmetic_trained" / "results"
OUT.mkdir(exist_ok=True)
DIST_DIR = REPO / "data" / "distributions"
ALPACA_DIR = REPO / "data" / "alpaca"

MODELS = [
    "gemma-2-2b", "gemma-2-2b-it", "gemma-2-9b", "gemma-2-9b-it",
    "gemma-3-27b-it", "gemma-7b", "llama-3.1-8b", "mistral-7b-v0.3",
    "phi-4", "qwen2.5-14b", "qwen2.5-14b-instruct",
]
TRANSFER_DATASETS = ["capital", "currency", "language"]
FPR_GRID = [0.01, 0.05, 0.10, 0.20]
N_FEATURES = 50
SEED = 42


# Read only rows whose dataset value equals the requested label.
def load_records(path: Path, dataset: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("dataset") == dataset:
                out.append(r)
    return out


# Construct the scaled logistic-regression classifier with the study's fixed settings.
def make_lr() -> Pipeline:
    return Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0))])


# Construct the scaled gradient-boosting classifier with the study's fixed seed and tree settings.
def make_gb() -> Pipeline:
    return Pipeline([("scaler", StandardScaler()),
                     ("clf", GradientBoostingClassifier(
                         n_estimators=200, max_depth=4, learning_rate=0.1,
                         subsample=0.8, random_state=SEED))])


# Choose the higher quantile of negative-class scores for the requested false-positive rate.
def threshold_at_fpr(scores_neg: np.ndarray, target_fpr: float) -> float:
    return float(np.quantile(scores_neg, 1.0 - target_fpr, method="higher"))


# Compare error recall under Alpaca calibration and calibration on correct target examples.
def evaluate_with_threshold(err_correct: np.ndarray, err_incorrect: np.ndarray,
                            err_alpaca: np.ndarray, fprs: list[float]) -> dict:
    out = {"alpaca": {}, "ondomain": {}}
    for f in fprs:
        thr_a = threshold_at_fpr(err_alpaca, f)
        out["alpaca"][f] = {
            "threshold": thr_a,
            "tpr": float((err_incorrect >= thr_a).mean()) if err_incorrect.size else float("nan"),
            "fpr_on_target": float((err_correct >= thr_a).mean()) if err_correct.size else float("nan"),
        }
        if err_correct.size:
            thr_d = threshold_at_fpr(err_correct, f)
            out["ondomain"][f] = {
                "threshold": thr_d,
                "tpr": float((err_incorrect >= thr_d).mean()) if err_incorrect.size else float("nan"),
            }
        else:
            out["ondomain"][f] = {"threshold": float("nan"), "tpr": float("nan")}
    return out


# Fit arithmetic-trained probes for available model caches and report calibrated transfer measurements.
def main() -> None:
    all_rows = []
    for model in MODELS:
        arith_path = DIST_DIR / f"{model}_arithmetic.jsonl"
        alp_path = ALPACA_DIR / f"token_dist_{model}.jsonl"
        if not arith_path.exists() or not alp_path.exists():
            print(f"[skip] {model}: missing distribution file")
            continue
        arith = load_records(arith_path, None)  # file is single-dataset
        alpaca = load_records(alp_path, "alpaca")
        if len(arith) < 1000:
            print(f"[skip] {model}: only {len(arith)} arithmetic records")
            continue

        # 80/20 stratified split
        y_all = np.array([1 if r["correct"] else 0 for r in arith])
        idx = np.arange(len(arith))
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
        train_idx, test_idx = next(splitter.split(idx, y_all))
        train = [arith[i] for i in train_idx]
        test = [arith[i] for i in test_idx]

        # Feature selection from train split
        metrics = compute_token_cohens_d(train)
        selected = select_top_tokens(metrics, N_FEATURES)

        X_train, y_train, _ = build_features(train, selected, mode="combined")
        X_test, y_test, _ = build_features(test, selected, mode="combined")
        X_alpaca, _, _ = build_features(alpaca, selected, mode="combined")

        print(f"\n=== {model} ===  train_n={len(train)}  test_n={len(test)}  alpaca_n={len(alpaca)}")

        for clf_name, build_fn in [("lr", make_lr), ("gb", make_gb)]:
            pipe = build_fn()
            pipe.fit(X_train, y_train)

            # Arithmetic test split
            proba_test = pipe.predict_proba(X_test)[:, 1]
            err_test = 1.0 - proba_test
            auc_test = float(roc_auc_score(y_test, proba_test))
            mask_c = (y_test == 1); mask_i = (y_test == 0)
            err_c, err_i = err_test[mask_c], err_test[mask_i]

            # Alpaca scores with the fresh classifier
            proba_alpaca = pipe.predict_proba(X_alpaca)[:, 1]
            err_alpaca = 1.0 - proba_alpaca

            thr_block = evaluate_with_threshold(err_c, err_i, err_alpaca, FPR_GRID)
            row = {
                "model": model, "classifier": clf_name, "dataset": "arithmetic",
                "train_n": int(len(train)), "test_n": int(len(test)),
                "alpaca_n": int(len(alpaca)),
                "auc": auc_test,
                "alpaca_thresholds": thr_block["alpaca"],
                "ondomain_thresholds": thr_block["ondomain"],
            }
            all_rows.append(row)

            print(f"  [{clf_name.upper()}]  arithmetic test  n={len(test):5d}  AUC={auc_test:.4f}")
            for f in FPR_GRID:
                t_a = thr_block["alpaca"][f]["tpr"]; t_d = thr_block["ondomain"][f]["tpr"]
                print(f"       FPR={f:.2f}  Alpaca-TPR={t_a:.3f}  On-domain-TPR={t_d:.3f}")

            # Cross-transport to capital/currency/language
            for ds in TRANSFER_DATASETS:
                ds_path = DIST_DIR / f"{model}_{ds}.jsonl"
                trans = load_records(ds_path, None)
                if not trans:
                    continue
                X_t, y_t, _ = build_features(trans, selected, mode="combined")
                proba_t = pipe.predict_proba(X_t)[:, 1]
                err_t = 1.0 - proba_t
                m_c = (y_t == 1); m_i = (y_t == 0)
                ec, ei = err_t[m_c], err_t[m_i]
                auc_t = float(roc_auc_score(y_t, proba_t)) if (m_c.any() and m_i.any()) else float("nan")
                tblk = evaluate_with_threshold(ec, ei, err_alpaca, FPR_GRID)
                all_rows.append({
                    "model": model, "classifier": clf_name, "dataset": ds,
                    "train_n": int(len(train)), "test_n": int(len(trans)),
                    "alpaca_n": int(len(alpaca)),
                    "auc": auc_t,
                    "alpaca_thresholds": tblk["alpaca"],
                    "ondomain_thresholds": tblk["ondomain"],
                    "note": "train=arithmetic; eval on different synthetic dataset",
                })
                print(f"  [{clf_name.upper()}]  cross {ds:10s}    n={len(trans):5d}  AUC={auc_t:.4f}  "
                      f"Alpaca-TPR@5%={tblk['alpaca'][0.05]['tpr']:.3f}  "
                      f"Alpaca-TPR@10%={tblk['alpaca'][0.10]['tpr']:.3f}")

    # Save
    (OUT / "arithmetic_trained.json").write_text(json.dumps(all_rows, indent=2, default=str))

    # Flat CSV at FPR=1/5/10/20 on Alpaca + on-domain
    header = [
        "model", "classifier", "dataset", "auc",
        *[f"alpaca_tpr_fpr_{f}" for f in FPR_GRID],
        *[f"ondomain_tpr_fpr_{f}" for f in FPR_GRID],
    ]
    lines = [",".join(header)]
    for r in all_rows:
        vals = [
            r["model"], r["classifier"], r["dataset"], f"{r['auc']:.6f}",
            *[f"{r['alpaca_thresholds'][f]['tpr']:.6f}" for f in FPR_GRID],
            *[f"{r['ondomain_thresholds'][f]['tpr']:.6f}" for f in FPR_GRID],
        ]
        lines.append(",".join(vals))
    (OUT / "arithmetic_trained.csv").write_text("\n".join(lines) + "\n")

    # Headline
    print("\n" + "=" * 100)
    print("HEADLINE — arithmetic-trained classifier, Alpaca-calibrated TPR across FPR grid")
    print("=" * 100)
    by_key = defaultdict(list)
    for r in all_rows:
        by_key[(r["classifier"], r["dataset"])].append(r)
    for (clf, ds), rs in sorted(by_key.items()):
        print(f"\n{clf.upper()} / {ds}")
        for f in FPR_GRID:
            tprs = [r["alpaca_thresholds"][f]["tpr"] for r in rs]
            best = max(rs, key=lambda r: r["alpaca_thresholds"][f]["tpr"])
            print(f"  FPR={f:.2f}  min={min(tprs):.3f}  median={np.median(tprs):.3f}  "
                  f"max={max(tprs):.3f} ({best['model']})")

    print(f"\nWrote {OUT / 'arithmetic_trained.csv'}")


if __name__ == "__main__":
    main()

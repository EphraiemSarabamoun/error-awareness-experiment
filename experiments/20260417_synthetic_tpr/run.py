"""Compute Alpaca-calibrated TPR@1%FPR for saved FEVER classifiers on the four
synthetic knowledge datasets (arithmetic, capital, currency, language), across
all 11 models and both classifiers.

Distributions come from `results (old)/distributions/token_dist_{model}.jsonl`
(synthetic) and `results/distributions/token_dist_{model}.jsonl` (Alpaca).
Saved classifiers from `saved_classifiers/{model}/{lr,gb}_fever.pkl`.

Output: results/synthetic_tpr.{json,csv}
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
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path("/Users/fatherdomadious/projects/error-awareness-experiment")
sys.path.insert(0, str(REPO_ROOT))
from analysis.classify_tokens import build_features  # noqa: E402

EXP_DIR = REPO_ROOT / "experiments" / "20260417_synthetic_tpr"
RESULTS_DIR = EXP_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SYNTH_DIST_DIR = REPO_ROOT / "results (old)" / "distributions"  # has synthetic records
ALPACA_DIST_DIR = REPO_ROOT / "results" / "distributions"       # has Alpaca records
SAVED_DIR = REPO_ROOT / "saved_classifiers"

MODELS = [
    "gemma-2-2b", "gemma-2-2b-it", "gemma-2-9b", "gemma-2-9b-it",
    "gemma-3-27b-it", "gemma-7b", "llama-3.1-8b", "mistral-7b-v0.3",
    "phi-4", "qwen2.5-14b", "qwen2.5-14b-instruct",
]
DATASETS = ["arithmetic", "capital", "currency", "language"]
FPR_GRID = [0.01, 0.05, 0.10, 0.20]
TARGET_FPR = 0.01  # legacy single-point; retained for back-compat


# Read cached records for one dataset label.
def load_records(path: Path, dataset: str) -> list[dict]:
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("dataset") == dataset:
                recs.append(rec)
    return recs


# Set an empirical negative-class cutoff using the higher quantile rule.
def threshold_at_fpr(scores_neg: np.ndarray, target_fpr: float) -> float:
    q = 1.0 - target_fpr
    return float(np.quantile(scores_neg, q, method="higher"))


def evaluate_cell(model: str, clf_name: str, dataset: str,
                  alpaca_recs: list[dict]) -> dict:
    # Synthetic dataset records
    synth_path = SYNTH_DIST_DIR / f"token_dist_{model}.jsonl"
    if not synth_path.exists():
        return {"note": f"missing {synth_path.name}"}
    synth_recs = load_records(synth_path, dataset)
    if not synth_recs:
        return {"note": f"no {dataset} records in {synth_path.name}"}

    pkl_path = SAVED_DIR / model / f"{clf_name}_fever.pkl"
    if not pkl_path.exists():
        return {"note": f"missing classifier {pkl_path.name}"}
    with open(pkl_path, "rb") as f:
        saved = pickle.load(f)
    selected = saved["selected_token_ids"]
    pipeline = saved["pipeline"]

    X_synth, y_synth, _ = build_features(synth_recs, selected, mode="combined")
    X_alpaca, _, _ = build_features(alpaca_recs, selected, mode="combined")

    proba_synth = pipeline.predict_proba(X_synth)[:, 1]  # p(correct)
    proba_alpaca = pipeline.predict_proba(X_alpaca)[:, 1]

    err_synth = 1.0 - proba_synth
    err_alpaca = 1.0 - proba_alpaca

    mask_incorrect = (y_synth == 0)
    mask_correct = (y_synth == 1)
    err_incorrect = err_synth[mask_incorrect]
    err_correct = err_synth[mask_correct]

    # Alpaca-calibrated thresholds across FPR grid
    alpaca_thr_by_fpr = {}
    alpaca_tpr_by_fpr = {}
    alpaca_fpr_on_synth_by_fpr = {}
    for target_fpr in FPR_GRID:
        thr = threshold_at_fpr(err_alpaca, target_fpr)
        alpaca_thr_by_fpr[target_fpr] = thr
        alpaca_tpr_by_fpr[target_fpr] = (
            float((err_incorrect >= thr).mean()) if err_incorrect.size else float("nan")
        )
        alpaca_fpr_on_synth_by_fpr[target_fpr] = (
            float((err_correct >= thr).mean()) if err_correct.size else float("nan")
        )
    thr_alpaca = alpaca_thr_by_fpr[TARGET_FPR]
    tpr_alpaca = alpaca_tpr_by_fpr[TARGET_FPR]
    fpr_on_synth = alpaca_fpr_on_synth_by_fpr[TARGET_FPR]

    # On-domain-calibrated thresholds across FPR grid
    ondomain_tpr_by_fpr = {}
    if err_correct.size:
        for target_fpr in FPR_GRID:
            thr = threshold_at_fpr(err_correct, target_fpr)
            ondomain_tpr_by_fpr[target_fpr] = (
                float((err_incorrect >= thr).mean()) if err_incorrect.size else float("nan")
            )
    else:
        for target_fpr in FPR_GRID:
            ondomain_tpr_by_fpr[target_fpr] = float("nan")
    thr_ondomain = threshold_at_fpr(err_correct, TARGET_FPR) if err_correct.size else float("nan")
    tpr_ondomain = ondomain_tpr_by_fpr[TARGET_FPR]

    # AUC (synthetic dataset; classifier was not trained here so no leakage)
    if err_incorrect.size and err_correct.size:
        labels = np.concatenate([np.zeros_like(err_correct), np.ones_like(err_incorrect)])  # 1 = should-be-flagged
        scores = np.concatenate([err_correct, err_incorrect])
        auc = float(roc_auc_score(labels, scores))
    else:
        auc = float("nan")

    return {
        "model": model, "classifier": clf_name, "dataset": dataset,
        "n": int(y_synth.size), "n_correct": int(mask_correct.sum()), "n_incorrect": int(mask_incorrect.sum()),
        "n_alpaca": int(X_alpaca.shape[0]),
        "auc_roc": auc,
        "thr_alpaca_cal": thr_alpaca,
        "tpr_at_alpaca_cal": tpr_alpaca,
        "fpr_on_synth_at_alpaca_cal": fpr_on_synth,
        "thr_ondomain_cal": thr_ondomain,
        "tpr_at_ondomain_cal": tpr_ondomain,
        "alpaca_tpr_by_fpr": alpaca_tpr_by_fpr,
        "alpaca_fpr_on_synth_by_fpr": alpaca_fpr_on_synth_by_fpr,
        "ondomain_tpr_by_fpr": ondomain_tpr_by_fpr,
    }


# Evaluate available model/classifier/dataset combinations using Alpaca-calibrated detection thresholds.
def main() -> None:
    rows = []
    for model in MODELS:
        alpaca_path = ALPACA_DIST_DIR / f"token_dist_{model}.jsonl"
        if not alpaca_path.exists():
            print(f"[skip] no alpaca for {model}")
            continue
        alpaca_recs = load_records(alpaca_path, "alpaca")
        print(f"\n=== {model} (alpaca n={len(alpaca_recs)}) ===")
        for clf_name in ("gb", "lr"):
            for dataset in DATASETS:
                res = evaluate_cell(model, clf_name, dataset, alpaca_recs)
                if "note" in res and len(res) == 1:
                    print(f"  {clf_name.upper():3s} {dataset:10s} SKIP {res['note']}")
                    continue
                rows.append(res)
                print(f"  {clf_name.upper():3s} {dataset:10s} "
                      f"n={res['n']:5d} (+{res['n_correct']}/-{res['n_incorrect']})  "
                      f"AUC={res['auc_roc']:.3f}  "
                      f"AlpcaTPR={res['tpr_at_alpaca_cal']:.3f}  "
                      f"AlpcaFPRonSynth={res['fpr_on_synth_at_alpaca_cal']:.3f}  "
                      f"OnDomTPR={res['tpr_at_ondomain_cal']:.3f}")

    (RESULTS_DIR / "synthetic_tpr.json").write_text(json.dumps(rows, indent=2))

    header_base = ["model", "classifier", "dataset", "n", "n_correct", "n_incorrect", "n_alpaca", "auc_roc"]
    fpr_cols_alp = [f"alpaca_tpr_fpr_{f}" for f in FPR_GRID]
    fpr_cols_ond = [f"ondomain_tpr_fpr_{f}" for f in FPR_GRID]
    header = header_base + fpr_cols_alp + fpr_cols_ond
    lines = [",".join(header)]
    for r in rows:
        vals = [str(r[k]) if isinstance(r[k], (int, str)) else f"{r[k]:.6f}" for k in header_base]
        for f in FPR_GRID:
            vals.append(f"{r['alpaca_tpr_by_fpr'][f]:.6f}")
        for f in FPR_GRID:
            vals.append(f"{r['ondomain_tpr_by_fpr'][f]:.6f}")
        lines.append(",".join(vals))
    (RESULTS_DIR / "synthetic_tpr.csv").write_text("\n".join(lines) + "\n")

    # Headline summary
    print("\n" + "=" * 90)
    print(f"HEADLINE — Alpaca-calibrated TPR@{int(TARGET_FPR*100)}%FPR (GB classifier)")
    print("=" * 90)
    gb = [r for r in rows if r["classifier"] == "gb"]
    by_ds = defaultdict(list)
    for r in gb:
        by_ds[r["dataset"]].append(r)
    print(f"{'dataset':12s} {'min':>6s} {'median':>8s} {'max':>6s} {'max_model':30s} {'best_AUC':>9s}")
    print("-" * 90)
    for ds in DATASETS:
        rs = sorted(by_ds[ds], key=lambda r: -r["tpr_at_alpaca_cal"])
        if not rs: continue
        tprs = [r["tpr_at_alpaca_cal"] for r in rs]
        best = rs[0]
        print(f"{ds:12s} {min(tprs):>6.3f} {float(np.median(tprs)):>8.3f} {max(tprs):>6.3f} "
              f"{best['model']:30s} {best['auc_roc']:>9.3f}")
    print(f"\nWrote {RESULTS_DIR}/synthetic_tpr.{{json,csv}}")


if __name__ == "__main__":
    main()

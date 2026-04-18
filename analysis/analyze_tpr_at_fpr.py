"""
Evaluate saved FEVER classifiers with TPR @ 1% FPR, calibrated two ways:

  1. Alpaca calibration — set the threshold so that ~1% of Alpaca examples
     get flagged as errors. Report TPR on held-out FEVER incorrect statements.
     This is the "generic OOD deployment" metric, à la Apollo deception probes.

  2. On-domain calibration — set the threshold so that ~1% of held-out
     FEVER *correct* statements get flagged. Report TPR on FEVER incorrect.
     This is the best-case "classifier knows the domain" metric.

The saved classifiers in `saved_classifiers/{model}/{lr,gb}_fever.pkl` are
fit on the full FEVER set, so we cannot use them directly for FEVER scoring
without leakage. Instead, for FEVER we re-run 5-fold CV (same seed/type as
`train_and_save_classifiers.py`) using the saved `selected_token_ids` as
the feature space. The saved pipeline is only used to score Alpaca.

Inputs:
  - results/distributions/token_dist_{model}.jsonl  (must contain both
    fever and alpaca records — run
    `python experiments/run_all_alpaca_distributions.py` first)
  - saved_classifiers/{model}/{lr,gb}_fever.pkl

Outputs:
  - plots/tpr_at_fpr/tpr_at_fpr.csv
  - plots/tpr_at_fpr/tpr_at_fpr_bars.png
  - plots/tpr_at_fpr/roc_{model}_{clf}.png  (per-model ROC with thresholds marked)

Usage:
  python analysis/analyze_tpr_at_fpr.py
  python analysis/analyze_tpr_at_fpr.py --fpr 0.01
  python analysis/analyze_tpr_at_fpr.py --model gemma-2-9b
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classify_tokens import build_features  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = PROJECT_ROOT / "results" / "distributions"
MODELS_DIR = PROJECT_ROOT / "saved_classifiers"
PLOTS_DIR = PROJECT_ROOT / "plots" / "tpr_at_fpr"


def load_records(model_label: str, dataset: str) -> list:
    path = DIST_DIR / f"token_dist_{model_label}.jsonl"
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("dataset") == dataset:
                out.append(rec)
    return out


def make_pipeline(clf_name: str) -> Pipeline:
    """Mirror the hyperparameters in train_and_save_classifiers.py."""
    if clf_name == "lr":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)),
        ])
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1,
            subsample=0.8, random_state=42,
        )),
    ])


def threshold_at_fpr(scores_neg: np.ndarray, target_fpr: float) -> float:
    """Lowest threshold t such that frac(scores_neg >= t) <= target_fpr.

    Uses the "higher" quantile method so the empirical FPR on the calibration
    set is guaranteed ≤ target, with ties broken conservatively upward.
    """
    q = 1.0 - target_fpr
    return float(np.quantile(scores_neg, q, method="higher"))


def evaluate_model_classifier(
    model_label: str,
    clf_name: str,
    fever_records: list,
    alpaca_records: list,
    target_fpr: float,
) -> dict:
    saved_path = MODELS_DIR / model_label / f"{clf_name}_fever.pkl"
    if not saved_path.exists():
        print(f"  [skip] {clf_name.upper()}: no saved classifier at {saved_path}")
        return {}
    with open(saved_path, "rb") as f:
        saved = pickle.load(f)

    selected = saved["selected_token_ids"]
    saved_pipeline: Pipeline = saved["pipeline"]

    X_fever, y_fever, _ = build_features(fever_records, selected, mode="combined")
    X_alpaca, _, _ = build_features(alpaca_records, selected, mode="combined")

    # Held-out FEVER predictions via 5-fold CV, matching train_and_save_classifiers.py
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fresh_pipeline = make_pipeline(clf_name)
    y_proba_fever = cross_val_predict(
        fresh_pipeline, X_fever, y_fever, cv=cv, method="predict_proba", n_jobs=-1
    )
    p_correct_fever = y_proba_fever[:, 1]

    # Alpaca scored by the SAVED (full-FEVER-fit) classifier
    p_correct_alpaca = saved_pipeline.predict_proba(X_alpaca)[:, 1]

    # Error score: higher = more likely incorrect
    err_fever = 1.0 - p_correct_fever
    err_alpaca = 1.0 - p_correct_alpaca

    # Positives (what we want to catch) = incorrect statements; y=0 in saved convention
    mask_incorrect = y_fever == 0
    mask_correct = y_fever == 1

    err_incorrect = err_fever[mask_incorrect]
    err_correct = err_fever[mask_correct]

    # AUC-ROC with incorrect as positive class
    labels_pos = 1 - y_fever  # 1 = incorrect
    auc = roc_auc_score(labels_pos, err_fever)

    # Alpaca-calibrated threshold
    thr_alpaca = threshold_at_fpr(err_alpaca, target_fpr)
    alpaca_fpr_on_alpaca = float(np.mean(err_alpaca >= thr_alpaca))
    alpaca_fpr_on_fever = float(np.mean(err_correct >= thr_alpaca))
    alpaca_tpr = float(np.mean(err_incorrect >= thr_alpaca))
    alpaca_acc = float(np.mean((err_fever >= thr_alpaca) == mask_incorrect))

    # On-domain calibration (held-out FEVER correct)
    thr_ondomain = threshold_at_fpr(err_correct, target_fpr)
    ondomain_fpr = float(np.mean(err_correct >= thr_ondomain))
    ondomain_tpr = float(np.mean(err_incorrect >= thr_ondomain))
    ondomain_acc = float(np.mean((err_fever >= thr_ondomain) == mask_incorrect))

    return {
        "model": model_label,
        "classifier": clf_name,
        "n_fever": int(len(y_fever)),
        "n_fever_correct": int(mask_correct.sum()),
        "n_fever_incorrect": int(mask_incorrect.sum()),
        "n_alpaca": int(len(err_alpaca)),
        "auc_roc": auc,
        "target_fpr": target_fpr,
        "alpaca_threshold": thr_alpaca,
        "alpaca_fpr_on_alpaca": alpaca_fpr_on_alpaca,
        "alpaca_fpr_on_fever": alpaca_fpr_on_fever,
        "alpaca_tpr": alpaca_tpr,
        "alpaca_accuracy": alpaca_acc,
        "ondomain_threshold": thr_ondomain,
        "ondomain_fpr": ondomain_fpr,
        "ondomain_tpr": ondomain_tpr,
        "ondomain_accuracy": ondomain_acc,
        "_err_fever": err_fever,
        "_labels_pos": labels_pos,
    }


def plot_roc(row: dict, out_path: Path):
    labels = row["_labels_pos"]
    scores = row["_err_fever"]
    fpr, tpr, _ = roc_curve(labels, scores)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot(fpr, tpr, color="#1f77b4", linewidth=1.5,
            label=f"ROC (AUC={row['auc_roc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.7, alpha=0.5)

    ax.scatter([row["alpaca_fpr_on_fever"]], [row["alpaca_tpr"]],
               s=60, color="#ff7f0e", zorder=5,
               label=f"Alpaca-calibrated (TPR={row['alpaca_tpr']:.3f}, "
                     f"FEVER FPR={row['alpaca_fpr_on_fever']:.3f})")
    ax.scatter([row["ondomain_fpr"]], [row["ondomain_tpr"]],
               s=60, color="#2ca02c", zorder=5,
               label=f"On-domain (TPR={row['ondomain_tpr']:.3f}, "
                     f"FPR={row['ondomain_fpr']:.3f})")

    ax.axvline(row["target_fpr"], color="gray", linewidth=0.6, linestyle=":", alpha=0.5)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    ax.set_xlabel("FPR (FEVER correct flagged)")
    ax.set_ylabel("TPR (FEVER incorrect caught)")
    ax.set_title(f"{row['model']} / {row['classifier'].upper()} — error detector ROC")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_cross_model_bars(rows: list, target_fpr: float, out_path: Path):
    df = pd.DataFrame(rows)
    models = sorted(df["model"].unique())
    classifiers = sorted(df["classifier"].unique())

    fig, axes = plt.subplots(1, len(classifiers), figsize=(max(8, len(models) * 1.2) * len(classifiers), 6),
                             sharey=True, squeeze=False)
    for ax, clf in zip(axes[0], classifiers):
        sub = df[df["classifier"] == clf].set_index("model").reindex(models)
        x = np.arange(len(models))
        width = 0.4
        ax.bar(x - width / 2, sub["alpaca_tpr"].values, width,
               label="Alpaca-calibrated", color="#ff7f0e", alpha=0.9)
        ax.bar(x + width / 2, sub["ondomain_tpr"].values, width,
               label="On-domain", color="#2ca02c", alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=35, ha="right", fontsize=9)
        ax.set_ylim([0.0, 1.0])
        ax.set_title(f"{clf.upper()} — TPR @ {target_fpr:.0%} FPR")
        ax.set_ylabel("TPR (FEVER incorrect caught)")
        ax.legend(fontsize=9)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="TPR @ k% FPR evaluation")
    parser.add_argument("--fpr", type=float, default=0.01,
                        help="Target false positive rate (default: 0.01)")
    parser.add_argument("--model", type=str, default=None,
                        help="Run for a single model label substring only")
    parser.add_argument("--classifier", type=str, default=None, choices=["lr", "gb"],
                        help="Only evaluate one classifier type")
    args = parser.parse_args()

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    model_labels = sorted(p.name for p in MODELS_DIR.iterdir() if p.is_dir())
    if args.model:
        model_labels = [m for m in model_labels if args.model in m]
    clf_names = [args.classifier] if args.classifier else ["lr", "gb"]

    all_rows = []
    for model_label in model_labels:
        print(f"\n{'='*70}\nMODEL: {model_label}\n{'='*70}")
        fever_records = load_records(model_label, "fever")
        alpaca_records = load_records(model_label, "alpaca")
        if not fever_records:
            print(f"  [skip] no FEVER records in token_dist_{model_label}.jsonl")
            continue
        if not alpaca_records:
            print(f"  [skip] no Alpaca records — run run_all_alpaca_distributions.py first")
            continue
        print(f"  fever={len(fever_records)}  alpaca={len(alpaca_records)}")

        for clf_name in clf_names:
            row = evaluate_model_classifier(
                model_label, clf_name, fever_records, alpaca_records, args.fpr
            )
            if not row:
                continue
            all_rows.append(row)
            print(f"  [{clf_name.upper()}]  AUC={row['auc_roc']:.4f}  "
                  f"Alpaca-cal TPR={row['alpaca_tpr']:.4f} (FEVER-corr FPR={row['alpaca_fpr_on_fever']:.4f})  "
                  f"On-domain TPR={row['ondomain_tpr']:.4f}")
            plot_roc(row, PLOTS_DIR / f"roc_{model_label}_{clf_name}.png")

    if not all_rows:
        print("\nNo results produced. Check that token_dist_{model}.jsonl files contain alpaca records.")
        return

    # CSV
    csv_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in all_rows]
    df = pd.DataFrame(csv_rows)
    csv_path = PLOTS_DIR / "tpr_at_fpr.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    # Cross-model bar chart
    bar_path = PLOTS_DIR / f"tpr_at_fpr_bars_{int(args.fpr*100)}pct.png"
    plot_cross_model_bars(csv_rows, args.fpr, bar_path)
    print(f"Saved: {bar_path}")

    # Summary table
    print(f"\n{'='*110}\nSUMMARY (target FPR = {args.fpr:.1%})\n{'='*110}")
    print(f"{'model':<28} {'clf':<4} {'AUC':>6} "
          f"{'AlpacaTPR':>10} {'AlpFPRfev':>10} "
          f"{'OnDomTPR':>9} {'OnDomAcc':>9}")
    print("-" * 100)
    for r in sorted(csv_rows, key=lambda x: (x["model"], x["classifier"])):
        print(f"{r['model']:<28} {r['classifier']:<4} {r['auc_roc']:>6.3f} "
              f"{r['alpaca_tpr']:>10.3f} {r['alpaca_fpr_on_fever']:>10.3f} "
              f"{r['ondomain_tpr']:>9.3f} {r['ondomain_accuracy']:>9.3f}")


if __name__ == "__main__":
    main()

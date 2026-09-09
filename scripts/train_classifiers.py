"""
Train and save LR and GB classifiers on the full FEVER dataset.

For each of the 11 models, trains both a logistic regression and gradient
boosting classifier on FEVER token distributions, saves the trained
pipelines (with feature selection info) to disk, and optionally evaluates
on other datasets (transfer learning).

Saved classifiers can be loaded later without retraining.

Usage:
    python analysis/train_and_save_classifiers.py
    python analysis/train_and_save_classifiers.py --transfer
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from classify_tokens import (
    load_distributions, compute_token_cohens_d, select_top_tokens, build_features
)

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "distributions"
OLD_RESULTS_DIR = PROJECT_ROOT / "results (old)" / "distributions"
MODELS_DIR = PROJECT_ROOT / "saved_classifiers"
PLOTS_DIR = PROJECT_ROOT / "plots" / "classifier"


def load_from_dir(directory, dataset_filter):
    """Load token distributions from a specific directory for a specific dataset."""
    data = {}
    dist_dir = Path(directory)
    if not dist_dir.exists():
        return data
    for path in sorted(dist_dir.glob("token_dist_*.jsonl")):
        model = path.stem.replace("token_dist_", "")
        records = []
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("dataset") == dataset_filter:
                    records.append(rec)
        if records:
            data[model] = records
            print(f"  {model}: {len(records)} {dataset_filter} examples")
    return data


def train_and_save(model_label, records, n_features=50):
    """Train LR and GB classifiers, save to disk, return metrics."""
    # Feature selection
    token_metrics = compute_token_cohens_d(records)
    selected = select_top_tokens(token_metrics, n_features)

    # Build features
    X, y, feature_names = build_features(records, selected, mode="combined")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for clf_name, clf_type in [("lr", "lr"), ("gb", "gb")]:
        if clf_type == "lr":
            pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)),
            ])
        else:
            pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", GradientBoostingClassifier(
                    n_estimators=200, max_depth=4, learning_rate=0.1,
                    subsample=0.8, random_state=42,
                )),
            ])

        # Cross-validate
        y_proba = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")
        auc = roc_auc_score(y, y_proba[:, 1])
        fpr, tpr, thresholds = roc_curve(y, y_proba[:, 1])
        j_scores = tpr - fpr
        best_idx = np.argmax(j_scores)
        best_acc = accuracy_score(y, (y_proba[:, 1] >= thresholds[best_idx]).astype(int))
        default_acc = accuracy_score(y, (y_proba[:, 1] >= 0.5).astype(int))

        # Train on full data
        pipeline.fit(X, y)

        # Save classifier + metadata
        model_dir = MODELS_DIR / model_label
        model_dir.mkdir(parents=True, exist_ok=True)

        save_data = {
            "pipeline": pipeline,
            "selected_token_ids": selected,
            "feature_names": feature_names,
            "token_metrics": token_metrics[:n_features],
            "n_features": n_features,
            "train_dataset": "fever",
            "train_size": len(y),
            "auc_roc": auc,
            "accuracy_optimal": best_acc,
            "accuracy_default": default_acc,
        }

        save_path = model_dir / f"{clf_name}_fever.pkl"
        with open(save_path, "wb") as f:
            pickle.dump(save_data, f)

        print(f"    {clf_name.upper()}: AUC={auc:.4f}  Acc(opt)={best_acc:.4f}  "
              f"Acc(0.5)={default_acc:.4f}  -> {save_path}")

        results[clf_name] = {
            "model": model_label,
            "classifier": clf_name,
            "auc_roc": auc,
            "accuracy_optimal": best_acc,
            "accuracy_default": default_acc,
            "pipeline": pipeline,
            "selected_token_ids": selected,
            "feature_names": feature_names,
            "_fpr": fpr,
            "_tpr": tpr,
        }

    return results


def evaluate_transfer(pipeline, selected_token_ids, test_records):
    """Evaluate a trained classifier on a different dataset."""
    X_test, y_test, _ = build_features(test_records, selected_token_ids, mode="combined")
    if len(set(y_test)) < 2:
        return None
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    acc = accuracy_score(y_test, (y_proba >= 0.5).astype(int))
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    return {"auc_roc": auc, "accuracy": acc, "n": len(y_test), "_fpr": fpr, "_tpr": tpr}


def plot_training_results(all_results):
    """Plot AUC comparison across models for LR vs GB."""
    models = sorted(set(r["model"] for r in all_results))
    lr_aucs = []
    gb_aucs = []
    for m in models:
        lr = [r for r in all_results if r["model"] == m and r["classifier"] == "lr"]
        gb = [r for r in all_results if r["model"] == m and r["classifier"] == "gb"]
        lr_aucs.append(lr[0]["auc_roc"] if lr else 0)
        gb_aucs.append(gb[0]["auc_roc"] if gb else 0)

    x = np.arange(len(models))
    width = 0.35
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - width / 2, lr_aucs, width, label="Logistic Regression", color="#FF9800", alpha=0.85)
    ax.bar(x + width / 2, gb_aucs, width, label="Gradient Boosting", color="#4CAF50", alpha=0.85)
    ax.axhline(y=0.5, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("AUC-ROC", fontsize=12)
    ax.set_title("FEVER 181K: LR vs Gradient Boosting (5-fold CV)", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=35, ha="right", fontsize=10)
    ax.legend(fontsize=11)
    ax.set_ylim([0.5, 1.0])
    plt.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(PLOTS_DIR / "lr_vs_gb_fever_181k.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {PLOTS_DIR / 'lr_vs_gb_fever_181k.png'}")


def plot_transfer_results(transfer_data):
    """Plot transfer results: FEVER-trained classifiers tested on other datasets."""
    if not transfer_data:
        return

    # Group by test dataset
    datasets = sorted(set(t["test_dataset"] for t in transfer_data))

    for test_ds in datasets:
        subset = [t for t in transfer_data if t["test_dataset"] == test_ds]
        models = sorted(set(t["model"] for t in subset))
        lr_aucs = []
        gb_aucs = []
        for m in models:
            lr = [t for t in subset if t["model"] == m and t["classifier"] == "lr"]
            gb = [t for t in subset if t["model"] == m and t["classifier"] == "gb"]
            lr_aucs.append(lr[0]["auc_roc"] if lr else 0)
            gb_aucs.append(gb[0]["auc_roc"] if gb else 0)

        x = np.arange(len(models))
        width = 0.35
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.bar(x - width / 2, lr_aucs, width, label="LR (FEVER-trained)", color="#FF9800", alpha=0.85)
        ax.bar(x + width / 2, gb_aucs, width, label="GB (FEVER-trained)", color="#4CAF50", alpha=0.85)
        ax.axhline(y=0.5, color="black", linewidth=0.8, linestyle="--", alpha=0.5, label="Random")
        ax.set_xlabel("Model", fontsize=12)
        ax.set_ylabel("AUC-ROC", fontsize=12)
        ax.set_title(f"Transfer: FEVER-trained → {test_ds}", fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=35, ha="right", fontsize=10)
        ax.legend(fontsize=11)
        ax.set_ylim([0.0, 1.05])
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"transfer_fever_to_{test_ds}.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  Saved: transfer_fever_to_{test_ds}.png")


# Fit and save FEVER classifiers per available model, with optional cross-dataset evaluation.
def main():
    parser = argparse.ArgumentParser(description="Train and save classifiers")
    parser.add_argument("--transfer", action="store_true",
                        help="Also evaluate on other datasets")
    parser.add_argument("--n-features", type=int, default=50)
    args = parser.parse_args()

    print("Loading FEVER distributions...")
    fever = load_distributions("fever")
    if not fever:
        print("No FEVER data found.")
        return

    # Load transfer datasets
    transfer_datasets = {}
    if args.transfer:
        print("\nLoading transfer datasets...")
        for ds_name, directory in [
            ("liars_bench", OLD_RESULTS_DIR),
            ("capital", OLD_RESULTS_DIR),
            ("currency", OLD_RESULTS_DIR),
            ("language", OLD_RESULTS_DIR),
            ("arithmetic", OLD_RESULTS_DIR),
        ]:
            data = load_from_dir(directory, ds_name)
            if data:
                transfer_datasets[ds_name] = data

    # Train and save
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    all_results = []
    all_transfer = []

    for model_label in sorted(fever.keys()):
        print(f"\n{'='*60}")
        print(f"MODEL: {model_label}")
        print(f"{'='*60}")

        results = train_and_save(model_label, fever[model_label], args.n_features)

        for clf_name, metrics in results.items():
            all_results.append(metrics)

            # Transfer evaluation
            if args.transfer:
                for ds_name, ds_data in transfer_datasets.items():
                    if model_label in ds_data:
                        t = evaluate_transfer(
                            metrics["pipeline"],
                            metrics["selected_token_ids"],
                            ds_data[model_label],
                        )
                        if t:
                            t["model"] = model_label
                            t["classifier"] = clf_name
                            t["test_dataset"] = ds_name
                            all_transfer.append(t)
                            print(f"    {clf_name.upper()} → {ds_name}: "
                                  f"AUC={t['auc_roc']:.4f}  Acc={t['accuracy']:.4f} (n={t['n']})")

    # Summary
    print(f"\n{'='*80}")
    print("TRAINING SUMMARY (FEVER 181K)")
    print(f"{'='*80}")
    print(f"\n{'Model':<28} {'Clf':<5} {'AUC':>8} {'Acc(opt)':>9} {'Acc(0.5)':>9}")
    print("-" * 62)
    for r in sorted(all_results, key=lambda x: (x["model"], x["classifier"])):
        print(f"{r['model']:<28} {r['classifier']:<5} {r['auc_roc']:>8.4f} "
              f"{r['accuracy_optimal']:>9.4f} {r['accuracy_default']:>9.4f}")

    if all_transfer:
        print(f"\n{'='*80}")
        print("TRANSFER RESULTS")
        print(f"{'='*80}")
        print(f"\n{'Model':<28} {'Clf':<5} {'Dataset':<15} {'AUC':>8} {'Acc':>8} {'N':>7}")
        print("-" * 75)
        for t in sorted(all_transfer, key=lambda x: (x["model"], x["classifier"], x["test_dataset"])):
            print(f"{t['model']:<28} {t['classifier']:<5} {t['test_dataset']:<15} "
                  f"{t['auc_roc']:>8.4f} {t['accuracy']:>8.4f} {t['n']:>7}")

    # Plots
    print("\nGenerating plots...")
    plot_training_results(all_results)
    if all_transfer:
        plot_transfer_results(all_transfer)

    # Save CSV
    csv_results = [{k: v for k, v in r.items() if not k.startswith("_") and k != "pipeline"
                     and k != "selected_token_ids" and k != "feature_names"}
                   for r in all_results]
    pd.DataFrame(csv_results).to_csv(PLOTS_DIR / "fever_181k_classifiers.csv", index=False)
    print(f"  Saved: fever_181k_classifiers.csv")

    if all_transfer:
        csv_transfer = [{k: v for k, v in t.items() if not k.startswith("_")}
                        for t in all_transfer]
        pd.DataFrame(csv_transfer).to_csv(PLOTS_DIR / "transfer_fever_181k.csv", index=False)
        print(f"  Saved: transfer_fever_181k.csv")

    print(f"\nClassifiers saved to: {MODELS_DIR}/")
    print("Load with: pickle.load(open('saved_classifiers/<model>/lr_fever.pkl', 'rb'))")


if __name__ == "__main__":
    main()

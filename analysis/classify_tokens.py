"""
Token distribution classifier for statement verification.

Uses top-50 token probabilities as features to train a logistic regression
classifier that predicts whether a statement is correct or incorrect.

Feature selection: top-N tokens by |Cohen's d| (most discriminative).
Feature values: raw probability (0 if token not in example's top-50).

Auto-discovers results from results/distributions/token_dist_*.jsonl.

Usage:
    python analysis/classify_tokens.py
    python analysis/classify_tokens.py --dataset fever --n-features 50
    python analysis/classify_tokens.py --sweep
    python analysis/classify_tokens.py --transfer
    python analysis/classify_tokens.py --model gemma-2-9b
"""

import argparse
import json
from collections import defaultdict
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

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "data" / "distributions"
PLOTS_DIR = PROJECT_ROOT / "plots" / "classifier"


# ── Data Loading ───────────────────────────────────────────────────────

def load_distributions(dataset_filter: str) -> dict:
    """Load token distributions for a specific dataset, grouped by model.

    Returns: {model_label: [list of record dicts]}
    """
    result_files = sorted(RESULTS_DIR.glob("token_dist_*.jsonl"))
    if not result_files:
        print(f"No distribution files found in {RESULTS_DIR}")
        return {}

    data = {}
    for path in result_files:
        model_label = path.stem.replace("token_dist_", "")
        records = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("dataset") == dataset_filter:
                    records.append(rec)
        if records:
            data[model_label] = records
            print(f"  {model_label}: {len(records)} {dataset_filter} examples")

    return data


# ── Feature Selection ──────────────────────────────────────────────────

def compute_token_cohens_d(records: list) -> list:
    """Compute Cohen's d for each token across correct vs incorrect examples.

    Returns list of dicts sorted by |Cohen's d| descending.
    """
    n_correct = sum(1 for r in records if r["correct"])
    n_incorrect = len(records) - n_correct

    if n_correct == 0 or n_incorrect == 0:
        return []

    token_stats = defaultdict(lambda: {
        "sum_c": 0.0, "sum_sq_c": 0.0, "count_c": 0,
        "sum_i": 0.0, "sum_sq_i": 0.0, "count_i": 0,
    })
    token_id_to_str = {}

    for rec in records:
        is_correct = rec["correct"]
        for tid, tstr, prob in zip(rec["top_token_ids"], rec["top_token_strs"], rec["top_probs"]):
            s = token_stats[tid]
            if is_correct:
                s["sum_c"] += prob
                s["sum_sq_c"] += prob * prob
                s["count_c"] += 1
            else:
                s["sum_i"] += prob
                s["sum_sq_i"] += prob * prob
                s["count_i"] += 1
            token_id_to_str[tid] = tstr

    results = []
    for tid, s in token_stats.items():
        mean_c = s["sum_c"] / n_correct
        mean_i = s["sum_i"] / n_incorrect
        var_c = max(0, s["sum_sq_c"] / n_correct - mean_c ** 2)
        var_i = max(0, s["sum_sq_i"] / n_incorrect - mean_i ** 2)
        if n_correct > 1:
            var_c *= n_correct / (n_correct - 1)
        if n_incorrect > 1:
            var_i *= n_incorrect / (n_incorrect - 1)
        pooled_std = np.sqrt(((n_correct - 1) * var_c + (n_incorrect - 1) * var_i)
                             / (n_correct + n_incorrect - 2))
        d = (mean_c - mean_i) / pooled_std if pooled_std > 0 else 0.0

        results.append({
            "token_id": tid,
            "token_str": token_id_to_str[tid],
            "cohens_d": d,
            "abs_cohens_d": abs(d),
            "mean_correct": mean_c,
            "mean_incorrect": mean_i,
            "freq_correct": s["count_c"] / n_correct,
            "freq_incorrect": s["count_i"] / n_incorrect,
        })

    results.sort(key=lambda x: x["abs_cohens_d"], reverse=True)
    return results


def select_top_tokens(token_metrics: list, n: int) -> list:
    """Return the top-N token IDs by |Cohen's d|."""
    return [t["token_id"] for t in token_metrics[:n]]


# ── Feature Matrix Construction ────────────────────────────────────────

def build_features(records: list, selected_token_ids: list, mode: str = "combined") -> tuple:
    """Build feature matrix from token distributions.

    Modes:
        "tokens"    — only per-token probability features
        "aggregate" — only aggregate features (entropy, max_prob, top5_sum, P("."))
        "combined"  — both

    Returns: (X, y, feature_names)
    """
    tid_to_col = {tid: i for i, tid in enumerate(selected_token_ids)}
    # Map token IDs to their strings for feature naming
    tid_to_str = {}
    for rec in records[:1]:
        for tid, tstr in zip(rec["top_token_ids"], rec["top_token_strs"]):
            tid_to_str[tid] = tstr
    # Build from all records to capture all token strings
    for rec in records:
        for tid, tstr in zip(rec["top_token_ids"], rec["top_token_strs"]):
            if tid in tid_to_col:
                tid_to_str[tid] = tstr

    n_tok = len(selected_token_ids)
    n_agg = 4  # entropy, max_prob, top5_sum, p_period
    n_examples = len(records)

    if mode == "tokens":
        n_features = n_tok
    elif mode == "aggregate":
        n_features = n_agg
    else:
        n_features = n_tok + n_agg

    X = np.zeros((n_examples, n_features), dtype=np.float32)
    y = np.zeros(n_examples, dtype=np.int32)

    for i, rec in enumerate(records):
        y[i] = 1 if rec["correct"] else 0
        probs = rec["top_probs"]
        token_ids = rec["top_token_ids"]
        token_strs = rec["top_token_strs"]

        if mode in ("tokens", "combined"):
            for tid, prob in zip(token_ids, probs):
                if tid in tid_to_col:
                    X[i, tid_to_col[tid]] = prob

        # Aggregate features
        if mode in ("aggregate", "combined"):
            offset = n_tok if mode == "combined" else 0
            probs_arr = np.array(probs)

            # Entropy
            nonzero = probs_arr[probs_arr > 0]
            entropy = -np.sum(nonzero * np.log(nonzero))
            X[i, offset] = entropy

            # Max probability
            X[i, offset + 1] = probs_arr.max()

            # Sum top-5
            X[i, offset + 2] = probs_arr[:5].sum()

            # P(".")
            p_period = 0.0
            for tstr, prob in zip(token_strs, probs):
                if tstr.strip() == ".":
                    p_period = prob
                    break
            X[i, offset + 3] = p_period

    # Feature names
    feature_names = []
    if mode in ("tokens", "combined"):
        for tid in selected_token_ids:
            tstr = tid_to_str.get(tid, f"id_{tid}")
            feature_names.append(repr(tstr))
    if mode in ("aggregate", "combined"):
        feature_names.extend(["entropy", "max_prob", "top5_sum", "P(.)"])

    return X, y, feature_names


# ── Training & Evaluation ──────────────────────────────────────────────

def make_pipeline(classifier="lr"):
    """Create a sklearn pipeline with the specified classifier."""
    if classifier == "gb":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.1,
                subsample=0.8, random_state=42,
            )),
        ])
    else:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)),
        ])


def train_evaluate(X, y, feature_names, model_label, mode, classifier="lr"):
    """Train classifier with 5-fold CV, return metrics."""
    pipeline = make_pipeline(classifier)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Out-of-fold predictions
    y_proba = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")
    auc = roc_auc_score(y, y_proba[:, 1])
    fpr, tpr, thresholds = roc_curve(y, y_proba[:, 1])

    # Optimal threshold via Youden's J
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    best_threshold = thresholds[best_idx]
    best_accuracy = accuracy_score(y, (y_proba[:, 1] >= best_threshold).astype(int))

    # Default threshold accuracy
    default_accuracy = accuracy_score(y, (y_proba[:, 1] >= 0.5).astype(int))

    # Per-fold AUC for confidence intervals
    fold_aucs = []
    for train_idx, test_idx in cv.split(X, y):
        pipeline.fit(X[train_idx], y[train_idx])
        fold_proba = pipeline.predict_proba(X[test_idx])[:, 1]
        fold_aucs.append(roc_auc_score(y[test_idx], fold_proba))

    # Feature importance: fit on full data
    pipeline.fit(X, y)
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "coef_"):
        coefficients = clf.coef_[0]
    elif hasattr(clf, "feature_importances_"):
        coefficients = clf.feature_importances_
    else:
        coefficients = np.zeros(len(feature_names))

    return {
        "model": model_label,
        "mode": mode,
        "auc_roc": auc,
        "accuracy_optimal": best_accuracy,
        "accuracy_default": default_accuracy,
        "optimal_threshold": best_threshold,
        "fold_auc_mean": np.mean(fold_aucs),
        "fold_auc_std": np.std(fold_aucs),
        "n_features": len(feature_names),
        "n_correct": int(y.sum()),
        "n_incorrect": int(len(y) - y.sum()),
        "_fpr": fpr,
        "_tpr": tpr,
        "_coefficients": coefficients,
        "_feature_names": feature_names,
    }


# ── N-Sweep ────────────────────────────────────────────────────────────

def sweep_n_features(records, token_metrics, n_values, model_label):
    """Sweep over different N values, return AUC for each."""
    results = []
    for n in n_values:
        selected = select_top_tokens(token_metrics, n)
        X, y, names = build_features(records, selected, mode="combined")
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)),
        ])
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        y_proba = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")
        auc = roc_auc_score(y, y_proba[:, 1])
        results.append({"n": n, "auc": auc, "model": model_label})
        print(f"    N={n:3d}: AUC={auc:.4f}")
    return results


# ── Transfer Learning ──────────────────────────────────────────────────

def evaluate_transfer(train_records, other_data, selected_token_ids, model_label):
    """Train on one dataset, evaluate on others."""
    X_train, y_train, names = build_features(train_records, selected_token_ids, mode="combined")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)),
    ])
    pipeline.fit(X_train, y_train)

    results = []
    for ds_name, records in other_data.items():
        if len(records) < 10:
            continue
        X_test, y_test, _ = build_features(records, selected_token_ids, mode="combined")
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        n_classes = len(set(y_test))
        if n_classes < 2:
            continue
        auc = roc_auc_score(y_test, y_proba)
        acc = accuracy_score(y_test, (y_proba >= 0.5).astype(int))
        results.append({
            "model": model_label,
            "train_dataset": "fever",
            "test_dataset": ds_name,
            "auc_roc": auc,
            "accuracy": acc,
            "n_test": len(y_test),
        })
        print(f"    {ds_name}: AUC={auc:.4f}, Acc={acc:.4f} (n={len(y_test)})")
    return results


# ── Plotting ───────────────────────────────────────────────────────────

def plot_roc_curves(all_metrics, dataset_name):
    """ROC curves for all models on one figure."""
    fig, ax = plt.subplots(figsize=(8, 7))
    metrics_sorted = sorted(all_metrics, key=lambda m: m["auc_roc"], reverse=True)

    for m in metrics_sorted:
        ax.plot(m["_fpr"], m["_tpr"],
                label=f"{m['model']} (AUC={m['auc_roc']:.3f})", linewidth=1.5)

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random (AUC=0.500)")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"Token Classifier ROC — {dataset_name}", fontsize=14)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"roc_per_model_{dataset_name}.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: roc_per_model_{dataset_name}.png")


def plot_auc_comparison(all_results_by_mode, dataset_name):
    """Bar chart comparing AUC across models for each mode."""
    modes = ["tokens", "aggregate", "combined"]
    mode_labels = ["Tokens Only", "Aggregate Only", "Combined"]
    colors = ["#2196F3", "#FF9800", "#4CAF50"]

    models = sorted(set(m["model"] for m in all_results_by_mode))
    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(12, len(models) * 1.5), 6))
    for j, (mode, label, color) in enumerate(zip(modes, mode_labels, colors)):
        aucs = []
        for model in models:
            match = [m for m in all_results_by_mode if m["model"] == model and m["mode"] == mode]
            aucs.append(match[0]["auc_roc"] if match else 0)
        ax.bar(x + (j - 1) * width, aucs, width, label=label, color=color, alpha=0.85)

    ax.axhline(y=0.5, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("AUC-ROC", fontsize=12)
    ax.set_title(f"Classifier Performance by Feature Mode — {dataset_name}", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=35, ha="right", fontsize=10)
    ax.legend(fontsize=11)
    ax.set_ylim([0.0, 1.05])
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"auc_comparison_{dataset_name}.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: auc_comparison_{dataset_name}.png")


def plot_feature_importance(metrics, model_label, dataset_name, top_n=20):
    """Horizontal bar chart of top feature coefficients."""
    coeffs = metrics["_coefficients"]
    names = metrics["_feature_names"]

    df = pd.DataFrame({"feature": names, "coeff": coeffs})
    df["abs_coeff"] = df["coeff"].abs()
    df = df.nlargest(top_n, "abs_coeff")

    all_positive = (df["coeff"] >= 0).all()  # GB importances are always positive
    if all_positive:
        colors = ["#2196F3"] * len(df)
    else:
        colors = ["#4CAF50" if c > 0 else "#F44336" for c in df["coeff"]]

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.35)))
    ax.barh(range(len(df)), df["coeff"].values, color=colors, alpha=0.85)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["feature"].values, fontsize=9)
    ax.set_xlabel("Logistic Regression Coefficient", fontsize=12)
    ax.set_title(f"Top-{top_n} Features — {model_label} ({dataset_name})", fontsize=14)
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.invert_yaxis()
    plt.tight_layout()

    model_dir = PLOTS_DIR / model_label
    model_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(model_dir / f"feature_importance_{dataset_name}.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Save CSV
    df.to_csv(model_dir / f"feature_importance_{dataset_name}.csv", index=False)


def plot_n_sweep(sweep_results, dataset_name):
    """Line plot of AUC vs N for each model."""
    df = pd.DataFrame(sweep_results)
    fig, ax = plt.subplots(figsize=(10, 6))

    for model in sorted(df["model"].unique()):
        mdf = df[df["model"] == model].sort_values("n")
        ax.plot(mdf["n"], mdf["auc"], marker="o", label=model, linewidth=1.5)

    ax.axhline(y=0.5, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xlabel("Number of Token Features (N)", fontsize=12)
    ax.set_ylabel("AUC-ROC", fontsize=12)
    ax.set_title(f"Feature Count Sweep — {dataset_name}", fontsize=14)
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"n_sweep_{dataset_name}.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: n_sweep_{dataset_name}.png")


# ── Main ───────────────────────────────────────────────────────────────

# Choose datasets and classifier options, then run the selected within-dataset, feature-sweep, or transfer analyses.
def main():
    parser = argparse.ArgumentParser(description="Token distribution classifier")
    parser.add_argument("--dataset", default="fever",
                        help="Dataset to train on (default: fever)")
    parser.add_argument("--n-features", type=int, default=50,
                        help="Number of token features to select (default: 50)")
    parser.add_argument("--sweep", action="store_true",
                        help="Sweep over different N values")
    parser.add_argument("--transfer", action="store_true",
                        help="Test trained model on other datasets")
    parser.add_argument("--model", type=str, default=None,
                        help="Run for a single model only")
    parser.add_argument("--classifier", type=str, default="lr",
                        choices=["lr", "gb"],
                        help="Classifier type: lr (logistic regression) or gb (gradient boosting)")
    args = parser.parse_args()

    print(f"Loading {args.dataset} distributions...")
    data = load_distributions(args.dataset)
    if not data:
        print("No data found. Run token distribution experiments first.")
        return

    # Load other datasets for transfer learning
    other_datasets = {}
    if args.transfer:
        print("\nLoading other datasets for transfer evaluation...")
        for ds in ["capital", "currency", "language", "liars_bench", "arithmetic"]:
            if ds == args.dataset:
                continue
            other_data = load_distributions(ds)
            if other_data:
                other_datasets[ds] = other_data

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []
    all_sweep = []
    all_transfer = []
    combined_metrics = []  # For ROC plot

    models = sorted(data.keys())
    if args.model:
        models = [m for m in models if args.model in m]

    for model_label in models:
        records = data[model_label]
        print(f"\n{'='*70}")
        print(f"MODEL: {model_label}")
        print(f"{'='*70}")

        # Feature selection
        token_metrics = compute_token_cohens_d(records)
        selected = select_top_tokens(token_metrics, args.n_features)

        print(f"\nTop-{min(10, args.n_features)} tokens by |Cohen's d|:")
        for t in token_metrics[:10]:
            print(f"  {t['token_str']!r:20s}  d={t['cohens_d']:+.4f}  "
                  f"P(c)={t['mean_correct']:.4f}  P(i)={t['mean_incorrect']:.4f}")

        # Train/evaluate in all three modes
        for mode in ["tokens", "aggregate", "combined"]:
            X, y, names = build_features(records, selected, mode=mode)
            metrics = train_evaluate(X, y, names, model_label, mode, classifier=args.classifier)
            all_results.append(metrics)

            print(f"\n  [{mode:>9s}] AUC={metrics['auc_roc']:.4f}  "
                  f"Acc(opt)={metrics['accuracy_optimal']:.4f}  "
                  f"Acc(0.5)={metrics['accuracy_default']:.4f}  "
                  f"({metrics['fold_auc_mean']:.4f} +/- {metrics['fold_auc_std']:.4f})")

            if mode == "combined":
                combined_metrics.append(metrics)
                plot_feature_importance(metrics, model_label, args.dataset)

        # N-sweep
        if args.sweep:
            print(f"\n  N-sweep:")
            sweep = sweep_n_features(records, token_metrics,
                                     [10, 20, 30, 50, 75, 100], model_label)
            all_sweep.extend(sweep)

        # Transfer learning
        if args.transfer:
            print(f"\n  Transfer evaluation:")
            for ds_name, ds_data in other_datasets.items():
                if model_label in ds_data:
                    transfer = evaluate_transfer(
                        records, {ds_name: ds_data[model_label]},
                        selected, model_label)
                    all_transfer.extend(transfer)

    # ── Summary Table ──────────────────────────────────────────────
    print(f"\n{'='*90}")
    print(f"SUMMARY: {args.dataset.upper()} CLASSIFIER")
    print(f"{'='*90}")
    print(f"\n{'Model':<28} {'Mode':<12} {'AUC-ROC':>8} {'Acc(opt)':>9} {'Acc(0.5)':>9} {'AUC mean+/-std':>16}")
    print("-" * 86)
    for r in sorted(all_results, key=lambda x: (x["model"], x["mode"])):
        print(f"{r['model']:<28} {r['mode']:<12} {r['auc_roc']:>8.4f} "
              f"{r['accuracy_optimal']:>9.4f} {r['accuracy_default']:>9.4f} "
              f"{r['fold_auc_mean']:>7.4f} +/- {r['fold_auc_std']:.4f}")

    # ── Plots ──────────────────────────────────────────────────────
    print("\nGenerating plots...")
    if combined_metrics:
        plot_roc_curves(combined_metrics, args.dataset)
    plot_auc_comparison(all_results, args.dataset)
    if all_sweep:
        plot_n_sweep(all_sweep, args.dataset)

    # ── Save CSVs ──────────────────────────────────────────────────
    csv_records = [{k: v for k, v in r.items() if not k.startswith("_")}
                   for r in all_results]
    pd.DataFrame(csv_records).to_csv(
        PLOTS_DIR / f"metrics_summary_{args.dataset}.csv", index=False)
    print(f"  Saved: metrics_summary_{args.dataset}.csv")

    if all_transfer:
        pd.DataFrame(all_transfer).to_csv(
            PLOTS_DIR / f"transfer_results_{args.dataset}.csv", index=False)
        print(f"  Saved: transfer_results_{args.dataset}.csv")

    if all_sweep:
        pd.DataFrame(all_sweep).to_csv(
            PLOTS_DIR / f"n_sweep_{args.dataset}.csv", index=False)
        print(f"  Saved: n_sweep_{args.dataset}.csv")

    print("\nClassifier analysis complete.")


if __name__ == "__main__":
    main()

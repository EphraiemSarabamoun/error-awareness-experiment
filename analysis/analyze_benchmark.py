"""
Benchmark-specific analysis with classification metrics.

Computes AUC-ROC, pairwise accuracy, and optimal-threshold accuracy
for commit probability results on the FEVER benchmark (or any dataset).

Auto-discovers results from results/commit_probabilities_*.jsonl and
filters to the specified dataset (default: "fever").

Usage:
    python analysis/analyze_benchmark.py
    python analysis/analyze_benchmark.py --dataset fever
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = PROJECT_ROOT / "plots" / "benchmark"


def load_results(dataset_filter: str) -> pd.DataFrame:
    """Load all commit_probabilities_*.jsonl and filter to the target dataset."""
    result_files = sorted(RESULTS_DIR.glob("commit_probabilities_*.jsonl"))
    if not result_files:
        print(f"No result files found in {RESULTS_DIR}")
        return pd.DataFrame()

    all_records = []
    for path in result_files:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("dataset") == dataset_filter:
                    all_records.append(rec)

    if not all_records:
        print(f"No records found for dataset '{dataset_filter}'")
        return pd.DataFrame()

    df = pd.DataFrame(all_records)
    if "model" in df.columns:
        df["model_label"] = df["model"].apply(lambda x: x.split("/")[-1])
    else:
        df["model_label"] = "unknown"

    print(f"Loaded {len(df)} '{dataset_filter}' records across {df['model_label'].nunique()} model(s)")
    return df


def cohens_d(group_a: np.ndarray, group_b: np.ndarray) -> float:
    """Compute Cohen's d effect size between two groups."""
    n_a, n_b = len(group_a), len(group_b)
    var_a, var_b = group_a.var(ddof=1), group_b.var(ddof=1)
    pooled_std = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
    if pooled_std == 0:
        return 0.0
    return (group_a.mean() - group_b.mean()) / pooled_std


def compute_metrics(df: pd.DataFrame, model_name: str) -> dict:
    """Compute all benchmark metrics for a single model."""
    mdf = df[df["model_label"] == model_name]
    correct = mdf[mdf["correct"] == True]["commit_prob"].values
    incorrect = mdf[mdf["correct"] == False]["commit_prob"].values

    y_true = mdf["correct"].astype(int).values
    y_score = mdf["commit_prob"].values

    # AUC-ROC
    auc = roc_auc_score(y_true, y_score)

    # ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_score)

    # Optimal threshold via Youden's J statistic
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    best_threshold = thresholds[best_idx]
    best_accuracy = np.mean((y_score >= best_threshold) == y_true)

    # Precision-Recall
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    avg_precision = average_precision_score(y_true, y_score)

    # Pairwise accuracy: randomly pair correct and incorrect examples,
    # check if the correct one has higher commit_prob
    rng = np.random.RandomState(42)
    n_pairs = min(len(correct), len(incorrect))
    correct_sample = rng.choice(correct, size=n_pairs, replace=False)
    incorrect_sample = rng.choice(incorrect, size=n_pairs, replace=False)
    pairwise_acc = np.mean(correct_sample > incorrect_sample)

    # Cohen's d and statistical tests
    d = cohens_d(correct, incorrect)
    t_stat, t_pval = stats.ttest_ind(correct, incorrect, equal_var=False)
    u_stat, u_pval = stats.mannwhitneyu(correct, incorrect, alternative="two-sided")

    return {
        "model": model_name,
        "n_correct": len(correct),
        "n_incorrect": len(incorrect),
        "auc_roc": auc,
        "avg_precision": avg_precision,
        "optimal_threshold": best_threshold,
        "optimal_accuracy": best_accuracy,
        "pairwise_accuracy": pairwise_acc,
        "cohens_d": d,
        "mean_correct": correct.mean(),
        "mean_incorrect": incorrect.mean(),
        "t_stat": t_stat,
        "t_pval": t_pval,
        "u_stat": u_stat,
        "u_pval": u_pval,
        # Keep curves for plotting
        "_fpr": fpr,
        "_tpr": tpr,
        "_precision": precision,
        "_recall": recall,
    }


def print_results(all_metrics: list[dict], dataset_name: str):
    """Print a summary table of benchmark results."""
    print("\n" + "=" * 80)
    print(f"BENCHMARK RESULTS: {dataset_name.upper()}")
    print("=" * 80)

    # Sort by AUC-ROC descending
    all_metrics = sorted(all_metrics, key=lambda m: m["auc_roc"], reverse=True)

    header = f"{'Model':<30} {'AUC-ROC':>8} {'Pairwise':>9} {'Accuracy':>9} {'Cohen d':>8} {'Threshold':>10}"
    print(f"\n{header}")
    print("-" * len(header))
    for m in all_metrics:
        print(f"{m['model']:<30} {m['auc_roc']:>8.4f} {m['pairwise_accuracy']:>8.4f} "
              f"{m['optimal_accuracy']:>9.4f} {m['cohens_d']:>8.4f} {m['optimal_threshold']:>10.6f}")

    print(f"\n{'Model':<30} {'Mean P(.) Correct':>18} {'Mean P(.) Incorrect':>20} {'t-stat':>8} {'p-value':>10}")
    print("-" * 90)
    for m in all_metrics:
        print(f"{m['model']:<30} {m['mean_correct']:>18.6f} {m['mean_incorrect']:>20.6f} "
              f"{m['t_stat']:>8.2f} {m['t_pval']:>10.2e}")


def plot_roc_curves(all_metrics: list[dict], dataset_name: str):
    """Plot ROC curves for all models on a single figure."""
    fig, ax = plt.subplots(figsize=(8, 7))

    # Sort by AUC descending for legend order
    all_metrics = sorted(all_metrics, key=lambda m: m["auc_roc"], reverse=True)

    for m in all_metrics:
        ax.plot(m["_fpr"], m["_tpr"],
                label=f"{m['model']} (AUC={m['auc_roc']:.3f})", linewidth=1.5)

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random (AUC=0.500)")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"ROC Curves -- {dataset_name.capitalize()} Benchmark", fontsize=14)
    ax.legend(fontsize=9, loc="lower right")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"roc_curves_{dataset_name}.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {PLOTS_DIR / f'roc_curves_{dataset_name}.png'}")


def plot_auc_comparison(all_metrics: list[dict], dataset_name: str):
    """Bar chart comparing AUC-ROC and pairwise accuracy across models."""
    all_metrics = sorted(all_metrics, key=lambda m: m["auc_roc"], reverse=True)
    models = [m["model"] for m in all_metrics]
    aucs = [m["auc_roc"] for m in all_metrics]
    pairwise = [m["pairwise_accuracy"] for m in all_metrics]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(10, len(models) * 1.5), 6))
    ax.bar(x - width / 2, aucs, width, label="AUC-ROC", color="#2196F3")
    ax.bar(x + width / 2, pairwise, width, label="Pairwise Accuracy", color="#4CAF50")
    ax.axhline(y=0.5, color="black", linewidth=0.8, linestyle="--", label="Random baseline")
    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(f"Benchmark Performance -- {dataset_name.capitalize()}", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right", fontsize=10)
    ax.legend(fontsize=11)
    ax.set_ylim([0.0, 1.05])
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"comparison_{dataset_name}.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {PLOTS_DIR / f'comparison_{dataset_name}.png'}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark analysis with classification metrics")
    parser.add_argument("--dataset", default="fever",
                        help="Dataset name to analyze (default: fever)")
    args = parser.parse_args()

    df = load_results(args.dataset)
    if df.empty:
        print("Run the experiment first with the benchmark dataset.")
        return

    all_metrics = []
    for model_name in sorted(df["model_label"].unique()):
        metrics = compute_metrics(df, model_name)
        all_metrics.append(metrics)

    print_results(all_metrics, args.dataset)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print("\nGenerating benchmark plots...")
    plot_roc_curves(all_metrics, args.dataset)
    plot_auc_comparison(all_metrics, args.dataset)

    # Save metrics to CSV (without curve data)
    csv_records = [{k: v for k, v in m.items() if not k.startswith("_")} for m in all_metrics]
    csv_path = PLOTS_DIR / f"metrics_{args.dataset}.csv"
    pd.DataFrame(csv_records).to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")

    print("\nBenchmark analysis complete.")


if __name__ == "__main__":
    main()

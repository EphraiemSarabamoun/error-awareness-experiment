"""
Analyze commit-token probability results and generate plots.

Loads results from results/commit_probabilities.jsonl, computes summary
statistics (mean, median, std, effect size, significance tests), and
generates publication-quality plots.

Usage:
    python analysis/analyze_results.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = PROJECT_ROOT / "results" / "commit_probabilities.jsonl"
PLOTS_DIR = PROJECT_ROOT / "plots"


def load_results() -> pd.DataFrame:
    """Load JSONL results into a DataFrame."""
    records = []
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    df = pd.DataFrame(records)
    print(f"Loaded {len(df)} results")
    return df


# ── Summary Statistics ─────────────────────────────────────────────────

def cohens_d(group_a: np.ndarray, group_b: np.ndarray) -> float:
    """Compute Cohen's d effect size between two groups."""
    n_a, n_b = len(group_a), len(group_b)
    var_a, var_b = group_a.var(ddof=1), group_b.var(ddof=1)
    pooled_std = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
    if pooled_std == 0:
        return 0.0
    return (group_a.mean() - group_b.mean()) / pooled_std


def print_summary(df: pd.DataFrame):
    """Print summary statistics for each dataset and correctness group."""
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)

    for ds_name in df["dataset"].unique():
        ds = df[df["dataset"] == ds_name]
        correct = ds[ds["correct"] == True]["commit_prob"].values
        incorrect = ds[ds["correct"] == False]["commit_prob"].values

        print(f"\n{'-' * 50}")
        print(f"Dataset: {ds_name.upper()} (n={len(ds)})")
        print(f"{'-' * 50}")

        for label, vals in [("Correct", correct), ("Incorrect", incorrect)]:
            print(f"\n  {label} (n={len(vals)}):")
            print(f"    Mean P(.)    = {vals.mean():.6f}")
            print(f"    Median P(.)  = {np.median(vals):.6f}")
            print(f"    Std P(.)     = {vals.std():.6f}")
            print(f"    Min P(.)     = {vals.min():.6f}")
            print(f"    Max P(.)     = {vals.max():.6f}")

        # Statistical tests
        d = cohens_d(correct, incorrect)
        t_stat, t_pval = stats.ttest_ind(correct, incorrect, equal_var=False)
        u_stat, u_pval = stats.mannwhitneyu(correct, incorrect, alternative="two-sided")

        print(f"\n  Difference (correct - incorrect):")
        print(f"    Mean diff    = {correct.mean() - incorrect.mean():.6f}")
        print(f"    Cohen's d    = {d:.4f}")
        print(f"    Welch t-test = t={t_stat:.4f}, p={t_pval:.2e}")
        print(f"    Mann-Whitney = U={u_stat:.0f}, p={u_pval:.2e}")

    # Arithmetic breakdown by operation
    if "operation" in df.columns:
        arith = df[df["dataset"] == "arithmetic"]
        if len(arith) > 0:
            print(f"\n{'-' * 50}")
            print("ARITHMETIC BREAKDOWN BY OPERATION")
            print(f"{'-' * 50}")
            for op in sorted(arith["operation"].unique()):
                subset = arith[arith["operation"] == op]
                c = subset[subset["correct"] == True]["commit_prob"].values
                ic = subset[subset["correct"] == False]["commit_prob"].values
                d = cohens_d(c, ic) if len(c) > 0 and len(ic) > 0 else float("nan")
                print(f"\n  Operation: {op}")
                print(f"    Correct   mean P(.) = {c.mean():.6f} (n={len(c)})")
                print(f"    Incorrect mean P(.) = {ic.mean():.6f} (n={len(ic)})")
                print(f"    Cohen's d = {d:.4f}")


# ── Plots ──────────────────────────────────────────────────────────────

def plot_histogram(df: pd.DataFrame):
    """Overlapping histograms of P(.) for correct vs incorrect, per dataset."""
    datasets = df["dataset"].unique()
    fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 5))
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds_name in zip(axes, datasets):
        ds = df[df["dataset"] == ds_name]
        correct = ds[ds["correct"] == True]["commit_prob"]
        incorrect = ds[ds["correct"] == False]["commit_prob"]

        ax.hist(correct, bins=80, alpha=0.6, label="Correct", color="#2196F3", density=True)
        ax.hist(incorrect, bins=80, alpha=0.6, label="Incorrect", color="#F44336", density=True)
        ax.set_xlabel("P(\".\")", fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.set_title(f"{ds_name.capitalize()} — Commit Probability", fontsize=13)
        ax.legend(fontsize=11)

    plt.tight_layout()
    path = PLOTS_DIR / "histogram_commit_prob.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_boxplot(df: pd.DataFrame):
    """Box plots of P(.) by correctness, per dataset."""
    fig, ax = plt.subplots(figsize=(8, 5))
    df["Correctness"] = df["correct"].map({True: "Correct", False: "Incorrect"})

    sns.boxplot(
        data=df,
        x="dataset",
        y="commit_prob",
        hue="Correctness",
        palette={"Correct": "#2196F3", "Incorrect": "#F44336"},
        ax=ax,
    )
    ax.set_xlabel("Dataset", fontsize=12)
    ax.set_ylabel("P(\".\")", fontsize=12)
    ax.set_title("Commit Probability by Correctness", fontsize=13)
    ax.legend(fontsize=11)

    plt.tight_layout()
    path = PLOTS_DIR / "boxplot_commit_prob.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_error_magnitude_scatter(df: pd.DataFrame):
    """Scatter plot of error magnitude vs P(.) for incorrect arithmetic examples."""
    arith = df[(df["dataset"] == "arithmetic") & (df["correct"] == False)]
    if len(arith) == 0 or "error_magnitude" not in arith.columns:
        print("  Skipping error-magnitude scatter (no arithmetic incorrect data)")
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    # Subsample for readability if dataset is large
    plot_data = arith if len(arith) <= 5000 else arith.sample(5000, random_state=42)

    ax.scatter(
        plot_data["error_magnitude"],
        plot_data["commit_prob"],
        alpha=0.15,
        s=8,
        color="#F44336",
        rasterized=True,
    )

    # Regression line
    slope, intercept, r, p, se = stats.linregress(
        arith["error_magnitude"], arith["commit_prob"]
    )
    x_line = np.linspace(arith["error_magnitude"].min(), arith["error_magnitude"].max(), 100)
    ax.plot(x_line, intercept + slope * x_line, color="black", linewidth=2,
            label=f"r={r:.3f}, p={p:.2e}")

    ax.set_xlabel("Error Magnitude", fontsize=12)
    ax.set_ylabel("P(\".\")", fontsize=12)
    ax.set_title("Error Magnitude vs Commit Probability (Arithmetic, Incorrect)", fontsize=13)
    ax.legend(fontsize=11)

    plt.tight_layout()
    path = PLOTS_DIR / "scatter_error_magnitude.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_violin(df: pd.DataFrame):
    """Violin plots showing full distribution shape."""
    fig, ax = plt.subplots(figsize=(8, 5))
    df["Correctness"] = df["correct"].map({True: "Correct", False: "Incorrect"})

    sns.violinplot(
        data=df,
        x="dataset",
        y="commit_prob",
        hue="Correctness",
        split=True,
        palette={"Correct": "#2196F3", "Incorrect": "#F44336"},
        ax=ax,
        inner="quartile",
    )
    ax.set_xlabel("Dataset", fontsize=12)
    ax.set_ylabel("P(\".\")", fontsize=12)
    ax.set_title("Commit Probability Distribution", fontsize=13)
    ax.legend(fontsize=11)

    plt.tight_layout()
    path = PLOTS_DIR / "violin_commit_prob.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Main ───────────────────────────────────────────────────────────────

def main():
    if not RESULTS_PATH.exists():
        print(f"Results not found at {RESULTS_PATH}")
        print("Run the experiment first: python experiments/run_commit_probability.py")
        return

    df = load_results()

    # Summary statistics
    print_summary(df)

    # Plots
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print("\nGenerating plots...")
    plot_histogram(df)
    plot_boxplot(df)
    plot_error_magnitude_scatter(df)
    plot_violin(df)

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()

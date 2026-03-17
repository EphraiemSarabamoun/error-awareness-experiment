"""
Analyze commit-token probability results and generate plots.

Scans results/ for all commit_probabilities_*.jsonl files, computes
summary statistics per model, and generates per-model and cross-model
comparative plots.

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
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = PROJECT_ROOT / "plots"


def load_all_results() -> pd.DataFrame:
    """Load all commit_probabilities_*.jsonl files into a single DataFrame."""
    result_files = sorted(RESULTS_DIR.glob("commit_probabilities_*.jsonl"))
    if not result_files:
        print(f"No result files found in {RESULTS_DIR}")
        return pd.DataFrame()

    all_records = []
    for path in result_files:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                all_records.append(json.loads(line))
        # Derive model label from filename as fallback
        label = path.stem.replace("commit_probabilities_", "")
        print(f"  Loaded {path.name} ({sum(1 for r in all_records if r.get('model','').lower().endswith(label) or True)})")

    df = pd.DataFrame(all_records)

    # Create a short display label from the full model ID
    if "model" in df.columns:
        df["model_label"] = df["model"].apply(lambda x: x.split("/")[-1])
    else:
        df["model_label"] = "unknown"

    print(f"\nTotal: {len(df)} results across {df['model_label'].nunique()} model(s)")
    for m in df["model_label"].unique():
        print(f"  {m}: {len(df[df['model_label'] == m])} examples")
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
    """Print summary statistics for each model and dataset."""
    for model_name in sorted(df["model_label"].unique()):
        mdf = df[df["model_label"] == model_name]

        print("\n" + "=" * 70)
        print(f"MODEL: {model_name}")
        print("=" * 70)

        for ds_name in mdf["dataset"].unique():
            ds = mdf[mdf["dataset"] == ds_name]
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

            d = cohens_d(correct, incorrect)
            t_stat, t_pval = stats.ttest_ind(correct, incorrect, equal_var=False)
            u_stat, u_pval = stats.mannwhitneyu(correct, incorrect, alternative="two-sided")

            print(f"\n  Difference (correct - incorrect):")
            print(f"    Mean diff    = {correct.mean() - incorrect.mean():.6f}")
            print(f"    Cohen's d    = {d:.4f}")
            print(f"    Welch t-test = t={t_stat:.4f}, p={t_pval:.2e}")
            print(f"    Mann-Whitney = U={u_stat:.0f}, p={u_pval:.2e}")

        # Arithmetic breakdown by operation
        if "operation" in mdf.columns:
            arith = mdf[mdf["dataset"] == "arithmetic"]
            if len(arith) > 0:
                print(f"\n{'-' * 50}")
                print("ARITHMETIC BREAKDOWN BY OPERATION")
                print(f"{'-' * 50}")
                for op in sorted(arith["operation"].dropna().unique()):
                    subset = arith[arith["operation"] == op]
                    c = subset[subset["correct"] == True]["commit_prob"].values
                    ic = subset[subset["correct"] == False]["commit_prob"].values
                    d = cohens_d(c, ic) if len(c) > 0 and len(ic) > 0 else float("nan")
                    print(f"\n  Operation: {op}")
                    print(f"    Correct   mean P(.) = {c.mean():.6f} (n={len(c)})")
                    print(f"    Incorrect mean P(.) = {ic.mean():.6f} (n={len(ic)})")
                    print(f"    Cohen's d = {d:.4f}")


# ── Per-Model Plots ───────────────────────────────────────────────────

def plot_per_model(df: pd.DataFrame):
    """Generate histogram, boxplot, violin, and scatter per model."""
    for model_name in sorted(df["model_label"].unique()):
        mdf = df[df["model_label"] == model_name].copy()
        safe_name = model_name.lower().replace(" ", "_")
        model_plot_dir = PLOTS_DIR / safe_name
        model_plot_dir.mkdir(parents=True, exist_ok=True)

        # ── Histogram ──
        datasets = mdf["dataset"].unique()
        fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 5))
        if len(datasets) == 1:
            axes = [axes]
        for ax, ds_name in zip(axes, datasets):
            ds = mdf[mdf["dataset"] == ds_name]
            ax.hist(ds[ds["correct"] == True]["commit_prob"], bins=80, alpha=0.6,
                    label="Correct", color="#2196F3", density=True)
            ax.hist(ds[ds["correct"] == False]["commit_prob"], bins=80, alpha=0.6,
                    label="Incorrect", color="#F44336", density=True)
            ax.set_xlabel('P(".")', fontsize=12)
            ax.set_ylabel("Density", fontsize=12)
            ax.set_title(f"{ds_name.capitalize()}", fontsize=13)
            ax.legend(fontsize=11)
        fig.suptitle(f"{model_name} -- Commit Probability", fontsize=14, y=1.02)
        plt.tight_layout()
        plt.savefig(model_plot_dir / "histogram.png", dpi=300, bbox_inches="tight")
        plt.close()

        # ── Boxplot ──
        fig, ax = plt.subplots(figsize=(8, 5))
        mdf["Correctness"] = mdf["correct"].map({True: "Correct", False: "Incorrect"})
        sns.boxplot(data=mdf, x="dataset", y="commit_prob", hue="Correctness",
                    palette={"Correct": "#2196F3", "Incorrect": "#F44336"}, ax=ax)
        ax.set_xlabel("Dataset", fontsize=12)
        ax.set_ylabel('P(".")', fontsize=12)
        ax.set_title(f"{model_name} -- Boxplot", fontsize=13)
        plt.tight_layout()
        plt.savefig(model_plot_dir / "boxplot.png", dpi=300, bbox_inches="tight")
        plt.close()

        # ── Violin ──
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.violinplot(data=mdf, x="dataset", y="commit_prob", hue="Correctness",
                       split=True, palette={"Correct": "#2196F3", "Incorrect": "#F44336"},
                       ax=ax, inner="quartile")
        ax.set_xlabel("Dataset", fontsize=12)
        ax.set_ylabel('P(".")', fontsize=12)
        ax.set_title(f"{model_name} -- Violin", fontsize=13)
        plt.tight_layout()
        plt.savefig(model_plot_dir / "violin.png", dpi=300, bbox_inches="tight")
        plt.close()

        # ── Error magnitude scatter (arithmetic only) ──
        arith = mdf[(mdf["dataset"] == "arithmetic") & (mdf["correct"] == False)]
        if len(arith) > 0 and "error_magnitude" in arith.columns:
            fig, ax = plt.subplots(figsize=(8, 5))
            plot_data = arith if len(arith) <= 5000 else arith.sample(5000, random_state=42)
            ax.scatter(plot_data["error_magnitude"], plot_data["commit_prob"],
                       alpha=0.15, s=8, color="#F44336", rasterized=True)
            slope, intercept, r, p, se = stats.linregress(
                arith["error_magnitude"], arith["commit_prob"])
            x_line = np.linspace(arith["error_magnitude"].min(), arith["error_magnitude"].max(), 100)
            ax.plot(x_line, intercept + slope * x_line, color="black", linewidth=2,
                    label=f"r={r:.3f}, p={p:.2e}")
            ax.set_xlabel("Error Magnitude", fontsize=12)
            ax.set_ylabel('P(".")', fontsize=12)
            ax.set_title(f"{model_name} -- Error Magnitude vs P(\".\")", fontsize=13)
            ax.legend(fontsize=11)
            plt.tight_layout()
            plt.savefig(model_plot_dir / "scatter_error_magnitude.png", dpi=300, bbox_inches="tight")
            plt.close()

        print(f"  Saved per-model plots: {model_plot_dir}/")


# ── Cross-Model Comparison Plots ──────────────────────────────────────

def plot_cross_model_comparison(df: pd.DataFrame):
    """Generate comparative plots across all models."""
    models = sorted(df["model_label"].unique())
    if len(models) < 2:
        print("  Skipping cross-model comparison (only 1 model)")
        return

    # ── Cohen's d comparison bar chart ──
    records = []
    for model_name in models:
        mdf = df[df["model_label"] == model_name]
        for ds_name in mdf["dataset"].unique():
            ds = mdf[mdf["dataset"] == ds_name]
            c = ds[ds["correct"] == True]["commit_prob"].values
            ic = ds[ds["correct"] == False]["commit_prob"].values
            d = cohens_d(c, ic)
            records.append({"model": model_name, "dataset": ds_name, "cohens_d": d})

    effect_df = pd.DataFrame(records)

    fig, ax = plt.subplots(figsize=(max(10, len(models) * 2), 6))
    sns.barplot(data=effect_df, x="model", y="cohens_d", hue="dataset",
                palette="Set2", ax=ax)
    ax.axhline(y=0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Cohen's d (correct - incorrect)", fontsize=12)
    ax.set_title("Effect Size Comparison Across Models", fontsize=14)
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "comparison_cohens_d.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {PLOTS_DIR / 'comparison_cohens_d.png'}")

    # ── Mean P(.) grouped bar chart ──
    records = []
    for model_name in models:
        mdf = df[df["model_label"] == model_name]
        for ds_name in mdf["dataset"].unique():
            ds = mdf[mdf["dataset"] == ds_name]
            for correctness in [True, False]:
                vals = ds[ds["correct"] == correctness]["commit_prob"].values
                label = "Correct" if correctness else "Incorrect"
                records.append({
                    "model": model_name,
                    "dataset": ds_name,
                    "correctness": label,
                    "mean_commit_prob": vals.mean(),
                })

    mean_df = pd.DataFrame(records)

    for ds_name in df["dataset"].unique():
        ds_data = mean_df[mean_df["dataset"] == ds_name]
        fig, ax = plt.subplots(figsize=(max(10, len(models) * 2), 6))
        sns.barplot(data=ds_data, x="model", y="mean_commit_prob", hue="correctness",
                    palette={"Correct": "#2196F3", "Incorrect": "#F44336"}, ax=ax)
        ax.set_xlabel("Model", fontsize=12)
        ax.set_ylabel('Mean P(".")', fontsize=12)
        ax.set_title(f"{ds_name.capitalize()} -- Mean Commit Probability by Model", fontsize=14)
        ax.tick_params(axis="x", rotation=30)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"comparison_mean_{ds_name}.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {PLOTS_DIR / f'comparison_mean_{ds_name}.png'}")


# ── Main ───────────────────────────────────────────────────────────────

def main():
    df = load_all_results()
    if df.empty:
        print("Run the experiment first: python experiments/run_commit_probability.py")
        return

    print_summary(df)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print("\nGenerating per-model plots...")
    plot_per_model(df)
    print("\nGenerating cross-model comparison plots...")
    plot_cross_model_comparison(df)

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()

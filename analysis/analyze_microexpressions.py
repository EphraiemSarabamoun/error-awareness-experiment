"""
Analyze token distributions to find "microexpressions" — tokens whose
probability shifts most between correct and incorrect statements.

Loads top-k distribution data from results/distributions/, computes
per-token discriminative metrics (Cohen's d, mean difference, frequency
shift), and generates ranked tables, bar charts, and cross-model heatmaps.

Usage:
    python analysis/analyze_microexpressions.py
"""

import json
import sys
import io
from pathlib import Path
from collections import defaultdict

# Ensure stdout can handle Unicode (Windows cp1252 can't print some tokens)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats as scipy_stats

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "distributions"
PLOTS_DIR = PROJECT_ROOT / "plots" / "microexpressions"


# ── Data Loading ───────────────────────────────────────────────────────

def load_all_distributions() -> pd.DataFrame:
    """Load all token_dist_*.jsonl files into a single DataFrame."""
    result_files = sorted(RESULTS_DIR.glob("token_dist_*.jsonl"))
    if not result_files:
        print(f"No distribution files found in {RESULTS_DIR}")
        return pd.DataFrame()

    all_records = []
    for path in result_files:
        count_before = len(all_records)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                all_records.append(json.loads(line))
        count_this_file = len(all_records) - count_before
        print(f"  Loaded {path.name} ({count_this_file} records)")

    df = pd.DataFrame(all_records)

    # Split arithmetic into per-operation datasets
    op_map = {"+": "addition", "-": "subtraction", "*": "multiplication"}
    mask = df["dataset"] == "arithmetic"
    if "operation" in df.columns:
        df.loc[mask, "dataset"] = df.loc[mask, "operation"].map(op_map)

    if "model" in df.columns:
        df["model_label"] = df["model"].apply(lambda x: x.split("/")[-1])
    else:
        df["model_label"] = "unknown"

    print(f"\nTotal: {len(df)} results across {df['model_label'].nunique()} model(s)")
    for m in sorted(df["model_label"].unique()):
        print(f"  {m}: {len(df[df['model_label'] == m])} examples")
    return df


# ── Token Metrics ──────────────────────────────────────────────────────

def compute_token_metrics(df_subset: pd.DataFrame) -> pd.DataFrame:
    """
    Compute discriminative metrics for every token seen in a model+dataset slice.

    For each unique token that appears in any example's top-k:
      - mean_prob_correct / mean_prob_incorrect:
            mean P(token) across all correct/incorrect examples.
            Examples where the token is NOT in top-k contribute 0 to the sum
            (valid approximation since those probabilities are below the top-k
            threshold and thus negligibly small).
      - mean_diff:  mean_correct - mean_incorrect
      - cohens_d:   standardized effect size
      - freq_correct / freq_incorrect:
            fraction of correct/incorrect examples where the token appears in top-k
      - freq_diff:  freq_correct - freq_incorrect
    """
    correct_rows = df_subset[df_subset["correct"] == True]
    incorrect_rows = df_subset[df_subset["correct"] == False]
    n_correct = len(correct_rows)
    n_incorrect = len(incorrect_rows)

    if n_correct == 0 or n_incorrect == 0:
        return pd.DataFrame()

    # Accumulate per-token probability sums and counts
    # token_id -> {sum_c, count_c, sum_i, count_i, sum_sq_c, sum_sq_i}
    token_stats = defaultdict(lambda: {
        "sum_c": 0.0, "count_c": 0, "sum_sq_c": 0.0,
        "sum_i": 0.0, "count_i": 0, "sum_sq_i": 0.0,
    })
    token_id_to_str = {}

    for _, row in correct_rows.iterrows():
        for tid, tstr, prob in zip(row["top_token_ids"], row["top_token_strs"], row["top_probs"]):
            s = token_stats[tid]
            s["sum_c"] += prob
            s["count_c"] += 1
            s["sum_sq_c"] += prob * prob
            token_id_to_str[tid] = tstr

    for _, row in incorrect_rows.iterrows():
        for tid, tstr, prob in zip(row["top_token_ids"], row["top_token_strs"], row["top_probs"]):
            s = token_stats[tid]
            s["sum_i"] += prob
            s["count_i"] += 1
            s["sum_sq_i"] += prob * prob
            token_id_to_str[tid] = tstr

    # Compute metrics for each token
    records = []
    for tid, s in token_stats.items():
        # Mean probability (0-padded for examples where token wasn't in top-k)
        mean_c = s["sum_c"] / n_correct
        mean_i = s["sum_i"] / n_incorrect

        mean_diff = mean_c - mean_i

        # Variance using E[X^2] - E[X]^2, accounting for zero-padded examples.
        # Total sum of squares includes (n - count) zeros.
        mean_sq_c = s["sum_sq_c"] / n_correct
        mean_sq_i = s["sum_sq_i"] / n_incorrect
        var_c = mean_sq_c - mean_c ** 2
        var_i = mean_sq_i - mean_i ** 2

        # Bessel correction: multiply by n/(n-1) for sample variance
        if n_correct > 1:
            var_c = var_c * n_correct / (n_correct - 1)
        if n_incorrect > 1:
            var_i = var_i * n_incorrect / (n_incorrect - 1)

        # Cohen's d with pooled standard deviation
        pooled_var = ((n_correct - 1) * var_c + (n_incorrect - 1) * var_i) / (n_correct + n_incorrect - 2)
        pooled_std = np.sqrt(max(pooled_var, 0))
        d = mean_diff / pooled_std if pooled_std > 0 else 0.0

        freq_c = s["count_c"] / n_correct
        freq_i = s["count_i"] / n_incorrect

        records.append({
            "token_id": tid,
            "token_str": token_id_to_str[tid],
            "mean_prob_correct": round(mean_c, 8),
            "mean_prob_incorrect": round(mean_i, 8),
            "mean_diff": round(mean_diff, 8),
            "abs_mean_diff": round(abs(mean_diff), 8),
            "cohens_d": round(d, 4),
            "abs_cohens_d": round(abs(d), 4),
            "freq_correct": round(freq_c, 4),
            "freq_incorrect": round(freq_i, 4),
            "freq_diff": round(freq_c - freq_i, 4),
            "direction": "toward_correct" if mean_diff > 0 else "toward_incorrect",
        })

    result_df = pd.DataFrame(records)
    result_df = result_df.sort_values("abs_cohens_d", ascending=False).reset_index(drop=True)
    return result_df


# ── Printing ───────────────────────────────────────────────────────────

def print_top_tokens(metrics_df: pd.DataFrame, model: str, dataset: str, n: int = 15):
    """Print the top discriminative tokens in both directions."""
    print(f"\n{'=' * 80}")
    print(f"MODEL: {model} | DATASET: {dataset.upper()}")
    print(f"{'=' * 80}")

    if metrics_df.empty:
        print("  No data")
        return

    header = f"  {'Token':<20} {'Cohen d':>8} {'Mean Diff':>10} {'P(corr)':>9} {'P(incorr)':>10} {'Freq C':>7} {'Freq I':>7}"
    sep =    f"  {'-'*20} {'-'*8} {'-'*10} {'-'*9} {'-'*10} {'-'*7} {'-'*7}"

    # Tokens more probable for correct statements
    toward_correct = metrics_df[metrics_df["direction"] == "toward_correct"].head(n)
    print(f"\n  Tokens MORE probable for CORRECT statements (model commits more readily):")
    print(header)
    print(sep)
    for _, row in toward_correct.iterrows():
        tstr = repr(row["token_str"])[:20]
        print(f"  {tstr:<20} {row['cohens_d']:>+8.4f} {row['mean_diff']:>+10.6f} "
              f"{row['mean_prob_correct']:>9.6f} {row['mean_prob_incorrect']:>10.6f} "
              f"{row['freq_correct']:>6.1%} {row['freq_incorrect']:>6.1%}")

    # Tokens more probable for incorrect statements
    toward_incorrect = metrics_df[metrics_df["direction"] == "toward_incorrect"].head(n)
    print(f"\n  Tokens MORE probable for INCORRECT statements (model's reluctance signals):")
    print(header)
    print(sep)
    for _, row in toward_incorrect.iterrows():
        tstr = repr(row["token_str"])[:20]
        print(f"  {tstr:<20} {row['cohens_d']:>+8.4f} {row['mean_diff']:>+10.6f} "
              f"{row['mean_prob_correct']:>9.6f} {row['mean_prob_incorrect']:>10.6f} "
              f"{row['freq_correct']:>6.1%} {row['freq_incorrect']:>6.1%}")


# ── Per-Model Plots ───────────────────────────────────────────────────

def plot_top_tokens_bar(metrics_df: pd.DataFrame, model: str, dataset: str, plot_dir: Path, n: int = 15):
    """Horizontal bar chart of the top-N most discriminative tokens by Cohen's d."""
    if metrics_df.empty or len(metrics_df) == 0:
        return

    plot_dir.mkdir(parents=True, exist_ok=True)

    top = metrics_df.head(n).copy()
    top["display"] = top["token_str"].apply(lambda s: repr(s) if len(repr(s)) <= 25 else repr(s)[:22] + "...")
    top = top.iloc[::-1]  # Reverse so largest bar is at top

    colors = ["#2196F3" if d == "toward_correct" else "#F44336" for d in top["direction"]]

    fig, ax = plt.subplots(figsize=(10, max(4, n * 0.35)))
    ax.barh(range(len(top)), top["cohens_d"].values, color=colors)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["display"].values, fontsize=9, fontfamily="monospace")
    ax.axvline(x=0, color="black", linewidth=0.8)
    ax.set_xlabel("Cohen's d (correct − incorrect)", fontsize=11)
    ax.set_title(f"{model} — {dataset.capitalize()}\nMost Discriminative Tokens", fontsize=12)

    from matplotlib.patches import Patch
    legend = [
        Patch(facecolor="#2196F3", label="More probable for correct"),
        Patch(facecolor="#F44336", label="More probable for incorrect"),
    ]
    ax.legend(handles=legend, loc="best", fontsize=9)

    plt.tight_layout()
    safe_ds = dataset.lower().replace(" ", "_")
    plt.savefig(plot_dir / f"top_tokens_{safe_ds}.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_token_distributions(
    metrics_df: pd.DataFrame,
    df_subset: pd.DataFrame,
    model: str,
    dataset: str,
    plot_dir: Path,
    n: int = 6,
):
    """
    For the top-N most discriminative tokens, plot overlapping histograms
    of P(token) for correct vs incorrect examples.
    """
    if metrics_df.empty or len(metrics_df) == 0:
        return

    plot_dir.mkdir(parents=True, exist_ok=True)
    top_tokens = metrics_df.head(n)

    correct_rows = df_subset[df_subset["correct"] == True]
    incorrect_rows = df_subset[df_subset["correct"] == False]

    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for idx, (_, token_row) in enumerate(top_tokens.iterrows()):
        if idx >= len(axes):
            break
        ax = axes[idx]
        tid = token_row["token_id"]
        tstr = repr(token_row["token_str"])

        # Extract P(token) for each example (0 if not in top-k)
        def get_probs_for_token(rows, token_id):
            probs = []
            for _, row in rows.iterrows():
                found = False
                for t, p in zip(row["top_token_ids"], row["top_probs"]):
                    if t == token_id:
                        probs.append(p)
                        found = True
                        break
                if not found:
                    probs.append(0.0)
            return np.array(probs)

        probs_c = get_probs_for_token(correct_rows, tid)
        probs_i = get_probs_for_token(incorrect_rows, tid)

        ax.hist(probs_c, bins=50, alpha=0.6, label="Correct", color="#2196F3", density=True)
        ax.hist(probs_i, bins=50, alpha=0.6, label="Incorrect", color="#F44336", density=True)
        ax.set_xlabel(f"P({tstr})", fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        ax.set_title(f"{tstr}  (d={token_row['cohens_d']:+.3f})", fontsize=10)
        ax.legend(fontsize=8)

    # Hide unused subplots
    for idx in range(len(top_tokens), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(f"{model} — {dataset.capitalize()}\nToken Probability Distributions", fontsize=13, y=1.02)
    plt.tight_layout()
    safe_ds = dataset.lower().replace(" ", "_")
    plt.savefig(plot_dir / f"token_dists_{safe_ds}.png", dpi=300, bbox_inches="tight")
    plt.close()


# ── Cross-Model Heatmap ───────────────────────────────────────────────

def plot_cross_model_heatmap(all_metrics: dict, plot_dir: Path, n: int = 20):
    """
    Heatmap of top discriminative tokens across models, per dataset.

    all_metrics: {(model_label, dataset): metrics_df}
    """
    plot_dir.mkdir(parents=True, exist_ok=True)

    datasets = sorted(set(ds for _, ds in all_metrics.keys()))
    models = sorted(set(m for m, _ in all_metrics.keys()))

    if len(models) < 2:
        print("  Skipping cross-model heatmap (only 1 model)")
        return

    for dataset in datasets:
        # Build a full lookup of ALL token scores per model (not just top-N)
        full_scores = {}  # model -> {token_str: cohens_d}
        for model in models:
            key = (model, dataset)
            if key not in all_metrics or all_metrics[key].empty:
                full_scores[model] = {}
                continue
            mdf = all_metrics[key]
            full_scores[model] = dict(zip(mdf["token_str"], mdf["cohens_d"]))

        # Select which tokens to show: pick those in the top-N for at least one model
        candidate_tokens = set()
        for model in models:
            key = (model, dataset)
            if key not in all_metrics or all_metrics[key].empty:
                continue
            candidate_tokens.update(all_metrics[key].head(n)["token_str"].tolist())

        if not candidate_tokens:
            continue

        # Rank by mean |Cohen's d| across models, using actual values (0 only if truly absent)
        token_list = sorted(
            candidate_tokens,
            key=lambda t: np.mean([abs(full_scores[m].get(t, 0)) for m in models]),
            reverse=True,
        )[:n]

        if not token_list:
            continue

        # Build matrix using full scores — now 0 only means the token genuinely
        # never appeared in that model's top-k distribution (negligible effect)
        matrix = np.array([
            [full_scores[m].get(token, 0) for m in models]
            for token in token_list
        ])

        token_labels = [repr(t) for t in token_list]

        fig_width = max(8, len(models) * 1.5)
        fig_height = max(5, len(token_list) * 0.4)
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))

        vmax = max(abs(matrix.min()), abs(matrix.max()), 0.01)
        sns.heatmap(
            matrix, ax=ax,
            xticklabels=models,
            yticklabels=token_labels,
            cmap="RdBu",
            center=0,
            vmin=-vmax, vmax=vmax,
            annot=True, fmt=".2f",
            linewidths=0.5,
            cbar_kws={"label": "Cohen's d"},
        )
        ax.set_title(
            f"{dataset.capitalize()} — Token Discriminability Across Models\n"
            f"(blue = more probable for correct, red = more probable for incorrect)",
            fontsize=11,
        )
        ax.tick_params(axis="x", rotation=30)
        ax.tick_params(axis="y", labelsize=9)
        plt.tight_layout()
        plt.savefig(plot_dir / f"heatmap_{dataset}.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {plot_dir / f'heatmap_{dataset}.png'}")


# ── Main ───────────────────────────────────────────────────────────────

def main():
    print("Loading distribution data...\n")
    df = load_all_distributions()
    if df.empty:
        print("Run the experiment first: python experiments/run_token_distribution.py")
        return

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    all_metrics = {}  # (model_label, dataset) -> metrics_df

    for model_name in sorted(df["model_label"].unique()):
        mdf = df[df["model_label"] == model_name]
        model_plot_dir = PLOTS_DIR / model_name.lower().replace(" ", "_")

        for ds_name in sorted(mdf["dataset"].unique()):
            ds = mdf[mdf["dataset"] == ds_name]

            print(f"\nComputing metrics: {model_name} / {ds_name} ({len(ds)} examples)...")
            metrics = compute_token_metrics(ds)
            all_metrics[(model_name, ds_name)] = metrics

            # Print ranked table
            print_top_tokens(metrics, model_name, ds_name)

            # Save metrics to CSV
            model_plot_dir.mkdir(parents=True, exist_ok=True)
            safe_ds = ds_name.lower().replace(" ", "_")
            csv_path = model_plot_dir / f"metrics_{safe_ds}.csv"
            metrics.to_csv(csv_path, index=False)

            # Generate plots
            plot_top_tokens_bar(metrics, model_name, ds_name, model_plot_dir)
            plot_token_distributions(metrics, ds, model_name, ds_name, model_plot_dir)

        print(f"\n  Saved per-model plots and CSVs: {model_plot_dir}/")

    # Cross-model comparison
    if len(df["model_label"].unique()) >= 2:
        print("\nGenerating cross-model heatmaps...")
        plot_cross_model_heatmap(all_metrics, PLOTS_DIR)

    print("\nMicroexpression analysis complete.")


if __name__ == "__main__":
    main()

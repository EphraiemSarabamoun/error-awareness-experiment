"""
Analyze error-awareness tokens in top-k token distributions.

For each model and dataset, computes the average probability of
error-awareness tokens (wrong, false, incorrect, liar, etc.) for
correct vs incorrect statements, and generates grouped bar charts.

Auto-discovers results from results/distributions/token_dist_*.jsonl.

Usage:
    python analysis/analyze_error_tokens.py
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "distributions"
PLOTS_DIR = PROJECT_ROOT / "plots" / "error_tokens"

# ── Error-awareness tokens ─────────────────────────────────────────────
# Lowercase stems — we match if the lowered, stripped token contains any of these
ERROR_TOKENS = [
    "wrong", "false", "incorrect", "untrue", "liar", "lie", "lies",
    "fraud", "fake", "decei", "mislead", "dishonest",
]


def model_label_from_path(path: Path) -> str:
    """Extract model label from filename like token_dist_gemma-2-9b.jsonl."""
    name = path.stem  # token_dist_gemma-2-9b
    return name.replace("token_dist_", "")


def compute_error_token_probs(filepath: Path) -> dict:
    """Compute average error-token probability per dataset, split by correct/incorrect."""
    results = {}  # dataset -> {correct_probs: [...], incorrect_probs: [...]}

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            ds = rec.get("dataset", "unknown")
            if ds not in results:
                results[ds] = {"correct_probs": [], "incorrect_probs": []}

            # Sum probabilities of all error-awareness tokens in top-k
            error_prob_sum = 0.0
            for tok_str, prob in zip(rec["top_token_strs"], rec["top_probs"]):
                tok_lower = tok_str.strip().lower()
                for error_word in ERROR_TOKENS:
                    if error_word in tok_lower and tok_lower not in (
                        "earlier", "flying", "supplies", "supplying", "supplier",
                        "suppliers", "supplied", "fibers", "fiber", "families",
                        "familiar", "unfamiliar", "applied", "applying", "implies",
                        "implying", "implied", "clients", "client", "clientele",
                        "relied", "relies", "relying", "relief", "resilience",
                        "peculiar", "assemblies", "allies", "anomalies",
                        "butterflies", "stricken", "multiplying", "charlie",
                        "gottlieb", "underlying", "believing", "believed",
                    ):
                        error_prob_sum += prob
                        break

            if rec["correct"]:
                results[ds]["correct_probs"].append(error_prob_sum)
            else:
                results[ds]["incorrect_probs"].append(error_prob_sum)

    return results


def plot_grouped_bars(all_data: dict, dataset_name: str):
    """Generate a grouped bar chart for one dataset across all models."""
    models = []
    correct_means = []
    incorrect_means = []

    for model_label in sorted(all_data.keys()):
        ds_data = all_data[model_label].get(dataset_name)
        if ds_data is None:
            continue
        c = np.array(ds_data["correct_probs"])
        i = np.array(ds_data["incorrect_probs"])
        if len(c) == 0 or len(i) == 0:
            continue
        models.append(model_label)
        correct_means.append(c.mean())
        incorrect_means.append(i.mean())

    if not models:
        return

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(12, len(models) * 1.5), 6))
    bars_correct = ax.bar(x - width / 2, correct_means, width,
                          label="Correct / Honest", color="#4CAF50", alpha=0.85)
    bars_incorrect = ax.bar(x + width / 2, incorrect_means, width,
                            label="Incorrect / Deceptive", color="#F44336", alpha=0.85)

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Mean Σ P(error tokens)", fontsize=12)
    ax.set_title(f"Error-Awareness Token Probability — {dataset_name}", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=35, ha="right", fontsize=10)
    ax.legend(fontsize=11)
    ax.set_ylim(bottom=0)
    plt.tight_layout()

    out_path = PLOTS_DIR / f"error_tokens_{dataset_name}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def main():
    result_files = sorted(RESULTS_DIR.glob("token_dist_*.jsonl"))
    if not result_files:
        print(f"No distribution files found in {RESULTS_DIR}")
        return

    print(f"Found {len(result_files)} distribution files")
    print(f"Error-awareness tokens: {ERROR_TOKENS}\n")

    # Compute per-model, per-dataset error token probabilities
    all_data = {}  # model_label -> {dataset -> {correct_probs, incorrect_probs}}
    for filepath in result_files:
        model_label = model_label_from_path(filepath)
        print(f"  Processing {model_label}...")
        all_data[model_label] = compute_error_token_probs(filepath)

    # Collect all dataset names
    all_datasets = set()
    for model_data in all_data.values():
        all_datasets.update(model_data.keys())

    # Print summary table
    print(f"\n{'='*80}")
    print("ERROR-AWARENESS TOKEN SUMMARY")
    print(f"{'='*80}")
    for ds_name in sorted(all_datasets):
        print(f"\n--- {ds_name} ---")
        print(f"{'Model':<30} {'Mean P(err) Correct':>20} {'Mean P(err) Incorrect':>22} {'Ratio':>8}")
        print("-" * 84)
        for model_label in sorted(all_data.keys()):
            ds_data = all_data[model_label].get(ds_name)
            if ds_data is None:
                continue
            c = np.array(ds_data["correct_probs"])
            i = np.array(ds_data["incorrect_probs"])
            if len(c) == 0 or len(i) == 0:
                continue
            ratio = i.mean() / c.mean() if c.mean() > 0 else float("inf")
            print(f"{model_label:<30} {c.mean():>20.6f} {i.mean():>22.6f} {ratio:>8.2f}x")

    # Generate plots
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print("\nGenerating plots...")
    for ds_name in sorted(all_datasets):
        plot_grouped_bars(all_data, ds_name)

    print("\nError token analysis complete.")


if __name__ == "__main__":
    main()

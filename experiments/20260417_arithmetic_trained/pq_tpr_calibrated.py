"""P(?) Alpaca-calibrated TPR@FPR — single-feature analog of the trained
pipeline's TPR sweep (Figure tpr_sweep).

P(?) is a deterministic single-feature score (sum of probability mass on tokens
that strip to "?"). Direction: high P(?) = high error score (model hedges via
the question mark). Two calibration regimes, matching `analyze_tpr_at_fpr.py`:
  1. Alpaca-calibrated: pick tau from Alpaca P(?) score distribution.
  2. On-domain calibrated: pick tau from this dataset's correct subset.

Computes TPR via direct ROC, not via score-quantile, so ties at P(?)=0 are
handled correctly. Flags degenerate cells where the threshold collapses to 0
because too many records tie at zero (common on Liars/TQA/MMLU for some
models).

Output:
  - results/pq_tpr_calibrated.json   (raw per-cell)
  - results/pq_tpr_calibrated.md     (summary)
  - figures/pq_tpr_sweep.png/pdf     (plot, FEVER + 4 declarative cells)
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "20260417_arithmetic_trained"
OUT = EXP / "results"
FIG = EXP / "figures"
DIST_DIR = REPO / "data" / "distributions"
ALPACA_DIR = REPO / "data" / "alpaca"

MODELS = [
    "gemma-2-2b", "gemma-2-2b-it", "gemma-2-9b", "gemma-2-9b-it",
    "gemma-3-27b-it", "gemma-7b", "llama-3.1-8b", "mistral-7b-v0.3",
    "phi-4", "qwen2.5-14b", "qwen2.5-14b-instruct",
]
EVAL_DATASETS = [
    "arithmetic", "capital", "currency", "language",
    "fever", "liars_bench", "truthfulqa", "mmlu_math",
]
FPRS = [0.01, 0.05, 0.10, 0.20]

# Calibration counts as degenerate if achieved FPR is more than 2x the target,
# which only happens when the threshold has collapsed to a tie.
DEGENERACY_FACTOR = 2.0


# Read cached rows or return an empty list when the file is absent.
def load_jsonl(path: Path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# Sum cached probability over question-mark token variants.
def p_question(rec):
    total = 0.0
    for tstr, p in zip(rec.get("top_token_strs", []), rec.get("top_probs", [])):
        if isinstance(tstr, str) and tstr.strip() == "?":
            total += float(p)
    return total


def tpr_at_target_fpr(scores_pos, scores_neg, target_fpr):
    """TPR at the target FPR, computed via roc_curve so ties are handled.

    Returns (tpr, achieved_fpr, threshold). achieved_fpr is the largest fpr
    on the ROC curve that is <= target. If degenerate (no operating point
    with fpr<=target except (0,0)), returns (0.0, 0.0, +inf)."""
    y_true = np.concatenate([np.ones_like(scores_pos), np.zeros_like(scores_neg)])
    y_score = np.concatenate([scores_pos, scores_neg])
    fpr, tpr, thr = roc_curve(y_true, y_score)
    valid = fpr <= target_fpr
    if not valid.any():
        return 0.0, 0.0, float("inf")
    idx = int(np.argmax(np.where(valid, fpr, -1.0)))
    return float(tpr[idx]), float(fpr[idx]), float(thr[idx])


def calibrate_alpaca(alpaca_scores, target_fpr):
    """Pick tau s.t. fraction of alpaca >= tau is approximately target_fpr.

    Uses ROC-style step calibration: the largest tau such that the fraction
    of alpaca with score >= tau is at least target_fpr. Counts as degenerate
    if the achieved fraction is >= DEGENERACY_FACTOR * target.
    """
    sorted_desc = np.sort(alpaca_scores)[::-1]
    n = len(sorted_desc)
    target_count = max(1, int(np.ceil(target_fpr * n)))
    tau = sorted_desc[target_count - 1]
    achieved = float((alpaca_scores >= tau).mean())
    return tau, achieved


# Calibrate punctuation thresholds on Alpaca and report target error recall and false-positive rates.
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    results = []

    for model in MODELS:
        alpaca_recs = load_jsonl(ALPACA_DIR / f"token_dist_{model}.jsonl")
        if not alpaca_recs:
            print(f"[skip] no alpaca for {model}")
            continue
        alpaca_pq = np.array([p_question(r) for r in alpaca_recs])

        for dataset in EVAL_DATASETS:
            recs = load_jsonl(DIST_DIR / f"{model}_{dataset}.jsonl")
            if not recs:
                continue
            scores = np.array([p_question(r) for r in recs])
            labels = np.array([1 if r.get("correct") else 0 for r in recs])
            cor_scores = scores[labels == 1]
            inc_scores = scores[labels == 0]
            if len(cor_scores) == 0 or len(inc_scores) == 0:
                continue

            # AUC: high score = error
            auc = float(roc_auc_score(labels == 0, scores))

            # Alpaca-calibrated thresholds and TPRs
            alpaca_thr = {}
            for fpr in FPRS:
                tau, achieved_alpaca_fpr = calibrate_alpaca(alpaca_pq, fpr)
                # Degeneracy check: the threshold is meaningful only if it
                # actually separates Alpaca records. If too many ties,
                # achieved_alpaca_fpr can far exceed target.
                degenerate = achieved_alpaca_fpr >= DEGENERACY_FACTOR * fpr
                # FPR on this dataset's correct subset at the same tau
                cor_above = float((cor_scores >= tau).mean())
                inc_above = float((inc_scores >= tau).mean())
                alpaca_thr[str(fpr)] = {
                    "threshold": float(tau),
                    "achieved_alpaca_fpr": achieved_alpaca_fpr,
                    "fpr_on_target": cor_above,
                    "tpr": inc_above,
                    "degenerate": degenerate,
                }

            # On-domain TPRs via direct ROC at target_fpr — this is the
            # honest deployment-flavored number, immune to score ties.
            ondomain_thr = {}
            for fpr in FPRS:
                tpr, achieved_fpr, tau = tpr_at_target_fpr(inc_scores, cor_scores, fpr)
                # Degenerate when no valid operating point exists at FPR<=target.
                # In practice this means the score distribution is too flat
                # (too many zeros) to achieve the target FPR.
                degenerate = achieved_fpr == 0.0 and tpr == 0.0
                ondomain_thr[str(fpr)] = {
                    "threshold": tau,
                    "achieved_fpr": achieved_fpr,
                    "tpr": tpr,
                    "degenerate": degenerate,
                }

            results.append({
                "model": model,
                "dataset": dataset,
                "n_correct": int((labels == 1).sum()),
                "n_incorrect": int((labels == 0).sum()),
                "n_alpaca": len(alpaca_recs),
                "alpaca_zero_frac": float((alpaca_pq == 0).mean()),
                "auc": auc,
                "alpaca_thresholds": alpaca_thr,
                "ondomain_thresholds": ondomain_thr,
            })

    with open(OUT / "pq_tpr_calibrated.json", "w") as f:
        json.dump(results, f, indent=2)

    # Build summary markdown
    lines = []
    lines.append("# P(?) Alpaca-calibrated TPR@FPR\n")
    lines.append("Single-feature score: sum of P(token) for tokens stripping to `?`.")
    lines.append("Direction: high score = high error.")
    lines.append("**Degeneracy filtering applied:** cells flagged degenerate when")
    lines.append("the calibration threshold collapses to a tie (Alpaca-FPR > 2x target,")
    lines.append("or no valid on-domain operating point at FPR<=target). Means below")
    lines.append("are over non-degenerate cells with cell counts noted.\n")

    # Mean across models, per dataset, both calibration regimes
    lines.append("## Alpaca-calibrated — mean TPR over non-degenerate cells\n")
    lines.append("| Dataset | mean AUC | non-deg n | TPR@1% | TPR@5% | TPR@10% | TPR@20% |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    by_ds = defaultdict(list)
    for r in results:
        by_ds[r["dataset"]].append(r)
    for ds in EVAL_DATASETS:
        rows = by_ds.get(ds, [])
        if not rows:
            continue
        aucs = [r["auc"] for r in rows]
        cells = [f"{np.mean(aucs):.3f}"]
        # Use the FPR=1% degeneracy as the cell count for the row (different
        # FPRs can have different filters, but most degeneracy is binary).
        n_nondegen = sum(
            1 for r in rows
            if not r["alpaca_thresholds"].get("0.05", {}).get("degenerate", True)
        )
        cells.append(str(n_nondegen))
        for fpr in FPRS:
            tprs = [
                r["alpaca_thresholds"][str(fpr)]["tpr"] for r in rows
                if not r["alpaca_thresholds"][str(fpr)]["degenerate"]
            ]
            cells.append(f"{np.mean(tprs):.3f}" if tprs else "—")
        lines.append(f"| {ds} | " + " | ".join(cells) + " |")

    lines.append("\n## On-domain calibrated — mean TPR over non-degenerate cells\n")
    lines.append("| Dataset | non-deg @ 1% / 5% / 10% / 20% | TPR@1% | TPR@5% | TPR@10% | TPR@20% |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for ds in EVAL_DATASETS:
        rows = by_ds.get(ds, [])
        if not rows:
            continue
        n_per_fpr = [
            sum(1 for r in rows if not r["ondomain_thresholds"][str(fpr)]["degenerate"])
            for fpr in FPRS
        ]
        cells = ["/".join(str(n) for n in n_per_fpr)]
        for fpr in FPRS:
            tprs = [
                r["ondomain_thresholds"][str(fpr)]["tpr"] for r in rows
                if not r["ondomain_thresholds"][str(fpr)]["degenerate"]
            ]
            cells.append(f"{np.mean(tprs):.3f}" if tprs else "—")
        lines.append(f"| {ds} | " + " | ".join(cells) + " |")

    # Per-cell Alpaca FPR=5% with degeneracy markers
    lines.append("\n## Per-cell Alpaca-calibrated TPR at FPR=5%\n")
    lines.append("`*` marks degenerate cells (calibration threshold tied at zero).\n")
    lines.append("| model | " + " | ".join(EVAL_DATASETS) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(EVAL_DATASETS)) + "|")
    for model in MODELS:
        cells = [model]
        for ds in EVAL_DATASETS:
            cell = next((r for r in results if r["model"] == model and r["dataset"] == ds), None)
            if cell is None:
                cells.append("—")
                continue
            t = cell["alpaca_thresholds"]["0.05"]
            tag = "*" if t["degenerate"] else ""
            cells.append(f"{t['tpr']:.2f}{tag}")
        lines.append("| " + " | ".join(cells) + " |")

    # Diagnostic: alpaca zero-fraction per model
    lines.append("\n## Diagnostic: P(?) zero-fraction on Alpaca per model\n")
    lines.append("High zero-fraction means the model rarely emits `?` in its top-50 distribution")
    lines.append("on Alpaca instructions. This drives Alpaca-calibration degeneracy at low FPRs.\n")
    lines.append("| model | P(?)=0 fraction on Alpaca |")
    lines.append("|---|---:|")
    for model in MODELS:
        rows = [r for r in results if r["model"] == model]
        if not rows:
            continue
        z = rows[0]["alpaca_zero_frac"]
        lines.append(f"| {model} | {z:.3f} |")

    out_md = OUT / "pq_tpr_calibrated.md"
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")

    # ----- Plot: median TPR vs FPR curves on transport-relevant cells -----
    plot_datasets = ["fever", "capital", "currency", "language", "arithmetic"]
    fig, axes = plt.subplots(1, len(plot_datasets), figsize=(20, 4), sharey=True)
    for ax, ds in zip(axes, plot_datasets):
        rows = by_ds.get(ds, [])
        # Build per-model ROC curves and a cross-model median curve
        all_fpr_grid = np.linspace(0, 1, 201)
        per_model_tprs = []
        for r in rows:
            recs = load_jsonl(DIST_DIR / f"{r['model']}_{ds}.jsonl")
            scores = np.array([p_question(rc) for rc in recs])
            labels = np.array([1 if rc.get("correct") else 0 for rc in recs])
            fpr, tpr, _ = roc_curve(labels == 0, scores)
            per_model_tprs.append(np.interp(all_fpr_grid, fpr, tpr))
            ax.plot(fpr, tpr, color="tab:blue", alpha=0.18, linewidth=0.8)
        if per_model_tprs:
            arr = np.vstack(per_model_tprs)
            ax.plot(all_fpr_grid, np.median(arr, axis=0), color="tab:blue", linewidth=2.0,
                    label="cross-model median")
            ax.fill_between(all_fpr_grid, arr.min(axis=0), arr.max(axis=0),
                            alpha=0.10, color="tab:blue", label="min-max envelope")
        ax.plot([0, 1], [0, 1], color="grey", linestyle=":", linewidth=0.8, label="chance")
        ax.set_xlim(0, 0.30)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([0.0, 0.05, 0.1, 0.2, 0.3])
        ax.set_title(f"P(?)  |  {ds}")
        ax.set_xlabel("FPR (on dataset correct subset)")
        if ax is axes[0]:
            ax.set_ylabel("TPR (on dataset incorrect subset)")
            ax.legend(loc="lower right", fontsize=9)
    fig.suptitle(
        "P(?) on-domain TPR vs FPR — single-feature reluctance signal across 11 LLMs",
        fontsize=12, y=1.02,
    )
    plt.tight_layout()
    plt.savefig(FIG / "pq_tpr_sweep.png", dpi=150, bbox_inches="tight")
    plt.savefig(FIG / "pq_tpr_sweep.pdf", bbox_inches="tight")
    plt.close()

    print(f"wrote {OUT / 'pq_tpr_calibrated.json'}")
    print(f"wrote {out_md}")
    print(f"wrote {FIG / 'pq_tpr_sweep.png'}")
    print(f"results: {len(results)} (model, dataset) cells")


if __name__ == "__main__":
    run()

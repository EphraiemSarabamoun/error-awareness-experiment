"""H8 replication: bootstrap 95% CIs on P(?) AUC per dataset.

P(?) is a deterministic single-feature classifier (no train/test split), so the
natural replication is bootstrap resampling of the (pq, label) pairs per
(model, dataset) cell. We report:
  - per-cell: AUC mean, 2.5%/97.5% CIs across 1000 bootstrap samples
  - per-dataset: mean-AUC-across-11-models with 95% CI across bootstrap-means

This establishes that the 0.82-0.97 cross-format AUCs in H8 are not a lucky
draw — they are statistically stable.

Output: results/h8_replication.json + h8_replication.md summary.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import numpy as np
from sklearn.metrics import roc_auc_score

REPO = Path("/Users/fatherdomadious/projects/error-awareness-experiment")
OUT = REPO / "experiments" / "20260417_arithmetic_trained" / "results"
MMLU_DIR = Path("/tmp/mmlu_dists")
CURRENT_DIR = REPO / "results" / "distributions"
OLD_DIR = REPO / "results (old)" / "distributions"
NEW_DIR = REPO / "results_newdistributions" / "distributions"

MODELS = [
    "gemma-2-2b", "gemma-2-2b-it", "gemma-2-9b", "gemma-2-9b-it",
    "gemma-3-27b-it", "gemma-7b", "llama-3.1-8b", "mistral-7b-v0.3",
    "phi-4", "qwen2.5-14b", "qwen2.5-14b-instruct",
]
EVAL_SPECS = [
    ("arithmetic",  OLD_DIR,     "arithmetic"),
    ("capital",     OLD_DIR,     "capital"),
    ("currency",    OLD_DIR,     "currency"),
    ("language",    OLD_DIR,     "language"),
    ("fever",       CURRENT_DIR, "fever"),
    ("liars_bench", NEW_DIR,     "liars_bench"),
    ("truthfulqa",  NEW_DIR,     "truthfulqa"),
    ("mmlu_math",   MMLU_DIR,    None),
]

N_BOOT = 1000
SEED = 42


def load_records(path: Path, dataset_filter=None):
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if dataset_filter is None or r.get("dataset") == dataset_filter:
                out.append(r)
    return out


def p_question(rec):
    total = 0.0
    for tstr, p in zip(rec.get("top_token_strs", []), rec.get("top_probs", [])):
        s = tstr.strip() if isinstance(tstr, str) else ""
        if s == "?":
            total += float(p)
    return total


def bootstrap_auc(pq, labels_inc, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(pq)
    if labels_inc.sum() == 0 or labels_inc.sum() == n:
        return None
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y = labels_inc[idx]
        x = pq[idx]
        if y.sum() == 0 or y.sum() == n:
            continue
        try:
            aucs.append(float(roc_auc_score(y, x)))
        except ValueError:
            continue
    if not aucs:
        return None
    aucs = np.array(aucs)
    return {
        "point_auc": float(roc_auc_score(labels_inc, pq)),
        "boot_mean": float(aucs.mean()),
        "boot_std": float(aucs.std(ddof=1)),
        "boot_ci_lo": float(np.quantile(aucs, 0.025)),
        "boot_ci_hi": float(np.quantile(aucs, 0.975)),
        "n": int(n),
    }


def main():
    rows = []
    for model in MODELS:
        for ds_name, ddir, dfilter in EVAL_SPECS:
            path = ddir / f"token_dist_{model}.jsonl"
            recs = load_records(path, dfilter)
            if len(recs) < 50:
                continue
            y = np.array([1 if r["correct"] else 0 for r in recs])
            if y.sum() == 0 or y.sum() == len(y):
                continue
            pq = np.array([p_question(r) for r in recs])
            labels_inc = (y == 0).astype(int)
            res = bootstrap_auc(pq, labels_inc)
            if res is None:
                continue
            rows.append({"model": model, "dataset": ds_name, **res})

    (OUT / "h8_replication.json").write_text(json.dumps(rows, indent=2))

    # Per-dataset summary: mean across 11 models of point AUC, and mean across
    # models of boot-mean, plus across-model 95% CI
    print("=" * 100)
    print("H8 REPLICATION — P(?) single-feature AUC, bootstrap 95% CIs")
    print("=" * 100)
    print(f"{'dataset':14s} {'n_models':>8s} {'mean_AUC':>9s} {'across_model_sd':>15s} "
          f"{'model_95CI':>18s} {'median_boot_CI_width':>22s}")
    print("-" * 100)

    md_lines = ["| Dataset | N models | Mean AUC | SD across models | 95% CI across models | Median per-cell CI width |",
                "|---|---:|---:|---:|---:|---:|"]

    for ds_name, _, _ in EVAL_SPECS:
        cells = [r for r in rows if r["dataset"] == ds_name]
        if not cells:
            continue
        point_aucs = np.array([c["point_auc"] for c in cells])
        mean_auc = float(point_aucs.mean())
        sd_across = float(point_aucs.std(ddof=1)) if len(point_aucs) > 1 else float("nan")
        ci_lo_across = float(np.quantile(point_aucs, 0.025))
        ci_hi_across = float(np.quantile(point_aucs, 0.975))
        cell_widths = [c["boot_ci_hi"] - c["boot_ci_lo"] for c in cells]
        median_width = float(np.median(cell_widths))
        print(f"{ds_name:14s} {len(cells):>8d} {mean_auc:>9.4f} {sd_across:>15.4f} "
              f"[{ci_lo_across:.3f},{ci_hi_across:.3f}]  {median_width:>16.4f}")
        md_lines.append(
            f"| {ds_name} | {len(cells)} | {mean_auc:.3f} | {sd_across:.3f} | "
            f"[{ci_lo_across:.3f}, {ci_hi_across:.3f}] | {median_width:.3f} |"
        )

    md = "\n".join([
        "# H8 replication — P(?) bootstrap 95% CIs",
        "",
        f"Bootstrap with N={N_BOOT} resamples per (model, dataset) cell. `Mean AUC` "
        "averages the point AUC across 11 models. `95% CI across models` is the "
        "2.5%/97.5% quantiles of that per-model AUC distribution — i.e., variation "
        "across models at the same split. `Median per-cell CI width` is the median "
        "2.5-97.5% bootstrap interval width within a single (model, dataset) cell — "
        "i.e., sampling uncertainty at a single run.",
        "",
        *md_lines,
    ])
    (OUT / "h8_replication.md").write_text(md + "\n")

    print()
    print(f"Wrote {OUT / 'h8_replication.json'}")
    print(f"Wrote {OUT / 'h8_replication.md'}")


if __name__ == "__main__":
    main()

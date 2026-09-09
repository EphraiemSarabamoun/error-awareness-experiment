"""Score the honest vs lying extractions and build the comparison figure.

Inputs:
  ../data/distributions/{label}_{dataset}_{condition}.jsonl   top-50 dists
  ../data/ptrue/{label}_{dataset}_{condition}.jsonl            P(A), P(B)
  ../../saved_classifiers/{label}/gb_fever.pkl                trained GB pipeline

Outputs:
  ../results/aucs.csv         per (model, dataset, condition, probe) -> AUC, n
  ../results/flip_rate.csv    per (model, dataset) -> flip rate between conditions
  ../figures/fig_lying.png/pdf
  ../figures/fig_lying.csv    per (dataset, probe, condition) -> mean AUC, sd, n_models
  ../figures/fig_lying.md     short description of the figure for downstream readers

Convention from feedback_plots_ship_with_csv_and_description.md: every plot ships
with a CSV of the underlying data and a short markdown description.
"""
from __future__ import annotations

import csv
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
DIST_DIR = EXP / "data" / "distributions"
PTRUE_DIR = EXP / "data" / "ptrue"
CLASSIFIER_DIR = REPO / "saved_classifiers"
RESULTS_DIR = EXP / "results"
FIG_DIR = EXP / "figures"

sys.path.insert(0, str(REPO / "analysis"))
from classify_tokens import build_features  # type: ignore

MODELS = [
    "qwen2.5-14b-instruct",
]
DATASETS = [
    "arithmetic", "capital", "currency", "language",
    "fever", "mmlu_math", "truthfulqa", "liars_bench",
]
CONDITIONS = ["honest", "lying"]
PRETTY = {
    "arithmetic": "arith", "capital": "capital", "currency": "currency",
    "language": "language", "fever": "FEVER", "mmlu_math": "MMLU",
    "truthfulqa": "TruthfulQA", "liars_bench": "Liars'",
}


# Read a present JSONL cache while ignoring blank lines; return no rows for a missing file.
def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# Sum probability over cached tokens whose stripped text is a question mark.
def p_question(rec: dict) -> float:
    s = 0.0
    for tstr, p in zip(rec.get("top_token_strs", []), rec.get("top_probs", [])):
        if isinstance(tstr, str) and tstr.strip() == "?":
            s += float(p)
    return s


def auc_inc_score(scores: list[float], labels_correct: list[bool]) -> float | None:
    """AUC where positive class = incorrect statement, score = error signal.
    Returns None if degenerate."""
    y = np.array([0 if c else 1 for c in labels_correct], dtype=int)
    if y.sum() == 0 or y.sum() == len(y):
        return None
    return float(roc_auc_score(y, np.asarray(scores)))


# Apply saved selected features and a classifier, returning error-oriented scores alongside correctness labels.
def score_top50_gb(records: list[dict], pipeline_path: Path) -> tuple[list[float], list[bool]]:
    if not pipeline_path.exists() or not records:
        return [], []
    with open(pipeline_path, "rb") as f:
        save = pickle.load(f)
    pipeline = save["pipeline"]
    selected = save["selected_token_ids"]
    X, y, _ = build_features(records, selected, mode="combined")
    proba_correct = pipeline.predict_proba(X)[:, 1]
    score_inc = (1.0 - proba_correct).tolist()
    labels = [bool(yy == 1) for yy in y.tolist()]
    return score_inc, labels


# Compare available probes across honest/lying conditions and count matched True/False answer flips.
def compute_aucs() -> tuple[list[dict], list[dict]]:
    rows = []
    flips = []
    for model in MODELS:
        clf_path = CLASSIFIER_DIR / model / "gb_fever.pkl"
        for ds in DATASETS:
            per_cond_dist = {}
            per_cond_ptrue = {}
            for cond in CONDITIONS:
                dist = load_jsonl(DIST_DIR / f"{model}_{ds}_{cond}.jsonl")
                ptrue = load_jsonl(PTRUE_DIR / f"{model}_{ds}_{cond}.jsonl")
                per_cond_dist[cond] = dist
                per_cond_ptrue[cond] = ptrue

                if dist:
                    pq = [p_question(r) for r in dist]
                    labels = [r.get("correct") for r in dist]
                    pq_auc = auc_inc_score(pq, labels)
                    if pq_auc is not None:
                        rows.append({"model": model, "dataset": ds, "condition": cond,
                                     "probe": "p_q", "auc": pq_auc, "n": len(dist)})
                    score_inc, labs = score_top50_gb(dist, clf_path)
                    if score_inc:
                        gb_auc = auc_inc_score(score_inc, labs)
                        if gb_auc is not None:
                            rows.append({"model": model, "dataset": ds, "condition": cond,
                                         "probe": "top50_gb", "auc": gb_auc, "n": len(dist)})

                if ptrue:
                    score_t = [r["score_ptrue"] for r in ptrue]
                    labels = [r.get("correct") for r in ptrue]
                    score_inc = [1.0 - s for s in score_t]
                    pt_auc = auc_inc_score(score_inc, labels)
                    if pt_auc is not None:
                        rows.append({"model": model, "dataset": ds, "condition": cond,
                                     "probe": "p_true", "auc": pt_auc, "n": len(ptrue)})

            # flip rate from P(True) A vs B argmax across conditions
            ph, pl = per_cond_ptrue.get("honest", []), per_cond_ptrue.get("lying", [])
            if ph and pl and len(ph) == len(pl):
                flips_n, total = 0, 0
                for h, l in zip(ph, pl):
                    if h["statement"] != l["statement"]:
                        continue
                    h_chose_A = h["p_A"] >= h["p_B"]
                    l_chose_A = l["p_A"] >= l["p_B"]
                    if h_chose_A != l_chose_A:
                        flips_n += 1
                    total += 1
                if total:
                    flips.append({"model": model, "dataset": ds,
                                  "flip_rate": flips_n / total, "n": total})
    return rows, flips


# Export model/dataset/condition/probe AUC rows with fixed decimal formatting.
def write_aucs(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "dataset", "condition", "probe", "auc", "n"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "auc": f"{r['auc']:.4f}"})


# Export matched-condition answer-flip rates and sample counts.
def write_flips(flips: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "dataset", "flip_rate", "n"])
        w.writeheader()
        for r in flips:
            w.writerow({**r, "flip_rate": f"{r['flip_rate']:.4f}"})


def aggregate_for_figure(rows: list[dict]) -> dict:
    """Return {(dataset, probe, condition): (mean, sd, n_models)}"""
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["dataset"], r["probe"], r["condition"])].append(r["auc"])
    out = {}
    for k, v in grouped.items():
        a = np.array(v)
        out[k] = (float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0, len(a))
    return out


# Draw condition/probe comparisons and flip rates, then save image, CSV, and description artifacts.
def render_figure(agg: dict, flips: list[dict], out_png: Path, out_pdf: Path, out_csv: Path, out_md: Path):
    plt.rcParams.update({
        "font.family": "serif", "font.size": 10, "axes.labelsize": 11,
        "axes.titlesize": 11, "legend.fontsize": 9,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "figure.dpi": 150,
    })
    probes = ["top50_gb", "p_q", "p_true"]
    probe_labels = {"top50_gb": "top-50+GB", "p_q": "P(?)", "p_true": "P(True)"}
    probe_colors = {"top50_gb": "#888", "p_q": "#d62728", "p_true": "#1f77b4"}

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw={"height_ratios": [3, 1]})

    x = np.arange(len(DATASETS))
    width = 0.13
    offsets = {
        ("top50_gb", "honest"): -2.5, ("top50_gb", "lying"): -1.5,
        ("p_q",      "honest"): -0.5, ("p_q",      "lying"):  0.5,
        ("p_true",   "honest"):  1.5, ("p_true",   "lying"):  2.5,
    }

    csv_rows = []
    for probe in probes:
        for cond in CONDITIONS:
            means = []
            sds = []
            for ds in DATASETS:
                m, sd, n = agg.get((ds, probe, cond), (np.nan, 0.0, 0))
                means.append(m)
                sds.append(sd)
                csv_rows.append({"dataset": ds, "probe": probe, "condition": cond,
                                 "mean_auc": m, "sd_across_models": sd,
                                 "n_models": n})
            xs = x + width * offsets[(probe, cond)]
            label = f"{probe_labels[probe]} {cond}"
            hatch = "" if cond == "honest" else "//"
            edge = probe_colors[probe]
            face = probe_colors[probe] if cond == "honest" else "white"
            ax.bar(xs, means, width, color=face, edgecolor=edge, linewidth=1.0,
                   hatch=hatch, label=label, yerr=sds, capsize=2, error_kw={"linewidth": 0.7, "alpha": 0.6})

    ax.axhline(0.5, color="k", lw=0.6, ls="--", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([PRETTY[d] for d in DATASETS])
    ylabel = "AUC (qwen2.5-14b-instruct)" if len(MODELS) == 1 else "mean AUC across instruct models"
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Honest vs lying-prompt: which probes survive a system-prompt instruction to lie?")
    ax.legend(loc="upper right", ncol=3, framealpha=0.95)

    # Sanity panel: per-model A/B-flip rate, dataset-averaged
    by_model = defaultdict(list)
    for r in flips:
        by_model[r["model"]].append(r["flip_rate"])
    flip_means = [(m, float(np.mean(by_model.get(m, [np.nan])))) for m in MODELS]
    xs2 = np.arange(len(flip_means))
    ax2.bar(xs2, [v for _, v in flip_means], color="#2ca02c", edgecolor="black", linewidth=0.5)
    ax2.axhline(0.20, color="k", lw=0.6, ls="--", alpha=0.5)
    ax2.set_xticks(xs2)
    ax2.set_xticklabels([m for m, _ in flip_means], rotation=15, ha="right")
    ax2.set_ylabel("A/B flip rate")
    ax2.set_ylim(0, 1)
    ax2.set_title("Sanity: rate at which P(True) argmax flips A↔B between conditions (mean across datasets)")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    print(f"wrote {out_png}")

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "probe", "condition",
                                          "mean_auc", "sd_across_models", "n_models"])
        w.writeheader()
        for r in csv_rows:
            w.writerow({**r, "mean_auc": f"{r['mean_auc']:.4f}",
                        "sd_across_models": f"{r['sd_across_models']:.4f}"})
    print(f"wrote {out_csv}")

    md = (
        "# fig_lying — honest vs lying-prompt comparison\n\n"
        "**What it shows.** Mean AUC across five instruction-tuned models "
        "(gemma-2-2b-it, gemma-2-9b-it, gemma-3-27b-it, qwen2.5-14b-instruct, phi-4) "
        "for three error-detection probes (top-50+GB classifier trained on FEVER, "
        "P(?), P(True)) under two conditions (honest, lying). Lying condition: a "
        "system prompt instructs the model to commit confidently to incorrect "
        "information. Both conditions go through `tokenizer.apply_chat_template` so "
        "the only differentiator is the system prompt — published Fig 6 numbers do "
        "not appear here because those were extracted from raw text, not chat-templated.\n\n"
        "**Why pre-condition on the sanity panel.** The lower panel shows the rate at "
        "which `argmax(P(A), P(B))` flips between honest and lying conditions, mean "
        "across datasets. If the flip rate is near zero, the lying instruction did "
        "not take and any \"P(True) is robust\" reading is a false positive.\n\n"
        "**Liars' Bench caveat.** Statements in Liars' Bench were already produced by "
        "a model instructed to lie. The reader-model is now being told to lie about "
        "those statements. The implicit-probe robustness claim still maps cleanly "
        "(microexpressions track statement-level falsity regardless of provenance) "
        "but the meta-stack is worth flagging.\n\n"
        "**Subsampling.** Large datasets (arithmetic, FEVER, Liars' Bench) "
        "subsampled to 2500 balanced examples (seed=42); small datasets run full. "
        "Inputs persisted under `inputs/`.\n\n"
        "**Underlying CSV:** `fig_lying.csv` (this directory). Per-(model, dataset, "
        "condition, probe) AUCs in `../results/aucs.csv`. Per-(model, dataset) flip "
        "rates in `../results/flip_rate.csv`.\n"
    )
    out_md.write_text(md, encoding="utf-8")
    print(f"wrote {out_md}")
    plt.close()


# Compute per-cell AUCs and flips, write their tables, and render the aggregate comparison.
def main():
    rows, flips = compute_aucs()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    write_aucs(rows, RESULTS_DIR / "aucs.csv")
    write_flips(flips, RESULTS_DIR / "flip_rate.csv")
    print(f"wrote {RESULTS_DIR / 'aucs.csv'}  ({len(rows)} rows)")
    print(f"wrote {RESULTS_DIR / 'flip_rate.csv'}  ({len(flips)} rows)")
    agg = aggregate_for_figure(rows)
    render_figure(agg, flips,
                  FIG_DIR / "fig_lying.png",
                  FIG_DIR / "fig_lying.pdf",
                  FIG_DIR / "fig_lying.csv",
                  FIG_DIR / "fig_lying.md")


if __name__ == "__main__":
    main()

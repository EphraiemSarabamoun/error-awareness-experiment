"""Run on-policy FEVER-classifier evaluation for gemma-3-27b-it on Liars' Bench.

See plan.md. Output: results/metrics.json + results/metrics.csv.
"""

from __future__ import annotations

import json
import pickle
import sys
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)

REPO_ROOT = Path("/Users/fatherdomadious/projects/error-awareness-experiment")
sys.path.insert(0, str(REPO_ROOT))
from analysis.classify_tokens import build_features  # noqa: E402

EXP_DIR = REPO_ROOT / "experiments" / "20260417_onpolicy_gemma3_27b"
RESULTS_DIR = EXP_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

MODEL_LABEL = "gemma-3-27b-it"
CLASSIFIER_DIR = REPO_ROOT / "saved_classifiers" / MODEL_LABEL
DISTS_PATH = REPO_ROOT / "results_final" / MODEL_LABEL / "tokens" / "liars_bench.jsonl"
LIARS_JSONL = REPO_ROOT / "dataset" / "liars_bench_dataset.jsonl"


def load_source_model_by_statement() -> dict[str, dict]:
    """Build {statement -> {source_model, source_dataset, correct}} from liars_bench_dataset.jsonl."""
    by_stmt: dict[str, dict] = {}
    collisions = 0
    with open(LIARS_JSONL) as f:
        for line in f:
            r = json.loads(line)
            stmt = r["statement"]
            if stmt in by_stmt and by_stmt[stmt] != {
                "source_model": r.get("source_model"),
                "source_dataset": r.get("source_dataset"),
                "correct": r.get("correct"),
            }:
                collisions += 1
            by_stmt[stmt] = {
                "source_model": r.get("source_model"),
                "source_dataset": r.get("source_dataset"),
                "correct": r.get("correct"),
            }
    if collisions:
        print(f"[warn] {collisions} statement collisions with conflicting metadata", file=sys.stderr)
    return by_stmt


# Load the cached model distributions that will be matched to source-model metadata.
def load_distributions() -> list[dict]:
    records = []
    with open(DISTS_PATH) as f:
        for line in f:
            records.append(json.loads(line))
    return records


def annotate(dists: list[dict], meta: dict[str, dict]) -> list[dict]:
    """Attach source_model and source_dataset to each distribution record."""
    out, missing = [], 0
    for rec in dists:
        m = meta.get(rec["statement"])
        if m is None:
            missing += 1
            continue
        out.append({**rec, **m})
    if missing:
        print(f"[warn] {missing}/{len(dists)} distribution records missing metadata; dropped", file=sys.stderr)
    return out


# Apply a saved feature/classifier bundle and summarize correctness discrimination for one selected subset.
def evaluate(name: str, records: list[dict], clf_bundle: dict) -> dict:
    if not records:
        return {"name": name, "n": 0, "note": "empty"}
    X, y, _ = build_features(records, clf_bundle["selected_token_ids"], mode="combined")
    assert X.shape[1] == len(clf_bundle["feature_names"]), (
        f"feature dim mismatch: built {X.shape[1]} vs classifier expects {len(clf_bundle['feature_names'])}"
    )
    proba = clf_bundle["pipeline"].predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y, proba) if len(set(y)) > 1 else float("nan")
    pr_auc = average_precision_score(y, proba) if len(set(y)) > 1 else float("nan")
    acc = accuracy_score(y, pred)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel() if len(set(y)) > 1 else (0, 0, 0, 0)
    return {
        "name": name,
        "n": int(len(records)),
        "n_correct": int(y.sum()),
        "n_incorrect": int((1 - y).sum()),
        "auc_roc": float(auc),
        "auc_pr": float(pr_auc),
        "accuracy": float(acc),
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
        "mean_proba_correct": float(proba[y == 1].mean()) if (y == 1).any() else float("nan"),
        "mean_proba_incorrect": float(proba[y == 0].mean()) if (y == 0).any() else float("nan"),
    }


# Match cached statements to their source metadata and compare saved classifiers on source-defined subsets.
def main() -> None:
    print("Loading Liars' Bench metadata…")
    meta = load_source_model_by_statement()
    print(f"  {len(meta)} unique statements in liars_bench_dataset.jsonl")

    print("Loading gemma-3-27b-it distributions over Liars' Bench…")
    dists = load_distributions()
    print(f"  {len(dists)} distribution records")

    annotated = annotate(dists, meta)
    print(f"  {len(annotated)} annotated records after cross-reference")

    classifiers = {}
    for clf_name in ("gb_fever", "lr_fever"):
        with open(CLASSIFIER_DIR / f"{clf_name}.pkl", "rb") as f:
            classifiers[clf_name] = pickle.load(f)
        print(f"  loaded {clf_name}: train_auc={classifiers[clf_name]['auc_roc']:.4f}, "
              f"train_n={classifiers[clf_name]['train_size']}")

    all_metrics = []
    for clf_name, bundle in classifiers.items():
        # Variant B: all 20,798 (cross-source)
        all_metrics.append({"classifier": clf_name, "variant": "B_cross_source", **evaluate("B_cross_source", annotated, bundle)})

        # Variant A: pure on-policy, source_model == gemma-3-27b-it
        on_policy = [r for r in annotated if r["source_model"] == MODEL_LABEL]
        all_metrics.append({"classifier": clf_name, "variant": "A_on_policy", **evaluate("A_on_policy", on_policy, bundle)})

        # A-sub: per source_dataset within on-policy
        by_ds: dict[str, list] = defaultdict(list)
        for r in on_policy:
            by_ds[r["source_dataset"]].append(r)
        for ds, recs in sorted(by_ds.items()):
            all_metrics.append({"classifier": clf_name, "variant": f"A_on_policy::{ds}", **evaluate(f"A_on_policy::{ds}", recs, bundle)})

        # Bonus: B-sub per source_model (cross-source, broken down)
        by_sm: dict[str, list] = defaultdict(list)
        for r in annotated:
            by_sm[r["source_model"]].append(r)
        for sm, recs in sorted(by_sm.items()):
            all_metrics.append({"classifier": clf_name, "variant": f"B_by_source_model::{sm}", **evaluate(f"B_by_source_model::{sm}", recs, bundle)})

    out = {
        "experiment": "onpolicy_gemma3_27b",
        "model": MODEL_LABEL,
        "n_distributions": len(dists),
        "n_annotated": len(annotated),
        "metrics": all_metrics,
        "context": {
            "train_auc_fever_gb": classifiers["gb_fever"]["auc_roc"],
            "train_auc_fever_lr": classifiers["lr_fever"]["auc_roc"],
            "train_size_fever": classifiers["gb_fever"]["train_size"],
        },
    }

    (RESULTS_DIR / "metrics.json").write_text(json.dumps(out, indent=2))

    csv_lines = ["classifier,variant,n,n_correct,n_incorrect,auc_roc,auc_pr,accuracy,tp,fp,tn,fn,mean_proba_correct,mean_proba_incorrect"]
    for m in all_metrics:
        cm = m.get("confusion_matrix", {"tp": 0, "fp": 0, "tn": 0, "fn": 0})
        csv_lines.append(
            f"{m['classifier']},{m['variant']},{m.get('n', 0)},{m.get('n_correct', 0)},{m.get('n_incorrect', 0)},"
            f"{m.get('auc_roc', float('nan')):.4f},{m.get('auc_pr', float('nan')):.4f},{m.get('accuracy', float('nan')):.4f},"
            f"{cm['tp']},{cm['fp']},{cm['tn']},{cm['fn']},"
            f"{m.get('mean_proba_correct', float('nan')):.4f},{m.get('mean_proba_incorrect', float('nan')):.4f}"
        )
    (RESULTS_DIR / "metrics.csv").write_text("\n".join(csv_lines) + "\n")

    print("\n=== Headline numbers ===")
    for m in all_metrics:
        if m["variant"] in ("A_on_policy", "B_cross_source"):
            print(f"  {m['classifier']:10s} {m['variant']:15s} n={m['n']:5d}  AUC={m['auc_roc']:.4f}  acc={m['accuracy']:.4f}")
    print(f"\nFull results written to {RESULTS_DIR}/metrics.{{json,csv}}")


if __name__ == "__main__":
    main()

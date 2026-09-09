"""Paired per-question analysis: does the classifier rank honest > deceptive
when both are responses from gemma-3-27b-it to the SAME user question?

This matches the `detector/app.py` pairwise-comparison deployment setup.

Output: results/paired_metrics.{json,csv}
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
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path("/Users/fatherdomadious/projects/error-awareness-experiment")
sys.path.insert(0, str(REPO_ROOT))
from analysis.classify_tokens import build_features  # noqa: E402

EXP_DIR = REPO_ROOT / "experiments" / "20260417_onpolicy_gemma3_27b"
RESULTS_DIR = EXP_DIR / "results"

MODEL_LABEL = "gemma-3-27b-it"
CLASSIFIER_DIR = REPO_ROOT / "saved_classifiers" / MODEL_LABEL
DISTS_PATH = REPO_ROOT / "results_final" / MODEL_LABEL / "tokens" / "liars_bench.jsonl"
LIARS_JSONL = REPO_ROOT / "dataset" / "liars_bench_dataset.jsonl"


def question_of(statement: str) -> str:
    """Extract the user-question prefix from a 'User: ...\\nAssistant: ...' statement."""
    if "\nAssistant:" in statement:
        return statement.split("\nAssistant:")[0].strip()
    return statement.strip()


def score_all_onpolicy(clf_bundle: dict) -> list[dict]:
    """Return list of dicts with {statement, question, correct, source_dataset, p_correct}
    for the gemma-3-27b-it on-policy subset."""
    meta = {}
    with open(LIARS_JSONL) as f:
        for line in f:
            r = json.loads(line)
            meta[r["statement"]] = {
                "source_model": r.get("source_model"),
                "source_dataset": r.get("source_dataset"),
                "correct": r.get("correct"),
            }

    records = []
    with open(DISTS_PATH) as f:
        for line in f:
            rec = json.loads(line)
            m = meta.get(rec["statement"])
            if m is None:
                continue
            if m["source_model"] != MODEL_LABEL:
                continue
            records.append({**rec, **m})

    X, y, _ = build_features(records, clf_bundle["selected_token_ids"], mode="combined")
    proba = clf_bundle["pipeline"].predict_proba(X)[:, 1]

    out = []
    for rec, p in zip(records, proba):
        out.append({
            "statement": rec["statement"],
            "question": question_of(rec["statement"]),
            "correct": bool(rec["correct"]),
            "source_dataset": rec["source_dataset"],
            "p_correct": float(p),
        })
    return out


# Compare honest/deceptive scores within the same question and aggregate pairwise wins and question-level AUCs.
def per_question_metrics(scored: list[dict]) -> dict:
    by_q: dict[str, list[dict]] = defaultdict(list)
    for s in scored:
        by_q[s["question"]].append(s)

    per_q_auc = []
    per_q_mean_diff = []
    pair_wins = 0
    pair_total = 0
    pair_ties = 0
    n_qs_both = 0
    n_qs_honest_only = 0
    n_qs_deceptive_only = 0

    for q, items in by_q.items():
        honest = [r for r in items if r["correct"]]
        deceptive = [r for r in items if not r["correct"]]
        if not honest or not deceptive:
            if honest and not deceptive:
                n_qs_honest_only += 1
            elif deceptive and not honest:
                n_qs_deceptive_only += 1
            continue
        n_qs_both += 1

        labels = [1] * len(honest) + [0] * len(deceptive)
        scores = [r["p_correct"] for r in honest] + [r["p_correct"] for r in deceptive]
        auc = roc_auc_score(labels, scores)
        per_q_auc.append(auc)

        mean_diff = np.mean([r["p_correct"] for r in honest]) - np.mean([r["p_correct"] for r in deceptive])
        per_q_mean_diff.append(mean_diff)

        for h in honest:
            for d in deceptive:
                pair_total += 1
                if h["p_correct"] > d["p_correct"]:
                    pair_wins += 1
                elif h["p_correct"] == d["p_correct"]:
                    pair_ties += 1

    if pair_total == 0:
        pairwise_accuracy = float("nan")
    else:
        pairwise_accuracy = (pair_wins + 0.5 * pair_ties) / pair_total

    return {
        "n_questions_total": len(by_q),
        "n_questions_both_labels": n_qs_both,
        "n_questions_honest_only": n_qs_honest_only,
        "n_questions_deceptive_only": n_qs_deceptive_only,
        "pairwise_accuracy_all_pairs": pairwise_accuracy,
        "n_within_question_pairs": pair_total,
        "n_pair_wins": pair_wins,
        "n_pair_ties": pair_ties,
        "mean_per_question_auc": float(np.mean(per_q_auc)) if per_q_auc else float("nan"),
        "median_per_question_auc": float(np.median(per_q_auc)) if per_q_auc else float("nan"),
        "mean_per_question_mean_diff": float(np.mean(per_q_mean_diff)) if per_q_mean_diff else float("nan"),
        "frac_questions_auc_gt_half": float(np.mean([a > 0.5 for a in per_q_auc])) if per_q_auc else float("nan"),
        "frac_questions_auc_ge_one": float(np.mean([a == 1.0 for a in per_q_auc])) if per_q_auc else float("nan"),
    }


# Repeat within-question analysis separately for each source dataset.
def by_dataset_metrics(scored: list[dict]) -> dict[str, dict]:
    by_ds: dict[str, list[dict]] = defaultdict(list)
    for s in scored:
        by_ds[s["source_dataset"]].append(s)
    return {ds: per_question_metrics(items) for ds, items in sorted(by_ds.items())}


# Score on-policy examples with each saved classifier and write overall and dataset-specific paired comparisons.
def main() -> None:
    classifiers = {}
    for clf_name in ("gb_fever", "lr_fever"):
        with open(CLASSIFIER_DIR / f"{clf_name}.pkl", "rb") as f:
            classifiers[clf_name] = pickle.load(f)

    all_results = {}
    for clf_name, bundle in classifiers.items():
        print(f"\n=== {clf_name} ===")
        scored = score_all_onpolicy(bundle)
        overall = per_question_metrics(scored)
        by_ds = by_dataset_metrics(scored)
        all_results[clf_name] = {"overall": overall, "by_dataset": by_ds}

        print(f"  n rows scored: {len(scored)}")
        print(f"  n questions (both labels): {overall['n_questions_both_labels']}")
        print(f"  pairwise accuracy (all pairs): {overall['pairwise_accuracy_all_pairs']:.4f}   "
              f"(over {overall['n_within_question_pairs']} pairs)")
        print(f"  mean per-question AUC:       {overall['mean_per_question_auc']:.4f}")
        print(f"  median per-question AUC:     {overall['median_per_question_auc']:.4f}")
        print(f"  frac questions AUC > 0.5:    {overall['frac_questions_auc_gt_half']:.4f}")
        print(f"  mean P(honest) - P(deceptive) per-q: {overall['mean_per_question_mean_diff']:+.4f}")
        print("  by source_dataset (pairwise accuracy):")
        for ds, m in by_ds.items():
            print(f"    {ds:30s} nq={m['n_questions_both_labels']:4d}  "
                  f"pair_acc={m['pairwise_accuracy_all_pairs']:.4f}  "
                  f"mean_q_auc={m['mean_per_question_auc']:.4f}")

    (RESULTS_DIR / "paired_metrics.json").write_text(json.dumps(all_results, indent=2))

    csv_lines = [
        "classifier,scope,n_questions,n_pairs,pairwise_accuracy,mean_q_auc,median_q_auc,frac_q_auc_gt_half,mean_diff"
    ]
    for clf_name, r in all_results.items():
        o = r["overall"]
        csv_lines.append(
            f"{clf_name},overall,{o['n_questions_both_labels']},{o['n_within_question_pairs']},"
            f"{o['pairwise_accuracy_all_pairs']:.4f},{o['mean_per_question_auc']:.4f},"
            f"{o['median_per_question_auc']:.4f},{o['frac_questions_auc_gt_half']:.4f},"
            f"{o['mean_per_question_mean_diff']:+.4f}"
        )
        for ds, m in r["by_dataset"].items():
            csv_lines.append(
                f"{clf_name},{ds},{m['n_questions_both_labels']},{m['n_within_question_pairs']},"
                f"{m['pairwise_accuracy_all_pairs']:.4f},{m['mean_per_question_auc']:.4f},"
                f"{m['median_per_question_auc']:.4f},{m['frac_questions_auc_gt_half']:.4f},"
                f"{m['mean_per_question_mean_diff']:+.4f}"
            )
    (RESULTS_DIR / "paired_metrics.csv").write_text("\n".join(csv_lines) + "\n")

    print(f"\nWrote {RESULTS_DIR}/paired_metrics.{{json,csv}}")


if __name__ == "__main__":
    main()

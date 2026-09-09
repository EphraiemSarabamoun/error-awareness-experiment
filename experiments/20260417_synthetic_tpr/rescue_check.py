"""Check whether a looser FPR budget rescues Alpaca-calibrated TPR on synthetic datasets.

For the top 3 model-dataset cells by in-distribution AUC, scan FPR from 0.001 to
0.20 and report the corresponding Alpaca-calibrated TPR. Also dump the Alpaca
error-score distribution vs the synthetic correct/incorrect distributions so
we can eyeball the mismatch.
"""

from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path("/Users/fatherdomadious/projects/error-awareness-experiment")
sys.path.insert(0, str(REPO_ROOT))
from analysis.classify_tokens import build_features  # noqa: E402

OUT = REPO_ROOT / "experiments" / "20260417_synthetic_tpr" / "results"
SYNTH_DIR = REPO_ROOT / "results (old)" / "distributions"
ALPACA_DIR = REPO_ROOT / "results" / "distributions"
SAVED = REPO_ROOT / "saved_classifiers"

CELLS = [
    ("gemma-2-9b-it", "gb", "capital"),
    ("gemma-7b",      "gb", "capital"),
    ("gemma-3-27b-it","gb", "currency"),
    ("gemma-3-27b-it","gb", "language"),
    ("gemma-3-27b-it","gb", "arithmetic"),
    ("gemma-2-9b",    "lr", "language"),
    ("gemma-2-2b-it", "gb", "fever"),  # include a FEVER cell for calibration comparison
]


# Read JSONL records whose dataset label matches the requested calibration/evaluation set.
def load_records(path: Path, dataset: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("dataset") == dataset:
                out.append(r)
    return out


def main() -> None:
    # Use model-path disambiguation: fever distributions live in results/distributions; synth live in results (old)
    fprs = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
    rows = []
    print(f"{'cell':55s} | " + " ".join(f'FPR={f:.3f}' for f in fprs) + " | AUC(synth) | alpaca[p50/p90/p99/p99.9]")
    print("-" * 175)
    for model, clf, ds in CELLS:
        # Load distributions
        alpaca_path = ALPACA_DIR / f"token_dist_{model}.jsonl"
        alpaca = load_records(alpaca_path, "alpaca")
        if ds == "fever":
            synth_path = ALPACA_DIR / f"token_dist_{model}.jsonl"
        else:
            synth_path = SYNTH_DIR / f"token_dist_{model}.jsonl"
        synth = load_records(synth_path, ds)
        if not synth or not alpaca:
            print(f"{model}/{clf}/{ds}: missing records")
            continue
        # Load classifier
        with open(SAVED / model / f"{clf}_fever.pkl", "rb") as f:
            saved = pickle.load(f)
        selected = saved["selected_token_ids"]
        pipe = saved["pipeline"]

        X_s, y_s, _ = build_features(synth, selected, mode="combined")
        X_a, _, _   = build_features(alpaca, selected, mode="combined")
        err_s = 1.0 - pipe.predict_proba(X_s)[:, 1]
        err_a = 1.0 - pipe.predict_proba(X_a)[:, 1]

        y_correct = (y_s == 1)
        y_incorrect = (y_s == 0)
        err_c, err_i = err_s[y_correct], err_s[y_incorrect]

        auc = float("nan")
        if err_c.size and err_i.size:
            labels = np.concatenate([np.zeros_like(err_c), np.ones_like(err_i)])
            scores = np.concatenate([err_c, err_i])
            auc = roc_auc_score(labels, scores)

        tprs = []
        for fpr in fprs:
            thr = np.quantile(err_a, 1.0 - fpr, method="higher")
            tpr = float((err_i >= thr).mean()) if err_i.size else float("nan")
            tprs.append(tpr)

        p50, p90, p99, p999 = np.quantile(err_a, [0.5, 0.9, 0.99, 0.999]).tolist()
        s_min, s_p50, s_p99, s_max = np.quantile(err_s, [0.0, 0.5, 0.99, 1.0]).tolist()

        name = f"{model}/{clf}/{ds}"
        tpr_s = " ".join(f"{t:.3f}" for t in tprs)
        print(f"{name:55s} | {tpr_s} | {auc:.3f}      | alp[{p50:.3f}/{p90:.3f}/{p99:.3f}/{p999:.3f}] synth[{s_min:.3f}/{s_p50:.3f}/{s_p99:.3f}/{s_max:.3f}]")

        rows.append({
            "model": model, "clf": clf, "dataset": ds, "auc": auc,
            **{f"tpr_fpr_{f}": t for f, t in zip(fprs, tprs)},
            "alpaca_p50": p50, "alpaca_p90": p90, "alpaca_p99": p99, "alpaca_p999": p999,
            "synth_min": s_min, "synth_p50": s_p50, "synth_p99": s_p99, "synth_max": s_max,
        })

    (OUT / "rescue_check.json").write_text(json.dumps(rows, indent=2))
    print(f"\nWrote {OUT / 'rescue_check.json'}")


if __name__ == "__main__":
    main()

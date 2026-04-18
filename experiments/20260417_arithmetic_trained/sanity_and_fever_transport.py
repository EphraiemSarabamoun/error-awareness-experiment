"""Two free-compute follow-ups addressing the MMLU 2-way matrix discussion:

1. Sanity checks on MMLU-trained -> MMLU held-out AUC < 0.5:
   - n_features sweep (10, 25, 50, 100)
   - L1 logistic baseline
   - Length-vs-correctness correlation + length-stratified AUC

2. FEVER-trained classifiers (saved pickles) applied to every other
   dataset: MMLU, TruthfulQA, Liars' Bench, arithmetic, capital,
   currency, language. Alpaca-calibrated across FPR grid.

All local CPU. Output: results/sanity_and_fever.{json,csv}
"""
from __future__ import annotations

import json, pickle, sys, warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path("/Users/fatherdomadious/projects/error-awareness-experiment")
sys.path.insert(0, str(REPO))
from analysis.classify_tokens import build_features, compute_token_cohens_d, select_top_tokens  # noqa

OUT = REPO / "experiments" / "20260417_arithmetic_trained" / "results"
MMLU_DIR = Path("/tmp/mmlu_dists")
ALPACA_DIR = REPO / "results" / "distributions"
SYNTH_DIR = REPO / "results (old)" / "distributions"
NEW_DIR   = REPO / "results_newdistributions" / "distributions"
SAVED = REPO / "saved_classifiers"

MODELS = [
    "gemma-2-2b", "gemma-2-2b-it", "gemma-2-9b", "gemma-2-9b-it",
    "gemma-3-27b-it", "gemma-7b", "llama-3.1-8b", "mistral-7b-v0.3",
    "phi-4", "qwen2.5-14b", "qwen2.5-14b-instruct",
]
FPR_GRID = [0.01, 0.05, 0.10, 0.20]
SEED = 42


def load(path, dataset=None):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if dataset is None or r.get("dataset") == dataset:
                out.append(r)
    return out

def thr(s, f): return float(np.quantile(s, 1.0 - f, method="higher"))


# ========================================================================
# SANITY CHECKS
# ========================================================================
def sanity_checks() -> list[dict]:
    print("\n" + "#" * 80)
    print("# SANITY CHECKS ON MMLU -> MMLU AUC")
    print("#" * 80)
    rows = []
    N_FEATURES_GRID = [10, 25, 50, 100]
    for model in MODELS:
        mmlu_path = MMLU_DIR / f"token_dist_{model}.jsonl"
        if not mmlu_path.exists():
            continue
        mmlu = load(mmlu_path)
        y_all = np.array([1 if r["correct"] else 0 for r in mmlu])
        split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
        tr_idx, te_idx = next(split.split(np.arange(len(mmlu)), y_all))
        train = [mmlu[i] for i in tr_idx]
        test = [mmlu[i] for i in te_idx]
        y_train = np.array([1 if r["correct"] else 0 for r in train])
        y_test = np.array([1 if r["correct"] else 0 for r in test])

        print(f"\n=== {model} ===")

        # n_features sweep (GB + L2 LR + L1 LR)
        metrics = compute_token_cohens_d(train)
        for n_feat in N_FEATURES_GRID:
            selected = select_top_tokens(metrics, n_feat)
            X_tr, _, _ = build_features(train, selected, mode="combined")
            X_te, _, _ = build_features(test, selected, mode="combined")
            for clf_name in ("gb", "lr_l2", "lr_l1"):
                if clf_name == "gb":
                    pipe = Pipeline([("sc", StandardScaler()),
                                     ("clf", GradientBoostingClassifier(
                                         n_estimators=200, max_depth=4, learning_rate=0.1,
                                         subsample=0.8, random_state=SEED))])
                elif clf_name == "lr_l2":
                    pipe = Pipeline([("sc", StandardScaler()),
                                     ("clf", LogisticRegression(max_iter=1000, C=1.0, penalty="l2"))])
                else:
                    pipe = Pipeline([("sc", StandardScaler()),
                                     ("clf", LogisticRegression(max_iter=1000, C=1.0,
                                                                penalty="l1", solver="liblinear"))])
                pipe.fit(X_tr, y_train)
                p = pipe.predict_proba(X_te)[:, 1]
                err = 1.0 - p
                m_c = (y_test == 1); m_i = (y_test == 0)
                auc = float(roc_auc_score(y_test, err))
                rows.append({"test": "n_features_sweep", "model": model, "classifier": clf_name,
                             "n_features": n_feat, "auc": auc,
                             "n_train": int(len(train)), "n_test": int(len(test))})
            print(f"  n_feat={n_feat:3d}  GB AUC={auc:.3f}")  # last printed is l1; keep 1 line per n_feat

        # Length artifact: corr(len(statement), correct) on train; AUC within length quartile on test
        lens = np.array([len(r["statement"]) for r in mmlu])
        corrs = np.array([1 if r["correct"] else 0 for r in mmlu])
        # Point-biserial correlation between length and correct
        if lens.std() > 0:
            pb = float(np.corrcoef(lens, corrs)[0, 1])
        else:
            pb = float("nan")
        print(f"  length-vs-correct corr: {pb:+.3f}")

        # Re-use the 50-feature GB and evaluate within test-length quartiles
        selected = select_top_tokens(metrics, 50)
        X_tr, _, _ = build_features(train, selected, mode="combined")
        X_te, _, _ = build_features(test, selected, mode="combined")
        pipe = Pipeline([("sc", StandardScaler()),
                         ("clf", GradientBoostingClassifier(
                             n_estimators=200, max_depth=4, learning_rate=0.1,
                             subsample=0.8, random_state=SEED))])
        pipe.fit(X_tr, y_train)
        p_test = pipe.predict_proba(X_te)[:, 1]
        err_test = 1.0 - p_test
        test_lens = np.array([len(r["statement"]) for r in test])
        quartiles = np.quantile(test_lens, [0.25, 0.5, 0.75])
        for qi, (lo, hi) in enumerate([(0, quartiles[0]), (quartiles[0], quartiles[1]),
                                        (quartiles[1], quartiles[2]), (quartiles[2], np.inf)]):
            mask = (test_lens >= lo) & (test_lens < hi) if hi != np.inf else (test_lens >= lo)
            if mask.sum() < 20:
                continue
            y_q = y_test[mask]
            e_q = err_test[mask]
            if y_q.sum() == 0 or y_q.sum() == len(y_q):
                continue
            auc_q = float(roc_auc_score(y_q, e_q))
            rows.append({"test": "length_stratified", "model": model, "classifier": "gb",
                         "quartile": qi, "n": int(mask.sum()), "auc": auc_q,
                         "len_range": [float(lo), float(hi if hi != np.inf else test_lens.max() + 1)]})
            print(f"  length Q{qi+1}  n={mask.sum():3d}  AUC={auc_q:.3f}")

        rows.append({"test": "length_correlation", "model": model,
                     "pointbiserial_corr": pb})

    return rows


# ========================================================================
# FEVER-TRAINED → EVERYTHING TRANSPORT
# ========================================================================
def fever_transport() -> list[dict]:
    print("\n" + "#" * 80)
    print("# FEVER-TRAINED (saved pickle) -> all other datasets")
    print("#" * 80)
    rows = []
    EVAL_MAP = {
        "mmlu_math":     (MMLU_DIR,   None),
        "truthfulqa":    (NEW_DIR,    "truthfulqa"),
        "liars_bench":   (NEW_DIR,    "liars_bench"),
        "arithmetic":    (SYNTH_DIR,  "arithmetic"),
        "capital":       (SYNTH_DIR,  "capital"),
        "currency":      (SYNTH_DIR,  "currency"),
        "language":      (SYNTH_DIR,  "language"),
    }
    for model in MODELS:
        alpaca = load(ALPACA_DIR / f"token_dist_{model}.jsonl", "alpaca")
        clf_dir = SAVED / model
        for clf_name in ("gb", "lr"):
            pkl = clf_dir / f"{clf_name}_fever.pkl"
            if not pkl.exists():
                continue
            with open(pkl, "rb") as f:
                saved = pickle.load(f)
            selected = saved["selected_token_ids"]
            pipeline = saved["pipeline"]
            X_alpaca, _, _ = build_features(alpaca, selected, mode="combined")
            err_alpaca = 1.0 - pipeline.predict_proba(X_alpaca)[:, 1]
            for ds_name, (ddir, ds_filter) in EVAL_MAP.items():
                ep = ddir / f"token_dist_{model}.jsonl"
                if not ep.exists():
                    continue
                recs = load(ep, ds_filter)
                if not recs:
                    continue
                X, y, _ = build_features(recs, selected, mode="combined")
                err = 1.0 - pipeline.predict_proba(X)[:, 1]
                m_c = (y == 1); m_i = (y == 0)
                if not (m_c.any() and m_i.any()):
                    continue
                auc = float(roc_auc_score(y, err))
                cell = {"model": model, "classifier": clf_name, "dataset": ds_name,
                        "n": int(y.size), "n_correct": int(m_c.sum()), "n_incorrect": int(m_i.sum()),
                        "auc": auc, "alpaca_thresholds": {}}
                for f in FPR_GRID:
                    t = thr(err_alpaca, f)
                    cell["alpaca_thresholds"][f] = {
                        "threshold": t,
                        "tpr": float((err[m_i] >= t).mean()) if m_i.any() else float("nan"),
                    }
                rows.append(cell)
                print(f"  {model:25s} {clf_name.upper():3s} {ds_name:12s}  AUC={auc:.3f}  "
                      + "  ".join(f"F{f}->T{cell['alpaca_thresholds'][f]['tpr']:.3f}" for f in FPR_GRID))
    return rows


sanity_rows = sanity_checks()
fever_rows = fever_transport()

(OUT / "sanity_checks.json").write_text(json.dumps(sanity_rows, indent=2, default=str))
(OUT / "fever_transport.json").write_text(json.dumps(fever_rows, indent=2, default=str))

# Headline for fever transport
print("\n" + "=" * 100)
print("HEADLINE — FEVER-trained classifier transport to 7 eval datasets (mean AUC across 11 models)")
print("=" * 100)
by_key = defaultdict(list)
for r in fever_rows:
    by_key[(r["classifier"], r["dataset"])].append(r)
for (clf, ds), rs in sorted(by_key.items()):
    aucs = [r["auc"] for r in rs]
    tprs_5 = [r["alpaca_thresholds"][0.05]["tpr"] for r in rs]
    tprs_10 = [r["alpaca_thresholds"][0.10]["tpr"] for r in rs]
    best = max(rs, key=lambda r: r["alpaca_thresholds"][0.05]["tpr"])
    print(f"  {clf.upper():3s} / {ds:12s}  AUC mean={np.mean(aucs):.3f}  "
          f"TPR@5% mean={np.mean(tprs_5):.3f} max={max(tprs_5):.3f} ({best['model']})  "
          f"TPR@10% mean={np.mean(tprs_10):.3f} max={max(tprs_10):.3f}")

# Headline for sanity checks
print("\n" + "=" * 100)
print("HEADLINE — MMLU-trained in-domain AUC across n_features + L1 + length")
print("=" * 100)
by_nfeat = defaultdict(list)
for r in sanity_rows:
    if r.get("test") == "n_features_sweep":
        by_nfeat[(r["classifier"], r["n_features"])].append(r["auc"])
for (clf, n), aucs in sorted(by_nfeat.items()):
    print(f"  {clf:5s}  n_features={n:3d}  AUC mean={np.mean(aucs):.3f}  min={min(aucs):.3f}  max={max(aucs):.3f}")

by_q = defaultdict(list)
for r in sanity_rows:
    if r.get("test") == "length_stratified":
        by_q[r["quartile"]].append(r["auc"])
print("  length-stratified GB AUC (within-quartile):")
for q in sorted(by_q):
    print(f"    Q{q+1}  AUC mean={np.mean(by_q[q]):.3f}  min={min(by_q[q]):.3f}  max={max(by_q[q]):.3f}  (n_cells={len(by_q[q])})")

corrs = [r["pointbiserial_corr"] for r in sanity_rows if r.get("test") == "length_correlation"]
if corrs:
    print(f"  length vs correct point-biserial corr: mean={np.mean(corrs):+.3f}  "
          f"min={min(corrs):+.3f}  max={max(corrs):+.3f}")

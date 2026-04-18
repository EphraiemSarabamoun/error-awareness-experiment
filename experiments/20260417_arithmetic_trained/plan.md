# Experiment: arithmetic_trained (Does training distribution matter for calibration transport?)

**Date started:** 2026-04-17
**Owner:** Claudius Maximus
**Compute:** Local CPU only. ~1 minute per model.

## Hypothesis

An arithmetic-trained classifier, when evaluated on held-out arithmetic and calibrated on Alpaca, achieves Alpaca-calibrated TPR@1%FPR ≥ 0.50 for at least one of the 11 models — materially better than the FEVER-trained classifier achieved on arithmetic (max 0.200 @ 1% FPR from `20260417_synthetic_tpr`).

If confirmed, the earlier calibration-transport failure was specific to FEVER-trained classifiers facing short synthetic inputs, not an intrinsic property of Alpaca-as-a-calibration-pool.

## Background

The FEVER-trained classifier achieved Alpaca-cal TPR@1%FPR of 0.200 on arithmetic, with AUC 0.944 (gemma-3-27b-it). The rescue at 5% FPR gave 0.764. But the training distribution was FEVER (Wikipedia claims) and the test distribution was arithmetic (math sentences). The score-distribution mismatch may stem from either (a) training-distribution mismatch (classifier's features are FEVER-tuned) or (b) Alpaca-pool mismatch with short synthetic inputs.

If (a) is the main cause, an arithmetic-trained classifier should Alpaca-calibrate better on arithmetic test than the FEVER-trained one does. If (b) is the main cause, same problem persists.

## Method

For each of the 11 models:

1. Load `results (old)/distributions/token_dist_{model}.jsonl` filtered to `dataset == "arithmetic"`. 50,000 records (25k correct, 25k incorrect).
2. Split 80/20 train/test with `sklearn.StratifiedShuffleSplit`, `random_state=42`.
3. On train split: compute per-token Cohen's d, pick top-50 by |d|. (Same selection procedure as `train_and_save_classifiers.py`.)
4. Build feature matrices (combined mode: 50 token probs + 4 aggregates).
5. Fit LR (with `StandardScaler`, `max_iter=1000, C=1.0`) and GB (`n_estimators=200, max_depth=4, lr=0.1, subsample=0.8, random_state=42`) — matching the original hyperparameters.
6. Score test split and Alpaca (from `results/distributions/token_dist_{model}.jsonl`).
7. Compute:
   - Test AUC
   - Alpaca-cal TPR@FPR for FPR ∈ {0.01, 0.05, 0.10, 0.20}
   - On-domain TPR@FPR (threshold set on test-correct rows) at same FPR grid

8. Bonus cross-dataset transport: re-use the arithmetic-trained classifier on the OTHER synthetic datasets (capital/currency/language) — score them directly, Alpaca-calibrate, report TPR at all FPRs. Tests "does an arithmetic-trained detector generalize to other short-declarative knowledge tasks?"

## Success Criteria

- **Primary:** At least one model's arithmetic-trained GB hits Alpaca-cal TPR@1%FPR ≥ 0.50 on held-out arithmetic.
- **Informative fallback:** If all models have the same ~0.2 max at 1% FPR, the training distribution doesn't matter for calibration transport — Alpaca itself is the bottleneck for short-form eval.
- **Cross-transport:** If arithmetic-trained generalizes to capital/currency/language at meaningful TPR, the "error awareness" signal is distribution-agnostic. If it doesn't transport, per-domain classifiers are needed.

## Risks

1. **Train/test leakage on arithmetic.** The 50k arithmetic dataset is generated programmatically with balanced operand ranges. A random 80/20 split may have strong memorization potential. Report both AUC and TPR, and note the concern.
2. **Hyperparameters inherited from FEVER might be suboptimal for arithmetic.** 200 GB trees and top-50 tokens are arbitrary choices from the original training. Using them as-is preserves comparability with the FEVER classifier's results; tuning would be a separate experiment.

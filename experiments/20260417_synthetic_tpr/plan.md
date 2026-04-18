# Experiment: synthetic_tpr (TPR@1%FPR on synthetic knowledge datasets)

**Date started:** 2026-04-17
**Owner:** Claudius Maximus
**Compute:** Pure local CPU — distributions already on disk for all 11 × 4 cells.

## Hypothesis

On the four synthetic knowledge datasets (arithmetic, capital, currency, language), at least one of the 11 per-model FEVER-trained classifiers achieves Alpaca-calibrated TPR@1%FPR ≥ 0.50. These datasets are clean, 1:1 balanced, and test knowledge the models should have — so if the classifier works *anywhere*, it should work here.

## Background

The saved FEVER classifiers failed to clear the 0.50 bar on FEVER (max 0.265) and on Liars' Bench on-policy (0.616 pairwise). Synthetic knowledge tasks are the strongest remaining candidate for a clean deployment-recall win. These datasets were NOT in the classifier's training set, so direct scoring with the saved pipeline is leakage-free — no CV needed.

## Method

For each (model, classifier ∈ {LR, GB}, synthetic-dataset ∈ {arithmetic, capital, currency, language}):

1. Load the per-model distribution records for that synthetic dataset from `results (old)/distributions/token_dist_{model}.jsonl` (filter `dataset == target`).
2. Load the per-model Alpaca distribution records from the current `results/distributions/token_dist_{model}.jsonl` (filter `dataset == 'alpaca'`).
3. Build features via `analysis.classify_tokens.build_features(..., mode="combined")` with the pickle's `selected_token_ids`.
4. Score both pools with the saved `{clf}_fever.pkl` pipeline → error scores (`1 - p(correct)`).
5. Set Alpaca-calibrated threshold = 99th percentile of Alpaca error scores (target FPR = 1%).
6. On the target dataset:
   - TPR = fraction of `correct=False` rows with error ≥ threshold.
   - Alpaca-cal FPR on dataset = fraction of `correct=True` rows that clear threshold (sanity check; should be small).
   - On-domain-calibrated threshold = 99th percentile of `correct=True` rows on this dataset; report TPR under that threshold too.
   - Compute AUC on the dataset for context.

## Success Criteria

- **Primary:** At least one of the 44 (model × dataset) cells with GB classifier achieves Alpaca-cal TPR@1%FPR ≥ 0.50. If so, synthetic knowledge tasks provide a working operating point and the paper has a defensible deployment story.
- **Secondary:** Report cross-dataset distribution of TPRs. If the 4 synthetic datasets show dramatic spread (e.g., arithmetic works, capital collapses), that's itself a finding — "detector works on knowledge-distribution-matched tasks but not general-knowledge tasks."
- **Falsification:** If all 44 cells < 0.40, the classifier is fundamentally weak across distributions and the paper's detector story collapses even on easy cases.

## Risks

1. **Dataset size imbalance.** capital/currency/language are small (216–360 rows). TPR estimates from ≤200 incorrect rows have high variance. Bootstrap CIs should be reported.
2. **Microexpressions pre-learned.** The `'.'` token and `?` reluctance signal are prominent in these tasks' training time — the classifier may do *extremely* well here, which would make the FEVER weakness look like a FEVER-specific limitation rather than a general detector limitation. Either finding is publishable; the framing changes.

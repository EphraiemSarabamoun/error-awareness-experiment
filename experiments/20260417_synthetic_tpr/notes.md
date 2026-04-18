# Notes: synthetic_tpr (Q1 follow-up)

**Date completed:** 2026-04-17
**Compute:** Local CPU only. ~45 seconds per model.

## What happened

Extended the Alpaca-calibrated TPR@1%FPR analysis to the four synthetic knowledge datasets (arithmetic, capital, currency, language) for all 11 models × 2 classifiers (LR + GB). Distributions were already on disk at `results (old)/distributions/` (50,000 / 360 / 216 / 242 rows per model, 1:1 correct:incorrect). Saved FEVER classifiers applied directly — no leakage since these datasets were not in training.

## Results summary (GB classifier)

### Alpaca-calibrated TPR@1%FPR — hypothesis falsified

Max across all 11 models per dataset:

| Dataset | Max TPR | Best model | Dataset AUC at best model |
|---|---:|---|---:|
| arithmetic | 0.200 | gemma-3-27b-it | 0.944 |
| capital | 0.006 | gemma-7b | 0.981 |
| currency | 0.148 | qwen2.5-14b | 0.733 |
| language | 0.033 | qwen2.5-14b | 0.929 |

Median TPR across all model × dataset cells is literally 0.000. Nothing clears 0.25. Hypothesis required ≥ 0.50. **Hypothesis falsified.**

### On-domain-calibrated TPR@1%FPR — very strong when it works

Select cells (model, dataset, AUC, Alpaca-cal TPR, on-domain-cal TPR):

| Cell | AUC | Alpaca-TPR | On-domain-TPR |
|---|---:|---:|---:|
| gemma-7b, capital | 0.981 | 0.006 | **0.878** |
| gemma-2-9b, language | 0.983 (LR!) | 0.000 | **0.959** |
| gemma-2-9b-it, currency | 0.967 | 0.000 | **0.648** |
| gemma-3-27b-it, currency | 0.977 | 0.028 | 0.611 |
| gemma-2-9b-it, capital | 0.982 | 0.000 | 0.378 |
| gemma-2-9b-it, arithmetic | 0.902 | 0.001 | 0.431 |

In-distribution AUCs are uniformly very high (capital & language often ≥ 0.95 across models). On-domain-calibrated recall regularly crosses 0.5, sometimes 0.9+. The signal is there.

### AUC variance is large across models within-dataset

- **arithmetic:** GB AUC range 0.308 (qwen2.5-14b-instruct) to 0.944 (gemma-3-27b-it). Even below-chance in some cells — the classifier's error-score direction is *inverted* for those. Mirror of the original "P('.') inverts on FEVER" finding at the classifier level.
- **capital / language:** most models ≥ 0.90. gemma and llama consistently strong.
- **currency:** mixed bag, 0.441–0.977.

### Per-dataset pattern

Alpaca-calibrated TPR ≈ 0 across all datasets means the 99th-percentile Alpaca error threshold lands above ~all synthetic error scores. This is a **score-distribution mismatch**, not a classifier failure.

## Interpretation

The story crystallizes into a *calibration-mismatch* finding:

1. **In-distribution AUC is strong on synthetic datasets** (up to 0.98). The classifier separates correct from incorrect well when both pools live on the same distribution.
2. **Alpaca → synthetic threshold transfer fails**. Alpaca prompts are long chat-style completions; synthetic inputs are short declarative sentences. Score distributions are shaped completely differently. The 99%ile Alpaca threshold sits above essentially everything in synthetic-land.
3. **On-domain calibration works** but requires labeled same-domain examples, which defeats the "plug-and-play monitor" pitch.
4. **FEVER sits in the middle.** FEVER's score distribution partially overlaps Alpaca's (both are longer claim-like text), so the Alpaca-cal FEVER TPR = 0.12–0.27 is the mid-range. Short synthetic inputs sit further away, at ≈ 0.

## Implications for the paper

- **The §4.5 deployment story becomes *conditional***: "the detector achieves TPR@1%FPR ≥ 0.5 when on-domain calibration data is available, but OOD-calibrated thresholds transport poorly across distribution shifts in sequence length / style." This is a *stronger* honest claim than "the detector doesn't work."
- **Methodological contribution:** report both Alpaca-calibrated AND on-domain-calibrated TPRs. Show the gap. Argue that deployed monitors need calibration pools that match target-input length/style distributions, not just "arbitrary benign text."
- **New section possibility: "calibration transport."** Quantify how much of the TPR gap is explained by (a) prompt length, (b) prompt style (User/Assistant chat vs single sentence), (c) per-token entropy. This would turn a weakness into a clean analytical story.

## Surprises

1. **Capital at AUC 0.98 produces Alpaca-cal TPR ≈ 0.** The most disconnected AUC ↔ deployment-recall cell in the whole study.
2. **Arithmetic has below-chance AUC on several cells** (phi-4 LR 0.266, qwen2.5-14b-instruct GB 0.308). These are cases where the error-score direction *inverts* for arithmetic-style inputs. Mirror of the original FEVER-inversion puzzle.
3. **LR and GB disagree on sign** for some cells — e.g., qwen2.5-14b-instruct on arithmetic: LR AUC 0.611 (right direction), GB AUC 0.308 (inverted). The two classifiers pick up different features from the top-50 distribution.

## Next Steps

- [ ] Analyze *why* capital/language have AUC 0.98 but Alpaca-cal TPR = 0 — likely a score-magnitude analysis showing Alpaca errors live in very different numeric ranges than synthetic errors.
- [ ] Try intermediate calibration pools (arbitrary chat with short completions forced) to see if a different OOD pool produces transportable thresholds.
- [ ] Explain the arithmetic AUC < 0.5 cells — is it length-mechanical (long arithmetic statements vs short correct ones) like the FEVER inversion hypothesis?
- [ ] Report cross-dataset: how does a classifier trained on arithmetic do on capital, etc.? This would test whether "error awareness" is a single axis or a bundle of dataset-specific signals.

## Artifacts

- `results/synthetic_tpr.csv` — full 11 × 2 × 4 = 88-cell table
- `results/synthetic_tpr.json` — same, JSON
- All distributions already exist at `results (old)/distributions/` (synthetic) and `results/distributions/` (Alpaca)

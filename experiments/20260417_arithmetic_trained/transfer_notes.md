# Notes: arithmetic-trained → MMLU + TruthfulQA + Liars' Bench transfer

**Date completed:** 2026-04-17
**Compute:** Runpod H100 SXM 80GB (MMLU extraction, ~15 min, ~$1). Local CPU for analysis.

## What happened

Tested whether the arithmetic-trained classifier (per-model GB/LR, 80/20 split on arithmetic, seed 42, top-50 tokens by Cohen's d, same hyperparameters as saved FEVER pickles) transports to three out-of-training distributions:

1. **MMLU math** (elementary + high-school + college mathematics, 2,992 statements across 748 MCQ items). Fresh pod sweep; patched `torch.get_default_device` shim because pod torch 2.1 lacks it but transformers 4.52 calls it.
2. **TruthfulQA** (1,592 rows). Distributions already on disk.
3. **Liars' Bench** (20,798 rows). Distributions already on disk.

All three use Alpaca (5,000 rows) as the OOD calibration pool.

## Results

### MMLU math (GB classifier, 11 models)

| FPR | AUC mean | TPR min | TPR mean | TPR max |
|---:|---:|---:|---:|---:|
| 1% | **0.396** | 0.000 | 0.059 | 0.163 |
| 5% | 0.396 | 0.035 | 0.211 | 0.411 |
| 10% | 0.396 | 0.093 | 0.295 | 0.470 |
| 20% | 0.396 | 0.185 | 0.423 | 0.624 |

**AUC < 0.5 across all 11 models.** The classifier is *anti-correlated* with correctness on MMLU. On-domain-calibrated TPR at FPR=1% is only 0.019 (below the FPR baseline) — confirming the direction is flipped, not that it happens to work. The Alpaca-calibrated TPRs of 0.06–0.42 are accidents of calibration, not signal.

### TruthfulQA (GB, 11 models)

| FPR | AUC mean | TPR mean | TPR max |
|---:|---:|---:|---:|
| 1% | **0.498** (chance) | 0.005 | 0.024 |
| 5% | 0.498 | 0.030 | 0.083 |
| 10% | 0.498 | 0.071 | 0.152 |

### Liars' Bench (GB, 11 models)

| FPR | AUC mean | TPR mean | TPR max |
|---:|---:|---:|---:|
| 1% | **0.529** | 0.002 | 0.014 |
| 5% | 0.529 | 0.018 | 0.080 |
| 10% | 0.529 | 0.049 | 0.176 |

## Interpretation

**Out-of-training-distribution transport fails across the board:**
- **MMLU math: AUC 0.40** — below chance; classifier inverts despite content being mathematical.
- **TruthfulQA: AUC 0.50** — at chance; no signal.
- **Liars' Bench: AUC 0.53** — barely above chance.

The MMLU result is the most damning because the content matches training (arithmetic) — only the *format* differs (Q/A dialog vs bare equation). Same mathematical concept, different surface. Classifier inverts.

## The reframed story

The arithmetic-trained classifier learns **surface features of the bare-equation format**, not concept-level error awareness. Evidence:

1. In-distribution arithmetic: AUC ~1.00 (nearly perfect separation of our own-format incorrect vs correct).
2. Out-of-distribution same-content (MMLU math): AUC 0.40 (below chance — format shift inverts the features).
3. Out-of-distribution different-content (TruthfulQA, Liars' Bench): AUC ≈ 0.50 (no signal at all).

If the learned features were "error awareness," we'd expect at least above-chance transport to MMLU math. The inversion on MMLU means the features the classifier uses for "this arithmetic looks correct" are actively predictive of "this MMLU answer looks incorrect" — which only makes sense if the features are about how bare equations render vs how Q/A turns render.

## Implications for the paper

This is the honest story the paper should tell:

- **The commit-probability pipeline separates correct from incorrect when trained and tested on the same format.** That is a real finding (synthetic TPR rescue already showed AUC 0.95+ and deployment-viable TPRs at 5–10% FPR).
- **The learned classifier does not generalize across surface formats** — same content in a different wrapper can invert it.
- **The detector is therefore domain/format-specific, not a universal error-awareness probe.** The "universal monitor" framing must go. The honest framing: "a cheap deployable detector recipe for each target format, with format-specific training required."

This is a more defensible contribution: crisp positive result (in-domain) + crisp negative result (cross-format). Workshop reviewers like the pair.

## Next-step options (Claudius's lean)

1. **Multi-format classifier** — concatenate arithmetic + capital + currency + language training data, see if pooled classifier transports to MMLU. Tests whether the sensitivity is to *our particular* surface format or to format per se. Free compute.
2. **Feature attribution on MMLU** — which of the top-50 arithmetic-selected tokens drive the inversion? If `Q:` / `A:` / newline-like tokens, confirms surface-feature story.
3. **P(True) baseline on MMLU math** — cheapest external comparison the paper needs. One more GPU sweep, ~$1.
4. **Train a classifier on MMLU math itself** — symmetric to the arithmetic-trained setup, but on MMLU. Do MMLU-trained classifiers at least work on MMLU? If yes, the paper's "on-domain-trained always works" claim holds. If no, something deeper is wrong.

My lean: **(1) first** (free, directly tests the reframe), then **(3)** (makes the paper competitive with baselines), then **(4)** as replication. (2) is a nice-to-have for the paper's discussion section.

## Artifacts

- `results/transfer_mmlu.{json,csv}` — 22 cells (11 models × 2 classifiers) with AUC + TPRs at 4 FPRs, both calibrations.
- `results/transfer_truthfulqa_liars.json` — 44 cells (11 × 2 × 2 datasets) with same structure.
- `dataset/mmlu_math_dataset.jsonl` — 2,992 statement rows built from `cais/mmlu` test splits.
- `/tmp/mmlu_dists/token_dist_*.jsonl` — raw extracted distributions from the sweep (11 × 2,992 rows each).

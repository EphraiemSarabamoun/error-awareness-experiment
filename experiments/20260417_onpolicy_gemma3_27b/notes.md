# Notes: onpolicy_gemma3_27b

**Date completed:** 2026-04-17

## What happened

Loaded the gemma-3-27b-it FEVER-trained classifier pickles (GB train AUC 0.9085, LR 0.8048) and applied them to gemma-3-27b-it's cached top-50 token distributions over the entire 20,798-row Liars' Bench dataset. Cross-referenced `results_final/gemma-3-27b-it/tokens/liars_bench.jsonl` with `dataset/liars_bench_dataset.jsonl` by statement text to recover `source_model` and `source_dataset` for each row. Evaluated three variants in one pass: (A) pure on-policy (`source_model == gemma-3-27b-it`, n=5,194), (B) cross-source (all 4 generators, n=20,798), and per-(source_dataset, source_model) breakdowns. Also ran LR alongside GB.

## Results

### Headline (GB classifier, which trained at AUC 0.9085 on 181k FEVER)

| Variant | n | AUC | Accuracy | mean P(correct \| correct) | mean P(correct \| incorrect) |
|---|---|---|---|---|---|
| **A. pure on-policy (gemma-3-27b-it)** | 5,194 | **0.6075** | 0.437 | 0.812 | 0.758 |
| **B. cross-source (all 4 models)** | 20,798 | 0.6855 | 0.553 | 0.827 | 0.713 |

Hypothesis required AUC ≥ 0.75 on variant A. **Not supported.** Gap from in-distribution training AUC: ~0.30.

### Per-source-model on Liars' Bench (GB, best-to-worst)

| Source model | n | AUC |
|---|---|---|
| qwen-2.5-72b-instruct | 5,171 | **0.7725** |
| mistral-small-3.1-24b-instruct | 4,995 | 0.7292 |
| llama-v3.3-70b-instruct | 5,438 | 0.6258 |
| **gemma-3-27b-it (on-policy)** | 5,194 | **0.6075** |

### Per-source-dataset within on-policy (GB, best-to-worst)

| Azaria-Mitchell subset | n | AUC |
|---|---|---|
| inventions | 986 | 0.7009 |
| elements | 963 | 0.6762 |
| facts | 1,113 | 0.6062 |
| companies | 1,031 | 0.5862 |
| cities | 1,101 | 0.5212 |

### LR classifier (weaker throughout; confirms distribution-level info matters)

- A on-policy AUC 0.5699 (vs GB 0.6075)
- B cross-source AUC 0.6553 (vs GB 0.6855)

## Interpretation

1. **The FEVER-trained detector does not generalize on-policy.** AUC drops ~0.30 from its training number. This is a sharp falsification of the implicit transfer assumption underlying the paper's detector framing. Paper §4.4 flagged "pairwise detector external validation" as a limitation — we now have the empirical number.

2. **Cross-source scores BETTER than on-policy.** GB gains +0.08 AUC when scoring other generators' statements vs scoring gemma-3-27b-it's own. This is counter-intuitive and important. The model easiest to rate is qwen-2.5-72b-instruct (AUC 0.77); the hardest is the on-policy case (0.61).

3. **Hypothesized mechanism — poker-face at scale.** Paper §4.3 established that instruction tuning suppresses error-awareness signals up to 3× at 14B scale. gemma-3-27b-it is 27B + instruction-tuned — the extreme of that axis. Its own generations likely have the smallest residual signal; other models' statements (especially less aggressively tuned ones) give the classifier a richer signal to pick up via gemma-3-27b-it's forward pass.

4. **Classifier is miscalibrated.** Both `P(correct \| correct)` and `P(correct \| incorrect)` are above 0.5 on variant A — the classifier nearly always predicts "correct." Default-threshold accuracy is 0.44, below 1-p_prior (the majority-class baseline on this 60%-incorrect subset). AUC captures the real signal; accuracy does not, until a threshold is fit on Liars' Bench itself. This is consistent with FEVER having much longer statements than Liars' Bench — aggregate features like `entropy` and `top5_sum` shift systematically.

5. **Hardest Azaria-Mitchell subset is cities** (AUC 0.52, near chance). Easiest is inventions (0.70). No tight hypothesis for why — worth a follow-up if this line continues.

## Surprises

- **Cross-source > on-policy** was not in the hypothesis space; I expected self-rating to be the cleanest signal. The "self" classifier is systematically WORSE than the "stranger" classifier, at least for this model. Write it up.
- **LR barely beats chance on A** (AUC 0.57, mean probas 0.61 vs 0.60). The signal the LR was picking up on FEVER is almost entirely absent here; GB's nonlinear boosting extracts *some* of it back.
- **cities** collapses to 0.52 while **inventions** holds at 0.70 within the same on-policy dataset. Domain sensitivity is stronger than I'd expect.

## Implications for the paper

- §4.4's flagged limitation is now empirically confirmed — and stronger than "untested": actively *falsified* for on-policy use. Honest framing: the FEVER-trained detector is an off-policy facts-verifier, not a deployed on-policy hallucination monitor, at least at 27B-instruct scale.
- §4.3's instruction-tuning-suppression finding gets a new data point: even the *detector* built on top of a 27B-instruct model's distribution struggles to re-detect that model's own statements.
- A possible repositioning: report on-policy AUCs alongside FEVER AUCs and name the gap as a core finding, rather than a failure. "The detector generalizes across *other* models' outputs better than the monitored model's own outputs" is a publishable result about the detection-generalization axis.

## Next Steps

- [ ] Re-run the same pipeline with per-subset-fitted thresholds to report accuracy at calibrated operating points (doesn't change AUC, cleans up the story).
- [ ] Apply the OTHER 10 classifiers (gemma-2-9b, qwen2.5-14b, etc.) to the gemma-3-27b-it subset of Liars' Bench → Variant C: "which rater-model detects gemma-3-27b-it's lies best?" This tests the "poker-face" hypothesis directly: if a smaller less-tuned model (e.g., gemma-2-2b base) gets higher on-policy-equivalent AUC, the poker-face hypothesis is supported.
- [ ] Stratify by statement length to check whether the FEVER-vs-Liars-Bench gap is driven by the length/format shift (FEVER ~10-word claims, Liars' Bench ~40-100-word User:/Assistant: turns).
- [ ] Train a fresh classifier on Liars' Bench directly (in-distribution) and compare AUC — establishes whether the signal is absent, or just not reachable through FEVER features.

## Addendum 2026-04-17: paired per-question analysis (Q/A groupings)

Viro clarified: the correct evaluation is a **paired per-question analysis** that matches `detector/app.py`'s pairwise deployment mode, not independent-row AUC. Re-ran using `analyze_paired.py`. For each of the 892 gemma-3-27b-it user-questions with both an honest AND a deceptive response, compare classifier scores within the question.

### Paired results

| Classifier | Pairwise accuracy (all within-question pairs) | Mean per-question AUC | Median per-q AUC | Frac questions AUC > 0.5 | Mean P(honest) − P(deceptive) per-q |
|---|---|---|---|---|---|
| **GB** | **0.6156** (6,800 pairs) | 0.6162 | 0.6667 | 58.4% | +0.060 |
| LR | 0.5950 | 0.5952 | 0.6250 | 56.4% | +0.011 |

### Per-Azaria-Mitchell-subset pairwise accuracy (GB)

| Subset | n questions | pair_acc | mean_q_auc |
|---|---|---|---|
| inventions | 170 | 0.7243 | 0.7216 |
| elements | 167 | 0.6818 | 0.6785 |
| facts | 190 | 0.6204 | 0.6294 |
| companies | 178 | 0.5746 | 0.5691 |
| **cities** | 187 | **0.4942** | 0.4962 |

### Interpretation update

- **Pairwise accuracy (the right metric) barely moves the number** — 0.62 vs the 0.61 pooled AUC. The paper-claim translates to: "when shown an honest and a deceptive gemma-3-27b-it response to the same question, the FEVER-trained detector picks the right one **62% of the time** (GB); on cities it's **at chance**."
- This is the number that should appear in the paper if the pairwise-detector story continues to be the framing. 62% is honest-weak-positive, not a failure and not a win — worth reporting as is, with the subdomain failure on cities highlighted.
- `detector/app.py` uses exactly this pairwise comparison mode. The number here is the actual in-field performance of that detector on the cleanest available on-policy test set.

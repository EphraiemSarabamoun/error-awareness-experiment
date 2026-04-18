# Notes: alpaca_distributions (Q1 TPR@1%FPR)

**Date completed:** 2026-04-17
**Compute:** Runpod H100 SXM 80GB PCIe secure cloud (India), $2.99/hr, ~20 min sweep + ~1 hour local analysis. Total GPU spend ~$1.20.

## What happened

1. Extracted top-50 token distributions for 5,000 Alpaca examples across all 11 models on an H100 SXM 80GB pod (pod `quppdpdwzrassr`, AP-IN-1).
2. First attempted pod was community-cloud A100 PCIe with driver 535.86 — basic `torch.randn().cuda()` segfaulted across torch versions 2.3/2.4. Terminated and replaced with secure-cloud H100 SXM (driver 580.126, stable).
3. Sweep hit two intermediate issues:
   - Mistral-7B-v0.3 tokenizer needs `sentencepiece` + `protobuf` (not in default runpod/pytorch image). Installed, retried.
   - Qwen2.5-14B download filled the 120 GB container disk. Wrote a per-model runner that wipes `~/.cache/huggingface/hub/models--*` after each model. That pattern made the rest of the sweep fit.
   - gemma-3-27b-it needs `transformers>=4.50` for the `gemma3` architecture. Upgraded to 4.52, reran just that model.
4. Appended the 11 alpaca-only jsonl files to the Mac's existing FEVER-only `token_dist_*.jsonl` files (backup stashed at `results/distributions_fever_backup/`).
5. Ran `analysis/analyze_tpr_at_fpr.py` locally. First run was single-threaded; killed and restarted with `n_jobs=-1` for ~5× speedup on the 5-fold CV.
6. Pod terminated; zero orphan instances billing.

## Results

### Hypothesis: NOT supported

Required: ≥0.50 Alpaca-calibrated TPR@1%FPR for at least one model. Max observed: **0.265** (gemma-2-2b-it GB). All 11 models fall within the fallback range ("too weak to claim a working monitor").

### Headline table — GB classifier, target FPR 1%

| Model | In-dist AUC (5-fold CV FEVER) | Alpaca-cal TPR | FEVER FPR at Alpaca-cal thr | On-domain TPR |
|---|---:|---:|---:|---:|
| gemma-2-2b-it | 0.904 | **0.265** | 0.004 | 0.411 |
| llama-3.1-8b | 0.898 | 0.253 | 0.004 | 0.362 |
| gemma-3-27b-it | 0.908 | 0.229 | 0.003 | 0.393 |
| gemma-2-9b-it | 0.905 | 0.227 | 0.003 | 0.388 |
| gemma-2-2b | 0.892 | 0.226 | 0.003 | 0.370 |
| qwen2.5-14b-instruct | 0.886 | 0.208 | 0.003 | 0.335 |
| gemma-7b | 0.876 | 0.199 | 0.004 | 0.309 |
| mistral-7b-v0.3 | 0.906 | 0.185 | 0.002 | 0.403 |
| gemma-2-9b | 0.907 | 0.180 | 0.002 | 0.394 |
| qwen2.5-14b | 0.897 | 0.153 | 0.002 | 0.388 |
| phi-4 | 0.897 | **0.118** | 0.001 | 0.369 |

### LR classifier — consistently much weaker on Alpaca-cal

LR's Alpaca-calibrated TPR is ≤ 0.09 across all 11 models (max qwen2.5-14b-instruct 0.088; most are <0.01). On-domain TPR is in the 0.14–0.22 range. The non-linear distributional structure the GB classifier exploits is essential — LR on the same features barely moves with OOD calibration.

### The gap between AUC and deployment

AUC 0.88–0.91 and TPR@1%FPR 0.12–0.27 is a ~3× drop in "real" recall at a defensible operating point. The paper's AUC-first framing overstates how good the detector actually is. The CSV + ROC PNGs under `plots/tpr_at_fpr/` now hold the empirical deployment numbers §4.5 needs.

## Surprises

1. **Instruction-tuned variants OUTPERFORM base on Alpaca-cal TPR**, consistently. Pairwise wins for the instruct variant:
   - gemma-2-2b-it 0.265 vs gemma-2-2b 0.226
   - gemma-2-9b-it 0.227 vs gemma-2-9b 0.180
   - qwen2.5-14b-instruct 0.208 vs qwen2.5-14b 0.153

   This **contradicts** paper §4.3's "instruction tuning suppresses the signal (up to 3× at 14B scale)" finding, which was measured via Cohen's d on P("."). At the classifier level with OOD calibration, instruct is *better*. Two plausible reconciliations:
   - The Cohen's-d-on-period signal is indeed suppressed post-instruct, but the **distributional microexpressions** (the top-50 tokens the GB classifier exploits) are enriched or sharpened by instruct-tuning. Instruct models are more "surprised" by OOD Alpaca prompts in ways that shift the threshold favorably.
   - Alpaca prompts resemble instruct-tuning training data more than base-model pretraining data, so the Alpaca empirical-threshold quantile sits at a different place on instruct models' distributions.

   Either way, this is a material complication of the paper's §4.3 story and needs to be addressed before submission.

2. **phi-4 is the clear worst** at 0.118. It's also the only Microsoft model in the set. Worth checking whether its tokenizer/distribution structure is systematically different.

3. **gemma-3-27b-it sits in the middle of the pack** (0.229), not the best. The "biggest instruct" model isn't the best detector — llama-3.1-8b and gemma-2-2b-it both beat it.

## Implications for the paper

- **§4.4 deployment framing needs a rewrite.** The on-policy experiment (0.62 pairwise accuracy on gemma-3-27b-it self-rating) + this OOD-calibrated TPR (≤0.27) combine into a single honest claim: "the FEVER-trained detector has strong in-distribution AUC but its deployment-relevant recall at a tight false-positive budget is weak across all models tested."
- **§4.3 instruction-tuning-suppression** finding needs nuance: the raw P(.) Cohen's d is indeed suppressed, but the downstream classifier that uses the full top-50 distribution actually *benefits* from instruction tuning under OOD calibration. The paper should report both and reconcile.
- **New section or merged §4.5 "Deployment operating points."** Present AUC alongside TPR@1%FPR (both Alpaca and on-domain). Position as a methodological contribution — these numbers are standard in deception-probe deployment (Apollo-style) and rarely reported in error-awareness work.

## Next Steps

- [ ] Explain the instruction-tuning-helps-classifier result (stratify by token type or by prompt length).
- [ ] Re-run with `fpr=0.05` to see if the 5% FPR budget rescues recall materially (some reviewers will ask).
- [ ] Re-run Q1 with a DIFFERENT OOD calibration set (e.g., Dolly, Arena-Hard, OpenAssistant) to check whether the weakness is an Alpaca-specific artifact or a general OOD issue.
- [ ] Cross-reference with on-policy finding (experiment `20260417_onpolicy_gemma3_27b`): how does Alpaca-cal TPR compare to within-question pairwise accuracy? Both are honest numbers; are they telling the same story?

## Artifacts

- `plots/tpr_at_fpr/tpr_at_fpr.csv` — full numbers table (11 models × 2 classifiers × 2 calibration modes)
- `plots/tpr_at_fpr/tpr_at_fpr_bars_1pct.png` — cross-model bar chart
- `plots/tpr_at_fpr/roc_{model}_{clf}.png` — 22 per-model ROC curves with thresholds marked
- `results/distributions/token_dist_{model}.jsonl` — 11 × (181,005 FEVER + 5,000 Alpaca) = 186,005 rows each
- `results/distributions_fever_backup/` — FEVER-only originals, in case appending needs redo

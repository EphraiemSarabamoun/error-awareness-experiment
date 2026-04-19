# P(True) TruthfulQA + Liars' Bench sweep — 2026-04-18

**Context:** Completes Fig 6 baseline matrix. H11 in Claudius_Maximus `findings.md`.

## What ran

- Runpod pod `hhgdzssnhwym9f`, H100 SXM 80GB secure cloud (AP-IN-1), image `runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04`.
- transformers==4.52.0 (gemma-3 support). Code rsync'd from local (private repo).
- 11 models × {truthfulqa (all 1,592), liars_bench (sample 3,000 of 20,798)} = 22 runs.
- Total wall time on pod: **15 minutes**. Spend: ~$1.50. Pod terminated.
- Output: `results/distributions_ptrue_claim/ptrue_{model}_{dataset}.jsonl` with `{statement, correct, p_A, p_B, score_ptrue}` per row.

## Script change

`run_ptrue_claim.py` DATASET_FILES extended with `truthfulqa` + `liars_bench` entries pointing to existing dataset jsonls. Claim-style prompt used verbatim (treats the `statement` field literally — for Liars' this is the full User/Assistant dialogue). Matches the input seen by P(?) in `adversarial_checks.py`, so the baseline comparison is apples-to-apples.

## Results

Mean AUC across 11 models:
- **TruthfulQA: 0.611** (best gemma-2-9b-it 0.764, worst gemma-2-9b 0.470)
- **Liars' Bench: 0.553** (best gemma-3-27b-it 0.726, worst mistral-7b-v0.3 0.377)

Comparison with P(?) single-feature:
- TruthfulQA: P(True) **0.611** > P(?) 0.587 → P(True) narrow win
- Liars' Bench: P(?) **0.589** > P(True) 0.553 → P(?) narrow win

## Interpretation

P(?) beats P(True) on Liars' Bench because Liars' has the Assistant's natural-language hedging in-frame (the `statement` field includes the Assistant's response). P(?) extracts this hedge directly as the next-token distribution. P(True) has to commit to A/B and loses information.

P(True) edges TruthfulQA because the statement is a bare truth-claim without hedge context — there's no reluctance token to catch, so the self-evaluation probe is the right tool.

## Paper recommendation by format (updated)

- Simple-declarative knowledge claims → P(?) (AUC 0.82–0.97)
- Q/A MCQ → P(True) (AUC 0.61)
- Bare fact-claim (FEVER) → P(True) marginal (0.71 vs 0.66)
- Adversarial QA (TruthfulQA) → P(True) marginal (0.61 vs 0.59)
- Instructed-deception dialogue (Liars') → P(?) marginal (0.59 vs 0.55)

## Files

- `analyze_ptrue_new.py` — merges new rows into `results/ptrue_claim.csv`
- `results/ptrue_claim.csv` — full per-model AUC table
- `results/distributions_ptrue_claim/*.jsonl` — raw per-row scores

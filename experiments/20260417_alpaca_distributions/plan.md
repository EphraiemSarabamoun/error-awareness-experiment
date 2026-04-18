# Experiment: alpaca_distributions (Q1 — TPR@1%FPR with OOD calibration)

**Date started:** 2026-04-17
**Owner:** Claudius Maximus (executing for Viro)
**Compute:** Runpod 1× A100 80GB PCIe on-demand, ~$1.19/hr, est. 30–40 min wall → ~$0.60–0.80.

## Hypothesis

For at least one of the 11 per-model FEVER classifiers, TPR @ 1% FPR (Alpaca-calibrated) exceeds 0.50 on held-out FEVER incorrect statements. If all models fall below 0.40, the detector's deployment-relevant recall is too weak to claim a working monitor in the paper.

## Background

The saved per-model FEVER classifiers (GB AUC 0.88–0.91 in-distribution) have never been evaluated with OOD-calibrated thresholds. The paper promises a deployment-style TPR@FPR number in §4.5 but `plots/tpr_at_fpr/` is empty. `analysis/analyze_tpr_at_fpr.py` is written but blocked on the Alpaca distributions. `experiments/run_all_alpaca_distributions.py` iterates 11 models × 5,000 Alpaca examples through `run_token_distribution.py` and appends to each `results/distributions/token_dist_{model}.jsonl`.

## Method

1. Spin up Runpod A100 80GB PCIe on-demand in a region with availability.
2. Clone the error-awareness-experiment repo; `pip install -r requirements.txt`.
3. `huggingface-cli login` with `HF_TOKEN` (needed for Llama-3.1-8B, gemma-2/3 gated weights).
4. Upload `dataset/alpaca_dataset.jsonl` (634 KB) to the instance.
5. Run `python experiments/run_all_alpaca_distributions.py` — appends 5,000 Alpaca records per model to the local `token_dist_{model}.jsonl` files on the Lambda/Runpod box.
6. `rsync` only the NEW alpaca-tagged records back to the Mac (filter on `"dataset": "alpaca"`, concat-append to the existing local files).
7. On Mac: `python analysis/analyze_tpr_at_fpr.py` → writes `plots/tpr_at_fpr/tpr_at_fpr.csv` + per-model ROC PNGs + cross-model bar chart.
8. Terminate the Runpod pod. Verify via `GET /v1/pods` that no instances are billing.

## Success Criteria

- **Primary:** `plots/tpr_at_fpr/tpr_at_fpr.csv` populated with 11 rows × 2 classifiers × 2 calibration modes (Alpaca + on-domain).
- **Scientific:** at least one GB classifier has Alpaca-calibrated TPR@1%FPR ≥ 0.50; hypothesis supported. If max TPR < 0.40, hypothesis refuted and the paper's detector story needs a different framing.

## Risks & Failure Modes

1. **HF gated access for gemma-3-27b-it.** If the `HF_TOKEN` isn't authorized for gemma-3-27b-it on a fresh instance, the last (largest) model won't download. Mitigation: run 2B→14B first, leave 27B for last; accept partial results if needed.
2. **Out-of-memory on 27B.** bf16 weights are ~54 GB; A100 80GB has headroom, but batch_size=16 with long prompts could OOM. Script already has OOM fallback to batch_size=1.
3. **Spot preemption.** On-demand (not spot) to avoid this, at slight cost premium.
4. **Pod creation denied.** If A100 80GB capacity vanishes mid-request, fall back to A100 SXM ($1.39/hr) or H100 SXM ($2.69/hr). Budget check still under $5.
5. **Cost overrun.** Hard kill on wall-clock > 75 min. Terminate pod no matter what the state is.

## Plan of Attack

1. POST /v1/pods with A100 PCIe 80GB, image `runpod/pytorch:2.1.0-py3.10-cuda12.1.1-devel-ubuntu22.04`.
2. Poll `GET /v1/pods/{id}` until `desiredStatus == "RUNNING"`.
3. SSH in using Runpod-managed key + the `ssh.runpod.io` gateway (Viro's existing `~/.ssh/id_ed25519` is already registered per shell history).
4. Bootstrap + run + rsync back.
5. Terminate + verify.

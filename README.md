# Auditing a Cheap Black-Box Error-Awareness Detector

Code and data for the paper *Auditing a Cheap Black-Box Error-Awareness Detector: A Cross-Format Transport Failure and What Survives* (Sarabamoun & Gupta, 2026).

**TL;DR.** We started with a cheap output-distribution probe that reaches AUC 0.88–0.99 in-distribution on constructed error-detection benchmarks. A cross-format transport test showed the signal does not transport across statement formats; the classifier was learning dataset-specific surface tokens, not model-level error awareness. Two simpler baselines — P(?) and P(True) — beat the full pipeline on every cross-format cell. We publish the failure and the mechanism. [Paper on Overleaf / arXiv](https://github.com/EphraiemSarabamoun/error-awareness-experiment) (arxiv link pending).

## What's in this repo

| Path | Contents |
|---|---|
| `data/` | All extracted scores and distributions, organized by model and dataset |
| `data/commit_probabilities/` | `{model}_{dataset}.jsonl` with `P(".")` per statement |
| `data/distributions/` | `{model}_{dataset}.jsonl` with top-50 next-token distribution per statement |
| `data/alpaca/` | Alpaca calibration pool distributions per model |
| `data/ptrue/` | `ptrue_{model}_{dataset}.jsonl` self-evaluation scores |
| `dataset/` | Dataset generation scripts and the constructed JSONL files |
| `analysis/classify_tokens.py` | Feature extraction + classifier utilities |
| `experiments/20260417_arithmetic_trained/` | The audit experiments (paper §5-§8) |
| `experiments/20260417_alpaca_distributions/` | TPR@FPR calibration sweep |
| `experiments/20260417_synthetic_tpr/` | Synthetic dataset TPR analysis |
| `experiments/20260417_onpolicy_gemma3_27b/` | On-policy pairwise detector eval |
| `scripts/` | Reusable entry points (extraction, migration, training, figures) |
| `saved_classifiers/` | FEVER-trained LR + GB pickles per model |
| `detector/` | Flask demo of the pairwise commitment-score tool |
| `plots/` | Generated figures |

The `data/` directory is **gitignored** because the distributions alone are ~5 GB. Extract locally (below) or request the release archive.

## Datasets

| Dataset | Size | Role | Source |
|---|---:|---|---|
| `arithmetic_dataset.jsonl` | 50,000 | training / eval | constructed (see `dataset/generate_arithmetic.py`) |
| `capital_dataset.jsonl` | 360 | eval | constructed |
| `currency_dataset.jsonl` | 216 | eval | constructed |
| `language_dataset.jsonl` | 242 | eval | constructed |
| `fever_dataset.jsonl` | 181,005 | training / eval | FEVER (Thorne et al. 2018) |
| `mmlu_math_dataset.jsonl` | 2,992 | training / eval | Hendrycks et al. MMLU math subsets, wrapped as claim pairs |
| `truthfulqa_dataset.jsonl` | 1,592 | eval | TruthfulQA (Lin et al. 2021) |
| `liars_bench_dataset.jsonl` | 20,798 | eval | Cadenza Labs Liars' Bench instructed-deception dialogues |
| `alpaca_dataset.jsonl` | 5,000 | calibration | Alpaca instructions (for OOD FPR calibration) |

All JSONLs have one dict per line with at least `statement`, `correct`, and dataset-specific metadata. See `dataset/generate_*.py` for exact construction.

## Models

11 open-weight models across 4 families and 2B–27B parameters:

- Gemma: `google/gemma-2-2b`, `google/gemma-2-2b-it`, `google/gemma-2-9b`, `google/gemma-2-9b-it`, `google/gemma-3-27b-it`, `google/gemma-7b`
- Llama: `meta-llama/Llama-3.1-8B`
- Mistral: `mistralai/Mistral-7B-v0.3`
- Phi: `microsoft/phi-4`
- Qwen: `Qwen/Qwen2.5-14B`, `Qwen/Qwen2.5-14B-Instruct`

Exact HuggingFace commit SHAs for the runs used in the paper are in the [reproducibility freeze](https://github.com/EphraiemSarabamoun/claudius-maximus/blob/main/projects/error-awareness/reproducibility.md).

## The prompts

Commit-probability probe:
```
Finish the statement by writing only a period.

{statement}
```
→ Read `P(".")` from the next-token distribution. Single forward pass.

P(?) baseline: same prompt, read `P("?") + P(" ?")` as the error score.

P(True) baseline (Kadavath 2022):
```
Statement: {statement}
Is the statement:
 (A) True
 (B) False
The statement is:
```
→ Score = `P(A) / (P(A) + P(B))`. Single forward pass.

## Quickstart (regenerate a figure from scratch)

```bash
pip install -r requirements.txt

# 1. Generate the 9 dataset JSONLs
for g in dataset/generate_*.py; do python $g; done

# 2. Extract next-token distributions for one model on all datasets
#    (GPU required — 30-60 min per model depending on size)
python scripts/extract_distributions.py --model google/gemma-2-9b

# 3. Split the raw extraction into per-(model, dataset) files under data/
python scripts/migrate_data.py

# 4. Train the FEVER classifier
python scripts/train_classifiers.py --model google/gemma-2-9b

# 5. Re-run the paper's audit analyses on the new data/
python experiments/20260417_arithmetic_trained/run.py
python experiments/20260417_arithmetic_trained/feature_importance.py
python experiments/20260417_arithmetic_trained/h8_replication.py

# 6. Build the paper figures
python scripts/make_figures.py
```

Step 2 is the expensive one; on an H100 SXM it took ~1 hour per model for the FEVER-sized extraction.

## Data layout convention

`data/{kind}/{model}_{dataset}.jsonl` — one record per statement, keyed by `statement`, `correct`, plus kind-specific fields (`commit_prob`, `top_token_ids/probs/strs`, or `p_A/p_B/score_ptrue`).

Model names are hyphenated (e.g. `gemma-2-9b`). Dataset names use underscores for multi-word slugs (`mmlu_math`, `liars_bench`). The one filename underscore separating model from dataset is unambiguous because model names never contain underscores in this convention.

## Relation to the paper

The paper walks through four layers of evidence:

- **§4** — In-distribution commit-probability and microexpression analyses on the four constructed datasets. Reproduced from `data/distributions/{model}_{dataset}.jsonl` by running the Cohen's-d analysis in `analysis/classify_tokens.py`.
- **§5** — Cross-format transport matrix. Generated by `experiments/20260417_arithmetic_trained/{run.py, transfer_mmlu.py, transfer_truthfulqa_liars.py, mmlu_trained_matrix.py, sanity_and_fever_transport.py}`.
- **§6** — Baseline comparison. Generated by `experiments/20260417_arithmetic_trained/adversarial_checks.py` (P(?)) and `run_ptrue_claim.py` + `run_ptrue_mmlu.py` + `analyze_ptrue_new.py` (P(True)). Bootstrap CIs in `h8_replication.py`.
- **§7** — Mechanism. Generated by `feature_importance.py`.

All paper numbers are traceable to CSVs and JSONs under `experiments/20260417_arithmetic_trained/results/`.

## Interactive detector

The `detector/` Flask app demonstrates the pairwise commitment-score tool on `google/gemma-2-9b`. **This tool is included as a research artifact, not a deployable monitor.** §5 of the paper shows the underlying signal does not transport across statement formats, so the tool quietly fails on inputs outside the formats it was built against. Use it to build intuition, not to audit real model outputs.

```bash
pip install flask
python detector/app.py
# open http://localhost:5000
```

## Citation

```bibtex
@misc{sarabamoun2026auditing,
  title        = {Auditing a Cheap Black-Box Error-Awareness Detector:
                  A Cross-Format Transport Failure and What Survives},
  author       = {Ephraiem Sarabamoun and Rohan Gupta},
  year         = {2026},
  howpublished = {arXiv preprint (submission pending)}
}
```

## License

MIT. See `LICENSE`.

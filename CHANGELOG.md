# Changelog

## 2026-04-18 — Public-ready reorganization

Substantial repo reshuffle to prepare for the arXiv release and public consumption.

### Data

- Introduced a single `data/` hierarchy organized as `{kind}/{model}_{dataset}.jsonl`:
  - `data/commit_probabilities/` — 77 files (11 models × 7 datasets)
  - `data/distributions/` — 88 files (11 models × 8 datasets, including MMLU math)
  - `data/alpaca/` — 11 files (calibration pool, per model)
  - `data/ptrue/` — 77 files (claim-style P(True) scores)
- `scripts/migrate_data.py` splits the legacy monolithic `results*/` files into the new per-(model, dataset) structure. Idempotent; safe to re-run.
- Deleted redundant local data directories — none were in git, so only local disk is affected:
  - `results_liars_v2/` (975 MB — duplicate of the Liars' slice now in `data/`)
  - `results_merged (old)/` (229 MB — superseded by `results (old)/`)
  - `results_final/` (581 MB — per-model restructuring of data now in `data/distributions/`)
  - `plots_old/` (38 MB), `plots_liars_v2/` (14 MB) — superseded figures

### Code

- `analysis/` pared down from 8 files to 1 (`classify_tokens.py`, the shared feature utilities). The six pre-audit analysis scripts were deleted; their role is now filled by the dated experiment directories in `experiments/`.
- `experiments/` top-level scripts consolidated into `scripts/`:
  - `scripts/extract_commit_probability.py` (was `experiments/run_commit_probability.py`)
  - `scripts/extract_distributions.py` (was `experiments/run_token_distribution.py`)
  - `scripts/run_ptrue_mmlu.py` (was `experiments/run_ptrue.py`)
  - `scripts/run_ptrue_claim.py` (was `experiments/run_ptrue_claim.py`)
  - `scripts/train_classifiers.py` (was `analysis/train_and_save_classifiers.py`)
  - `scripts/make_figures.py` (was `experiments/20260417_arithmetic_trained/make_figures.py`)
- Deleted iteration variants: `run_all_models.py`, `run_all_models_fresh.py`, `run_gemma_sweep.py`, `run_new_datasets.py`, `run_all_distributions.py`, `run_all_alpaca_distributions.py`.
- All paper-cited analysis scripts in `experiments/20260417_arithmetic_trained/` updated to read from `data/` instead of the sprawl of `results*/` dirs. Path constants now use `Path(__file__).resolve().parents[2]` instead of absolute hard-codes.

### Docs

- Rewrote `README.md` for public consumption (was pre-audit framing; now matches the paper's cautionary-tale story and describes the `data/` layout).
- Deleted `RESEARCH_OVERVIEW.md` (pre-audit framing; superseded by the paper abstract).
- Added `LICENSE` (MIT).

### Reproducibility

- Every number in the paper was re-run against the new `data/` layout and matches the committed artifacts to ≤0.001 AUC:
  - H8 P(?) cross-format AUCs: `{arithmetic 0.671, capital 0.906, currency 0.822, language 0.965, fever 0.655, liars_bench 0.589, truthfulqa 0.587, mmlu_math 0.533}` — identical to pre-reorg.
  - H13 feature-importance Jaccard: `{fever↔arith 0.078, fever↔mmlu 0.066, arith↔mmlu 0.121}` — identical.
  - H8 bootstrap 95% CIs — identical.

## 2026-04-17 — Audit day

The reframe day. In one session: full 2-way cross-format transport matrix (11 models × 3 train × 7 eval), three sanity checks, P(?) and P(True) baselines, feature-importance analysis, and paper rewrite. All under `experiments/20260417_arithmetic_trained/`.

## 2026-04 and earlier

Original commit-probability experiments. See git log for finer history.

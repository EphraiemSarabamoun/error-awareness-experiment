# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a research experiment measuring **post-hoc error awareness** in language models. It tests whether models implicitly "know" a statement is wrong by measuring the probability they assign to a period token (".") when asked to commit to a statement. Higher P(".") = more willing to commit = believes it's correct.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Generate datasets (creates JSONL files in dataset/)
python dataset/generate_arithmetic.py
python dataset/generate_capitals.py
python dataset/generate_currency.py
python dataset/generate_language.py

# Run experiment for a single model
python experiments/run_commit_probability.py --model Qwen/Qwen2.5-14B --batch_size 16

# Run experiment across all models (sequential, resumes by default)
python experiments/run_all_models.py

# Re-run all models with --overwrite (fresh results after dataset changes)
python experiments/run_all_models_fresh.py

# Run Gemma model family sweep only
python experiments/run_gemma_sweep.py

# Analyze commit probability results and generate plots
python analysis/analyze_results.py

# Extract top-k token distributions for microexpression analysis
python experiments/run_token_distribution.py --model Qwen/Qwen2.5-14B --top_k 50

# Analyze microexpressions (find most discriminative tokens)
python analysis/analyze_microexpressions.py
```

## Architecture

The pipeline has three stages: **dataset generation** → **experiment** → **analysis**.

### Dataset Generation (`dataset/generate_*.py`)
Each script produces a `*_dataset.jsonl` file with `{"statement": ..., "correct": true/false, ...}` records. Arithmetic datasets also include `operation` and `error_magnitude` fields. All generators use `SEED = 42` for reproducibility.

### Experiment (`experiments/run_commit_probability.py`)
The core script. Loads a HuggingFace causal LM, wraps each statement in `PROMPT_TEMPLATE`, does a single forward pass (no generation), and extracts P(".") from the next-token distribution via log-softmax. Uses left-padding for correct batched inference. Supports resume (appends to existing JSONL) and OOM fallback (drops to batch_size=1). Results go to `results/commit_probabilities_{model_label}.jsonl`.

The `run_all_models*.py` and `run_gemma_sweep.py` scripts are thin wrappers that call `run_commit_probability.py` via subprocess for each model in sequence. **Each wrapper has its own hardcoded model list** — `run_all_models.py` has 5 models, `run_all_models_fresh.py` has 10, `run_gemma_sweep.py` has 4.

### Token Distribution Extraction (`experiments/run_token_distribution.py`)
Variant of the core experiment that saves the top-k (default 50) most probable next tokens per example instead of just P("."). Outputs to `results/distributions/token_dist_{model_label}.jsonl`. Each record includes parallel arrays: `top_token_ids`, `top_token_strs`, `top_probs`, `top_logprobs`.

### Analysis (`analysis/analyze_results.py`)
Auto-discovers result files by globbing `results/commit_probabilities_*.jsonl`. Splits arithmetic into per-operation datasets (addition/subtraction/multiplication) **at analysis time, not dataset time** — the raw arithmetic dataset has all three operations mixed together. Computes summary statistics (Cohen's d, Welch's t-test, Mann-Whitney U), and generates per-model plots (histogram, boxplot, violin, error magnitude scatter) and cross-model comparison plots. Outputs to `plots/`.

### Microexpression Analysis (`analysis/analyze_microexpressions.py`)
Auto-discovers from `results/distributions/token_dist_*.jsonl`. Computes per-token discriminative metrics (Cohen's d, mean difference, frequency shift) to find tokens whose probability shifts most between correct and incorrect statements. Generates ranked tables, per-model bar charts, per-token distribution histograms, per-model CSVs, and cross-model heatmaps. Outputs to `plots/microexpressions/`.

## Key Design Decisions

- **Base models preferred over instruct models** — the goal is measuring implicit knowledge, not instruction-following behavior.
- **No token generation** — only a single forward pass extracts the next-token distribution. The model never actually produces output.
- **Model label derivation** — `model_id_to_label()` converts HuggingFace IDs (e.g., `Qwen/Qwen2.5-14B`) to filesystem-safe labels used in result filenames and plot directories.

## Gotchas

- **Dual DATASET_REGISTRY**: Both `run_commit_probability.py` and `run_token_distribution.py` have their own `DATASET_REGISTRY` dict. New datasets must be registered in both.
- **Dual PROMPT_TEMPLATE**: The prompt template `"Finish the statement by writing only a period.\n\n{statement}"` is hardcoded in both experiment scripts. Changes must be made in both.
- **Positional resume**: Resume works by counting lines in the output file and skipping that many examples. If the dataset changes (reordered, added, removed), partial results become misaligned — use `--overwrite` after dataset changes.
- **Analysis auto-discovery**: Analysis scripts find results by glob pattern (`commit_probabilities_*.jsonl`, `token_dist_*.jsonl`), so the filename convention matters. The `model_label` in filenames comes from `model_id_to_label()`.

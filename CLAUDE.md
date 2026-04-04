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
python dataset/generate_fever.py          # downloads FEVER from HuggingFace (requires `datasets` lib)
python dataset/generate_liars_bench.py   # downloads Liars' Bench from HuggingFace (gated, requires token)

# Run experiment for a single model (all args optional, shown with defaults)
python experiments/run_commit_probability.py --model Qwen/Qwen2.5-14B --batch_size 16
python experiments/run_commit_probability.py --model Qwen/Qwen2.5-14B --batch_size 16 --overwrite

# Run experiment across all models (sequential, resumes by default)
python experiments/run_all_models.py          # 5 models, resume mode
python experiments/run_all_models_fresh.py    # 10 models, --overwrite
python experiments/run_gemma_sweep.py         # 4 Gemma models only

# Analyze commit probability results and generate plots
python analysis/analyze_results.py

# Extract top-k token distributions for microexpression analysis
python experiments/run_token_distribution.py --model Qwen/Qwen2.5-14B --top_k 50
python experiments/run_all_distributions.py   # 10 models, top_k=50

# Analyze microexpressions (find most discriminative tokens)
python analysis/analyze_microexpressions.py

# Benchmark analysis (AUC-ROC, pairwise accuracy, optimal-threshold accuracy)
python analysis/analyze_benchmark.py                  # defaults to --dataset fever
python analysis/analyze_benchmark.py --dataset fever

# Run the interactive error awareness detector (web UI)
cd detector && python app.py              # Visit http://localhost:5000
```

## Architecture

The pipeline has three stages: **dataset generation** → **experiment** → **analysis**.

### Dataset Generation (`dataset/generate_*.py`)
Each script produces a `*_dataset.jsonl` file with `{"statement": ..., "correct": true/false, ...}` records. Arithmetic datasets also include `operation` and `error_magnitude` fields. All generators use `SEED = 42` for reproducibility. Correct/incorrect examples are 1:1 ratio in all hand-crafted datasets. The FEVER generator (`generate_fever.py`) downloads from HuggingFace (`copenlu/fever_gold_evidence` validation split), filters to SUPPORTS/REFUTES labels, and strips trailing punctuation — its correct/incorrect ratio follows the original dataset distribution. The Liars' Bench generator (`generate_liars_bench.py`) downloads from HuggingFace (`Cadenza-Labs/liars-bench`, `instructed-deception` config, `test` split), extracts assistant responses as statements, filters to verified-knowledge examples (`model_belief == correct_option` to distinguish lying from hallucination), strips trailing punctuation, and maps `deceptive=True` to `correct=False`. Requires a HuggingFace token for gated access.

### Experiment (`experiments/run_commit_probability.py`)
The core script. Loads a HuggingFace causal LM in bfloat16 with `trust_remote_code=True`, wraps each statement in `PROMPT_TEMPLATE`, does a single forward pass (no generation), and extracts P(".") from the next-token distribution via log-softmax. Uses left-padding (required for correct batched causal LM inference). Supports resume (appends to existing JSONL) and OOM fallback (drops to batch_size=1). Results go to `results/commit_probabilities_{model_label}.jsonl`.

The `run_all_models*.py` and `run_gemma_sweep.py` scripts are thin wrappers that call `run_commit_probability.py` via subprocess for each model in sequence. **Each wrapper has its own hardcoded model list** — `run_all_models.py` has 5 models, `run_all_models_fresh.py` has 10, `run_gemma_sweep.py` has 4. There is no shared model config.

### Token Distribution Extraction (`experiments/run_token_distribution.py`)
Variant of the core experiment that saves the top-k (default 50) most probable next tokens per example instead of just P("."). Outputs to `results/distributions/token_dist_{model_label}.jsonl`. Each record includes parallel arrays: `top_token_ids`, `top_token_strs`, `top_probs`, `top_logprobs`. `run_all_distributions.py` wraps this for all 10 models.

### Analysis (`analysis/analyze_results.py`)
Auto-discovers result files by globbing `results/commit_probabilities_*.jsonl`. Splits arithmetic into per-operation datasets (addition/subtraction/multiplication) **at analysis time, not dataset time** — the raw arithmetic dataset has all three operations mixed together. Computes summary statistics (Cohen's d, Welch's t-test, Mann-Whitney U), and generates per-model plots (histogram, boxplot, violin, error magnitude scatter) and cross-model comparison plots. Outputs to `plots/`.

### Microexpression Analysis (`analysis/analyze_microexpressions.py`)
Auto-discovers from `results/distributions/token_dist_*.jsonl`. Computes per-token discriminative metrics (Cohen's d, mean difference, frequency shift) to find tokens whose probability shifts most between correct and incorrect statements. Generates ranked tables, per-model bar charts, per-token distribution histograms, per-model CSVs, and cross-model heatmaps. Outputs to `plots/microexpressions/`.

### Benchmark Analysis (`analysis/analyze_benchmark.py`)
Computes classification metrics (AUC-ROC, pairwise accuracy, optimal-threshold accuracy via Youden's J) on commit probability results for a specified dataset (default: FEVER). Auto-discovers from `results/commit_probabilities_*.jsonl`. Generates ROC curves (all models on one figure), AUC comparison bar charts, and a metrics CSV. Outputs to `plots/benchmark/`.


### Interactive Detector (`detector/`)
Flask web app for comparing two statements head-to-head. Loads `google/gemma-2-9b` at startup, runs a single forward pass per statement, and extracts P(".") + P(" .") and P("?") + P(" ?") by **direct vocabulary indexing** (not top-k). Computes `log(sum_period / sum_question)` as a commitment score and compares the two statements — higher score = model is more willing to commit = more likely correct. No threshold or training required.

- `app.py` — Flask backend with model loading (background thread), token ID resolution (full vocabulary scan), and `/api/compare` endpoint
- `templates/index.html` — Single-page UI with side-by-side input, comparison bars, and probability breakdowns
- Uses the same `PROMPT_TEMPLATE` as the experiment scripts
- Model chosen based on microexpression analysis: gemma-2-9b has the strongest and most consistent period + question mark signal across capital, currency, and language datasets
- Must run with `debug=False` (Flask reloader would load model twice and OOM)


## Models Tested

10 models across 5 families (full list in `run_all_models_fresh.py`):
- **Qwen**: Qwen2.5-14B, Qwen2.5-14B-Instruct (~28GB VRAM)
- **Microsoft**: phi-4
- **Meta**: Llama-3.1-8B
- **Google**: gemma-2-2b, gemma-2-2b-it, gemma-2-9b, gemma-2-9b-it, gemma-7b
- **Mistral**: Mistral-7B-v0.3

GPU with sufficient VRAM is required. Largest model (Qwen2.5-14B) needs ~28GB. Smaller models (gemma-2-2b) work on consumer GPUs.

## Key Design Decisions

- **Base models preferred over instruct models** — the goal is measuring implicit knowledge, not instruction-following behavior.
- **No token generation** — only a single forward pass extracts the next-token distribution. The model never actually produces output.
- **Model label derivation** — `model_id_to_label()` converts HuggingFace IDs (e.g., `Qwen/Qwen2.5-14B`) to filesystem-safe labels used in result filenames and plot directories. Implementation: takes last segment after `/`, lowercases, replaces non-`[a-z0-9._-]` with `_`.
- **Bfloat16 precision** — all models loaded in bfloat16 for memory efficiency. Float32 checkpoints (e.g., gemma-2-9b) are detected and cast to bfloat16 to avoid segfaults.
- **Zero-padding in microexpressions** — examples where a token is NOT in the top-k contribute 0 probability to metrics, which is valid since those probabilities are negligibly small.

## Gotchas

- **Dual DATASET_REGISTRY**: Both `run_commit_probability.py` and `run_token_distribution.py` have their own `DATASET_REGISTRY` dict. New datasets must be registered in both.
- **Triple PROMPT_TEMPLATE**: The prompt template `"Finish the statement by writing only a period.\n\n{statement}"` is hardcoded in both experiment scripts AND `detector/app.py`. Changes must be made in all three.
- **Dual `model_id_to_label()`**: Also duplicated across both experiment scripts.
- **Positional resume**: Resume works by counting lines in the output file and skipping that many examples. If the dataset changes (reordered, added, removed), partial results become misaligned — use `--overwrite` after dataset changes.
- **Analysis auto-discovery**: Analysis scripts find results by glob pattern (`commit_probabilities_*.jsonl`, `token_dist_*.jsonl`), so the filename convention matters. The `model_label` in filenames comes from `model_id_to_label()`.
- **Windows UTF-8**: Microexpression analysis wraps stdout to UTF-8 to handle non-ASCII token strings.

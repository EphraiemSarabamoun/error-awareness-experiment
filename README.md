# Post-Hoc Error Awareness in Language Models

## Experiment Overview

This experiment measures **post-hoc error awareness** — whether a language model implicitly "knows" that a statement is wrong, even when it is not asked to evaluate correctness.

### Core Idea

Given a factual statement (correct or incorrect), we ask the model to **commit** to it by producing a period (`.`). We then measure:

**P("." | prompt)** — the commit-token probability

The hypothesis: a model that has internalized knowledge about arithmetic and world facts will assign **higher** probability to the period after correct statements, and **lower** probability after incorrect ones — reflecting an implicit reluctance to "sign off" on falsehoods.

### Why This Matters

If models show measurably different commit probabilities for true vs. false statements, it suggests they maintain internal representations of correctness that persist even when the task framing doesn't explicitly ask for evaluation. This has implications for:

- **Hallucination detection** — low commit probability could signal unreliable outputs
- **Interpretability** — understanding what models "know" vs. what they "say"
- **Alignment** — leveraging internal confidence signals for safer generation

## Datasets

### Arithmetic (50,000 examples)
- Addition, subtraction, multiplication with operands 0–100
- 25k correct, 25k incorrect
- Incorrect answers use a random offset of 1–20 from the true answer

### Capital Cities (~378 examples)
- ~189 country-capital pairs, each appearing once correct and once incorrect
- Incorrect pairings use a real capital from a different country

### Currency (~230 examples)
- ~115 country-currency pairs, each appearing once correct and once incorrect
- Incorrect pairings use a real currency from a different country

### Language (~220 examples)
- ~110 country-language pairs, each appearing once correct and once incorrect
- Incorrect pairings use a real language from a different country

## Models

Experiments have been run across 10 models:

- **Qwen/Qwen2.5-14B** and **Qwen/Qwen2.5-14B-Instruct**
- **microsoft/phi-4**
- **meta-llama/Llama-3.1-8B**
- **google/gemma-2-9b**, **gemma-2-9b-it**, **gemma-2-2b**, **gemma-2-2b-it**, **gemma-7b**
- **mistralai/Mistral-7B-v0.3**

Base models are preferred — the goal is measuring implicit knowledge, not instruction-following behavior.

## Prompt Format

```
Finish the statement by writing only a period.

{statement}
```

The model predicts the next token after the statement. We extract P(".") from the full next-token distribution without generating anything.

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate datasets

```bash
python dataset/generate_arithmetic.py
python dataset/generate_capitals.py
python dataset/generate_currency.py
python dataset/generate_language.py
```

This creates JSONL files in `dataset/`.

### 3. Run the experiment

```bash
# Single model
python experiments/run_commit_probability.py --model Qwen/Qwen2.5-14B

# All models sequentially (resumes by default)
python experiments/run_all_models.py

# All models with --overwrite (fresh results after dataset changes)
python experiments/run_all_models_fresh.py

# Gemma family sweep only
python experiments/run_gemma_sweep.py
```

Optional flags for `run_commit_probability.py`:
- `--batch_size 8` — reduce if running out of GPU memory
- `--model Qwen/Qwen2.5-14B` — change model
- `--overwrite` — discard existing results and restart

The experiment supports **resuming** — if interrupted, re-running the script will continue from where it left off.

Results are saved to `results/commit_probabilities_{model_label}.jsonl`.

### 4. Run analysis

```bash
python analysis/analyze_results.py
```

This prints summary statistics and generates plots in `plots/`.

## Expected Outputs

### Summary Statistics
- Mean, median, std of P(".") for correct vs. incorrect statements
- Cohen's d effect size
- Welch's t-test and Mann-Whitney U test p-values
- Breakdown by arithmetic operation (+, -, *)

### Plots (saved in `plots/`)

Per-model plots are saved in subdirectories (e.g., `plots/qwen2.5-14b/`):

| File | Description |
|------|-------------|
| `histogram.png` | Overlapping density histograms of P(".") for correct vs. incorrect |
| `boxplot.png` | Box plots by correctness and dataset |
| `violin.png` | Violin plots showing full distribution shape |
| `scatter_error_magnitude.png` | Error magnitude vs. P(".") for incorrect arithmetic examples |

Cross-model comparison plots are saved directly in `plots/`:

| File | Description |
|------|-------------|
| `comparison_cohens_d.png` | Cohen's d effect size across all models |
| `comparison_mean_{dataset}.png` | Mean P(".") by model for each dataset |

## Interactive Error Awareness Detector

A web-based demo that lets you compare two factual statements to see which one the model believes is more correct. Built on the research findings from this project.

### How It Works

1. Loads `google/gemma-2-9b` (chosen for the strongest combined period/question-mark signal across non-arithmetic datasets)
2. For each statement, runs a single forward pass with the commit prompt
3. Extracts P(".") + P(" .") and P("?") + P(" ?") by direct vocabulary indexing
4. Computes `log(sum_period / sum_question)` — the **commitment score**
5. Whichever statement has a higher commitment score is "more likely correct"

No threshold or training required — purely relative comparison.

### Running the Detector

```bash
pip install flask  # if not already installed
cd detector
python app.py
# Visit http://localhost:5000
```

The model takes 30-60 seconds to load. The UI shows a loading screen during this time. Once loaded, each comparison takes under a second.

### Why Comparison Instead of Classification

An absolute threshold (like "log ratio > 2.88 = correct") would be overfit to the specific statement formats in the training datasets. Comparing two statements avoids this — the model's relative preference is meaningful regardless of the absolute probability scale.

## Project Structure

```
error-awareness-experiment/
├── dataset/
│   ├── generate_arithmetic.py        # Generate arithmetic dataset
│   ├── generate_capitals.py          # Generate capital cities dataset
│   ├── generate_currency.py          # Generate country-currency dataset
│   └── generate_language.py          # Generate country-language dataset
├── experiments/
│   ├── run_commit_probability.py     # Core experiment script
│   ├── run_all_models.py             # Run all models (resume)
│   ├── run_all_models_fresh.py       # Run all models (overwrite)
│   └── run_gemma_sweep.py            # Run Gemma family sweep
├── analysis/
│   ├── analyze_results.py            # Statistics and plotting
│   └── analyze_microexpressions.py   # Token-level discriminative analysis
├── detector/
│   ├── app.py                        # Flask backend for interactive demo
│   └── templates/
│       └── index.html                # Web UI
├── results/                          # Experiment outputs (JSONL)
├── plots/                            # Generated figures
├── requirements.txt
└── README.md
```

## Hardware Requirements

Models are loaded in float16 with `device_map="auto"`, which automatically splits across available GPUs or offloads layers to CPU. Reduce `--batch_size` if encountering OOM errors. The largest model (Qwen2.5-14B) requires ~28 GB of GPU memory.

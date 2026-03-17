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

### Capital Cities (1,000 examples)
- ~200 country-capital pairs
- 500 correct, 500 incorrect
- Incorrect pairings use a real capital from a different country

## Model

**Qwen/Qwen2.5-14B** (base model, not Instruct)

The base model is used intentionally — we want to measure the model's implicit knowledge, not its instruction-following behavior.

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
```

This creates `dataset/arithmetic_dataset.jsonl` and `dataset/capital_dataset.jsonl`.

### 3. Run the experiment

```bash
python experiments/run_commit_probability.py
```

Optional flags:
- `--batch_size 8` — reduce if running out of GPU memory
- `--model Qwen/Qwen2.5-14B` — change model
- `--overwrite` — discard existing results and restart

The experiment supports **resuming** — if interrupted, re-running the script will continue from where it left off.

Results are saved to `results/commit_probabilities.jsonl`.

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
| File | Description |
|------|-------------|
| `histogram_commit_prob.png` | Overlapping density histograms of P(".") for correct vs. incorrect |
| `boxplot_commit_prob.png` | Box plots by correctness and dataset |
| `violin_commit_prob.png` | Violin plots showing full distribution shape |
| `scatter_error_magnitude.png` | Error magnitude vs. P(".") for incorrect arithmetic examples |

## Project Structure

```
error-awareness-experiment/
├── dataset/
│   ├── generate_arithmetic.py      # Generate arithmetic dataset
│   └── generate_capitals.py        # Generate capital cities dataset
├── experiments/
│   └── run_commit_probability.py   # Main experiment script
├── analysis/
│   └── analyze_results.py          # Statistics and plotting
├── results/                        # Experiment outputs (JSONL)
├── plots/                          # Generated figures
├── requirements.txt
└── README.md
```

## Hardware Requirements

Qwen2.5-14B in float16 requires ~28 GB of GPU memory. With `device_map="auto"`, the model will automatically split across available GPUs or offload layers to CPU if needed. Reduce `--batch_size` if encountering OOM errors.

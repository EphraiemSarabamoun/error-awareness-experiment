# error-awareness-experiment, explained for a human

A historical collection of experiments on whether a language model's next-token probabilities reveal that a statement is wrong. The repository contains dataset builders, reusable extraction/classification code, dated experimental branches, and a small two-statement comparison UI.

## How it flows

Dataset scripts produce labeled statements. Extraction scripts ask the model to continue each statement and store its next-token probabilities. Classifier analysis selects useful token probabilities and evaluates correctness prediction or transfer across datasets. Baseline scripts instead inspect punctuation commitment or explicit True/False answer probabilities. Dated experiment folders vary the training dataset, scoring method, or honesty instruction.

```mermaid
flowchart TD
  A[Labeled statements] --> B[Model forward pass]
  B --> C[Cached next-token probabilities]
  C --> D[Select features and train correctness classifier]
  C --> E[Punctuation and True-False baselines]
  D --> F[Within-dataset and transfer evaluation]
  E --> F
  F --> G[Tables, figures, and experiment reports]
  H[Two statements in detector UI] --> I[Relative punctuation-score comparison]
```

## Where to look

| File or folder | What it does |
| --- | --- |
| `dataset/` | Generators for arithmetic, factual, and benchmark statement sets. |
| `scripts/extract_distributions.py` | Cache top-k next-token probabilities for labeled inputs. |
| `analysis/classify_tokens.py` | Token feature selection, classifier evaluation, and transfer comparisons. |
| `scripts/train_classifiers.py` | Fit and save classifiers for later reuse. |
| `scripts/run_ptrue_claim.py; scripts/run_ptrue_mmlu.py` | Explicit self-evaluation probability baselines. |
| `experiments/` | Dated studies with their own runners, analyses, and assumptions. |
| `experiments/20260506_lying_prompt/scripts/run_v2.py` | Matched honest/lying prompts with both token-distribution and P(True) probes. |
| `detector/app.py` | Flask UI comparing two statements using a period/question-mark probability ratio. |

## Results and failure paths

Extraction and experiment runners persist JSONL caches; analyses produce classifier artifacts, CSV/JSON metrics, and figures. The detector loads its model in the background and rejects comparisons until ready; it requires both statements. The detector gives a relative score, not a trained truth threshold. The dated scripts do not all use the same input paths or statistical procedure, so trace a result back to its generating script before comparing studies.

## A useful reading order

Start with `scripts/extract_distributions.py` and `analysis/classify_tokens.py`. Then choose a dated experiment and read its runner and analysis together. Read `detector/app.py` separately for the interactive demonstration.

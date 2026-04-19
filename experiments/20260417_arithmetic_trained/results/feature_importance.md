# Feature-importance overlap (top-10 by |Cohen's d|)

Jaccard similarity of top-10 feature sets across training distributions, per model. Low Jaccard = the classifier picks different surface tokens on different datasets → the 'error-awareness' signal is dataset-specific, not model-level.

| Model | FEVER vs arithmetic | FEVER vs MMLU | arithmetic vs MMLU |
|---|---:|---:|---:|
| gemma-2-2b | 0.00 | 0.00 | 0.05 |
| gemma-2-2b-it | 0.11 | 0.00 | 0.00 |
| gemma-2-9b | 0.00 | 0.00 | 0.05 |
| gemma-2-9b-it | 0.00 | 0.11 | 0.05 |
| gemma-3-27b-it | 0.18 | 0.11 | 0.18 |
| gemma-7b | 0.05 | 0.05 | 0.18 |
| llama-3.1-8b | 0.18 | 0.05 | 0.11 |
| mistral-7b-v0.3 | 0.00 | 0.00 | 0.18 |
| phi-4 | 0.05 | 0.18 | 0.11 |
| qwen2.5-14b | 0.11 | 0.11 | 0.25 |
| qwen2.5-14b-instruct | 0.18 | 0.11 | 0.18 |

# P(?) Alpaca-calibrated TPR@FPR

Single-feature score: sum of P(token) for tokens stripping to `?`.
Direction: high score = high error.
**Degeneracy filtering applied:** cells flagged degenerate when
the calibration threshold collapses to a tie (Alpaca-FPR > 2x target,
or no valid on-domain operating point at FPR<=target). Means below
are over non-degenerate cells with cell counts noted.

## Alpaca-calibrated — mean TPR over non-degenerate cells

| Dataset | mean AUC | non-deg n | TPR@1% | TPR@5% | TPR@10% | TPR@20% |
|---|---:|---:|---:|---:|---:|---:|
| arithmetic | 0.671 | 10 | 0.000 | 0.264 | 0.566 | 0.727 |
| capital | 0.906 | 10 | 0.000 | 0.470 | 0.721 | 0.949 |
| currency | 0.822 | 10 | 0.000 | 0.417 | 0.619 | 0.755 |
| language | 0.965 | 10 | 0.000 | 0.749 | 0.940 | 0.995 |
| fever | 0.655 | 10 | 0.000 | 0.111 | 0.331 | 0.575 |
| liars_bench | 0.589 | 10 | 0.001 | 0.012 | 0.028 | 0.061 |
| truthfulqa | 0.587 | 10 | 0.001 | 0.072 | 0.258 | 0.532 |
| mmlu_math | 0.533 | 10 | 0.001 | 0.101 | 0.240 | 0.429 |

## On-domain calibrated — mean TPR over non-degenerate cells

| Dataset | non-deg @ 1% / 5% / 10% / 20% | TPR@1% | TPR@5% | TPR@10% | TPR@20% |
|---|---|---:|---:|---:|---:|
| arithmetic | 10/10/10/10 | 0.200 | 0.320 | 0.406 | 0.515 |
| capital | 10/10/10/10 | 0.607 | 0.838 | 0.861 | 0.886 |
| currency | 9/10/10/10 | 0.212 | 0.528 | 0.603 | 0.708 |
| language | 9/10/10/10 | 0.594 | 0.862 | 0.933 | 0.961 |
| fever | 11/11/11/11 | 0.049 | 0.172 | 0.280 | 0.432 |
| liars_bench | 11/11/11/11 | 0.091 | 0.191 | 0.247 | 0.299 |
| truthfulqa | 11/11/11/11 | 0.025 | 0.107 | 0.180 | 0.312 |
| mmlu_math | 11/11/11/11 | 0.012 | 0.068 | 0.126 | 0.238 |

## Per-cell Alpaca-calibrated TPR at FPR=5%

`*` marks degenerate cells (calibration threshold tied at zero).

| model | arithmetic | capital | currency | language | fever | liars_bench | truthfulqa | mmlu_math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gemma-2-2b | 0.10 | 0.04 | 0.01 | 0.61 | 0.12 | 0.01 | 0.08 | 0.01 |
| gemma-2-2b-it | 0.46 | 0.46 | 0.29 | 0.70 | 0.18 | 0.03 | 0.10 | 0.27 |
| gemma-2-9b | 0.90 | 0.97 | 0.93 | 0.99 | 0.06 | 0.01 | 0.06 | 0.02 |
| gemma-2-9b-it | 0.12 | 0.96 | 0.88 | 0.98 | 0.12 | 0.01 | 0.11 | 0.19 |
| gemma-3-27b-it | 0.53 | 0.82 | 0.94 | 0.88 | 0.11 | 0.02 | 0.03 | 0.06 |
| gemma-7b | 0.01 | 0.03 | 0.00 | 0.07 | 0.18 | 0.01 | 0.09 | 0.08 |
| llama-3.1-8b | 0.30 | 0.82 | 0.12 | 0.95 | 0.12 | 0.01 | 0.10 | 0.21 |
| mistral-7b-v0.3 | 0.04 | 0.37 | 0.49 | 0.96 | 0.12 | 0.01 | 0.07 | 0.04 |
| phi-4 | 0.17 | 0.01 | 0.00 | 0.41 | 0.07 | 0.01 | 0.05 | 0.06 |
| qwen2.5-14b | 0.01 | 0.22 | 0.51 | 0.93 | 0.04 | 0.00 | 0.04 | 0.08 |
| qwen2.5-14b-instruct | 1.00* | 1.00* | 1.00* | 1.00* | 1.00* | 1.00* | 1.00* | 1.00* |

## Diagnostic: P(?) zero-fraction on Alpaca per model

High zero-fraction means the model rarely emits `?` in its top-50 distribution
on Alpaca instructions. This drives Alpaca-calibration degeneracy at low FPRs.

| model | P(?)=0 fraction on Alpaca |
|---|---:|
| gemma-2-2b | 0.295 |
| gemma-2-2b-it | 0.517 |
| gemma-2-9b | 0.414 |
| gemma-2-9b-it | 0.469 |
| gemma-3-27b-it | 0.269 |
| gemma-7b | 0.565 |
| llama-3.1-8b | 0.513 |
| mistral-7b-v0.3 | 0.593 |
| phi-4 | 0.838 |
| qwen2.5-14b | 0.620 |
| qwen2.5-14b-instruct | 0.956 |

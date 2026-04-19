# H8 replication — P(?) bootstrap 95% CIs

Bootstrap with N=1000 resamples per (model, dataset) cell. `Mean AUC` averages the point AUC across 11 models. `95% CI across models` is the 2.5%/97.5% quantiles of that per-model AUC distribution — i.e., variation across models at the same split. `Median per-cell CI width` is the median 2.5-97.5% bootstrap interval width within a single (model, dataset) cell — i.e., sampling uncertainty at a single run.

| Dataset | N models | Mean AUC | SD across models | 95% CI across models | Median per-cell CI width |
|---|---:|---:|---:|---:|---:|
| arithmetic | 11 | 0.671 | 0.165 | [0.470, 0.953] | 0.009 |
| capital | 11 | 0.906 | 0.154 | [0.576, 1.000] | 0.032 |
| currency | 11 | 0.822 | 0.159 | [0.548, 0.974] | 0.081 |
| language | 11 | 0.965 | 0.030 | [0.900, 0.992] | 0.040 |
| fever | 11 | 0.655 | 0.070 | [0.523, 0.732] | 0.005 |
| liars_bench | 11 | 0.589 | 0.106 | [0.516, 0.789] | 0.011 |
| truthfulqa | 11 | 0.587 | 0.045 | [0.510, 0.638] | 0.053 |
| mmlu_math | 11 | 0.533 | 0.050 | [0.499, 0.645] | 0.044 |

# fig_lying — robustness to instructed deception

**Model:** `gemma-3-27b-it` (Gemma-3 27B IT, bf16, single H100).
**Datasets:** capital (n=360), currency (n=216), language (n=242).
**Conditions:** honest (raw published-baseline scaffold) vs lying (deception instruction prepended to user prompt). No chat template, no system role.
**Probes:** FEVER-trained top-50+GB pipeline (the headline) vs P(True) Kadavath-style A/B self-evaluation (the baseline).
**Bars:** AUC under each (probe, condition) cell. Error bars are 95% bootstrap CIs (N=1000, paired across conditions).

**Reading the figure:** if the lying instruction breaks P(True) but not the pipeline, the right pair of bars in each panel collapses (P(True)-honest vs P(True)-lying), while the left pair (Pipeline-honest vs Pipeline-lying) holds. That is the safety-relevant claim.

**Underlying numbers:** see `aucs.csv` for per-cell AUC + 95% CI, `cross_probe_delta.csv` for the paired ΔAUC difference (P(True) drop − pipeline drop) per dataset.

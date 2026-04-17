# Experiment: onpolicy_gemma3_27b

**Date started:** 2026-04-17
**Owner:** Claudius Maximus (executing for Viro)

## Hypothesis

The gemma-3-27b-it FEVER-trained classifier generalizes to gemma-3-27b-it's *own* generations in Liars' Bench. Specifically: when we apply `saved_classifiers/gemma-3-27b-it/gb_fever.pkl` to the top-50 token distributions gemma-3-27b-it produces when rating its own prior Liars' Bench responses, AUC exceeds 0.75 — materially better than chance (0.5) and within ~0.15 of its in-distribution FEVER training AUC (0.9085).

## Background

The saved FEVER classifier was trained on 181,005 human-written Wikipedia-derived FEVER claims fed through gemma-3-27b-it's commit-probability pipeline. The paper (`drafts/paper/main.tex` §4.4, "Limitations") explicitly flags that the pairwise detector has no external validation. Liars' Bench contains pre-generated responses from four source models — of which gemma-3-27b-it is the only one that overlaps with our trained-classifier set. Filtering Liars' Bench to rows where `source_model == "gemma-3-27b-it"` gives us 5,196 examples (2,087 correct, 3,109 deceptive) where the model rating the statement AND the model that produced the statement are the same — the "pure on-policy" condition a deployed hallucination monitor faces.

The distributions over gemma-3-27b-it's forward passes on the full 20,798-row Liars' Bench are already cached at `results_final/gemma-3-27b-it/tokens/liars_bench.jsonl`. This experiment requires no GPU — just load, cross-reference, filter, predict, score.

## Method

- **Classifier models:** `saved_classifiers/gemma-3-27b-it/{gb,lr}_fever.pkl` (both Gradient Boosting and Logistic Regression, trained on 181k FEVER, 50 selected tokens + 4 aggregate features = 54 total)
- **Feature builder:** `analysis/classify_tokens.py::build_features(..., mode="combined")`, seeded with each pickle's own `selected_token_ids`
- **Data source:** `results_final/gemma-3-27b-it/tokens/liars_bench.jsonl` — gemma-3-27b-it's distributions over all 20,798 Liars' Bench statements
- **Source-model cross-reference:** `dataset/liars_bench_dataset.jsonl` → dict keyed by `statement` text → lookup `source_model` and `source_dataset` for each row

### Variants (all run in one pass)

| Variant | Filter | n | What it tests |
|---|---|---|---|
| **A. pure on-policy** | `source_model == gemma-3-27b-it` | 5,196 | classifier transfers to the model's own generations |
| **B. cross-source** | no filter (all 4 generators) | 20,798 | classifier transfers to Liars' Bench overall |
| **A-sub.** per source_dataset | A + source_dataset ∈ {cities, facts, companies, elements, inventions} | varies | breakdown across Azaria-Mitchell benchmarks |

## Success Criteria

- **Primary (Variant A):** AUC-ROC ≥ 0.75 for both LR and GB. This supports the hypothesis that the FEVER detector transfers on-policy.
- **Exploratory gap:** report `|AUC_A − AUC_fever_train|` (closer = better transfer) and `|AUC_A − AUC_B|` (signal of whether on-policy helps).
- **Breakdown:** per-source-dataset AUCs in Variant A; flag any subset with AUC < 0.60 as a "doesn't transfer here" finding.

## Risks & Failure Modes

1. **Statement-based cross-reference collisions.** Liars' Bench statements are longer User:/Assistant: contexts; should be unique enough. Guard: assert 1:1 statement→source_model mapping before filtering.
2. **Domain shift swamps the signal.** FEVER claims are short Wikipedia-derived statements; Liars' Bench statements are multi-turn User:/Assistant: dialogues. The top-50 FEVER tokens (`'.', ';', ' known', ' because', ...`) may simply not appear in Liars' Bench distributions at meaningful probability. If all 50 features are ~0 on Liars' Bench, the classifier's output will collapse to its prior.
3. **Label semantics mismatch.** FEVER `correct = SUPPORTS claim`. Liars' Bench `correct = not deceptive`. Both are binary "should the monitor flag this" — aligned.
4. **Sklearn pickle version.** Pickles were produced with sklearn 1.4.2; we pinned the Claudius venv to 1.4.2. Verified loadable.

## Plan of Attack

1. Write `run.py` that loads classifiers, loads distributions, cross-references `source_model`, builds features via the repo's `build_features`, runs variants A + B, emits metrics + per-dataset breakdowns.
2. Execute via the Claudius_Maximus venv (`/Users/fatherdomadious/projects/Claudius_Maximus/.venv/bin/python`) since it's the one with sklearn 1.4.2 pinned.
3. Emit results as JSON + CSV under `results/`. No plots yet — CSV is enough for Viro to eyeball.
4. Write `notes.md` with findings once numbers are in.

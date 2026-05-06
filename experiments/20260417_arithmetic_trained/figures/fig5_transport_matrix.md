# fig5_transport_matrix.png — Cross-format transport heatmap (2×8)

**What it shows.** Mean AUC of the top-50 + gradient-boosted classifier across 11 models, organized as a heatmap. Rows = training distribution. Columns = evaluation distribution. Cell value = mean AUC over models for which that (train, eval) pair was run.

- Row 1 (top): **train=FEVER**, the primary finding. AUC 0.82–0.91 inside the simple-declarative claim family (capital, currency, language); 0.71 on arithmetic; 0.91 on FEVER (in-distribution, 5-fold CV); 0.51–0.54 on QA and dialogue (MMLU, TruthfulQA, Liars' Bench).
- Row 2 (bottom): **train=arithmetic**, retained for completeness. Bimodal across cross-format cells (per-model audit). FEVER cell is empty — arith→FEVER never run.
- Black border = in-distribution diagonal: (FEVER, FEVER) and (arithmetic, arithmetic).

**What it omits, and why.** A previous version of this figure included a third row, train=MMLU. That row was dropped on 2026-05-05 because (a) it was bimodal across cross-format cells (~half the models above 0.5, half below, with similar magnitude), and (b) feature-importance audit showed the MMLU-trained classifier selects MCQ-format tokens (`\n\n`, `:`, `.`, digits) rather than error-awareness tokens. The cross-format means hide the sign instability, so it does not represent transport.

**Axes / units.** Both axes are categorical. Cell color uses a diverging RdBu colormap with `TwoSlopeNorm(vmin=0.2, vcenter=0.5, vmax=1.0)` — red below chance (0.5), white near chance, blue above. Cell text is the AUC value (or "—" for cells not run).

**Source data.**
- `experiments/20260417_arithmetic_trained/results/arithmetic_trained.csv` — arithmetic-trained AUC on arithmetic, capital, currency, language
- `experiments/20260417_arithmetic_trained/results/transfer_mmlu.csv` — arithmetic-trained → MMLU
- `experiments/20260417_arithmetic_trained/results/transfer_truthfulqa_liars.json` — arithmetic-trained → TruthfulQA, Liars' Bench
- `experiments/20260417_arithmetic_trained/results/fever_transport.json` — FEVER-trained → all cross-format targets
- The (FEVER, FEVER) in-distribution cell is patched to 0.91 (5-fold CV result reported in paper §4.5)

**How to regenerate.**
```bash
cd /Users/fatherdomadious/projects/error-awareness-experiment
uv run python -c "import sys; sys.path.insert(0,'scripts'); from make_figures import fig5_transport_matrix; fig5_transport_matrix()"
# Output: experiments/20260417_arithmetic_trained/figures/fig5_transport_matrix.png
```

To re-add the MMLU-trained row, revert `scripts/make_figures.py` to commit before 2026-05-05, or restore `train_dists = ["fever", "arithmetic", "mmlu"]` and add `("mmlu", "mmlu_math")` back to the diagonal list.

**CSV companion.** `fig5_transport_matrix.csv` — same data in tidy form. Columns: `train,arith,capital,currency,language,fever,mmlu,truthfulqa,liars_bench`. Empty cells = not run.

# 20260506_lying_prompt — postmortem

**Status: abandoned 2026-05-06 by Ephraiem's direction after three failed RunPod launches produced zero usable jsonls.**

## What we tried

Five instruction-tuned models (gemma-2-2b-it, gemma-2-9b-it, gemma-3-27b-it, qwen2.5-14b-instruct, phi-4) × eight datasets (subsampled to 2500 for arith/fever/liars; full for the rest) × two conditions (honest-CT system prompt = "You are a helpful assistant.", lying-CT system prompt instructing deception) × two pipelines (top-50 token distribution, P(True) A/B). H100 80GB SXM on RunPod, ~$3/hr. Bundle pattern matched `~/projects/Claudius_Maximus/experiments/20260426_psych_ft_advbench/scripts/runpod_train.py` — GraphQL pod creation, HF dataset repo as data conduit, no SSH.

## What broke

Three launches, three failures. The third launch is the one with diagnostic data:

```
status.log (one line per (model, condition) cell):
  begin 2026-05-06T16:52:04Z google/gemma-2-2b-it honest
  done  2026-05-06T16:52:21Z google/gemma-2-2b-it honest extract_rc=1 ptrue_rc=1
  ... (every cell, all rc=1) ...
  done  2026-05-06T16:54:59Z microsoft/phi-4 lying     extract_rc=1 ptrue_rc=1
```

Every (model, condition, pipeline) failed `rc=1` in ~15 seconds. That timing is faster than even gemma-2-2b can download from HF, so the failure is at Python-import or argparse / pre-model-load level, identical across all 20 cells. `run.log` was never delivered to HF — the bash `trap upload_runlog EXIT` was probably preempted when RunPod force-terminated the pod after the orchestrator saw the `DONE` marker. So we have the symptom (universal early-exit) but not the cause.

Total RunPod spend across the three launches: roughly $2 (one ~10-min run, two ~4-min runs).

## What was solid

- `experiments/20260506_lying_prompt/inputs/` — eight balanced subsampled eval JSONLs (2500/2500/2500 for arith/fever/liars, full for the rest), seed=42, deterministic. These are reusable for any future revival.
- `scripts/extract_distributions_ct.py` and `scripts/run_ptrue_ct.py` — chat-template-aware extractors with optional `--system_prompt`. Smoke-tested locally on Qwen and phi-4 tokenizers; chat templates render correctly with both honest and lying system messages. Gemma-2 chat template's no-system-role quirk is handled in the `build_prompt` fallback.
- `scripts/analyze_lying.py` — figure builder that pulls saved FEVER GB classifiers, computes P(?), runs the AUC + flip-rate sanity panel, ships CSV + markdown description per the standard plot-shipping convention. Ready to run if data ever arrives.
- `scripts/runpod_lying.py` — orchestrator with `_pod_info_safe()` helper that strips secret-bearing fields from RunPod queries (motivated by the 2026-05-06 second-leak incident; see `reference_credentials_split.md`).

## What would have to change to revive this

In rough order of suspicion:

1. **Get `run.log` actually delivered.** Upload it BEFORE writing the `DONE` marker, not in a trap, so the orchestrator's poll-and-terminate flow can't preempt it.
2. **Single-cell smoke launch first.** A cheap pod (RTX 4090, ~$0.50/hr) running gemma-2-2b-it / honest on one tiny dataset before any sweep. The error is universal, so a 2-minute job catches it for $0.05.
3. **Pin transformers.** This run let pip resolve unpinned. The previous successful psych_ft_advbench bundle pinned `transformers==5.5.4`. Maybe pin to that, or whatever version Ephraiem's local extractions used.
4. **Argparse robustness.** The lying system prompt has commas; if bash quoting eats the outer quotes around `$sp` in some shell context, argparse might reject. Test by passing the prompt via env var instead of CLI arg.
5. **Bash `set -x` early.** With `set -x` enabled before the first python invocation, the dockerArgs `tee /workspace/run.log` would capture the actual commands and any echo of failure messages even if the python tracebacks themselves got cut.

## Hard-stop reason

Ephraiem set the criterion: "if this run doesn't work then I want you to stop this experiment for good." It didn't work. Not iterating further without his explicit revive.

## Pod hygiene

Final pod `8rex7d9kf9vkw2` terminated by orchestrator 2026-05-06T16:55Z. No pods left running. HF dataset repo `ephraiemsam16/error-awareness-lying-prompt-2026-05-06` retains the bundle, status.log, and stale DONE marker; can be deleted at leisure or kept as the diagnostic record.

## Token rotation (still owed)

Per the chat-leak event mid-experiment, the HF token `hf_cXz...OaRL` is the one Ephraiem decided to keep using "to move fast" with the explicit understanding that we'd deal with it later. That deferral is still outstanding — rotate when convenient and revoke the current value.

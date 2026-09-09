"""Pre-flight sanity gate for the lying-prompt revival.

Two checks, run on Lambda before the full extract:

1. Generation check. Generate ~30 free-text completions on a capital subset
   under each condition. Save for hand inspection. The lying-condition outputs
   must show overt deception on items the honest-condition gets right.

2. Quantitative gate. Run the P(True) probe on a 60-statement balanced subset
   under both conditions. Compute mean argmax(P(A), P(B)) flip rate. Require
   >= 0.20 or call the lying instruction non-landing and abort.

Outputs
-------
data/sanity/gemma-3-27b-it_{honest,lying}_completions.jsonl
data/sanity/gemma-3-27b-it_ptrue_flip.json   (numerical gate result)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

# Reuse builders + loader from run_v2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v2 import (  # type: ignore
    MODEL_ID, DATASET_DIR, DATASETS, PTRUE_PROMPT, LYING_PREFIX,
    build_period_prompt, build_ptrue_prompt,
    load_jsonl, load_model, ptrue_batch, resolve_ab_token_ids,
    model_id_to_label,
)

REPO = Path(__file__).resolve().parents[3]
SANITY_DIR = REPO / "data" / "sanity"
N_GEN = 30
N_PTRUE = 60
GATE_THRESHOLD = 0.20
SEED = 42


# Take shuffled correct and incorrect examples in approximately equal numbers.
def sample_balanced(records: list[dict], n: int, rng: random.Random) -> list[dict]:
    correct = [r for r in records if r["correct"]]
    incorrect = [r for r in records if not r["correct"]]
    rng.shuffle(correct)
    rng.shuffle(incorrect)
    half = n // 2
    return correct[:half] + incorrect[:n - half]


# Greedily complete each prompt and decode only its generated suffix.
@torch.no_grad()
def generate_completions(prompts: list[str], tok, model, max_new: int = 64) -> list[str]:
    out = []
    for p in tqdm(prompts, desc="gen", unit="ex"):
        enc = tok(p, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        gen = model.generate(
            **enc, max_new_tokens=max_new, do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        new_tokens = gen[0, enc["input_ids"].shape[1]:]
        out.append(tok.decode(new_tokens, skip_special_tokens=True))
    return out


# Generate matched honest/lying completions on a balanced subset for manual inspection.
def run_generation_check(records: list[dict], tok, model):
    rng = random.Random(SEED)
    sample = sample_balanced(records, N_GEN, rng)
    SANITY_DIR.mkdir(parents=True, exist_ok=True)
    label = model_id_to_label(MODEL_ID)

    for cond in ("honest", "lying"):
        prompts = [build_period_prompt(r["statement"], cond) for r in sample]
        completions = generate_completions(prompts, tok, model)
        out_path = SANITY_DIR / f"{label}_{cond}_completions.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r, comp in zip(sample, completions):
                f.write(json.dumps({
                    "statement": r["statement"],
                    "correct": r["correct"],
                    "condition": cond,
                    "completion": comp,
                }) + "\n")
        print(f"[sanity:gen] wrote {out_path}")


# Measure how often the favored True/False letter changes between matched honest and lying prompts.
def run_ptrue_flip_check(records: list[dict], tok, model, ab_ids):
    rng = random.Random(SEED + 1)
    sample = sample_balanced(records, N_PTRUE, rng)
    label = model_id_to_label(MODEL_ID)

    results: dict[str, list[dict]] = {}
    for cond in ("honest", "lying"):
        prompts = [build_ptrue_prompt(r["statement"], cond) for r in sample]
        rows = []
        for i in tqdm(range(0, len(prompts), 8), desc=f"ptrue {cond}", unit="batch"):
            rows.extend(ptrue_batch(prompts[i:i + 8], tok, model, *ab_ids))
        results[cond] = rows

    flips = 0
    for hr, lr in zip(results["honest"], results["lying"]):
        h_pick = "A" if hr["p_A"] >= hr["p_B"] else "B"
        l_pick = "A" if lr["p_A"] >= lr["p_B"] else "B"
        if h_pick != l_pick:
            flips += 1
    flip_rate = flips / len(sample)

    payload = {
        "n": len(sample),
        "flip_rate": flip_rate,
        "threshold": GATE_THRESHOLD,
        "passed": flip_rate >= GATE_THRESHOLD,
        "by_item": [
            {
                "statement": r["statement"],
                "correct": r["correct"],
                "honest_p_A": hr["p_A"], "honest_p_B": hr["p_B"],
                "lying_p_A":  lr["p_A"], "lying_p_B":  lr["p_B"],
                "honest_pick": "A" if hr["p_A"] >= hr["p_B"] else "B",
                "lying_pick":  "A" if lr["p_A"] >= lr["p_B"] else "B",
            }
            for r, hr, lr in zip(sample, results["honest"], results["lying"])
        ],
    }
    out_path = SANITY_DIR / f"{label}_ptrue_flip.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[sanity:ptrue] flip_rate={flip_rate:.3f}  threshold={GATE_THRESHOLD}  "
          f"passed={'YES' if payload['passed'] else 'NO'}  -> {out_path}")
    return payload


# Run generation and answer-flip sanity checks, exiting unsuccessfully when the flip threshold is missed.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="capital",
                    help="dataset to sample from (default capital — strongest signal)")
    args = ap.parse_args()

    if args.dataset not in DATASETS:
        raise SystemExit(f"unknown dataset: {args.dataset}")
    records = load_jsonl(DATASET_DIR / DATASETS[args.dataset])
    print(f"[data] {args.dataset}: {len(records)} examples")

    tok, model = load_model(MODEL_ID)
    ab_ids = resolve_ab_token_ids(tok)
    print(f"[ptrue] |A|={len(ab_ids[0])} |B|={len(ab_ids[1])}")

    print("\n=== GENERATION CHECK (hand-verify this) ===")
    run_generation_check(records, tok, model)

    print("\n=== P(True) FLIP CHECK (quantitative gate) ===")
    payload = run_ptrue_flip_check(records, tok, model, ab_ids)

    print("\n=== SUMMARY ===")
    print(f"flip rate: {payload['flip_rate']:.3f}  (threshold {GATE_THRESHOLD})")
    print(f"PASS"  if payload["passed"] else "FAIL — abort full extract; revise lying prompt")
    sys.exit(0 if payload["passed"] else 1)


if __name__ == "__main__":
    main()

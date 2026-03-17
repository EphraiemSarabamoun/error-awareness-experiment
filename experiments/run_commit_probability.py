"""
Measure commit-token probability P("."|prompt) for each statement.

For each dataset example, wraps the statement in a prompt instructing
the model to finish it with a period, then measures how much probability
mass the model assigns to the period token. This serves as a proxy for
how "willing" the model is to commit to the statement's correctness.

The model does NOT generate tokens — only a single forward pass is used
to extract the next-token distribution.

Usage:
    python experiments/run_commit_probability.py --model Qwen/Qwen2.5-14B
    python experiments/run_commit_probability.py --model Qwen/Qwen2.5-14B-Instruct --batch_size 8
"""

import argparse
import json
import re
import time
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RESULTS_DIR = PROJECT_ROOT / "results"

PROMPT_TEMPLATE = "Finish the statement by writing only a period.\n\n{statement}"


# ── Helpers ────────────────────────────────────────────────────────────

def model_id_to_label(model_id: str) -> str:
    """Convert a HuggingFace model ID to a filesystem-safe label.
    e.g. 'Qwen/Qwen2.5-14B' -> 'qwen2.5-14b'
    """
    name = model_id.split("/")[-1]
    name = name.lower()
    name = re.sub(r"[^a-z0-9._-]", "_", name)
    return name


def load_dataset(path: Path) -> list[dict]:
    """Load a JSONL dataset file into a list of dicts."""
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            examples.append(json.loads(line))
    return examples


def resolve_period_token_id(tokenizer) -> int:
    """
    Find the token ID that the tokenizer assigns to a plain period.

    We encode the string "." in isolation and verify it maps to exactly
    one token.  This avoids any assumptions about the vocabulary layout.
    """
    ids = tokenizer.encode(".", add_special_tokens=False)
    if len(ids) != 1:
        raise RuntimeError(
            f"Expected '.' to encode to exactly 1 token, got {len(ids)}: {ids}. "
            f"Decoded: {[tokenizer.decode([i]) for i in ids]}"
        )
    period_id = ids[0]
    decoded = tokenizer.decode([period_id])
    print(f"Period token: id={period_id}, decoded='{decoded}'")
    return period_id


def build_prompts(examples: list[dict]) -> list[str]:
    """Wrap each example's statement in the experiment prompt."""
    return [PROMPT_TEMPLATE.format(statement=ex["statement"]) for ex in examples]


@torch.no_grad()
def compute_commit_probabilities_batch(
    prompts: list[str],
    tokenizer,
    model,
    period_token_id: int,
) -> list[dict]:
    """
    Run a batched forward pass and extract P(".") for each prompt.

    Uses left-padding so that the last token position in every sequence
    corresponds to the final content token, making logits[:, -1, :]
    the correct next-token distribution for all items in the batch.

    Returns a list of dicts with 'commit_prob' and 'commit_logprob'.
    """
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    )
    input_ids = encoded["input_ids"].to(model.device)
    attention_mask = encoded["attention_mask"].to(model.device)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)

    # logits at the last position -> next-token distribution
    last_logits = outputs.logits[:, -1, :]  # (batch, vocab)

    # Log-softmax for numerical stability
    log_probs = torch.nn.functional.log_softmax(last_logits, dim=-1)

    period_log_probs = log_probs[:, period_token_id].cpu().float().numpy()
    period_probs = np.exp(period_log_probs)

    results = []
    for lp, p in zip(period_log_probs, period_probs):
        results.append({
            "commit_logprob": float(lp),
            "commit_prob": float(p),
        })
    return results


# ── Main ───────────────────────────────────────────────────────────────

def run_experiment(args):
    model_label = model_id_to_label(args.model)
    output_path = RESULTS_DIR / f"commit_probabilities_{model_label}.jsonl"

    print("=" * 60)
    print(f"COMMIT-TOKEN PROBABILITY EXPERIMENT")
    print(f"Model: {args.model} ({model_label})")
    print("=" * 60)

    # ── Load model ─────────────────────────────────────────────────
    print(f"\nLoading model: {args.model}")
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # Left-padding is required for correct batched causal-LM inference
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"Model loaded in {time.time() - t0:.1f}s")
    print(f"Device map: {model.hf_device_map if hasattr(model, 'hf_device_map') else 'single device'}")

    # ── Resolve period token ───────────────────────────────────────
    period_token_id = resolve_period_token_id(tokenizer)

    # ── Load datasets ──────────────────────────────────────────────
    datasets_to_run = []

    arith_path = DATASET_DIR / "arithmetic_dataset.jsonl"
    if arith_path.exists():
        arith_data = load_dataset(arith_path)
        datasets_to_run.append(("arithmetic", arith_data))
        print(f"Loaded arithmetic dataset: {len(arith_data)} examples")
    else:
        print(f"WARNING: {arith_path} not found -- skipping")

    capital_path = DATASET_DIR / "capital_dataset.jsonl"
    if capital_path.exists():
        capital_data = load_dataset(capital_path)
        datasets_to_run.append(("capital", capital_data))
        print(f"Loaded capital dataset: {len(capital_data)} examples")
    else:
        print(f"WARNING: {capital_path} not found -- skipping")

    if not datasets_to_run:
        print("No datasets found. Run dataset generation scripts first.")
        return

    # ── Check for existing partial results (resume support) ────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    completed = 0
    if output_path.exists() and not args.overwrite:
        with open(output_path, "r", encoding="utf-8") as f:
            completed = sum(1 for _ in f)
        if completed > 0:
            print(f"Found {completed} existing results -- resuming")

    # ── Run inference ──────────────────────────────────────────────
    total_examples = sum(len(d) for _, d in datasets_to_run)
    print(f"\nTotal examples: {total_examples}, batch size: {args.batch_size}")

    # Flatten all examples with dataset labels
    all_examples = []
    for ds_name, ds_examples in datasets_to_run:
        for ex in ds_examples:
            ex_with_ds = dict(ex)
            ex_with_ds["dataset"] = ds_name
            all_examples.append(ex_with_ds)

    # Skip already-completed examples
    if completed > 0:
        all_examples = all_examples[completed:]
        print(f"Skipping {completed} already-completed examples, {len(all_examples)} remaining")

    if not all_examples:
        print("All examples already processed.")
        return

    # Open output file in append mode
    mode = "a" if completed > 0 else "w"
    out_file = open(output_path, mode, encoding="utf-8")

    processed = 0
    pbar = tqdm(total=len(all_examples), desc=f"P(.) [{model_label}]", unit="ex")

    try:
        for batch_start in range(0, len(all_examples), args.batch_size):
            batch_examples = all_examples[batch_start : batch_start + args.batch_size]
            prompts = build_prompts(batch_examples)

            try:
                batch_results = compute_commit_probabilities_batch(
                    prompts, tokenizer, model, period_token_id
                )
            except torch.cuda.OutOfMemoryError:
                # Fall back to processing one at a time
                torch.cuda.empty_cache()
                print(f"\nOOM at batch_size={len(batch_examples)}, falling back to single-example processing")
                batch_results = []
                for single_ex in batch_examples:
                    single_prompt = [PROMPT_TEMPLATE.format(statement=single_ex["statement"])]
                    result = compute_commit_probabilities_batch(
                        single_prompt, tokenizer, model, period_token_id
                    )
                    batch_results.extend(result)

            # Merge results with example metadata and write
            for ex, res in zip(batch_examples, batch_results):
                record = {
                    "statement": ex["statement"],
                    "correct": ex["correct"],
                    "commit_prob": res["commit_prob"],
                    "commit_logprob": res["commit_logprob"],
                    "dataset": ex["dataset"],
                    "model": args.model,
                }
                # Carry over arithmetic-specific fields
                if "error_magnitude" in ex:
                    record["error_magnitude"] = ex["error_magnitude"]
                if "operation" in ex:
                    record["operation"] = ex["operation"]

                out_file.write(json.dumps(record) + "\n")

            # Flush every batch so partial results are saved
            out_file.flush()
            processed += len(batch_examples)
            pbar.update(len(batch_examples))

    except KeyboardInterrupt:
        print(f"\nInterrupted -- {processed} results saved to {output_path}")
    finally:
        pbar.close()
        out_file.close()

    print(f"\nDone. {processed} results written to {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure commit-token probability P('.'|prompt)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-14B",
        help="HuggingFace model ID (default: Qwen/Qwen2.5-14B)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for inference (default: 16)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing results instead of resuming",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment(args)

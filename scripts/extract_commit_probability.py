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
from collections import Counter
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
# Extraction writes monolithic per-model files into _raw/. Run
# scripts/migrate_data.py afterwards to split by dataset into data/.
RESULTS_DIR = PROJECT_ROOT / "_raw"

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

# Load the selected model and append resumable per-statement commitment probabilities, closing output on interruption.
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

    # Some checkpoints (e.g. gemma-2-9b) are stored in float32 and segfault
    # during dtype conversion in this torch nightly. Detect and handle.
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    native_dtype = getattr(config, "torch_dtype", None)

    if native_dtype == torch.float32:
        print(f"  Checkpoint is float32 — loading native then casting to bfloat16")
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        model = model.to(torch.bfloat16)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
    model = model.cuda()
    model.eval()
    print(f"Model loaded in {time.time() - t0:.1f}s")
    print(f"Device: {next(model.parameters()).device}")

    # ── Resolve period token ───────────────────────────────────────
    period_token_id = resolve_period_token_id(tokenizer)

    # ── Load datasets ──────────────────────────────────────────────
    DATASET_REGISTRY = {
        "arithmetic_dataset.jsonl": "arithmetic",
        "capital_dataset.jsonl": "capital",
        "currency_dataset.jsonl": "currency",
        "language_dataset.jsonl": "language",
        "fever_dataset.jsonl": "fever",
        "liars_bench_dataset.jsonl": "liars_bench",
        "truthfulqa_dataset.jsonl": "truthfulqa",
        "alpaca_dataset.jsonl": "alpaca",
    }

    if args.datasets:
        requested = {d.strip() for d in args.datasets.split(",") if d.strip()}
        unknown = requested - set(DATASET_REGISTRY.values())
        if unknown:
            print(f"WARNING: requested datasets not in registry: {sorted(unknown)}")
        DATASET_REGISTRY = {
            fname: ds_name
            for fname, ds_name in DATASET_REGISTRY.items()
            if ds_name in requested
        }
        print(f"Filtered to datasets: {list(DATASET_REGISTRY.values())}")
        if args.overwrite:
            print(
                "WARNING: --overwrite combined with --datasets will truncate the "
                "ENTIRE result file (including unrelated datasets like fever). "
                "Press Ctrl-C now if that's not what you want."
            )

    datasets_to_run = []
    for filename, ds_name in DATASET_REGISTRY.items():
        path = DATASET_DIR / filename
        if path.exists():
            data = load_dataset(path)
            datasets_to_run.append((ds_name, data))
            print(f"Loaded {ds_name} dataset: {len(data)} examples")
        else:
            print(f"WARNING: {path} not found -- skipping")

    if not datasets_to_run:
        print("No datasets found. Run dataset generation scripts first.")
        return

    # ── Per-dataset resume support ─────────────────────────────────
    # Count existing records by dataset rather than total line count, so
    # appending new datasets to a file that already has unrelated datasets
    # (e.g. a full FEVER run) skips the right number per dataset.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    completed_per_dataset: Counter = Counter()
    file_exists = output_path.exists()
    if file_exists and not args.overwrite:
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    completed_per_dataset[json.loads(line).get("dataset", "")] += 1
                except json.JSONDecodeError:
                    pass
        if completed_per_dataset:
            print(f"Found existing results: {dict(completed_per_dataset)}")

    # Build flat example list, skipping already-completed records per dataset
    all_examples = []
    for ds_name, ds_examples in datasets_to_run:
        skip = completed_per_dataset.get(ds_name, 0)
        if skip >= len(ds_examples):
            print(f"  {ds_name}: already complete ({skip}/{len(ds_examples)}), skipping")
            continue
        if skip > 0:
            print(f"  {ds_name}: resuming from {skip}/{len(ds_examples)}")
        for ex in ds_examples[skip:]:
            ex_with_ds = dict(ex)
            ex_with_ds["dataset"] = ds_name
            all_examples.append(ex_with_ds)

    if not all_examples:
        print("All examples already processed.")
        return

    print(f"\nExamples to process: {len(all_examples)}, batch size: {args.batch_size}")

    mode = "w" if (args.overwrite or not file_exists) else "a"
    out_file = open(output_path, mode, encoding="utf-8")

    processed = 0
    total_examples = len(all_examples)
    pbar = tqdm(total=total_examples, desc=f"P(.) [{model_label}]", unit="ex")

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


# Define model, batching, overwrite, and dataset-selection options for commitment extraction.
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
    parser.add_argument(
        "--datasets",
        type=str,
        default=None,
        help=(
            "Comma-separated subset of dataset names to run "
            "(e.g. 'liars_bench,truthfulqa'). Filters DATASET_REGISTRY; "
            "iteration order is preserved from the registry."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment(args)

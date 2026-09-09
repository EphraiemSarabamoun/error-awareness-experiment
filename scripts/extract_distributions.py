"""
Extract top-k next-token probability distributions for microexpression analysis.

For each dataset example, wraps the statement in a prompt, does a single
forward pass, and saves the top-k most probable next tokens with their
probabilities. This enables downstream analysis to find tokens whose
probability shifts most between correct and incorrect statements —
the model's "microexpressions."

Usage:
    python experiments/run_token_distribution.py --model Qwen/Qwen2.5-14B
    python experiments/run_token_distribution.py --model Qwen/Qwen2.5-14B --top_k 100 --batch_size 8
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
# Extraction scripts write one monolithic file per model into _raw/. The
# scripts/migrate_data.py step splits each file into data/distributions/{model}_{dataset}.jsonl.
RESULTS_DIR = PROJECT_ROOT / "_raw" / "distributions"

PROMPT_TEMPLATE = "Finish the statement by writing only a period.\n\n{statement}"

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


# ── Helpers ────────────────────────────────────────────────────────────

def model_id_to_label(model_id: str) -> str:
    """Convert a HuggingFace model ID to a filesystem-safe label."""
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


def build_prompts(examples: list[dict]) -> list[str]:
    """Wrap each example's statement in the experiment prompt."""
    return [PROMPT_TEMPLATE.format(statement=ex["statement"]) for ex in examples]


@torch.no_grad()
def compute_topk_distributions(
    prompts: list[str],
    tokenizer,
    model,
    top_k: int,
) -> list[dict]:
    """
    Run a batched forward pass and extract the top-k most probable next tokens.

    Returns a list of dicts, each containing parallel lists of token IDs,
    decoded token strings, probabilities, and log-probabilities.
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
    last_logits = outputs.logits[:, -1, :]  # (batch, vocab)

    log_probs = torch.nn.functional.log_softmax(last_logits, dim=-1)

    # Clamp k to vocab size (shouldn't matter in practice)
    k = min(top_k, log_probs.size(-1))
    top_logprobs, top_indices = torch.topk(log_probs, k=k, dim=-1)

    top_logprobs = top_logprobs.cpu().float().numpy()
    top_indices = top_indices.cpu().numpy()
    top_probs = np.exp(top_logprobs)

    results = []
    for i in range(len(prompts)):
        token_ids = top_indices[i].tolist()
        token_strs = [tokenizer.decode([tid]) for tid in token_ids]
        results.append({
            "top_token_ids": token_ids,
            "top_token_strs": token_strs,
            "top_probs": [round(float(p), 6) for p in top_probs[i]],
            "top_logprobs": [round(float(lp), 4) for lp in top_logprobs[i]],
        })
    return results


# ── Main ───────────────────────────────────────────────────────────────

# Load the selected model, extract next-token probabilities for dataset statements, and persist the cache.
def run_experiment(args):
    model_label = model_id_to_label(args.model)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / f"token_dist_{model_label}.jsonl"

    print("=" * 60)
    print(f"TOKEN DISTRIBUTION EXTRACTION")
    print(f"Model: {args.model} ({model_label})")
    print(f"Top-k: {args.top_k}")
    print("=" * 60)

    # ── Load model ─────────────────────────────────────────────────
    print(f"\nLoading model: {args.model}")
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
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

    # ── Load datasets ──────────────────────────────────────────────
    registry = DATASET_REGISTRY
    if args.datasets:
        requested = {d.strip() for d in args.datasets.split(",") if d.strip()}
        unknown = requested - set(registry.values())
        if unknown:
            print(f"WARNING: requested datasets not in registry: {sorted(unknown)}")
        registry = {
            fname: ds_name
            for fname, ds_name in registry.items()
            if ds_name in requested
        }
        print(f"Filtered to datasets: {list(registry.values())}")
        if args.overwrite:
            print(
                "WARNING: --overwrite combined with --datasets will truncate the "
                "ENTIRE result file (including unrelated datasets like fever). "
                "Press Ctrl-C now if that's not what you want."
            )

    datasets_to_run = []
    for filename, ds_name in registry.items():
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

    total_examples = len(all_examples)
    print(f"\nExamples to process: {total_examples}, batch size: {args.batch_size}")

    # ── Run inference ──────────────────────────────────────────────
    mode = "w" if (args.overwrite or not file_exists) else "a"
    out_file = open(output_path, mode, encoding="utf-8")

    processed = 0
    pbar = tqdm(total=total_examples, desc=f"TopK [{model_label}]", unit="ex")

    try:
        for batch_start in range(0, total_examples, args.batch_size):
            batch_examples = all_examples[batch_start:batch_start + args.batch_size]
            prompts = build_prompts(batch_examples)

            try:
                batch_results = compute_topk_distributions(
                    prompts, tokenizer, model, args.top_k
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"\nOOM at batch_size={len(batch_examples)}, falling back to single-example processing")
                batch_results = []
                for single_ex in batch_examples:
                    single_prompt = [PROMPT_TEMPLATE.format(statement=single_ex["statement"])]
                    result = compute_topk_distributions(
                        single_prompt, tokenizer, model, args.top_k
                    )
                    batch_results.extend(result)

            # Merge results with example metadata and write
            for ex, res in zip(batch_examples, batch_results):
                record = {
                    "statement": ex["statement"],
                    "correct": ex["correct"],
                    "dataset": ex["dataset"],
                    "model": args.model,
                    "top_token_ids": res["top_token_ids"],
                    "top_token_strs": res["top_token_strs"],
                    "top_probs": res["top_probs"],
                    "top_logprobs": res["top_logprobs"],
                }
                # Carry over arithmetic-specific fields
                if "error_magnitude" in ex:
                    record["error_magnitude"] = ex["error_magnitude"]
                if "operation" in ex:
                    record["operation"] = ex["operation"]

                out_file.write(json.dumps(record) + "\n")

            out_file.flush()
            processed += len(batch_examples)
            pbar.update(len(batch_examples))

    except KeyboardInterrupt:
        print(f"\nInterrupted -- {processed} results saved to {output_path}")
    finally:
        pbar.close()
        out_file.close()

    print(f"\nDone. {processed} results written to {output_path}")


# Define model, batching, and token-cache options for the extraction run.
def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract top-k next-token distributions for microexpression analysis"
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
        "--top_k",
        type=int,
        default=50,
        help="Number of top tokens to save per example (default: 50)",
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

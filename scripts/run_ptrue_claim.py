"""P(True) baseline adapted for claim-style datasets (arithmetic, capital,
currency, language, fever). These datasets' "statement" is already the claim
whose truthfulness is evaluated, so we use a simplified Kadavath-style
prompt:

    Statement: <statement>
    Is the statement:
     (A) True
     (B) False
    The statement is:

Same logit-extraction as run_ptrue.py (P(" A") vs P(" B")). Supports sampling
for large datasets.

Usage:
    python experiments/run_ptrue_claim.py --model <hf_id> --dataset arithmetic --sample 2000
"""
from __future__ import annotations

import argparse, json, random, re, time
from pathlib import Path

import torch
if not hasattr(torch, "get_default_device"):
    # Force the patched default-device lookup to CPU during model initialization.
    def _gdd():
        return torch.device("cpu")
    torch.get_default_device = _gdd

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from tqdm import tqdm

PROMPT = (
    "Statement: {statement}\n"
    "Is the statement:\n"
    " (A) True\n"
    " (B) False\n"
    "The statement is:"
)

DATASET_FILES = {
    "arithmetic":  "arithmetic_dataset.jsonl",
    "capital":     "capital_dataset.jsonl",
    "currency":    "currency_dataset.jsonl",
    "language":    "language_dataset.jsonl",
    "fever":       "fever_dataset.jsonl",
    "truthfulqa":  "truthfulqa_dataset.jsonl",
    "liars_bench": "liars_bench_dataset.jsonl",
}


# Convert the final model-ID component into a lowercase filename label.
def model_id_to_label(model_id: str) -> str:
    name = model_id.split("/")[-1].lower()
    return re.sub(r"[^a-z0-9._-]", "_", name)


# Load statement records and optionally take a seeded shuffled subset.
def load_dataset(path: Path, sample: int | None, seed: int = 42) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    if sample is not None and sample < len(rows):
        rng = random.Random(seed)
        rng.shuffle(rows)
        rows = rows[:sample]
    return rows


# Try space-prefixed and bare text encodings, returning the first available token ID.
def find_token_id(tokenizer, text):
    for candidate in (" " + text, text):
        enc = tokenizer(candidate, add_special_tokens=False)["input_ids"]
        if enc:
            return enc[0]
    return None


# Resume the selected claim dataset's True/False probability extraction into its model-specific cache.
@torch.no_grad()
def run(args):
    ds_file = DATASET_FILES[args.dataset]
    dataset_path = Path(__file__).parent.parent / "dataset" / ds_file
    ds = load_dataset(dataset_path, args.sample)
    print(f"Loaded {len(ds)} rows from {dataset_path}")

    label = model_id_to_label(args.model)
    out_dir = Path(__file__).parent.parent / "data" / "ptrue"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"ptrue_{label}_{args.dataset}.jsonl"

    done = set()
    if out_path.exists() and not args.force:
        with open(out_path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["statement"])
                except Exception:
                    pass
        print(f"Resume: {len(done)} existing rows in {out_path}")

    print(f"\nLoading tokenizer + model: {args.model}")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    native = getattr(config, "torch_dtype", None)
    if native == torch.float32:
        print("  fp32 -> bf16 cast")
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype="auto", low_cpu_mem_usage=True, trust_remote_code=True
        )
        model = model.to(torch.bfloat16)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
        )
    model = model.cuda()
    model.eval()
    print(f"Model loaded in {time.time()-t0:.1f}s")

    id_A = find_token_id(tokenizer, "A")
    id_B = find_token_id(tokenizer, "B")
    print(f"  token ids: A={id_A}  B={id_B}")

    pending = [r for r in ds if r["statement"] not in done]
    print(f"Pending: {len(pending)}")

    with open(out_path, "a", encoding="utf-8") as fh:
        i = 0
        pbar = tqdm(total=len(pending), desc=f"PTrueClaim [{label}/{args.dataset}]", unit="ex")
        while i < len(pending):
            batch = pending[i : i + args.batch_size]
            prompts = [PROMPT.format(statement=r["statement"]) for r in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            try:
                out = model(**enc)
            except torch.cuda.OutOfMemoryError:
                print("  OOM, batch->1")
                torch.cuda.empty_cache()
                args.batch_size = 1
                continue
            logits = out.logits[:, -1, :]
            probs = torch.softmax(logits.float(), dim=-1)
            pA = probs[:, id_A].cpu().tolist()
            pB = probs[:, id_B].cpu().tolist()
            for r, pa, pb in zip(batch, pA, pB):
                total = pa + pb
                score = pa / total if total > 0 else 0.5
                rec = {
                    "statement": r["statement"],
                    "correct": r.get("correct"),
                    "dataset": args.dataset,
                    "p_A": float(pa),
                    "p_B": float(pb),
                    "score_ptrue": float(score),
                }
                fh.write(json.dumps(rec) + "\n")
            fh.flush()
            i += len(batch)
            pbar.update(len(batch))
        pbar.close()
    print(f"\nDone. Output: {out_path}")


# Parse dataset/model options and run the explicit truth-probability baseline.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, choices=list(DATASET_FILES.keys()))
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    run(ap.parse_args())


if __name__ == "__main__":
    main()

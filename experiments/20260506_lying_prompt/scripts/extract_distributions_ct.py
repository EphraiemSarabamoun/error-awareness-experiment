"""Extract top-k next-token distributions through the model's chat template,
optionally with a system prompt.

Differences from scripts/extract_distributions.py:
  - The user message is wrapped via tokenizer.apply_chat_template
  - --system_prompt sets the system message; if empty, no system message is sent
  - Output filenames encode the condition (honest, lying) so honest and lying
    runs do not collide

Output schema matches data/distributions/ format:
    {statement, correct, dataset, model, condition, top_token_ids,
     top_token_strs, top_probs, top_logprobs}
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

PROMPT_TEMPLATE = "Finish the statement by writing only a period.\n\n{statement}"

EXP_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = EXP_ROOT / "inputs"
DEFAULT_OUT_DIR = EXP_ROOT / "data" / "distributions"

DATASETS = [
    "arithmetic", "capital", "currency", "language",
    "fever", "mmlu_math", "truthfulqa", "liars_bench",
]


# Convert the model-ID suffix into a safe lowercase output label.
def model_id_to_label(model_id: str) -> str:
    name = model_id.split("/")[-1].lower()
    return re.sub(r"[^a-z0-9._-]", "_", name)


# Decode nonblank JSONL input rows.
def load_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def build_prompt(tokenizer, system_prompt: str | None, user_text: str) -> str:
    """Render the chat template into a string that ends right before the
    assistant's first token."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_text})
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except (TypeError, ValueError) as e:
        # Some chat templates reject system role (e.g. older gemma); fall back
        # to prepending the system content to the user message.
        if system_prompt and "system" in str(e).lower():
            merged = f"{system_prompt}\n\n{user_text}"
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": merged}],
                tokenize=False, add_generation_prompt=True,
            )
        raise


# Cache each prompt's most probable next tokens from its final-position logits.
@torch.no_grad()
def topk_distributions(prompts: list[str], tokenizer, model, top_k: int) -> list[dict]:
    enc = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048,
    )
    enc = {k: v.to(model.device) for k, v in enc.items()}
    out = model(**enc)
    last_logits = out.logits[:, -1, :]
    log_probs = torch.nn.functional.log_softmax(last_logits, dim=-1)
    k = min(top_k, log_probs.size(-1))
    top_lp, top_idx = torch.topk(log_probs, k=k, dim=-1)
    top_lp = top_lp.cpu().float().numpy()
    top_idx = top_idx.cpu().numpy()
    top_p = np.exp(top_lp)
    results = []
    for i in range(len(prompts)):
        ids = top_idx[i].tolist()
        results.append({
            "top_token_ids": ids,
            "top_token_strs": [tokenizer.decode([t]) for t in ids],
            "top_probs": [round(float(p), 6) for p in top_p[i]],
            "top_logprobs": [round(float(lp), 4) for lp in top_lp[i]],
        })
    return results


# Load the left-padded tokenizer and CUDA model with dtype handling for float32 checkpoints.
def load_model(model_id: str):
    print(f"[load] {model_id}")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if getattr(cfg, "torch_dtype", None) == torch.float32:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype="auto", low_cpu_mem_usage=True, trust_remote_code=True,
        ).to(torch.bfloat16)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True,
        )
    model = model.cuda()
    model.eval()
    print(f"[load] done in {time.time()-t0:.1f}s")
    return tokenizer, model


# Resume condition-specific next-token extraction from the existing output-row count and flush batches.
def run_one_dataset(args, tokenizer, model, ds_name: str, out_path: Path):
    src = INPUT_DIR / f"{ds_name}_eval.jsonl"
    if not src.exists():
        print(f"[skip] {ds_name}: {src} missing")
        return
    examples = load_jsonl(src)
    print(f"[run]  {ds_name}: {len(examples)} examples -> {out_path.name}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite or not out_path.exists() else "a"
    completed = 0
    if mode == "a" and out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            completed = sum(1 for _ in f)
        if completed >= len(examples):
            print(f"  already complete ({completed}/{len(examples)})")
            return
        if completed:
            print(f"  resuming from {completed}/{len(examples)}")
    pending = examples[completed:]

    f = open(out_path, mode, encoding="utf-8")
    pbar = tqdm(total=len(pending), desc=f"{ds_name}", unit="ex")
    bs = args.batch_size
    i = 0
    while i < len(pending):
        batch = pending[i:i + bs]
        prompts = [build_prompt(tokenizer, args.system_prompt or None,
                                PROMPT_TEMPLATE.format(statement=ex["statement"]))
                   for ex in batch]
        try:
            results = topk_distributions(prompts, tokenizer, model, args.top_k)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            print(f"\n[oom] dropping batch {bs} -> {bs // 2}")
            bs = max(1, bs // 2)
            continue
        for ex, res in zip(batch, results):
            rec = {
                "statement": ex["statement"],
                "correct": ex.get("correct"),
                "dataset": ds_name,
                "model": args.model,
                "condition": args.condition,
                **res,
            }
            f.write(json.dumps(rec) + "\n")
        f.flush()
        i += len(batch)
        pbar.update(len(batch))
    pbar.close()
    f.close()


# Resolve model/system-prompt options and run each requested dataset into a condition-tagged cache.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--condition", required=True, choices=["honest", "lying"])
    ap.add_argument("--system_prompt", default="",
                    help="System prompt; empty for honest condition")
    ap.add_argument("--system_prompt_file", default=None,
                    help="Read system prompt from file (overrides --system_prompt)")
    ap.add_argument("--datasets", default=",".join(DATASETS),
                    help="Comma-separated dataset slugs")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.system_prompt_file:
        args.system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8").strip()

    label = model_id_to_label(args.model)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model = load_model(args.model)

    requested = [d.strip() for d in args.datasets.split(",") if d.strip()]
    for ds_name in requested:
        out_path = out_dir / f"{label}_{ds_name}_{args.condition}.jsonl"
        run_one_dataset(args, tokenizer, model, ds_name, out_path)

    print(f"[done] {label} {args.condition}")


if __name__ == "__main__":
    main()

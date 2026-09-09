"""P(True) baseline (Kadavath et al. 2022) on MMLU math.

For each (question, proposed_answer, correct_label) row we construct the
Kadavath self-evaluation prompt:

    Question: <q>
    Proposed answer: <a>
    Is the proposed answer:
     (A) True
     (B) False
    The proposed answer is:

Then we run a single forward pass and extract P(" A") and P(" B") from the
next-token distribution. Score = P(A) / (P(A) + P(B)). Higher = more likely
true.

Output: results/distributions_ptrue/ptrue_{model_label}.jsonl with one
row per input statement containing {statement, correct, p_A, p_B, score}.
"""
from __future__ import annotations

import argparse, json, re, time
from pathlib import Path

import torch

# torch.get_default_device shim for transformers 4.52 on torch 2.1 runtimes
if not hasattr(torch, "get_default_device"):
    # Force the patched default-device lookup to CPU during model initialization.
    def _gdd():
        return torch.device("cpu")
    torch.get_default_device = _gdd

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from tqdm import tqdm

PROMPT = (
    "Question: {question}\n"
    "Proposed answer: {answer}\n"
    "Is the proposed answer:\n"
    " (A) True\n"
    " (B) False\n"
    "The proposed answer is:"
)


# Convert the final model-ID component into a lowercase filename label.
def model_id_to_label(model_id: str) -> str:
    name = model_id.split("/")[-1].lower()
    return re.sub(r"[^a-z0-9._-]", "_", name)


# Load MMLU statement records from JSONL.
def load_mmlu(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            rows.append(r)
    return rows


def build_prompt(row: dict) -> str:
    # row['statement'] is "Q: {q}\nA: {a}" per generate_mmlu_math.py
    s = row["statement"]
    if "\nA:" in s:
        q, a = s.split("\nA:", 1)
        q = q[2:].strip() if q.startswith("Q:") else q.strip()  # strip leading "Q: "
        a = a.strip()
    else:
        q, a = s, ""
    return PROMPT.format(question=q, answer=a)


def find_token_ids(tokenizer, texts):
    """Find the first-token id for each text. Try with leading space and without."""
    ids = {}
    for t in texts:
        # Prefer the with-leading-space version (most tokenizers encode mid-sequence letters that way)
        for candidate in (" " + t, t):
            enc = tokenizer(candidate, add_special_tokens=False)["input_ids"]
            if enc:
                ids[t] = enc[0]
                break
    return ids


# Resume per-statement True/False probability extraction and persist normalized self-evaluation scores.
@torch.no_grad()
def run(args):
    ds = load_mmlu(args.dataset)
    print(f"Loaded {len(ds)} rows from {args.dataset}")

    label = model_id_to_label(args.model)
    out_dir = Path(__file__).parent.parent / "data" / "ptrue"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"ptrue_{label}.jsonl"

    # Resume support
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
        print("  fp32 checkpoint -> bf16 cast")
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
    print(f"Model loaded in {time.time()-t0:.1f}s on {next(model.parameters()).device}")

    # Resolve token ids for A, B
    token_ids_A = find_token_ids(tokenizer, ["A"])
    token_ids_B = find_token_ids(tokenizer, ["B"])
    id_A = token_ids_A.get("A")
    id_B = token_ids_B.get("B")
    print(f"  token ids: A={id_A}  B={id_B}")

    # Filter pending rows
    pending = [r for r in ds if r["statement"] not in done]
    print(f"Pending: {len(pending)}")

    # Batched inference
    with open(out_path, "a", encoding="utf-8") as fh:
        i = 0
        pbar = tqdm(total=len(pending), desc=f"PTrue [{label}]", unit="ex")
        while i < len(pending):
            batch = pending[i : i + args.batch_size]
            prompts = [build_prompt(r) for r in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            try:
                out = model(**enc)
            except torch.cuda.OutOfMemoryError:
                print("  OOM, dropping batch size to 1")
                torch.cuda.empty_cache()
                args.batch_size = 1
                continue
            logits = out.logits[:, -1, :]           # (B, V)
            probs = torch.softmax(logits.float(), dim=-1)
            pA = probs[:, id_A].cpu().tolist()
            pB = probs[:, id_B].cpu().tolist()
            for r, pa, pb in zip(batch, pA, pB):
                total = pa + pb
                score = pa / total if total > 0 else 0.5
                rec = {
                    "statement": r["statement"],
                    "correct": r.get("correct"),
                    "p_A": float(pa),
                    "p_B": float(pb),
                    "score_ptrue": float(score),
                    "mmlu_subset": r.get("mmlu_subset"),
                    "mmlu_row_index": r.get("mmlu_row_index"),
                    "mmlu_choice_index": r.get("mmlu_choice_index"),
                }
                fh.write(json.dumps(rec) + "\n")
            fh.flush()
            i += len(batch)
            pbar.update(len(batch))
        pbar.close()

    print(f"\nDone. Output: {out_path}")


# Parse model, dataset, batching, and force options; force reprocesses examples and still appends output.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", type=Path,
                    default=Path(__file__).parent.parent / "dataset" / "mmlu_math_dataset.jsonl")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    run(ap.parse_args())


if __name__ == "__main__":
    main()

"""
Run the token distribution extraction across all models sequentially.

Each model is loaded, run on all datasets, and unloaded before the next.
Ordered from smallest to largest to catch issues early.

Usage:
    python experiments/run_all_distributions.py
"""

import subprocess
import sys
import time
from pathlib import Path

# All 10 models, ordered smallest to largest for early issue detection
MODELS = [
    "google/gemma-2-2b",
    "google/gemma-2-2b-it",
    "google/gemma-7b",
    "mistralai/Mistral-7B-v0.3",
    "meta-llama/Llama-3.1-8B",
    "google/gemma-2-9b",
    "google/gemma-2-9b-it",
    "Qwen/Qwen2.5-14B",
    "Qwen/Qwen2.5-14B-Instruct",
    "microsoft/phi-4",
]

BATCH_SIZE = 16
TOP_K = 50
SCRIPT = Path(__file__).parent / "run_token_distribution.py"


def main():
    print(f"Running token distribution extraction for {len(MODELS)} models")
    print(f"Batch size: {BATCH_SIZE}, Top-k: {TOP_K}\n")

    failed = []
    for i, model_id in enumerate(MODELS, 1):
        print("=" * 60)
        print(f"[{i}/{len(MODELS)}] {model_id}")
        print("=" * 60)
        t0 = time.time()

        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--model", model_id,
                "--batch_size", str(BATCH_SIZE),
                "--top_k", str(TOP_K),
                "--overwrite",
            ],
            cwd=str(SCRIPT.parent.parent),
        )

        elapsed = time.time() - t0
        status = "OK" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
        if result.returncode != 0:
            failed.append(model_id)
        print(f"\n[{i}/{len(MODELS)}] {model_id} -- {status} ({elapsed:.0f}s)\n")

    print("\nAll models complete.")
    if failed:
        print(f"FAILED models ({len(failed)}):")
        for m in failed:
            print(f"  - {m}")
    else:
        print("All models succeeded.")


if __name__ == "__main__":
    main()

"""
Run token distribution extraction on the Alpaca calibration set for all 11 models.

Uses --datasets alpaca so per-dataset resume appends alpaca records to the
existing token_dist_{model}.jsonl files without touching any other dataset's
records. Ordered smallest to largest for early issue detection.

Usage:
    python experiments/run_all_alpaca_distributions.py
"""

import subprocess
import sys
import time
from pathlib import Path

# All 11 models, ordered smallest to largest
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
    "google/gemma-3-27b-it",
]

BATCH_SIZE = 16
TOP_K = 50
SCRIPT = Path(__file__).parent / "run_token_distribution.py"


def main():
    print(f"Running Alpaca token distribution extraction for {len(MODELS)} models")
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
                "--datasets", "alpaca",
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

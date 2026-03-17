"""
Run the commit-probability experiment across multiple models sequentially.

Each model is loaded, run on all datasets, and unloaded before the next.

Usage:
    python experiments/run_all_models.py
"""

import subprocess
import sys
import time
import gc
from pathlib import Path

MODELS = [
    "Qwen/Qwen2.5-14B-Instruct",
    "microsoft/phi-4",
    "meta-llama/Llama-3.1-8B",
    "google/gemma-2-9b",
    "mistralai/Mistral-7B-v0.3",
]

BATCH_SIZE = 16
SCRIPT = Path(__file__).parent / "run_commit_probability.py"


def main():
    print(f"Running experiment for {len(MODELS)} models\n")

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
            ],
            cwd=str(SCRIPT.parent.parent),
        )

        elapsed = time.time() - t0
        status = "OK" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
        print(f"\n[{i}/{len(MODELS)}] {model_id} -- {status} ({elapsed:.0f}s)\n")

    print("\nAll models complete.")


if __name__ == "__main__":
    main()

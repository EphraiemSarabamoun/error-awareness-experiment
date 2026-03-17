"""
Run the commit-probability experiment across Gemma model variants.

Tests scale effects (2B vs 9B), base vs instruct, and gen 1 vs gen 2.

Usage:
    python experiments/run_gemma_sweep.py
"""

import subprocess
import sys
import time
from pathlib import Path

MODELS = [
    "google/gemma-2-2b",
    "google/gemma-2-2b-it",
    "google/gemma-2-9b-it",
    "google/gemma-7b",
]

BATCH_SIZE = 16
SCRIPT = Path(__file__).parent / "run_commit_probability.py"


def main():
    print(f"Running Gemma sweep: {len(MODELS)} models\n")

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

    print("\nGemma sweep complete.")


if __name__ == "__main__":
    main()

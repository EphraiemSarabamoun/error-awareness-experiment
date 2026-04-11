"""
Run TruthfulQA + Liars' Bench v2 across all 11 models, sequentially.

For each model, this wrapper invokes run_commit_probability.py and/or
run_token_distribution.py with --datasets liars_bench,truthfulqa. Both
extractor scripts now support per-dataset resume, so the new datasets
are appended into the existing commit_probabilities_*.jsonl /
token_dist_*.jsonl files (which currently hold only FEVER results) —
FEVER is preserved untouched.

Single-GPU layout: each model is loaded into VRAM once per extractor,
then unloaded when the subprocess exits, so peak VRAM is bounded by a
single model. Default mode runs commit-then-dist for each model in
sequence; use --mode commit / --mode dist to do them as two separate
"experiments" back-to-back.

Usage:
    # one fire-and-forget command (commit then dist per model)
    python experiments/run_new_datasets.py

    # split into two passes
    python experiments/run_new_datasets.py --mode commit
    python experiments/run_new_datasets.py --mode dist
"""

import argparse
import subprocess
import sys
from pathlib import Path

MODELS = [
    "Qwen/Qwen2.5-14B",
    "Qwen/Qwen2.5-14B-Instruct",
    "microsoft/phi-4",
    "meta-llama/Llama-3.1-8B",
    "google/gemma-2-9b",
    "google/gemma-2-9b-it",
    "google/gemma-2-2b",
    "google/gemma-2-2b-it",
    "google/gemma-7b",
    "mistralai/Mistral-7B-v0.3",
    "google/gemma-3-27b-it",
]

DATASETS = "liars_bench,truthfulqa"
BATCH_SIZE = 16
TOP_K = 50

EXP_DIR = Path(__file__).parent
COMMIT_SCRIPT = EXP_DIR / "run_commit_probability.py"
DIST_SCRIPT = EXP_DIR / "run_token_distribution.py"


def run(script: Path, model: str, extra: list[str] | None = None) -> int:
    cmd = [
        sys.executable,
        str(script),
        "--model", model,
        "--batch_size", str(BATCH_SIZE),
        "--datasets", DATASETS,
        *(extra or []),
    ]
    print("\n" + "=" * 70)
    print("$ " + " ".join(cmd))
    print("=" * 70, flush=True)
    return subprocess.run(cmd).returncode


def main():
    parser = argparse.ArgumentParser(
        description="Run TruthfulQA + Liars' Bench v2 across all 11 models"
    )
    parser.add_argument(
        "--mode",
        choices=["commit", "dist", "both"],
        default="both",
        help="Which extractor(s) to run (default: both, commit-then-dist per model)",
    )
    args = parser.parse_args()

    failures = []
    for model in MODELS:
        if args.mode in ("commit", "both"):
            rc = run(COMMIT_SCRIPT, model)
            if rc != 0:
                failures.append(("commit", model, rc))
        if args.mode in ("dist", "both"):
            rc = run(DIST_SCRIPT, model, extra=["--top_k", str(TOP_K)])
            if rc != 0:
                failures.append(("dist", model, rc))

    print("\n" + "=" * 70)
    print(f"DONE. {len(failures)} failures.")
    for mode, m, rc in failures:
        print(f"  [{mode}] {m}  (exit {rc})")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

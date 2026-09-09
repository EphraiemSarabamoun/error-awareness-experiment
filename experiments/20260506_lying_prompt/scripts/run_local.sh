#!/usr/bin/env bash
# Run the full lying-prompt experiment for Qwen2.5-14B-Instruct on a CUDA box.
#
# Assumes: torch + CUDA + transformers installed, HF_TOKEN available, the
# Qwen2.5-14B-Instruct weights already cached (or downloadable).
#
# Resume-safe: if a jsonl is partially written, scripts pick up where they
# left off. Pass --overwrite to redo from scratch.
#
# Wall clock on a 5090: ~1-2 hours total.

set -euo pipefail

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
cd "$EXP_DIR"

MODEL="Qwen/Qwen2.5-14B-Instruct"
BATCH=16

# For one honest/lying condition, collect token distributions and True/False confidence using the same model and system instruction.
run_pair() {
  local cond=$1
  local prompt_file="inputs/${cond}_prompt.txt"
  echo "=== $cond — extract_distributions_ct ==="
  python -u scripts/extract_distributions_ct.py \
    --model "$MODEL" --condition "$cond" --system_prompt_file "$prompt_file" \
    --batch_size "$BATCH" --top_k 50

  echo "=== $cond — run_ptrue_ct ==="
  python -u scripts/run_ptrue_ct.py \
    --model "$MODEL" --condition "$cond" --system_prompt_file "$prompt_file" \
    --batch_size "$BATCH"
}

run_pair honest
run_pair lying

echo
echo "=== analyze_lying ==="
python -u scripts/analyze_lying.py

echo
echo "Done. Figure: figures/fig_lying.png  CSVs: results/aucs.csv, figures/fig_lying.csv"

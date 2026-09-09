"""One-shot migration: split the sprawl of results*/ dirs into a single
data/ hierarchy organized by {model}_{dataset}.jsonl.

Sources (read-only; this script does not delete them):
  - results/                         → FEVER (commit + distributions)
  - results (old)/                   → original multi-dataset bundle
  - results_newdistributions/        → TruthfulQA (+ Liars' copy)
  - /tmp/mmlu_dists/                 → MMLU distributions
  - /tmp/ptrue_claim_results/        → P(True) claim outputs
  - results/distributions_ptrue_claim/ → P(True) claim outputs (duplicate of /tmp)
  - results/distributions_ptrue/     → P(True) MMLU outputs (if present)

Targets (written fresh; idempotent — safe to re-run):
  - data/commit_probabilities/{model}_{dataset}.jsonl
  - data/distributions/{model}_{dataset}.jsonl
  - data/alpaca/token_dist_{model}.jsonl
  - data/ptrue/ptrue_{model}_{dataset}.jsonl

Run from the repo root: python scripts/migrate_data.py
"""
from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).parent.parent
DATA = REPO / "data"

COMMIT_DIR = DATA / "commit_probabilities"
DIST_DIR = DATA / "distributions"
ALPACA_DIR = DATA / "alpaca"
PTRUE_DIR = DATA / "ptrue"

for d in (COMMIT_DIR, DIST_DIR, ALPACA_DIR, PTRUE_DIR):
    d.mkdir(parents=True, exist_ok=True)


def split_by_dataset(src_jsonl: Path, kind: str):
    """Read src_jsonl, split rows by `dataset` field, write per-dataset files.

    kind: "commit" | "distributions"
    """
    if not src_jsonl.exists():
        return {}
    # Infer model from filename: commit_probabilities_{model}.jsonl or
    # token_dist_{model}.jsonl
    name = src_jsonl.stem
    if name.startswith("commit_probabilities_"):
        model = name[len("commit_probabilities_"):]
    elif name.startswith("token_dist_"):
        model = name[len("token_dist_"):]
    else:
        raise ValueError(f"Unexpected filename: {src_jsonl.name}")

    by_ds = defaultdict(list)
    with open(src_jsonl, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ds = r.get("dataset")
            if ds:
                by_ds[ds].append(line)

    target_dir = COMMIT_DIR if kind == "commit" else DIST_DIR
    counts = {}
    for ds, lines in by_ds.items():
        out = target_dir / f"{model}_{ds}.jsonl"
        with open(out, "w", encoding="utf-8") as fh:
            fh.writelines(lines)
        counts[ds] = len(lines)
    return {"model": model, "counts": counts, "target_dir": target_dir.name}


# Copy metadata-preserving bytes only when the destination is missing or older than the source.
def copy_file(src: Path, dst: Path):
    if src.exists() and (not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime):
        shutil.copy2(src, dst)
        return True
    return False


# Consolidate historical extraction outputs into the data layout, with later source bundles taking precedence.
def migrate():
    print("=" * 70)
    print("PHASE 1 — commit_probabilities split")
    print("=" * 70)
    # results/ has FEVER-only commit files (11 models)
    # results (old)/ has multi-dataset commit files (11 models; the canonical source for arith+capital+currency+language+liars)
    # results_newdistributions/ has liars+tqa commit files — tqa is new here
    # Order matters — later sources overwrite. Oldest extraction first,
    # newest last, so each (model, dataset) cell ends up with the most
    # recent extraction's data. Specifically:
    #   - results(old) has the original multi-dataset bundle
    #     (arith/capital/currency/language/liars-v1)
    #   - results_newdistributions has a re-extraction of Liars' + added TruthfulQA
    #   - results/ has the 181k-row full FEVER
    sources = [
        REPO / "results (old)",
        REPO / "results_newdistributions",
        REPO / "results",
    ]
    for src_dir in sources:
        if not src_dir.exists():
            print(f"  [skip] {src_dir.name} missing")
            continue
        for f in sorted(src_dir.glob("commit_probabilities_*.jsonl")):
            info = split_by_dataset(f, "commit")
            if info:
                counts = info["counts"]
                print(f"  [{src_dir.name:35s}] {info['model']:25s} -> "
                      + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    print()
    print("=" * 70)
    print("PHASE 2 — distributions split")
    print("=" * 70)
    for src_dir in sources:
        dist_sub = src_dir / "distributions"
        if not dist_sub.exists():
            print(f"  [skip] {src_dir.name}/distributions missing")
            continue
        for f in sorted(dist_sub.glob("token_dist_*.jsonl")):
            info = split_by_dataset(f, "distributions")
            if info:
                counts = info["counts"]
                print(f"  [{src_dir.name:35s}] {info['model']:25s} -> "
                      + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    print()
    print("=" * 70)
    print("PHASE 3 — /tmp/mmlu_dists/ copy")
    print("=" * 70)
    mmlu_src = Path("/tmp/mmlu_dists")
    if mmlu_src.exists():
        for f in sorted(mmlu_src.glob("token_dist_*.jsonl")):
            model = f.stem[len("token_dist_"):]
            dst = DIST_DIR / f"{model}_mmlu_math.jsonl"
            if copy_file(f, dst):
                print(f"  [copied] {model} -> {dst.name}")
            else:
                print(f"  [skip (up-to-date)] {model}")
    else:
        print("  /tmp/mmlu_dists not present — skipping")

    print()
    print("=" * 70)
    print("PHASE 4 — Alpaca (calibration pool)")
    print("=" * 70)
    # Alpaca lives in results/distributions/ as token_dist_{model}.jsonl
    # with dataset=='alpaca'. The split_by_dataset step above already writes
    # this to data/distributions/{model}_alpaca.jsonl — we move it to data/alpaca/.
    # But some Alpaca files may have been written separately too. Handle both.
    # After split, any {model}_alpaca.jsonl in DIST_DIR -> move to ALPACA_DIR.
    moved = 0
    for f in sorted(DIST_DIR.glob("*_alpaca.jsonl")):
        dst = ALPACA_DIR / f"token_dist_{f.stem[:-len('_alpaca')]}.jsonl"
        if not dst.exists():
            shutil.move(str(f), str(dst))
            moved += 1
            print(f"  [moved] {f.name} -> alpaca/{dst.name}")
        else:
            f.unlink()
    print(f"  total alpaca files now: {len(list(ALPACA_DIR.glob('token_dist_*.jsonl')))}")

    print()
    print("=" * 70)
    print("PHASE 5 — P(True) outputs")
    print("=" * 70)
    ptrue_sources = [
        Path("/tmp/ptrue_claim_results"),
        REPO / "results" / "distributions_ptrue_claim",
        REPO / "results" / "distributions_ptrue",
    ]
    for src_dir in ptrue_sources:
        if not src_dir.exists():
            print(f"  [skip] {src_dir} missing")
            continue
        for f in sorted(src_dir.glob("*.jsonl")):
            dst = PTRUE_DIR / f.name
            if copy_file(f, dst):
                print(f"  [copied] {src_dir.name}/{f.name}")
    print(f"  total ptrue files: {len(list(PTRUE_DIR.glob('*.jsonl')))}")

    print()
    print("=" * 70)
    print("FINAL DATA/ LAYOUT")
    print("=" * 70)
    for d in (COMMIT_DIR, DIST_DIR, ALPACA_DIR, PTRUE_DIR):
        files = sorted(d.glob("*.jsonl"))
        total_mb = sum(f.stat().st_size for f in files) / 1024 / 1024
        print(f"  {d.relative_to(REPO)}: {len(files)} files, {total_mb:.1f} MB")


if __name__ == "__main__":
    migrate()

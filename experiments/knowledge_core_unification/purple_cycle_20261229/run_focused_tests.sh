#!/usr/bin/env bash
# Exact runtime/dependency pins and local regenerated native receipts:
# see per-wave REPRODUCE.md. No raw internal state is distributed here.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${PURPLE_ASSETS:?absolute path to pinned public GPT2 assets}"
export PURPLE_ASSETS="$(cd "$PURPLE_ASSETS" && pwd)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for n in $(seq 4 17); do
  d="$ROOT/purple_context_v$n"; export PURPLE_RAW_DIR="$d/raw"
  unset PURPLE_PRIOR || true
  modules=(test_audit)
  case "$n" in
    4) modules=(test_credit test_audit);;
    6) export PURPLE_PRIOR="$ROOT/purple_context_v4/window_raw/4063_full.json"; modules=(test_audit test_margin);;
    7) modules=(test_audit test_geometry);;
    10) export PURPLE_PRIOR="$ROOT/purple_context_v7/raw";;
    12) modules=(test_audit test_conditioning);;
    13|16) export PURPLE_PRIOR="$ROOT/purple_context_v8/raw/4103_hard.json";;
    14) export PURPLE_PRIOR="$ROOT/purple_context_v7/raw/4091_center.json";;
    15|17) export PURPLE_PRIOR="$ROOT/purple_context_v9/raw";;
  esac
  echo "=== P$n ==="
  (cd "$d"; for module in "${modules[@]}"; do python -m unittest -v "$module"; done)
done

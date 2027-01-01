#!/bin/bash
# Keep all captures, sparse candidates and model checkpoints local.
set -euo pipefail
seed="${1:?fixed seed}"; case "$seed" in 28331|28333|28337) ;; *) exit 2;; esac
assets="$(realpath "${2:?local GPT-2 assets root}")"
archive="$(realpath -m "${3:?local archive outside the checkout}")"
root="$(cd "$(dirname "$0")/../../../.." && pwd)"
case "$archive/" in "$root/"*) printf '%s\n' 'Archive must be outside repository.' >&2; exit 2;; esac
mkdir -p "$archive/owner-$seed"; o="$archive/owner-$seed"; d="$root/experiments/knowledge_core_unification/yellow/y553"; py="${PYTHON:-python}"
export PYTHONPATH="$root:$root/experiments/knowledge_core_unification/core:$root/experiments/hmce/typed_atlas:$root/experiments/hmce/ukc_bridge" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$root"
"$py" "$d/capture.py" --assets "$assets" --seed "$seed" --arm source_chart --out "$o/capture_${seed}_chart.json"
"$py" "$d/seal_initial.py" --assets "$assets" --capture "$o/capture_${seed}_chart.json" --out "$o/eval_${seed}_chart.json" --candidate "$o/candidate_${seed}_local.pt"
"$py" "$d/audit_initial.py" --capture "$o/capture_${seed}_chart.json" --eval "$o/eval_${seed}_chart.json" --candidate "$o/candidate_${seed}_local.pt" --out "$o/initial_audited.json"
"$py" "$d/run.py" --assets "$assets" --native-dir "$o" --math-dir "$o" --seed "$seed" --out "$o/robust.json"
"$py" "$d/audit.py" --assets "$assets" --native-dir "$o" --math-dir "$o" --input "$o/robust.json" --out "$o/audited.json"

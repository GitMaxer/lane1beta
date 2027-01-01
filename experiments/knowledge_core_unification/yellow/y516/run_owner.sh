#!/usr/bin/env bash
# Run from repository root with local tokenizer assets, fresh output and
# activated desired Python. Raw checkpoints remain local.
set -euo pipefail
seed="$1"; assets="$2"; o="$3"; py=python
case "$seed" in 28161|28163|28167) ;; *) exit 2;; esac
mkdir -p "$o"
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
module=experiments.knowledge_core_unification.yellow.y516
capture="$o/capture_$seed"_chart.json
evalpath="$o/eval_$seed"_chart.json
cand="$o/candidate_$seed"_local.pt
"$py" -m "$module.capture" --assets "$assets" --seed "$seed" --arm source_chart --out "$capture"
"$py" -m "$module.seal_initial" --assets "$assets" --capture "$capture" --out "$evalpath" --candidate "$cand"
"$py" -m "$module.audit_initial" --capture "$capture" --eval "$evalpath" --candidate "$cand" --out "$o/initial_audited.json"
"$py" -m "$module.run" --assets "$assets" --native-dir "$o" --math-dir "$o" --seed "$seed" --out "$o/robust.json"
"$py" -m "$module.audit" --assets "$assets" --native-dir "$o" --math-dir "$o" --input "$o/robust.json" --out "$o/audited.json"

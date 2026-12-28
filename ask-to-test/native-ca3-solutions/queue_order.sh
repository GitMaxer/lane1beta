#!/bin/bash
set -eu
py=/workspace/scratch/e0e95cdc6630/.venv-lane1-cpu/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=/tmp/lane1-ask-popadj
for seed in 1871 1877;do
 for pair in 'consistent_reverse reverse_colors' 'consistent_balanced balanced_colors';do
 (
 read -r arm order <<<"$pair";stem="seed${seed}-${arm}"
 test ! -e "$stem-native.jsonl"
 assets="/tmp/lane1-assets-$arm-$seed";mkdir -p "$assets/data/gpt2";cp /tmp/lane1-ask-assets/data/gpt2/{vocab.json,merges.txt} "$assets/data/gpt2/"
 "$py" /tmp/lane1beta-ask-main/ask-to-test/baseline/linux_guard.py "$py" -u experiment_order.py "$arm" "$stem-trace.jsonl" driver_order.py --assets "$assets" --seed "$seed" --panel short --order "$order" >"$stem-native.jsonl" 2>"$stem.guard" &&
 tail -n 1 "$stem-native.jsonl" | grep -q '"status": "complete"' &&
 "$py" analyze.py "$stem-native.jsonl" "$stem-trace.jsonl" >"$stem-summary.json" && echo "$stem complete"
 )&
 done
 wait
done

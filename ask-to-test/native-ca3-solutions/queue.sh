#!/bin/bash
set -eu
py=/workspace/scratch/e0e95cdc6630/.venv-lane1-cpu/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=/tmp/lane1-ask-popadj
for spec in '1871 consistent short' '1871 guard_consistent short' '1871 guard_prompt_consistent short' '1877 guard short' '1877 consistent short' '1877 guard_consistent short' '1877 guard_prompt_consistent short' '1871 stock long_fragment' '1871 guard_prompt_consistent long_fragment'; do
 read -r seed arm panel <<<"$spec"
 stem="seed${seed}-${arm}"; if test "$panel" = long_fragment; then stem="$stem-long";fi
 if test -f "$stem-native.jsonl" && tail -n 1 "$stem-native.jsonl" | grep -q '"status": "complete"';then continue;fi
 test ! -e "$stem-native.jsonl" && test ! -e "$stem-trace.jsonl" || { echo "existing partial $stem; preserve and inspect"; exit 1; }
 runner=experiment.py; if test "$arm" = guard_prompt_consistent;then runner=experiment_prompt_lookup.py;fi
 "$py" /tmp/lane1beta-ask-main/ask-to-test/baseline/linux_guard.py "$py" -u "$runner" "$arm" "$stem-trace.jsonl" driver.py --assets /tmp/lane1-ask-assets --seed "$seed" --panel "$panel" >"$stem-native.jsonl" 2>"$stem.guard" || exit $?
 tail -n 1 "$stem-native.jsonl" | grep -q '"status": "complete"' || { echo "Abstention or incomplete $stem"; exit 1; }
 "$py" analyze.py "$stem-native.jsonl" "$stem-trace.jsonl" >"$stem-summary.json"
 echo "$stem complete"
done

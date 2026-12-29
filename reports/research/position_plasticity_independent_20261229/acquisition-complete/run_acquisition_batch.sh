#!/usr/bin/env bash
# Execute only after parent has frozen/published the complete 24-arm pilot snapshot.
set -u
source independent_protocol/env.sh
ASSETS="$(realpath "${1:?pass asset root}")"
mkdir -p acquisition_raw
run_one() {
 local seed="$1" arm="$2"
 python -u independent_protocol/acquisition_run.py --assets "$ASSETS" --dir acquisition_raw --pilot-raw raw --seed "$seed" --mode "$arm" > "acquisition_raw/${seed}_${arm}.log" 2>&1
}
run_one 301 stock & p301=$!
run_one 302 stock & p302=$!
s301=0;s302=0
wait "$p301" || s301=$?
wait "$p302" || s302=$?
if (( s301 || s302 )); then
 echo "Diagnostic exact stock replay failed; preserve recorded failure and stop before interventions." >&2
 exit 1
fi
for seed in 301 302; do
 for m in content_only eos_only freeze; do
  run_one "$seed" "$m" &
 done
 wait
done
# Count/norm controls rely exclusively on training receipts from actual prior arms.
for seed in 301 302; do
 if [[ -f acquisition_raw/acquisition_${seed}_stock.json && -f acquisition_raw/acquisition_${seed}_content_only.json ]]; then
  for m in count_matched norm_matched; do run_one "$seed" "$m" & done
 else
  echo "Missing required stock/content raw training receipt; matched arms unavailable for seed $seed" >&2
 fi
done
wait
python independent_protocol/acquisition_summary.py --raw acquisition_raw --out independent_protocol

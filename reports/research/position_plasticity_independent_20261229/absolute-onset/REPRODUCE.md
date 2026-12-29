# Reproduction
Use the existing pinned independent CPU experiment workspace in ../pilot-complete/REPRODUCE.md, official tokenizer assets and CPU dependency pin. Copy absolute_onset.py, acquisition_allocation.py and corresponding tests to independent_protocol/. Use the earlier raw full stock base receipts or regenerate the prior pilot locally. No native runtime source edits.
```bash
source independent_protocol/env.sh
mkdir -p absolute_onset
for seed in 302 304; do
 python -u independent_protocol/absolute_onset.py --assets /path/to/assets --raw raw --out absolute_onset --seed "$seed"
 for mode in onset reverse; do
  python -u independent_protocol/acquisition_allocation.py --assets /path/to/assets --raw raw --out absolute_onset --seed "$seed" --mode "$mode"
 done
done
python absolute_onset/summary.py absolute_onset/302_trace.json absolute_onset/304_trace.json --out absolute_onset/summary.json
python absolute_onset/allocation_summary.py --dir absolute_onset
python -m unittest -v independent_protocol/test_absolute_onset.py independent_protocol/test_acquisition_allocation.py
(cd absolute_onset && python -m unittest -v test_summary.py)
```
Scalar receipts are split into _meta.json, _training.json, _snapshots.json. These can be joined byte-exact using the metadata key_order and validated against raw_sha256. Standalone summary checks do not execute the organism. Only the native rerun verifies actual live full scores. Test on CPU only. 

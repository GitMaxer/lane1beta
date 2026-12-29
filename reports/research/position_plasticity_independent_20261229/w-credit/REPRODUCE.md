# Reproduction
Use the existing pinned independent CPU experiment workspace in ../pilot-complete/REPRODUCE.md, native source pin 4aa429014f4a06ddc96b5140081389e98d477b6b and prior research scripts. Copy w_credit.py and test_w_credit.py to independent_protocol/. The stock full raw receipts are reconstructed by the preceding independent pilot, and are required to verify full base and training receipts. The onset cross diagnostic produces onset_competition/pairs.json; the published scalar pair ledger can be used for independent endpoint verification. Source/asset hashes are those of the prior protocols. No runtime source file modified.

```bash
source independent_protocol/env.sh
mkdir -p w_credit
python -m unittest -v independent_protocol/test_w_credit.py
for seed in 302 304; do
  python -u independent_protocol/w_credit.py --assets /path/to/assets --raw raw --out w_credit --seed "$seed" --mode stock
done
python w_credit/phase_selection.py --dir w_credit --cross onset_competition/pairs.json
(cd w_credit && python -m unittest -v test_phase_selection.py)
# selection.json was produced using only stock training-form factor contrast.
for seed in 302 304; do
 for mode in guard sham; do
  python -u independent_protocol/w_credit.py --assets /path/to/assets --raw raw --out w_credit --seed "$seed" --mode "$mode" --selection w_credit/selection.json
 done
done
python w_credit/phase_selection.py --dir w_credit --cross onset_competition/pairs.json --all
python w_credit/metrics.py --dir w_credit
```

The published scalar JSONs omit raw population vectors and W arrays. Standalone phase_selection.py and metrics.py audit ordered scalar receipts and masks, including actual rounded contrast changes, not re-execution of the physical organism. All candidate readout writes are native local rank-one SGD calls; decoder selection is unchanged. The control is same norm and angle per eligible current local write, not proof of equal cumulative path or closed-loop state.

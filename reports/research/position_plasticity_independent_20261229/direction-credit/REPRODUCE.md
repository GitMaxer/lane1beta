# Reproduce
Use pinned source `4aa429014f4a06ddc96b5140081389e98d477b6b` and the public asset bundle described in ../pilot-complete/REPRODUCE.md, as in ../sensitivity/REPRODUCE.md. CPU Torch 2.9.1+cpu, SciPy 1.17.0; do not use separate Wave26 historical 2.16 environment. Copy direction_credit.py and test_direction_credit.py to independent_protocol/. Supply prior scalar fast adaptive raw receipts and prior .70 stock sensitivity receipts, plus fresh stock acquisition reference files. Do not copy private tensors or weights. This runner recreates exact native prefixes from seeds and transiently holds actual physical reads; only transparent scalar receipts are saved. It invokes the original native SGD writer once per scored event with current error and gain; the intervention changes feature direction only. Source hash and clock/owner/physical event contract verified. No change to native inference.

```bash
source independent_protocol/env.sh
mkdir -p direction_credit
python -m unittest -v independent_protocol/test_direction_credit.py
for boundary in 2 8; do
 for seed in 302 304; do
  for mode in direction sham; do
   python -u independent_protocol/direction_credit.py --assets /path/to/assets --raw raw --prior adaptive_credit --out direction_credit --seed "$seed" --boundary "$boundary" --mode "$mode"
  done
 done
done
python direction_credit/summary.py --dir direction_credit --prior sensitivity
```

The sham uses each direction run's measured actual matrix-change norm per scored position, scaling its stock feature direction before native write. Unmatched positions must remain explicitly unmatched if physical scoring diverges. All histories apart from the empty-history training positions are evaluation only; no reserved corpus or GPU. Full reruns are necessary to verify the physical replay and actual scores in the scalar ledger. Test suite uses small numerical fixtures, not a substitute for native runs.

# Reproduction
Pinned native source 4aa429014f4a06ddc96b5140081389e98d477b6b, CPU Torch 2.9.1+cpu, SciPy 1.17.0, same public assets, independent protocol and raw fresh-stock/native adaptive references as ../live-anchor/REPRODUCE.md. Copy continuation_progress.py and test_continuation_progress.py to independent_protocol/. Supply exact previously published online direction raw receipts (the candidate uses their measured per-event norm caps), previous online/core/fixed bank runner source and scalar verifier. No evaluation history labels/reads used for learning. The only modified training path is the original physically scoped rank-one W write; no inference patch.

```bash
source independent_protocol/env.sh
mkdir -p continuation_progress
python -m unittest -v independent_protocol/test_continuation_progress.py
for boundary in 2 8; do
 for seed in 302 304; do
  for mode in direction sham; do
   python -u independent_protocol/continuation_progress.py --assets /path/to/assets --raw raw --prior adaptive_credit --online live_anchor --out continuation_progress --seed "$seed" --boundary "$boundary" --mode "$mode"
  done
 done
done
python continuation_progress/verify.py --dir continuation_progress --online live_anchor --fixed direction_credit --stock sensitivity
```

The direction computes full-vocabulary anchor floor intervals and full-vocabulary maximin objective checks on lawful current and same-position training bank reads. The capped-nearest reference is recomputed at the exact same state, not inferred from final metrics. Old online per-event actual W norm is a hard upper bound (2e−5 FP32 rounding allowance), and sham uses new candidate measured actual per-event W norm. A runtime training score must be physically genuine to update the bank. Verify exact previous prefix and independent scalar receipt provenance; no raw W or reads published, only hashes/scalars. No runtime default, main/PR63, reserved corpus or GPU.

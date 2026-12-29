# Reproduction
Pinned native source 4aa429014f4a06ddc96b5140081389e98d477b6b, CPU Torch 2.9.1+cpu/SciPy 1.17.0, same public assets, independent protocol, fast adaptive raw receipts, online direction scalar receipts as ../live-anchor/REPRODUCE.md and prior source-causality full receipts (reassemble from its raw_split). Copy source_reliability.py and test_source_reliability.py to independent_protocol/. Existing model is actual Coincidence-v1, full 50,257 BPE, 516-dimensional native read. Experimental continuous source weighting occurs after individual existing cue normalization and before the original final physical input normalization/transmission. No modification of W, training, decoder logits, inference default or full native physical event path. Native query preparation identity is captured via the actual returned original pole and actual selected index per request; the experimental owner guard invokes original CA3 resolver/context only on a verified available original pole, never on a teacher-selected address. The effective resonance is attenuated to the actual transformed query affinity. This is read-only diagnostic, not persistent address binding or threshold lowering.

```bash
source independent_protocol/env.sh
mkdir -p source_reliability
python -m unittest -v independent_protocol/test_source_reliability.py
(cd source_reliability && python -m unittest -v test_split_raw.py)
for boundary in 2 8; do
 for seed in 302 304; do
  python -u independent_protocol/source_reliability.py --assets /path/to/assets --raw raw --prior adaptive_credit --online live_anchor --factorial source_causality --out source_reliability --seed "$seed" --boundary "$boundary"
 done
done
python source_reliability/verify.py --dir source_reliability --online live_anchor --factorial source_causality
python source_reliability/split_raw.py --dir source_reliability
```

Published raw receipts split into one transparent JSON list per policy with ordered key metadata and exact original SHA-256; import `reassemble` from split_raw.py, point to corresponding `raw_split/SEED_BOUNDARY`, and write its returned verified bytes to `SEED_BOUNDARY.json`. Scalar verifier checks full prior native baseline, hard0 endpoint full prior mask3 score/decision equality, raw and effective fixed/availability gains, owner guard receipts, actual source/prefix/score and true free/teacher outputs. Every extra probe starts and ends with identical observed state/W/owner/RNG/clock, via native isolated-owner rollback cache. Actual tensor weights/norms and owner identities are captured as scalar traces/digests, no copied private state. No production change, sealed corpus, GPU, main/PR63.

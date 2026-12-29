# Reproduction
Pinned native source 4aa429014f4a06ddc96b5140081389e98d477b6b, CPU Torch 2.9.1+cpu/SciPy 1.17.0, same public BPE assets, independent protocol, fast adaptive raw receipts and actual online direction scalar receipts as ../live-anchor/REPRODUCE.md. Copy source_causality.py and test_source_causality.py to independent_protocol/. The test is a temporary physical input mixture experiment within read-only evaluation. All original context computations and native full-vocab decoder retained, only already-resolved actual episodic/TDR/CA3 vector is set to zero for a fixed global mask. No teacher answer added, no W install/logit offset, no learning during probe or new default. Snapshot state/owner/W/RNG/clock equality is asserted for each extra probe, using native single-owner external evaluation backup cache only within final checkpoint. Original native training/panel full prior scalar JSON equality checked after all extra probes.

```bash
source independent_protocol/env.sh
mkdir -p source_causality
python -m unittest -v independent_protocol/test_source_causality.py
for boundary in 2 8; do
 for seed in 302 304; do
  python -u independent_protocol/source_causality.py --assets /path/to/assets --raw raw --prior adaptive_credit --online live_anchor --out source_causality --seed "$seed" --boundary "$boundary"
 done
done
python source_causality/verify.py --dir source_causality --online live_anchor
python source_causality/split_raw.py --dir source_causality
```

The published transparent receipts are split per mask, with ordered key metadata and exact original SHA-256. To reconstruct original scalar file locally, import `reassemble` from split_raw.py, point to corresponding `raw_split/SEED_BOUNDARY`, and write its returned verified bytes to `SEED_BOUNDARY.json`. Scalar verifier validates full prior baseline mask0 and all 96 trials per state, zeroed source norm/SHA for each gate, correct native training read provenance and actual physical/teacher/free scores. Original all-on panel is part of native replay ticks; count extra masked probes separately. Mask bits 1=episodic,2=TDR,4=CA3 omitted. No model selection by answer/history; source-only gate combinations are experimental causal controls, not proposed production inference. No reserved305–308, GPU, main/PR63, or default modifications.

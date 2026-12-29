# Reproduction
Pinned native CPU source 4aa429014f4a06ddc96b5140081389e98d477b6b, CPU Torch 2.9.1+cpu/SciPy 1.17.0; use the previous independent protocol and public BPE assets (../direction-credit/REPRODUCE.md, ../sensitivity/REPRODUCE.md), not the separate historical Wave26 environment. Copy live_cross.py, online_eligibility.py and their two tests to independent_protocol/. Use freshly recreated original public stock acquisition references, fast adaptive scalar receipts and prior direction/sham exact scalar receipts. No private tensors required; reads/W are transient in process and not published. All alternate histories remain evaluation only.

```bash
source independent_protocol/env.sh
mkdir -p live_anchor
python -m unittest -v independent_protocol/test_online_eligibility.py independent_protocol/test_live_cross.py
for seed in 302 304; do
 for mode in direction sham; do
  python -u independent_protocol/live_cross.py --assets /path/to/assets --raw raw --prior adaptive_credit --out direction_credit --result live_anchor --seed "$seed" --boundary 2 --mode "$mode"
 done
done
python live_anchor/verify.py --dir live_anchor --fixed direction_credit --stock sensitivity --cross-only
for boundary in 2 8; do
 for seed in 302 304; do
  for mode in direction sham; do
   python -u independent_protocol/online_eligibility.py --assets /path/to/assets --raw raw --prior adaptive_credit --out live_anchor --seed "$seed" --boundary "$boundary" --mode "$mode"
  done
 done
done
python live_anchor/verify.py --dir live_anchor --fixed direction_credit --stock sensitivity
```

The cross runner requires entire prior direction/sham scalar receipt equality before returning crossed numerical results. The bank runner recreates its eligibility memory from actual training writes only; captures after genuine scored events, keeps latest 2 per owner/case, position and target, not query evaluation reads. The independent verifier reconstructs exact bank provenance from the scalar ledger and validates full native cross diagonal hashes and decompositions. Exact score parity still requires physical replay. The per-event sham cannot start before the direction file exists; an initial failed premature invocation is excluded from physical counts. No GPU, sealed corpus, runtime default or main/PR changes.

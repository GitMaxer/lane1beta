# Reproduction
Pinned native source 4aa429014f4a06ddc96b5140081389e98d477b6b, CPU Torch 2.9.1+cpu, SciPy 1.17.0, same public BPE assets, independent protocol, fast adaptive raw receipts, and actual online direction scalar receipts as ../live-anchor/REPRODUCE.md. Copy trajectory_alignment.py, trajectory_mass.py and their two tests to independent_protocol/. Existing relevant source is native Coincidence-v1 with four physical ticks per token and 516 read coordinates. No private tensors or weights are needed. All tensor captures are transient in-process and only scalar comparisons/hashes are written; mixed fields/packet/encoder combinations are detached offline arithmetic, never replayed as physical input or installed into the model. All original native training/queries must reproduce the full existing scalar receipts exactly. Additional read-only route probes must rollback all observed state, W, RNG and clock.

```bash
source independent_protocol/env.sh
mkdir -p trajectory_alignment
python -m unittest -v independent_protocol/test_trajectory_alignment.py independent_protocol/test_trajectory_mass.py
for boundary in 2 8; do
 for seed in 302 304; do
  python -u independent_protocol/trajectory_alignment.py --assets /path/to/assets --raw raw --prior adaptive_credit --online live_anchor --out trajectory_alignment --seed "$seed" --boundary "$boundary"
 done
done
python trajectory_alignment/verify.py --dir trajectory_alignment --online live_anchor
for boundary in 2 8; do
 python -u independent_protocol/trajectory_mass.py --assets /path/to/assets --raw raw --prior adaptive_credit --online live_anchor --out trajectory_alignment --seed 304 --boundary "$boundary"
done
python trajectory_alignment/verify_mass.py --dir trajectory_alignment
```

The second stage is an actual repeat on 304/2 and 304/8 after the first physical-field observation; the nested observer verifies exact same prior whole raw receipt and original first observer scalar data after removing new mass/afferent fields. All route tests are teacher-prefix diagnostic, not free generation. Decoder state never changes outside rollback scope. Field, context, population and encoder numerical distances refer to actual real-valued tensors; categorical Mesh source index comparison is interpreted only by digest/shape equality, not cosine of index labels. No reserved305–308, GPU, main/PR63, or default changes.

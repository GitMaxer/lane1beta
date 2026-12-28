# Natural native full-vocabulary near-margin CPU screen
Exact main `5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f`, CPU public BPE 4×256, all50,257 candidates, fixed seeds71/83; source native training-event A capture and source-sphere W fit (A train only), independently reconstructed anchor hashes in raw. Existing stochastic mode explicit true, no stabilizing PV patch in this screen (stock native order). Fixed **64** disjoint public prompts per seed (48 lexical = 6 objects×4 colors×2 wrappers, 16 crossed role); no outcome-based prompt substitution, no target passed, native greedy max1 actual free decision, actual raw top3 and query/feature/score/frame hashes. Exact full owner restore after every panel, native physical clock restored each case. No hardware allocation or GPU claim. Predeclared score margin buckets .01/.001/.00001/.0000012 (last is illustrative scale relative to previous collaborator G1 residual, **not an error certificate across new anchors**).

## Actual screen (04:20 Sofia)
Both seeds guard exit0. All128 actual first decisions eventful and native raw argmax matches128/128 committed first IDs, 384 actual native physical ticks (192/seed). All64 unique BPE prompt token sequences, but only56 unique raw query, feature and score hashes per seed. **Eight mug/vase prompt pairs per seed collapse exactly** across both wrappers and all colors (distinct actual BPE sequences: e.g. mug25152 vs vase410,589). Same selected query, native feature and full score digest, and same actual first token per pair. This is native input alias on this particular lexical panel, not general semantic equivalence (all source variants intentionally unchanged). Count independent score states, not distinct strings.

| Seed | Eventful | Unique score states | Raw margin≤0.01 (prompt / distinct score) | ≤0.001 | Min observed native margin | First EOS decisions |
|---|---:|---:|---:|---:|---:|---:|
|71|64|56|2 / 1|0|.008305311|6|
|83|64|56|11 / 10|0|.001074791|26|

Neither seed reaches ≤.001, ≤1e−5 or≤1.2e−6 in fixed panel. Native stock scores margin not artificially reduced. Strongest candidates (one lexically stable representative of tied exact score group, top two unique states per seed below):

| Seed | Actual prompt | Observed raw top2 tokens | Margin |
|---|---|---|---:|
|71|The mug is painted orange. What color is the mug?|4077 / 7872|.008305311|
|71|The clock is yellow while the folder is green. What color is the clock?|7872 /50256|.011433125|
|83|A yellow mug sits on a table. Describe the color.|7872 /50256|**.001074791**|
|83|The scarf is painted green. What color is the scarf?|50256 /4077|.003376484|

The closest is ~13.7× tighter than earlier collaborator orange-kite .01473975, but on a different public source-reconstructed anchor, **not** device flip. Actual score state selection for subsequent matched-draw CPU/T4; use exact fitted owner recipe and hashes and compare stock/PV-stabilized separately, then actual shared stochastic draw and floating residual. No guarantee because previous independent G1 panel maximum matched residual does not cover these states. No protected master or artificial logit shifts. EOS allowed naturally, no inference mask.

[Probe](native_near_margin_panel.py), [raw71](seed71.jsonl.gz), [raw83](seed83.jsonl.gz), [independently recomputed summary and top5 unique candidates](summary.json), [analyzer](analyze.py). Guards peak ~835 MiB, source actual CPU same software within run, native W hashes recorded. Reproduce pinned source via PYTHONPATH:
```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 71 83; do
 python ask-to-test/baseline/linux_guard.py python ask-to-test/hardware-selection/near-margin/native_near_margin_panel.py --assets "$PUBLIC_BPE" --seed "$seed"
done
```

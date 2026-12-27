# Factorial role/referent acquisition and heldout scene transfer

Source [a1666d01d7dfccb0d9ec6ebb15177b300e8a4844](https://github.com/GitMaxer/lane1beta/commit/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844), actual current main at launch. New independent CPU seeds131 and149, full 16×1024 native Flat, real public GPT-2 BPE, five output candidates red/tan/cat/dog/EOS. No master/weights/private corpus, surrogate, external answer rules or CUDA claim. Stock native vs existing opt-in consistent ordered residual; both modes freshly constructed for each seed with exact matching initial full owner, W, non-W and tokenized rows. Four guard-controlled processes exit0; new production native evaluation budget used explicitly, no monkeypatched rollback/source changes.

## Fixed crossed design

Two families of answer identities (colors and animals). In each family, two training scenes (one short referent pair, one longer) and two heldout scenes with **whole new object pairs and wording**. Cross both assignments (u→x,v→y and v→x,u→y) with both referents (x and y). Four inputs per scene, each target exactly twice; assignment-only, referent-only or majority shortcut cannot solve all four. For example, jar↔box with red↔tan yields crossed targets red, tan, tan, red. Sixteen train and sixteen heldout prompts per seed+mode. A heldout group never appears in the fit. Panel originals and token IDs in start receipts. Fixed before observation.

Real native teacher capture for content and EOS: accumulate train events only in actual LocalProjector FP64 Gram/cross/counts, ridge .1. Inspect heldout teacher features read-only *before* fit, no accumulator, full exact initial digest verified. This is diagnostic only; not a teacher-forced heldout accuracy claim. Fit the original native W once, non-W remains exactly invariant. Free native greedy max3 tokens, recovery cap1, same query mode as teaching, actual committed IDs and learned_eos required for exact; entire fitted runtime SHA restored. No untrained free baseline in this new protocol. A fresh 1GiB native GenerationSnapshotBudget per evaluation (max payload 768MiB, live payload zero at exit, accounting valid in all 128 free calls), not a process memory cap.

## Results

| Mode | Train exact+EOS | Train scenes all 4 | Heldout exact+EOS | Heldout scenes all 4 | Heldout premature EOS |
|---|---:|---:|---:|---:|---:|
| Native stock | 16/32 | 0/8 | 0/32 | 0/8 | 28/32 |
| Ordered/consistent | **32/32** | **8/8** | 6/32 | 0/8 | 13/32 |

Both seeds stock 8/16 train, 0/16 heldout; consistent seed131 16/16 train, 4/16 heldout; seed149 16/16 train, 2/16 heldout. All 128 free attempts terminate via learned EOS, no missing-Mesh stop, but premature EOS is an actual wrong response (not success). All 128 training and 128 read-only heldout teacher positions eventful, including EOS. No full correctly answered heldout assignment-flip pairs (0/16 either mode), nor referent-flip pairs (0/16 either mode). 6/32 consistent is response-level improvement, not compositional generalization. This panel intentionally requires more than lexical copy.

## Geometry and bottleneck

Across two seeds, separately train and heldout:
- Stock: **16/16 opposing assignment-flip query and SLL feature pairs exactly identical**, even for longer queried referents. **8/16 referent-flip** query and feature pairs identical (short referents). Four of eight scenes collapse to one feature for all four cells; remaining four have two features with opposed target assignments sharing the same feature. All first-position events available. Any deterministic classifier using those exact first features has an upper bound 16/32 in either split; actual stock train achieves just that.
- Consistent: zero assignment or referent alias pairs, four distinct features for **8/8 train and 8/8 heldout scenes**. Exact feature-only ceiling 32/32, achieved on training but not the heldout test.

For the real native 516D first-position features f(swap, referent), define the target-association contrast
`d = (f00 + f11 - f01 - f10)/2`.
This is the difference of the mean features for the two balanced target labels within a scene (not a learned classifier). If a representation is additive in the two nuisance factors with no interaction, d is exactly zero and a fixed linear score cannot realize the balanced crossing on that scene. Stock d=0 on 16/16 scenes (byte-identical observed aliasing). Consistent nonzero d in all16 scenes, median norm train .2251, heldout .2072, so the lack of transfer is not caused by wholesale absence of local interaction geometry. However, the heldout d cosine to the mean same-family training-scene d ranges **−.386 to +.432**, median **−.00103**, four negative/four positive, across eight heldout scenes. Local role × assignment changes exist but their direction is not aligned with the trained scenes. This is a geometric diagnostic, not proof of sole cause or direct W margin, and small scene count makes general claims inappropriate.

This result sharpens earlier short-BPE work: fixing lexical aliases and increasing feature distances cannot substitute for a learned relational representation. Existing consistent can memorize the entire crossed training grid, but no crossed new scene passes. Do not promote defaults or tune on these heldout scenes.

## Next discriminating experiment

Separate new wording on *seen* object pairs from completely unseen object pairs using an independent factorial test, with larger train family count and heldout scene group untouched. Compare frozen native W fit under consistent to a genuinely learned role-binding mechanism, preserving same actual events and entire owner's state for evaluation; no hand-coded benchmark answers or target-specific role lookup. Require all four crossed cells on withheld scenes, native EOS evidence, and compare learned target association direction and fixed trained W margin. Before testing native physiological plasticity establish a genuinely acquired baseline for role transfer. The recently reported full-vocabulary source-sphere lexical work is a separate baseline, not evidence of this relational ability.

## Reproduce

From ledger root, exact current main pin above in a separate checkout; public BPE assets as prior studies. Linux guard 4.35GiB/300s, one process at a time.

```bash
export PYTHONPATH="/path/to/pinned/source"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for mode in native consistent; do
  for seed in 131 149; do
    python ask-to-test/baseline/linux_guard.py python \
      ask-to-test/factorial-roles/native_factorial_roles.py \
      --assets /path/to/public/assets --seed "$seed" --query-mode "$mode" \
      > "${mode}-seed${seed}.jsonl" 2> "${mode}-seed${seed}.stderr"
  done
done
```

[Independent recomputation](analyze.py), [summary.json](summary.json), four compressed receipts (teacher native features, original prompts, actual free traces, physical ticks and budget accounting), Linux guard outputs. Peak 3304–3318 MiB. No full-vocabulary, general language, consciousness, whole-organism online learning or retention claim.

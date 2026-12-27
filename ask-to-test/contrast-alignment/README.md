# Train-only covariance regularization of role association in native W

Pinned source [a1666d0](https://github.com/GitMaxer/lane1beta/commit/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844), fresh full16×1024 native CPU Flat, torch2.14.1+cpu, seeds173/191. Use actual matched crossed-diversity selected teacher credit from the [prior study](../training-diversity/README.md), 116 and122 event credits, identical per-token/position/family and preceding EOS target support; every native observation SHA checked, exact prior initial owner/non-W/W and exact prior crossed-fit whole runtime SHA. Native W only, no data leakage, no role parser. Entire new reserved object pairs and third question styles, not previous train/test prompts, 16 new and8 original train anchor prompts per seed/arm. Four arms, predeclared before any new free evaluation. 192 actual greedy native free generations, five candidates, recovery1, native CPU snapshot budget1GiB, exact non-W and fitted-owner rollback. Two guards exit0, peak3336/3340MiB.

## Objective intervention

Each arm has identical matched genuine feature/target credit (existing LocalProjector Gram/cross/counts) and ridge .1. Add PSD penalty to Gram only, not cross/counts or non-W physiology. All nonbaseline arms have identical total trace mass (10% of train-only Gram trace), no test tuning.

- Baseline = original crossed-diversity fit (exact prior fit SHA).
- Isotropic = 10% matched trace uniform diagonal.
- Target nuisance = within-target variation covariance in selected actual content features, centered per target.
- Contrast alignment = covariance of the deviation of each complete train scene's balanced first-position association contrast d=(f00+f11-f01-f10)/2 from its same-family mean; 8 complete groups per family/seed. All penalties normalized to identical trace. Encourages a fixed W projection to treat known contrasts more consistently, does not alter representation or learn physiological role gates.

## Actual free outcomes

| Arm | Seen anchor exact+EOS | New heldout exact+EOS | Heldout first correct | Heldout all4 | Median target margin (heldout) | Median signed association contrast margin |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 12/16 | 9/32 | 10/32 | 0/8 | −.2369 | −.03427 |
| Isotropic | 11/16 | 10/32 | 11/32 | 0/8 | −.1567 | −.02214 |
| Target nuisance | 13/16 | 9/32 | 10/32 | 0/8 | −.2384 | −.03326 |
| Contrast alignment | 13/16 | **11/32** | 13/32 | 0/8 | −.2429 | −.02416 |

Seed173 novel counts baseline/isotropic/nuisance/contrast 2/2/2/4 out of16; seed191 7/8/7/7. Contrast has 3 gains /1 loss across 32 paired new prompts but all-positive within-family margins drop 1/8→0/8. No robust all-four role transfer, no consistent improvement across seeds. All first native feature SHA identical to baseline in all 192 evaluations (state frozen), all first positions eventful. Improvements because W changes, not actual native feature geometry. Contrast increases later no_mesh1→2, decreases premature EOS8→5. This is a bounded small readout regularization result, not a reason to promote default or tune strength against these reserved prompts.

Next evaluate existing native role-product onset mode: calibrate native role basis from real train pair order only, no token IDs or answers in calibration operation, actual physical teacher capture and free native generation on same matched credit and matched novel scenes. Distinguish representational change from readout-only covariance.

## Reproduce

From ledger root, exact source checkout and public BPE assets. Previous matched credit raw receipts supplied, no checkpoints. One bounded process at a time (300s/4.35GiB):

```bash
export PYTHONPATH="/path/to/pinned/source"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for seed in 173 191; do
  python ask-to-test/baseline/linux_guard.py python \
    ask-to-test/contrast-alignment/native_train_contrast_alignment.py \
    --assets /path/to/public/assets --seed "$seed" \
    --capture "ask-to-test/training-diversity/capture-seed${seed}.jsonl.gz" \
    --fit-reference "ask-to-test/training-diversity/fit-seed${seed}.jsonl.gz" \
    > "seed${seed}.jsonl" 2> "seed${seed}.stderr"
done
```

[Independent recomputation](analyze.py), [summary.json](summary.json), two full generated responses and native raw score/feature receipts. No whole-organism online learning, full-vocabulary/general language or source changes.

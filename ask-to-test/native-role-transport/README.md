# Native aligned-product paired transport: train invariance versus novel role transfer

Actual source [a1666d0](https://github.com/GitMaxer/lane1beta/commit/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844), CPU fresh 16×1024 seeds173/191, 5 public BPE candidates. Existing native CoincidenceLanguageLoop aligned-product onset selected before tokens. Fit train-only event correction using the published native fit_transport function on 48 actual paired first 64D vectors per seed (same scene assignment/ref, original vs changed object/question condition). No answer ID or text input to the transport or ordered axis functions; pair metadata defines equivalent teaching view. Then ordered role axis learned from transported training onset pairs. This combines transport and recalibration (not a single-factor isolation). Same previous true teacher capture and selected matched quota as [diversity](../training-diversity/README.md), 116/122 credits. Actual re-capture native aligned-product teacher physiology, all selected events available, exact same prior initial W, calibrated architecture differs intentionally; no claim old feature transform equivalence (13/128 and15/128 exact to role-product-only comparator). Entire calibrated fitted owner and non-W rollback invariant. Actual new greedy free responses on exactly the same new object/wording scenes as earlier [contrast alignment](../contrast-alignment/README.md) and [role-product](../native-role-product/README.md). Two successful CPU guards, 48 new free evaluations, prior matched controls48 each.

Train-only paired input mean L2 .874795→.198349 (seed173) and .813068→.184088 (seed191), canonical train inputs move by at most 5.96e-8. Strong learning on the observed paired input span. Ordered role signs 63/64 and62/64 on train.

| Native onset | Anchor exact+EOS | New exact+EOS | New full four-cell scenes | New role sign correct | Median native target margin | Median association margin |
|---|---:|---:|---:|---:|---:|---:|
| Consistent baseline | 12/16 | 9/32 | 0/8 | n/a | −.2369 | −.03427 |
| Ordered role-product | 13/16 | 10/32 | 0/8 | 15/32 | −.04685 | −.08371 |
| Aligned-product | 13/16 | 9/32 | 0/8 | 15/32 | −.27712 | −.00319 |

Aligned-product new seed1734/16, seed1915/16. Training transfer map clearly aligns seen variants, yet heldout role direction remains chance-like and all-four role association still fails. Native readout association median moves closer to zero but correct target margin deteriorates; not a promotion. Both role modes retain benefit reducing premature EOS from8 to0 on this exact panel, late no-Mesh stop remains1/32. No all-four positive association margin among unseen aligned scenes. This test distinguishes paired event transport efficacy on training observations from novel object/referent generalization. Need actual learned representational transfer beyond two-perspective linear calibration; no tuning of heldout or production source.

Reproduce on exact separate source, ledger and public GPT-2 assets:

```bash
export PYTHONPATH="/path/to/pinned/source"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for seed in 173 191; do
 python ask-to-test/baseline/linux_guard.py python \
   ask-to-test/native-role-transport/native_aligned_role_product.py --assets /path/to/public/assets \
   --seed "$seed" --capture "ask-to-test/training-diversity/capture-seed${seed}.jsonl.gz" \
   --fit-reference "ask-to-test/training-diversity/fit-seed${seed}.jsonl.gz"
done
```

[Summary](summary.json), [recompute](analyze.py), two full teacher/native free receipts and guards. 3326–3327MiB peak. No external role resolver; no full-vocabulary/general language/online physiology claim.

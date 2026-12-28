# CAM CXIII — fail-closed numerical geometry and guarded fresh transfer

Source `0f7f9131a773c0395f3aebdf66c93e5215e91b321d120b105446a1502ded047e` pinned identically in isolated actual receiver and research checkout. No default, main, G3, GPU or release claim.

## Numerical defect, proof and repair

Fixed-subspace splitting subtracts the carrier projection from a unit mesh. Pure FP32 counterexample: an exact carrier basis vector previously left norm 2.079e-7 from rounding, larger than the fixed 1e-8 guard. Normalizing that numerical residual produced content-state cosine −0.4419, state projection norm 0.98684 rather than 0.70711 and state alignment 0.5353 rather than 1. Near-span input perturbed by 1e-4 still produced cosine −1.49e-4. These are detached numerical reproductions, not physical observations.

The content floor is now max(1e-8,32·eps(dtype)), appropriate to the unit-norm query. A nondegenerate candidate also must satisfy all four measured finite postconditions within 1e-5: content-state cosine, state projection norm relative to analytic gain/sqrt(1+gain²), alignment with the declared simplex state, and basis orthogonality. Degenerate and unstable cases return exact original mesh unchanged; diagnostic status is not a successful split. For the combined source variant, source contrast and split are atomic: restore the original mesh if the split cannot prove geometry, record reverted contrast rather than presenting it as applied. The ordinary valid numerical output remains unchanged (no secondary transform capable of moving verified state).

19 pure focused tests (FP32/FP64 exact span and progressively near-span perturbations, atomic source rollback, ordinary exact composition). Actual positive source contrast still requires original current native consumed source and position zero; no answer injection or external labels. The actual held native encounters in the next panel all passed geometry (not a claim that near-degenerate cases physically occurred), while detached controls cover the adversarial subspace.

## Actual fresh qualification on the hardened code

Fresh seeds 1409/1423, 4×256 native cortex, top-2, identical acquired W0, TRAIN-specific bank across two policies, same sparse polished R2, natural EOS protection, three actual held controller arms, independent audits. Four exact W-only writes, 48 acquisition records/288 physical acquisition ticks, 255 free rollouts, 2,914 probe ticks, 836 decoder frames.

| Learned phase-aligned | Simplex | Guarded split+source |
|---|---:|---:|
| Supported exact known | 6/12 | **12/12** |
| Invalid halt | 12/12 | 12/12 |
| Learned retry | 6 | 7 |
| Missed action | 1 | 0 |
| Correct among recovered | 4/6 | 7/7 |
| Unsupported known content | 1 | 0 |
| Physical ticks | 302 | 322 |

Both actual sources have 6/6 supported exact under guarded split+source, against 4/6 and 2/6. 57 verified source residual applications, zero fallbacks (observed), no unsupported content, exact owner restore. Cohort comparison across CX, CXII and CXIII (eight fresh starts, distinct pinned source versions, all research opt-in): 28/48 → 48/48 supported exact, 39/48 → 42/48 invalid halt, all 25/25 actually recovered source cases correctly decoded. Repeat seed 1283 remains negative for all earlier geometries; do not omit it if reporting all owners. Physiology/tick costs remain measured; no release promotion. Real corpus, independent semantics families, larger native geometry, successful invalid shutdown and GPU must still qualify.

Actual raw compressed archive and independent audit included. Cumulative validation recorded below.

Final validation: 3,528 CPU tests passed, 8 skipped, 15 subtests (identical pinned runtime in isolated checkout); 1,006 NightLab passed; 44 cumulative focused tests on final research checkout (including new archive and prior CX/CXI/CXII/CV checks); compileall and diff check passed.

# Wave38 memory: temporal readout, semantic ownership, diagnostics

Pinned baseline: `6a7390794a336a9ba889dcb72b88261a53503225`. CPU PyTorch 2.16.0, OMP/MKL threads 2. No G3, GPU, Kaggle, native learning-rule or checkpoint changes.

## Reproduced defects

* Public `MergedLaplaceBank(1, num_scales=2)` admitted two different time constants but selected scale 1 twice. After a unit impulse followed by six zero steps, the reported elapsed time was 0; the normal eight-scale configuration returned 5.9999998. Select distinct scales in the two-scale case, retaining the exact historical pair for three or more scales. A unit impulse now recovers all six ages within 1e-4. FP16 cannot represent the 1e-8 clamp; only the diagnostic is promoted, not the underlying recurrence. A finite FP32 pair can also overflow its ratio; log subtraction is used only in this exceptional case. Tests check finite results and unchanged owner SHA.
* `NoveltyArbiter.decide(ec_similarity=NaN)` previously returned accept with confidence 1.0 because Python min/max clamps NaN in that argument order. It is an uncalibrated similarity diagnostic, not native answer confidence. Reject nonfinite similarities, mismatch, novelty and entropy; preflight entropy in public Dual.tick before physical time moves.
* A direct word-anchor submission with a valid EC32 and incorrect two-element pre-clause trace registered word2→cell15 and modified its prototype before IndexError. A NaN EC32 submission inserted 32 NaN weights. Invalid shape/dtype, nonfinite FP32-converted EC, invalid scalar/word/learn contracts and pre-clause trace length/dtype/finite checks precede mutation. This writer currently has no callsites beyond its definition/tests; no claim that these submissions occur in G3. None of these guards makes arbitrary already-corrupt internal state or callbacks transactional.
* Native `update_concept_cells` constructed c_vec and selected top2, including one `.item()`, but c_vec was never consumed. The real output uses narrative_concept_trace and semantic-graph spreading activation. Remove the dead work only; do not activate an untested alternative halo. The ordinary learning equation and chosen winner remain identical.

## Direct paired parity

Baseline methods were loaded from the pinned commit using AST and temporarily installed over the current classes, then restored. Repeated same-seed actual public Dual.tick (20 ticks, alternating learn flag) matched full exported runtime SHA at every tick for FP32 and CPU BF16 autocast, including exact elapsed output, arbiter fields and Laplace tensor. Direct anchor20 (five repeating words, mixed learn flags, valid trace) matched full runtime SHA and winner on every operation. 8 alternating measured pairs of 200 concept updates, after two warmup pairs, had exact final SHA. Median measured CPU time on this heavily shared environment was 115.312 ms old vs 127.455 ms new (~0.90x), so no wall-time acceleration demonstrated. One unused topk and one potential accelerator host synchronization per update are removed by inspection, not a measured native GPU speedup.

## CPU gates

Targeted actual module/native integration tests: 80 passed. Broad memory/CA3/hippocampus/sleep/VSA suite: 477 passed, one skipped, one failed. The failure in memory_localization physical rollback is reproduced independently in a detached, unmodified worktree at the exact pinned baseline; the legacy diagnostic runner requests runtime restore while an outstanding SLL prediction receipt exists, which the current intentional credit guard rejects. It is not a memory patch regression; retain the guard and repair that runner's explicit receipt lifecycle separately. No failures on new tests.

## Research: effective age is not a chronology certificate

A decaying memory bank obeys (L_i(n)=\sum_j a_j\alpha_i^{n-t_j}), with (alpha_i=\exp(-dt/\tau_i)). An isolated positive impulse has two distinct observations, and their log ratio recovers its age (until numeric saturation). This is not true for a mixture. For two scales the two positive amplitudes (c_0,c_{10}) can solve

```
[1, alpha_fast^10] [c0 ] = [alpha_fast^5]
[1, alpha_slow^10] [c10]   [alpha_slow^5]
```

Actual configured two-scale alphas from the runtime bank (cast to FP64 for the diagnostic) give c0=0.2222145010017641 and c10=0.7832161715375386, max residual 1.11e-16. Thus a single impulse five ticks ago and an event now plus another ten ticks ago can have indistinguishable moments. For positive signals, log Laplace is convex in decay rate, with derivative the negative tilted mean of event ages. A two-scale log-ratio is an interval average of such means, not the newest event's timestamp; cancellations for signed EC features make chronology inference even less identifiable.

Suggested external probe (not a runtime policy): capture native state on exact seed, inject already authorized isolated impulses and controlled nonnegative two-event sequences separately, compare observed logarithmic slopes and residuals under a known single-impulse model. Report invalid/underflowed scale counts, effective age error versus attested physical ticks, rank and conditioning of the selected time constant bank. Do not recover or certify replay adjacency from the effective-age scalar, DHT temporal similarity, or this fitted inverse problem. Exact chronological provenance continues to be the independent attested step/tick receipt. Consider scale choice from conditioning over protected held-out time horizons, preserving the existing seed-specific decay bank until measured retention proves a genuine improvement. The current patch changes no decay parameters and adds no training.

Primary research:
* Shankar & Howard, *A scale-invariant internal representation of time*, Neural Computation (2012), https://pubmed.ncbi.nlm.nih.gov/21919782/ — Laplace history and approximate inversion.
* Shankar & Howard, *Timing using temporal context*, Brain Research (2010), https://pmc.ncbi.nlm.nih.gov/articles/PMC2993870/ — recovering elapsed event history using arrays of time scales, not a proof from a single ratio.
* Tiganj et al., *A neural microcircuit model for a scalable scale-invariant representation of time*, https://pmc.ncbi.nlm.nih.gov/articles/PMC7001882/ — exponentially decaying firing-rate populations and reconstructed temporal receptive fields.

No native learning/generation benefit is claimed from these diagnostics.

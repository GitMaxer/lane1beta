# CSA14 — group-delete reduced-rank ridge, exact selected receipt, negative speed

## Model and evidence contract

For weighted centered fold data, \(G=A^T A\), \(C=A^T B\), the ridge
rank objective is \(\|AM-B\|_F^2+\lambda\|M\|_F^2\) subject to rank(M)≤k
(Mukherjee & Zhu, 2011, [DOI 10.1002/sam.10138](https://pmc.ncbi.nlm.nih.gov/articles/PMC3444519/)).
Writing \(G=U D U^T\), the SVD of \(Z=(D+\lambda I)^{-1/2}U^T C\)
gives the regularized objective-whitened factors. CSA13's deleted
participant-group sufficient statistics provide fold-local G,C,mean
and regularization scale. In target-orthonormal factors \(M=P Q\),
held-group squared residual is a baseline trace plus prefix sums of
\(p_i^T G_h p_i -2 p_i^T C_h q_i\). This avoids repeated candidate
row predictions in the *approximate private CV pass*. Exact
weighted-design lambda-zero path retained, no CAL or HELD data.
Relevant separate ridge CV literature: [Liland et al., segmented ridge
CV](https://arxiv.org/abs/2211.15128) (our weighted group deletion and
fold-local lambda scale differ).

**Critical:** approximate private losses are insufficient for exact
source certificate equality because FIT score values are part of the
certificate. Every selected fraction is rescored using the original
weighted-design factors and per-row arithmetic. Conservative ambiguity
guards cover score gaps, singular-value rank boundary, one-SE compact
boundary, cancellation, offset, workspace, and exact-rescore agreement.
Original exact CSA09 selector is fallback. Final selected maps use
strict construction. Exact parity is explicitly tested, not a proof of
formal numerical error intervals. No production HKB selector changed.

## Numerical benchmark

Same source panels as CSA13, with stronger exact CSA09 rank/λ selector
and distinct conventional direct full-ridge compute control.
142 panels / **284/284 exact selected FIT score tuples, rank, λ, best,
one-SE and every per-rank map digest**; exact held numerical projections
where present. 24 current HKB FIT support fixtures,1,408 unchanged HKB
reads, scope audit digest includes exact selected FIT scores and map
digests. Actual HAPT, WISDM physical source observations, controlled HKB
fixtures. Independent participant groups; no source authenticity or
native semantic claim.

|scope (panel count)|CSA09 median ms|group-delete median ms|direct full median ms|median speedup|
|---|---:|---:|---:|---:|
|HAPT pooled multirow (12)|30.83|32.30|14.00|0.90×|
|HAPT one row/group (72)|34.65|32.38|1.83|0.99×|
|WISDM matched (12)|70.93|67.16|28.49|1.07×|
|WISDM within-context shuffle (12)|70.69|69.48|32.05|1.09×|
|HKB 6→4 (6)|23.03|39.89|9.29|0.60×|
|HKB 8→12 (6)|29.47|46.09|9.43|0.61×|
|HKB 64→64 (6)|68.66|174.72|26.12|0.39×|
|HKB 64→128 (6)|75.67|259.16|55.19|0.32×|
|synthetic 128→128 (2)|2,504.49|3,620.22|1,545.59|0.69×|

Large synthetic 12→12,64→64,64→128 median0.84/0.63/0.69×;
explicit128MiB cap, largest logical workspace68.78MiB. Exact private
selected-score rechecks max discrepancy6.551e-14 in nonfallback.
72 one-row delegates,23 near-lambda-tie fallbacks,1 invalid private
candidate and46 active successful approximate+exact-rescore panels.
WISDM modest speedup in7/12 matched and9/12 shuffled panels, not enough
to justify extra algorithmic path or second-pass cost. Direct full
remains much faster. High-dimensional low-intrinsic HKB support is
especially tied; fallback correct but slower. **No default promotion**.

## Actual HKB certificate and current-source stress

Separate test-only numeric substitution into existing strict
`align_ranked` (production file unchanged). 56 actual HKB grouped
support fixtures, exact statuses, CAL diagnostics and every accepted
`RankedAtlasMap.digest`, support digest, FIT score tuple. Low-intrinsic
32 panels:16 admitted partial and16 inconsistent validation refusals,
all strict selector fallback. Broad noisy 24 panels:10 admitted,
12 inconsistent,2 insufficient coverage; **24/24 optimized private
path completed** without fallback, exact selected scores/certificates.
26 accepted certificates total,52/52 source-current projected points
exact; prepared and strict reads exact; all26 relevant source revocations
correctly stale; independent HKB read counts unchanged. No target-held
coordinate field introduced. Broad noisy test-only alignment median
strict/new1.28× vs original strict (not strong CSA09). This does not
overturn the actual strong-control negative.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.benchmark_grouped_rank_fast  --hapt /path/hapt.zip --descriptors /path/atlas-descriptors.json --large
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.benchmark_grouped_rank_receipts
```

Compressed numerical results and exact HKB certificate evidence. Five
new tests: exact strict scores/digests, unequal groups, positive-only,
zero/isometry delegation, workspace/condition/near-tie, real HKB
certificate/current-read/refusal. Combined CSA01–14 **69/69 tests pass**.
The mathematical mechanism is valid and integrity tested, but the
measured exactness cost is stronger than its numeric savings here.

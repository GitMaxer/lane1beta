# G135 — equal-coefficient affine Euclidean versus directed geometry on actual sensor data

12 preregistered WISDM phone/watch panels (6 fresh split seeds, both directions, same underlying public 51-actor dataset, not 12 independent datasets). FIT/SEL/CAL/HELD actor-disjoint within each. Target CAL/HELD loaded after model selection and committed model digest. Real source endpoints/hash inventory verified; no synthetic HKB facts. All directed / affine / paired ridge arms share 12 dimensions, 24 binary64 coefficients =192 B, same 384 B FIT normalizers. Identity 0 B + same normalizers. Strong Euclidean affine scale+shift trained with actor-balanced contrastive loss, same regularization choices/96 optimizer steps; paired ridge is separate equal-width model; within-group shuffled controls same training dose. Two focused numerical tests verify actual squared Euclidean rank equivalence and gradient.

| Actual held scope | queries | directed MRR/top1 | affine Euclidean MRR/top1 | diagonal ridge MRR/top1 | identity MRR/top1 | SEL-selected family MRR/top1 |
|---|---:|---:|---:|---:|---:|---:|
| known |1554|.49911/463|.48672/429|.41655/322|.44103/362|.49437/448|
| unseen |782|.61408/304|.59549/282|.57046/263|.59745/293|.60431/293|
| mixed |2336|.40021/494|.38691/461|.33335/350|.35831/400|.39326/475|

MRR actor-balanced (not pooled rank). Directed beats equal-parameter affine in 8/12 known,10/12 unseen and10/12 mixed; mixed improvement ranges −.01644 to +.04784. Directed/affine mixed equal-dose sham MRR .32872/.28795. Strongest fixed directed modestly better here, not universal; independent SEL family selected directed9 and affine3, **aggregate family worse than fixed directed**, no adaptive selection deployed. All directed converged; chosen best affine only9/12 converged under same step cap. Median training94.9/124.5/10.0ms directed/affine/ridge, mixed median score1.207/.801/.851ms; no blanket latency win. G136 convergence sensitivity must pay both equal larger step limits and not change primary selection.

Rank calibration mixed group coverage both directed/affine34/132 with mean set11.25; normalized gap 97/132 vs103/132, mean15.92 vs16.28. Known rank123/132 and125/132 with mean11.17/11.15; unseen rank132/132 but mean5.94 (almost all candidate inventory), no useful guarantee. CAL known-domain group conformal policy does not reliably transfer to mixed unseen inventory. Numeric candidates never factual or native authority. No natural-language/physical generation claim.

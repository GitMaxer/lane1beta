# GOA-Orange G01 — Temporary oriented constraint algebra

Status: detached research, not a HKB fact writer, not a graph search, not an active native runtime path. Source identity/version pins must originate from the caller's authoritative HKB view. No mapping between external HKB receipts and native acquired-page authority is inferred.

## Mechanism

Inspired by [GeometrE (2026)](https://arxiv.org/abs/2505.12369), represent local hypotheses as oriented intersections `l <= A x <= u` with explicit exclusions. Under a qualified orthogonal chart transform `x' = R x + t`, transform the constraint matrix to `A R^T` and bounds by the same translation. This retains the full orientation rather than approximating it by an axis-aligned box. Combining constraints is intersection; exclusions use explicit ternary negation. A numerical boundary band is unknown, and an ambiguous row is never silently accepted. Conflicting or stale source versions refuse before computation. The caller must establish the actual chart transform and source authority; the algebra does not establish truth or transitivity.

A progressive conjunction evaluates only rows that have not already been rejected. Independent CAL rows determine constraint order by estimated rejection per dot product. Every source is still qualified before any work, including those skipped for numerical evaluation. The dense implementation is the exact reference with the same region geometry; fixed-order progressive is an additional strong control.

## Measurements

- Unit tests: 7/7, including 600 chart-reorientation checks, overflow refusal, immutable arrays, conflicting source versions, exact progressive/reference decisions and stale exclusion rejection.
- Synthetic geometry, 3 seeds, 8D and 64D, 4,096 and 32,768 held points per panel, 24 panels: 442,368/442,368 exact decisions. Median logical constraint work 17.10% of dense (fixed progressive 58.58%). Median measured CPU speed 1.99x over dense, 1.81x over fixed progressive; candidate arrays identical, extra order is 40 bytes. Calibration overhead and query break-even reported per panel; no physical HKB reads were involved. Not a benchmark of full organism or scientific discovery.
- Real [HAPT](https://doi.org/10.24432/C54G7M) 29 participants and six manually annotated posture transitions, participant-disjoint FIT/CAL/HELD within each split and entire transition pair withheld from FIT/CAL. Same learned whitening, dimensionality, model bytes, one calibrated threshold: box vs strong whitened Euclidean ellipsoid. Unseen pair top-1 188/240 vs 193/240; among accepted hypotheses 57/69 vs 55/66, respectively. Seen pairs top-1 970/1200 vs 994/1200, accepted correct 292/346 vs 300/350. Both admitted errors in HELD despite zero-error CAL; geometry and calibration cannot be treated as evidence of truth. **Do not promote the box metric above Euclidean on this dataset.** Subjects recur across split seeds; aggregate counts are paired diagnostics rather than independent trials. No native 64D, HKB or RACR benefit is inferred from this result.

## Reproduction

From repository root, NumPy available:

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange_integration.test_region -v
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_region
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_hapt_region --hapt /path/to/uci-hapt.zip
```

HAPT archive SHA-256 `4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09`; dataset CC BY 4.0, Reyes-Ortiz et al. (2015). Uses the existing exact-pinned Orange HAPT loader. Raw participant archive is not committed. JSON reports contain all panels and source/memory/cost qualifiers. This component is a geometry operator, not a globally encoded relation database.

# Y225 — verified implicit Walsh inverse

**Detached candidate.** On actual HKB-04 bound pages from three new seeds 9833/9839/9851, 48 source-qualified held states per seed, 18 pages at 256D/512D, 288 slots and 1,152 facets were decoded against stock SVD and source observations. Max absolute Gram difference vs dense real basis 1.11e-16; max decoded value difference 8.37e-15, no mismatched masks/levels, no fallback on these pages. Three focused tests passed, including tampered signal/factor, stale M and reuse of the same layout after independently witnessed correction. The actual current page signal remains causal. No factual or native activation claim.

| Width | Pages | Full page stock→warm plan (aggregate ms) | Compile ms | Packed all plans vs all per-address duals (bytes) |
|---|---:|---:|---:|---:|
|256|12|93.71→24.25 (3.87×)|40.11|1,830,340 vs 4,736,130|
|512|6|215.99→26.71 (8.09×)|98.02|3,635,747 vs 9,454,722|

Measured single-thread Python 3.12.16 / NumPy 2.3.5 / SciPy 1.17.0, includes global content/source validation on both serving paths; plan compilation includes content verification and exact integer spectra. Warm plan bytes about 61% smaller than **all** stock per-address duals, but still much greater than the actual distributed page payload. Peak traced allocation on largest measured page 788,384→635,592 (256D), 3,149,672→2,521,284 (512D). Important negative: analytic Gram (9.93 and 31.51 ms summed) is slower than dense BLAS Gram on already materialized A (3.65 and 13.98 ms); do not claim the integer transform itself speeds compilation or general HDC beats flat models. Warm gain comes from reusing a fixed layout factor and avoiding repeated dense SVD. Single-read compilation+serving measured below stock in aggregate here but no universal claim; repeated reads justify the plan. It stores no decoded values.

The Cholesky candidate checks condition/residual and original field admission; it is not a formal rounded-constraint equivalence certificate for arbitrary ill-conditioned or boundary cases. Original SVD remains fallback. Exact values are numerical tolerance, not bitwise. [Raw results](results.json), [math](PLAN.md).

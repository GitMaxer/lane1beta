# G97 — independent post-selection group residual envelope
A G95 source phase cell encloses only the numerical source-projected map. It does not bound an unknown target chart. G97 uses a distinct third paired actual HKB support set after FIT and selection-CAL; verifies current exact source frames and closes caller/actual witness groups across all three sets. Each group contributes its maximum wrapped residual across supplied rows/planes; rank ceil((m+1)(1-alpha)), exact rational alpha. If rank exceeds group count, full circle rather than an invented finite confidence bound. Sum the source arc radius and this residual radius, clipped to .5 turns. Query source is current and disjoint identity/group; no target HELD read, no authority or verification of exchangeability. A source change invalidates exact proof even when value is unchanged.

Mathematical motivation: [Romano, Patterson & Candès 2019](https://arxiv.org/abs/1905.03222) split calibration; [Lee, Barber & Willett, hierarchical data](https://arxiv.org/abs/2306.06342) warns about grouped/repeated samples; [Tibshirani et al. 2019](https://arxiv.org/abs/1904.06019) shows shift requires extra assumptions or likelihood ratios. This implementation uses only ordinary exchangeability of group maximum scores conditional on the fitted model; no conditional or shifted guarantee and no claim actual HKB provenance establishes statistical exchangeability.

Controlled actual HKB fixture: six seeds, 2/9 facets, 32/128 phase planes, 6 FIT/3 selection CAL exactly induced geometry. Third residual groups 4/9/19, noisy independent held groups and separately fourfold held-only perturbation; 144 panels ×6 held =864 projections. These are authored observations, not natural semantic data. Simultaneous all-plane coverage (144 held per cell):
| Held regime | groups | independent coverage | mean radius | informative held | total calls |
|---|---:|---:|---:|---:|---:|
| matched |4|144/144|.5000|0|3888|
| matched |9|136/144|.3664|144|5328|
| matched |19|135/144|.3552|144|8208|
| shifted 4x |4|144/144|.5000|0|3888|
| shifted 4x |9|55/144|.3664|144|5328|
| shifted 4x |19|46/144|.3552|144|8208|

Uncalibrated source projection and naïve reuse of exact selection CAL each covered 0/864; full circle covered all but carries no directional information. Median projection ~57–80ms including 27–57 actual source reads. Shift control decisive: no guarantee outside exchangeability. Current source revision, group collision, insufficient sample, cold restore, exact proof and read cap tested. Only a research uncertainty interface; no activation.
Reproduce `python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_calibrated_fpe_alignment`.

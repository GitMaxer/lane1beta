# G37 – GOA spatial probe ordering with independent HKB decision

Pin [HKB-U14](https://github.com/GitMaxer/lane1beta/blob/8cfbb195f8884e46a73074b7478d3adc4c03ca13/docs/U14_RESULTS.md)
at commit 8cfbb195f8884e46a73074b7478d3adc4c03ca13. Astra had already
tested max/mixed/sequential/random alternatives; do not duplicate them
as discoveries. Test distinct deterministic *geometric coverage* using
the same frozen HKB checker, discovery, audit, acceptance thresholds and
four measurements. GOA only emits explicit probe indices, never facts.
- Facility: normalize explicit eligible coordinates, greedily choose
  four representative points minimizing total nearest squared distance.
- Stratified: when ≥4 candidate predicted corrections exceed existing
  tolerance, restrict pool to those; split by predicted amplitude
  quartiles and select a spatial representative per bin, no answer
  reads before all four indices locked. If fewer, original pool.
- Compare all original U14 controls, with/without existing restriction
  using the same measurements. No algorithm/branch/authority changes to
  HKB. Dedicated benchmark process hook exposes two extra ordering
  policies while using unchanged HKB screen/transfer. Exact source SHA
  pins checked. No native step or graph search.

108 new paired synthetic worlds (14600–14611, 9 mechanisms), 6,450
discovery collisions; exactly4 measurements/world/arm. Parent RMS .004953.

| Ordering | K/N | Confirmed groups | False admissions | Held RMS |
|---|---:|---:|---:|---:|
| Random | 47.16% | 46 | 12 | .004533 |
| Random + existing local restriction | 48.22% | 47 | 12 | .004526 |
| Four maxima | 32.05% | 35 | 12 | .004712 |
| Sequential + restriction | 43.47% | 44 | 12 | .004629 |
| GOA facility | 39.97% | 41 | 12 | .004628 |
| GOA facility + restriction | 47.18% | 47 | 12 | .004585 |
| GOA stratified | 48.39% | 47 | 12 | .004512 |

Stratified retains 1,054/1,187 viable gaussian collisions vs random975,
max0, sequential-local737. But strongest random-local baseline nearly ties:
only +11 total collisions (+0.17pp, descriptive paired block bootstrap
[0,+0.53pp]). Original random vs stratified +1.23pp, interval [0,+3.78pp].
All arms have same33 newly broken test outputs and same12 false admissions,
all caused by regime inversion *after* probes; all pre-probe identical
pairs verified. No policy explained ring, rare or noise cases. No HKB truth
or physical discovery claim.

GOA facility/stratified pair-distance computation ~39.2/39.1M entries over
all worlds, median numeric workspace75.2/59.8KB (bigger on empty-owner
parent control menus), median selection1.38/.94ms. Full screen median
29.72/25.54ms vs random18.53ms (same432 observations). Facility loses;
stratified gains too little over strongest cheap control to justify default.
This tests a useful geometry-specific mechanism at the HKB–GOA boundary
without confusing maximum disagreement with typical validity.

Reproduce: extract pinned reference source (hkb/ and experiments/) into a
separate read-only directory, then run:
python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_hkb_probe_coverage --reference /path/to/pinned/reference

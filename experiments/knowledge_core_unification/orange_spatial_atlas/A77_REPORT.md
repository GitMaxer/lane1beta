# A77 | Unknown-cardinality geometric cleanup and interference cancellation

A74–A76 measured recall@true-k only. A77 removes the cardinality input:
full 107,519 candidate universe, score threshold, maximum 16 outputs
for both methods. No source count, target label, score masking (except
avoiding repeated selected atom), or observed endpoint is passed to the
decoder. One-pass ranks once; residual peel uses nonnegative least-squares
refitting of chosen atoms and recomputes geometric scores until threshold
or budget. This is inspired by the superposition/capacity analyses
https://arxiv.org/abs/1707.01429 and https://arxiv.org/abs/2301.10352
and interference cancellation work https://pubmed.ncbi.nlm.nih.gov/37187162/.

For independent random unit phases and fixed query, variance of real
inner product is ||q||²/2. Ideal one-shot subgaussian union bound gives
threshold sqrt(2 ln(107519/.05)) = 5.4002 standard deviations. Adaptive
residual selection is not certified by that fixed-query bound. Separately
CAL chooses thresholds at empirical precision ≥.99 and ≤.05 erroneous
query fraction on clean and .35 noise, allowing abstention. .7 stress
not used in calibration. Three fresh source-entity disjoint splits,
384 HELD queries with 2104 observed target instances, 192 singletons.

## HELD at relative noise .35 (correct output atoms / false output atoms)

| C width | dense onepass → peel | equal+energy onepass → peel | sqrt+floor+energy onepass → peel |
|---:|---:|---:|---:|
|64|19/0 → 19/0|84/0 → 92/0|53/1 → 64/1|
|256|475/4 → 615/3|398/1 → 484/3|480/4 → 601/3|
|512|929/8 → 1177/8|646/3 → 810/4|727/6 → 974/3|

At 512 local sqrt-floor-energy selected peel returns 974/2104 targets
vs 727 onepass (+34%), three false atoms, 343/384 exact whole sets vs
296, 191/192 strict singleton vs 190. Dense peel returns more correct
atoms (1177) but fewer exact whole sets (293) and singleton (149).
At same fixed ideal-null threshold, local moderate hits 701→844,
false1→2, exact sets299→334. Thus benefit is not solely threshold
selection. On .7 stress local chosen peel yields 755 correct/3 false,
324/384 exact sets. On clean local selected peel 1048 correct/0 false,
349/384 exact sets. 64D coverage collapses under conservative cleanup;
it is not a robust general representation at this full candidate scale.

This reduces interference in a fixed observed-relation geometry, but
does NOT enforce source truth. Some false outputs remain, and the 16
output cap limits large sets. Actual complete-relation revocation is
separately audited by A78. Repeated full scans are more expensive;
latency optimization and empirically calibrated stop conditions remain
open. No claim of unseen semantic acquisition, native advantage,
or production default. See A77_RESULTS.json for all thresholds/panels.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_open_cardinality_atlas --xml /path/to/english-wordnet-2025.xml.gz.
Source https://en-word.net/static/english-wordnet-2025.xml.gz,
pinned SHA-256 (CC BY 4.0 + WordNet license).

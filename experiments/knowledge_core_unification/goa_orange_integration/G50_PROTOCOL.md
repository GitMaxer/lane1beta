# G50 — shared unknown-query cancellation

G49 independently bounds each distance. For a common unknown query q, the
difference between two distances cancels ||q||². Exact pairwise upper bound
for known a,b is max over query simplex vertices of d(q,a)-d(q,b).
If a is unknown and b known, max is 2-min_vertex d(q,b); if a known, b
unknown, max is max_vertex d(q,a). Both unknown yields 2. When query
known, independently subtract the opposing distance bounds. Weighted
sum per facet is exact over independent product-simplex completions.
Exclude candidate only if another's upper difference against it is strictly
negative (floating margin retained). Restrict to original possible set,
explicit cap 64; no extra HKB reads. Refused identities still preclude
a complete winner. No inference of missing geometry.

Same G49 external held scope/mask and full-distance oracle, paired exact
comparison; additionally eight untouched random split/mask seeds
(22103,22109,22123,22129,22133,22147,22153,22159). Same independent actor
groups within each split, fixed mapping and masks, no learned parameter or
CAL selection. Report exact retained oracle, singleton correct count, possible
set size, pairwise work, elapsed time, cost vs G49. New seeds are not new
actor cohort. No default activation if marginal improvement/budget.

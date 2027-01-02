# G58 — conservative shared-query improvement ceiling

For incumbent A and rival B, independent difference upper is U_A−L_B.
When query facet q is observed, exact shared-query difference is equal
to independent bound (before outward padding). When q is missing and B
is missing, also equal: B may equal q. When q is missing and B observed:
- A observed: max_v [d_A(v)−d_B(v)] >= max_v d_A(v)−max_v d_B(v)
  by evaluating at the vertex maximizing d_A.
- A missing: max difference = 2−min_vertex d_B, improvement over
  independent2 at most max_vertex d_B.
Thus maximum improvement is bounded by the sum of weighted maximum
vertex distances of only the rival's actually observed facets where q
is missing. Never include a value for unread role. Include conservative
outward padding for independent-vs-star numeric arithmetic. If independent
gap > this ceiling, star cannot strictly dominate rival; do not compute
its star terms, preserve a valid nonnegative independent upper.
Actual current source/read/proof logic unchanged. No learned ranking.
One additional FP64 scalar per candidate, accounted in existing star byte
cap, optional disabled default. No change if all queries complete.

Predeclare actual HKB controlled G54 worlds (equal and strong base weights,
3 fresh seeds×8/32/64/128 candidates), high cap exact source/read order,
candidate, proof bit parity except computation telemetry; default cap
safe candidate parity and work. Random independent mathematical tests
including all missing masks, 1..64 facets, large/small weights, near-ties.
Real MHEALTH G54 same held actor/masks/queries and explicit simulated role
reads; paired fresh star vs ceiling, optionally current incremental numeric
terms in separate audit. No held selection. Measure star terms skipped,
actual/simulated source calls, extra memory and CPU including ceiling;
high missing should cheaply refuse but no known geometry imputed.

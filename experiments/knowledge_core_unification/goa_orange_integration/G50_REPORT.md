# G50 — common-query dependent distance geometry

When a query contains unknown facets, separately bounding distances treats
the same missing query coordinate as if it were different for every
candidate. G50 cancels the shared quadratic term, obtains exact pairwise
distance-difference bounds on product-simplex domains, and excludes only
strictly dominated candidates. It never completes the missing query, or
asserts relationships. It reuses G49's current source frames, with explicit
64-possible-candidate work cap; no extra HKB reads. Disabled by default.
6/6 G49/G50 tests including 256 random feasible completions, vertex extrema,
constructed strict improvement, live source digest and read count parity.

External fixed masks repeated and fresh new split/mask seeds (not new
actors): both 9,216/9,216 true geometric winners retained. For 10% missing
in query and candidates, separation 153→180 /1,152 (all correct), mean
possible set 6.40→4.76; fresh seeds 156→176, 6.54→4.82. For 25% missing in
candidate, 18→19 and 30→32. At 50% or missing entire device there is almost
no gain; complete queries need no pairwise work. Total separated paired
seed queries 599→627; fresh seeds 620→642, zero false singleton. Additional
mean CPU .50–.56 ms for masked-query panels including validation/refinement,
therefore do not automatically run this for heavy missingness. No claim
of recovered physical or semantic knowledge.

G50's exact bounds impose a mathematical exclusion criterion, distinct
from learned ranking and from HKB authority. A refused or unread target
cannot become a complete winner merely because the remaining geometric
intervals separate.

# G128–129 — constructive irreducible calibrated numeric-set ambiguity

Locked G113 WISDM HELD geometry, 72 queries, actual source/target records verified before controlled masking. 576 comparisons (two scopes, two caps, guard off/every four rounds). Each ordinary interval enclosed the actual unmasked numeric calibrated set; every returned witness was independently recomputed with actual observed coordinates and both hypothetical missing completions. All assertions passed. No source owner or factual validation.

| Mask | cap | witnesses / 72 | ordinary exact sets off/on | mean bits off/on | median ms off/on | mean prefix wire B off/on | mean extra canonical witness B |
|---|---:|---:|---:|---:|---:|---:|---:|
| one candidate entirely absent |4|69|0/0|572/237.33|96.51/342.84|178.81/137.19|13151.71|
| one candidate entirely absent |8|72|0/0|1144/241.78|245.26/357.35|250.07/137.79|13747.51|
| every candidate one facet absent |4|57|1/1|571.56/403.33|96.65/681.29|182.47/162.07|12904.22|
| every candidate one facet absent |8|66|1/1|1135.56/468.44|227.00/643.60|253.26/170.33|14943.76|

The witness is constructive, not statistical: the same candidate is guaranteed included under one legal missing completion and excluded under another, uniformly over all remaining known cell coordinates. It does not claim what the missing source actually contains. No further observed-cell refinement can make the numeric calibrated set unique under those two admitted alternatives. It is an optional refusal diagnostic, disabled by default.

Important negative result: although source-prefix bits fall 29–79% in these masks, canonical witness proof payload is much larger and CPU slower. As a standalone transport this loses; not a latency or total-wire win. G130 will try call-local exact caching and a compact replay-verifiable receipt conditional on identical receiver model, complete candidate identity inventory and current source-prefix cells. No HKB reads/ticks occur in this detached benchmark.

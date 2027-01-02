# GOA-YELLOW · exact precharged immutable graph construction

## Mechanism and accounting

New builder separates structural adjacency construction from HKB's existing
current-source/version/closed-view pair classification. Previous FactGraph
classifier and CompatibilityGraph unchanged.

- `build_from_pair_receipts(ids,receipts,budget=...,receipt_type=PairReceipt)`
  checks complete canonical ordered pair coverage including unknown, exact
  classification enum, coordinates and duplicates before producing masks.
  Coverage is shape-only, not authentication that labels came from HKB.
- `build_from_explicit_pairs(ids,compatible_pairs,forbidden_pairs,budget=...)`
  consumes the classifier's existing positive/forbidden tuple output;
  rejects reversed duplicates, overlap, self and foreign IDs. Unknown by
  omission is a structural graph only, not current-HKB closure proof.
- `build_from_masks(ids,rows,forbidden,budget=...)` accepts immutable
  graph-width masks; oversized integers rejected by bit_length before
  popcount/bitwise processing. Self/overlap, direction counts and original
  constructor symmetry validation remain mandatory.
- `assemble_masks_from_pair_receipts` separately charges assembly if masks
  are not already supplied. No direct-mask-only cost may be presented as
  end-to-end creation if assembly was necessary.

All bounded loops, mask updates, tuple materialization and the entire
original CompatibilityGraph constructor's bounded shape/ID/row/
directed-entry validation schedule prepaid before execution. Constructor
cost depends on actual positive + forbidden directed entries, not all
possible pairs. Original validating constructor is never bypassed.
Declared scalar/graph-width-word schedule is deterministic; it is not
exact CPU instructions, wall time, HKB read cost or physical ATP.
Budget-exhausted/refused receipts contain no graph; no partial shape
closure flag accepted. Shape coverage and successful structural build
never substitute for current HKB provenance authentication.

## Qualification

Locked protocol SHA256
`6bdd4b4f16d73eabeea9c340fa03a53f1fd236cc219b0504bea955da391d5785`.
5/5 new test groups; **41/41 combined prior operator/audit/builder
suite**. All 761 undirected three-state graphs n=0..4, and 25 random
permuted graphs n5/8/16/64/128, exact graph parity with original constructor
for all routes, exact required budget passes and one less refuses, zero
refuses. Tamper controls: incomplete/excess/reordered/duplicate pair,
unknown classification label, foreign/self/reversed duplicate/overlap,
even-count asymmetric masks, odd symmetry count, malformed/oversized
integer, invalid/duplicate IDs, unbounded-input container refusal.

Pinned actual typed HKB implementation root reference SHA256
`68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`.
Three distinct authored fixtures: functional repeated/conflicting values,
same-source typed join vs unknown, multi-scope graph and foreign record
refusal. Actual current FactGraph classifies each; all new builders
reproduce its validated masks; original HKB version preserved; stale
scope/version path refused upstream. This validates current typed-map
representation, not native organism computation.

## Fresh comparison

60 graphs ×4 routes = **240** measured build rows, all parity/cutoff
verified. Identical previously computed pair classification n+pairs
for every route; old declared constructor shape reserve 3n+4*pairs.
This comparison is accounting headroom, not measured execution-speed
ratio: the old shape reserve and new more granular operation meter
represent different declared costs. No retroactive claim that prior
solver timing or native cost was measured incorrectly.

| Route | Exact build work aggregate | Constructor subcharge | Same classification + build | Fits old build reserve /60 |
|---|---:|---:|---:|---:|
| Complete pair receipt replay | 4,854,580 | 1,981,444 | 4,986,832 | 0 |
| Explicit classified pairs | 3,912,192 | 1,981,444 | 4,044,444 | 1 |
| Direct already-materialized masks | 2,044,336 | 1,981,444 | 2,176,588 | 9 |
| Receipt assembly + direct masks | 4,917,472 | 1,981,444 | 5,049,724 | 0 |
| Prior shape reserve | 526,056 | not separately metered | 658,308 | definition |

**Strong negative for replacing old reservation as a budget-saving
optimization under the new charge schedule.** Sparse *already supplied*
direct masks aggregate116,619 vs131,514 old shape, and9/15 fit (other
families0/15), but sparse assembly+direct566,677 erases gain. Explicit
pairs 1/15 sparse fits; all dense, forbidden-heavy and functional cases
exceed old shape in every route. No relabeling a more detailed cost
schedule as CPU regression or speed. Constructor still scans both
directions of every positive/forbidden edge and is deliberately fully
prepaid; receipt replay additionally scans every unknown.

Actual HKB fixture build units:

| Fixture | n / positive / forbidden | Classification work | Old build reserve | Closed receipts | Explicit | Direct supplied | Assembly+direct |
|---|---|---:|---:|---:|---:|---:|---:|
| Functional | 6 / 4 / 3 | 21 | 78 | 558 | 435 | 360 | 675 |
| Typed joins | 7 / 4 / 0 | 28 | 105 | 577 | 358 | 350 | 712 |
| Multiscope | 4 / 1 / 1 | 10 | 36 | 259 | 204 | 204 | 340 |

All original HKB versions and exact pair masks preserved; none fits old
shape under the new granular charge. Wall timings are observational,
recorded separately in JSON, no native or overall CPU speedup claimed.

## Recommendation

Do **not** substitute this as a small-cap optimization. It is an opt-in
transparent precise-meter construction mode if a downstream workload
requires the detailed declared operation schedule, with explicit
refusal for insufficient remaining budget. If used, charge
`receipt.work` once; preserve classification and audit/solver counters,
and only run a search when `receipt.ok` and independently qualified
current HKB closure are both present. Do not rely on supplied graph
masks as HKB proof.

Future separately preregistered alternatives: integrate canonical
receipt validation/mask updates into the classifier's existing pair loop
with no replay (charge additional actual mask updates), or build an
independently validated immutable mask constructor that explicitly proves
symmetric/self-free/overlap-free adjacency without per-directed-edge
Python loops (e.g. bit-matrix transpose checks). These would need complete
parity and fail-closed tests, not bypass the existing constructor merely
to cut work. Current conservative negative retained without tuning.

Artifacts: `graph_builder.py`, `test_graph_builder.py`,
`benchmark_graph_builder.py`, `GRAPH_BUILD_PROTOCOL.md`,
`GRAPH_BUILD_BENCHMARK.json`. Earlier modules and root classifier frozen.

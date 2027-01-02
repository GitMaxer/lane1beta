# GOA-YELLOW: exact linear mutual-SCC reachability specialization

## Strict eligibility

The complete caller-authorized, current HKB catalog is independently validated through the pinned HKB binding. The query-local relevant declaration closure must contain exactly the following grammar (role names arbitrary):

- `h ← m` (fold);
- `m ← h,e` (left-oriented) **or** `m ← e,h` (right-oriented);
- optional `h ← e` (explicit edge seed).

Roles `h,m,e` must be distinct homogeneous, set-valued/nonfunctional roles, and `e` must be extensional (no relevant declaration producing it). All actual observations of `h` and `m` remain seeds, including a direct `m` observation when the optional seed law is absent. Any additional relevant competitor, guard, recursive edge, functional derived role, stale law or different grammar is refused/ineligible, not silently simplified. Unrelated admitted declarations are not activated. HKB prohibits direct same-head recursion; the exact mutually recursive grammar is supported by its actual `Law` API.

## Exact closure and compact witnesses

Write `H(a)` for the set of observed head values at subject a, `M(a)` for observed mutual-role values, `E(a)` for the actual observed edge successors, and `B(a)=H(a)∪M(a)∪E(a)` if the seed law exists, else `H(a)∪M(a)`.

- **Left**: root answer is the least set containing `B(a)` and closed under outgoing E edges. A multi-source predecessor forest has roots at actual seeds, and each extension records the exact current edge receipts.
- **Right**: root answer is the union of `B(u)` over all vertices reachable from a by zero or more E edges. One root predecessor tree over reached subjects plus a seed pointer per distinct output value retains sufficient ordered provenance. No quadratic table of every suffix subject's derived values is necessary.

Every root or seed carries actual source/version/scope receipts (all current corroborating rows). Observed direct head values are explicitly preserved with observed status. Rank is 0 for direct head observations, 1 for an observed mutual/edge seed folded to head, and increases by 2 per extension (advance then fold). The right tree stores `2*depth`; output rank adds the seed step where required. `expand_linear_witness` is a bounded diagnostic reconstruction of the actual ordered observed and conditional-law steps for one output. No all-witness source independence or HKB law support is asserted.

The independent verifier does not rerun derivation. It validates each predecessor link, strict rank, exact actual observed receipts, all seed slots, completeness of outgoing current edge slots for every reached vertex, and exact output union with observed/derived status. Rooted rank induction proves soundness; closed reachability containing all seeds proves completeness. Omitted seeds, vertices, output values, forged links, stale pins or mislabelled observed results fail. `certified_linear_read` pools read and independent verification work under one cap; no partial or unverified result is emitted. All traversal is query-local and read-only; no HKB global graph scan or persistent memory. Logical work and bounded record counts are not physical energy or CPU time.

For this restricted grammar the forest and output pointers are linear in reached vertices and distinct output values, with edge/receipt inspection proportional to actual local edges and rows; sorting output incurs the explicitly charged comparison-scale cost. The bounded observed-row cache is query-local and disposable. The general positive recursive delta engine remains the correct alternative for other supported grammars.

## Qualification

External actual HKB core pinned to Git blob `c12d8d80ba42bc11f46d0aafb0dc9f00253e2f31`, never vendored. 7 actual-HKB pytest groups pass, including both orientations, no-seed cycles, direct remote observations, stale/revised snapshots, ineligible grammar, witness/receipt tampering, omitted output/tree, every lower integer combined cap, and expansion limits. 240 fresh random actual-HKB fixtures include independently varying graph topology, seed law presence, direct head/mutual observations, source corroboration; both specialization and strong general delta with independent full certificate matched the global finite closure oracle on all 240, with 1,055 ordered expanded witnesses independently checked against actual rows/laws. Every random fixture used less pooled logical work than general delta (median 0.5575×; range 0.126–0.917×).

40 independent chain/cycle/branch/dense scaling fixtures (12–144 nodes, both orientations), actual pooled read+independent certificate at identical work and structural caps:

| Total logical units | Linear forest | General delta |
|---:|---:|---:|
| 512 | 0 | 0 |
| 2,048 | 19 | 4 |
| 8,192 | 35 | 16 |
| 32,768 | 40 | 27 |
| 131,072 | 40 | 31 |
| 524,288 | 40 | 37 |

At full 1M cap, linear 40/40 complete; delta 38/40 (structural caps on dense right recursion). Right-oriented 96 chain total 4,541 vs 171,723 (37.8× less work). Right-oriented 144 chain total 6,844 vs 378,721 (55.3×), compressed tree+output entries 287 vs 20,593 general proof nodes; entries are not byte-size equivalents. Left-oriented 144 chain total 4,692 vs 14,761 (3.15×), because general left-oriented demand is already compact. Right144 dense total 30,868; general delta cannot finish under rank/value cap. 7 deliberately ineligible negative families emitted no result (guarded/functional/stale/competitor/intensional edge/wrong query/nonlinear recursion). No false result and no partial certified output on all equal-cap runs.

## Reproduction

```sh
GOA_HKB_ULTIMATE_CORE=/authorized/core.py python -m pytest -q goa_yellow/test_linear_recursive.py
python -m goa_yellow.benchmark_linear_recursive --hkb-core /authorized/core.py --out LINEAR_RECURSIVE_RESULTS.json
```

Not yet a runtime integration, not universal recursion acceleration, not a second knowledge store, and not a native geometry or physical execution permission. The specialized grammar eligibility check is mandatory before every cold read and independent certificate. The user-specified simple direct-read path remains outside this operator.

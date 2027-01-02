# GOA-Orange · CSA-07: current HKB ranked partial atlas

**Status:** detached opt-in candidate geometry, no HKB facts written,
no decoder/ZAP/native mapping or execution authority. Integrates CSA-06's
rank-limited mathematics into actual HKB directional query/receipt contract.
Unlike a mean-filled numerical diagnostic, the live current projection has
**no full target point field**. It returns only the target overlap basis,
coordinates in that basis, affine reference origin, and explicit unknown
target rank.

## Contract and dependency scope

- Existing HKB atlas regions may have different dimensionalities and
  different ordered facet labels. Pair solely the exact verified shared HKB
  anchor identity, not nearest geometry, not global semantic slots.
- FIT/CAL anchor sets disjoint; all source-group IDs across both views
  checked. Anchors with any overlapping witness groups are coalesced into
  one FIT component using a small dependence union-find on receipts
  (no knowledge graph traversal/search). Rank and lambda selected by
  whole component holdout, never split repeated group evidence. CAL
  components are independent of every FIT group. Require >=3 independent
  FIT components, >=2 CAL, and rank k supported by at least k+2 FIT
  components. Explicit rank-zero and coverage refusals.
- Independent CAL qualifies only overlap coordinates. At least the
  declared minimum fraction of measured CAL residual energy must lie in
  the overlap; maximum CAL overlap-coordinate error bounded; must improve
  over strong FIT target mean projected into this same basis. CAL's
  complement is actual *measured* unknown-to-map geometry, not predicted.
- Source/target support scope consists of the exact **named query paths**
  for selected FIT/CAL anchors. Preserve their complete immutable frames,
  revisions, raw/claim pins, context/time and typed directional roles.
  Other region queries are outside this map's explicitly declared evidence
  domain, not silently included or declared current. Wider/later conflicting
  context requires explicit reconstruction of its larger domain. Any
  change to a selected support query, including newly conflicting data in
  its HKB read, stales the map. A source projection independently validates
  its own exact current query path; a changed requested point alone stales
  that point, not unrelated projections. Unrelated query/region revisions
  do not affect these exact claims.
- For each batch obtain a union of support+requested source-point packets
  with current HKB reads, then rebuild/compare exact scope and map. No
  target-held queries or default completion of unsupplied target axes.
  Projected output has overlap coordinates, target basis, origin (map
  reference only), unknown rank, exact source/support pins and typed roles,
  map/support/current atlas hashes, and `execution_permitted=False`.

## Unequal-width controlled HKB A/B

Run `OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_cross_space_ranked`.
Actual HKB owner and verified read contract, synthetic declared independent
observations; no external source authenticity claim. Four seeds,
three source→target widths (6→4,4→6,8→12), three conditions (true overlap
scale1, scale1.5, scale1.5 plus a genuine independent CAL shift).
36 panels with 24 FIT/8 CAL/24 HELD anchors; target-held queries absent
from fit/CAL/support atlas. True rank2 generator plus independent target
complement variation. Fixed rank2, tolerance .045, min CAL overlap
energy .30, minimum mean improvement .05. Ridge and partial-isometry
same factor bytes; dense group-FIT-CV ridge larger map (at 224/240/864
bytes). Dense comparator full diagnostic output is not a partial
qualification; compare also its errors **in the same target basis**
as the accepted ranked map.

| Width | Rank2 map / dense bytes | Ridge qualified scale1 / scale1.5 / shifted CAL (each 4 panels) | Equal-byte partial isometry same outcomes | Median held overlap RMS ridge scale1 / 1.5 | Dense ridge same-basis RMS on those panels |
|---|---:|---:|---:|---:|---:|
| 6→4 | 192 / 224 | 4 / 4 / 0 | 2 / 1 / 0 | .00546 / .00386 | .01033 / .00797 |
| 4→6 | 208 / 240 | 4 / 4 / 0 | 3 / 1 / 0 | .00794 / .00535 | .00944 / .00698 |
| 8→12 | 416 / 864 | 4 / 4 / 0 | 0 / 0 / 0 | .01369 / .00962 | .02550 / .02464 |

This generator contains an actual affine rank2 structure, hence the
learned low-rank inductive bias, not evidence of universal semantic
geometry. Ranked ridge qualifies all **24/24** stable panels, rejects
12/12 CAL shifts, isometry qualifies only 7/24 stable. Map quality
over whole target *approximate mean-filled diagnostic* also measured
against full dense ridge in JSON, but the live interface never produces
that approximation as a target point. Actual held unknown complement
fraction has group medians from 9.6% to 59.7% across accepted ridge
panels (the 8→12 case at scale1 has 59.7%). This real observed-in-fixture
complement matters and is explicitly not filled.

Scoped HKB current reader uses 64 support queries (two domains ×
24 FIT+8 CAL) + requested source points. For 8 projections, **72** reads
vs **520** scalar (7.22× fewer) or 88 whole-region requalification
(18.2% fewer; no 16 unrequested held source reads). 248/248 exact
scalar/batch projected outputs and lineage across 31 accepted maps.
On 24 ridge panels, 96 additional lifecycle checks: unrelated revision
does not change another query's result, changed source point refuses
individually, map support revoke denies batch, prepared map same refusal.
The HKB journal remains byte-identical across all inference benchmarks
before these explicitly authored, test-only lifecycle writes/revokes.

## Prepared numerical-only reuse

The optional in-process factory `prepare_ranked` qualifies **current
support HKB** and deterministically reconstructs the exact FIT/CAL map
once, seals the reconstructed immutable digest to the **exact live HKB
owner instance**. It cannot be serialized or reused after cold restore;
a foreign owner with identical journal bytes still refuses. Every use
re-reads all involved current support and requested source frames and
verifies the identical support and numerical map digest. No factual read,
permission, source currentness, projected answer, or unknown target
coordinate is cached. Support mutation denies even the prepared path;
strict unprepared reconstruction remains default/reference. Python
in-process contract, not cryptographic or native execution authority.

Three distinct 8-point batches per 24 accepted ridge panels:
- 576/576 exact prepared vs strict unprepared output/receipt parity.
- Strict 5,184 HKB reads; prepared reuses also exactly 5,184 HKB reads
  **plus 1,536 one-time current preparation reads**. Do not claim a read
  reduction from numerical cache.
- Median per-panel strict total CPU wall time 344 ms, reused total
  196 ms, prepare 80 ms. Median reuse-only speedup 1.68×; **including
  preparation, 1.19× median at three uses** (21/24 panels faster).
  Extra preparation reads/time are a tradeoff; for one-off use strict
  path remains appropriate. No whole-organism acceleration claim.

## Regressions

`OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange.test_cross_space_ranked -v`

Six true-HKB tests: unequal-width explicit rank2 no-fill projection,
target HELD not read for qualification, exact source pins, source CAS
revision locality and refreshed point, irrelevant target hold revocation,
relevant FIT/CAL revocation, source-group coalescence, group leakage,
insufficient independent rank, rank-zero, CAL overlap/coverage/gain
obstruction, forged map, prepared strict parity/owner restriction/no
serialization and stale source refusal. No HKB implementation or native
runtime change.

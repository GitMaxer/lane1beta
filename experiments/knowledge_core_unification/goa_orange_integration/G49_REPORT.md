# G49 — Exact observed-facet geometry with missing coordinates

A missing HKB triadic facet denotes the entire simplex, not an observed zero
or inferred vector. For known p, maximum squared chord to an unknown point
is 1 + ||p||² − 2 min(p), achieved at a vertex. For two unknown points it
is 2; minima are zero. Add independent facet extrema with fixed positive
diagonal weights. The result is a geometric envelope, not a reconstruction.
G49 uses exact canonical current HKB frames; binds expected identity, anchor,
namespace, scope/context/time, typed relation and both full frame hashes.
Refused identities and conflicts prevent any inventory-wide winner. All
conclusions concern the caller's explicit packet set. No graph or runtime.

Controlled actual HKB tests: 3/3 including 96 analytic extremal checks,
wrong namespace/packet rejection, complete-vs-partial query, shared
current-call read 4 rather than 7 serial, actual source revocation and no
HKB mutation. Float margin conservatively expands bounds; not a formal
machine arithmetic proof.

External MHEALTH (480 observed motion windows; accelerated descriptors,
simulated masks, 5/2/3 source actor splits, eight repeated seeded folds):
110,592/110,592 HELD candidate numeric distances inside bounds; all 9,216
true geometric winners retained. 599 separated winners, all correct;
loose [0,2] per missing facet 567/567. Full-source complete-case inventory
would admit zero; normalized overlap/centroid-fill were much more decisive
but made errors (e.g. low missing/no query missing 987 and 939 correct /
1,152, versus certified 369/369). This is not semantic classification.

| Missing pattern (HELD) | Query mask | Separated / 1,152 | Loose control | Mean possible set (of 12) |
| --- | --- | ---: | ---: | ---: |
| 10% random | none | 369 | 352 | 2.73 vs 2.94 |
| 10% random | 10% | 153 | 142 | 6.40 vs 7.66 |
| 25% random | none | 57 | 53 | 7.09 vs 8.35 |
| 25% random | 10% | 18 | 18 | 9.30 vs 10.31 |
| 50% random | both variants | 2/2304 | 2 | >11.64 |
| whole device (3/9 facets) | both variants | 0/2304 | 0 | >11.81 |

Numeric CPU median .246–.264 ms per HELD 12-candidate query, excluding HKB.
This is meaningful fail-closed screening in low-missing states but not a
general completion solution. Improving evidence by reading actual missing
facets is preferable at high uncertainty. HKB read count remains unchanged
from same explicit direct inventory.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_observed_facet_bounds --mhealth PATH

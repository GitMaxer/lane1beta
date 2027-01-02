# CSA42 — common-witness explicit geometric trajectories

**Scope:** metric displacement of explicit reported coordinates in a
caller-supplied ordered array of HKB contexts, not graph traversal,
semantic relation composition, temporal succession, causal proof, or
new factual knowledge. The adapter only reads current reports and never
writes HKB or activates native readout.

## Mathematical contract

Let an explicit path have endpoints c0,...,cL in a single typed
predicate/role/identity/scope/time/facet schema. Each endpoint has a set
G_i of actual source groups with complete, internally consistent reported
coordinates x_(g,i). This is a declared group reporting identity; it is
not an assertion that independent sources agree or that a group has been
authenticated. Define the common actual group set G = intersection_i G_i.

For |G| >= required minimum, output same-group edge displacements
d_i = mean_(g in G)(x_(g,i+1)-x_(g,i)) and endpoint displacement
D = sum_i d_i. Compute all coordinates as exact dyadic integers with a
common exponent (not as rounded float additions). Numerators telescope
exactly:

    sum_i sum_(g in G) [Int(x_(g,i+1)) - Int(x_(g,i))]
      = sum_(g in G) [Int(x_(g,L)) - Int(x_(g,0))].

Correctly round each edge and the exact whole displacement independently.
Adding the separately rounded common edges may not reproduce the
binary64 whole displacement; a distinct diagnostic measures that rounding
error. Canonical direction preserves reverse signed-zero behavior.

Two distinct controls:
- Naïve independently paired means: each edge independently uses
  G_i ∩ G_(i+1). This support can vary at each hop. Report both the sum
  of separately rounded edge outputs and the final rounded sum of
  **exact rational** independently supported edge means; independently
  rounded hop arithmetic is not confused with support mismatch.
- Direct endpoint displacement: independently computes the mean over
  G_0 ∩ G_L. This can include groups unobserved at intermediate
  endpoints. It is often cheaper and sufficient if the task only
  requests endpoint displacement without intermediate evidence.

Compare the exact rational sums, not merely rounded closeness. Equal
support implies exact telescoping; different support does not guarantee
a difference but can cause one. The common path is a **conditional
reported numerical result**; no verified target truth established.

## Current source qualification

Every path is an explicit distinct context sequence of 2–16 endpoints; no
discovery or implicit traversal. Caller names all paths (maximum 256 and
2,048 endpoint appearances) and all typed endpoint requests. The query
contract rejects wrong role, scope, time, identity, facet and duplicate
or missing contexts before source reads. No claim that caller order is
chronological. Each declared endpoint is read once per invocation through
the same HKB exact current raw-source/pin checks as CSA38/41. Within-group
conflicts/missing reports are excluded (not resolved by asserting a new
fact); event-identity or other source-level refusal blocks the full path.
If common actual witness support is insufficient, refuse the full
trajectory, but separately report any explicitly qualified edge and
direct endpoint diagnostics. No imputed hidden intermediate coordinates.

Record exact ordered request digest and all endpoint receipt digests;
for common groups retain explicit ordered per-endpoint source pins.
Preserve aggregate disagreement and endpoint status independently of
numeric means. No source authorization cached across invocations; HKB
journal change during the read operation fails closed. Source updates
at intermediate endpoints affect the path proof and steps, although
the whole endpoint displacement can remain exactly unchanged. Any
unrelated path may requalify unchanged.

Compare direct rational arithmetic with CSA41 prepared exact integer
arithmetic and call-local optimized caching: common source-group mask
intersections, exact sums per (context, group subset), shared directed
edge receipts, and canonical request descriptor manifests. The caches
never leave the invocation and never authorize later reads. Subset
sum cache bounded at 1,024 entries; edge receipts share references
to exact result objects already in the output, not copied source facts.
Logical additional numeric/index/manifest bytes charged separately,
not process RSS.

## Actual-source fixture protocol

Pinned WISDM and MHEALTH observed descriptors from CSA36/39: six
directed panels each, same original real source descriptor provenance.
These are authored HKB fixtures of observed context states, not
ordered real trajectories or chronological transitions. Explicit
lexicographic triples plus fixed cyclic selections of 4/6/8/12 distinct
contexts and a bounded reversed-order set, fixed before evaluating
displacements. Actual availability (no added missingness), controlled
random30 missingness, complementary actor availability masks and a
controlled within-group conflict plus one wholly unknown endpoint.
WISDM complementary removes one of three group classes per context;
MHEALTH removes one of three distinct groups per context (two always
present), producing qualified pair intersections with insufficient
three-class common support. All tests are metric arithmetic/source
provenance checks; no learned semantic or graph inference claims.
Actor groups from the same observation source/view are not independent
factual witnesses. No held outcome used to select paths.

Independent Fraction oracle computes displacement directly on the exact
common-group endpoint coordinates. Compare cold receiver restore, direct
and shared exact integer modes, and direct endpoint-only reader on the
same explicit endpoint pair set. A longest-path single request versus
one endpoint-only direct request separately shows the cost of obtaining
intermediate evidence. Controlled intermediate source revision is tested
without any HKB writes by the operator.

## Results: exactness and support

Primary fixture set 48 panels: 6,000 WISDM paths and 1,920 MHEALTH paths.
All 7,920/7,920 compared exactly between current shared integer
preparation, uncached integer, direct rational modes and detached cold
HKB receiver. Direct endpoint diagnostic matched existing separately
current-qualified endpoint reader in every path. Qualified path
displacements independently matched the exact rational common-group
endpoint oracle. Path support and disagreement are different questions:
a direct pair with more witness groups is not "wrong" for its own
population, but not necessarily an exact all-hop witness trajectory.

| Domain / availability | paths | all edges qualify separately | direct endpoints qualify | common whole path qualifies | independently qualified edges but whole path refused |
|---|---:|---:|---:|---:|---:|
| WISDM actual | 1500 | 1500 | 1500 | 1500 | 0 |
| WISDM random30 | 1500 | 1500 | 1500 | 1353 | 147 |
| WISDM complementary | 1500 | 1500 | 1500 | 960 | 540 |
| WISDM unknown/conflict | 1500 | 1122 | 1158 | 1122 | 0 |
| MHEALTH actual | 480 | 480 | 480 | 480 | 0 |
| MHEALTH random30 | 480 | 131 | 250 | 81 | 50 |
| MHEALTH complementary | 480 | 480 | 480 | 252 | 228 |
| MHEALTH unknown/conflict | 480 | 276 | 330 | 276 | 0 |

Total full-path admissible 6,024; 1,896 refuse. 965 paths have all
independent edges qualify but not the complete common witness set;
admitting these would conflate per-edge support with all-path support.
This is a numerical evidence-population distinction, not a counted false
semantic fact. Direct endpoint coverage is greater when intermediate
evidence is unavailable; never force full-path support when the task
only requests a direct endpoint difference.

For full qualified paths, exact rational independent/direct controls
differ from the common support as follows. Nonzero median/max L2
differences from common endpoint displacement are measured in normalized
fixture coordinates; rounding-only differences continuously near
binary64 precision are separated.

| Domain / availability | independent exact mean-sum differs | direct exact mean differs | nonzero independent median / maximum |
|---|---:|---:|---:|
| WISDM actual | 933 / 1500 | 608 / 1500 | .03233 / .18028 |
| WISDM random30 | 1353 / 1353 | 1331 / 1353 | .13342 / .41074 |
| WISDM complementary | 630 / 960 | 456 / 960 | .11772 / .34159 |
| WISDM unknown/conflict | 880 / 1122 | 458 / 1122 | .03067 / .14449 |
| MHEALTH actual | 0 / 480 | 0 / 480 | 0 / 0 |
| MHEALTH random30 | 63 / 81 | 26 / 81 | .04716 / .15556 |
| MHEALTH complementary | 120 / 252 | 120 / 252 | .04849 / .10349 |
| MHEALTH unknown/conflict | 132 / 276 | 0 / 276 | .03943 / .09705 |

Thus even **actual** WISDM availability (without controlled thinning)
changes the support population enough that 62.2% of full-path
independent exact sums differ. Complete MHEALTH support is the expected
zero-difference control. The maximum difference from summing separately
rounded same-group edge means rather than rounding the whole exact
rational result is about 2.24e-16; support-induced differences reach
.41074 and are not floating-point artifacts.

### Current source revision

5,232 unrelated path decisions retained exact identity. In 636 qualified
paths whose revised context was an intermediate (not an endpoint), the
path proof changed while the whole common-group endpoint displacement
remained bitwise identical. In 295/636, the individual step displacements
changed numerically. A changed intermediate group can be outside the
common intersection: endpoint receipt still changes, without creating
a numerical effect on unsupported groups. This is source-digest and
mathematical locality, not semantic causality.

### Source budget and optional computation cache

All three full trajectory modes have precisely the same current calls,
raw reports and bytes. Whole explicit path-union reads medians are 12
calls for WISDM (282, 201, 188.5, 259 actual raw reports for actual,
random30, complementary, unknown/conflict) and 8 MHEALTH calls (40, 28,
32, 36 raw reports). The direct endpoint-only control on the complete
explicit endpoint pair union happens to include all contexts as well,
and uses the same source budget; its smaller computational task is
substantially cheaper. In the actual panels, complete endpoint-only
union median 122.35ms WISDM and31.03ms MHEALTH, full optimized
trajectory 771.45ms and154.37ms. A single longest trajectory requires
12 or8 actual calls, whereas a single endpoint-only query needs two.
For example actual median 131.66ms vs38.49ms WISDM and25.92ms vs4.66ms
MHEALTH. Do not fetch intermediate evidence when not required by the
explicit task.

Observed median paired computational speed against implementation
controls for the **same trajectory output and source budget**:

| Domain / availability | cached vs uncached integer | cached vs direct exact |
|---|---:|---:|
| WISDM actual | 1.72× | 2.90× |
| WISDM random30 | 2.65× | 4.12× |
| WISDM complementary | 2.32× | 2.38× |
| WISDM unknown/conflict | 1.87× | 3.10× |
| MHEALTH actual | 2.53× | 1.98× |
| MHEALTH random30 | 4.64× | 4.29× |
| MHEALTH complementary | 2.04× | 2.92× |
| MHEALTH unknown/conflict | 2.54× | 2.44× |

Timings were local elapsed computation under concurrent workloads,
not universal hardware latency. Cache repeated receipt serialization
particularly helps when source-group masks fragment, even if common
subset sums are rarely reused. WISDM fixture batches reuse 775 directed
edge decisions (83 unique), MHEALTH249 (45 unique); storing repeated
references avoids allocating duplicate receipt objects. Median additional
receipt index is830/482 logical bytes and cached canonical request
descriptors about14,064/9,250 bytes respectively, beyond the shared
integer preparation (WISDM median18–27kB, MHEALTH1.8–2.5kB).

Common-subset cache logical memory WISDM medians:
13,620 B/730 hits actual, 67,367.5 B/34 hits random30, 6,878.5 B/413
hits complementary,16,947 B/445 hits unknown/conflict. MHEALTH
529.5 B/286 hits,1,137.5 B/6.5 hits,1,441.5 B/104 hits,853.5 B/135
hits. Sparse fragmented subsets have weak reuse and high storage
relative to the raw prepared integer model. Keep uncached mode
selectable; no universal memory win or recommendation to persist
subset sums. A future cost policy may cap or disable subset sums
without disabling same-invocation receipt sharing. No reduction in
required HKB reads, and no authority, graph or native activation.

## Reproduction and tests

~~~sh
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_report_trajectory --shards PATH_TO_WISDM_GOA_RELATION_ORIENTATION
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_report_trajectory --shards PATH_TO_MHEALTH_GOA_RELATION_ORIENTATION
python -m unittest experiments.knowledge_core_unification.goa_orange.test_current_report_trajectory -v
~~~

Compressed artifacts preserve source manifests and measured path
support/cost differences. Six focused tests include exact direct Fraction
oracle, controlled fragmented group intersection, insufficient common
support despite all independent edges qualifying, unknown and event
identity conflict with isolated unrelated path, cold requalification,
intermediate-only revision, no-read invalid typed/path scope, and
reverse signed zero/direct two-endpoint parity. Aggregate258/258
passed; final optimized cache/descriptor accounting focused6/6.

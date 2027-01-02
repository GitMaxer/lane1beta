# CSA41 — exact call-local current relation serving

**Research scope:** no HKB write, native/graph algorithm, or persistent current
source authority. This stage targets the cost of serving current reported
endpoint pairs, rather than claiming that a compressed numeric atlas makes
current source qualification cheaper.

## Exact algorithm

For one explicit bounded invocation, union the named endpoint contexts
from all requested directed pair batches (up to 16 batches, 256 pairs
per batch, 4,096 total appearances). Read each endpoint once via the
existing current typed HKB report path; retain raw source-pin evidence,
actual group admission/exclusion, scope, role, time, identity, receipt
and aggregate disagreement. Never fabricate missing group coordinates.
A subsequent invocation always reads again. If the owner journal changes
during the invocation, refuse the batch.

For an admitted binary64 coordinate x, use its exact dyadic value
n / 2^e. For each coordinate, align exponents to a common maximum E,
and compute the integer numerator of the displacement mean on the exact
intersection of actual group IDs. Divide once by n_groups * 2^E and
round correctly via the existing rational-to-binary64 routine. The
canonical pair orientation is used for both directions, including
signed zero. Receipts match the existing direct current result exactly.

Compared methods, all with **the same source calls and raw pin reads**:

- Legacy equally-deduplicated direct and current stored availability
  atlas (each read and exact-current numeric oracle).
- Strong direct: pair-local group dictionaries and dyadic conversions,
  without repeated construction/hashing of artificial endpoint objects.
- Integer: prepare one exact integer coordinate inventory plus actor masks;
  each pair sums the same actual shared groups. No float summation.
- Vector: checked signed int64 packed array only when
  2 * n_groups_total * max_absolute_integer <= 2^63-1; otherwise exact
  unbounded-integer fallback.
- Limb: split wider signed integers into aligned radix digits of at most
  floor(log2((2^63-1)/(2*n_groups_total))) bits. Sum each digit exactly,
  reconstruct using unbounded integers (no carry/rounding loss), then
  round once. More than four limbs or an excessive array falls back.
- Exemplar, factorized, hybrid, dense: rebuilt in the same source-read
  operation, then queried on the same explicit pair inventory, with setup
  and model/evidence bytes charged. Dense is the exact rounded table.
- Auto: choose integer only when sum(2 * qualified shared group count
  across distinct pairs) exceeds total admitted endpoint records in the
  actual selected scope; otherwise direct. This is a fixed conversion
  count proxy, not a purported learned speed predictor.
- Supplemental mask class: factorization directly on verified call-local
  group masks without constructing/hashing pseudo-endpoints. Exact
  integer sums per equal-availability actor class; group IDs retained,
  no individual reconstruction from sums.

For vector/limb the strict array-size cap is 64 MiB with chunks of at most
16 distinct pairs and a target of 8 MiB per temporary dense operand
(one maximal pair may exceed the target). The code accounts separately
for logical numeric representation and estimated numerical workspace;
these are not Python process RSS. All modes preserve common raw-current
inventory, which dominates model bytes. Optional canonical inventory
serialization measures actual wire size and timing; this private call-local
inventory is never a credential or exported reusable current proof.

Within one explicit invocation, repeated pair arithmetic and complete
decision receipts are prepared only once per canonical/directed pair,
respectively. This is not a cache across invocations and confers no
permission to omit fresh HKB reads from later calls. Logical repeated
pair appearances retain the same source-addressed result.

## Experiment

Pinned CSA36/39 source descriptors: six WISDM and six MHEALTH directed
panels each, same real physical data and controlled authored HKB fixtures.
Actual availability and controlled random30 fragmentation, with one
within-group conflicting value and one wholly unavailable context
in fragmented panels. Such conflicts are excluded from the admitted
numeric group intersection as in the direct current baseline (cross-group
disagreement is not resolved). Event/identity ambiguity is refused.
Explicit single pair, all context pairs and four repeated all-pair
batches per invocation. Compare receipt/pin/coordinate equality against
legacy direct reads, actual stored current atlas, and matched shared
inventory arithmetic with five independent fresh preparations per mode
(no extra HKB reads in this latter CPU-only diagnostic). All tests
are numeric serving tests, not predictions of new semantic facts.
A subsequent controlled source revision is required to re-read source
pins; compare unrelated decisions and old stored receipt refusal.
Different serializations and storage alone do not reduce HKB
source reads; no network or native latency claims.

## Results

Primary experiment: 648 end-to-end arm/workload/panel rows, 50,976/50,976
full pair decisions exact (42,642 admitted numerical candidates; 8,334
refusals). The separate matched same-inventory CPU experiment checked
51,840/51,840 decisions. Supplemental mask experiment checked 16,992
additional end-to-end and 17,280 matched CPU decisions on the **same**
fixture set (not new independent witnesses). Current source revision audit:
1,128/1,128 new decisions match the fresh direct oracle, 912 unrelated
decisions exact, 216 dependent old stored receipts refused; supplementary
test replays this audit. Actual HKB archive unchanged by all serving calls.

All source calls, admitted raw pin reads and raw-source bytes exactly match
the equally deduplicated legacy direct reader. At all-pair scope the
medians for the common source data (not per model) are:

| Domain / availability | HKB calls | raw reports | raw bytes | canonical serialized call-inventory bytes |
|---|---:|---:|---:|---:|
| WISDM actual | 12 | 282 | 213661 | 328517 |
| WISDM fragmented | 12 | 184.5 | 139569 | 220865 |
| MHEALTH actual | 8 | 40 | 24716 | 53599 |
| MHEALTH fragmented | 8 | 25.5 | 15589 | 38128 |

Optional serialization/preparation is measured separately, median 14.19,
9.53, 1.59, 1.04ms in table order (includes numeric preparation too).
The wire is not a smaller replacement for current source proofs.

### CPU-only matched read inventory

Median paired speed ratios vs **strong** direct (all pairs; >1 faster;
each mode performs full fresh numerical preparation, arithmetic and
receipt hashing; matched actual source reads outside this diagnostic).
Timing is local wall-clock under concurrent workloads and variable;
distributions are preserved in artifacts rather than implying universal
hardware speedups.

| Domain / availability | integer | vector | limb | factorized | hybrid | dense | auto |
|---|---:|---:|---:|---:|---:|---:|---:|
| WISDM actual | 2.57 | 2.21 | 1.88 | 1.91 | 1.79 | 1.18 | 2.30 |
| WISDM fragmented | 1.99 | 2.16 | 1.80 | 1.35 | 1.05 | 1.08 | 1.66 |
| MHEALTH actual | 1.78 | 1.69 | 1.33 | 1.35 | 1.34 | 0.93 | 1.71 |
| MHEALTH fragmented | 1.16 | 1.15 | 0.83 | 0.62 | 0.54 | 0.46 | 1.12 |

Integer mode beats strong direct on 21/24 all-pair panels. In the actual
single-pair panels, integer is slower in 11/12; fragmented single-pair
integer is slower in all 12. Auto chooses direct on every single-pair
panel, integer on 23/24 all-pair panels. The extra auto preflight can
still lose to fixed direct where direct is optimal. WISDM whole-coordinate
int64 is unsafe in every measured workload (always exact fallback);
limbs permit vector arithmetic but relative cost and extra memory make
them unattractive as a default. In MHEALTH, several vector cases use
int64 and others fall back; the limb path buys no general speed win.
Keep signed-radix fallback and direct exact arithmetic as trustworthy
research primitives, not unconditional performance claims.

Supplemental mask-only preparation compared again against direct and
integer on the same fixtures, with paired CPU time ratios:
- WISDM actual mask vs direct 2.75×, integer 2.58×; logical mask
  5,539 B vs integer 27,278.5 B (−79.7%). Fragmented mask 1.65×,
  integer 1.69×; model sizes 17,446 vs17,653.5 B (−1.2%).
- MHEALTH actual mask 1.78×, integer 1.48×; 577 vs2,508 B
  (−77.0%). Fragmented mask1.03×, integer1.08×; 1,450 vs1,496 B
  (−3.1%). Prepared mask discards individual integer coordinates after
  class sums; peak preparation still includes those operands. Scope
  fragmentation removes storage benefit. Mask vs integer paired CPU
  speed ratios 0.91 / 0.86 / 1.07 / 0.91 in domain order.
  This is a useful compact optional representation, not a universal
  CPU improvement. Direct has zero extra numerical representation
  beyond the common current inventory.

End-to-end all-pair integer speed ratios vs legacy deduplicated current
reader are 3.18×/4.44× WISDM actual/fragmented, 1.94×/1.71× MHEALTH.
These are observed paired medians; HKB reads unchanged and source cost
dominates small workloads. Strong direct already improves on legacy
by 1.65×/2.29× and 1.54×/1.64×, respectively, so legacy-only speed claims
would overstate the benefit of numerical preparation. A stored atlas
must still current-requalify and does not have a cheap trusted lookup.

Four repetitions within one declared call keep the same source reads,
preparation, unique arithmetic and unique directed receipt count as
one all-pair scope, serving four times the explicit pair appearances.
This is fair only compared with another reader given the same union;
four separate later calls must each reread sources. No four-fold source
saving is claimed against equally deduplicated direct.

## Reproduction and tests

~~~sh
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_report_batch_serving --shards PATH_TO_WISDM_GOA_RELATION_ORIENTATION
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_report_batch_serving --shards PATH_TO_MHEALTH_GOA_RELATION_ORIENTATION
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_report_batch_serving --shards PATH_TO_SHARDS --modes direct integer mask
python -m unittest experiments.knowledge_core_unification.goa_orange.test_current_report_batch_serving -v
~~~

Compressed artifacts contain exact source manifests, typed fixture
outcomes, phase timing and costs. Six focused tests include real HKB
current typed roles/time/identity refusal, no-read foreign/invalid
inventory, missing and within-group conflicts, unknown and event
ambiguity, source-only revisions, repeated/reversed requests, exact
current archive parity, genuinely unsafe int64 and subnormal fallback,
and randomized sign/scale/cancellation arithmetic checked against
independent rational means. Combined 252/252 tests passed; the final
supplementary mask/workspace change passed all six focused tests.
No root core, graph, HKB write or native integration changes.

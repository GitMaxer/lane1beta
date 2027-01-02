# GOA-YELLOW · exact immutable bit-matrix transpose constructor

## Mechanism and equivalence

Separate frozen opt-in `TransposeCompatibilityGraph(CompatibilityGraph)`
retains original immutable fields and graph interface. It does **not**
call or bypass the base constructor's validation mechanically: its own
checked `__post_init__` independently enforces original tuple shape,
nonempty unique IDs, exact integer/nonnegative/in-range masks, no self or
positive/forbidden overlap, and exact symmetry of both matrices. Type
identity/dataclass equality differs intentionally; field/method parity
verified. Existing operators and independent audit accept the subclass.

For n×n row-bit matrix pad to next power-of-two N (≤512), all extra
rows/columns zero. For each stage s=1,2,4,..., exchange the row-index bit
s with column-index bit s. Pair rows whose indices differ by s, partition
columns by s-bit mask, keep equal-bit quadrants and exchange unequal
quadrants using shift s. Composition swaps every coordinate bit, so
entry(i,j) maps exactly to(j,i). Full padded transpose equality with
original row and zero-padding values establishes exact symmetry;
performed independently for positive and forbidden adjacency. No edge
class is inferred from proximity, no symmetry approximation, no
unsupported HKB closure.

New constructor work is fully precharged: constant closed-form schedule
calculation, same row/ID validation scale (+2 bit-length scalar checks
per row), shared mask generation without warm cache, padded row copies,
all row-pair swaps (8 bitwise operations plus scalar loop/index/read/write
block per pair), both full padded comparisons. Padded word count differs
from input row width where needed (129→256 =3 vs4 words). Closed-form
schedule includes h=log2(N) stages, h(h−1)/2 mask expansion repeats and
N−1 stage-block sum. New metered builder APIs use same prior ingestion
and only replace the checked constructor. Direct subclass instantiation
validates but is not metered; use builder APIs in bounded GOA contexts.

## Qualification

Locked protocol SHA256
`c255cdb9c36f4475c2422a483192b14f61ca732d329e36fb72d1c083dbc5124a`.
**6/6 new test groups; 47/47 combined frozen operator/audit/builder
suite.** Independent naive transpose oracle: all **66,067** binary square
matrices n=0..4, and random arbitrary asymmetric matrices at awkward
sizes to512 with involution check. All **740** directed three-state
off-diagonal assignments n=0..3 compared for original/new acceptance and
field parity. Random symmetric sparse/dense/forbidden-heavy shapes from
0 to512; altered single directed edge asymmetry, malformed tuple/IDs/
integer masks/self/overlap/oversized cases, even-count asymmetric
metered refusal. Exact cap succeeds, one less refuses, zero refuses;
frozen mutation and original operators/independent budgeted audit on
subclass verified.

Actual pinned typed HKB implementation root reference SHA256
`68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`:
six current observations (another out-of-scope excluded), duplicate
same-value and functional clash, typed joins. Actual classifier work21,
4 compatible and 2 forbidden pairs. New closed-receipt/explicit/mask
builders exactly match original masks, stale/foreign upstream requests
refused and original HKB version preserved. No new HKB fact or native
physical computation.

## Fresh equal-ingestion comparison

96 graph instances ×3 ingestion routes ×2 constructors = **576**
measured rows, all field parity and exact cap/one-less checks; 1,728
builder calls (one measured, exact cap, one-less per row). New and old
use same granular logical scalar/word schedule and identical ingestion;
not comparison to historical broad shape alone. Old constructor depends
on actual directed entry count; new fixed padded transpose cost depends
on n. Classification cost unchanged and separately summed.

| Ingestion route | Old whole build | New whole build | Reduction | Old constructor | New constructor |
|---|---:|---:|---:|---:|---:|
| Closed receipt replay | 205,371,643 | 104,530,303 | **49.10%** | 107,757,132 | 6,915,792 |
| Explicit classified pairs | 189,703,603 | 88,862,263 | **53.16%** | 107,757,132 | 6,915,792 |
| Already supplied direct masks | 108,327,516 | 7,486,176 | **93.09%** | 107,757,132 | 6,915,792 |

Constructor aggregate reduction **93.58%**. Including unchanged
classification, whole logical work reduction48.59%,52.56%,91.27%
respectively. The last route is conditional on masks already materialized;
does not demonstrate avoided assembly. Work units not CPU instructions,
HKB accesses or biological ATP. Observational median timing for direct
masks .36211→.19188 ms, separate process measurement, not guaranteed
speedup. Aggregate weighted by actual work: n512 alone accounts for
~86.1% of old constructor sum; not a typical per-graph reduction.

**Preregistered aggregate gate passes** for all routes, but **not a
universal replacement**. New whole work lower in 65/96 instances, higher
31/96, identical win/loss across ingestion because same input processing.
Per-size wins across 12 instances each:
n6 0/12, n16 5/12, n30 9/12, n64 9/12, n100 9/12,
n128 9/12, n255 12/12, n512 12/12.
Per-family wins: sparse6/24, dense20/24, forbidden-heavy21/24,
functional18/24. Padding overhead is especially important just over
power-of-two boundaries; all such costs included.

Actual six-fact HKB fixture is a strict negative for transpose:
original constructor227 vs transpose750; closed receipt total531→1054,
explicit pairs400→923, supplied direct masks344→867.
Same classifier21, historical broad shape78 (different older simplified
accounting). Thus a blanket switch would harm precisely small query-local
graphs, even though large dense-panel aggregate improves substantially.

## Integration recommendation

Remain opt-in. Prefer original validating constructor for small or sparse
query-local graphs and transpose for large/dense cases after actual
current shape accounting. A future measured selector need not guess from
density: actual directed-entry count is available after existing ingestion,
and both constructor charge formulas are known before validation. A
prospectively tested selector can choose the smaller fully validating
charge with explicit decision-cost precharge and exact same remaining
budget; neither path may be skipped. This is a distinct follow-up, not
retuned current benchmark. Current HKB closure/authentication and
classification/solver/audit remain separately mandatory.

Artifacts: `transpose_graph.py`, `test_transpose_graph.py`,
`benchmark_transpose_graph.py`, `TRANSPOSE_PROTOCOL.md`,
`TRANSPOSE_BENCHMARK.json`. Prior builder/classifier/base constructor
unchanged.

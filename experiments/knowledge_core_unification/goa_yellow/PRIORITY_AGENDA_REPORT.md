# GOA-YELLOW — incremental exact priority agenda

## Mechanism

`priority_agenda.py` implements a bounded indexed binary heap accepting only
already admitted slot-local consumer aggregates. No HKB/world access, hidden
row cardinality, semantic intent, entity geometry or truth labels. One
entry per pending key and an O(1) position map, so no stale duplicate heap
entries or stale-pop amplification. Aggregates update monotonically only
when unique admitted consumers arrive (guard flag OR, same functional schema,
minimum remaining hops, deepest position, waiting count). Priorities exactly
match the previous structural, depth-first and breadth-first tuple orders.

Every actual logical tuple comparison, cache/aggregate/priority operation,
heap/index write and pop attempt is precharged. Sift paths are determined
without mutating the heap; a budget cutoff retains already charged
comparisons but commits no heap mutation. An optional fixed threshold-4
small-list agenda caches priority tuples and uses linear minimum on at most
four entries, promotes transactionally to the indexed heap, and only drops
back when empty. No repeated nonempty rebuild. Bounded logical operations are
not CPU cycles, wall time or physical energy.

## Fixed-trace replay (diagnostic, not end-to-end efficacy)

108 fresh actual HKB frontier queries per static ordering, disjoint owner
seeds. Replay only completed observed decisions. Reconstruct coalesced pending
deltas from trace, charge one producer event per newly admitted consumer plus
removal, and actual indexed heap work. Real integration must produce the
deltas incrementally; offline trace reconstruction is not a proposed runtime
scan. All **1,228/1,228** selected keys exactly match the old sort policy.

| Priority | Decisions | Previous scan work | Heap + producer work | Difference |
|---|---:|---:|---:|---:|
| structural | 447 | 8,805 | 7,102 | −19.34% |
| depth | 395 | 11,284 | 6,376 | −43.50% |
| breadth | 386 | 11,332 | 6,108 | −46.10% |

Zero stale pops. Peak pending 12. Structural pending-size 1 costs more with
heap (825 old scan vs 1,594 heap+producer), whereas pending size ≥5 benefits
(6,137 vs 3,573). These are conditional same-trace selection counts, not
achieved proof improvements or elapsed-time speedup. Changing selection
work can change subsequent reachable closures or full-proof cost.

## Actual ProductDemand + verified Map lease integration

`demand_agenda.py` connects the real agent-built ProductDemand/demand_read
runner to heap, fixed small-list→heap, cached linear minimum and cached
full-sort controls. It consumes only already metered DemandDelta records
(head/guard/body, exact consumer count, declared min remaining hops and
max depth). No step.pending materialization or engine pending scan in
selector mode. First actual role-functional schema read for an admitted
predicate is explicitly charged and cached locally. Selected in-flight
keys reconcile with later closed-slot deltas; single failure blocked to
allow other distinct attempts, multi-batch retry bounded, no false demand
closure if unresolved. Engine membership validation separately charged.
Selector cannot cross owner/query. Actual proof reserve and independent
final live verification remain the runner's responsibility. The same
one final semantic proof is required; selection does not authorize facts.

Exact demand/read/lease/HKB/extractor/agenda source SHA-256s retained in
`demand_agenda_metrics.json`. 72 CAL and 72 independent novel held actual
HKB owners (new seed groups), caps 256/512/1024/2048/4096. Lease mode,
proof reserve 1/3, max 64 rounds. All selectors compare the same exact
priority, batch-size-specific, and full cap; default no-selector insertion
batch remains a strong baseline. Exact path-read external comparison also
shown; its independent transport verifier differs, so compare semantic
quality/work only, not verification authority equivalence.

### Independent CAL

| Demand policy | Correct/72 | Work | Selection work |
|---|---:|---:|---:|
| **default batch** | **56** | **21,517** | 0 |
| default single | 53 | 23,692 | 0 |
| linear structural 4 | 48 | 28,368 | 7,403 |
| heap structural 4 | 48 | 28,888 | 8,147 |
| small-heap structural 4 | 48 | 28,737 | 8,038 |
| sort structural 4 | 48 | 29,275 | 8,854 |
| heap structural 1 | 47 | 31,198 | 8,324 |
| sort structural 1 | 46 | 31,410 | 8,949 |
| external exact path | 64 | 18,361 | 0 |

Quality-first independent CAL chooses default batch among demand policies;
no held-based threshold changes, no learned score attempted.

### Novel held

| Policy | Correct/72 | Work | Selection work |
|---|---:|---:|---:|
| **CAL-selected default batch** | **54** | **23,233** | 0 |
| default single | 53 | 26,062 | 0 |
| linear structural 4 | 45 | 30,183 | 7,663 |
| heap structural 4 | 44 | 30,707 | 8,354 |
| small-heap structural 4 | 44 | 30,513 | 8,154 |
| sort structural 4 | 43 | 31,440 | 9,353 |
| heap structural 1 | 43 | 31,424 | 7,925 |
| sort structural 1 | 43 | 32,037 | 8,796 |
| external exact path | 58 | 20,445 | 0 |

All arms zero unsafe/cap violations; proof evaluations ≤1 per actual
demand query. Fixed heap priority beats repeated sort selection work
(batch4 8,354 vs9,353), but stronger cached linear minimum beats heap on
these small frontiers (peak12), because fewer writes dominate.
Heap structural4 actual comparisons576, lookups679, writes2120; sort
comparisons2418, lookups1270, writes675; linear comparisons615,
lookups1306, writes686. Small-heap threshold4 promotes17/demotes6 in
held batch4 and modestly reduces heap work.

Actual demand metadata/delta cost and adapter dispatch also matter:
default batch demand 5,366 and selection0 vs linear structural4 demand
7,014 (including 657 delta events and 1,268 agenda metadata units) and
selection7,663 (7,347 selector, 316 separate selected membership validation).
This is why fixed-trace savings do not translate to end-to-end proof gain.
Whole selected trace equality (heap vs same-priority sort) 64/72 structural
single, 64/72 depth single,63/72 breadth single,67/72 structural batch4;
different remaining budgets can legitimately alter subsequent acquisition.
The exact priority invariant remains proven on the same admitted state by
fixed-trace replay and randomized reference tests.

## Recommendation

Do not activate priority selection or train another ranking model on this
runner panel. Keep default demand insertion batch as strongest demand static
control; the independently verified exact path-read was stronger still on
these fixtures. Retain the indexed heap as reusable bounded utility for
future genuinely larger frontiers. If another integration attempt is
warranted, use optional directly-owned incremental agenda inside demand
engine to avoid duplicate delta/metadata/adapter bookkeeping, while retaining
the exact same paid role/closure and proof authority. Do not remove budget
charges merely to improve a result.

Files: `priority_agenda.py`, `demand_agenda.py`,
`benchmark_priority_agenda_replay.py`, `priority_agenda_replay_metrics.json`,
`benchmark_demand_agenda.py`, `demand_agenda_metrics.json`.
Reproduce actual pinned HKB tests/modules with `GOA_HKB_CORE_PATH`. Combined
`test_priority_agenda.py` and `test_demand_agenda.py`: **12/12 passed**.
Includes 7,500 randomized exact reference operations, all representative
transaction cutoffs, 3,000 same-key updates no stale growth, hybrid promotion
atomicity, delta adapter no full scan, failed-target/cross-owner/budget checks,
168 actual runner cap/proof checks, and full fresh paired work invariants.

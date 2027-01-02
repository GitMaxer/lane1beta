# G90 — shared current frame pool for heterogeneous GOA queries
Explicit compact mixed geometry and phase rank plans, all raw
inventory, typed scope, numerical policy/global read cap preflight
before source reads. One call-local pool of actual canonical
Frame reads/serialization, same per-plan source receipt and exact
public result. Pool closed; cache hits guard owner/journal, detect
observed mutation and refuse batch (caller still serializes writes).
Batch binding includes all actual current frames and per-result
model/decision/source evidence, including refusals. No persistent
lease or concurrent-write guarantee.

27 actual typed HKB panels across 9/24/64 facets, 2/4/8 heterogeneous
operators, 126 individual exact output comparisons. Fresh exact
owner clone per arm, source bytes unchanged, same model and decision
hashes, actual Frame.wire instrumented separately.

| Plans | Repeated→pooled reads | Frame serializations | Source bytes | CPU speed |
|---:|---:|---:|---:|---:|
|2|252→135|504→135|1,013,071→545,253|1.11×|
|4|504→135|1008→135|2,026,142→545,253|1.21×|
|8|1008→135|2016→135|4,052,284→545,253|1.25×|

8 plans actual source reads −86.6%, Frame.wire −93.3%, exact
same logical results. This is measured across genuinely overlapping
operator inventories; disjoint typed sources cannot be coalesced.
Useful prepared batch candidate, no persistent source cache, native
C/ZAP or semantic authority, no graph expansion.

# Large local graph-free cardinality, opt-in

**Qualification:** bounded detached actual-HKB query-local experiment; candidate only. No generic compatibility graph cap changed (512), no global Map scan or source independence claim. Not evidence of need for a 4096-row local window in original authored workloads; no native output/ATP claim.

## Mechanism and proof

Current classifier contract only: same proposition is compatible across sources; different proposition across sources is never compatible; same-source shared subject or explicit incoming/outgoing joins are compatible unless a functional-clash override applies. All observations of same `(source, proposition)` are true twins (same current schema), but every actual row ID counts. For a single source, any two distinct subjects must have one subject's entire selected object set directed to the other; hence each subject can satisfy at most one directed obligation. The complete graph among `t` subjects requires `t(t-1)/2 ≤ t`, so at most three. For two subjects, enumerate oriented bundle + target's best unrestricted functional-consistent local group. Three requires a directed 3-cycle, all rows per corresponding bundle. Multisource cliques must have one identical proposition; one subject alone includes all nonfunctional observations plus maximal-multiplicity choice per functional role. These exhaust possibilities. The current legacy tie key is preserved.

Production uses hash grouped inventory plus outgoing/incoming sparse sets and scans the smaller intersection per directed arc. No all-pairs materialization, wide subject bit matrices, or global Map enumeration. O(n) local inventory/adjacency storage plus witness/actual-view storage, potentially superlinear triangle enumeration (must fit declared logical cap). Work is the prior group's scalar precharged schedule, not wall time/FLOPs/physical energy. Independently re-read actual row IDs/schema, opposite sorted grouping and sparse traversal, exact optimum and canonical witness, functional slots and cross-subject compatibility audit. No published witness on incomplete audit/search. Explicit max_local_rows required, exact int 0..4096; independent caller-supplied extraction/verification caps remain required. Does not verify coverage outside supplied seeds/roles/depth or external navigation quality. Same current classifier contract pin as legacy implementation. Legacy API/default unchanged.

## Frozen matched panel

80 actual HKB Map fixtures (two deterministic seeds, 128/512/1024/2048/4096 rows, eight deliberately structural families, irrelevant global scope added in one family), 912 rows at n×100/300/10000 logical budgets **including actual view extraction**, complete current view verification, preparation, search, independent audit. Independent weighted exhaustive subset oracle on actual classified representatives for duplicate motifs; sparse disjoint arcs/chordless directed 4-cycle analytic exact cardinality 1/2; dense16 weighted independent direct enumeration of subject pairs/triples. This is still generated actual Map data, not externally authored native evidence. Separate small parity test found a test-oracle bug for dense16 with object-only nodes (outgoing total originally omitted them); corrected oracle and reran entire panel without solver changes. All existing held truth unchanged.

| Common ≤512 (32 fixtures) | n×100 certified / work | n×300 certified / work | n×10000 certified / work |
|---|---:|---:|---:|
| New large sparse |16 / 904,404|32 / 1,337,652|32 / 1,337,652|
| Legacy topology |16 / 937,119|32 / 1,558,909|32 / 1,558,909|
| Legacy direct |16 / 937,543|32 / 1,558,909|32 / 1,558,909|
| Selected graph+root optimistic |0 / 1,023,788|4 / 2,724,403|27 / 22,632,064|
| Grouped graph+root optimistic |0 / 1,022,038|0 / 2,634,764|27 / 24,223,255|

Generic controls had 31 valid witnesses each high, 27 independently certified. Their work is not interpreted as speedup on unequal achieved results. On same 32 independently optimal outcomes the new sparse path reduces logical units 14.19% vs both old graph-free solvers. No default requested.

All 48 >512 fixtures are independently exact under n×300 and high caps (14,857,702 aggregate units), unlike existing 512-capped graph-free controls (all refuse). n×100 only 28/48 exact, 20 audit-budget refusals; sparse_disjoint, irrelevant, cycle4 all refuse 6/6 low due independent audit cost; dense16 refuses 2/6. Duplicate-heavy four families 24/24 exact low. Full n×300 work range at 1024: 80,801–219,248; 2048: 165,099–446,576; 4096: 328,684–909,424. Not linear worst-case claim; current authored graph views far smaller. No generic graph construction attempted above512.

4 targeted tests pass: legacy canonical parity at 16/64/128, exact 1024 adversarial duplicate/functional/conflict/irrelevant + zero/just-under/exact budget, stale/forged/omitted/owner mismatch and incomplete local view, explicit cap refusal and unsupported contract, proxy rejects global facts enumeration, exact 4096 sparse cycle and 4097 rejection. Reproduce using actual pinned external HKB and normal package tests; raw JSON retained. Keep separate mode opt-in. Larger windows can increase memory/staleness validation and query complexity; better bounded local relevance may dominate. No change to public cognitive menu or branch ownership.

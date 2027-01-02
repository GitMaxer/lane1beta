# GOA-YELLOW: incremental independently audited clique branch certificate

**New structural certificate capability, optional exact refinement; not a universal replacement.** The previous independently audited cover/root interval exposed uncertainty but could not certify a globally completed search when its root upper bound remained loose. This experiment retains an auditable *full binary branch partition* and derives a global upper interval from all remaining leaves (including pruned leaves). A root-only solver's algorithm-complete flag is never accepted as an independent optimum certificate.

## Mechanism

- Same-process query-local `IncrementalIntervalSearch(binding,world,fg,token,total_budget)`, exact pinned current HKB Map object/type/code/generation/scope, complete metered validating FactGraph build receipt and exact graph identity. Input caller has already qualified current facts/pairs; this is structural search/verifier, not authentication of arbitrary external graph. Foreign token/graph, revision or scope change refuses. No serialized continuation, global geometry/store, cross-snapshot reuse, write or execution authority.
- Retain paid greedy incumbent and exact next candidate mask, partial independent color classes (nontrivial completed classes, singleton mask, current class, uncovered and available masks). Root upper = completed classes + singleton/uncovered vertices + current class. When root color complete, each branch leaf (R,P) inherits upper `|R| + number of root colors intersecting P`, singleton intersections counted individually. Every split v∈P retains **both** children: include (R∪{v},(P\{v})∩N(v)) and exclude (R,P\{v}). Highest bound first in explicit bounded heap. Incumbent improves only from valid chosen clique. Pruned leaves remain in certified partition; no hidden pruning or missing branch. Global upper = max(current lower, every leaf upper). Independent exact iff lower=upper.
- New standalone `audit_interval_state`: validates masks, current greedy candidate cursor, incumbent clique, each independent color and exact partition/cursor; reconstructs all live leaves from root and every recorded include/exclude split (not trusting producer's leaf list); checks every leaf bound and queue heap/key, requires all leaves with bound>lower present, permits only real obsolete leaves with bound≤lower. No forged leaf, omitted unresolved branch, unrelated state or false exact accepted. Max4096 splits; cutoff remains interval.
- Each continuation step thaws previous **immutable independently audited certificate** only if solvent, charges shape/copy/heap/graph-width-word/reservation operations and pre-reserves conservative audit+output+final identity work before every mutation. Commit new immutable proof state only after fresh full independent audit. Small budget can return unchanged prior audited interval after identity checks, no unverified extension. Stage total includes all solver and audit work. Final audit hardened shape/guard reservation and heap bound costs; no machine-time/ATP equivalence.
- All graph pair classification and selected metered constructor charged for every arm (common actual work8,935,996). Independent raw HKB pair classifier and exhaustive clique optimum (including n65 structured fixtures) only evaluator. No returned valid interval excludes independent optimum.

## Actual HKB matched-budget panel

8 fresh seed groups ×8 fact regimes ×n13/25/65 ×4 caps n×20/60/200/600 =768 per arm. Three new actual HKB typed same-source odd-cycle regimes (simple/paired/chorded), plus dense, chain, functional clashes, mixed/source aliases. n65 crosses width-word boundary. Strong one-shot escrow cover, audited root reserved/optimistic, audited direct clique/hybrid witness; repeated cheap cover probe + same graph restarted cover/root/root optimistic/hybrid/direct clique. Direct clique/hybrid audited witness only contributes lower and trivial n upper, never its algorithm-complete flag; combine prior interval. New solver one-shot, two-stage or three-stage same paid probe shares and cumulative cap. Approximate accepted means gap≤max(1,n//8), not fact.

| Arm | Valid /768 | Exact independent optimum | Tolerated interval accepted | Sum gap | Incremental logical work |
|---|---:|---:|---:|---:|---:|
| One-shot escrow cover |768|169|544|3,575|895,476|
| One-shot root reserved |512|256|414|12,447|957,815|
| One-shot root optimistic |529|309|529|8,945|1,384,411|
| One-shot clique witness |553|72|72|21,990|1,104,035|
| One-shot hybrid witness |704|72|72|21,409|992,669|
| Restart cover |768|148|528|4,920|1,289,863|
| Restart root reserved |768|237|392|8,624|1,352,133|
| Restart root optimistic |768|268|444|8,177|1,718,219|
| Restart direct clique |768|72|136|11,928|1,487,092|
| Restart hybrid |768|72|136|11,937|1,350,395|
| New one-shot |768|441|560|3,549|1,840,769|
| New continuation two |768|438|560|4,398|1,959,590|
| New continuation three |768|418|548|5,329|2,170,341|

New one-shot +132 independently exact vs old root optimistic, all valid vs529, +32.96% incremental cost. Two-stage continuation +170 exact and +116 tolerated vs matched restart root optimistic, +14.05% incremental cost. New one-shot/two/three actual full tree splits8,627/8,283/7,843; audit work602,105/739,556/972,563. Full work (including common graph):10,776,765 /10,895,586 /11,106,337; old root optimistic10,320,407, restarted10,654,215. Positive is **structural proof coverage**, not general speedup.

At each cap200n and600n new one-shot **192/192 independently exact**; two-stage also192/192; three-stage 189/192 at200n and192/192 at600n. Old root optimistic117/192 at both; restarted root optimistic109 and117. Real odd-cycle cases old root independent certificate never exact (0/96), new once/two/three48/96 (all high-cap cases). Chorded 6→49. At very low cap20n old escrow valid192/192 with16 exact/accepted; new valid192 but0 exact/accepted. At medium60n new one-shot57 exact vs escrow51 but old root optimistic75/145 valid. Explicit resource/intent controls matter.

Every returned interval contains independent optimum; zero unsafe or cap overrun, monotonic tightness across actual audited continuation stages. 6/6 tests: exact odd-cycle branch certificate, audit minimum budget boundary; forged missing split/leaf/queue/wrong bound/color rejected; pending stage monotone prefix reuse; foreign token/revised owner refuses; n65 wide-word scaling; malformed cursor refusal. Initial less conservative cost schedule preserved scratch V1 for audit, final meter includes full shape checks/heap worst-case/receipt materialization.

**Recommendation:** optional new independently verified branch certificate for exact requests when root-only upper remains loose and sufficient work available. Keep escrow one-shot for tight interval budgets. Retained state is useful because restart cannot recover audited branch coverage, but multiple full-state audits cost extra versus new one-shot; no blanket replacement and no learned metareasoning test yet (cheap new marginal actions not demonstrated versus new one-shot). Next meaningful optimization: compact partition proof/delta verifier on immutable already-audited branch state with mandatory independently checked final frontier, reducing repeated audit cost; preserve zero omission/false optimum.

Artifacts: incremental_interval.py, benchmark_incremental_interval.py, incremental_interval_metrics.json, test_incremental_interval.py. Source hashes in metrics. Copy package files only, not snapshot source duplicates.

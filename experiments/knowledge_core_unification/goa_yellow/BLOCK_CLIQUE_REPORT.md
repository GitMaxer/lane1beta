# Articulation/biconnected block clique cover — exact structural, negative efficiency

Original bounded lowlink DFS based on Tarjan, [Depth-First Search and Linear Graph Algorithms, SIAM 1972](https://doi.org/10.1137/0201010), no external code copied. On an undirected positive fact-compatibility graph any clique of size≥2 lies in one biconnected block (edge K2 counts). Isolated singleton only when maximal. No relaxed k-plex/QC transfer: incomplete structures do not obey this property. Current HKB is sole factual authority; no arbitrary proximity, geometry or semantic proof.

Candidate positive-edge DFS stack emits blocks including bridges and isolated vertices. Independent audit checks exact full positive adjacency row coverage with no overlapping edges, and incidence forest between blocks/original vertices. This proves the clique-cover theorem even if a conservative coarse cover is presented; it does not assert decomposition minimality independently. Separate external small actual component-removal articulation/bridge oracle matches every generated output. Incidence cycle tamper, edge omission, duplicated singleton and invalid overlap refused. Local maximum branch search uses safe full-width core+color, independent root color/size upper validation, actual full positive/hard witness check; algorithm completion distinct from independently closed upper. Local maximal BK pivot per noncomplete block, all complete blocks direct emitter; every emitted witness independently global-maximal verified. Independent enumeration completeness only if all blocks fully compatible and all emitted; general BK completeness is algorithmic, not independent exhaustive. Budget includes every stack/partition/cover/search/output/audit with declared scalar/graph-width-word schedule; no inference on cutoff.

## Correctness

Exhaustive all undirected graphs n≤5 (1,100 graphs including empty), exact independent subset oracle for maximum/maximal; every cap boundary on actual hard-conflict/bridge motif and malformed certificate cases. Fresh actual HKB 96 maps, 8 families ×4 sizes8/24/64/128 ×3 seeds. Current complete view verified, selected graph exact pair classification parity, independent actual graph-free exact cardinality/maximal topology controls (all feasible full4096), independent brute n8. Actual motif inspected, not fabricated adjacency:60/96 actual articulation,51/96 bridge graphs,12/96 explicit forbidden pair families. Directed path128 gives127 K2 bridges/126 articulation vertices; branching bundle128 maxblock6 and31 blocks; duplicate proposition chain128 maxblock4/83 blocks; functional-clash articulation128 maxblock4/44 blocks; dense cycle/subject single block128; sparse multisource all isolated. Detached local extraction many subject seeds not claim public reachability. Entire panel12,960 rows across both fresh verified graph construction and graph-sunk, full1e8 and n×150/n×600, two output limits8/32. All96 exact max witnesses independent optimum, maximal full110/192 complete objective cases (remaining output limit),77 independently complete direct-block cases, no invalid witness or false completion. Actual logical budget includes verification, graph construction where relevant, decomposition and independent audit; common prior extraction separately recorded.

## Negative performance (matched full budgets)

| maximum mode | exact complete | total work |
|---|---:|---:|
| block graph-sunk |96|2,862,782|
| component graph-sunk |96|425,072|
| root-color cert graph-sunk|96|391,953|
| hybrid always-color graph-sunk|96|323,218|
| block fresh graph|96|4,564,432|
| actual direct topology without graph|96|920,807|

Path graph n128 only beats root and hybrid, still loses component (21,606 vs10,649). Every other actual family slower than root; dense cycle30.34× and complete shared subject53.21×. At mid cap block graph-sunk84/96 complete vs component/root/hybrid96; low54/96 vs component96. No cap headroom or default promotion.

| maximal mode | complete requested objectives | complete-case work |
|---|---:|---:|
| block graph-sunk |110/192|5,531,887|
| component graph-sunk|110/192|1,656,524|
| BK pivot graph-sunk|110/192|1,562,118|
| BK degeneracy graph-sunk|110/192|5,867,864|
| block fresh graph|110/192|7,208,290|
| actual graph-free topology|110/192|1,645,428|

Block only modestly beats degeneracy, never strongest pivot at full paired cases. At mid cap graph-sunk86 complete vs pivot98; fresh72 vs pivot86 and topology110. Dense graph decomposition cost dominates even after auditing. Root certificate and topology are stronger controls than merely adding another graph decomposition. **Retain detached result as negative, do not integrate as runtime/default.** Next distinct candidate: positive-graph bipartite/triangle-free direct certified maximum and maximal edges, no graph decomposition needed; use actual functional incompatibility bipartite and odd-cycle cases to assess.

Frozen source SHA256 `e86334697ac60059a1d9aed7c3e47280b19ed166a6074c09de4a06e93e5e88ed`; test `6bc4fb922a213c31d1ab8fc06dec61c40583d5758158ee68348c1d8e809d8ca0`; benchmark `aa9d53a6ade0df3977a98b78631b9880fe071439e68507c599d6498d7c2e9940`; raw `538754ebdd4b07719076bdca617c9b994a49cd4dbc3ff6d9571f61795502b1c0`. Initial source fixture tool error was a verification attribute typo (`v.complete` required), corrected before complete benchmark, no missing cases/golden alteration. No branch push.

# GOA-YELLOW: exact distinct-proposition utility via subject topology

## Structural proof
Current explicit HKB positive-observation compatibility permits different sources to join only identical proposition. If a clique contains >1 distinct proposition it lies in one source (pick unlike-source pair; every other row differs in source from at least one, hence shares their proposition). A single proposition can be represented by one observation, so nonnegative distinct-proposition utility optimum can be attained entirely in one source. Within that source, for two different subjects A,B, all selected cross pairs are compatible iff either ALL A rows point to B or ALL B rows point to A. If neither, choose a non-pointing row from each: incompatible. Actual schema/type validation ensures endpoint identity makes typed join valid. Functional clashes only same subject+role different object.

Each nonempty selected subject can entirely point to at most one other subject, so to cover k(k-1)/2 subject pairs with <=k such directed assignments requires k<=3. At k=3 all three subjects each point to exactly one other, forming directed 3-cycle. Thus exact maximum nonnegative distinct-proposition weight is maximum over:
1. one subject: sum all nonfunctional proposition weights plus maximum observed weight per functional role;
2. ordered pair A->B: weight of all positive propositions from A to B plus unrestricted best B (functional constraints separate);
3. directed 3-cycle A->B->C->A: sum of three positive bundle weights.
There is no need to enumerate larger clique subjects. Duplicate (source,proposition) records can be collapsed to least actual row ID after identical role/domain/target/functionality/source verification: within that source, all adjacency and utility fields identical. No merging across sources, different propositions or changed schema. Zero utility propositions omitted, all zero gives empty result. Tie by source, topology kind, subject ordering, then least record/functional proposition. Caller supplies exact coverage of visible (subject,predicate,object), bounded nonnegative integer weights; no learned credibility, no empirical support, no independence or factual promotion.

Declared compatibility contract hkb-positive-cross-source-identity-same-source-typed-join-functional-v1. Exact upper guarantee only under that policy: if future classifier adds arbitrary co-observation joins, broadens cross-source relations or changes hard clashes, disable this theorem. Integration must pin actual classifier contract. Result and audit explicitly label contract. Public mode mismatch refuses.

## Implementation / independent audit
subject_topology: hash dedup, local weighted subject/functional-slot and directed-bundle grouping, per-source transient subject-index bitsets, triangle intersections out[B]&in[A] with canonical least-A rotation (both orientations preserved). direct_topology: sorted independent dedup, sorted per-role winner/bundle accumulation and direct adjacency-list smaller-side intersection, no bitset triangle dependency. Each mode independently rereads all actual current records and audits opposite algorithm, all groups and exact global optimum; witness independently checks strictly unique positive-weight proposition, same source, actual current row IDs, functional slots and <=3 subject cross condition. Owner/generation/scope, typed schema, current complete slots verified before production; no external cache/token. Generic global weighted-color control uses prior full verified view graph and exact group-aware B&B; direct per-source split control dedups exact same-source propositions, assembles explicit actual compatibility pairs with selected constructor, then weighted-color B&B. To avoid a giant audit reserve handicapping controls, compute independent all-group exact upper first, keep it private from solver, then reserve witness check only; controls can return verified nonoptimal lower (including empty). Search completion separate from independent equality. No graph building needed for topology; no native, global geometry or HKB write.

## Frozen actual Map panel
Protocol 223e468ee6fefe249be13a9a273a9edeb2a5a47833945beee3d8918b8c916b94. 120 actual Maps: 3 seeds x4 sizes8/24/64/128 x10 families (sparse/dense/forbidden-heavy/typed-chain/mixed/duplicate source/multisource same proposition/subject cycle/two-subject asymmetric/many-subject). Full cap plus n*150 and n*600, all phases actually run and common current verification/typed grouping counted. Objective total10,758 each panel.

| Full cap | verified/120 | independent optima | utility sum | all work | graph-sunk work* |
|---|---:|---:|---:|---:|---:|
| subject topology/hash+bitset production, sorted/direct audit|120|120|10758|883559|883559|
| direct sorted topology, hash+bitset audit|120|120|10758|883559|883559|
| direct per-source split weighted B&B|120|120|10758|2923409|2923409|
| generic global weighted B&B|120|120|10758|14999056|12274568|

*Only subtract full current graph construction for generic; common current verification and audit still charged. Full topology reduces work69.78% vs strongest non-topology direct split,94.11% vs generic,92.80% even with global graph sunk. Hash+bitset production186650 vs sorted/direct305409 (−38.89%) but reciprocal audit swaps costs: full total EXACTLY equal; no claim outperforming strongest direct topology. This is recognition of specialized polynomial theorem, not generic NP-hard breakthrough. Actual fixture audit recorded 1402 equivalent duplicate rows,2073 positive single-subject candidates,1403 directed pairs and133 directed triangles. Weighted B&B especially costly on asymmetric two-subject family; no general graph guarantee.

| cap | method | verified/120 | independent optimum | objective sum (truth10758) | all work |
|---|---|---:|---:|---:|---:|
| n*150 | subject topology|69|69|4751|852760|
| n*150 |direct topology|69|69|4751|853842|
| n*150 |source split|120|18|903|910648|
| n*150 |generic|0|0|0|919558|
| n*600 |subject topology / direct|120|120|10758|883559 each|
| n*600 |source split|120|114|6644|2317263|
| n*600 |generic|101|70|3428|3677965|

Tightly bounded topology refuses51/120 when independent all-group audit cannot fit; never claims partial optimum. Source split returns more independently checked lower intervals (some empty) but much lower utility, not comparable as exact-output count. No universal availability gain at tiny budgets. No posthoc parameter tuning, negative retained. Logical work schedule only, no wall time/physical energy/semantic support claim. Graph-sunk full arithmetic is not actual cap execution.

## Validation
511 nonempty authored actual HKB subsets, independent exhaustive compatible-subset oracle all four modes. 4095 actual same-source directed arc subset maps on four subjects (all directed non-self 12 arcs), weighted brute oracle against topology. 60 additional fresh actual n<=10 randomized brute cases. 3-cycle optimum vs invalid 4-cycle; exact asymmetric pair A->B + unrestricted B with functional maximum; multiple same-source role/source-prop duplicates; all-zero/ties; forged utility coverage, source, stale/incomplete/omitted view, conflicting functional alternatives, multiple sources with distinct propositions, duplicate/zero proposition/foreign/malformed witness refuse. Exact and one-less caps per full fixture; all caps 0..exact on authored case. Every verified large benchmark witness explicitly checked against actual HKB pair classifications and exact upper from opposite group algorithm. API proposition_diverse_witness(world,view,verification_budget,utilities,owner,total_budget,mode='subject_topology') and standalone audit_proposition_witness repeat actual current view verification and independent all-group audit. Both return structural proposition-diverse compatibility witness only; no source independence/fact/new-memory authority. Recommend opt-in only for explicit distinct-proposition utility and known compatibility contract, not replacement for general clique, graph reasoning, or native readout.

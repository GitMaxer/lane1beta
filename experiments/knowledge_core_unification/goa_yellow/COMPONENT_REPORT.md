# GOA-YELLOW · independently checkable clique caps and component operators

## Mechanism and safety

A positive-edge component partition excludes cross-component cliques. Any
properly verified disjoint partition of all vertices with no positive
cross-edges proves this upper bound, without requiring the verifier to
trust BFS internals. Independent color classes supply a second upper
bound. Functional-slot constraints are **not** at-most-one-fact: repeated
same-value observations can be mutually compatible. For a disjoint slot
group of value buckets whose cross-bucket pairs are all explicitly
forbidden, the local cap is the largest bucket intersection with the
component; sum caps plus ungrouped vertices. Unknown pairs may not
authorize a group constraint.

The optional HKB metadata adapter reads only current qualified FactGraph
record IDs, validates scope/generation before/after, and proposes functional
groups; the solver charges and verifies explicit forbidden relations
before using them. A separate pairwise verifier independently checks the
group partition/cross-value relations, every component partition, color
class and emitted clique. Incomplete preprocessing is discarded as
authority. Independent certificate upper and algorithm traversal upper are
separate. A validated witness meeting the independent upper really
certifies local optimum without replay. A tighter upper claimed by
exhausted branching is not independently proved merely by checking
the receipt schema. None of these structural results is HKB truth or
autonomous semantic learning.

## Independent qualification

`test_component_clique`: **6/6 groups**, including pinned real HKB
implementation and adversarial receipt checks. All 1,100 simple graphs
on 0–5 vertices × two operators checked by independent exhaustive set
oracle, plus 30 random three-state 6/8/10-node graphs ×7 work budgets ×two
operators, deterministic repeat, explicit duplicate-value groups,
cross-conflict/unknown/overlapping group rejection, false partition/color
receipts, global output-cap and stale scope/version tests.
Full frozen-operator + hybrid + component test suite **18/18**.

Pinned actual HKB Map implementation SHA256
`68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`
(root's current reference source). This is a new typed-map fixture, not a
native organism/speech/physics experiment. Ten externally constructed
observations, three functional slots with conflicting alternatives,
repeated same-value facts from supplied sources, and unknown pair receipts.
Actual current FactGraph builder consumed 55 record/pair units:
6 compatible, 5 forbidden, 34 unknown pairs. Read-only group extraction
60 separately charged record/role/preparation units, three groups.
Component exact max clique size **2**, independently certified upper **2**,
424 search units (276 preprocessing). Eight exact maximal cliques,
360 component-BK units (136 preprocessing). Independent small oracle
agrees over cutoffs. Original HKB version preserved; stale revised
snapshot refusal and partial group extraction no-authority verified.
No HKB mutation, other branch, or native state touched.

Run actual fixture using the independently obtained pinned HKB core path:
`GOA_HKB_CORE_PATH=... python -m unittest -v test_component_clique`.
Standalone root staging uses `GOA_FACT_COMPAT_PACKAGE_PARENT` optionally;
integrated package uses its own FactGraph adapter.

## Equal whole-search-cap benchmark

Locked protocol hash
`a2029cc3189d61cdcfb8345c7bcb5ba45c9599e7041e5e54490e5195dab273dd`.
180 fresh graph instances × 2 budgets × 5 operators = **1,800** rows,
3,600 solver invocations including deterministic repeat, all structural
receipts independently verified. 360 maximum-solver rows on known truth,
340 complete, 225 independently certified via explicit caps, zero wrong
known maxima. Labels/order permuted; deterministic family topologies
are repeated structural fixtures, not independent topology diversity.
All 20/20 graph instances each in connected_sparse, connected_dense,
functional_connected and functional panels were in fact connected.

| Maximum operator | Complete/360 | Witness sum | Charged whole work | Explicit independent optimum cert |
|---|---:|---:|---:|---:|
| Prior strongest static core+color | **256** | **3,718** | **3,085,309** | 0 emitted |
| Component, no groups | 248 | 3,707 | 3,322,960 | 141 |
| Component, with groups where available | 243 | 3,687 | 3,464,142 | 136 |

**New maximum operators fail the predeclared performance gate.** With
groups: 0 wins, 329 ties, 31 losses by certification then witness size;
+12.28% search units versus static. Without groups: 0 wins, 346 ties,
14 losses; +7.70% work. Upfront partition/color-certificate/group
verification is expensive. New explicit locally verifiable optimum
certificates are useful, but they are a different goal from faster
completion. The static solver's zero explicit certificates does not
mean zero algorithmically correct maxima.

Group constraints did not help these functional panels. On disconnected
functional slots, explicit verification spent budget on groups already
separated by positive-edge components: group route 35/40 completions,
versus 40/40 static and 40/40 no-group. On connected functional panels
groups reduce aggregate feasible witness size at equal budget. No
promotion by cherry-picking only independent-certificate count.

| Maximal enumeration | Complete/360 | Budget cutoffs | Output cutoffs | Returned witnesses | Whole work |
|---|---:|---:|---:|---:|---:|
| Existing pivot BK | 122 | 102 | 136 | **24,663** | **3,129,307** |
| Component BK | **132** | 98 | 130 | 23,123 | 3,207,509 |

All +10 complete enumerations come from disconnected functional slots
(35/40 vs25/40, 23.44% less work in that family); remaining eight families
unchanged completion. Overall +2.50% work and fewer returned witnesses,
so not a universal improvement. The separate explicit output-limit
denominator remains important.

Work meter is the common deterministic scalar/bit-word convention, not
CPU instructions, HKB read cost, or physiology. Graph generation,
construction including validation, witness verification and observational
wall timing are separate columns in `COMPONENT_BENCHMARK.json`.

## Recommendation

Keep prior strongest static core+color as maximum default candidate. Keep
the component and group-cap path opt-in for independently inspectable
proof obligations, not automatic speedup. Component BK may be tested
prospectively when a disconnected qualified fact graph requires complete
maximal enumeration under an explicit output cap; no blanket replacement.
A future independently preregistered comparison can avoid redundant
group verification by first deriving a positive-edge partition and then
verifying only cross-value conflicts *within* a component when that
candidate bound can actually improve its cap. Another route is to emit
color certificates opportunistically from the static solver's existing
bound pass rather than repeat a full coloring. Neither hypothesis was
retuned on these results.

Artifacts: `component_clique.py`, `test_component_clique.py`,
`benchmark_components.py`, `COMPONENT_PROTOCOL.md`,
`COMPONENT_BENCHMARK.json`. Earlier operator and hybrid files unchanged.

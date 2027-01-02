# GOA-YELLOW · component and functional-clash bound protocol

Predeclared 2027-01-02 04:04 UTC, before implementing/testing component module.
Prior operator and hybrid source/results remain frozen.

## Mathematical invariants

A clique in an undirected explicit compatibility graph lies wholly within
one positive-edge connected component. A disjoint vertex partition with
no crossing compatible edges suffices for independent verification, even
without proving each part internally connected. Component cardinality is
a safe upper bound. Independent color classes on a component bound clique
size by class count. For a functional slot with different object values,
every cross-value pair must be explicitly forbidden before grouping is
trusted. A clique may contain multiple records for the same object; group
bound is the largest bucket multiplicity intersecting the component, NOT
one. Add disjoint group caps plus ungrouped vertices. No unsupported
group metadata or entity proximity can lower a bound.

The proposed solver charges the greedy incumbent, component partition,
optional group verification, color certificate and exact core+color
search in a single deterministic search budget. Incomplete decomposition
is discarded; feasibility survives, no unsupported upper bound. Separate
the independent certificate upper bound from any stronger algorithmic
bound obtained by complete traversal. Never claim independent global
optimality from witness verification alone. Maximal enumeration must
retain a global output cap and budget, and each emitted clique must be
independently verified maximal in the original graph.

Optional current HKB adapter inspects only admitted graph record IDs,
pins scope/generation, reads actual functional role metadata, and emits
proposed groups, separately charging record/metadata work. Solver still
checks forbidden pairs independently. No HKB write or new fact. If
metadata unavailable, ordinary exact search may remain available; no
unsupported group bound. HKB setup/pair classification and actual native
physics are separate from synthetic graph search work.

## Validation

Independent exhaustive set oracle for all undirected graphs on 0..5
vertices, random 6–10 three-state graphs with budget cutoffs; explicit
functional duplicates, overlapping/missing/forged groups, false color
partition, false component partition, empty graph and enumeration cap.
Pinned actual HKB Map if available through the existing root fixture:
several functional slots with conflicting alternative values, repeated
same-value facts and unknown source pairs; stale scope/version refusal,
preserve original HKB state and compare exact solver/enum to independent
small oracle.

## Equal full search-cap benchmark (no selection/tuning)

Fresh seeds 2101,2103,2107,2111,2113; n=24,48,96,192;
budget 8,000 and40,000; nine fixed families:
1. disjoint dense components: equal six groups, within p=.70;
2. disjoint cliques: equal six groups, exact n/6;
3. disconnected heterogeneous groups: 1/2 dense plus smaller sparse groups;
4. connected sparse: p=.06 plus deterministic spanning chain;
5. connected dense: p=.70 plus deterministic spanning chain;
6. complete multipartite of 3-vertex parts (known exact n/3);
7. functional slots with three value buckets of duplicate records in
   each slot (cross-value hard forbidden), compatible same proposition;
   other positive edges p=.35, independent unknown/conflict noise;
8. disconnected functional slots, same bucket duplicates, positive
   edges between slots absent, exact maximum bucket multiplicity;
9. connected functional slots with planted bridge between slots, other
   positive edges p=.30 where not hard forbidden.

All nonfunctional nonedges assigned explicit forbidden status with p=.15,
independently. Permute vertex IDs/order. Functional metadata proposed
only on families 7–9, all independently verified by new solver.
Compare strongest previously qualified static hybrid core+color
(`always_color`) vs component solver with grouping disabled vs component
solver with available grouping enabled; all full search budget including
preprocessing. Separate graph construction and witness verification time.
Record all rows, truncations, witness sum, certification count, independently
certified optimum count and paired wins/losses (certification first, witness
size second). No post hoc gate or family selection. Primary pass requires
strict more exact completions without lower aggregate feasible size vs
static baseline. Report regressions; no activation without scoped HKB
qualification. Enumeration compare existing pivot BK vs component pivot BK
with same cap128 on all instances/budgets (not a semantic proof).

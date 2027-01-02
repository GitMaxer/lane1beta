# GOA-YELLOW · conservative exact current-graph representation selection

## Mathematical policy

One bounded current record inventory read/validation, canonical IDs and
typed tags retained query-locally. Count only visible proposition,
functional slot/object, same-source subject/proposition/functional
slot-object, typed incoming/outgoing buckets. No hidden pair enumeration
or density probe during selection.

Hard forbidden unordered count F exact:
sum choose(functional slot count,2) minus choose(functional proposition
count,2). Proposition count P exact. Same-source shared-subject positive
count S_valid = all same-source-subject pairs minus same-source
functional clashes. Union PS = P + S_valid − same-source proposition
overlap. Directed join count J = sum matching I_k O_k − self-joins.
Each distinct unordered pair can contribute at most twice, so

    positive lower = max(PS, ceil(J/2)−F, 0)
    positive upper = min(total pairs−F, PS+J)
    occupied interval = [F+positive lower, F+positive upper].

Graph masks are **never** inferred from these bounds; bounds only select
an exact representation. Occupied count bounds imply monotone explicit
edge-construction and chosen validating-constructor charge bounds.
Grouped assembly exact schedule from visible record/group/matched counts;
compact independent audit cost interval from known tag partitions and
membership scatter, with incoming/outgoing sorted merge iterations
bounded [0,|I|+|O|]. Formula/decision fee and count preflight explicitly
charged. Root pair classifier uses existing declared one unit per pair;
this reference branch additionally charges complete receipt/edge tuple
materialization and final pin.

Only choose grouped if its mandatory independent-audit upper beats
incremental pair lower AND **paid preflight + grouped upper strictly
beats fixed pair lower**. Else guaranteed-pair when pair upper ≤ group
lower, otherwise abstain/reference. Grouped builds from stored local tags
(no second HKB read) then independent compact audit explicitly re-reads
current inventory and must finish. Pair route actually classifies each
current pair from existing local record/role refs, no second HKB read and
no fabricated grouped pair receipts. Both invoke same fully validating
constructor selector. Route independent of later budget outcome; no retry
on cutoff; failed required audit/build hides graph/certificate/partial
receipts. Low-level current-key API not query-closure proof, no factual or
native privilege.

## Qualification

Locked protocol SHA256
`cf99cae37b178f05e5b1e1dfa4b770163cfbedb0a8a864431f570baf9fbdadd6`.
5/5 new test groups; **62/62 combined frozen suite**.
Actual pinned typed HKB implementation root reference SHA256
`68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`.
511 authored actual subsets across duplicate proposition, functional
clash, typed joins, shared-subject and unknown boundaries, 24 random
typed current maps with exact cap and one-less refusal. Controlled dense/
forbidden grouped and sparse reference; guarded lookup-only adapter
measured exactly n record reads on reference, 2n on grouped (second n
explicit independent verifier), no global record enumeration. Malformed
type/duplicate/foreign/stale ID refusal. Original current HKB unchanged;
no native SNN/knowledge modification.

Fresh147 actual-Map cases (3 seeds ×7 sizes n8..512 ×7 families) full
exact mask parity on all, actual positive/forbidden counts inside
declared bounds, 84 exact occupied intervals. Verified route cost
intervals for **both representations even when unselected**: grouped
assembly schedule isolated from equivalent fixed grouped initial
read/tag charge, actual independent audit inside predicted interval;
actual reference formula uses previously classified edge count and same
constructor. All36 selected grouped builds pass strict full-work
guarantee vs fixed pair; selected group audit independently verified.
Reference pair relation receipts all match original root classifier
exactly. All exact selected budgets pass and one unit less explicitly
refuses with no result. No hidden pair scan in preflight.

## Fresh mixed-workload comparison

Old pair-classification units differ from more granular group operation
schedule; this comparison is declared GOA accounting, not CPU
instruction count, ATP, or wall-time guarantee. Fixed grouped includes
mandatory independent current group audit; fixed reference pair root
classification + same cost-aware constructor, no added group audit.
Preflight paid on all selector cases. Offline min of the two full fixed
costs is a diagnostic clairvoyant control, never used for selection.

| Representation | Whole declared work (147 cases) |
|---|---:|
| Fixed pair classifier + explicit selector build |83,883,326|
| Fixed grouped + independent audit |22,249,527|
| Conservative selector |**19,765,110**|
| Offline min fixed (unavailable to policy) |16,476,736|

Selector −76.44% relative fixed pair, −11.17% relative strongest fixed
mixed panel (grouped), offline regret +3,288,374 /+19.96%.
Preflight aggregate1,468,945 units. 36 grouped guaranteed,94 guaranteed
pair,17 abstain/reference. Every grouped choice strictly beats fixed
pair actual, consistent with declared proof. Selector below fixed
grouped on100/147 and fixed pair on36/147. No claim per-case optimality
or speed: fixed pair can avoid preflight and extra receipt-freeze
charges, so sparse reference branch overhead is substantial; aggregate
improvement comes from avoiding grouped construction/audit in those
families and using grouped only with justified lower/upper dominance.

| Family | Grouped selected /21 | Guaranteed pair | Abstain/reference | Fixed pair | Fixed grouped+audit | Selected |
|---|---:|---:|---:|---:|---:|---:|
| Sparse |0|21|0|733,167|2,340,717|1,453,845|
| Dense |15|6|0|36,648,429|3,350,652|3,419,373|
| Forbidden-heavy |15|6|0|36,648,429|3,516,828|3,626,517|
| Typed chain |0|21|0|1,069,407|3,076,515|1,815,276|
| Mixed |0|13|8|2,457,337|3,275,765|3,198,308|
| Intermediate |6|12|3|4,246,435|3,355,801|3,422,707|
| Overlap |0|15|6|2,080,122|3,333,249|2,829,084|

No grouped promotion on sparse/typed-chain/mixed/overlap under current
strong guarantee. Exact occupied intervals for sparse, dense, forbidden
and intermediate (84/147); typed joins create uncertainty in other
families. n8 and n16 always reference, actual selector higher than fixed
reference due paid preflight; n32 six grouped but aggregate selected
179,718 vs fixed pair143,049. n64+ mixed aggregate benefit; n512 heavily
weights aggregate. Median observed wall times pair1.128ms, grouped0.620ms,
selector1.233ms; no runtime speedup claimed (selection/preflight costs
real). These regressions are retained, not post-hoc excluded.

## Decision and integration

Exact correctness/guarantee passed and aggregate declared work improves
over strongest fixed; useful **conservative opt-in representation
selector** when independently verified grouped result is desired and
mixed larger workloads justify preflight. It is not a cheap simple-query
default; prior pair route should remain available for small/sparse cases
without preflight. Future independently preregistered shape-only
abstention can avoid preflight where even optimistic grouped cost could
not beat pessimistic fixed pair; tighter exact join-union counts may
reduce abstentions, but no current retuning. Any menu integration must
separately qualify current closed view and preserve combined cap,
certificate/audit receipts, owner/generation/context. No HKB write, native
geometry, RACR or semantic truth authorization.

API: select_fact_representation(world, keys=..., owner=..., generation=...,
scope=..., scope_version=..., budget=...) returns RepresentationResult
with exact chosen graph only on ok, current pins, decision intervals,
preflight/route/build/audit work, either grouped verified certificate
or actually classified pair receipt tuple. Low-level not query closure.
Artifacts: representation_selector.py, test_representation_selector.py,
benchmark_representation_selector.py, REPRESENTATION_SELECTOR_PROTOCOL.md,
REPRESENTATION_SELECTOR_BENCHMARK.json. Previous files unchanged.

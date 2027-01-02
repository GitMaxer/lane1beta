# GOA-YELLOW · incumbent-dependent relaxed-structure search

## Mathematical mechanism and source review

Reviewed primary [Gao et al., IJCAI 2018 PDF](https://ijcai.org/proceedings/2018/0201.pdf):
degree cuts relative to a lower bound, selected-set nonneighbor capacity,
preprocessing and branch reductions. Reviewed primary [Yu & Long,
FastQC](https://arxiv.org/html/2305.14047v2), especially the
non-hereditary nature of minimum-degree quasi-cliques and final-size
upper bound from a selected vertex's potential degree. This independent
reference is not their published algorithm or complexity claim. No
external code copied. FastQC also defines connectedness and maximal
enumeration; GOA preserves its existing maximum minimum-degree QC
criterion (no extra connectedness condition at gamma<.5).

For any improvement over incumbent L, final size t≥L+1 must satisfy
minimum degree ≥ t−k (k-plex), or ≥ceil(gamma·(t−1)) (QC). This permits
iterative elimination against the necessary threshold in branch
selected-plus-candidate graph; a selected low-degree vertex disproves
the entire improving branch. Selected v also limits the maximum achievable
size by potential degree d(v,R∪P)+k for k-plex, or
floor(d(v,R∪P)/gamma)+1 for QC. At this upper size cap the largest allowed
nonneighbor count is fixed k−1 or cap−1−ceil(gamma·(cap−1)). Saturated
selected vertices force all future members to be compatible neighbors;
optional vertices exceeding allowable selected nonneighbors are excluded.

The key QC distinction: a currently invalid prefix can become valid
after suitable vertices are added, so only potential final-size/degree
constraints prune it. The seed is a feasible greedy prefix heuristic,
not an assertion that all feasible QCs are hereditary. Exact search
continues across nonhereditary prefixes. Explicit forbidden pairs are
always rejected, independently of whether a missing positive edge would
otherwise be allowed by the degree relaxation. Every relaxed output,
including an incidental full clique, is always a **hypothesis** listing
its missing pairs. No semantic fact or HKB write.

## Qualification

Locked protocol SHA256
`9dcae74e73aaec24103e12db35e5185362608b50b6edcc2ed4dda219af040c77`.
All **5/5 new test groups**; combined frozen suite **29/29** including
prior pinned HKB tests (this phase itself is detached). Independent
exhaustive set oracle all 1,100 simple graphs 0–5 ×7 parameter choices
×2 new modes = **15,400** cases, deterministic repeats. 24 random
three-state 6/8/10/12-node graphs ×7 cutoffs ×7 parameter choices ×2
modes = 2,352 additional oracle/cutoff cases, plus invalid-QC-prefix
recovery, forbidden/unknown mutation, actual reduction, tampered receipt
and malformed parameter tests.

## Fresh equal-budget panel

140 graph instances ×2 budgets ×4 parameters ×3 modes = **3,360 rows**,
6,720 solver invocations including deterministic repeat, all structural
witnesses independently verified. 1,200 rows with independently known
optimum (exhaustive n=16 and proved disjoint-clique cases for these
parameters), 764 complete, zero wrong known maxima. Proof for these
disjoint cases: if a k-plex of size t spans two components, each used
component must contain at least t−k+1 vertices, so t≤2(k−1); a local clique
of width n/4≥4 attains or exceeds this for k2,k3. QC gamma≥1/2 cannot span
two disconnected components. Deterministic disjoint/star topology with
new label orders is ordering robustness, not independent topology diversity.

All within the same charged entire search cap, including seed, every
reduction and branch. Seeded control isolates the seed's contribution
from new pruning, not just comparison to the old weak reference.
Graph setup, independent verification and observational wall time
reported separately. Work is deterministic scalar/bit-word convention,
not exact CPU instructions, native energy or HKB accesses.

| Parameter | Prior complete/280 | Seeded complete/280 | Pruned complete/280 | Witness sum prior / seeded / pruned | Pruned work vs prior / seeded |
|---|---:|---:|---:|---|---|
| k=2 | 63 | 63 | **143** | 2602 / 2634 / 2626 | −33.47% / −33.62% |
| k=3 | 45 | 44 | **128** | 2507 / 2540 / 2689 | −28.85% / −28.91% |
| QC gamma=1/2 | 68 | 69 | **123** | 2893 / 3780 / 3784 | −20.77% / −20.55% |
| QC gamma=2/3 | 80 | 81 | **135** | 2325 / 3377 / 3459 | −25.14% / −25.09% |

Quality pair comparisons (certification first, feasible witness size next),
pruned vs seeded: k2 106 wins/157 ties/17 losses; k3 110/157/13;
QC1/2 70/190/20; QC2/3 79/193/8. All cutoff cases retained.

**Preregistered gate:** k3, QC1/2 and QC2/3 pass against both strong
controls (strict more completion and nondecreasing aggregate witness
size). k2 passes versus original but **fails strict joint gate** versus
seeded (−8 aggregate witness size despite +80 certifications and much
lower work). This is an explicit negative for blanket k2 promotion.
No parameter retuning. QC seed alone clearly improves anytime witness
size (e.g. gamma1/2 3780 vs2893 prior); pruning gives further completion
rather than attributing all gain to core rules.

Regressions matter: QC1/2 dense witness sum927 vs957 seeded, no completion
gain; QC1/2 and QC2/3 near-complete finish12/40 vs15/40 seeded.
k2 disjoint witness517 vs548 seeded despite +18 certifications.
Sparse/star and planted cases explain much improvement, but no
post-hoc family-specific promotion. Across k3 and QC parameters,
charged work and completion improve under the locked mixed workload,
not every graph. Median measured solver-only times are observational;
no standalone wall-time/native speedup claim.

## Recommendation

Integrate as an *optional qualified hypothesis operator* in GOA's
operator arsenal, not a new factual proof source. Prefer pruned k3/QC
when benchmark-calibrated top-level routing values more completed
relaxed structural search; preserve existing seeded/reference controls
for regression checks and anytime witness priority. Keep k2 candidate
and all uncertain classes default-off pending new preregistered
comparison/explicit user quality preference. No automatic native
activation, HKB lifecycle write, global geometry or neural plasticity.
Derived hypotheses must pass the existing typed evidence/provenance
boundary before any native readout or further knowledge evaluation.

Evidence: `relaxed_core.py`, `test_relaxed_core.py`,
`benchmark_relaxed_core.py`, `RELAXED_CORE_PROTOCOL.md`,
`RELAXED_CORE_BENCHMARK.json` (all compact rows, paired family metrics,
separate setup/verification timing). Earlier implementations frozen.

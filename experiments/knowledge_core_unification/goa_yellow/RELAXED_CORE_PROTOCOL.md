# GOA-YELLOW · bounded k-plex / minimum-degree QC refinement

Locked before implementation/evaluation; no previous frozen result modified.

## Source and mathematical scope

Primary papers reviewed: Gao et al., IJCAI 2018 [PDF](https://ijcai.org/proceedings/2018/0201.pdf),
especially incumbent-dependent degree reduction and selected-set missing
neighbor constraints; Yu & Long, FastQC [arXiv HTML](https://arxiv.org/html/2305.14047v2),
particularly non-hereditary QC and selected-vertex degree upper bound.
Independent implementation, not a reproduction of those solvers or their
published complexity claims. Retain prior GOA ontology: positive edge
is explicit local fact compatibility, hard forbidden pairs never occur
in any witness, remaining absent pairs are unresolved. Every relaxed
result is a hypothesis listing missing pairs, even if it is incidentally
a clique. Prior QC means exact rational min-degree criterion (no separate
connectedness requirement at gamma<.5); do not silently change semantics.

For incumbent size L, any improving solution size t>=L+1 has min degree
>=max(0,L+1-k) for k-plex, >=ceil(gamma*L) for QC. On branch selected
set R plus candidate P, remove optional vertices below that necessary
degree in R∪P; reject branch if a selected vertex fails. Iterate to
fixed point (or cutoff); no deleted optional vertex can be in an
improving extension. Selected k-plex prefix is hereditary. For QC,
an infeasible prefix may become feasible; **never prune merely because
prefix currently fails**. For selected v, final QC size ≤ floor(deg(v,R∪P)/gamma)+1.
At maximum branch size cap, the largest allowed missing degree is
cap−1−ceil(gamma*(cap−1)); this is nondecreasing in cap. If an already
selected vertex has exhausted that allowance, additional nonneighbors
are impossible; optional vertex with too many missing selected neighbors
also cannot enter. k-plex allowance fixed k−1. Hard forbidden selected
pairs excluded independently throughout. Use integer arithmetic.

## Controls

Existing exact bounded reference; new feasible greedy seed + reference
branch search (seeded control), same seed plus necessary-core and
missing-neighbor pruning (pruned candidate). Seed scans fixed graph
order once; each accepted prefix actually qualifies. QC seed may be
incomplete heuristic, but exact search must allow infeasible prefixes.
No parameter/case-specific choice after outcomes. Entire deterministic
budget includes seed, reduction, dynamic search. Graph construction and
independent validation separately timed, not exact hardware instructions,
HKB read cost or physical ATP. Every cutoff retained feasible witness
and safe upper, no false certification.

## Validation

Independent exhaustive set oracle across all simple graphs 0..5 with
k=1,2,3 and QC gamma=1/3,1/2,2/3,1; random 6–12 three-state graphs,
several cutoff budgets, explicit unknown-vs-forbidden, invalid graph
parameters, non-hereditary QC witness recovered from invalid prefix,
and verifier mutation. All prior tests remain green.

## Fresh comparison

Five fresh seeds 4101,4103,4107,4111,4113; n=16,32,64,128; budgets
8,000 and40,000; seven graph families:
- sparse positive p=.07;
- dense p=.70;
- near-complete p=.92;
- planted clique n//4, background positive p=.10;
- disjoint cliques of width n//4 (known max for strict k=1, do not assume
  same exact max under all relaxation parameters);
- two-star/bridge adversarial: two stars, center bridge, sparse leaves;
- functional-conflict groups: four groups with three object buckets;
  same-object duplicates compatible, cross-value hard forbidden, cross-slot
  positives p=.35.
Other missing positives explicit forbidden p=.20 independently. Permute
vertex ordering. Compare both k=2,3 and QC gamma=1/2,2/3; all
3 methods on each case. Independent result verifier and deterministic
rerun every case; known special truth or small exhaustive oracle where
appropriate, never use cutoff as proof. Report exact completion,
aggregate feasible witness cardinality and whole work with paired wins/
losses; no post-hoc cherry-picked family promotion. Primary pass for
pruned vs seeded and existing reference requires strict more completed
searches with nondecreasing aggregate witness size, or equal completed
searches with strictly larger aggregate size and no more work.
Separate kplex and QC outcomes, and each parameter. No blanket default
activation without independently qualified current-HKB adapter/GOA proof
boundary. Report negative openly.

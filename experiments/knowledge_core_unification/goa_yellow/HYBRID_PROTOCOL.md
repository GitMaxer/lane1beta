# GOA-YELLOW · exact clique hybrid predeclared protocol

Locked before hybrid source/test/benchmark implementation (2027-01-02 03:58 UTC).
The earlier `operators.py` and benchmark remain frozen and are historical
evidence, not samples for the new selection. This is detached combinatorial
research on an immutable fact-compatibility graph, not native reasoning.

## Goal and constraints

Test whether deterministic, local, inexpensive routing of bound operators
(either cardinality/degree-only or greedy coloring) improves certification
or the feasible incumbent under the *same entire search work budget*.
Every algorithm shares a fixed graph input. Graph construction/validation
and independent receipt verification are separately measured. Count all
charged preprocessing/greedy seeding/pruning/routing/color steps within
search budget. Record wall time as observational only. A complete result
is an exact maximum of this finite graph, not a proof of HKB facts.
Truncated witnesses are feasible lower bounds, never promoted to optimum.

All policies use the same common cheap greedy incumbent, induced degree
scan, safe degree/core pruning, deterministic branch order. New policy
variants differ only in bound choice; original colored/uncolored static
operators are retained as additional strong controls. Adaptive rule
choices are limited to the following fixed set:

- A: n>=8 and density>=0.25
- B: n>=12 and density>=0.45
- C: n>=12 and (density>=0.25 OR needed/(max_induced_degree+1)>=0.5)
- D: n>=16 and needed/(max_induced_degree+1)>=0.7
- E: n>=8 and (density>=0.5 OR needed>=n/2)
- F: choose color when n>=8 and degree bound exceeds needed by >=3
  AND density>=0.30

All thresholds use integer-rational comparisons. Rule evaluation charged a
fixed nonzero cost. Neither policy nor features use truth/oracle, answer
labels, held results, or future actions. Color choice can change during
the recursion; not just one label per graph. No policy modifications after
CAL selection.

## Graph split

Distinct predetermined seeds:
FIT 701,703,707; CAL 801,803,807; HELD 901,903,907,911,913.
Graph instances per seed combine sizes 24,48,96,192 with:
1. Uniform Bernoulli compatibility p=0.08 (sparse),
2. Uniform p=0.30, 3. Uniform p=0.65, 4. Uniform p=0.90,
5. planted equal disjoint groups (six groups; known exact max),
6. complete multipartite of sequential 3-vertex parts (known exact max),
7. near-multipartite (remove crossing edges p=.12, add within p=.03),
8. planted tight clique (size n//5) with background p=.12,
9. chain of overlapping cliques (blocks size 6, stride 4, known max6),
10. heterogeneous two-community graph (p=.55 and .10 within, .04 across).
For each split independently shuffle vertex labels/order using its seed.
For missing compatible pairs assign explicit forbidden status with independent
random p=.20; forbidden vs unknown does not change clique truth.
Budget each graph at 8,000 and 40,000 work units. Total split rows:
FIT=240 graph-budget cases, CAL=240, HELD=400. Static original color,
original uncolored, new always color, new never color; adaptive A–F.
Record all policies' FIT/CAL outputs; on HELD run only chosen adaptive and
the four static controls. No failed-budget exclusions. Timing one run per
case; deterministic re-execution and independent witness validation for
every held case (and all FIT/CAL cases), no timing repeats in scores.

## Validation and selection

Independent exhaustive set oracle for all undirected graphs on 0..5
vertices, each new policy; random small 6..12 graphs with explicit
forbidden pairs and budget cutoffs; known truth for large structured
families above. Independent verifier checks each receipt and all clique
pairs, upper/lower consistency, status/work and exactness of known cases.

Primary score lexicographic: maximize complete count, then maximize sum of
feasible witness cardinalities across every graph-budget case, then
minimize total charged work, then deterministic policy name. Select best
adaptive solely by CAL score, publish FIT rankings for diagnostic use.
Select strongest static solely by CAL score, compare chosen adaptive to
that frozen baseline on HELD and list all other static controls separately.
Held success: no wrong complete results, **strictly** higher certification
count vs frozen strongest static with no worse total witness size; report
tradeoffs if size, cost or per-family regressions exist. Report paired
wins/ties/losses and admitted/truncated denominators, not just averages.
No per-family retuning or post-hoc held policy selection. If not improved,
retain as diagnostic/default-off.

## Safety mathematics

For required extra clique size k, any vertex of a candidate clique must
have induced degree at least k-1 in the candidate subgraph. Iteratively
remove vertices failing this necessary condition, conservatively update
incumbent and require proof of search completion before certifying. For
greedy coloring, each independent color class contributes at most one
vertex to any clique; colors assigned to a candidate prefix provide
a sound upper bound. Policy changes may alter search order/work but
cannot weaken admissible bounds or drop an unproven branch.

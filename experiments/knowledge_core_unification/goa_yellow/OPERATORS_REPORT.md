# GOA-YELLOW · bounded compatibility operators

## Scope and epistemic status

Detached, query-local structural algorithms. No HKB write, native event,
geometry generation, or physiological energy measurement. Vertices are
externally supplied fact IDs, and a positive undirected edge means externally
verified pairwise compatibility; it is **not** constructed from entity
proximity. Explicit hard contradictions are prohibited in every witness;
otherwise a missing edge is unknown, not automatically a contradiction.
Clique feasibility alone does not establish a new relation or HKB truth.
k-plex and quasi-clique outputs always carry the `hypothesis` label and all
missing pair IDs, even when they happen to be complete cliques.

Algorithms:

- Exact maximum clique under completion: greedy incumbent, induced-degree
  ordering, greedy-color upper bound (MCQ/MCS-inspired), and uncolored
  branch-and-bound static control.
- Pivot Bron–Kerbosch with optional deterministic min-degree heap peeling
  (ELS-inspired); optional nonpivoting control. Maximal and maximum are
  different outputs. Output limit and work exhaustion never imply a complete
  enumeration.
- Reference exact maximum k-plex search uses hereditary prefix feasibility.
  Maximum minimum-degree quasi-clique uses rational degree thresholds and a
  safe possible-neighbor bound but **does not** prune an invalid prefix
  merely because it is currently invalid (QC is nonhereditary).
- No external implementation code copied. These are bounded Python reference
  operators, not reproductions of the optimized published implementations.

Sources: [ELS](https://arxiv.org/abs/1006.5440),
[MCS](https://globals.ieice.org/en_transactions/information/10.1587/transinf.E96.D.1286/_p),
[MaxCliqueDyn](https://insilab.org/maxclique/),
[Exact maximum k-plex](https://www.ijcai.org/proceedings/2018/201),
[FastQC](https://arxiv.org/abs/2305.14047).

## Independent qualification

`python -m unittest -v test_operators`: **8/8 groups passed**. Includes all
1,100 simple undirected graphs on 0–5 vertices and 12 operator combinations
per graph (13,200 independent set-oracle checks), 30 random three-state
compatibility/conflict graphs (6, 8, 10 vertices) under seven budgets for
maximum/relaxed and six budgets for maximal enumeration, deterministic
re-execution, output cutoff, malformed graph/budget checks, QC nonhereditary
negative, and receipt tampering. All local verifiers checked against the
oracle; verifier semantics are deliberately limited to witness validity
and receipt consistency, not independent exhaustive completeness. A
returned maximum receipt is only a local combinatorial result on the
given immutable graph, never a proof of HKB facts or complete HKB coverage.

## Equal charged-work comparison

`python benchmark_operators.py` reproduces 49 graph instances × 2 budgets
× 7 operators = **686 measured rows**, three timing repeats per row
(2,058 timed operator calls). All independently verified structural
outputs. Total completion 222/686, budget exhaustion 440/686, output
cap 24/686. Graph sizes 32–512 (multipartite stress 12–96), three seeds
for each sparse/dense/planted size, known truth for disjoint planted cliques
and complete multipartite fixtures. At 100,000 search units:

| Family | Color max complete | Uncolored max complete | Color median work | Uncolored median work |
|---|---:|---:|---:|---:|
| Sparse | 12/15 | 12/15 | 9,594 | 13,524 |
| Dense | 5/15 | 2/15 | 99,993 | 99,996 |
| Planted disjoint | 12/15 | 15/15 | 9,472 | 3,923 |
| Multipartite | 4/4 | 1/4 | 1,217 | 99,998.5 |

Dense and multipartite benefit from coloring for certification, but planted
disjoint graphs favor cheap uncolored bounds. Greedy-coloring is **not**
universally optimal. At 100,000 units, plain pivot BK and degeneracy+pivot
have equal complete counts in all families (9/15 sparse, 2/15 dense,
9/15 planted, 1/4 multipartite), but degeneracy preprocessing consumes
search work and can yield fewer witnesses on cutoff. Pivoting beats
nonpivoting within degeneracy on dense/planted completion. The QC and
k-plex reference solvers are frequently incomplete at equal budgets;
they should be selected as bounded hypothesis generators, not expensive
default operators. At 100k, QC complete only 8/49; sparse median feasible
size is 1, an honest negative for this exhaustive ordering. Future work
should test valid cheap relaxed incumbents and reduction rules, not relax
epistemic constraints.

The work meter explicitly charges scalar/branch units and word-width
bitset work. It is not wall time, hardware instructions, HKB lookups, or
biological ATP. Setup and output validation are separately timed; mean
or median search-only latency must not be used as end-to-end speedup.
At 512 vertices, median edge-ingest **including validation** was 17.693 ms,
independent repeat validation 9.063 ms in this run; graph generation and
witness verifier timings also recorded in `OPERATORS_BENCHMARK.json`.
Wall timings are observational (parallel work may share CPU), not
portable hard deadlines. Extraction must separately bound upstream graph
generation and proof/provenance validation. Cap 512 vertices and 4,096
maximal outputs are explicit; benchmark output cap 512.

## Integration guidance

Use `CompatibilityGraph.from_edges(ids, compatible_edges, forbidden_edges)`
only once the HKB adapter has established current source, generation,
scope and compatibility evidence. This module does not independently
authenticate HKB receipts. The independent `verify_search_result`
and `verify_enumeration_result` take expected parameters and budget;
never interpret a true verification result as global completeness or
a proof of the underlying knowledge. Prefer inexpensive direct HKB reads
on simple requests; route structural operators on demonstrated,
quality-relevant need. Do not copy entire HKB or use this as a second
knowledge store.

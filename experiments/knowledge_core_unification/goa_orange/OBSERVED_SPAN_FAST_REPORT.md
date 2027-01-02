# CSA20 — exact witness planner complement-space private upper pruning

## Mechanism and correctness boundary

For observed coordinate set O, let Z be unobserved coordinates.
A downstream combination Wc belongs to span([R;B_O]) iff W_Z c
belongs to the column span of R_Zᵀ. This removes the need to build
a full d×d projector for every candidate subset.

Use an even stronger conservative private nonzero test. Augmented
\(T=[R_Z^T,W_Z]=H+[0,L_Z]\), where rank(H)≤rank(R) and L_Z is the
unobserved leakage residual. Weyl/Eckart–Young imply
\(\sigma_{r+p}(T)\le\sigma_p(L_Z)\le\sigma_p(L)\) with r an
upper bound on known rowspace rank. Thus well-separated augmented
nonzero singular values give a **lower** bound on leakage rank,
hence **upper** bound on exact retained downstream rank. It cannot
certify any new nonzero retained direction.

Coordinate permutation/row elimination sends stacked [R; B_O] to
[0,R_Z; I_O,0] with bounded elimination/inverse norms. Wide guards
around restricted singular ranks, ill conditioning, and conservative
arithmetic margin disable pruning on numerical ambiguity. This is
conservative numerical verification, not a directed-rounding interval
proof. A private upper only prunes if even its optimistic rank cannot
improve/tie *any* exact rank/cost frontier. Every promising/equal
rank-cost candidate runs the original full-space SVD, canonical
coefficient construction, and exact original sensitivity ordering.
If any tested private upper is contradicted, redo original strict
frontier. No approximate rank or change to qualified projection.
No production default changed.

## Exact parity and robustness

200/200 full strict-vs-fast frontier comparisons (192 actual WISDM
source plan panels,6 wide synthetic,2 near-boundary synthetic).
All budgets, lexicographic/conditioned choices, rank, costs, coordinate
indices, exact coefficients, singular values, tolerances, residual and
sensitivity scores bitwise identical. **33,792 exhaustive subset
upper audits**, zero underestimates,384 conservative overestimates,
128 guarded. Near-boundary rank/refusal tests exact. Actual held
intermediate audit after both plans committed:137,292 qualification
rows across distinct budget plans, exact validity masks/numeric
coordinates/consistency,1,418 conflicts still refuse. These counts
repeat source rows across budgets, not independent samples.

|workload|strict subset solves→exact solves|median speedup|aggregate speedup|
|---|---:|---:|---:|
|WISDM axis96|387,114→74,108|1.66×|1.11×|
|WISDM paired block96|5,988→1,242|1.31×|1.20×|
|wide controlled synthetic6|10,712→302|2.78×|2.50×|
|near-boundary synthetic2|74→74|.67×|.66×|

Actual WISDM axis wins72/96, pair72/96; modest aggregate due costly
exact tie conditioning and private probe overhead. Median times
axis578→376ms, pair9.49→8.10ms. Guarded ambiguous workload slower,
as expected; no loss in qualification correctness.
Synthetic wide two independent seeds each:
- 32D/12 blocks:4,083→91 exact subset solves,1.87–2.12×.
- 64D/10 blocks:1,017→50,2.61–2.95×.
- 128D/8 blocks:256→10,4.23–4.46×.
Logical private probe maximum workspace vs original strict candidate
32D8,192/59,648B,64D31,744/241,680B,128D88,576/1,004,544B.
Total peak still includes strict validation of selected/tied
candidates; not a claim about BLAS/process RSS or global memory
reduction. Larger benefits in exhaustive wide private planning,
not small stable queries.

### Actual source-current HKB qualification cost

8 controlled typed facet fixtures, test-only numeric substitution
(no production change): exact plans/status/coordinates/pins/frames/
source read counts,40 HKB reads total. Median strict16.55ms vs
fast19.07ms, aggregate .74×: **slower** for small HKB facet
qualification. Do not enable by default there. Actual explicit full
read may still be cheaper than selective facets (CSA19). No source
read skipped; current source evidence unchanged.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.benchmark_observed_span_fast  --shards /path/goa-chain-shards
```

Shard preparation source in CSA18. Each FIT geometry and both exact
plans are fixed before actual held intermediate/target audit.
Detailed paired timing, explicit rank upper audits, source-plan
commitments and actual HKB current qualification in compressed
artifact. Five tests include all-subset private bound audit,
exact cost/conditioning parity, guarded near-boundary case,
actual typed current HKB substitution and conflict parity.
Conditional adoption candidate only for large exhaustive numeric
planning; prefer existing strict small-facet/current path.

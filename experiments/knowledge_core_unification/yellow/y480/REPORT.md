# Y480 — Source-lineage-preserving convex constraint reduction

Detached optimizer preprocessing only. Every authoritative actual FIT observation remains in lineage, source pin, session, position, target, read hash, and original row hash. No memory, decoder, HKB, source registry or native runtime write. Pruning means removing a redundant mathematical inequality, not deleting an observation or source. Upstream Y468 qualification remains required: no absent current observation, no wrong-prefix EOS, no held labels.

## Exact and bounded proof

For each target t, permitted rows have constraints `x_i·(W_t+D_t−W_j−D_j) ≥ m` for every j≠t. If actual row `x=Σα_i x_i` where all support rows have same target, `α_i≥0`, `Σα_i=1`, the same full-vocabulary margin follows exactly. Verify coefficients and residual as rational numbers using exact rational conversion of FP32/64 coordinates; LP merely proposes a support, never proves it. Supports must be final retained rows (pin support, no certificate chains/cycles). Negative coefficients, target mismatch, rank-only dependency, missing lineage, stale row bytes, and tampered coefficients refuse. Duplicate mode additionally canonicalizes signed zero only for numerical equivalence key; original byte hashes remain unchanged. Exact geometry-only duplicate proof is universal in W and does not hash the entire projector again; cap binds issuance and upstream current measured budget. Actual final full-vocabulary materialization remains mandatory.

For bounded approximation `x=Σα_i x_i+r`, loss ≤ `||r|| [max_j||W_t−W_j||+√2 b]` with honest current Frobenius update cap `b`. Derivation: `||D_t−D_j||≤√2||D||_F`; exact rational per-coordinate extrema over **all** vocabulary columns bound every base projector pair norm. Exact rational squared residual and directed-rounding upper square root/product/sum certify an upper margin loss. Tightening guard by max omission loss suffices in real arithmetic; rounded represented candidate still independently audited against EVERY original full-vocab inequality and refused if any fail. Approximate plan pins exact W bytes/shape/dtype, cap, target, all lineage/raw row hashes. Conservative coordinate envelope may overestimate; never converts rank alone into deletion. Numerical LP/SLSQP proposals have no authority without exact rational witness and bound.

Exact nonduplicate support may be missed due LP tolerance or pinned support choices; this conservative algorithm is not a minimal convex hull proof. Full hull/approx search has noticeable preparation cost. For repeated exact same-target rows, fast hash/canonical equivalence and exact equality check is preferred. Never promote approximate geometry based on these actual data: at predeclared loss budget 1e−6 it adds zero reduction.

## Evidence

8/8 tests, including rational non-dyadic exact convex support, same-target/lineage distinction, false rank pruning, approximate honest cap and full-vocabulary far competing column, malformed source/qualification/coefficients/cap and stale approximate W, signed zero raw pins, and FP32 materialized synthetic approximate full original margin. Exact W-independent proof tested with changed W; approximate stale W refused.

Actual archived FIT-only panels from completed Y472/Y474/Y477 seeds27593,27683,27641,27643,27647,27901, six independent organisms. Every initial panel had no safe reductions. Earned/replayed actual rows:

| Owner | Original rows | Retained inequalities | Removed exact duplicates | Fast end-to-end speedup (median3) |
|---|---:|---:|---:|---:|
| 27593 | 28 | 20 | 8 | 1.13x |
| 27683 | 29 | 20 | 9 | 1.19x |
| 27641 | 44 | 24 | 20 | 1.42x |
| 27643 | 32 | 24 | 8 | 1.12x |
| 27647 | 32 | 24 | 8 | 1.11x |
| 27901 | 29 | 20 | 9 | 1.11x |

194→132 unique required constraints, 62 exact duplicate removals (−31.96%). Exact/bounded modes both retain same subset; no genuine near-row approximate removal or nonduplicate convex removal in actual archives. Full original 50,257-column Torch audit all tested candidate margins ≥.0200009942, same represented candidate SHA and norm as unreduced across 24 exact/bounded panels, additionally fast mode actual six norm bitwise identical. The older exploratory pinned duplicate pass also matched all 12 original candidates; excluded from final benchmark to avoid counting repeated same panels as independent. Fast geometry issuance+verification median .5–.8ms, includes lineage/hash checks. Full hull and bounded LP preparation slower than unreduced solve at these small panel sizes; no practical promotion beyond exact duplicate mode on current evidence. Full score audit cost remains mandatory and not included in isolated optimizer speed ratios; identical audit work required in all arms. No native physical ticks or new held tests claimed.

## Explicit longer-history replay stress

Repetition ×4 of actual earned constraint arrays, unique tagged artificial repeat lineage for stress only (NOT new real physical observations). Full original audits pass and reduced optimum ratios close; raw baseline numeric solver order differs by at most 2.1634e−7 norm despite identical mathematical feasible set.

| Owner | Repeated rows→retained | Median end-to-end optimizer speedup |
|---|---:|---:|
| 27593 | 112→20 | 2.48x |
| 27641 | 176→24 | 3.59x |
| 27901 | 116→20 | 2.54x |

Fast exact geometry path can be useful under repeated acquisition/replay, but initial unique panels do not benefit. Native efficacy remains prior stages, no direct production default. All original lineage retained even when equations collapse. Candidate must be materialized and independently full-vocab audited after solving retained set. Artifacts `actual.json` exact/bounded proof panels and `fast.json` exact fast/scale timings; deterministic code and tests included. Large original matrix files remain local; no repository write.

Compact `actual.json` / `fast.json` exclude full repeated per-row proof objects; exact canonical proof SHA retained per result and original complete detailed workspace JSONs pinned by `raw_manifest.json`. Reproduce with explicit raw archive paths.

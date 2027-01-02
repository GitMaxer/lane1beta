# CSA33 — common-source cross-target constraint decisions

Research component only. Explicit caller-supplied predicates on multiple fitted numerical chart outputs; no target truth inference, HKB state change, graph search or native decoder/runtime activation.

## Decision contract

Given exact common source cell X (product of observed two-dimensional triangle/box facets), affine candidate charts y_j=A_j x+b_j, explicit conjunction C[y_1,...,y_k] <= t, test:

* `all_satisfy`: outward support upper bound of every individual residual C_i y-t_i is nonpositive.
* `none_satisfy`: a nonnegative vector w, sum 1, has strictly positive outward lower support of w^T(Cy-t). Any feasible point would contradict this certificate.
* `unresolved`: otherwise. No claimed existence or completion.

Pullback combines linear constraints into the **same** source cell before support calculation, preserving cross-target correlations. Compare against both strong independent chart-product support (each chart retains the same entire source-local affine geometry, but distinct independent copies), and independent coordinate interval product. Both receive the same source bit allocation and certificate bank; neither assumes false identity. Finite bank: every individual inequality; all pairwise weights k/8, 1-k/8, k=1,...,7; one multi-term combination for >2 inequalities. It is intentionally incomplete. Conservative combination rounding pad and exact rational support audit independently check selected certificates. Strict zero boundary remains unresolved if not representably certified.

Optional minimax LP over facet convex combination weights proposes optimal nonnegative dual constraints, quantized to dyadic 2^20 simplex weights; separately computed **exact rational** support must be positive. Floating solver objective/status alone never certifies NONE, and solver success with feasible point does not certify target truth. LP independent-product control uses identical chart geometry with separate facet variables. Batch certificate-bank version reuses exact source axes and shared transport for multiple conjunctions, no persistent source authority.

## Real dataset protocol

MHEALTH UCI 10.24432/C5TW22 archive SHA `16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0`; PAMAP2 UCI 10.24432/C5NW2H SHA `6c2282b5b52775cd0588d450d10a315260c94fa3228b9fe453f48c47fda106f4`. See MULTICHART_ACQUISITION_REPORT and CYCLE_SYNC_REPORT for extraction and author attribution. Actual synchronized accelerometer views and explicit actor/window inventory, not independent evidence. Six new seeds per dataset, three choices of common source, two target charts. FIT/CAL/HELD actors disjoint (5/2/3 MHEALTH,4/2/2 PAMAP2), all FIT excludes four/three activities. Same FIT-only simplex encoding and strong fitted ridge map for all arms; independent CAL target audit reported, never used to choose the constraint, geometry, precision or certificate. FIT-only predeclared six tasks: four simultaneous high source-target1/low source-target2 axis conditions at each chart's FIT median plus .10 gap; two mixed cross-target difference/sum conjunctions at FIT 40th percentile. All HELD mapped predictions, conjunction status/certificates committed before physically opening CAL/HELD target files. Exact full mapped coordinate is the decision oracle; actual target conjunction evaluated separately.

## Results: exact numerical decisions vs actual target disagreement

36 source cases, 3,744 real held source-window instances, six tasks, six depth/codec arms and three geometry controls = **404,352 decisions**, 7,776 summary rows. **Zero false strict decisions against exact full mapped coordinates.** Increasing coverage does not reduce learned-map error: on omitted activities full-map and actual-target conjunctions disagree in 905/5,184 MHEALTH and 418/2,592 PAMAP2 task instances.

Omitted-activity strict decisions (ALL or NONE), triangle cells, equal input bit budgets:

| Dataset | bits | common source | independent chart/interval | extra strict | false actual (common vs independent) |
|---|---:|---:|---:|---:|---:|
| MHEALTH | 16 | 1042/5184 | 797/5184 | 245 | 12 vs 5 |
| MHEALTH | 32 | 3389/5184 | 2934/5184 | 455 | 203 vs 150 |
| MHEALTH | 48 | 4599/5184 | 4412/5184 | 187 | 632 vs 542 |
| PAMAP2 | 16 | 1121/2592 | 834/2592 | 287 | 61 vs 24 |
| PAMAP2 | 32 | 1918/2592 | 1694/2592 | 224 | 181 vs 147 |
| PAMAP2 | 48 | 2384/2592 | 2249/2592 | 135 | 332 vs 284 |

32-bit strongest independent chart support provides identical decisions to interval product on these one-axis-per-chart tasks by construction; code evaluates full per-chart support (not hidden independent-coordinate approximation). At 32 bits joint boxes serve 3210/5184 MHEALTH and 1788/2592 PAMAP2, joint triangles are stronger at same bits. At 32 bits active joint triangle NONE certificates using multiple inequalities: 716 MHEALTH/370 PAMAP2 omitted instances. Additional strict decisions partially amplify actual learned-map errors rather than certify facts; no actual target advantage claimed. A full mapped coordinate is 64-byte raw source vs 2/4/6-byte logical source code. All FIT target observations, model and source encoding charged in artifact; no source read reduction measured in real dataset component benchmarks.

LP independent rational audit: fixed four equally spaced held source rows per case, all six tasks, three depths, two codecs, both common/independent geometries; **10,368** LP calls and exact positive certificates for 3,263/5,184 joint vs 2,950/5,184 independent. Fast certificate bank found 3,238 joint and all 2,950 independent NONE cases, no certificate missed by LP. LP adds only 25/5,184 joint NONE at ~7.03ms vs 3.81ms bank (inclusive chart support on concurrent CPU); no general default LP, optional refinement when the explicit problem merits extra latency. No HELD target opened for LP audit.

Batch optimization: fixed eight evenly spaced source rows per case, six conjunctions, six precision/codec arms; **31,104/31,104** exact status and certificate matches, max outward numerical margin difference 1.11e-16. Aggregate independent repeated task calculation 21.11s -> one batched support 10.19s (2.07x); median panel 2.08x. This is measured component CPU path, not HKB or whole-organism acceleration. No target audit access for batch comparison.

## Strict actual current HKB

Reuses CSA31 G74 receipt and existing current SyncProof; one current source-cell verification, one exact current support reread/refit. Batch directions include all original inequalities, dyadic combination directions, and coordinate axes. Bind exact thresholds, constraints, combination weights, all decisions and original transport decision into separate output SHA. Existing current cell and map receipt are rechecked every execution, old digest alone has no authority. Cold exact owner restores same decision; unrelated held target revision preserves; same-value FIT support revision or query-source revision invalidates; forged bound/digest or changed threshold refuses. Wrong identity refuses prior to numerical calculation. No duplicated authority, no native changes.

8 controlled actual HKB owners ×8 held queries ×3 equal-bit depths ×2 codecs ×3 geometry controls = 1,152 outcomes. Zero false against full mapped oracle. Joint triangle strict coverage 1/64 at depth3 (24 bits), 50/64 at depth6 (48 bits), 64/64 at depth12 (96 bits), vs joint strong simplex-intersected box 0/64,16/64,59/64. Shared-source conjunction adds exactly one certified NONE vs independent at triangle depth3 and box depth6; most gain here is triangular geometry. Full learned-map and actual held target conjunction differ 9/64; high-precision triangle certifies all mapped decisions but still incurs 9/64 actual errors. This is a deliberately controlled shifted target fixture, not semantic truth evidence.

All actual HKB methods perform 1 query +108 support reads same as full strong baseline (~177,317 mean total receipt bytes). Mean current cell conjunction ~280ms vs full-coordinate current mapped ~259ms (concurrent wall clock); no read or latency advantage. Source writer's G74 receipt construction additional one read (charged separately, not part of receiver comparison). G74 near-simplex padding and exact role/identity/time validation remain in sole source verifier. Caller serializes owner modifications over operation as existing contract.

## Reproduction

```
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_cross_target_constraints --mhealth /path/mhealth.zip --pamap-descriptors /path/goa-sync-descriptors.json --shards /path/csa33 > csa33.json
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_constraint_lp_audit --shards /path/csa33 > csa33lp.json
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_constraint_batch --shards /path/csa33 > csa33batch.json
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_current_cross_target_constraints > csa33h.json
```

Full compressed summaries, exact source manifests, prediction commitments and audit certificates included. 185/185 atlas contract tests pass locally.

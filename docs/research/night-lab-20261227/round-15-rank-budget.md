# Round 15 — frozen native trace rank, coordinate budgets and matrix-free certificates

**Status:** independent offline diagnostic, not a production or trainer change. Baseline `4fb26f7c28603a8dcab3b4e4120e4d213ecb66be`. No GPU/G3 checkpoint, knowledge transfer, slot installation, learning or inference modification.

## Falsifiable question

Can a sparse selection of native decoder coordinates retain the expressivity of the observed full read matrix, and can a low-cost certificate reveal the missing directions? Distinguish observed row rank, conditioning and a constructed response feasibility certificate from held-out reconstruction and meaningful language generation. Rank of a frozen read matrix is not rank of the organism's true nonlinear intervention Jacobian.

### Exact native control

Used the existing disposable native Flat 3×128 fixture from Round 05: deterministic spiking, 64-D physical input, shared afferent, cap=2, FF=.05, dwell=6. For each of six independently predeclared trajectories (3 logical windows, bounded positive pseudorandom input, cyclic explicit route pairs 0/1,1/2,0/2), called the real `life.present` and SLL `predict` with plasticity disabled. Validated destination support, physical Mesh delivery accounting, native exact decoder scores and frozen map SHA. Each trajectory begins/ends at same exact anchor SHA via genuine runtime restore. First trajectory repeated on the same owner after all six; all input, feature, read, score, tick, final and restored state receipts exactly match. No checkpoint reloading or new owner between queries.

Two independent tiny fixture seeds (not cross-seed knowledge transfer): 18/18 eventful positions each, 108 physical ticks each plus 18 repeated ticks, 7/7 exact restore receipts per seed. Raw matrices:

| Seed | anchor SHA | raw native trace SHA |
|---|---|---|
| 19 | `6968da3429136dbcd46c1dffbd6f598bef029fc0dcaaf7ca97bea08d929893d2` | `63e13c146046324c50cd93ea367c4be61011df601f50d3f3e271181b84a7e93f` |
| 23 | `ed2f6289ee3624dc3e7ad6945a3d86c3b17bc52f4abcee04ebebe7389813cd01` | `e0d0ade00e36434a4149238393abcd1aad7cb952c00737b0159440b7b55ae391` |

### Geometry

Let X be the uncentered 18×516 stack of genuine normalized native decoder reads. Full thin SVD used as reference, fixed threshold max(1e−10, 1e−6*s_max). Four coordinate schedules with budgets 4/8/16/32/64: prefix; global uniform quantiles; round-robin quantiles of actual five feature slices (64/64/256/128/4); deterministic residual-column pivoting using **first 12 rows only**. When training pivot rank is exhausted, fill remaining coordinates in fixed index order, not noise pivots. Last six rows are withheld trajectories for reconstruction; not unseen language families.

| Seed | full rank | condition | streamed Gram rank | max singular spectrum error |
|---|---:|---:|---:|---:|
| 19 | 18 | 14.009 | 18 | 1.78e−15 |
| 23 | 18 | 12.963 | 18 | 1.78e−15 |

Seed19 first four whole blocks individually have rank18, each ~24.97% energy, final four-coordinate block rank4/~0.130% energy. This is a useful tiny negative result: no intrinsic rank shortage can be inferred for this fixture from the old common-afferent argument. Equally, a tiny observed rank of 18 is row-count limited, and does not establish representational capacity on G3.

| budget | method | seed19 rank | seed19 held relative error | seed23 rank | seed23 held relative error |
|---:|---|---:|---:|---:|---:|
| 16 | prefix | 16 | 1.230 | 16 | .795 |
| 16 | uniform | 16 | 1.115 | 16 | 1.043 |
| 16 | balanced | 16 | 1.768 | 16 | 1.240 |
| 16 | train pivot | 16 | .660 | 16 | .609 |
| 32 | prefix | 18 | .660 | 18 | .579 |
| 32 | uniform | 18 | .826 | 18 | .718 |
| 32 | balanced | 18 | .717 | 18 | .703 |
| 32 | train pivot | 18 | .534 | 18 | .534 |

Held error = ||X_held[:,S] pinv(X_train[:,S]) X_train − X_held||_F / ||X_held||_F; basis learned only from training. All methods reach observed rank18 at 32 coordinates but none reconstructs held trajectories well. Training-selected pivots helped this tiny fixture but do not establish an optimum or generalization. Increasing coordinates need not improve reconstruction monotonically.

### Constructive failure certificate

Write X_s = X[:,S]. Compute an explicit unit vector w in the discarded left singular space of X_s, maximizing ||w^T X|| among that space. At budget16 for seed19:

| method | ||w^T X_s|| | ||w^T X|| | full min-norm step for target b=w |
|---|---:|---:|---:|
| prefix | 1e−16 | .971 | 1.211 |
| uniform | 1e−16 | .965 | 1.237 |
| balanced | 1e−16 | .930 | 1.242 |
| train pivot | 1e−16 | .852 | 1.412 |

b=w is an **artificial response displacement**, not a language target or a weight update in any organism. Full row rank allows a minimum-Euclidean-norm step d=X^T(XX^T)^−1 b. Exact dense Gram solve and SVD reference agree to near machine precision. Sampled least-squares residual is 1.0; even at a step-norm cap twice the full solution, the independent lower bound ||b−X_s d_s|| ≥ 1−||w^T X_s|| ||d_s|| is >.999999. Seed23 replicates all four missing-direction witnesses (full L2 .859–1.007, sampled near 1e−16). Thus an optimizer restricted to sampled coordinates may provably fail an otherwise reachable *frozen linear* displacement; improving optimization cannot manufacture missing directions. Actual normalized slot materialization, pair constraints, per-column geometry, and native dynamics are additional constraints, not released by this certificate.

### Matrix-free cost

Stream 32 feature columns at a time: G=sum_b X_b X_b^T, or apply Gv=sum_b X_b(X_b^T v) without storing G. Compare against direct FP64 reference. Both agree within ordinary floating arithmetic; Gram is not a robust replacement for SVD near weak singular directions because its eigenvalues square condition number. The direct SVD threshold remains authority; CG certificate only attempted for full row rank and minimum Gram eigenvalue >100 eps*largest. CG is bounded to 4n steps and checks **true** independently recomputed residual before claiming convergence. Across 24 actual native matrix/witness solves (12 per seed), 24/24 verified in 20–21 iterations, worst true residual 6.40e−13, worst materialized step agreement 3.93e−13 vs dense Gram.

Working-array byte accounting for this fixture (input/receipt/process overhead excluded): coordinate covariance d² FP64 = 2,130,048; FP64 read n*d = 74,304; streamed Gram plus product plus block = 9,792; Gram action block+vectors = 5,296. CG adds O(n) work vectors, does not allocate n² Gram. Full direct SVD/reference and pivot selection *do* materialize small matrix for diagnostic; no total memory or GPU speed claim. In the retained single runs, native capture/validation/rollback took 10.07 s and 13.36 s; all numerical analysis took .073 s and .163 s. Shared CPU host contention makes ratios unstable and these are operation accounting only, not a speedup benchmark. For huge independent samples n² Gram storage itself becomes prohibitive; use action with bounded iterations and residual, or a separately validated incremental basis. Do not silently drop singular directions or equate sample rank with true feasibility.

## Recommendation

Before dedicating expensive native queries to a sparse intervention or compressed trace trainer: measure full trace coverage on the exact frozen owner, report fixed-threshold rank and spectrum, check selected subspace with explicit residual lower-bound witness, validate real held-out native trajectories and then actual owner response. Use a matrix-free full-Gram action to avoid D×D covariance in well-conditioned bounded subproblems; monitor convergence and fall back to exact/reference method if certification fails. This is an analysis instrument for the official trainer developer, not replacement of that trainer.

E=5 (actual native trace, independent fixture replication, exact restore and measured certificate), I=3 (clear false-positive rank/coverage risk), C=2 (offline diagnostic integration), R=0 (no production edits); 2E+2I−C−2R=14.

## Reproduction

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD:$PWD/tests
/tmp/nightlab-cpu/bin/python tools/probes/nightlab_round15_rank_budget.py --seed 19
/tmp/nightlab-cpu/bin/python tools/probes/nightlab_round15_rank_budget.py --seed 23
/tmp/nightlab-cpu/bin/python -m pytest -q tests/test_nightlab_15_rank_budget.py
```

JSON evidence contains all native receipt digests, coordinate indices, sampled singular rank, condition, omitted row-space norm and explicit witness coefficients, minimum-norm and matrix-free residual certificates.

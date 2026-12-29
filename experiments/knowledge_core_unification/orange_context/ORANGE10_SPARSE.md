# Orange-10S — exact grouped-rival guard for efficient full-vocabulary credit

Research arithmetic reference, not default native activation. Based on Orange-05/09 and peer Blue03S current physical source protection. The existing rank-one candidate update is `ΔW = u h^T`; for current old witness i with label y and current logits s, the exact margin change against every competitor j is `r_i (h_y - h_j)`, where `r_i = x_i^T u`. Protect current positive margins to `min(g_i, floor)` using the original adverse-slope admission. No pruning by probability, fixed top-k rival cutoff, or approximation; existing full vocab scores and actual rounded post-write check remain required.

Only columns with nonzero **h_j** are affected. Every such competitor is evaluated individually. For all unchanged competitors (`h_j=0`) the slope is exactly the same `r_i h_y`, so their tightest constraint is attained by the highest current score among the unchanged competitors, excluding the label itself. Compute original positive margin from the full-vocabulary max, then reduce exact constraints on the changed columns plus one unchanged-group maximum per witness. No missing rival can be more restrictive than this exact maximizer. In all-column, no-column, tie, already-wrong, touched-target, and nonfinite cases preserve the original behavior. The result is the same scalar admission, protected floor, and positive mask as the prior dense reference.

The dense reference materializes N × V slopes and adverse masks; the reduced calculation uses N × (K+1) explicitly distinct slopes, where K is actual changed columns, in addition to the full input score matrix and exact maxima. This is a count of slope entries, not a measured whole-process memory reduction.

48 randomized exact comparisons including full 50,257 vocabulary, all-zero/all-touched h, plus tie and invalid/empty controls, preserve exact scalar admission/floors/positive mask. Four new test methods and five prior local credit tests PASS (`SPARSE_GUARD_TESTS.txt`).

## CPU arithmetic microbenchmark (synthetic full score matrix, one thread)

Torch 2.6.0+cpu, 15 alternated repetitions after warmup, deterministic seed 9411. All decisions verified equal on each invocation. The host was also constructing an isolated Lane 1 owner at the time; alternate order reduces drift, but this is not dedicated hardware metrology, full guard+native SLL latency, or energy measured on a full organism. Raw receipt `SPARSE_GUARD_BENCH.json`.

| Current witnesses | Changed columns | Dense check, ms | Exact grouped check, ms | Speed ratio |
|---:|---:|---:|---:|---:|
| 8 | 9 | 28.846 | 6.381 | 4.52× |
| 8 | 33 | 27.284 | 6.452 | 4.23× |
| 8 | 129 | 25.148 | 5.891 | 4.27× |
| 32 | 9 | 107.346 | 18.263 | 5.88× |
| 32 | 33 | 124.026 | 24.551 | 5.05× |
| 32 | 129 | 113.207 | 22.108 | 5.12× |
| 64 | 9 | 189.435 | 31.929 | 5.93× |
| 64 | 33 | 236.708 | 37.975 | 6.23× |
| 64 | 129 | 212.707 | 33.812 | 6.29× |

This optimization is opt-in. The subsequent native current-witness B fork may use the grouped guard on actual captured training-source features; report that separately with actual source/physical and behavioral receipts. Frozen-feature margin preservation alone is not evidence that the organism retained an acquired answer.

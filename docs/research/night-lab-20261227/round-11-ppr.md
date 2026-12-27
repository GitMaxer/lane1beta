# Round 11 — exact query-local Personalized PageRank transition reuse

Base faa4ace382e2586f7304dc8d6f8a7d608ce16875. CPU PyTorch 2.6.0 one thread. **Rank E5 I3 C1 R1 = 13**. Verified operation-level optimization, not a bug fix, algorithm change, full organism acceleration, or language generation claim.

Pool A integer histogram and Pool B deterministic native-column tie order were already present in the exact baseline TDR. No duplicate optimization introduced there.

## Native candidate

The existing DHT episode/concept PPR traversals cache sorted neighbors and total weight once per visited source, but still recompute weight/max(epsilon,total) per visited edge per iteration, and alpha*source mass repeatedly per source edge. Cache the exact scalar transition ratios once per reached source for this query only, and hoist the source mass product once each iteration. Multiplication order remains (alpha * source mass) * (edge weight / denominator). No quantization, sparse truncation, changed summation order, altered seeds, graph/schema, PRNG, persistently cached derived state or mutation of memory. Sorted source/neighbor order, first arrival parent and top tie ordering are unchanged. Existing overflow-safe normalization and epsilon fallback remain authoritative, including address diagnostic callers. Default iterations unchanged.

## Measurements

Actual SBCVSAShardedHippocampus.store_composite_episode and link_episodes, not direct synthetic dictionary injection. Both exact baseline method and candidate run against the same graph owner; seven alternating default 15-iteration CPU-time observations per method, one call per observation. Episode and concept graphs both active (126 directed concept edges). Exact full native report and owner SHA verified.

| Episodes | Directed episode edges | Baseline median process CPU ms | Candidate ms | Speedup |
|---:|---:|---:|---:|---:|
| 128 | 2,921 | 34.731 | 20.228 | 1.72x |
| 512 | 17,519 | 451.336 | 332.527 | 1.36x |
| 1024 | 38,799 | 456.812 | 205.710 | 2.22x |

Wall median for the same cases: 83.920→57.060ms, 628.990→478.586ms, 456.864→293.756ms. Host was heavily shared; absolute values noisy and not extrapolated. Separate episode-only wall sweep with nine alternating repetitions confirmed 15-iteration 8/128/512 speedups 1.42x/1.42x/1.20x; the largest completed default case had 16,322 directed edges. The tiny one-iteration case at n=8 was slower by 4.64 microseconds (0.0200→0.0246ms); no claim of speedup at all workloads. The long wall sweep was stopped after completed n512/default15 to avoid CPU contention; no partial times used. Evidence contains every measured repetition. No GPU or G3 measurements.

## Exactness

- 140 targeted PPR/DHT/dual hippocampal regression tests passed, zero failures, including 10 new native/math tests (38.21s contended CPU). New tests compare original scalar algebra at bit level, actual graph ordered recurrence ranks/episode paths over 1/3/15/30 iterations, ties, finite overflow, edge mutation and eviction, concept path transition and owner SHA. This is optimization parity, not a baseline scientific failure.
- 108/108 exact baseline/candidate A/B checks in actual graphs n7/32/128 with concept relations, seed duplicates, damping .05/.85/.95, iterations1/15, k1/all, graph mutation by huge finite edges (overflow) and eviction. AST instrumentation adds only return fields to exact original/candidate method source: full native float64 mass values encoded directly as raw IEEE bytes (no rounding), raw ranked probabilities, episode/concept parent maps and their insertion order. Every instrumented report exactly equal; full graph runtime SHA unchanged across each group (12 calls on each of both implementations); no tolerance or projection.
- 11/11 complete timed configurations (8 wall +3 CPU) exact public report and same graph-state SHA. No persistent cache introduced; query-local normalized neighbors valid for the duration of a read-only recall.
- Evidence/repro scripts: round-11-ppr-evidence.json, round-11-ppr-benchmark.py, round-11-ppr-raw-parity.py. Run scripts from candidate repo root with exact base ziwago/memory/hippocampus.py path as argv[1]. Reproduce targeted unit tests with OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_11_ppr_exact.py. Raw evidence digest covers all 108 paired unrounded receipt hashes.

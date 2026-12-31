# Exact owner-digest cache (detached residual M)

The first version recomputed the entire owner witness pin and scanned all
active events on every read. This optional implementation update retains
an index of active/revoked event pins per owner and caches the exact digest
after each successful acquire/revoke. Theta's immutable digest is cached.
The ordered canonical event/revocation identity payload and numerical read
are unchanged. Failed duplicate or stale revisions leave the digest
unchanged; successful mutation removes the affected certificate. No
external source authority is granted by a cached digest. This is a
single-writer experimental object; private-state mutation is unsupported.

The reference in `test_cache.ExhaustiveReference` recomputes the original
ordered witness digest and active rows at each call. Every owner pin,
active row order, exact prediction vector, status and support is compared
through 64 acquisitions, 4 revocations and monotone replacements, including
an untouched owner and an unknown owner. All prior residual and adaptive
tests still pass (6/6 combined in isolated Python, 2.525 s).

Local CPU benchmark (NumPy 2.3.5) on 512 active pairs across eight owners,
512 independently generated queries per round, three alternating rounds
after warmup. Exact output and receipt parity 512/512 each width. Median
read wall times:

| Real width | Cached | Exhaustive | Ratio |
|---|---:|---:|---:|
| 256 | 15.31 ms | 395.03 ms | 25.8x |
| 512 | 14.77 ms | 491.90 ms | 33.3x |

This is a digest/read-path comparison against the same model with exhaustive
owner digest, not a model-quality or end-to-end speed improvement. Writes
now refresh the owner digest, requiring ordered owner-local event IDs; the
index adds Python bookkeeping. No end-to-end memory or write-time claim;
measure those on larger and revision-heavy workloads before a system claim.

Run:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.hmce.vsa2_residual.test_cache
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark_cache
```

# Y09 — exact current-event minimal replay and per-read annotation memo
Synchronized common foundation bce7df6; isolated candidate only, no runtime/default/shared/main change.

Native trace semantics are order-sensitive when empty payload follows a unique nonempty trace. For a nonempty ordered current event sequence E, leading empty events can be omitted unless all are empty; let p be first nonempty, q first later payload != p. Replaying (p) if no q, (p,q) otherwise, or one empty if all empty exactly preserves the native final trace tensors and status. Ambiguity is absorbing. All payloads still validated as captured represented integer tuples, including after ambiguity, and exact original native register invoked on basis. Never deduplicate by hash, reorder, change trace contents, erase evidence, or alter capture. The candidate compiles the exact pinned FactReadScope method with only the replay-loop substitution. Second arm also memoizes exact current annotation checks by (cue object identity, annotation ID, row) for the duration of one synchronous call. New call always re-evaluates; current source/owner/index/native trace/epoch/lease/prefix checks remain exact. No cross-query cache. Both remain detached, not concurrency/ABA or durable checkpoint claims.

## Evidence
25 tests PASS after adding both candidate variants and correcting two erroneous test expectations: revoking the stable anchor may invalidate the native row, and another current positive annotation without an actual event yields missing, not no-authority. Original/candidate parity remained exact during those expectation failures. 5,460 exhaustive sequences of lengths 1–6 using empty, singleton, distinct, multi-token payloads and 255 nonempty revoked subsequences: exact original native trace tensors, shape, dtype and bytes compared, 5,715/5,715. Actual tiny native DendriticPlateauMatrixReadout seed19, independently witnessed same row, exact capture, ambiguous global trace and distinct fact read; all original adversarial scope contracts and negative/current revocation, actual consumed-prefix gate repeated. No next answer/logit injection.

| actual captured repeated events | stock register calls | basis/memo calls | current annotation calls stock/memo | stock/basis speedup | stock/memo speedup |
|---:|---:|---:|---:|---:|---:|
|16|16|1|16/2|1.03x|1.10x|
|64|64|1|64/2|1.15x|1.36x|
|256|256|1|256/2|1.40x|2.54x|
|512|512|1|512/2|1.54x|3.67x|

All call counts independently profiled on actual fresh qualified reader calls, no monkeypatch of native function. 25 fresh native read leases/arm × 5 alternating trials/size, exact 24 matched prefixes plus two revoke comparisons across all three arms; owner and fact bank unchanged. Time is tiny CPU full scoped read/lease/qualification/reconstruction, not whole organism, hardware-latency guarantee, or new learned knowledge. Concurrent unrelated CPU activity during benchmark; repeat isolated before performance promotion. Worst-case distinct annotations still all need checking; no memory reduction in stored event history.

Reproduction from unification root:
~~~sh
export PYTHONPATH="$PWD/../..:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index:$PWD/fact_trace_bank:$PWD/yellow/y09"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s yellow/y09 -p 'test_basis.py' -v
python yellow/y09/benchmark.py --out /tmp/y09-bench.json
~~~

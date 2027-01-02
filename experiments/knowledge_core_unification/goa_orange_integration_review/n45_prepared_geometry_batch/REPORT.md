# N45 — prepared numeric heterogeneous geometry, with fresh source reads

**Qualification:** opt-in GOA component experiment, no native activation or source authority. Base exact GOA-orange `1e4532a13ba874b51e9388030bafffc6b1ce7ac1`; implemented `3f38ac3cf737c14973438f3f3dabb991a906c503`. No HKB/native runtime, graph search, decoder, ASAP, or source facts altered by numeric memoization.

## Mechanism and contract

The four G90 plan kinds (compact mixed atlas, phase rank, phase pair, explicit multi-scope phase expression) already use temporary geometry over exact typed read frames. For repeated unchanged plans, numeric operations may dominate latency even though actual HKB reads remain mandatory. `PreparedGeometryBatch` maintains a bounded in-process memo of previous successful call's numeric results: at most eight explicit plan fingerprints, ordered canonical **actual packet SHA / frame SHA** dependencies, detached result and accounting. It stores no actual Frames, raw packet objects, HKB read lease or importable cache; packet bytes for re-reading come from the new call's complete qualified packet inventory. It refuses a foreign/cold owner, different namespace, closed or reentrant scope; a fresh cold session recomputes.

Every call fully preflights every plan and aggregate limits before source access. The exact raw-plan fingerprint binds namespace, read limit, ordered explicit request and chart declarations, basis actual matrix/bias bits, roles, precision, solver mode and policy, etc. Exact raw identity is deliberately conservative: changing whitespace alias or equivalent ratio, unused scope inventory, numeric type, or read cap may miss, never widen eligibility. Canonical query identity remains the actual frame pool key, so alternate aliases share a current read (not an accidental cross-role correlation).

Every hit re-reads all actually used canonical dependencies via one **fresh call-local frame pool** and computes current `Frame.wire` SHA. Each physical read/serialization still happens exactly once per unique relevant query, independent of memo hits. A mismatch stops the replay immediately and runs the normal plan from its beginning with that same live pool. Unchanged preceding dependencies imply the same deterministic control flow until the first changed frame, so the speculative prefix must be a prefix of actual recomputation's dependency order; the implementation checks this and refuses if violated. This avoids reading an old suffix after a query/anchor refusal. The full stock batch result and digest are rebuilt over actual frames and logical per-plan work; result equality is exact. Memo updates stage until all plans, source journal and plan binding pass. Numeric result copies isolate consumer manipulation. A conservative recursive owned-object memory proxy caps stored entries (16 MiB default, at most 64 MiB allowed; does not measure RSS). Unsupported numeric result layouts or exact parameter representations simply disable reuse.

No numerical result or stored dependency digest is a substitute for source currentness, semantic evidence, native provenance, or native execution eligibility. Memoization relies on deterministic stock numerical code in this loaded process with a stable numeric environment (including SLSQP max-iteration policy), caller-serialized owner accesses, and ordinary SHA-256 identity assumptions. It is not crash-durable, a cross-process/shared source cache, a malicious Python sandbox, or a wall-clock lifecycle attestation.

## Actual HKB tests

15/15 combined tests (six prepared tests, four independent G90 pool tests, five stock batch/ranking tests). Actual owner fixtures confirm:

- All plan kinds plus refused pair `None`, refused rank, legacy box path, pair/rank/multi/compact exact outputs and batch SHA. Every hit re-reads actual HKB and serializes frames; instrumentation shows no numeric function invocation on full hit.
- Same-value revision only invalidates plans that actually read the changed frame; unread declared candidate revision preserves a refused rank on requalification. Genuine current witness updates expand dependencies 1→3; revocation contracts 3→1 without unnecessary reads. Exact fresh reference and actual read order at every step.
- Distinct chart, role direction and representation, raw alias, changed basis, weights, precision and cap maintain exact stock output; cross-owner and closed scopes refuse; plan reorder retains per-plan memo; absent previous-call plans are evicted.
- Invalid later plan/global cap cause zero reads; actual same-value source mutation during revalidation raises and cannot partially commit a new memo. Consumer modification does not alter private numeric memo. Explicit zero/tiny storage cap disables reuse.

## Controlled benchmark

18 independent authored HKB worlds: three seeds `(45011,45017,45023)`, dimensions 8/32/64 facets, 12/32 candidates paired with 64/256 phase planes. Four plans per world including joint triangular mixed geometry, rank, phase pair and explicit multi-scope phase composition. Depth four. Both arms use actual stock HKB read/Frame serialization, same source and plan, same process and threads, three alternating measured repeats; medians per panel. Fresh stock cold comparison on distinct restored owner outside timed warm arm. Same-value revision control outside timing.

| metric | fresh G90 | prepared warm N45 |
|---|---:|---:|
| aggregate panel median elapsed | 13,959.27 ms | 769.82 ms |
| speedup | baseline | **18.13×** |
| exact warm plan results | reference | **216/216** |
| actual HKB read calls (sum of one repeat per panel) | 468 | 468 |
| corresponding Frame.wire serializations | 468 | 468 |
| actual source bytes | 1,728,758 | 1,728,758 |
| logical HKB read calls (original plan-level) | 972 | 972 |
| numeric solver proposals across one repeat per panel | 860 | **0 executed** |

All 18 panels faster; range 11.67–31.31×, median 15.91×. Across three timed repeats each arm executes 1,404 actual reads/serializations, 5,186,274 actual source bytes and 2,916 logical read calls. All 18 cold reference whole batches exact. Full first prepared construction aggregate 13,984.21 ms (near fresh stock median; **no cold speedup**). Owned-cache size proxy 149,113–436,588 B. After same-value revision of one candidate in each world, 54 affected plans recompute, 18 unrelated plans requalify and reuse; fresh batch parity 18/18.

Interpretation: repeated *numeric computation* dominates these solver-heavy designed workloads. Its removal gives a strong measured warm-path gain without reducing observation or weakening source identity. This is not a full organism, real-world semantic benchmark, native spike/response improvement, memory RSS/energy measurement, or default production policy. One-off or lightweight calls may see no benefit; cache copy and binding overhead are included. Historical per-result numeric solver count is deliberately preserved to keep output/digest exact; wrapper separately reports `numeric_hits` and `numeric_computations` for work actually performed this call.

Reproduce with stock repository dependencies, `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`:

```sh
python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_prepared_geometry_batch
python -m pytest -q experiments/knowledge_core_unification/goa_orange_integration_review/test_prepared_geometry_batch.py experiments/knowledge_core_unification/goa_orange_integration_review/test_current_geometry_batch_pool_review.py
```

Raw per-panel benchmark measurements are in `RESULTS.json`.
